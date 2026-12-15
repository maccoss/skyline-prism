using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Threading.Tasks;
using Parquet;
using SkylinePrism.Core.IO;
using SkylinePrism.Core.Panorama;
using SkylinePrism.Core.Remote;
using SkylinePrism.Tests.TestSupport;
using Xunit;

namespace SkylinePrism.Tests.Remote;

/// <summary>
/// A Skyline document read where it is on a web server: the report must be the one Skyline exports,
/// read from the .sky alone, with the chromatograms never downloaded, and with Panorama's sign-in
/// rules kept.
/// </summary>
public sealed class RemoteDocumentTests : IDisposable
{
    private const string Host = "https://panorama.example";
    private const string ZipPath = "/_webdav/Lab/Study/%40files/Batch%20Calibration.sky.zip";
    private static readonly string FixtureDir = Fixtures.Path2("remote_document");
    private static readonly string SkyFixture = Path.Combine(FixtureDir, "BatchCalibrationGroupComparisonTest.sky");

    /// <summary>Stands in for the .skyd: never compressible, so any read of it shows in the byte count.</summary>
    private const int ChromatogramBytes = 4 * 1024 * 1024;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "prism-remote-" + Guid.NewGuid().ToString("N"));
    private readonly RangeServer _server = new();

    public RemoteDocumentTests()
    {
        Directory.CreateDirectory(_dir);
        _server.Files[ZipPath] = SharedArchive(File.ReadAllBytes(SkyFixture));
    }

    public void Dispose()
    {
        _server.Dispose();
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (IOException)
        {
        }
    }

    private RemoteDocumentExporter Exporter(Func<Uri, IEnumerable<PanoramaCredential>>? credentials = null) => new()
    {
        Access = new RemoteAccess
        {
            CreateClient = _server.CreateClient,
            Credentials = credentials ?? (_ => []),
        },
        // Several row groups, so the hand-over between the two buffers is exercised
        RowsPerGroup = 100,
    };

    /// <summary>
    /// The golden: Skyline 26.1's own export of Skyline-PRISM.skyr from the same document, every cell.
    /// See fixtures/remote_document/README.md.
    /// </summary>
    [Fact]
    public async Task Export_IsSkylinesExport_ReadFromTheSkyAlone()
    {
        var export = Exporter().Export(Host + ZipPath, _dir, "plate1", _ => { });

        var expected = ReadCsv(Path.Combine(FixtureDir, "skyline_prism_report.csv"));
        var actual = await ReadParquet(export.ReportPath);
        Assert.Equal(expected.Header, actual.Header);
        Assert.Equal(expected.Rows.Count, actual.Rows.Count);
        var differences = new List<string>();
        for (var r = 0; r < expected.Rows.Count; r++)
        {
            for (var c = 0; c < expected.Header.Length; c++)
            {
                if (!SameCell(expected.Rows[r][c], actual.Rows[r][c]))
                    differences.Add($"row {r} {expected.Header[c]}: Skyline '{expected.Rows[r][c]}', PRISM '{Fixtures.FormatCell(actual.Rows[r][c])}'");
            }
        }
        Assert.True(differences.Count == 0, string.Join(Environment.NewLine, differences.Take(20)));

        // The end of the file, which holds the directory, then the .sky entry. The end is fetched
        // whole, before anything says where the directory starts, so it takes in the last 64 KB of
        // the chromatograms too - and nothing more of them.
        Assert.True(_server.BytesServed < ChromatogramBytes / 16, _server.ToString());
    }

    [Fact]
    public void Metadata_GivesPrismTheDocumentsSampleTypesAndAnnotations()
    {
        var export = Exporter().Export(Host + ZipPath, _dir, "plate1", _ => { });

        var lines = File.ReadAllLines(export.MetadataPath);
        Assert.Equal("Replicate,SampleType,Condition", lines[0]);
        Assert.Equal(1 + 24, lines.Length);
        Assert.Contains("AD01_121315_D5_42,Unknown,AD", lines);
        Assert.Contains("BatchRef_KP01_56,Standard,", lines);
        var metadata = ReplicateMetadata.TryLoad(export.MetadataPath)!;
        Assert.Equal("reference", metadata.TypeFor("BatchRef_KP01_56__@__plate1", "BatchRef_KP01_56"));
        // Unknown, as Skyline writes it, gives no type: the pipeline then decides, as it does for
        // a replicate Skyline's own export calls Unknown
        Assert.Null(metadata.TypeFor("AD01_121315_D5_42__@__plate1", "AD01_121315_D5_42"));
    }

    [Theory]
    [InlineData(null, "Unknown")]
    [InlineData("standard", "Standard")]
    [InlineData("qc", "Quality Control")]
    [InlineData("solvent", "Solvent")]
    [InlineData("blank", "Blank")]
    [InlineData("double_blank", "Double Blank")]
    public void SampleTypeCaption_IsWhatSkylinesExportWrites(string? stored, string caption) =>
        Assert.Equal(caption, RemoteDocumentExporter.SampleTypeCaption(stored));

    [Fact]
    public async Task PlainSkyOnTheServer_IsReadToo()
    {
        const string skyPath = "/_webdav/Lab/Study/%40files/plate.sky";
        _server.Files[skyPath] = File.ReadAllBytes(SkyFixture);

        var export = Exporter().Export(Host + skyPath, _dir, "plate", _ => { });

        Assert.Equal(File.ReadAllLines(Path.Combine(FixtureDir, "skyline_prism_report.csv")).Length - 1,
            (await ReadParquet(export.ReportPath)).Rows.Count);
    }

    [Fact]
    public void PrivateFolder_TriesThisComputersSignIns_InOrder()
    {
        var right = PanoramaCredential.ApiKey("right-key", "test");
        _server.RequiredAuthorization = right.ToAuthenticationHeader().ToString();
        var log = new List<string>();

        var export = Exporter(_ => [PanoramaCredential.ApiKey("expired-key", "test"), right])
            .Export(Host + ZipPath, _dir, "plate1", log.Add);

        Assert.True(File.Exists(export.ReportPath));
        // Anonymous first, then each saved sign-in until one is accepted
        Assert.Null(_server.AuthorizationsSeen[0]);
        Assert.Equal(PanoramaCredential.ApiKey("expired-key").ToAuthenticationHeader().ToString(), _server.AuthorizationsSeen[1]);
        Assert.Contains(log, l => l.Contains("Signed in to panorama.example with an API key", StringComparison.Ordinal));
    }

    [Fact]
    public void PrivateFolder_NoSignInAccepted_SaysWhatWasTriedAndWhatToDo()
    {
        _server.RequiredAuthorization = "Basic nobody-has-this";

        var error = Assert.Throws<HttpRequestException>(() =>
            Exporter(_ => [PanoramaCredential.ApiKey("expired-key", "Credential Manager")])
                .Export(Host + ZipPath, _dir, "plate1", _ => { }));

        Assert.Equal(HttpStatusCode.Unauthorized, error.StatusCode);
        Assert.Contains("anonymous access, an API key from Credential Manager", error.Message, StringComparison.Ordinal);
        Assert.False(File.Exists(Path.Combine(_dir, "plate1.parquet")));
    }

    [Fact]
    public void PlainHttp_NeverSendsACredential()
    {
        _server.RequiredAuthorization = "Basic nobody-has-this";
        var asked = false;

        var error = Assert.Throws<HttpRequestException>(() =>
            Exporter(_ =>
            {
                asked = true;
                return [PanoramaCredential.ApiKey("secret")];
            }).Export("http://panorama.example" + ZipPath, _dir, "plate1", _ => { }));

        Assert.False(asked);
        Assert.All(_server.AuthorizationsSeen, Assert.Null);
        Assert.Contains("https", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void SecondExport_ReusesTheFiles_UntilTheDocumentIsReplaced()
    {
        var first = Exporter().Export(Host + ZipPath, _dir, "plate1", _ => { });
        Assert.False(first.Reused);
        var written = File.GetLastWriteTimeUtc(first.ReportPath);
        var requestsByFirst = _server.Requests;

        var second = Exporter().Export(Host + ZipPath, _dir, "plate1", _ => { });
        Assert.True(second.Reused);
        Assert.Equal(written, File.GetLastWriteTimeUtc(second.ReportPath));
        // One request, for the end of the file, which tells its length
        Assert.Equal(requestsByFirst + 1, _server.Requests);

        // Replaced on the server: a different length
        _server.Files[ZipPath] = SharedArchive(File.ReadAllBytes(SkyFixture), extraEntry: true);
        Assert.False(Exporter().Export(Host + ZipPath, _dir, "plate1", _ => { }).Reused);
    }

    [Fact]
    public void Resolve_ReplacesRemoteInputsInPlace_WithUniqueLabels()
    {
        var local = Path.Combine(_dir, "Batch Calibration.csv");
        File.WriteAllText(local, "x");

        var (inputs, metadata) = RemoteInputs.Resolve([local, Host + ZipPath], _dir, _ => { }, Exporter());

        Assert.Equal(local, inputs[0]);
        // The local report already has the document's name, so the batch label must differ
        Assert.Equal(Path.Combine(_dir, RemoteInputs.FolderName, "Batch Calibration_2.parquet"), inputs[1]);
        Assert.Equal([null, Path.Combine(_dir, RemoteInputs.FolderName, "Batch Calibration_2.metadata.csv")], metadata);
    }

    [Fact]
    public void Resolve_NeverLabelsADocumentLikeALocalReportListedAfterIt()
    {
        var local = Path.Combine(_dir, "Batch Calibration.csv");
        File.WriteAllText(local, "x");

        var (inputs, _) = RemoteInputs.Resolve([Host + ZipPath, local], _dir, _ => { }, Exporter());

        Assert.Equal("Batch Calibration_2", Path.GetFileNameWithoutExtension(inputs[0]));
        Assert.Equal(local, inputs[1]);
    }

    /// <summary>
    /// The pipeline pairs metadata files with inputs by position when there is one per input, so
    /// then each must be at its own input's place.
    /// </summary>
    [Fact]
    public void MetadataInInputOrder_PutsEachFileAtItsInputsPlace_WhenThePipelineWillPairThem()
    {
        // A document, a local report, a document; one -m file, for the local report
        Assert.Equal(["A.metadata.csv", "local.csv", "C.metadata.csv"],
            RemoteInputs.MetadataInInputOrder(["A.metadata.csv", null, "C.metadata.csv"], ["local.csv"]));
        // No -m for the local report: not one per input, so nothing is paired and order is free
        Assert.Equal(["A.metadata.csv"], RemoteInputs.MetadataInInputOrder(["A.metadata.csv", null], []));
        // Two -m files for one local report: likewise
        Assert.Equal(["m1.csv", "m2.csv", "A.metadata.csv"],
            RemoteInputs.MetadataInInputOrder(["A.metadata.csv", null], ["m1.csv", "m2.csv"]));
    }

    [Fact]
    public void SourceOf_GivesBackTheDocument_ForAFinishedExport()
    {
        var export = Exporter().Export(Host + ZipPath, _dir, "plate1", _ => { });

        Assert.Equal(Host + ZipPath, RemoteInputs.SourceOf(export.ReportPath));
        var report = Path.Combine(_dir, "other.parquet");
        Assert.Equal(report, RemoteInputs.SourceOf(report));
    }

    [Fact]
    public void Skyp_GivesTheArchive_AndWarnsWhenItsSizeChanged()
    {
        var skyp = Path.Combine(_dir, "Batch Calibration.skyp");
        File.WriteAllLines(skyp, [Host + ZipPath, "FileSize:12345", "DownloadingUser:someone@example.org"]);
        var log = new List<string>();

        Assert.True(RemoteSkyDocument.IsRemote(skyp));
        Assert.Equal("Batch Calibration", RemoteSkyDocument.StemOf(skyp));
        var export = Exporter().Export(skyp, _dir, "plate1", log.Add);

        Assert.True(File.Exists(export.ReportPath));
        Assert.Contains(log, l => l.StartsWith("WARNING: Batch Calibration.skyp says the archive is 12,345 bytes", StringComparison.Ordinal));
    }

    [Fact]
    public void Skyp_FirstLineMustBeAnHttpUrl()
    {
        var error = Assert.Throws<InvalidDataException>(() => SkypFile.Parse(["C:\\data\\plate.sky.zip"], "plate.skyp"));
        Assert.Contains("http(s) URL", error.Message, StringComparison.Ordinal);
        var skyp = SkypFile.Parse([Host + ZipPath, "FileSize:abc", "Unknown:1"], "plate.skyp");
        Assert.Null(skyp.FileSize);
        Assert.Equal("Batch Calibration.sky.zip", Uri.UnescapeDataString(Path.GetFileName(skyp.SkyZipUri.AbsolutePath)));
    }

    [Theory]
    [InlineData("https://p.example/a/%40files/Plate%201.sky.zip", "Plate 1")]
    [InlineData("https://p.example/a/plate.sky", "plate")]
    [InlineData("C:\\pointers\\plate.skyp", "plate")]
    public void StemOf_DropsEveryDocumentExtension(string source, string stem) =>
        Assert.Equal(stem, RemoteSkyDocument.StemOf(source));

    /// <summary>
    /// A .sky.zip as Skyline shares one: the document deflated, and the chromatograms beside it.
    /// </summary>
    private static byte[] SharedArchive(byte[] sky, bool extraEntry = false)
    {
        using var memory = new MemoryStream();
        using (var zip = new ZipArchive(memory, ZipArchiveMode.Create, leaveOpen: true))
        {
            using (var entry = zip.CreateEntry("Batch Calibration.sky", CompressionLevel.Optimal).Open())
                entry.Write(sky);
            var chromatograms = new byte[ChromatogramBytes];
            new Random(1).NextBytes(chromatograms);
            using (var entry = zip.CreateEntry("Batch Calibration.skyd", CompressionLevel.NoCompression).Open())
                entry.Write(chromatograms);
            if (extraEntry)
            {
                using var entry = zip.CreateEntry("Batch Calibration.sky.view").Open();
                entry.Write("<view />"u8);
            }
        }
        return memory.ToArray();
    }

    private static (string[] Header, List<string[]> Rows) ReadCsv(string path)
    {
        var lines = File.ReadAllLines(path);
        return (SplitCsv(lines[0]), lines.Skip(1).Select(SplitCsv).ToList());
    }

    private static async Task<(string[] Header, List<object?[]> Rows)> ReadParquet(string path)
    {
        await using var stream = ParquetColumnIo.OpenRead(path);
        await using var reader = await ParquetReader.CreateAsync(stream, ParquetColumnIo.Options());
        var fields = reader.Schema.GetDataFields();
        var rows = new List<object?[]>();
        for (var g = 0; g < reader.RowGroupCount; g++)
        {
            using var rowGroup = reader.OpenRowGroupReader(g);
            var columns = new List<Array>();
            foreach (var field in fields)
                columns.Add(await ParquetColumnIo.ReadColumnAsync(rowGroup, field));
            for (var r = 0; r < rowGroup.RowCount; r++)
                rows.Add(columns.Select(c => c.GetValue(r)).ToArray());
        }
        return (fields.Select(f => f.Name).ToArray(), rows);
    }

    /// <summary>
    /// A cell of Skyline's invariant CSV against the value PRISM wrote. Numbers compare exactly: the
    /// CSV has every double in round-trip form, and both sides come from the same text in the .sky.
    /// </summary>
    private static bool SameCell(string expected, object? actual)
    {
        if (expected is "" or "#N/A")
            return actual is null;
        return actual switch
        {
            null => false,
            string s => s == expected,
            bool b => bool.Parse(expected) == b,
            DateTime t => DateTime.ParseExact(expected, "MM/dd/yyyy HH:mm:ss", CultureInfo.InvariantCulture) == t,
            _ => double.Parse(expected, CultureInfo.InvariantCulture) == Convert.ToDouble(actual, CultureInfo.InvariantCulture),
        };
    }

    private static string[] SplitCsv(string line)
    {
        var fields = new List<string>();
        var field = new System.Text.StringBuilder();
        var quoted = false;
        for (var i = 0; i < line.Length; i++)
        {
            var ch = line[i];
            if (quoted)
            {
                if (ch == '"' && i + 1 < line.Length && line[i + 1] == '"')
                {
                    field.Append('"');
                    i++;
                }
                else if (ch == '"')
                {
                    quoted = false;
                }
                else
                {
                    field.Append(ch);
                }
            }
            else if (ch == '"')
            {
                quoted = true;
            }
            else if (ch == ',')
            {
                fields.Add(field.ToString());
                field.Clear();
            }
            else
            {
                field.Append(ch);
            }
        }
        fields.Add(field.ToString());
        return fields.ToArray();
    }
}
