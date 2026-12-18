using System;
using System.IO;
using System.IO.Compression;
using System.Linq;
using SkylinePrism.Core.IO;
using Xunit;

namespace SkylinePrism.Tests.IO;

/// <summary>
/// <c>prism run -m document.sky</c>: the Replicates table read straight from a Skyline document, so a
/// scripted run gets every replicate annotation into sample_metadata.csv. The shipped report definition
/// can only name the built-in columns, and a run given that report silently lost the study's
/// annotations although the document held them.
/// </summary>
public class SkylineReplicateTableTests
{
    /// <summary>
    /// Shaped like a real document: annotation definitions in data_settings (one for replicates, one for
    /// precursor results only), replicates with and without each attribute Skyline omits at its default,
    /// a sample-file child, and a protein list after the settings that must never be read.
    /// </summary>
    private const string Document = """
        <?xml version="1.0" encoding="utf-8"?>
        <srm_settings format_version="25.1" software_version="Skyline (64-bit) 25.1.0.237">
          <settings_summary name="Default">
            <data_settings document_guid="0b5e5c5e-0000-0000-0000-000000000000">
              <annotation name="Subject_ID" targets="replicate" type="text" />
              <annotation name="Stage" targets="replicate" type="value_list">
                <value>Early</value>
                <value>Late</value>
              </annotation>
              <annotation name="Reviewed" targets="precursor_result, transition_result" type="true_false" />
              <annotation name="Notes" targets="protein, replicate" type="text" />
              <annotation name="Hemolyzed" targets="replicate" type="true_false" />
              <annotation name="Total_Area" targets="replicate" type="number">
                <expression column="Files!*.TicArea" aggregate_op="sum" />
              </annotation>
            </data_settings>
            <measured_results>
              <replicate name="EV-01" batch_name="Plate1" analyte_concentration="2.5" sample_dilution_factor="4">
                <sample_file id="_1" file_path="C:\raw\EV-01.raw" sample_name="EV-01" />
                <annotation name="Subject_ID">Mink01</annotation>
                <annotation name="Stage">Late</annotation>
                <annotation name="Notes">hemolyzed, re-run</annotation>
                <annotation name="Hemolyzed">Hemolyzed</annotation>
              </replicate>
              <replicate name="Pool-01" sample_type="standard" batch_name="Plate1">
                <sample_file id="_2" file_path="C:\raw\Pool-01.raw" sample_name="Pool-01" />
              </replicate>
              <replicate name="QC-01" sample_type="qc">
                <annotation name="Stage" />
              </replicate>
              <replicate name="Blank-01" sample_type="double_blank" />
            </measured_results>
          </settings_summary>
          <protein name="sp|P02768|ALBU_HUMAN">
            <annotation name="Notes">must not be read as a replicate's</annotation>
          </protein>
        </srm_settings>
        """;

    /// <summary>
    /// The CSV Skyline would export for <see cref="Document"/> with the tool's per-document Replicates
    /// report (Replicate, Sample Type, Analyte Concentration, then the annotations), plus Batch Name and
    /// Sample Dilution Factor, which this document sets. True/false is exported as the bool - True or
    /// False - although the document stores only the checked one, and as the annotation's own name. The
    /// calculated Total_Area is not here: Skyline computes it and the document holds no values for it.
    /// </summary>
    private const string EquivalentReport = """
        Replicate,SampleType,AnalyteConcentration,BatchName,SampleDilutionFactor,Subject_ID,Stage,Notes,Hemolyzed
        EV-01,Unknown,2.5,Plate1,4,Mink01,Late,"hemolyzed, re-run",True
        Pool-01,Standard,,Plate1,1,,,,False
        QC-01,Quality Control,,,1,,,,False
        Blank-01,Double Blank,,,1,,,,False
        """;

    private static string TempDir() => Directory.CreateTempSubdirectory("prism_skyrep_").FullName;

    [Fact]
    public void ReadsEveryReplicate_WithDefaultsForOmittedAttributes_AndOnlyReplicateAnnotations()
    {
        var dir = TempDir();
        try
        {
            var sky = Path.Combine(dir, "plate1.sky");
            File.WriteAllText(sky, Document);

            var table = SkylineReplicateTable.Read(sky);

            // Precursor-result annotations are not replicate columns; "protein, replicate" is one.
            Assert.Equal(new[] { "Subject_ID", "Stage", "Notes", "Hemolyzed" }, table.AnnotationNames.ToArray());
            Assert.Equal(new[] { "Total_Area" }, table.CalculatedAnnotations.ToArray());
            Assert.Equal(new[] { "EV-01", "Pool-01", "QC-01", "Blank-01" }, table.Replicates.Select(r => r.Name).ToArray());

            var ev = table.Replicates[0];
            Assert.Equal("Unknown", ev.SampleType); // no sample_type attribute is Skyline's default
            Assert.Equal("Plate1", ev.BatchName);
            Assert.Equal("2.5", ev.AnalyteConcentration);
            Assert.Equal("4", ev.SampleDilutionFactor);
            Assert.Equal("hemolyzed, re-run", ev.Annotations["Notes"]);

            Assert.Equal("Standard", table.Replicates[1].SampleType);
            Assert.Equal("1", table.Replicates[1].SampleDilutionFactor); // omitted means 1
            Assert.Equal("Quality Control", table.Replicates[2].SampleType);
            Assert.Equal("", table.Replicates[2].Annotations["Stage"]); // an empty annotation element
            Assert.Equal("Double Blank", table.Replicates[3].SampleType);
            // The protein's annotation after the settings never reaches a replicate.
            Assert.DoesNotContain(table.Replicates, r => r.Annotations.Values.Contains("must not be read as a replicate's"));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// A document and its exported report are the same metadata: same columns, values, types and
    /// batches - so a run given either writes the same sample_metadata.csv.
    /// </summary>
    [Fact]
    public void ADocument_LoadsExactlyAsItsExportedReportDoes()
    {
        var dir = TempDir();
        try
        {
            var sky = Path.Combine(dir, "plate1.sky");
            File.WriteAllText(sky, Document);
            var csv = Path.Combine(dir, "plate1.replicates.csv");
            File.WriteAllText(csv, EquivalentReport);

            Assert.Equal(File.ReadAllLines(csv), SkylineReplicateTable.ReadCsvLines(sky));

            var fromDoc = ReplicateMetadata.TryLoad(sky)!;
            var fromReport = ReplicateMetadata.TryLoad(csv)!;
            Assert.Equal(fromReport.ColumnNames, fromDoc.ColumnNames);
            Assert.Equal(fromReport.TypeByReplicate, fromDoc.TypeByReplicate);
            Assert.Equal(fromReport.BatchByReplicate, fromDoc.BatchByReplicate);
            foreach (var rep in fromReport.ValuesByReplicate.Keys)
                Assert.Equal(fromReport.ValuesByReplicate[rep], fromDoc.ValuesByReplicate[rep]);

            // And what that means for the run: types mapped, batch from Batch Name, annotations carried.
            Assert.Equal("reference", fromDoc.TypeByReplicate["Pool-01"]);
            Assert.Equal("qc", fromDoc.TypeByReplicate["QC-01"]);
            Assert.Equal("blank", fromDoc.TypeByReplicate["Blank-01"]);
            Assert.False(fromDoc.TypeByReplicate.ContainsKey("EV-01")); // Unknown records no type
            Assert.Equal("Plate1", fromDoc.BatchByReplicate["EV-01"]);
            Assert.Equal("Mink01", fromDoc.ValuesByReplicate["EV-01"]["Subject_ID"]);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void ASharedArchive_IsReadInPlace()
    {
        var dir = TempDir();
        try
        {
            var zip = Path.Combine(dir, "plate1.sky.zip");
            using (var archive = ZipFile.Open(zip, ZipArchiveMode.Create))
            {
                using (var w = new StreamWriter(archive.CreateEntry("plate1.sky").Open()))
                    w.Write(Document);
                // The other files a shared archive carries are not documents.
                using (var w = new StreamWriter(archive.CreateEntry("plate1.skyl").Open()))
                    w.Write("not xml");
            }

            Assert.True(SkylineReplicateTable.IsSkylineDocument(zip));
            var md = ReplicateMetadata.TryLoad(zip)!;
            Assert.Equal("Late", md.ValuesByReplicate["EV-01"]["Stage"]);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// A file named as metadata that cannot be read stops the run: falling back to name-based sample
    /// typing in silence is how a cohort came out with no references and no QCs.
    /// </summary>
    [Fact]
    public void NotADocument_OrAnAmbiguousArchive_IsRefused()
    {
        var dir = TempDir();
        try
        {
            var notSky = Path.Combine(dir, "report.sky");
            File.WriteAllText(notSky, "<?xml version=\"1.0\"?><views><view name=\"x\" /></views>");
            Assert.Throws<InvalidDataException>(() => ReplicateMetadata.TryLoad(notSky));

            var zip = Path.Combine(dir, "two.sky.zip");
            using (var archive = ZipFile.Open(zip, ZipArchiveMode.Create))
                foreach (var name in new[] { "a.sky", "b.sky" })
                    using (var w = new StreamWriter(archive.CreateEntry(name).Open()))
                        w.Write(Document);
            var ex = Assert.Throws<InvalidDataException>(() => SkylineReplicateTable.Read(zip));
            Assert.Contains("contains 2 Skyline documents", ex.Message, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void ADocumentWithNoResults_GivesNoMetadata()
    {
        var dir = TempDir();
        try
        {
            var sky = Path.Combine(dir, "empty.sky");
            File.WriteAllText(sky, """
                <?xml version="1.0" encoding="utf-8"?>
                <srm_settings format_version="25.1"><settings_summary name="Default" /></srm_settings>
                """);
            string? said = null;
            Assert.Null(ReplicateMetadata.TryLoad(sky, m => said = m));
            Assert.Contains("has no replicates", said, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// A true/false annotation is stored only when checked, and as the annotation's NAME; Skyline's report
    /// exports True or False. Copying the stored text gave a contrast on it no "False" arm at all.
    /// </summary>
    [Fact]
    public void ATrueFalseAnnotation_ReadsAsTheReportShowsIt_AndACalculatedOneIsNamedNotGuessed()
    {
        var dir = TempDir();
        try
        {
            var sky = Path.Combine(dir, "plate1.sky");
            File.WriteAllText(sky, Document);

            var table = SkylineReplicateTable.Read(sky);
            Assert.Equal(new[] { "True", "False", "False", "False" },
                table.Replicates.Select(r => r.Annotations["Hemolyzed"]).ToArray());
            Assert.DoesNotContain(table.Replicates, r => r.Annotations.ContainsKey("Total_Area"));

            var said = new System.Collections.Generic.List<string>();
            var md = ReplicateMetadata.TryLoad(sky, said.Add)!;
            Assert.Equal("False", md.ValuesByReplicate["Pool-01"]["Hemolyzed"]);
            Assert.DoesNotContain("Total_Area", md.ColumnNames);
            // Left out, but said: a column silently missing is what reading the document is meant to end.
            Assert.Contains(said, m => m.Contains("calculated annotation(s) Total_Area", StringComparison.Ordinal));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// Batch Name and Sample Dilution Factor appear only when a replicate sets them. The tool's report
    /// leaves both out, and a column holding nothing but Skyline's defaults (empty, 1) would only add a
    /// meaningless choice to every Group-by list.
    /// </summary>
    [Fact]
    public void BuiltInsAtTheirDefaults_AreNotColumns()
    {
        var dir = TempDir();
        try
        {
            var sky = Path.Combine(dir, "plain.sky");
            File.WriteAllText(sky, """
                <?xml version="1.0" encoding="utf-8"?>
                <srm_settings format_version="25.1"><settings_summary name="Default">
                  <data_settings><annotation name="Group" targets="replicate" type="text" /></data_settings>
                  <measured_results>
                    <replicate name="A" sample_dilution_factor="1"><annotation name="Group">x</annotation></replicate>
                    <replicate name="B" sample_type="qc" />
                  </measured_results>
                </settings_summary></srm_settings>
                """);

            Assert.Equal(new[] { "Replicate,SampleType,AnalyteConcentration,Group", "A,Unknown,,x", "B,Quality Control,," },
                SkylineReplicateTable.ReadCsvLines(sky));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// Reading an archive's header does not take the archive hostage: while it is open, the file can
    /// still be copied over - a re-download of the same plate, say. ZipFile.OpenRead refused that.
    /// </summary>
    [Fact]
    public void AnArchiveBeingRead_CanStillBeReplaced()
    {
        // Windows enforces FileShare between handles and processes, and is where the hostage happened.
        // Elsewhere .NET imitates it with advisory locks of its own, and its File.Copy takes an
        // exclusive one on the target whatever the reader shares - so this only holds on Windows.
        if (!OperatingSystem.IsWindows())
            return;

        var dir = TempDir();
        try
        {
            var zip = Path.Combine(dir, "plate1.sky.zip");
            using (var archive = ZipFile.Open(zip, ZipArchiveMode.Create))
            using (var w = new StreamWriter(archive.CreateEntry("plate1.sky").Open()))
                w.Write(Document);
            var newer = Path.Combine(dir, "newer.sky.zip");
            File.Copy(zip, newer);

            using (var reading = SkylineDocumentXml.OpenDocument(zip))
            {
                Assert.True(reading.ReadByte() >= 0);
                File.Copy(newer, zip, overwrite: true);
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// A metadata file that is not there stops the run. Skipped, it typed every replicate of its
    /// document by name instead, with nothing said.
    /// </summary>
    [Fact]
    public void AMissingMetadataFile_IsRefused_NotSkipped()
    {
        var dir = TempDir();
        try
        {
            var ex = Assert.Throws<FileNotFoundException>(
                () => ReplicateMetadata.TryLoad(new[] { Path.Combine(dir, "plate1.sky") }));
            Assert.Contains("Replicate metadata file not found", ex.Message, StringComparison.Ordinal);
            Assert.Throws<FileNotFoundException>(() => ReplicateMetadata.TryLoad(Path.Combine(dir, "plate1.csv")));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Theory]
    [InlineData("doc.sky", true)]
    [InlineData("DOC.SKY.ZIP", true)]
    [InlineData("doc.replicates.csv", false)]
    [InlineData("doc.skyd", false)]
    [InlineData("", false)]
    public void IsSkylineDocument_GoesByExtension(string path, bool expected) =>
        Assert.Equal(expected, SkylineReplicateTable.IsSkylineDocument(path));
}
