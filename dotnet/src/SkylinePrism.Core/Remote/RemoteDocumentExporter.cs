using System.Text;
using pwiz.SkylineAlgorithms.Formats.Sky;
using SkylinePrism.Core.Pipeline;

namespace SkylinePrism.Core.Remote;

/// <summary>What <see cref="RemoteDocumentExporter.Export"/> wrote.</summary>
/// <param name="ReportPath">The transition report, as Parquet.</param>
/// <param name="MetadataPath">The replicate metadata CSV.</param>
/// <param name="Label">The batch label the files are named after.</param>
/// <param name="Reused">The files of an earlier export were kept, the document being unchanged.</param>
public sealed record RemoteExport(string ReportPath, string MetadataPath, string Label, bool Reused);

/// <summary>
/// Writes the two files PRISM takes from a Skyline document - the PRISM transition report and the
/// replicate metadata - for a document on a web server, without Skyline and without downloading the
/// archive: <see cref="RemoteSkyDocument"/> reads just the <c>.sky</c>, once, and both files come from
/// that one pass. Runs on Windows, Linux and macOS.
/// <para>
/// The files have the names and columns the Skyline exporters give them, <c>&lt;label&gt;.parquet</c>
/// and <c>&lt;label&gt;.metadata.csv</c>, so the merge treats a remote document exactly as it treats one
/// Skyline exported. The metadata carries the replicate name, sample type and the replicate
/// annotations; not Skyline's batch name or analyte concentration, which the reader does not read yet.
/// </para>
/// </summary>
public sealed class RemoteDocumentExporter
{
    /// <summary>How to reach the server; <see cref="RemoteAccess.Default"/> unless a test says otherwise.</summary>
    public RemoteAccess Access { get; init; } = RemoteAccess.Default;

    /// <summary>
    /// Worker threads that make report rows. More than about four is slower: the thread reading the
    /// XML, not the workers, sets the pace.
    /// </summary>
    public int Threads { get; init; } = Math.Min(4, Environment.ProcessorCount);

    public int RowsPerGroup { get; init; } = TransitionReportWriter.DefaultRowsPerGroup;

    /// <param name="source">An http(s) URL of a <c>.sky.zip</c> or <c>.sky</c>, or a <c>.skyp</c> file.</param>
    /// <param name="outputDir">Where the two files go.</param>
    /// <param name="label">The batch label, which names the files; the merge reads it back from the name.</param>
    /// <param name="log">Progress, and what the download cost.</param>
    public RemoteExport Export(string source, string outputDir, string label, Action<string> log,
        CancellationToken cancellationToken = default) =>
        ExportAsync(source, outputDir, label, log, cancellationToken).GetAwaiter().GetResult();

    public async Task<RemoteExport> ExportAsync(string source, string outputDir, string label, Action<string> log,
        CancellationToken cancellationToken = default)
    {
        Directory.CreateDirectory(outputDir);
        var reportPath = Path.Combine(outputDir, label + ".parquet");
        var metadataPath = Path.Combine(outputDir, label + ".metadata.csv");

        using var document = RemoteSkyDocument.Open(source, Access, log);
        var stamp = new ExportStamp(document.Uri.AbsoluteUri, document.Length, PrismVersion.Current);
        var stampPath = Path.Combine(outputDir, label + ".remote.json");
        if (ExportStamp.Read(stampPath) == stamp && File.Exists(reportPath) && File.Exists(metadataPath))
        {
            log($"Reusing {Path.GetFileName(reportPath)}: {document.FileName} is unchanged on {document.Uri.Host} "
                + $"({document.Length:N0} bytes).");
            return new RemoteExport(reportPath, metadataPath, label, Reused: true);
        }
        // Gone before anything is rewritten, so a stopped export is never mistaken for a finished one
        File.Delete(stampPath);

        log(document.SkyEntry is { } entry
            ? $"Reading {entry.Name} ({entry.CompressedSize:N0} bytes compressed) from {document.FileName} "
              + $"({document.Length:N0} bytes) on {document.Uri.Host}; the rest of the archive is not downloaded."
            : $"Reading {document.FileName} ({document.Length:N0} bytes) from {document.Uri.Host}.");

        using var reader = new SkyDocumentReader(document.OpenSky());
        var settings = reader.Settings;
        // From the header, which precedes every peptide, so it is written before the long part starts.
        WriteMetadata(metadataPath, settings);
        log($"{settings.Replicates.Count} replicate(s); annotations: "
            + (settings.ReplicateAnnotationNames.Any() ? string.Join(", ", settings.ReplicateAnnotationNames) : "(none)"));

        // Written under another name and moved into place only when complete, so a stopped or failed
        // export never leaves a report that looks finished.
        var partialPath = reportPath + ".partial";
        long rows;
        try
        {
            await using (var output = new FileStream(partialPath, FileMode.Create, FileAccess.Write, FileShare.Read))
            {
                var writer = await TransitionReportWriter.CreateAsync(output, TransitionReportColumns.Prism, RowsPerGroup);
                await using (writer)
                {
                    await foreach (var peptideRows in TransitionReportReader.ReadPeptideRowsAsync(reader, Threads, cancellationToken))
                    {
                        foreach (var row in peptideRows)
                            await writer.AddAsync(row);
                    }
                }
                rows = writer.RowsWritten;
            }
            File.Move(partialPath, reportPath, overwrite: true);
        }
        catch
        {
            TryDelete(partialPath);
            throw;
        }
        stamp.Write(stampPath);
        log($"Wrote {rows:N0} rows to {reportPath}: {document.Statistics}.");
        return new RemoteExport(reportPath, metadataPath, label, Reused: false);
    }

    /// <summary>
    /// The replicate metadata as Skyline's invariant CSV export of the PRISM-Replicates report would
    /// write it: Replicate, SampleType, then one column per replicate annotation, headed by its name.
    /// </summary>
    internal static void WriteMetadata(string path, SkyDocumentSettings settings)
    {
        var annotations = settings.ReplicateAnnotationNames.ToList();
        var csv = new StringBuilder();
        AppendLine(csv, new[] { "Replicate", "SampleType" }.Concat(annotations));
        foreach (var replicate in settings.Replicates)
        {
            AppendLine(csv, new[] { replicate.Name, SampleTypeCaption(replicate.SampleType) }
                .Concat(annotations.Select(a => replicate.Annotations.TryGetValue(a, out var v) ? v : "")));
        }
        File.WriteAllText(path, csv.ToString(), new UTF8Encoding(false));
    }

    /// <summary>
    /// A sample type as the document stores it ("qc", "double_blank", or none) to the caption
    /// Skyline's export writes, which is what <see cref="IO.ReplicateMetadata"/> reads.
    /// </summary>
    internal static string SampleTypeCaption(string? sampleType) => sampleType switch
    {
        null or "" or "unknown" => "Unknown",
        "standard" => "Standard",
        "qc" => "Quality Control",
        "solvent" => "Solvent",
        "blank" => "Blank",
        "double_blank" => "Double Blank",
        _ => sampleType,
    };

    private static void AppendLine(StringBuilder csv, IEnumerable<string?> fields)
    {
        csv.AppendJoin(',', fields.Select(Quote));
        csv.Append("\r\n");
    }

    private static string Quote(string? field)
    {
        field ??= "";
        return field.IndexOfAny([',', '"', '\r', '\n']) < 0
            ? field
            : "\"" + field.Replace("\"", "\"\"") + "\"";
    }

    /// <summary>
    /// What an export was made from, written beside it once it is complete. A later export of the same
    /// label reuses the files when the server's file has the same length and PRISM the same version.
    /// Length is what changes when a document is replaced on Panorama; LabKey's ETags are weak and
    /// it refuses HEAD to anonymous readers, so there is nothing better to compare without reading.
    /// </summary>
    private sealed record ExportStamp(string Source, long Length, string PrismVersion)
    {
        public static ExportStamp? Read(string path)
        {
            try
            {
                return File.Exists(path)
                    ? System.Text.Json.JsonSerializer.Deserialize<ExportStamp>(File.ReadAllText(path))
                    : null;
            }
            catch (Exception)
            {
                // Unreadable is the same as absent: export again
                return null;
            }
        }

        public void Write(string path) =>
            File.WriteAllText(path, System.Text.Json.JsonSerializer.Serialize(this,
                new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
    }

    /// <summary>Removes a partial report; one that cannot be removed now is overwritten by the next export.</summary>
    private static void TryDelete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (Exception)
        {
            // The export's own error is the one to report
        }
    }
}
