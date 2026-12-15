using System.Text.Json;

namespace SkylinePrism.Core.Remote;

/// <summary>
/// Turns the remote entries of a list of PRISM inputs - http(s) URLs of Skyline documents on
/// Panorama, and <c>.skyp</c> pointers - into the report and metadata files the pipeline reads,
/// leaving every other input as it is and in its place.
/// </summary>
public static class RemoteInputs
{
    /// <summary>The folder of the output directory the exported reports are written to.</summary>
    public const string FolderName = "remote_documents";

    /// <summary>
    /// The inputs with each remote one replaced by its exported report, and the metadata file each of
    /// those was given, in input order. Inputs that are not remote produce no metadata file.
    /// </summary>
    /// <param name="inputs">The inputs as given: report files, URLs, <c>.skyp</c> files.</param>
    /// <param name="outputDir">The run's output directory; the exports go in its <see cref="FolderName"/>.</param>
    /// <param name="log">Progress.</param>
    /// <param name="exporter">Settable for tests.</param>
    public static (List<string> Inputs, List<string?> MetadataFiles) Resolve(IReadOnlyList<string> inputs,
        string outputDir, Action<string> log, RemoteDocumentExporter? exporter = null,
        CancellationToken cancellationToken = default)
    {
        exporter ??= new RemoteDocumentExporter();
        // Every local report's name is taken before any remote document is labelled, whatever the
        // order of the inputs: the merge takes each input's batch from its file name, so a document
        // labelled like a report listed after it would merge with it into one batch.
        var labels = new HashSet<string>(
            inputs.Where(i => !RemoteSkyDocument.IsRemote(i)).Select(Path.GetFileNameWithoutExtension)!,
            StringComparer.OrdinalIgnoreCase);
        var resolved = new List<string>(inputs.Count);
        var metadata = new List<string?>(inputs.Count);
        foreach (var input in inputs)
        {
            if (!RemoteSkyDocument.IsRemote(input))
            {
                resolved.Add(input);
                metadata.Add(null);
                continue;
            }
            var label = UniqueLabel(RemoteSkyDocument.StemOf(input), labels);
            log($"PRISM: reading the Skyline document {input}");
            var export = exporter.Export(input, Path.Combine(outputDir, FolderName), label, log, cancellationToken);
            resolved.Add(export.ReportPath);
            metadata.Add(export.MetadataPath);
        }
        return (resolved, metadata);
    }

    /// <summary>
    /// The metadata files of a run with remote documents. The pipeline pairs metadata files with
    /// inputs by position whenever there is one per input, and keys each file's replicates by its own
    /// document - what keeps a reference injection named alike in every plate apart. That happens
    /// exactly when there is one -m file per local report, so the list is then laid out in input
    /// order: each document's own file at its place, the -m files at the local reports' places in the
    /// order given, as a run of local reports alone pairs them. With any other count nothing is paired
    /// and every file is keyed by replicate name, so the order does not matter.
    /// </summary>
    /// <param name="remoteMetadata">Per input: the document's metadata file, or null for a local report.</param>
    /// <param name="given">The -m files.</param>
    public static List<string> MetadataInInputOrder(IReadOnlyList<string?> remoteMetadata, IReadOnlyList<string> given)
    {
        var localCount = remoteMetadata.Count(m => m is null);
        if (given.Count != localCount)
            return [.. given, .. remoteMetadata.OfType<string>()];
        var next = 0;
        return remoteMetadata.Select(m => m ?? given[next++]).ToList();
    }

    /// <summary>
    /// The remote document a report was exported from, when <paramref name="path"/> is one this class
    /// wrote and finished; otherwise <paramref name="path"/> itself. A run repeated from its
    /// parameters.json names the exported report, which alone has lost the document's metadata, so
    /// the repeat reads the document again (one request when it is unchanged and the export is still
    /// there, as it is when the repeat writes to the same directory).
    /// </summary>
    public static string SourceOf(string path)
    {
        try
        {
            var stamp = Path.ChangeExtension(path, ".remote.json");
            if (!File.Exists(stamp))
                return path;
            using var json = JsonDocument.Parse(File.ReadAllText(stamp));
            return json.RootElement.TryGetProperty("Source", out var source)
                   && source.GetString() is { } url && RemoteSkyDocument.TryParseUrl(url, out _)
                ? url
                : path;
        }
        catch (Exception)
        {
            // Unreadable: the report is still a report
            return path;
        }
    }

    /// <summary>A file-safe batch label no other input has.</summary>
    private static string UniqueLabel(string stem, HashSet<string> used)
    {
        var invalid = Path.GetInvalidFileNameChars();
        var baseLabel = new string(stem.Trim().Select(c => invalid.Contains(c) ? '_' : c).ToArray());
        if (baseLabel.Length == 0)
            baseLabel = "batch";
        var label = baseLabel;
        for (var n = 2; !used.Add(label); n++)
            label = $"{baseLabel}_{n}";
        return label;
    }
}
