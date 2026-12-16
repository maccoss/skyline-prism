using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Xml;

namespace SkylinePrism.Core.IO;

/// <summary>
/// A Skyline document's Replicates table - every replicate's Sample Type, Batch Name, Analyte
/// Concentration, Sample Dilution Factor and replicate annotation values - read straight from the
/// document, so <c>prism run -m document.sky</c> needs no report exported first.
/// </summary>
/// <remarks>
/// <para>Why it exists: the CLI's only way to get replicate metadata was a Replicates report exported
/// with SkylineCmd, and the report definition PRISM ships (<c>Skyline-PRISM-Replicates.skyr</c>) can
/// name only the built-in columns - annotation columns differ from document to document. A scripted run
/// that exported it got a sample_metadata.csv with none of the study's annotations (subject, group,
/// timepoint...), although the document carried every one of them, and nothing said so. The tool never
/// had the problem: it builds the report per document (<c>ReplicatesReportBuilder</c>). Reading the
/// document here gives the CLI the same columns without a Skyline installation at all.</para>
/// <para>Everything needed lives in <c>&lt;settings_summary&gt;</c>, before the protein list, so a
/// multi-gigabyte document - or the document entry of a <c>.sky.zip</c>, read in place - costs only its
/// header. The same reading as the tool's <c>SkyDocumentInfo</c>; that class lives in the
/// Windows-only Skyline project, which the cross-platform CLI cannot reference.</para>
/// <para>The output is the CSV the Replicates report would have held - built-in columns under the
/// report's own names, Sample Type in Skyline's display spelling, each annotation under its plain name
/// - so <see cref="ReplicateMetadata"/> parses it with exactly the code that parses an exported report,
/// and a run given the document and a run given its report produce the same sample_metadata.csv.</para>
/// </remarks>
public static class SkylineReplicateTable
{
    /// <summary>Skyline's shared-document archive extension.</summary>
    private const string ArchiveExtension = ".sky.zip";

    /// <summary>
    /// The built-in columns, in the order and under the names of the report PRISM ships
    /// (<c>Skyline-PRISM-Replicates.skyr</c>), so either source yields the same sample_metadata.csv.
    /// </summary>
    private static readonly string[] BuiltInColumns =
        { "Replicate", "SampleType", "BatchName", "AnalyteConcentration", "SampleDilutionFactor" };

    /// <summary>
    /// Skyline's stored sample-type codes (<c>SampleType.Name</c>) to the display names its Replicates
    /// report exports and <see cref="ReplicateMetadata.MapSampleType"/> reads.
    /// </summary>
    private static readonly Dictionary<string, string> SampleTypeDisplay = new(StringComparer.OrdinalIgnoreCase)
    {
        ["unknown"] = "Unknown",
        ["standard"] = "Standard",
        ["qc"] = "Quality Control",
        ["solvent"] = "Solvent",
        ["blank"] = "Blank",
        ["double_blank"] = "Double Blank",
    };

    /// <summary>Whether <paramref name="path"/> names a Skyline document (<c>.sky</c> or <c>.sky.zip</c>), by extension.</summary>
    public static bool IsSkylineDocument(string? path) =>
        !string.IsNullOrWhiteSpace(path)
        && (path!.EndsWith(".sky", StringComparison.OrdinalIgnoreCase)
            || path.EndsWith(ArchiveExtension, StringComparison.OrdinalIgnoreCase));

    /// <summary>One replicate, as the document records it.</summary>
    public sealed record Replicate(
        string Name, string SampleType, string BatchName, string AnalyteConcentration,
        string SampleDilutionFactor, IReadOnlyDictionary<string, string> Annotations);

    /// <summary>The document's replicates and its replicate annotation names, in document order.</summary>
    public sealed record Table(IReadOnlyList<string> AnnotationNames, IReadOnlyList<Replicate> Replicates);

    /// <summary>
    /// Read the replicates of a <c>.sky</c>, or of the document inside a <c>.sky.zip</c>.
    /// </summary>
    /// <exception cref="FileNotFoundException">The file does not exist.</exception>
    /// <exception cref="InvalidDataException">It is not a Skyline document, or an archive holding exactly one.</exception>
    public static Table Read(string path)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException($"Skyline document not found: {path}", path);

        if (!path.EndsWith(ArchiveExtension, StringComparison.OrdinalIgnoreCase))
        {
            using var stream = new FileStream(
                path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            return Read(stream, path);
        }

        using var archive = ZipFile.OpenRead(path);
        // The rule the tool applies (SharedDocumentArchive.FindDocumentEntry): one .sky, at most two
        // folders deep. Anything else is ambiguous, and guessing would read another document's samples.
        var candidates = archive.Entries
            .Where(e => e.FullName.EndsWith(".sky", StringComparison.OrdinalIgnoreCase)
                        && e.FullName.Count(c => c is '/' or '\\') <= 2)
            .ToList();
        if (candidates.Count != 1)
            throw new InvalidDataException(
                $"'{Path.GetFileName(path)}' contains {(candidates.Count == 0 ? "no" : candidates.Count.ToString())} "
                + "Skyline documents (.sky); a shared document archive holds exactly one.");
        using var entry = candidates[0].Open();
        return Read(entry, path);
    }

    /// <summary>
    /// The table as the lines of the CSV the Replicates report would have held: a header of the
    /// built-in columns then each annotation, and one quoted-as-needed row per replicate.
    /// </summary>
    public static string[] ReadCsvLines(string path) => ToCsvLines(Read(path));

    /// <summary><see cref="ReadCsvLines"/> over a table already read.</summary>
    public static string[] ToCsvLines(Table table)
    {
        // An annotation spelled like a built-in column keeps its own column, as Skyline's export would
        // give it - ReplicateMetadata's Sample Type detection already tells such a pair apart.
        var header = BuiltInColumns.Concat(table.AnnotationNames).ToList();
        var lines = new List<string>(table.Replicates.Count + 1) { string.Join(",", header.Select(CsvLine.Quote)) };
        foreach (var r in table.Replicates)
        {
            var cells = new List<string>
            {
                r.Name, r.SampleType, r.BatchName, r.AnalyteConcentration, r.SampleDilutionFactor,
            };
            cells.AddRange(table.AnnotationNames.Select(a => r.Annotations.GetValueOrDefault(a, string.Empty)));
            lines.Add(string.Join(",", cells.Select(CsvLine.Quote)));
        }
        return lines.ToArray();
    }

    private static Table Read(Stream stream, string path)
    {
        var settings = new XmlReaderSettings
        {
            IgnoreComments = true,
            IgnoreWhitespace = true,
            DtdProcessing = DtdProcessing.Prohibit, // never fetch or expand entities from a user's file
            XmlResolver = null,
        };
        using var reader = XmlReader.Create(stream, settings);

        var annotationNames = new List<string>();
        var replicates = new List<Replicate>();
        var sawRoot = false;

        while (reader.Read())
        {
            if (reader.NodeType == XmlNodeType.EndElement && reader.LocalName == "settings_summary")
                break; // everything needed precedes the protein list
            if (reader.NodeType != XmlNodeType.Element)
                continue;

            switch (reader.LocalName)
            {
                case "srm_settings":
                    sawRoot = true;
                    break;

                case "annotation":
                    // Here only a DEFINITION (in <data_settings>), which is what carries "targets"; the
                    // values inside a <replicate> are consumed by ReadReplicate and never reach this loop.
                    var name = reader.GetAttribute("name");
                    var targets = reader.GetAttribute("targets");
                    if (!string.IsNullOrWhiteSpace(name) && targets is not null && TargetsReplicate(targets)
                        && !annotationNames.Contains(name!, StringComparer.Ordinal))
                        annotationNames.Add(name!);
                    break;

                case "replicate":
                    replicates.Add(ReadReplicate(reader));
                    break;

                case "protein":
                case "peptide_list":
                    // A document with no <settings_summary> would otherwise be read to the end.
                    goto done;
            }
        }

    done:
        if (!sawRoot)
            throw new InvalidDataException(
                $"{Path.GetFileName(path)} is not a Skyline document (no <srm_settings> root element).");
        return new Table(annotationNames, replicates);
    }

    // "protein, peptide, replicate, precursor_result": match the entry exactly, or "precursor_result"
    // and "transition_result" would count as replicate annotations.
    private static bool TargetsReplicate(string targets) => targets
        .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
        .Any(t => t.Equals("replicate", StringComparison.OrdinalIgnoreCase));

    // Positioned on <replicate>; leaves the reader on </replicate> (or on the element when it is empty),
    // so the caller's next Read() lands on the following node.
    private static Replicate ReadReplicate(XmlReader reader)
    {
        var name = reader.GetAttribute("name") ?? string.Empty;
        // Skyline omits each attribute that holds its default (ChromatogramSet.WriteXml): no sample_type
        // is Unknown, no dilution factor is 1, no concentration or batch is empty.
        var code = reader.GetAttribute("sample_type");
        var sampleType = string.IsNullOrEmpty(code)
            ? "Unknown"
            : SampleTypeDisplay.GetValueOrDefault(code!, code!);
        var batch = reader.GetAttribute("batch_name") ?? string.Empty;
        var concentration = reader.GetAttribute("analyte_concentration") ?? string.Empty;
        var dilution = reader.GetAttribute("sample_dilution_factor") ?? "1";
        var annotations = new Dictionary<string, string>(StringComparer.Ordinal);

        if (!reader.IsEmptyElement)
        {
            var depth = reader.Depth;
            reader.Read();
            while (!reader.EOF)
            {
                if (reader.NodeType == XmlNodeType.EndElement && reader.Depth == depth
                    && reader.LocalName == "replicate")
                    break;

                // Only the replicate's OWN annotations, never one nested deeper (a sample file's).
                if (reader.NodeType == XmlNodeType.Element && reader.LocalName == "annotation"
                    && reader.Depth == depth + 1)
                {
                    var annName = reader.GetAttribute("name");
                    string value;
                    if (reader.IsEmptyElement)
                    {
                        value = string.Empty;
                        reader.Read();
                    }
                    else
                    {
                        // Consumes through </annotation> and lands on the next node: no further Read(),
                        // or an annotation that is the replicate's last child would swallow </replicate>.
                        value = reader.ReadElementContentAsString();
                    }
                    if (!string.IsNullOrWhiteSpace(annName))
                        annotations[annName!] = value;
                    continue;
                }

                reader.Read();
            }
        }

        return new Replicate(name, sampleType, batch, concentration, dilution, annotations);
    }
}
