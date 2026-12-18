using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Xml;

namespace SkylinePrism.Core.IO;

/// <summary>
/// A Skyline document's Replicates table - every replicate's Sample Type, Analyte Concentration, Batch
/// Name, Sample Dilution Factor and replicate annotation values - read straight from the document, so
/// <c>prism run -m document.sky</c> needs no report exported first.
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
/// header. The elements are read by <see cref="SkylineDocumentXml"/>, which the tool's
/// <c>SkyDocumentInfo</c> uses too.</para>
/// <para>The output is the CSV the tool's per-document Replicates report would have held, so
/// <see cref="ReplicateMetadata"/> parses it with exactly the code that parses an exported report:
/// the same columns (Replicate, Sample Type, Analyte Concentration, then each annotation under its plain
/// name), Sample Type in Skyline's display spelling, and each value as Skyline's report shows it rather
/// than as the document stores it. Two differences, both stated where the file is described
/// (docs/output_files.md): Batch Name and Sample Dilution Factor are added when any replicate sets them
/// (the tool's report leaves both out; a constant column of Skyline's defaults would only crowd the
/// Group-by list), and a calculated annotation is left out, because Skyline stores no values for one
/// (<see cref="Table.CalculatedAnnotations"/>).</para>
/// </remarks>
public static class SkylineReplicateTable
{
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
        && (path!.EndsWith(".sky", StringComparison.OrdinalIgnoreCase) || SkylineDocumentXml.IsArchive(path));

    /// <summary>One replicate, with each value as Skyline's Replicates report would show it.</summary>
    public sealed record Replicate(
        string Name, string SampleType, string BatchName, string AnalyteConcentration,
        string SampleDilutionFactor, IReadOnlyDictionary<string, string> Annotations);

    /// <summary>The document's replicates and its replicate annotations, in document order.</summary>
    /// <param name="AnnotationNames">The annotations carried as columns.</param>
    /// <param name="Replicates">Every replicate.</param>
    /// <param name="CalculatedAnnotations">Replicate annotations Skyline computes from an expression and
    /// stores no values for, so they are not columns here. Named so a caller can say they were left
    /// out: a column silently missing is the failure this class exists to end.</param>
    public sealed record Table(
        IReadOnlyList<string> AnnotationNames, IReadOnlyList<Replicate> Replicates,
        IReadOnlyList<string> CalculatedAnnotations);

    /// <summary>
    /// Read the replicates of a <c>.sky</c>, or of the document inside a <c>.sky.zip</c>.
    /// </summary>
    /// <exception cref="FileNotFoundException">The file does not exist.</exception>
    /// <exception cref="InvalidDataException">It is not a Skyline document, or not an archive holding exactly one.</exception>
    /// <exception cref="XmlException">It is not XML.</exception>
    public static Table Read(string path)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException($"Skyline document not found: {path}", path);

        using var stream = SkylineDocumentXml.OpenDocument(path);
        return Read(stream, path);
    }

    /// <summary>
    /// The table as the lines of the CSV the Replicates report would have held: a header of the
    /// built-in columns then each annotation, and one quoted-as-needed row per replicate.
    /// </summary>
    public static string[] ReadCsvLines(string path) => ToCsvLines(Read(path));

    /// <summary><see cref="ReadCsvLines"/> over a table already read.</summary>
    public static string[] ToCsvLines(Table table)
    {
        // The optional built-ins only when some replicate sets them - see the class remarks.
        var withBatch = table.Replicates.Any(r => r.BatchName.Length > 0);
        var withDilution = table.Replicates.Any(r => !IsDefaultDilution(r.SampleDilutionFactor));

        var header = new List<string> { "Replicate", "SampleType", "AnalyteConcentration" };
        if (withBatch)
            header.Add("BatchName");
        if (withDilution)
            header.Add("SampleDilutionFactor");
        // An annotation spelled like a built-in column keeps its own column, as Skyline's export would
        // give it - ReplicateMetadata's Sample Type detection already tells such a pair apart.
        header.AddRange(table.AnnotationNames);

        var lines = new List<string>(table.Replicates.Count + 1) { string.Join(",", header.Select(CsvLine.Quote)) };
        foreach (var r in table.Replicates)
        {
            var cells = new List<string> { r.Name, r.SampleType, r.AnalyteConcentration };
            if (withBatch)
                cells.Add(r.BatchName);
            if (withDilution)
                cells.Add(r.SampleDilutionFactor);
            cells.AddRange(table.AnnotationNames.Select(a => r.Annotations.GetValueOrDefault(a, string.Empty)));
            lines.Add(string.Join(",", cells.Select(CsvLine.Quote)));
        }
        return lines.ToArray();
    }

    private static bool IsDefaultDilution(string value) =>
        double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var d) && d == 1.0;

    private static Table Read(Stream stream, string path)
    {
        using var reader = XmlReader.Create(stream, SkylineDocumentXml.ReaderSettings());

        var definitions = new List<SkylineDocumentXml.AnnotationDefinition>();
        var elements = new List<SkylineDocumentXml.ReplicateElement>();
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
                    // Only a DEFINITION reaches this loop; the values inside a <replicate> are read with it.
                    if (SkylineDocumentXml.ReadReplicateAnnotationDefinition(reader) is { } definition
                        && definitions.All(d => !d.Name.Equals(definition.Name, StringComparison.Ordinal)))
                        definitions.Add(definition);
                    break;

                case "replicate":
                    elements.Add(SkylineDocumentXml.ReadReplicate(reader));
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

        var carried = definitions.Where(d => !d.IsCalculated).ToList();
        var replicates = elements.Select(e => AsReported(e, carried)).ToList();
        return new Table(
            carried.Select(d => d.Name).ToList(), replicates,
            definitions.Where(d => d.IsCalculated).Select(d => d.Name).ToList());
    }

    /// <summary>
    /// A replicate's values as Skyline's Replicates report shows them, from what the document stores.
    /// </summary>
    private static Replicate AsReported(
        SkylineDocumentXml.ReplicateElement e, IReadOnlyList<SkylineDocumentXml.AnnotationDefinition> carried)
    {
        // Skyline omits each attribute that holds its default (ChromatogramSet.WriteXml): no sample_type
        // is Unknown, no dilution factor is 1, no concentration or batch is empty.
        var sampleType = string.IsNullOrEmpty(e.SampleTypeCode)
            ? "Unknown"
            : SampleTypeDisplay.GetValueOrDefault(e.SampleTypeCode!, e.SampleTypeCode!);

        var annotations = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var d in carried)
        {
            var stored = e.Annotations.GetValueOrDefault(d.Name, string.Empty);
            // A true/false annotation is stored only when checked, and then as the annotation's own NAME
            // (AnnotationDef.ToPersistedString); the report exports the bool, True or False. Copying the
            // stored text gave a checked replicate the annotation's name and every unchecked one
            // nothing, so a contrast on it lost its "False" arm.
            annotations[d.Name] = d.IsTrueFalse
                ? (string.IsNullOrEmpty(stored) ? bool.FalseString : bool.TrueString)
                : stored;
        }

        return new Replicate(
            e.Name, sampleType, e.BatchName ?? string.Empty, e.AnalyteConcentration ?? string.Empty,
            e.SampleDilutionFactor ?? "1", annotations);
    }
}
