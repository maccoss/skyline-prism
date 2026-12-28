using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using SkylinePrism.Core.DifferentialAnalysis;

namespace SkylinePrism.Core.IO;

/// <summary>
/// Per-replicate sample annotations parsed from Skyline's built-in Replicates report
/// (invariant CSV). Maps the replicate name -> PRISM sample type (Skyline "Standard"
/// -> reference, "Quality Control" -> qc, else experimental) and -> batch (from a Batch
/// annotation column when present). Column detection is tolerant of naming variants.
/// </summary>
public sealed class ReplicateMetadata
{
    /// <summary>
    /// The separator DuckDbMerge uses to build "&lt;replicate&gt;__@__&lt;batch&gt;" sample IDs. When several
    /// documents are merged, the batch part is the source-document label, so the sample ID doubles as the
    /// document-qualified replicate key.
    /// </summary>
    public const string SampleIdSeparator = "__@__";

    public Dictionary<string, string> TypeByReplicate { get; } = new(StringComparer.Ordinal);
    public Dictionary<string, string> BatchByReplicate { get; } = new(StringComparer.Ordinal);

    /// <summary>
    /// Same annotations keyed by the DOCUMENT-QUALIFIED replicate ("&lt;replicate&gt;__@__&lt;document&gt;"),
    /// populated when <see cref="TryLoad(IReadOnlyList{string}, Action{string}, string, string, IReadOnlyList{string})"/>
    /// is given per-file document labels. Reference/QC injections routinely carry the SAME replicate name in
    /// every plate's document, so the unqualified maps above would silently let the last file win - collapsing
    /// two documents into one batch and overwriting sample types. These qualified entries take precedence.
    /// </summary>
    public Dictionary<string, string> TypeBySampleId { get; } = new(StringComparer.Ordinal);
    public Dictionary<string, string> BatchBySampleId { get; } = new(StringComparer.Ordinal);

    /// <summary>
    /// Every OTHER column of the report, verbatim: replicate -> column name -> value. PRISM interprets
    /// three things (replicate, sample type, batch) and used to discard the rest, but the rest is the
    /// study - Subject, Timepoint, responder status, days between draws - and the run's outputs are
    /// where an analyst goes looking for it. Carried through untouched, names and values as exported,
    /// so a downstream join does not depend on PRISM having understood the annotation.
    /// </summary>
    public Dictionary<string, Dictionary<string, string>> ValuesByReplicate { get; } =
        new(StringComparer.Ordinal);

    /// <summary>The same, keyed by document-qualified sample ID; takes precedence (see above).</summary>
    public Dictionary<string, Dictionary<string, string>> ValuesBySampleId { get; } =
        new(StringComparer.Ordinal);

    /// <summary>
    /// Column names in report order, unioned across metadata files, excluding the replicate-name column
    /// (that is the sample itself). The header order of the extra columns written to sample_metadata.csv.
    /// </summary>
    public List<string> ColumnNames { get; } = new();

    /// <summary>Annotation values for a merged sample ID: the document-qualified entry wins.</summary>
    public IReadOnlyDictionary<string, string>? ValuesFor(string sampleId, string replicate)
        => ValuesBySampleId.GetValueOrDefault(sampleId) ?? ValuesByReplicate.GetValueOrDefault(replicate);

    public bool HasTypes => TypeByReplicate.Count > 0 || TypeBySampleId.Count > 0;
    public bool HasBatches => BatchByReplicate.Count > 0 || BatchBySampleId.Count > 0;

    /// <summary>Document-qualified key for a replicate, matching the merged "Sample ID" column.</summary>
    public static string QualifiedKey(string replicate, string documentLabel)
        => replicate + SampleIdSeparator + documentLabel;

    /// <summary>
    /// Sample type for a merged sample ID, or null when it has none and the name patterns decide.
    ///
    /// <para>When the replicate's own document lists it in a file that has the column, that row settles it,
    /// even unset. Falling back to the bare replicate name there took the value from a same-named replicate
    /// in ANOTHER document: a plate whose "Pool_01" was never typed got the type of a different plate's
    /// "Pool_01", and the name patterns were never tried. The bare name is still the answer when the
    /// documents are unknown (one metadata file for several inputs), when the sample is missing from its
    /// own file, and when that file has no such column, or nothing in it while another file covers all of
    /// its replicates - one file of types and one of batches for the whole cohort, say.</para>
    /// </summary>
    public string? TypeFor(string sampleId, string replicate)
        => _typeSettled.Contains(sampleId)
            ? TypeBySampleId.GetValueOrDefault(sampleId)
            : TypeByReplicate.GetValueOrDefault(replicate);

    /// <summary>Batch for a merged sample ID, by the same rule as <see cref="TypeFor"/>.</summary>
    public string? BatchFor(string sampleId, string replicate)
        => _batchSettled.Contains(sampleId)
            ? BatchBySampleId.GetValueOrDefault(sampleId)
            : BatchByReplicate.GetValueOrDefault(replicate);

    /// <summary>Whether any batch annotation applies to this sample, by the same rule as <see cref="TypeFor"/>.</summary>
    public bool HasBatchFor(string sampleId, string replicate) => BatchFor(sampleId, replicate) is not null;

    // Whether this file has the column at all, and - once documents are merged - the sample IDs whose own
    // document's file has it. See TypeFor.
    private bool _hasTypeColumn;
    private bool _hasBatchColumn;
    private readonly HashSet<string> _typeSettled = new(StringComparer.Ordinal);
    private readonly HashSet<string> _batchSettled = new(StringComparer.Ordinal);

    /// <summary>
    /// Handle and report the replicates whose own document leaves the type or batch unset while a same-named
    /// one in another document has it - which is what annotating the pools in one plate's document only
    /// looks like. The type is left to the name patterns, except a blank's, which they cannot give: it would
    /// count as a study sample. The batch is the one every other replicate in the document has, if there is
    /// one. Otherwise it stays unset, and the sample goes in the batch named after its document, with any
    /// others there that have none.
    /// </summary>
    private void ResolveValuesSetOnlyElsewhere(Action<string>? log)
    {
        var untyped = SetOnlyElsewhere(_typeSettled, TypeBySampleId, TypeByReplicate);
        var typesElsewhere = TypeBySampleId.ToLookup(
            kv => kv.Key[..SeparatorIndex(kv.Key)], kv => kv.Value, StringComparer.Ordinal);
        var blanks = untyped
            .Where(id => typesElsewhere[id[..SeparatorIndex(id)]].DefaultIfEmpty("").All(t => t == "blank"))
            .ToList();
        foreach (var id in blanks)
            TypeBySampleId[id] = "blank";
        untyped = untyped.Except(blanks, StringComparer.Ordinal).ToList();
        if (blanks.Count > 0)
            log?.Invoke(Warning(blanks, "sample type")
                + " It is a blank there, so they are taken as blanks too; set the sample type in each document "
                + "to change that.");
        if (untyped.Count > 0)
            log?.Invoke(Warning(untyped, "sample type")
                + " They are typed by the sample name patterns; set the sample type in each document to change that.");

        var unbatched = SetOnlyElsewhere(_batchSettled, BatchBySampleId, BatchByReplicate);
        // Null for a replicate with no batch in any document: those go in the document's own batch, so the
        // document does not have just one.
        var batchesByDocument = _batchSettled.Except(unbatched, StringComparer.Ordinal)
            .GroupBy(DocumentOf, id => BatchBySampleId.GetValueOrDefault(id), StringComparer.Ordinal)
            .ToDictionary(g => g.Key, g => g.Distinct(StringComparer.Ordinal).ToList(), StringComparer.Ordinal);
        var filled = new List<string>();
        var left = new List<string>();
        foreach (var id in unbatched)
        {
            if (batchesByDocument.GetValueOrDefault(DocumentOf(id)) is [{ } only])
            {
                BatchBySampleId[id] = only;
                filled.Add(id);
            }
            else
            {
                left.Add(id);
            }
        }
        if (filled.Count > 0)
            log?.Invoke(Warning(filled, "batch") + " They are put in the batch the rest of their document has.");
        if (left.Count > 0)
            log?.Invoke(Warning(left, "batch")
                + " Their document does not give one batch to use, so they go in a batch named after the "
                + "document, which ComBat cannot correct if it holds only one sample; set the batch in each "
                + "document to change that.");

        static string Warning(IReadOnlyList<string> ids, string what)
            => $"Replicates metadata: WARNING - {ids.Count} replicate(s) have no {what} in their own document, "
               + $"though a replicate of the same name in another document has one ({NamePreview.Of(ids, 3)}).";
    }

    private static List<string> SetOnlyElsewhere(
        HashSet<string> settled, Dictionary<string, string> own, Dictionary<string, string> anyDocument)
        => settled
            .Where(id => !own.ContainsKey(id) && anyDocument.ContainsKey(id[..SeparatorIndex(id)]))
            .OrderBy(id => id, StringComparer.Ordinal)
            .ToList();

    private static string DocumentOf(string sampleId)
        => sampleId[(SeparatorIndex(sampleId) + SampleIdSeparator.Length)..];

    private static int SeparatorIndex(string sampleId)
        => sampleId.LastIndexOf(SampleIdSeparator, StringComparison.Ordinal);

    private static readonly string[] ReplicateCols = { "Replicate", "Replicate Name", "ReplicateName", "ReplicateLocator" };
    private static readonly string[] SampleTypeCols = { "Sample Type", "SampleType" };
    private static readonly string[] BatchCols = { "Batch", "Batch Name", "BatchName", "Batch Name Annotation" };

    /// <summary>
    /// Parse the exported Replicates report. The report's columns are variable (they depend on
    /// the document's annotation fields), so all headers are logged, Sample Type is auto-detected
    /// (standard built-in), and the batch/type columns may be named explicitly via
    /// <paramref name="batchColumn"/> / <paramref name="sampleTypeColumn"/> (case-insensitive).
    /// </summary>
    /// <summary>
    /// Load and merge several metadata files. Later files win on a duplicate bare replicate name, but when
    /// <paramref name="documentLabels"/> supplies a per-file source-document label (the same label
    /// <see cref="DuckDbMerge"/> uses to build the "Sample ID"), each file's rows are ALSO recorded under the
    /// document-qualified key, and those take precedence at lookup - so a replicate name reused across
    /// documents (every plate's "Ref_01") keeps its own document's sample type and batch.
    /// </summary>
    public static ReplicateMetadata? TryLoad(
        IReadOnlyList<string>? paths, Action<string>? log = null,
        string? sampleTypeColumn = null, string? batchColumn = null,
        IReadOnlyList<string>? documentLabels = null)
    {
        if (paths is null || paths.Count == 0)
            return null;
        if (documentLabels is not null && documentLabels.Count != paths.Count)
            throw new ArgumentException(
                "documentLabels must have the same length as paths.", nameof(documentLabels));

        var files = paths.Select(p => TryLoad(p, log, sampleTypeColumn, batchColumn)).ToList();
        ReplicateMetadata? merged = null;
        for (var i = 0; i < files.Count; i++)
        {
            var md = files[i];
            if (md is null)
                continue;

            // A column with nothing in it settles nothing when another file lists every one of these
            // replicates: that is two files for the whole cohort, and Skyline's report has a Sample Type
            // column even when the types are in the other one.
            var covered = files.Any(o => o is not null && !ReferenceEquals(o, md)
                && md.ValuesByReplicate.Keys.All(o.ValuesByReplicate.ContainsKey));
            var typesSettled = md._hasTypeColumn && (md.TypeByReplicate.Count > 0 || !covered);
            var batchesSettled = md._hasBatchColumn && (md.BatchByReplicate.Count > 0 || !covered);

            // Qualify this file's rows with its source document, so same-named replicates stay distinct.
            var label = documentLabels?[i];
            if (!string.IsNullOrWhiteSpace(label))
            {
                foreach (var kv in md.TypeByReplicate)
                    md.TypeBySampleId[QualifiedKey(kv.Key, label!)] = kv.Value;
                foreach (var kv in md.BatchByReplicate)
                    md.BatchBySampleId[QualifiedKey(kv.Key, label!)] = kv.Value;
                foreach (var kv in md.ValuesByReplicate)
                {
                    var id = QualifiedKey(kv.Key, label!);
                    md.ValuesBySampleId[id] = kv.Value;
                    if (typesSettled)
                        md._typeSettled.Add(id);
                    if (batchesSettled)
                        md._batchSettled.Add(id);
                }
            }

            if (merged is null)
            {
                merged = md;
                continue;
            }
            foreach (var kv in md.TypeByReplicate)
                merged.TypeByReplicate[kv.Key] = kv.Value;
            foreach (var kv in md.BatchByReplicate)
                merged.BatchByReplicate[kv.Key] = kv.Value;
            foreach (var kv in md.TypeBySampleId)
                merged.TypeBySampleId[kv.Key] = kv.Value;
            foreach (var kv in md.BatchBySampleId)
                merged.BatchBySampleId[kv.Key] = kv.Value;
            foreach (var kv in md.ValuesByReplicate)
                merged.ValuesByReplicate[kv.Key] = kv.Value;
            foreach (var kv in md.ValuesBySampleId)
                merged.ValuesBySampleId[kv.Key] = kv.Value;
            merged._typeSettled.UnionWith(md._typeSettled);
            merged._batchSettled.UnionWith(md._batchSettled);
            // Union, in first-seen order: documents in one cohort normally share their annotations, but
            // a column present in only one of them is still that document's data and still goes out.
            foreach (var name in md.ColumnNames)
                if (!merged.ColumnNames.Contains(name, StringComparer.Ordinal))
                    merged.ColumnNames.Add(name);
        }
        merged?.ResolveValuesSetOnlyElsewhere(log);
        return merged;
    }

    public static ReplicateMetadata? TryLoad(
        string? path, Action<string>? log = null,
        string? sampleTypeColumn = null, string? batchColumn = null)
    {
        if (string.IsNullOrEmpty(path))
            return null;
        // A file named as metadata that is not there stops the run. Skipping it - as this did up to
        // dotnet-v26.35.1 - typed every replicate of that document by its name instead, with nothing
        // said: a typo in -m cost a plate its references and QCs, and ComBat its anchors.
        if (!File.Exists(path))
            throw new FileNotFoundException(
                $"Replicate metadata file not found: {path}. Without it, that document's sample types and "
                + "batches would be guessed from replicate names; fix the path or leave the file out.", path);

        // A Skyline document is read for the Replicates table it holds - the report's columns plus EVERY
        // replicate annotation - and then parsed exactly like an exported report. Not caught here, for
        // the same reason as above: one that cannot be read must stop the run.
        var fromDocument = SkylineReplicateTable.IsSkylineDocument(path);
        string[] lines;
        if (fromDocument)
        {
            var table = SkylineReplicateTable.Read(path);
            if (table.CalculatedAnnotations.Count > 0)
                log?.Invoke($"Replicates metadata: {Path.GetFileName(path)} has calculated annotation(s) "
                    + $"{string.Join(", ", table.CalculatedAnnotations)}, which Skyline computes and does not "
                    + "store, so they are not in sample_metadata.csv. Export a Replicates report with them "
                    + "and pass that to -m to carry them.");
            lines = SkylineReplicateTable.ToCsvLines(table);
        }
        else
        {
            lines = SharedFile.ReadAllLines(path);
        }
        if (lines.Length < 2)
        {
            if (fromDocument)
                log?.Invoke($"Replicates metadata: {Path.GetFileName(path)} has no replicates (no results imported).");
            return null;
        }

        var header = SplitCsv(lines[0]);
        log?.Invoke((fromDocument
                ? $"Replicates read from Skyline document {Path.GetFileName(path)}; columns: "
                : "Replicates report columns: ")
            + string.Join(" | ", header.Select(h => h.Trim())));

        var repIdx = FindColumn(header, ReplicateCols);
        if (repIdx < 0)
        {
            log?.Invoke("Replicates metadata: no replicate-name column found; auto-generating sample metadata.");
            return null;
        }
        var typeIdx = !string.IsNullOrWhiteSpace(sampleTypeColumn)
            ? FindColumn(header, new[] { sampleTypeColumn! })
            : FindSampleTypeColumn(header, lines, log);
        // For an explicit batch column, also match the "annotation_<Name>" form and the
        // annotation display name (Skyline may export either).
        var batchIdx = !string.IsNullOrWhiteSpace(batchColumn)
            ? FindColumn(header, new[] { batchColumn!, "annotation_" + batchColumn })
            : FindColumn(header, BatchCols);

        if (!string.IsNullOrWhiteSpace(batchColumn) && batchIdx < 0)
            log?.Invoke($"Replicates metadata: requested batch column '{batchColumn}' not found in the report.");

        var md = new ReplicateMetadata();
        // Every column except the replicate name, in report order - kept whether or not PRISM knows
        // what it means.
        var extraCols = new List<(string Name, int Index)>();
        for (var c = 0; c < header.Length; c++)
        {
            var name = header[c].Trim();
            if (c == repIdx || name.Length == 0)
                continue;
            extraCols.Add((name, c));
            if (!md.ColumnNames.Contains(name, StringComparer.Ordinal))
                md.ColumnNames.Add(name);
        }

        for (var i = 1; i < lines.Length; i++)
        {
            if (string.IsNullOrWhiteSpace(lines[i]))
                continue;
            var f = SplitCsv(lines[i]);
            if (f.Length <= repIdx)
                continue;
            var rep = f[repIdx].Trim();
            if (rep.Length == 0)
                continue;

            var values = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (var (name, idx) in extraCols)
                values[name] = idx < f.Length ? f[idx].Trim() : "";
            md.ValuesByReplicate[rep] = values;

            // A Sample Type COLUMN is not a Sample Type ANNOTATION. Skyline's Replicates grid always
            // offers the column and defaults every replicate to "Unknown", so a document whose sample
            // types were never set exports a full column of unset cells. Recording those as
            // "experimental" made the entry non-null, and the caller resolves
            // TypeFor(...) ?? ClassifySampleType(...) - so sample_annotations.reference_pattern and
            // qc_pattern became unreachable for exactly the documents they exist to serve, and every
            // Ref/QC injection was reported experimental. Leave an unset row unrecorded instead, the
            // same way the batch column below skips an empty or "#N/A" cell.
            if (typeIdx >= 0 && f.Length > typeIdx && !IsUnsetSampleType(f[typeIdx]))
                md.TypeByReplicate[rep] = MapSampleType(f[typeIdx]);
            if (batchIdx >= 0 && f.Length > batchIdx)
            {
                var b = f[batchIdx].Trim();
                if (b.Length > 0 && !b.Equals("#N/A", StringComparison.OrdinalIgnoreCase))
                    md.BatchByReplicate[rep] = b;
            }
        }

        md._hasTypeColumn = typeIdx >= 0;
        md._hasBatchColumn = batchIdx >= 0;
        log?.Invoke(
            $"Replicates metadata: replicate='{header[repIdx]}'"
            + (typeIdx >= 0 ? $", type='{header[typeIdx]}'" : ", type=(none)")
            + (batchIdx >= 0 ? $", batch='{header[batchIdx]}'" : ", batch=(none)")
            + $"; {md.TypeByReplicate.Count} typed, {md.BatchByReplicate.Count} batched"
            + (md.ColumnNames.Count > 0
                ? $"; carrying {md.ColumnNames.Count} column(s) into sample_metadata.csv: "
                  + string.Join(", ", md.ColumnNames)
                : "")
            + ".");
        return md;
    }

    /// <summary>
    /// Whether a Sample Type cell carries no annotation at all, as opposed to one that happens to
    /// mean "ordinary sample".
    ///
    /// <para>"Unknown" is Skyline's DEFAULT for a replicate nobody has classified, not a statement
    /// that the replicate is experimental - which is why it belongs here and not in
    /// <see cref="MapSampleType"/>, whose job is to map a value the user did choose. Keeping the two
    /// apart is what lets an unannotated document fall through to the name patterns while an
    /// explicitly annotated one does not.</para>
    /// </summary>
    public static bool IsUnsetSampleType(string? skylineType)
    {
        var t = (skylineType ?? "").Trim();
        return t.Length == 0
            || t.Equals("Unknown", StringComparison.OrdinalIgnoreCase)
            || t.Equals("#N/A", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// Skyline sample type -> PRISM sample type. Call <see cref="IsUnsetSampleType"/> first when the
    /// answer decides whether an annotation exists: this maps "Unknown" and an empty cell to
    /// "experimental", which is the right ANSWER but the wrong basis for "was anything annotated".
    /// </summary>
    public static string MapSampleType(string? skylineType)
    {
        var t = (skylineType ?? "").Trim();
        if (t.Length == 0)
            return "experimental";
        if (t.Equals("Standard", StringComparison.OrdinalIgnoreCase))
            return "reference";
        if (t.Equals("Quality Control", StringComparison.OrdinalIgnoreCase)
            || t.Equals("QC", StringComparison.OrdinalIgnoreCase))
            return "qc";
        // Solvent / Blank / Double Blank are analytical blanks, excluded from ref/qc/experimental
        // groupings (matches Python's SKYLINE_SAMPLE_TYPE_MAP). Only Unknown/unannotated is experimental.
        if (t.Equals("Solvent", StringComparison.OrdinalIgnoreCase)
            || t.Equals("Blank", StringComparison.OrdinalIgnoreCase)
            || t.Equals("Double Blank", StringComparison.OrdinalIgnoreCase))
            return "blank";
        return "experimental"; // Unknown and any unannotated/custom value
    }

    /// <summary>Every value Skyline's built-in Sample Type can take.</summary>
    private static readonly string[] SkylineSampleTypes =
        { "Unknown", "Standard", "Quality Control", "QC", "Solvent", "Blank", "Double Blank" };

    /// <summary>
    /// Pick the Sample Type column, which is NOT simply the first header that could be one.
    ///
    /// <para>A replicate annotation may be called "Sample Type" - and in clinical work it very often
    /// is, meaning serum vs plasma. The export then carries two columns that both match: Skyline's
    /// built-in <c>SampleType</c> (Unknown / Standard / Quality Control) and the user's annotation
    /// (Serum / Plasma). Taking the first match bound to the annotation, whose values are not Skyline
    /// sample types at all, so every replicate mapped to "experimental": a 96-replicate run lost all 6
    /// references and all 6 QCs, ComBat lost its anchors, and the QC report had no controls to validate
    /// against - with nothing logged, because a column HAD been found and every value HAD been
    /// mapped.</para>
    ///
    /// <para>So when several headers match, prefer the one whose values are drawn from Skyline's own
    /// vocabulary, and say which one was taken. Name order alone cannot decide this: the built-in and
    /// the annotation are both free to be spelled either way.</para>
    /// </summary>
    private static int FindSampleTypeColumn(string[] header, string[] lines, Action<string>? log)
    {
        var matches = new List<int>();
        foreach (var cand in SampleTypeCols)
            for (var i = 0; i < header.Length; i++)
                if (header[i].Trim().Equals(cand, StringComparison.OrdinalIgnoreCase) && !matches.Contains(i))
                    matches.Add(i);

        if (matches.Count <= 1)
            return matches.Count == 1 ? matches[0] : -1;

        var speaking = matches.Where(i => SpeaksSkylineSampleTypes(lines, i)).ToList();
        var chosen = speaking.Count > 0 ? speaking[0] : matches[0];
        var ignored = matches.Where(i => i != chosen).Select(i => $"'{header[i].Trim()}'");

        log?.Invoke(
            $"Replicates metadata: {matches.Count} columns could be the sample type; using "
            + $"'{header[chosen].Trim()}' (column {chosen + 1})"
            + (speaking.Count > 0
                ? " - its values are Skyline sample types"
                : " - NONE of them hold Skyline sample types, so this is a guess; set "
                  + "metadata.sample_type_column if it is wrong")
            + $". Ignoring {string.Join(", ", ignored)}.");
        return chosen;
    }

    /// <summary>
    /// Whether every value in <paramref name="col"/> that says anything is a Skyline sample type.
    /// Empty and "#N/A" cells say nothing either way; a column of only those returns false, because
    /// it gives no evidence that it is the built-in column.
    /// </summary>
    private static bool SpeaksSkylineSampleTypes(string[] lines, int col)
    {
        var seen = 0;
        for (var i = 1; i < lines.Length; i++)
        {
            if (string.IsNullOrWhiteSpace(lines[i]))
                continue;
            var f = SplitCsv(lines[i]);
            if (f.Length <= col)
                continue;
            var v = f[col].Trim();
            if (v.Length == 0 || v.Equals("#N/A", StringComparison.OrdinalIgnoreCase))
                continue;
            if (!SkylineSampleTypes.Contains(v, StringComparer.OrdinalIgnoreCase))
                return false;
            seen++;
        }
        return seen > 0;
    }

    private static int FindColumn(string[] header, string[] candidates)
    {
        foreach (var cand in candidates)
        {
            for (var i = 0; i < header.Length; i++)
                if (header[i].Trim().Equals(cand, StringComparison.OrdinalIgnoreCase))
                    return i;
        }
        return -1;
    }

    private static string[] SplitCsv(string line) => CsvLine.Split(line);
}
