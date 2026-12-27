using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;

namespace SkylinePrism.Core.DifferentialAnalysis;

/// <summary>
/// The clinical column chosen as the join key and how each sample maps to it; see
/// <see cref="ClinicalKeyMatcher.Infer"/>.
/// </summary>
/// <param name="KeyIndex">Index of the key column in the header, or -1 when no column matched anything.</param>
/// <param name="Rate">Fraction of the samples that matched a row.</param>
/// <param name="RowCoverage">
/// Fraction of the table's rows matched by a full name or a specific ID. Rows matched only by a bare
/// number or a bare word are not counted.
/// </param>
/// <param name="RowCount">Rows of the table, blank ones aside.</param>
/// <param name="Map">Sample index to clinical row index, for the matched samples only.</param>
/// <param name="Ambiguous">Samples that hold something from the column which picks out no single row.</param>
internal sealed record ClinicalKeyMatch(
    int KeyIndex, double Rate, double RowCoverage, int RowCount, IReadOnlyDictionary<int, int> Map,
    IReadOnlyList<int> Ambiguous)
{
    /// <summary>The least a key column must cover, of the samples or of its own rows.</summary>
    private const double MinCoverage = 0.5;

    /// <summary>Whether the column identifies enough to be joined on.</summary>
    public bool Accepted => KeyIndex >= 0 && (Rate >= MinCoverage || RowCoverage >= MinCoverage);
}

/// <summary>
/// Finds the column of an additional-metadata table that identifies the samples, and the row of each.
///
/// <para>A wrong match is worse than none: it gives a sample another subject's diagnosis, and nothing in
/// the result shows it, while a missing match is counted and named. So a sample is matched only by its
/// whole name or by a whole ID within it, and one that fits no single row is left out and reported.</para>
///
/// <para>The join used to take the first row sharing any piece of the name. Replicate names of one
/// acquisition share pieces - a date, a project, a plate, "Pool" - so 50 pools, blanks and other
/// diagnoses, none of them in the table, joined the ALS arm of a 75-injection cohort. Requiring the piece
/// to be in only ONE row is not enough either: a table with a single row from Plate3 still gives that row
/// to every unlisted sample of Plate3.</para>
///
/// <para>So an ID within a name counts only if nothing shows it to be something other than a subject:
/// every sample has it (a project, a year), a control and a study sample share it (a plate, a well, a run
/// number), or the names use bare numbers in more than one place. A plate-like column cannot be told from
/// a subject with many visits when a cohort has no controls; the join reports the column it used.</para>
/// </summary>
/// <remarks>
/// The explorer's <c>_match_clinical_column</c> and <c>infer_clinical_key</c> are the origin of this join.
/// </remarks>
internal static class ClinicalKeyMatcher
{
    private static readonly Regex Pieces = new(@"[\p{L}\p{Nd}]+", RegexOptions.CultureInvariant);

    private static readonly Regex DataFile = new(
        @"^(?:.*[\\/])?(?<stem>[^\\/]+)\.(?:RAW|MZML|MZXML|D|WIFF2?|LCD)$", RegexOptions.CultureInvariant);

    /// <summary>
    /// The column that best identifies the samples. One that covers enough to be joined on comes first,
    /// then one matched mostly by whole sample names, then the one whose matches went to the most rows,
    /// and last the one with fewer samples to a row: a well holds a different sample on every plate, so
    /// it reaches as many rows as the replicate names do, with the wrong samples among them.
    /// </summary>
    /// <param name="header">The table's column names.</param>
    /// <param name="rows">The table's rows.</param>
    /// <param name="sampleNames">The replicate name of each sample.</param>
    /// <param name="isControl">Which samples are reference, QC or blank injections; null when unknown.</param>
    internal static ClinicalKeyMatch Infer(
        IReadOnlyList<string> header, IReadOnlyList<string[]> rows, IReadOnlyList<string> sampleNames,
        IReadOnlyList<bool>? isControl = null)
    {
        var rowCount = rows.Count(r => r.Any(cell => !string.IsNullOrWhiteSpace(cell)));
        var samples = sampleNames.Select(name => new SampleName(name)).ToArray();

        var best = new ClinicalKeyMatch(
            -1, 0.0, 0.0, rowCount, new Dictionary<int, int>(), Array.Empty<int>());
        var bestRank = (Accepted: false, ByName: false, Rows: 0, Samples: 0);
        for (var c = 0; c < header.Count; c++)
        {
            var (hits, ambiguous) = MatchColumn(rows, c, samples, isControl);
            if (hits.Count == 0)
            {
                // Kept only to say why nothing was joined.
                if (best.KeyIndex < 0 && ambiguous.Count > best.Ambiguous.Count)
                    best = best with { Ambiguous = ambiguous };
                continue;
            }

            var map = hits.ToDictionary(h => h.Key, h => h.Value.Row);
            var specificRows = hits.Values.Where(h => h.Specific).Select(h => h.Row).Distinct().Count();
            var match = new ClinicalKeyMatch(
                c, map.Count / (double)samples.Length, specificRows / (double)rowCount, rowCount, map, ambiguous);
            var rank = (match.Accepted, ByName: 2 * hits.Values.Count(h => h.WholeName) >= hits.Count,
                Rows: map.Values.Distinct().Count(), Samples: -map.Count);
            if (best.KeyIndex < 0 || rank.CompareTo(bestRank) > 0)
            {
                best = match;
                bestRank = rank;
            }
        }

        return best;
    }

    /// <summary>
    /// A sample's row. <c>Specific</c> when a coincidence is not a likely explanation: a whole name or an
    /// ID, rather than a bare number or word.
    /// </summary>
    private readonly record struct Hit(int Row, bool Specific, bool WholeName);

    /// <summary>A normalized sample name and the pieces it is made of.</summary>
    private sealed class SampleName
    {
        public SampleName(string? name)
        {
            Text = Normalize(name);
            Spans = Pieces.Matches(Text).Select(m => (m.Index, End: m.Index + m.Length)).ToArray();
        }

        public string Text { get; }

        /// <summary>The runs of letters and digits, as start and end.</summary>
        public (int Start, int End)[] Spans { get; }
    }

    /// <summary>Upper-cased; for a data file, its name without the folder and extension.</summary>
    private static string Normalize(string? value)
    {
        var text = (value ?? string.Empty).Trim().ToUpperInvariant();
        var file = DataFile.Match(text);
        return file.Success ? file.Groups["stem"].Value : text;
    }

    private static bool HasLetter(string s) => s.Any(char.IsLetter);

    private static bool HasDigit(string s) => s.Any(char.IsDigit);

    /// <summary>Match every sample to a row by the values of one column.</summary>
    private static (Dictionary<int, Hit> Hits, List<int> Ambiguous) MatchColumn(
        IReadOnlyList<string[]> rows, int column, SampleName[] samples, IReadOnlyList<bool>? isControl)
    {
        var (rowOfName, rowOfId) = RowsByValue(rows, column);
        var hits = new Dictionary<int, Hit>();
        var ambiguous = new SortedSet<int>();

        // The whole name. A name used on several plates is several samples of one row.
        var found = new List<(int Sample, IdInName Id)>();
        for (var i = 0; i < samples.Length; i++)
            if (!rowOfName.TryGetValue(samples[i].Text, out var row))
                found.AddRange(IdsWithin(samples[i], rowOfId).Select(id => (i, id)));
            else if (row is { } r)
                hits[i] = new Hit(r, HasLetter(samples[i].Text), WholeName: true);
            else
                ambiguous.Add(i);

        // An ID that every sample has is the project or the year.
        var samplesWith = found.GroupBy(f => f.Id.Id, StringComparer.Ordinal)
            .ToDictionary(g => g.Key, g => g.Select(f => f.Sample).Distinct().Count(), StringComparer.Ordinal);
        if (samples.Length > 1)
            found.RemoveAll(f => samplesWith[f.Id.Id] == samples.Length);

        // The names number one thing if every number found follows the same text. With Plasma_1 and
        // Pool_3, or 2026-12-Plasma-7 in a table that has a subject 12, a number is no subject's ID.
        // What follows a subject is not compared: it is usually the visit.
        var numbersAreIds = found.Where(f => !HasLetter(f.Id.Id))
            .Select(f => WithoutDigits(f.Id.Before)).Distinct(StringComparer.Ordinal).Count() <= 1;

        var byId = new List<(int Sample, int Row, bool Specific)>();
        foreach (var ids in found.GroupBy(f => f.Sample))
        {
            var id = ids.First().Id;
            var letters = HasLetter(id.Id);
            // A bare word is an ID only if one sample has it; "ALS", "Pool" and the like are in many.
            var isId = letters ? HasDigit(id.Id) || samplesWith[id.Id] == 1 : numbersAreIds;
            if (isId && id.Row is { } row && ids.All(f => f.Id.Row == row))
                byId.Add((ids.Key, row, letters && HasDigit(id.Id)));
            else
                ambiguous.Add(ids.Key);
        }

        // A plate, a well or a run number: something controls and study samples have in common.
        var notSubjects = isControl is not null
            && byId.GroupBy(m => m.Row).Any(g => g.Select(m => isControl[m.Sample]).Distinct().Count() > 1);
        foreach (var m in byId)
            if (notSubjects)
                ambiguous.Add(m.Sample);
            else
                hits[m.Sample] = new Hit(m.Row, m.Specific, WholeName: false);

        return (hits, ambiguous.ToList());
    }

    /// <summary>
    /// The row of each value of a column: as a whole name, and without punctuation at its ends, as it is
    /// looked for inside a name. Null when rows that differ hold the value, which then names neither.
    /// </summary>
    private static (Dictionary<string, int?> OfName, Dictionary<string, int?> OfId) RowsByValue(
        IReadOnlyList<string[]> rows, int column)
    {
        var ofName = new Dictionary<string, int?>(StringComparer.Ordinal);
        var ofId = new Dictionary<string, int?>(StringComparer.Ordinal);
        for (var r = 0; r < rows.Count; r++)
        {
            var value = column < rows[r].Length ? Normalize(rows[r][column]) : string.Empty;
            if (value.Length == 0)
                continue;
            Add(ofName, value, r);
            var pieces = Pieces.Matches(value);
            if (pieces.Count > 0)
                Add(ofId, value[pieces[0].Index..(pieces[^1].Index + pieces[^1].Length)], r);
        }

        return (ofName, ofId);

        void Add(Dictionary<string, int?> index, string value, int row)
        {
            if (!index.TryGetValue(value, out var seen))
                index[value] = row;
            else if (seen is { } other && !rows[other].SequenceEqual(rows[row]))
                index[value] = null;
        }
    }

    /// <summary>An ID found in a sample name, what precedes it there, and its row (null when several).</summary>
    private readonly record struct IdInName(string Id, string Before, int? Row);

    /// <summary>
    /// The IDs written in a sample name as whole pieces of it, so that ALS-1 is not found in ALS-12. One
    /// inside a longer one is dropped: with both ALS-1 and ALS-1-B in the table, the longer is meant.
    /// </summary>
    private static List<IdInName> IdsWithin(SampleName sample, Dictionary<string, int?> rowOfId)
    {
        var ids = new List<IdInName>();
        var taken = new List<(int Start, int End)>();
        var spans = sample.Spans;
        for (var length = spans.Length; length >= 1; length--)
            for (var first = 0; first + length <= spans.Length; first++)
            {
                var (start, end) = (spans[first].Start, spans[first + length - 1].End);
                if (taken.Any(t => t.Start <= start && end <= t.End)
                    || !rowOfId.TryGetValue(sample.Text[start..end], out var row))
                    continue;
                taken.Add((start, end));
                ids.Add(new IdInName(sample.Text[start..end], sample.Text[..start], row));
            }

        return ids;
    }

    private static string WithoutDigits(string s) => string.Concat(s.Where(c => !char.IsDigit(c)));
}
