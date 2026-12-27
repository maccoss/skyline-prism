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
/// </summary>
/// <remarks>
/// The explorer's <c>_match_clinical_column</c> and <c>infer_clinical_key</c> are the origin of this join.
/// </remarks>
internal static class ClinicalKeyMatcher
{
    private static readonly Regex Pieces = new(@"[\p{L}\p{Nd}]+", RegexOptions.CultureInvariant);

    private static readonly Regex FileExtension = new(
        @"\.(RAW|MZML|MZXML|D|WIFF2?|LCD)$", RegexOptions.CultureInvariant);

    /// <summary>
    /// The column that best identifies the samples: among those that cover enough to be joined on, or
    /// among all when none does, the highest product of the fraction of samples matched and the fraction
    /// of matches that went to distinct rows. The second factor keeps a column with few values, such as a
    /// plate, from beating the sample's own ID.
    /// </summary>
    internal static ClinicalKeyMatch Infer(
        IReadOnlyList<string> header, IReadOnlyList<string[]> rows, IReadOnlyList<string> sampleNames)
    {
        var rowCount = rows.Count(r => r.Any(cell => !string.IsNullOrWhiteSpace(cell)));
        var samples = sampleNames.Select(name => new SampleName(name)).ToArray();

        var best = new ClinicalKeyMatch(
            -1, 0.0, 0.0, rowCount, new Dictionary<int, int>(), Array.Empty<int>());
        var bestScore = 0.0;
        for (var c = 0; c < header.Count; c++)
        {
            var (hits, ambiguous) = MatchColumn(rows, c, samples);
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
            var score = match.Rate * map.Values.Distinct().Count() / map.Count;
            if (best.KeyIndex < 0 || (match.Accepted, score).CompareTo((best.Accepted, bestScore)) > 0)
            {
                best = match;
                bestScore = score;
            }
        }

        return best;
    }

    /// <summary>A sample's row. <c>Specific</c> when a coincidence is not a likely explanation.</summary>
    private readonly record struct Hit(int Row, bool Specific);

    /// <summary>A sample name upper-cased, without a data file's extension, and the pieces it is made of.</summary>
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

    private static string Normalize(string? value) =>
        FileExtension.Replace((value ?? string.Empty).Trim().ToUpperInvariant(), string.Empty);

    private static bool HasLetter(string s) => s.Any(char.IsLetter);

    private static bool HasDigit(string s) => s.Any(char.IsDigit);

    /// <summary>Match every sample to a row by the values of one column.</summary>
    private static (Dictionary<int, Hit> Hits, List<int> Ambiguous) MatchColumn(
        IReadOnlyList<string[]> rows, int column, SampleName[] samples)
    {
        var firstRow = new Dictionary<string, int>(StringComparer.Ordinal);
        // The same values without punctuation at the ends, as they are looked for inside a name. Null
        // when different rows hold the value: it then names neither.
        var rowOfId = new Dictionary<string, int?>(StringComparer.Ordinal);
        for (var r = 0; r < rows.Count; r++)
        {
            var value = column < rows[r].Length ? Normalize(rows[r][column]) : string.Empty;
            if (value.Length == 0)
                continue;
            firstRow.TryAdd(value, r);
            var pieces = Pieces.Matches(value);
            if (pieces.Count == 0)
                continue;
            var id = value[pieces[0].Index..(pieces[^1].Index + pieces[^1].Length)];
            if (!rowOfId.TryGetValue(id, out var seen))
                rowOfId[id] = r;
            else if (seen is { } other && !rows[other].SequenceEqual(rows[r]))
                rowOfId[id] = null;
        }

        var hits = new Dictionary<int, Hit>();
        var ambiguous = new SortedSet<int>();

        // The whole name. A name used on several plates is several samples of one row.
        var rowsOfNames = new HashSet<int>();
        for (var i = 0; i < samples.Length; i++)
            if (firstRow.TryGetValue(samples[i].Text, out var row))
            {
                hits[i] = new Hit(row, HasLetter(samples[i].Text));
                rowsOfNames.Add(row);
            }

        // A whole ID within the name.
        var weak = new List<(int Sample, int Row, string Id, string Before)>();
        for (var i = 0; i < samples.Length; i++)
        {
            if (hits.ContainsKey(i))
                continue;
            var found = IdsWithin(samples[i], rowOfId);
            if (found.Count == 0)
            {
                if (RowNaming(samples[i], rowOfId, out var several) is { } row && !rowsOfNames.Contains(row))
                    hits[i] = new Hit(row, Specific: true);
                else if (several)
                    ambiguous.Add(i);
            }
            else if (found.Any(f => f.Row is null) || found.Select(f => f.Row).Distinct().Count() > 1)
                ambiguous.Add(i);
            else if (HasLetter(found[0].Id) && HasDigit(found[0].Id))
                hits[i] = new Hit(found[0].Row!.Value, Specific: true);
            else
                weak.Add((i, found[0].Row!.Value, found[0].Id, samples[i].Text[..found[0].Start]));
        }

        // A bare number is an ID only if the names use it for one thing. With Plasma_1 and Pool_1 both
        // there, "1" is not a subject, and neither is the 7 of a Pool_7 that has no Plasma_7 beside it.
        // Only the text before the number is compared: what follows a subject is usually the visit.
        var numbers = weak.Where(w => !HasLetter(w.Id)).ToList();
        var numbersAreIds = numbers.GroupBy(w => w.Row)
            .All(g => g.Select(w => WithoutDigits(w.Before)).Distinct(StringComparer.Ordinal).Count() == 1);
        // A bare word is one only if a single sample has it; "ALS", "Pool" and the like are in many.
        var samplesWithWord = weak.Where(w => HasLetter(w.Id)).GroupBy(w => w.Row)
            .ToDictionary(g => g.Key, g => g.Select(w => samples[w.Sample].Text).Distinct(StringComparer.Ordinal).Count());
        foreach (var w in weak)
            if (HasLetter(w.Id) ? samplesWithWord[w.Row] == 1 : numbersAreIds)
                hits[w.Sample] = new Hit(w.Row, Specific: false);
            else
                ambiguous.Add(w.Sample);

        return (hits, ambiguous.ToList());
    }

    /// <summary>
    /// The IDs written in a sample name as whole pieces of it, so that ALS-1 is not found in ALS-12. One
    /// inside a longer one is dropped: with both ALS-1 and ALS-1-B in the table, the longer is meant.
    /// </summary>
    private static List<(int Start, int End, string Id, int? Row)> IdsWithin(
        SampleName sample, Dictionary<string, int?> rowOfId)
    {
        var found = new List<(int Start, int End, string Id, int? Row)>();
        var spans = sample.Spans;
        for (var length = spans.Length; length >= 1; length--)
            for (var first = 0; first + length <= spans.Length; first++)
            {
                var (start, end) = (spans[first].Start, spans[first + length - 1].End);
                if (found.Any(f => f.Start <= start && end <= f.End))
                    continue;
                var id = sample.Text[start..end];
                if (rowOfId.TryGetValue(id, out var row))
                    found.Add((start, end, id, row));
            }

        return found;
    }

    /// <summary>
    /// The one row whose value contains the whole sample name, as a file path or a longer label does.
    /// Null when there is none, or when there are <paramref name="several"/>.
    /// </summary>
    private static int? RowNaming(SampleName sample, Dictionary<string, int?> rowOfId, out bool several)
    {
        several = false;
        var name = sample.Text;
        if (!HasLetter(name) || !HasDigit(name))
            return null; // "Pool" inside "Plate1-Pool-3" names no sample

        int? only = null;
        foreach (var (id, row) in rowOfId)
        {
            if (!ContainsWhole(id, name))
                continue;
            if (row is null || only is not null)
            {
                several = true;
                return null;
            }

            only = row;
        }

        return only;
    }

    /// <summary>Whether <paramref name="text"/> contains <paramref name="part"/> with no letter or digit against it.</summary>
    private static bool ContainsWhole(string text, string part)
    {
        for (var at = text.IndexOf(part, StringComparison.Ordinal); at >= 0;
             at = text.IndexOf(part, at + 1, StringComparison.Ordinal))
        {
            var end = at + part.Length;
            if ((at == 0 || !char.IsLetterOrDigit(text[at - 1]))
                && (end == text.Length || !char.IsLetterOrDigit(text[end])))
                return true;
        }

        return false;
    }

    private static string WithoutDigits(string s) => string.Concat(s.Where(c => !char.IsDigit(c)));
}
