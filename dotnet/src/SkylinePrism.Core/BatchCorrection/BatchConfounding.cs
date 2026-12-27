using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using SkylinePrism.Core.Numerics;

namespace SkylinePrism.Core.BatchCorrection;

/// <summary>
/// Signs that the batches ComBat is about to equalize are also the groups the study compares - each
/// matrix in its own Skyline document, say, when every document is a batch. ComBat cannot tell the two
/// apart, and removes the difference either way.
/// </summary>
/// <remarks>
/// Evidence for a warning, never a decision: nothing here changes what ComBat does. Neither sign is
/// proof (two plates of one matrix can differ in load; an annotation can restate the plate), so the
/// warning names what was seen and leaves the call to the reader. And silence is not a clearance: two
/// matrices loaded to the same TIC, with nothing annotated, give no sign at all.
/// </remarks>
internal static class BatchConfounding
{
    /// <summary>
    /// Smallest ratio of median TIC areas worth mentioning. Replicate plates of one matrix are loaded to
    /// the same amount and sit well inside this; a judgement, not a test, which is why it only warns.
    /// </summary>
    private const double MinTicRatio = 1.5;

    /// <summary>
    /// Fewer samples than this in a batch and its range says nothing, so the batch is left out. The others
    /// are still compared: a small pilot batch must not switch the warning off for the whole cohort.
    /// </summary>
    private const int MinSamplesPerBatch = 3;

    /// <param name="batches">Batch label per study sample (controls excluded: they are the same
    /// material in every batch, so they would hide the very pattern looked for).</param>
    /// <param name="ticAreas">MS1 TIC area per sample, LINEAR.</param>
    /// <param name="annotations">Replicate annotations by column, each aligned to the samples, with
    /// null or blank for a sample without a value.</param>
    /// <returns>A clause per sign found, empty when there is none.</returns>
    public static IReadOnlyList<string> Signs(
        IReadOnlyList<string> batches, IReadOnlyList<double> ticAreas,
        IReadOnlyList<(string Column, IReadOnlyList<string?> Values)> annotations)
    {
        var groups = Enumerable.Range(0, batches.Count)
            .GroupBy(i => batches[i], StringComparer.Ordinal)
            .Select(g => (Batch: g.Key, Members: g.ToArray()))
            .Where(g => g.Members.Length >= MinSamplesPerBatch)
            .ToList();
        var signs = new List<string>();
        if (groups.Count < 2)
            return signs;

        if (TicSplit(groups, ticAreas) is { } split)
            signs.Add(split);
        foreach (var (column, values) in annotations)
            if (FollowsBatches(groups, values) is { } detail)
                signs.Add($"the annotation '{column}' has one value in each batch and differs between them ({detail})");
        return signs;
    }

    /// <summary>The batches fall into two sets whose TIC areas do not overlap.</summary>
    private static string? TicSplit(
        List<(string Batch, int[] Members)> groups, IReadOnlyList<double> ticAreas)
    {
        var ordered = groups
            .Select(g => (g.Batch, Areas: g.Members.Select(i => ticAreas[i]).ToArray()))
            .OrderBy(g => Stats.Median(g.Areas))
            .ToList();
        for (var cut = 1; cut < ordered.Count; cut++)
        {
            var low = ordered.Take(cut).SelectMany(g => g.Areas).ToArray();
            var high = ordered.Skip(cut).SelectMany(g => g.Areas).ToArray();
            var ratio = Stats.Median(high) / Stats.Median(low);
            if (low.Max() < high.Min() && ratio >= MinTicRatio)
                return $"every sample of {Names(ordered.Skip(cut).Select(g => g.Batch))} has a higher MS1 TIC "
                    + $"area than any sample of {Names(ordered.Take(cut).Select(g => g.Batch))} "
                    + $"({ratio.ToString("0.0", CultureInfo.InvariantCulture)}-fold at the median)";
        }
        return null;
    }

    private static string? FollowsBatches(
        List<(string Batch, int[] Members)> groups, IReadOnlyList<string?> values)
    {
        var perBatch = new List<(string Batch, string Value)>();
        foreach (var (batch, members) in groups)
        {
            var distinct = members.Select(i => values[i]?.Trim()).Where(v => !string.IsNullOrEmpty(v))
                .Distinct(StringComparer.Ordinal).ToList();
            if (distinct.Count != 1)
                return null;
            perBatch.Add((batch, distinct[0]!));
        }
        return perBatch.Select(p => p.Value).Distinct(StringComparer.Ordinal).Count() < 2
            ? null
            : string.Join(", ", perBatch.Take(4).Select(p => $"{p.Batch}: {p.Value}"))
              + (perBatch.Count > 4 ? ", ..." : "");
    }

    private static string Names(IEnumerable<string> batches)
    {
        var list = batches.ToList();
        return string.Join(", ", list.Take(4)) + (list.Count > 4 ? $" and {list.Count - 4} more" : "");
    }
}
