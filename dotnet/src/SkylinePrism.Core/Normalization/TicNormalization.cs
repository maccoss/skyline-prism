using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using SkylinePrism.Core.Numerics;

namespace SkylinePrism.Core.Normalization;

/// <summary>
/// MS1 TIC normalization (<c>global_normalization.method: tic</c>,
/// <c>protein_normalization.method: tic</c>): each sample is scaled by its own
/// MS1 total ion current area relative to the cohort's median one.
/// </summary>
/// <remarks>
/// <para>Every other method here estimates loading from the peptides being normalized, which assumes
/// that most of them do not change between samples. Between matrices that assumption is false - total
/// plasma and vesicles captured from the same plasma share few proteins at the same level - and
/// equalizing the medians then removes the difference being measured. The TIC area comes from the
/// instrument, not from the peptide list, so it makes no such assumption.</para>
///
/// <para>It is Skyline's "Total Ion Current" normalization: area / (TicArea / median TicArea). Two
/// differences, neither of which changes a comparison between samples. The median is taken over the whole
/// cohort rather than one document, and on the log2 scale - the same sample as Skyline's for an odd
/// count, and for an even one a constant shared by every sample.</para>
///
/// <para><b>A sample is scaled by its TIC once.</b> A median is recomputed from whatever matrix it is
/// handed, so running it on the peptides and again on the proteins is harmless. The TIC area is a fixed
/// property of the run: subtracting it at both levels would over-correct by the whole difference. The
/// protein step therefore applies only what peptide normalization has not (<see cref="Remaining"/>).</para>
///
/// <para>The TIC area is only ever used relative to another sample's, so it carries no units. It is not a
/// denominator for a peak area in the sense of a fraction of signal assigned; that is what
/// <c>prism ion-accounting</c> measures.</para>
/// </remarks>
public sealed class TicNormalization
{
    /// <summary>The config token, at either level.</summary>
    public const string Method = "tic";

    /// <summary>The per-sample factors, written beside the results by a run that used them.</summary>
    public const string FileName = "tic_normalization.csv";

    private TicNormalization(IReadOnlyList<string> samples, double[] ticAreas, double[] log2Offsets, double median)
    {
        Samples = samples;
        TicAreas = ticAreas;
        Log2Offsets = log2Offsets;
        MedianTicArea = median;
    }

    public IReadOnlyList<string> Samples { get; }

    /// <summary>MS1 TIC area per sample (LINEAR), aligned to <see cref="Samples"/>.</summary>
    public IReadOnlyList<double> TicAreas { get; }

    /// <summary>
    /// log2(TIC area) minus the cohort median: what is SUBTRACTED from a sample's LOG2 abundances.
    /// </summary>
    public IReadOnlyList<double> Log2Offsets { get; }

    /// <summary>The cohort's median TIC area (2^median of the log2 areas).</summary>
    public double MedianTicArea { get; }

    /// <summary>
    /// The factors for <paramref name="samples"/>, from <see cref="IO.SampleTicAreas.Areas"/>.
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// A sample has no TIC area, or more than one. Neither is filled in: a sample scaled by a guess is
    /// indistinguishable, in the output, from one that was measured.
    /// </exception>
    public static TicNormalization Compute(
        IReadOnlyList<string> samples, IReadOnlyDictionary<string, IReadOnlyList<double>> ticAreas)
    {
        var missing = samples.Where(s => !ticAreas.ContainsKey(s)).ToList();
        if (missing.Count > 0)
            throw new InvalidOperationException(
                $"Normalization method 'tic' was chosen, but {missing.Count} of {samples.Count} sample(s) have "
                + $"no MS1 TIC area (blank or zero in the Skyline report): {Few(missing)}. "
                + "Skyline has none for a file without MS1 scans; for other files, re-importing the results "
                + "may supply it. Otherwise leave those replicates out or choose another normalization method.");

        var several = samples.Where(s => ticAreas[s].Count > 1).ToList();
        if (several.Count > 0)
            throw new InvalidOperationException(
                $"Normalization method 'tic' was chosen, but {several.Count} of {samples.Count} sample(s) have "
                + "more than one MS1 TIC area, so there is no single value to scale them by: "
                + Few(several.Select(s => $"{s} ({string.Join(" and ", ticAreas[s].Take(3).Select(Compact))})").ToList())
                + ". This happens when one Skyline replicate holds several result files. Import each file "
                + "as its own replicate, or choose another normalization method.");

        var areas = samples.Select(s => ticAreas[s][0]).ToArray();
        var log2 = areas.Select(Math.Log2).ToArray();
        var median = Stats.NanMedian(log2);
        return new TicNormalization(
            samples.ToArray(), areas, log2.Select(v => v - median).ToArray(), Math.Pow(2, median));
    }

    /// <summary>
    /// The checks <see cref="Compute"/> makes, before the rollup rather than after it.
    /// </summary>
    /// <param name="mayExclude">
    /// Outlier exclusion is on, so a few samples without a TIC area (failed injections, typically) may
    /// yet be dropped. Then only what exclusion is not going to cure stops the run here: several areas for
    /// one sample, or none for half the cohort or more.
    /// </param>
    /// <returns>A line for the run log when a sample's missing TIC area was let through, else null.</returns>
    public static string? CheckBeforeRollup(
        IReadOnlyList<string> samples, IReadOnlyDictionary<string, IReadOnlyList<double>> ticAreas, bool mayExclude)
    {
        var have = samples.Where(ticAreas.ContainsKey).ToList();
        if (!mayExclude || have.Count == samples.Count || 2 * have.Count <= samples.Count)
        {
            Compute(samples, ticAreas);
            return null;
        }
        Compute(have, ticAreas);
        return $"NOTE: {samples.Count - have.Count} of {samples.Count} sample(s) have no MS1 TIC area: "
            + $"{Few(samples.Except(have, StringComparer.Ordinal).ToList())}. The run will stop after the rollup "
            + "unless outlier detection excludes them.";
    }

    /// <summary>The error for a report without the column at all.</summary>
    public static InvalidOperationException NoColumn() => new(
        "Normalization method 'tic' was chosen, but the input has no 'Total Ion Current Area' (TicArea) "
        + "column. Export it with the Skyline-PRISM report, which includes it, or choose another "
        + "normalization method.");

    /// <summary>One line for the run log: the median, and how far apart the samples are.</summary>
    public string Describe()
    {
        var lowest = 0;
        var highest = 0;
        for (var i = 1; i < TicAreas.Count; i++)
        {
            if (TicAreas[i] < TicAreas[lowest]) lowest = i;
            if (TicAreas[i] > TicAreas[highest]) highest = i;
        }
        return $"MS1 TIC areas of {Samples.Count:N0} samples: median {Compact(MedianTicArea)}, "
            + $"from {Compact(TicAreas[lowest])} ({Samples[lowest]}) to {Compact(TicAreas[highest])} "
            + $"({Samples[highest]}), a {(TicAreas[highest] / TicAreas[lowest]).ToString("0.0#", CultureInfo.InvariantCulture)}-fold range.";
    }

    /// <summary>
    /// A line for the run log when low-TIC samples have many transitions without signal, else null.
    /// </summary>
    /// <remarks>
    /// The rollup fills a transition without signal with a low value shared by all runs, and a sample
    /// scaled up 9-fold has its fills scaled up 9-fold too. That is the consistent thing to do - the same
    /// signal would have been harder to see in that sample, and every other method moves the fills as
    /// well - but TIC factors are the largest PRISM applies, so an absent peptide can come out looking
    /// like a present one. The thresholds only decide who is named; every sample's fraction is in the CSV.
    /// </remarks>
    public string? DescribeScaledFills(IReadOnlyDictionary<string, double> noSignalFraction)
    {
        const double minScale = 2;
        const double minFraction = 0.05;
        var affected = Enumerable.Range(0, Samples.Count)
            .Select(i => (Sample: Samples[i], Scale: Math.Pow(2, -Log2Offsets[i]),
                Fraction: noSignalFraction.GetValueOrDefault(Samples[i])))
            .Where(s => s.Scale >= minScale && s.Fraction >= minFraction)
            .OrderByDescending(s => s.Scale * s.Fraction)
            .Select(s => string.Create(CultureInfo.InvariantCulture,
                $"{s.Sample} (scaled {s.Scale:0.0}x, {100 * s.Fraction:0}% without signal)"))
            .ToList();
        return affected.Count == 0 ? null
            : $"WARNING: {affected.Count} low-TIC sample(s) are scaled up at least {minScale:0}-fold and have no "
              + $"signal for {100 * minFraction:0}% or more of their transitions: {Few(affected)}. Those transitions "
              + "are filled with a low value before the rollup, and the fill is scaled up with everything else, so "
              + "a peptide that is absent there can look present. Check weak peptides and proteins in these samples "
              + $"against the raw areas (no_signal_fraction in {FileName}).";
    }

    /// <summary>
    /// How far peptide normalization moved each sample: the median over its peptides of
    /// (rolled-up LOG2 - normalized LOG2), aligned to <paramref name="samples"/>.
    /// </summary>
    /// <remarks>
    /// Measured from the two files rather than taken from the method's own factors, so it means the same
    /// for every method on the log2 scale (not vsn, which <see cref="Config.PrismConfig.ValidateNormalization"/>
    /// refuses here), including those that move different peptides by different amounts (rt_lowess,
    /// quantile), and is there when the peptide stage was reused from the cache. For median it is exactly
    /// the offset that was subtracted. A sample with no peptide in common has nothing to scale: 0.
    /// </remarks>
    /// <param name="rolledUp"><c>peptides_rollup.parquet</c>, LOG2.</param>
    /// <param name="normalized"><c>peptides_log2_internal.parquet</c>, LOG2, before ComBat.</param>
    public static double[] AppliedToPeptides(
        string rolledUp, string normalized, string peptideColumn, IReadOnlyList<string> samples)
    {
        using var before = IO.ParquetColumnReader.Open(rolledUp);
        using var after = IO.ParquetColumnReader.Open(normalized);
        // By key: normalization drops the peptides that have no value in any sample.
        var rowOf = new Dictionary<string, int>(StringComparer.Ordinal);
        var keysBefore = before.ReadStrings(peptideColumn);
        for (var i = 0; i < keysBefore.Length; i++)
            rowOf[keysBefore[i] ?? ""] = i;
        var rows = after.ReadStrings(peptideColumn).Select(k => rowOf[k ?? ""]).ToArray();

        var applied = new double[samples.Count];
        var moved = new double[rows.Length];
        for (var j = 0; j < samples.Count; j++)
        {
            var x = before.ReadDoubles(samples[j]);
            var y = after.ReadDoubles(samples[j]);
            for (var i = 0; i < rows.Length; i++)
                moved[i] = x[rows[i]] - y[i];
            var median = Stats.NanMedian(moved);
            applied[j] = double.IsNaN(median) ? 0 : median;
        }
        return applied;
    }

    /// <summary>
    /// The LOG2 offsets the protein step subtracts: the TIC scaling less what the peptides already had.
    /// </summary>
    public double[] Remaining(IReadOnlyList<double> appliedToPeptides) =>
        Log2Offsets.Select((offset, i) => offset - appliedToPeptides[i]).ToArray();

    /// <summary>
    /// Write <see cref="FileName"/>: per sample its TIC area, the full log2 offset and the factor that is
    /// on LINEAR abundances, then how much was applied at each level.
    /// </summary>
    /// <param name="peptides">LOG2 applied to the peptides, per sample.</param>
    /// <param name="noSignalFraction"><see cref="IO.SampleTicAreas.NoSignalFraction"/>.</param>
    /// <param name="proteins">Null when the proteins were not normalized by TIC; left blank.</param>
    public void WriteCsv(
        string path, IReadOnlyList<double> peptides, IReadOnlyList<double>? proteins,
        IReadOnlyDictionary<string, double> noSignalFraction)
    {
        var sb = new StringBuilder(
            "sample_id,tic_area,log2_offset,scale_factor,peptide_log2_applied,protein_log2_applied,"
            + "no_signal_fraction\n");
        for (var i = 0; i < Samples.Count; i++)
            sb.Append(Quote(Samples[i])).Append(',')
              .Append(Exact(TicAreas[i])).Append(',')
              .Append(Exact(Log2Offsets[i])).Append(',')
              .Append(Exact(Math.Pow(2, -Log2Offsets[i]))).Append(',')
              .Append(Exact(peptides[i])).Append(',')
              .Append(proteins is null ? "" : Exact(proteins[i])).Append(',')
              .Append(Exact(noSignalFraction.GetValueOrDefault(Samples[i]))).Append('\n');
        File.WriteAllText(path, sb.ToString());
    }

    /// <summary>What <c>parameters.json</c> records under <c>tic_normalization</c>.</summary>
    public object ToProvenance() => new Dictionary<string, object?>
    {
        ["median_tic_area"] = MedianTicArea,
        ["sample_tic_areas"] = Samples.Zip(TicAreas).ToDictionary(p => p.First, p => p.Second),
    };

    private static string Few(IReadOnlyList<string> items) =>
        string.Join(", ", items.Take(5)) + (items.Count > 5 ? $" and {items.Count - 5} more" : "");

    private static string Compact(double v) => v.ToString("0.00E+0", CultureInfo.InvariantCulture);

    private static string Exact(double v) => v.ToString("R", CultureInfo.InvariantCulture);

    private static string Quote(string s) =>
        s.IndexOfAny(new[] { ',', '"' }) >= 0 ? "\"" + s.Replace("\"", "\"\"") + "\"" : s;
}
