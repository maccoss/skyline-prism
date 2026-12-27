using System;
using System.Collections.Generic;
using System.Linq;

namespace SkylinePrism.Core.BatchCorrection;

/// <summary>
/// Reference-anchored ComBat: estimate each batch's technical effect from the REFERENCE samples
/// only - identical material run in every batch - and apply it to every sample in that batch.
///
/// <para>Standard ComBat aligns each batch to the across-batch grand mean, which assumes the batches
/// hold comparable biology; where they do not (different case/control ratios per plate, say) it
/// removes real signal. Anchoring on material that is the same everywhere makes the per-batch
/// difference purely technical by construction, so no biology is at risk and the batches need not be
/// comparable at all.</para>
///
/// <para>This is <see cref="ComBatCore"/> with a different <see cref="ComBatPlan"/> - the estimator,
/// the empirical-Bayes shrinkage, the NaN handling and the refusal to invent an unestimable scale
/// are literally the same code as standard ComBat. What differs is captured in the plan:</para>
/// <list type="bullet">
/// <item><b>Fit set</b> = the batch's reference samples; apply set = all of its samples.</item>
/// <item><b>Pooled scale</b> = <see cref="PooledScaleRule.PooledWithinBatch"/>: the fit set is
/// repeated measurements of one material, so the honest scale is their pooled within-batch variance
/// over <c>sum(n_i - 1)</c>, not the residual variance of a whole cohort.</item>
/// <item><b>Location-only batches</b> where there are fewer than 2 references: no replicates, so no
/// scale - and under <c>noReferenceBatch = "fallback"</c> the batch's own samples stand in for its
/// references, where the spread is biological and estimating a scale from it would shrink real
/// signal.</item>
/// </list>
///
/// <para>LOG2 [nFeatures, nSamples] in and out.</para>
/// </summary>
public static class ReferenceAnchoredComBat
{
    /// <summary>
    /// The batches the references cannot fully anchor, one line for each kind, for the run log: those
    /// with no reference sample, whose own average the default policy puts at the level the other batches'
    /// reference material is put at, and those with one, which get no scale correction.
    /// Empty when every batch has two or more.
    /// </summary>
    public static IReadOnlyList<string> DescribeThinBatches(
        IReadOnlyList<string> batchLabels, IReadOnlyList<bool> referenceMask, string referenceType)
    {
        var counts = batchLabels
            .Zip(referenceMask, (batch, isReference) => (batch, isReference))
            .GroupBy(x => x.batch, x => x.isReference)
            .Select(g => (Batch: g.Key, References: g.Count(r => r)))
            .OrderBy(x => x.Batch, StringComparer.Ordinal)
            .ToList();

        string Named(int references) =>
            string.Join(", ", counts.Where(c => c.References == references).Select(c => $"'{c.Batch}'"));

        var lines = new List<string>();
        if (Named(0) is { Length: > 0 } none)
            lines.Add($"WARNING: ComBat: no '{referenceType}' sample in batch(es) {none}. They are NOT "
                + "anchored: the average of each one's samples is put at the level of the other batches' "
                + "reference material, so they may not be comparable with those batches, even if balanced.");
        if (Named(1) is { Length: > 0 } one)
            lines.Add($"ComBat: only one '{referenceType}' sample in batch(es) {one}; the whole "
                + "correction there rests on that injection, and only the level is corrected, not the "
                + "spread. Compare the QC sample CVs with a run without anchoring.");
        return lines;
    }

    public static double[,] Run(
        double[,] data,
        IReadOnlyList<string> batchLabels,
        IReadOnlyList<bool> referenceMask,
        bool parPrior = true,
        string noReferenceBatch = "fallback",
        ComBatDiagnostics? diagnostics = null)
    {
        var nSamples = data.GetLength(1);
        if (batchLabels.Count != nSamples)
            throw new ArgumentException("batchLabels length must equal number of samples.");
        if (referenceMask.Count != nSamples)
            throw new ArgumentException("referenceMask length must equal number of samples.");
        if (noReferenceBatch is not ("fallback" or "skip" or "error"))
            throw new ArgumentException("noReferenceBatch must be 'fallback', 'skip', or 'error'.");
        if (!referenceMask.Any(m => m))
            throw new ArgumentException(
                "Reference-anchored ComBat requires at least one reference sample.");

        var (_, batches, batchOfSample) = ComBat.SortedBatches(batchLabels);
        if (batches.Length < 2)
            return (double[,])data.Clone();

        return ComBatCore.Run(
            data,
            ComBatPlan.ReferenceAnchored(
                batches, batchOfSample, referenceMask, noReferenceBatch, parPrior),
            diagnostics);
    }
}
