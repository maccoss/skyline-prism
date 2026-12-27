using System;
using System.Collections.Generic;
using SkylinePrism.Core.Config;
using SkylinePrism.Core.IO;

namespace SkylinePrism.Core.Pipeline;

/// <summary>
/// The fingerprint a merge is cached under: its input files, the settings it depends on, and whether those
/// files carry Skyline's Quantitative flag.
/// </summary>
/// <remarks>
/// One place, because two callers must agree: the pipeline, deciding whether to reuse a merge, and
/// <see cref="ExistingResults"/>, predicting what the pipeline will do. When they differ, every re-run warns
/// that inputs changed when none did.
/// </remarks>
internal static class MergeStamp
{
    /// <summary>
    /// Marks a merge that honored the flag, so a directory merged from the same reports before PRISM read
    /// it is rebuilt. Added only when a report has the flag: any other merges to what it always did, and
    /// its cohort keeps its cached stages.
    /// </summary>
    internal const string FlagSuffix = "|quantitative-flag";

    /// <param name="recorded">The fingerprint already in the output directory, or null.</param>
    /// <returns>The fingerprint, and the reports that do not carry the flag.</returns>
    internal static (string Fingerprint, IReadOnlyList<string> WithoutFlag) For(
        string? recorded, IReadOnlyList<string> inputs, string outputDir, PrismConfig config)
    {
        var settings = "|" + StageDependencies.Values(StageDependencies.Merge, config);
        string Stamp(bool flag) => SourceFingerprint.Preferred(
            recorded, inputs, outputDir, settings + (flag ? FlagSuffix : ""));

        var (with, without) = DuckDbMerge.QuantitativeFlagIn(inputs);
        var hasFlag = with.Count > 0;
        // A report that cannot be opened just now says nothing about the flag, but the merge made from it
        // does. Without this a reusable merge would be redone, and fail on the file it did not need.
        if (!hasFlag && without.Count < inputs.Count)
            hasFlag = string.Equals(recorded, Stamp(true), StringComparison.Ordinal);
        return (Stamp(hasFlag), without);
    }
}
