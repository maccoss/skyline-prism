using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using MathNet.Numerics.Distributions;
using SkylinePrism.Core.Numerics;

namespace SkylinePrism.Core.DifferentialAnalysis;

/// <summary>One feature's differential-abundance result (a volcano point / hit-table row).</summary>
public sealed record DifferentialRow(
    string FeatureId,
    double LogFc,
    double Fc,
    double AveExpr,
    double T,
    double PValue,
    double AdjPValue,
    double MeanA,
    double MeanB);

/// <summary>A covariate to adjust the contrast for (Sex, PMI, batch, ...).</summary>
public abstract class Covariate
{
    protected Covariate(string name, string? typeReason)
    {
        Name = name;
        TypeReason = typeReason ?? "constructed directly";
    }

    /// <summary>Covariate name, used to label design columns.</summary>
    public string Name { get; }

    /// <summary>How the covariate enters the design.</summary>
    public abstract CovariateKind Kind { get; }

    /// <summary>
    /// Why it has that type: the inference rule that decided it (<see cref="CovariateTyping.Infer"/>),
    /// or that it was set explicitly.
    /// </summary>
    public string TypeReason { get; }

    /// <summary>
    /// The type <see cref="CovariateTyping.Infer"/> gave the column, when it was built from metadata;
    /// null for one constructed directly. Differs from <see cref="Kind"/> when the type was set by hand.
    /// </summary>
    public CovariateKind? InferredKind { get; init; }

    /// <summary>The name with its type, as the outputs show it: <c>Patient (categorical)</c>.</summary>
    public string Describe() => $"{Name} ({CovariateTyping.Token(Kind)})";

    /// <summary>
    /// Build a covariate from raw metadata strings (null or blank = missing). With no
    /// <paramref name="kind"/> the type is <see cref="CovariateTyping.Infer"/>'s - numbers alone no
    /// longer make a column numeric; see there for why.
    /// </summary>
    /// <param name="name">The metadata column.</param>
    /// <param name="values">Its value per matrix column.</param>
    /// <param name="kind">The type to use, overriding the inferred one.</param>
    /// <param name="inferFrom">The values to infer the type from, when they are not
    /// <paramref name="values"/> - the whole column, when these are aligned to a subset of samples.</param>
    /// <exception cref="ArgumentException">Numeric was asked for, but a value is not a number.</exception>
    public static Covariate FromMetadata(string name, string?[] values, CovariateKind? kind = null,
        IReadOnlyList<string?>? inferFrom = null)
    {
        var guess = CovariateTyping.Infer(name, inferFrom ?? values);
        var chosen = kind ?? guess.Kind;
        var reason = kind is null
            ? "inferred: " + guess.Reason
            : kind == guess.Kind
                ? "set explicitly"
                : $"set explicitly; it would otherwise be {CovariateTyping.Token(guess.Kind)}, because {guess.Reason}";

        if (chosen == CovariateKind.Numeric)
        {
            var nums = new double[values.Length];
            for (var i = 0; i < values.Length; i++)
            {
                var v = values[i];
                if (CovariateTyping.IsMissing(v))
                    nums[i] = double.NaN;
                else if (CovariateTyping.TryNumber(v!.Trim(), out var x))
                    nums[i] = x;
                else
                    throw new ArgumentException(
                        $"'{name}' cannot be numeric: '{v}' is not a number. Fit it as categorical.");
            }

            return new NumericCovariate(name, nums, reason) { InferredKind = guess.Kind };
        }

        // A column of numbers used as categories keeps one spelling per level, so "1" and "1.0" - as a
        // spreadsheet export can mix them - are one level rather than two.
        var labels = new string?[values.Length];
        for (var i = 0; i < values.Length; i++)
        {
            var v = values[i];
            labels[i] = CovariateTyping.IsMissing(v) ? null
                : guess.AllNumeric && CovariateTyping.TryNumber(v!.Trim(), out var x)
                    ? x.ToString("R", CultureInfo.InvariantCulture)
                    : v;
        }

        return new CategoricalCovariate(name, labels, reason) { InferredKind = guess.Kind };
    }
}

/// <summary>
/// A continuous covariate. <see cref="Values"/> is indexed by matrix column (all samples), aligned to
/// the abundance matrix; <see cref="double.NaN"/> marks a missing value. A covariate missing in any
/// selected sample is skipped, as is a constant one.
/// </summary>
public sealed class NumericCovariate : Covariate
{
    public NumericCovariate(string name, double[] values, string? typeReason = null)
        : base(name, typeReason) => Values = values;

    /// <inheritdoc />
    public override CovariateKind Kind => CovariateKind.Numeric;

    /// <summary>Per-column values (aligned to the abundance matrix columns).</summary>
    public double[] Values { get; }
}

/// <summary>
/// A categorical covariate, dummy-encoded with the first level dropped (like limma's factor handling).
/// <see cref="Values"/> is indexed by matrix column; <c>null</c> marks a missing value (skips the
/// whole covariate). A dummy level collinear with the group contrast is dropped, and so is a
/// covariate nested in the groups.
/// </summary>
public sealed class CategoricalCovariate : Covariate
{
    public CategoricalCovariate(string name, string?[] values, string? typeReason = null)
        : base(name, typeReason) => Values = values;

    /// <inheritdoc />
    public override CovariateKind Kind => CovariateKind.Categorical;

    /// <summary>Per-column category labels (aligned to the abundance matrix columns).</summary>
    public string?[] Values { get; }
}

/// <summary>Result of <see cref="Differential.Run"/>: per-feature rows plus run-level summary.</summary>
public sealed class DifferentialResult
{
    internal DifferentialResult(IReadOnlyList<DifferentialRow> rows, int nA, int nB,
        int nFeaturesTotal, int nFeaturesTested, double dfResidual, double dfPrior,
        string variancePrior, IReadOnlyList<string> covariatesUsed, IReadOnlyList<string> messages,
        IReadOnlyList<string> warnings, double trendRange = double.NaN, int nSubjects = 0,
        double priorLevel = double.NaN, double blockCorrelation = double.NaN, int subjectsA = 0,
        int subjectsB = 0, IReadOnlyList<string>? covariatesAdjusted = null, double dfPooled = double.NaN,
        InteractionAxis? interaction = null)
    {
        Interaction = interaction;
        DfPooled = double.IsNaN(dfPooled) ? nFeaturesTested * dfResidual : dfPooled;
        CovariatesAdjusted = covariatesAdjusted ?? Array.Empty<string>();
        BlockCorrelation = blockCorrelation;
        SubjectsA = subjectsA;
        SubjectsB = subjectsB;
        TrendRange = trendRange;
        NSubjects = nSubjects;
        PriorLevel = priorLevel;
        Rows = rows;
        NA = nA;
        NB = nB;
        NFeaturesTotal = nFeaturesTotal;
        NFeaturesTested = nFeaturesTested;
        DfResidual = dfResidual;
        DfPrior = dfPrior;
        VariancePrior = variancePrior;
        CovariatesUsed = covariatesUsed;
        Messages = messages;
        Warnings = warnings;
    }

    /// <summary>Tested features, ascending by <see cref="DifferentialRow.PValue"/>.</summary>
    public IReadOnlyList<DifferentialRow> Rows { get; }

    /// <summary>Group A / group B sample counts.</summary>
    public int NA { get; }

    /// <summary>Group A / group B sample counts.</summary>
    public int NB { get; }

    /// <summary>Total features supplied.</summary>
    public int NFeaturesTotal { get; }

    /// <summary>
    /// Features tested: those with a contrast estimable from the samples where they were observed. A
    /// feature with missing values is fitted on its observed samples (<see cref="LinearModel.FitObserved"/>),
    /// except under the blocked design, which tests only features observed in every selected sample.
    /// </summary>
    public int NFeaturesTested { get; }

    /// <summary>
    /// Features not tested: observed in too few of the selected samples to leave a residual degree of
    /// freedom, or with no estimable contrast on them (an arm entirely missing) - or, under the blocked
    /// design, with any missing value.
    /// </summary>
    public int NFeaturesDropped => NFeaturesTotal - NFeaturesTested;

    /// <summary>
    /// Residual degrees of freedom of a feature observed in every selected sample, <c>n_samples - n_coef</c>.
    /// A feature with missing values has fewer: the observed samples less the design columns they can
    /// estimate.
    /// </summary>
    public double DfResidual { get; }

    /// <summary>
    /// The residual df summed over every feature fitted - limma's <c>sum(df.residual)</c>, the cap on
    /// <see cref="DfTotal"/>. It counts a feature with no estimable contrast too, since its variance
    /// went into the prior.
    /// </summary>
    public double DfPooled { get; }

    /// <summary>Empirical-Bayes prior degrees of freedom. May be <see cref="double.PositiveInfinity"/>.</summary>
    public double DfPrior { get; }

    /// <summary>
    /// The degrees of freedom the moderated t's p-values were computed on, for a feature observed in
    /// every selected sample: <see cref="DfResidual"/> + <see cref="DfPrior"/>, capped at
    /// <see cref="DfPooled"/>, as limma's <c>eBayes</c> caps it - so never infinite, even when
    /// <see cref="DfPrior"/> is. A feature with missing values has its own, from its own residual df.
    /// NaN for the tests that are not moderated.
    /// </summary>
    public double DfTotal => double.IsNaN(DfResidual)
        ? double.NaN
        : Differential.CappedDfTotal(DfResidual, DfPrior, DfPooled);

    /// <summary>Which variance prior was fitted (<c>limma-trend-intensity-n-peptides</c>, <c>limma-trend</c>, <c>global</c>, ...).</summary>
    public string VariancePrior { get; }

    /// <summary>
    /// The factor the intensity trend was scaled by to fit this design's residuals; NaN for every
    /// other prior.
    /// </summary>
    /// <remarks>
    /// The trend's source sets its shape only, and this is how far its own level was from the noise
    /// the design is tested against. Above 1 means the residuals are noisier than the trend's source:
    /// the usual case for control pools, which lack the study's biology. Below 1 is usual for design
    /// groups under a paired or within-subject model, whose subject block removes spread the groups
    /// still contain.
    /// </remarks>
    public double PriorLevel { get; }

    /// <summary>
    /// One line on how the intensity-trend prior was fitted, for a status line or a file header
    /// (<c>prior: intensity trend from the controls, scaled x2.01 to these residuals; prior df 3.2</c>);
    /// null for every other prior.
    /// </summary>
    public string? DescribePriorFit() => DescribePriorFitBody() is { } body ? "prior: " + body : null;

    /// <summary>
    /// <see cref="DescribePriorFit"/> without its <c>prior: </c> label, for a place that names the
    /// field itself, like the quant report's parameter table.
    /// </summary>
    public string? DescribePriorFitBody()
    {
        if (!double.IsFinite(PriorLevel))
            return null;
        var source = VariancePrior.EndsWith("controls", StringComparison.Ordinal) ? "controls" : "design groups";
        var df = double.IsPositiveInfinity(DfPrior) ? "inf" : Significant(DfPrior);
        return $"intensity trend from the {source}, scaled x{Significant(PriorLevel)} to these residuals; prior df {df}";
    }

    // Three significant figures, so a small factor is not rounded away: under a fixed "0.###" a
    // level below 0.0005 printed as "x0", which reads as a fit that failed. From 100 up, whole
    // numbers, rather than the exponent "G3" would give.
    private static string Significant(double v) =>
        Math.Abs(v) >= 100
            ? v.ToString("0", CultureInfo.InvariantCulture)
            : v.ToString("G3", CultureInfo.InvariantCulture);

    /// <summary>Design columns actually used, excluding the intercept and group term.</summary>
    public IReadOnlyList<string> CovariatesUsed { get; }

    /// <summary>
    /// The covariates that made it into the design, each with the type it was fitted as
    /// (<c>Patient (categorical)</c>, <c>Age (numeric)</c>) - what a reader needs to know what
    /// "adjusted for" meant, where <see cref="CovariatesUsed"/> lists design columns.
    /// </summary>
    public IReadOnlyList<string> CovariatesAdjusted { get; }

    /// <summary>Notes about covariates skipped or levels dropped during design construction.</summary>
    public IReadOnlyList<string> Messages { get; }

    /// <summary>Diagnostic messages from the variance-moderation step.</summary>
    public IReadOnlyList<string> Warnings { get; }

    /// <summary>
    /// The span of the trend column actually used, <c>x_max - x_min</c>; NaN for a two-arm contrast.
    /// </summary>
    /// <remarks>
    /// Recorded because <see cref="DifferentialRow.LogFc"/> on a trend is the modeled change across
    /// THIS span, not the raw slope - so the slope is <c>LogFc / TrendRange</c>, and without the
    /// span a reader cannot recover it. Reporting the change rather than the slope is what lets one
    /// effect-size threshold mean the same thing on both designs, whatever units the column is in.
    /// </remarks>
    public double TrendRange { get; }

    /// <summary>
    /// Subjects contributing to a within-subject trend or a blocked contrast; 0 for every other
    /// design.
    /// </summary>
    public int NSubjects { get; }

    /// <summary>
    /// The intra-subject correlation a <see cref="DifferentialDesign.BlockedBySubject"/> contrast was
    /// fitted at; NaN for every other design.
    /// </summary>
    public double BlockCorrelation { get; }

    /// <summary>Subjects in arm A of a blocked contrast; 0 for every other design.</summary>
    public int SubjectsA { get; }

    /// <summary>Subjects in arm B of a blocked contrast; 0 for every other design.</summary>
    public int SubjectsB { get; }

    /// <summary>Whether this result came from a subject-blocked contrast.</summary>
    public bool IsBlocked => !double.IsNaN(BlockCorrelation);

    /// <summary>
    /// The arm sizes, in samples and - for a blocked contrast - subjects
    /// (<c>A n = 28 (7 subjects), B n = 35 (8 subjects)</c>).
    /// </summary>
    /// <remarks>
    /// Subjects as well as samples because under a blocked design the subjects are what a
    /// between-subject contrast has to work with; the sample count alone would overstate it.
    /// </remarks>
    public string DescribeArms() => IsBlocked
        ? $"A n = {NA} ({SubjectsA} subjects), B n = {NB} ({SubjectsB} subjects)"
        : $"A n = {NA}, B n = {NB}";

    /// <summary>
    /// One line on the blocking, for a status line or a file header
    /// (<c>intra-subject correlation 0.495 across 15 subjects</c>); null for every other design.
    /// </summary>
    public string? DescribeBlocking() => IsBlocked
        ? $"intra-subject correlation {BlockCorrelation.ToString("0.###", CultureInfo.InvariantCulture)} "
          + $"across {NSubjects} subjects"
        : null;

    /// <summary>
    /// Whether this result came from a trend design - a slope with no arms. An interaction has a span
    /// too (<see cref="TrendRange"/>) but it also has arms, so it is not a trend here.
    /// </summary>
    public bool IsTrend => !double.IsNaN(TrendRange) && Interaction is null;

    /// <summary>
    /// The axis of a <see cref="DifferentialDesign.Interaction"/> contrast and its observed range over
    /// the samples used; null for every other design.
    /// </summary>
    /// <remarks>
    /// Under an interaction <see cref="DifferentialRow.LogFc"/> is the group-by-axis coefficient times
    /// <see cref="TrendRange"/> - B's modeled change across the range less A's - and
    /// <see cref="DifferentialRow.MeanA"/> and <see cref="DifferentialRow.MeanB"/> are each arm's own
    /// modeled change across it, so <c>MeanB - MeanA = LogFc</c>.
    /// </remarks>
    public InteractionAxis? Interaction { get; }

    /// <summary>Whether this result came from a group-by-axis interaction.</summary>
    public bool IsInteraction => Interaction is not null;
}

/// <summary>The axis of an interaction contrast, as fitted.</summary>
/// <param name="Name">The axis (<c>--trend-over</c>) as named.</param>
/// <param name="Min">The lowest axis value among the samples used.</param>
/// <param name="Max">The highest; <c>Max - Min</c> is the span the effect is reported across.</param>
public sealed record InteractionAxis(string Name, double Min, double Max)
{
    /// <summary>
    /// The sign convention, for every place that reports the effect:
    /// <c>positive = Pregnant rises faster than Pseudopregnant along Days_to_Whelp</c>.
    /// </summary>
    public string SignConvention(string aLabel, string bLabel) =>
        $"positive = {bLabel} rises faster than {aLabel} along {Name}";

    /// <summary>The observed range as one phrase: <c>Days_to_Whelp from -60 to 0 (span 60)</c>.</summary>
    public string DescribeRange()
    {
        var inv = CultureInfo.InvariantCulture;
        return $"{Name} from {Min.ToString("0.###", inv)} to {Max.ToString("0.###", inv)} "
            + $"(span {(Max - Min).ToString("0.####", inv)})";
    }
}

/// <summary>
/// Two-group differential abundance via a limma empirical-Bayes moderated t-test, ported from the
/// PRISM Differential Explorer's <c>differential</c> (prism_diff_explorer.py). Fits the shared design
/// [intercept, groupB] per feature (<see cref="LinearModel"/>), moderates the residual variances
/// (<see cref="EmpiricalBayes"/>, under the prior <see cref="DifferentialOptions.Prior"/> selects), and
/// reports the moderated t, its two-sided p-value on <c>df_residual + df_prior</c> degrees of freedom,
/// and the adjusted p-value under <see cref="DifferentialOptions.Correction"/>. B is the treatment arm,
/// so a positive <c>logFC</c> is higher in B.
///
/// <para>The simple tests (<see cref="SimpleTests"/>) and the paired designs route through the same
/// <see cref="Run(double[,], IReadOnlyList{string}, IReadOnlyList{int}, IReadOnlyList{int}, DifferentialOptions)"/>
/// entry point, so every caller gets the same row shape whichever estimator ran.</para>
/// </summary>
public static class Differential
{
    /// <summary>
    /// Run the moderated-t contrast on a LOG2 abundance matrix. <paramref name="groupAColumns"/> and
    /// <paramref name="groupBColumns"/> are disjoint column indices into
    /// <paramref name="exprLog2FeaturesBySamples"/>. A feature with missing values is fitted on the
    /// samples where it was observed, as limma's lmFit fits it (<see cref="LinearModel.FitObserved"/>),
    /// and tested if its contrast is estimable there. Optional <paramref name="covariates"/> adjust the
    /// contrast.
    /// </summary>
    /// <remarks>
    /// This overload offers only two variance priors: <see cref="VariancePrior.LimmaTrend"/> when
    /// <paramref name="trend"/> is true and the global prior otherwise. The others, including the
    /// deprecated <see cref="VariancePrior.IntensityTrend"/> and <see cref="VariancePrior.PeptideCount"/>,
    /// are selected through <see cref="DifferentialOptions.Prior"/>, whose default is chosen by level
    /// (<see cref="DifferentialOptions.ResolvedPrior"/>).
    /// </remarks>
    public static DifferentialResult Run(
        double[,] exprLog2FeaturesBySamples,
        IReadOnlyList<string> featureIds,
        IReadOnlyList<int> groupAColumns,
        IReadOnlyList<int> groupBColumns,
        int minPerGroup = 2,
        IReadOnlyList<Covariate>? covariates = null,
        bool trend = false)
        => Run(exprLog2FeaturesBySamples, featureIds, groupAColumns, groupBColumns,
            new DifferentialOptions
            {
                MinPerGroup = minPerGroup,
                Covariates = covariates,
                // The historical meaning of this flag: limma's trend, not the toolkit's. Callers that
                // want the lab's default prior pass DifferentialOptions instead.
                Prior = trend ? VariancePrior.LimmaTrend : VariancePrior.Global,
            });

    /// <summary>
    /// The moderated-t contrast under an explicit <see cref="DifferentialOptions"/>.
    /// </summary>
    public static DifferentialResult Run(
        double[,] exprLog2FeaturesBySamples,
        IReadOnlyList<string> featureIds,
        IReadOnlyList<int> groupAColumns,
        IReadOnlyList<int> groupBColumns,
        DifferentialOptions options)
    {
        // A trend has no arms, so it cannot come through the two-arm entry point. Refused rather
        // than fallen through: only Paired is handled below, so a trend request would otherwise run
        // an ordinary two-arm contrast while Describe() reported a linear trend.
        if (options.Design is DifferentialDesign.LinearTrend
            or DifferentialDesign.LinearTrendWithinSubject)
            throw new ArgumentException(
                "A linear-trend design has no A and B arms - call Differential.RunTrend with the "
                + "sample columns and their trend values instead.");
        if (options.Design == DifferentialDesign.Interaction)
            throw new ArgumentException(
                "An interaction design needs the axis values as well as the arms - call "
                + "Differential.RunInteraction instead.");

        var minPerGroup = options.MinPerGroup;
        var covariates = options.Covariates;
        var pairingMessages = new List<string>();
        IReadOnlyList<SamplePair>? pairs = null;

        if (options.Design == DifferentialDesign.Paired)
        {
            if (options.SubjectLabels is null)
                // Worded for the person reading it, not the caller: both front ends show this
                // message as it stands, and it used to name a property of this options type.
                throw new ArgumentException(
                    "A paired design needs a subject column: the metadata column that identifies "
                    + "each subject, so their two samples can be matched.");

            var resolved = PairedSamples.Resolve(options.SubjectLabels, groupAColumns, groupBColumns);
            pairs = resolved.Pairs;
            pairingMessages.AddRange(resolved.Messages);
            if (pairs.Count < minPerGroup)
                throw new ArgumentException(
                    $"A paired design needs at least {minPerGroup} matched subjects; {pairs.Count} "
                    + "matched. " + string.Join(" ", resolved.Messages));

            // From here the arms ARE the matched pairs, in a common subject order. Everything
            // downstream - the design's subject block, the per-feature fit, the per-group means
            // - then lines up by position, and an unmatched sample cannot leak into one arm only.
            groupAColumns = pairs.Select(pair => pair.AColumn).ToList();
            groupBColumns = pairs.Select(pair => pair.BColumn).ToList();
        }

        IReadOnlyList<string>? subjectOf = null;
        if (options.Design == DifferentialDesign.BlockedBySubject)
        {
            if (options.Test != DifferentialTest.ModeratedT)
                throw new ArgumentException(
                    "The blocked design needs the moderated t: the other tests treat every sample as "
                    + "independent and have no way to use the correlation between a subject's samples.");
            if (options.SubjectLabels is null)
                throw new ArgumentException(
                    "A blocked design needs a subject column: the metadata column that identifies "
                    + "each subject, so that subject's samples can be treated as correlated.");

            var selection = BlockedSamples.Resolve(options.SubjectLabels, groupAColumns, groupBColumns);
            if (selection.Dropped > 0)
                pairingMessages.Add($"{selection.Dropped} sample(s) have no subject and were left out.");

            // Between subjects the SUBJECTS are the replicates, so the per-arm minimum counts them,
            // not their samples. One subject per arm is the case that matters: its indicator is then
            // the group column itself, duplicateCorrelation answers 0 ("already in the design"), and
            // the result would be exactly the pseudo-replicated unpaired fit this design exists to
            // avoid - under a message that blamed the design rather than the arms.
            var subjectsA = selection.SubjectOf.Take(selection.A.Count).Distinct(StringComparer.Ordinal).Count();
            var subjectsB = selection.SubjectOf.Skip(selection.A.Count).Distinct(StringComparer.Ordinal).Count();
            if (subjectsA < minPerGroup || subjectsB < minPerGroup)
                throw new ArgumentException(
                    ($"A blocked design needs at least {minPerGroup} subjects in each arm: between "
                    + "subjects, the subjects are the replicates, not their samples "
                    + $"(A has {subjectsA}, B has {subjectsB}). " + string.Join(" ", pairingMessages)).TrimEnd());
            (groupAColumns, groupBColumns, subjectOf) = (selection.A, selection.B, selection.SubjectOf);
        }

        if (options.Test is DifferentialTest.PairedT or DifferentialTest.Wilcoxon)
        {
            if (pairs is null)
                throw new ArgumentException(
                    $"{options.Test} is a paired test and needs the Paired design.");
            return SimpleTests.RunPaired(exprLog2FeaturesBySamples, featureIds, pairs, options.Test,
                options.Correction, minPerGroup, Messages(options, pairingMessages));
        }

        if (options.Test != DifferentialTest.ModeratedT)
            return RunSimple(exprLog2FeaturesBySamples, featureIds, groupAColumns, groupBColumns,
                options, pairingMessages);
        var nFeatures = exprLog2FeaturesBySamples.GetLength(0);
        var nColumns = exprLog2FeaturesBySamples.GetLength(1);
        if (featureIds.Count != nFeatures)
            throw new ArgumentException(
                $"featureIds has {featureIds.Count} entries but the matrix has {nFeatures} features.",
                nameof(featureIds));

        var nA = groupAColumns.Count;
        var nB = groupBColumns.Count;
        if (nA < minPerGroup || nB < minPerGroup)
            throw new ArgumentException(
                $"Each group needs at least {minPerGroup} samples (A has {nA}, B has {nB}).");

        var seen = new HashSet<int>();
        foreach (var c in groupAColumns.Concat(groupBColumns))
        {
            if (c < 0 || c >= nColumns)
                throw new ArgumentException($"Sample column index {c} is out of range.");
            if (!seen.Add(c))
                throw new ArgumentException("Groups A and B must be disjoint (a sample is in both).");
        }

        // Selected columns in order [A..., B...]; design is [intercept, groupB].
        var cols = new int[nA + nB];
        for (var i = 0; i < nA; i++)
            cols[i] = groupAColumns[i];
        for (var i = 0; i < nB; i++)
            cols[nA + i] = groupBColumns[i];
        var nSamples = cols.Length;

        var (design, covariatesUsed, messages) = TwoArmDesign(nA, nB, cols, covariates, pairs?.Count);
        messages.InsertRange(0, pairingMessages);
        return Moderate(exprLog2FeaturesBySamples, featureIds, cols, design, options,
            PriorGroups(options, cols, nA, nB), covariatesUsed, messages,
            nA, nB, trendRange: double.NaN, nSubjects: 0, block: subjectOf);
    }

    /// <summary>
    /// Run a LINEAR TREND contrast: fit a slope against a numeric column and test whether it
    /// differs from zero.
    /// </summary>
    /// <remarks>
    /// <para><paramref name="xValues"/> is indexed by MATRIX COLUMN, like a metadata column, not by
    /// position in <paramref name="sampleColumns"/>.</para>
    ///
    /// <para><b>The reported effect is the modeled change across the observed range of x</b>, not
    /// the raw slope - see <see cref="DifferentialRow.LogFc"/> and
    /// <see cref="DifferentialResult.TrendRange"/>. A slope is in log2 per unit of x, so a threshold
    /// on it would mean something different for a column in days than for the same column in hours;
    /// the change across the range is unit-free and, for a two-level x coded 0/1, is exactly the
    /// log2 fold change. That is what lets one effect-size cut serve both designs.</para>
    ///
    /// <para>Under <see cref="DifferentialDesign.LinearTrendWithinSubject"/> a fixed-effect subject
    /// block is added, so the slope is estimated within subject. Without it, repeated measures on
    /// one subject are treated as independent and the standard error is understated.</para>
    /// </remarks>
    public static DifferentialResult RunTrend(
        double[,] exprLog2FeaturesBySamples,
        IReadOnlyList<string> featureIds,
        IReadOnlyList<int> sampleColumns,
        double[] xValues,
        DifferentialOptions options)
    {
        if (options.Design is not (DifferentialDesign.LinearTrend
            or DifferentialDesign.LinearTrendWithinSubject))
            throw new ArgumentException("RunTrend needs a linear-trend design.");

        var withinSubject = options.Design == DifferentialDesign.LinearTrendWithinSubject;
        var selection = TrendSamples.Resolve(
            sampleColumns, xValues, options.SubjectLabels?.ToArray(), withinSubject);
        var messages = new List<string>(selection.Messages);
        var cols = selection.Columns.ToArray();
        var x = selection.X.ToArray();

        if (cols.Length < Math.Max(3, options.MinPerGroup))
            throw new ArgumentException(
                $"A trend needs at least {Math.Max(3, options.MinPerGroup)} usable samples; "
                + $"{cols.Length} remained. " + string.Join(" ", messages));

        var range = x.Max() - x.Min();
        if (!(range > 0))
            throw new ArgumentException(
                "The trend column takes only one value across the selected samples, so there is no "
                + "slope to fit.");

        // [intercept, x, covariates...]. x is centered for the same reason a numeric covariate is:
        // it leaves the intercept meaning the abundance at the MEAN of x rather than at x = 0,
        // which for a column like year-of-birth is far outside the data.
        var (design, covariatesUsed, designMessages) =
            TrendDesign(x, cols, options.Covariates, withinSubject ? selection : null);
        messages.AddRange(designMessages);

        return Moderate(exprLog2FeaturesBySamples, featureIds, cols, design, options,
            PriorGroups(options, cols, nA: 0, nB: 0), covariatesUsed, messages,
            nA: cols.Length, nB: 0, trendRange: range, nSubjects: selection.SubjectCount);
    }

    /// <summary>
    /// Run a GROUP-BY-AXIS INTERACTION: whether arm B's slope along a numeric axis differs from arm
    /// A's, the <c>group:x</c> coefficient of <c>log2 ~ 1 + group + x + group:x (+ covariates)</c>.
    /// </summary>
    /// <remarks>
    /// <para><paramref name="xValues"/> and <see cref="DifferentialOptions.SubjectLabels"/> are indexed
    /// by MATRIX COLUMN, like a metadata column. Samples with no axis value are left out, and - when a
    /// subject column is given - so are samples with no subject (<see cref="InteractionSamples"/>).</para>
    /// <para>The design is <c>[1, group:x, group, x, covariates...]</c> with x centered on the samples
    /// used: the tested column second, as every design here puts it (<see cref="LinearModel.EstimableColumns"/>
    /// keeps columns left to right). Centering x changes the meaning of the group column - the
    /// difference at the mean of x rather than at x = 0 - but not the interaction coefficient or its
    /// standard error, so the test is limma's on the uncentered <c>~ group * x</c>.</para>
    /// <para>With <see cref="DifferentialOptions.SubjectLabels"/> the samples of a subject are modeled
    /// as correlated - limma's <c>duplicateCorrelation</c> then <c>lmFit(block =, correlation =)</c> -
    /// through the same path as <see cref="DifferentialDesign.BlockedBySubject"/>; without, each sample
    /// is independent and a feature with missing values is fitted on its observed samples.</para>
    /// <para>The reported effect is the coefficient times the span of x over the samples used, so
    /// <c>--min-log2fc</c> means a difference in modeled change across the observed range, in log2
    /// units, as on a trend. Positive means B rises faster than A (A is the reference).</para>
    /// </remarks>
    public static DifferentialResult RunInteraction(
        double[,] exprLog2FeaturesBySamples,
        IReadOnlyList<string> featureIds,
        IReadOnlyList<int> groupAColumns,
        IReadOnlyList<int> groupBColumns,
        IReadOnlyList<double> xValues,
        DifferentialOptions options)
    {
        if (options.Design != DifferentialDesign.Interaction)
            throw new ArgumentException("RunInteraction needs the interaction design.");
        if (options.Test != DifferentialTest.ModeratedT)
            throw new ArgumentException(
                "The interaction design needs the moderated t: the simple tests compare two groups and "
                + "have no way to fit a slope in each.");
        if (featureIds.Count != exprLog2FeaturesBySamples.GetLength(0))
            throw new ArgumentException(
                $"featureIds has {featureIds.Count} entries but the matrix has "
                + $"{exprLog2FeaturesBySamples.GetLength(0)} features.", nameof(featureIds));

        var nColumns = exprLog2FeaturesBySamples.GetLength(1);
        var seen = new HashSet<int>();
        foreach (var c in groupAColumns.Concat(groupBColumns))
        {
            if (c < 0 || c >= nColumns)
                throw new ArgumentException($"Sample column index {c} is out of range.");
            if (!seen.Add(c))
                throw new ArgumentException("Groups A and B must be disjoint (a sample is in both).");
        }

        var selection = InteractionSamples.Resolve(groupAColumns, groupBColumns, xValues, options.SubjectLabels);
        var messages = new List<string>(selection.Messages);
        var nA = selection.A.Count;
        var nB = selection.B.Count;
        var x = selection.X.ToArray();

        // Each arm needs its own slope: enough samples, and at least two distinct axis values, or its
        // slope - and so the difference between the slopes - is not estimable at all.
        var minPerGroup = options.MinPerGroup;
        var distinctA = x.Take(nA).Distinct().Count();
        var distinctB = x.Skip(nA).Distinct().Count();
        if (nA < minPerGroup || nB < minPerGroup || distinctA < 2 || distinctB < 2)
            throw new ArgumentException(
                ($"An interaction needs at least {minPerGroup} samples and two distinct axis values in "
                + $"each arm, to fit a slope in each (A has {nA} samples at {distinctA} value(s), B has "
                + $"{nB} at {distinctB}). " + string.Join(" ", messages)).TrimEnd());

        var cols = selection.A.Concat(selection.B).ToArray();
        var group = new double[cols.Length];
        for (var s = nA; s < cols.Length; s++)
            group[s] = 1.0;
        var mean = x.Average();
        var centered = x.Select(v => v - mean).ToArray();

        var (design, covariatesUsed, designMessages) = InteractionDesign(group, centered, cols, options.Covariates);
        messages.AddRange(designMessages);

        var axis = new InteractionAxis(options.TrendColumn ?? "x", x.Min(), x.Max());
        return Moderate(exprLog2FeaturesBySamples, featureIds, cols, design, options,
            PriorGroups(options, cols, nA, nB), covariatesUsed, messages,
            nA, nB, trendRange: axis.Max - axis.Min, nSubjects: 0, block: selection.SubjectOf,
            interaction: axis);
    }

    /// <summary>
    /// The interaction design as the run fits it: <c>[1, group:x, group, x, covariates...]</c> over
    /// the centered axis. The covariates go through the two-arm builder, so nesting in and confounding
    /// with the groups are handled - and said - exactly as for a two-arm contrast.
    /// </summary>
    private static (double[,] Design, List<string> CovariatesUsed, List<string> Messages) InteractionDesign(
        double[] group, double[] centeredX, int[] cols, IReadOnlyList<Covariate>? covariates)
    {
        var (twoArm, covariatesUsed, messages) = BuildDesign(group, "group", cols, covariates);
        var n = group.Length;
        var nCovariates = twoArm.GetLength(1) - 2;
        var design = new double[n, 4 + nCovariates];
        for (var s = 0; s < n; s++)
        {
            design[s, 0] = 1.0;
            design[s, InteractionColumn] = group[s] * centeredX[s];
            design[s, 2] = group[s];
            design[s, ReferenceSlopeColumn] = centeredX[s];
            for (var c = 0; c < nCovariates; c++)
                design[s, 4 + c] = twoArm[s, 2 + c];
        }

        return (design, covariatesUsed, messages);
    }

    // The interaction design's columns that are read back: the tested one, and arm A's own slope.
    private const int InteractionColumn = 1;
    private const int ReferenceSlopeColumn = 3;

    /// <summary>
    /// Fit the shared design, moderate the variances and build the rows. Everything after the
    /// design matrix is the same for every design, so it lives here once.
    /// </summary>
    /// <remarks>
    /// <paramref name="trendRange"/> being finite is what marks a trend: the coefficient is then
    /// scaled to the change across that range before it is reported, and the two per-arm means
    /// become the fitted ends of the line rather than group averages. Everything else - the fit,
    /// the prior, the moderated t, the correction, the ordering - is identical, which is the point.
    /// </remarks>
    private static DifferentialResult Moderate(
        double[,] exprLog2FeaturesBySamples,
        IReadOnlyList<string> featureIds,
        int[] cols,
        double[,] design,
        DifferentialOptions options,
        IReadOnlyList<IReadOnlyList<int>> priorGroups,
        List<string> covariatesUsed,
        List<string> messages,
        int nA,
        int nB,
        double trendRange,
        int nSubjects,
        IReadOnlyList<string>? block = null,
        InteractionAxis? interaction = null)
    {
        const int coefIdx = 1; // the tested term is always the second design column
        // A span with no interaction is a trend (no arms); an interaction has both.
        var isTrend = !double.IsNaN(trendRange) && interaction is null;
        var companionIdx = interaction is null ? -1 : ReferenceSlopeColumn;
        double[]? slopeA = null;
        var nFeatures = exprLog2FeaturesBySamples.GetLength(0);
        var nSamples = cols.Length;
        var nParams = design.GetLength(1);
        if (nSamples - nParams < 1)
            throw new ArgumentException(
                $"Not enough residual degrees of freedom (n={nSamples}, params={nParams}). "
                + ColumnsPerCovariate(options.Covariates, covariatesUsed)
                + "Use more samples or fewer covariates.");
        if (LinAlg.MatrixRank(design) < nParams)
            throw new ArgumentException(
                "Design matrix is rank-deficient (covariates collinear with each other or with group).");

        // Fit every feature. Unblocked designs fit a feature with missing values on its observed
        // samples, as limma's lmFit does (LinearModel.FitObserved): a subject with no value drops out
        // of that feature's comparison, and a feature with no estimable contrast - an arm entirely
        // missing - is not tested but still informs the prior and the pooled df. The blocked design
        // keeps the complete-case filter: limma refits such a feature on the correlation matrix of its
        // observed samples, which the blocked fit here does not do.
        var fitted = new List<int>(nFeatures);
        double[] variances, dfResidual, amean, coefficient, stdevUnscaled;
        var blockCorrelation = double.NaN;
        int subjectsA = 0, subjectsB = 0;
        var withMissing = 0;
        if (block is null)
        {
            var fit = LinearModel.FitObserved(exprLog2FeaturesBySamples, cols, design, coefIdx, companionIdx);
            for (var f = 0; f < nFeatures; f++)
                if (fit.DfResidual[f] > 0 && double.IsFinite(fit.Sigma[f]))
                {
                    fitted.Add(f);
                    if (fit.NObserved[f] < nSamples)
                        withMissing++;
                }

            variances = fitted.Select(f => fit.Sigma[f] * fit.Sigma[f]).ToArray();
            dfResidual = fitted.Select(f => fit.DfResidual[f]).ToArray();
            amean = fitted.Select(f => fit.Amean[f]).ToArray();
            coefficient = fitted.Select(f => fit.Coefficient[f]).ToArray();
            stdevUnscaled = fitted.Select(f => fit.StdevUnscaled[f]).ToArray();
            if (fit.Companion is { } companion)
                slopeA = fitted.Select(f => companion[f]).ToArray();
        }
        else
        {
            // Complete-case filter: a feature is tested only if observed in every selected sample. A
            // value that is not finite is missing here too, as everywhere in the moderated t.
            for (var f = 0; f < nFeatures; f++)
            {
                var complete = true;
                for (var s = 0; s < nSamples; s++)
                    if (!double.IsFinite(exprLog2FeaturesBySamples[f, cols[s]]))
                    {
                        complete = false;
                        break;
                    }

                if (complete)
                    fitted.Add(f);
            }

            if (fitted.Count == 0)
                throw new InvalidOperationException("No feature is observed across every selected sample.");

            var mk = new double[fitted.Count, nSamples];
            for (var i = 0; i < fitted.Count; i++)
            for (var s = 0; s < nSamples; s++)
                mk[i, s] = exprLog2FeaturesBySamples[fitted[i], cols[s]];

            blockCorrelation = BlockCorrelation(mk, design, block, messages);
            var fit = LinearModel.FitBlocked(mk, design, block, blockCorrelation);
            nSubjects = block.Distinct(StringComparer.Ordinal).Count();
            subjectsA = block.Take(nA).Distinct(StringComparer.Ordinal).Count();
            subjectsB = block.Skip(nA).Distinct(StringComparer.Ordinal).Count();

            variances = fit.Sigma.Select(s => s * s).ToArray();
            dfResidual = Enumerable.Repeat(fit.DfResidual, fitted.Count).ToArray();
            amean = fit.Amean;
            coefficient = Enumerable.Range(0, fitted.Count).Select(i => fit.Coefficients[i, coefIdx]).ToArray();
            stdevUnscaled = Enumerable.Repeat(fit.StdevUnscaled[coefIdx], fitted.Count).ToArray();
            if (companionIdx >= 0)
                slopeA = Enumerable.Range(0, fitted.Count).Select(i => fit.Coefficients[i, companionIdx]).ToArray();
        }

        if (fitted.Count == 0)
            throw new InvalidOperationException(
                "No feature is observed in enough of the selected samples to leave a residual degree of freedom.");

        // Say what the missing values did, so a feature fitted on fewer samples - or not tested at
        // all - is never a silent difference from a complete one.
        if (block is null)
        {
            var noContrast = coefficient.Count(c => !double.IsFinite(c));
            if (withMissing > 0)
                messages.Add($"{withMissing} feature(s) with missing values were fitted on the samples where "
                    + "they were observed, as limma's lmFit fits them.");
            if (noContrast > 0)
                messages.Add($"{noContrast} feature(s) have no estimable contrast on their observed samples (for "
                    + "example a whole arm missing): not tested, but their residual variance informs the prior.");
        }

        // A prior that conditions on peptide count is protein level only: refuse anything else, as
        // proteomics-toolkit does, before fitting it (ProteinLevelCounts).
        if (DifferentialTokens.UsesPeptideCounts(options.ResolvedPrior))
            ProteinLevelCounts.Check(options.PeptideCounts, featureIds, options.ResolvedPrior);

        var (squeezed, variancePrior, priorLevel) = FitPrior(
            options, exprLog2FeaturesBySamples, priorGroups, variances, dfResidual, amean, fitted, messages,
            cols);

        // limma's sum(df.residual): every feature fitted, including one with no estimable contrast.
        var dfPooled = NumpyMath.PairwiseSum(dfResidual);

        var rowList = new List<DifferentialRow>(fitted.Count);
        var pList = new List<double>(fitted.Count);
        var groupA = new List<double>(nA);
        var groupB = new List<double>(nB);
        for (var i = 0; i < fitted.Count; i++)
        {
            var coef = coefficient[i];
            if (!double.IsFinite(coef))
                continue;

            var dfTotal = CappedDfTotal(dfResidual[i], squeezed.DfPrior, dfPooled);
            var t = coef / (stdevUnscaled[i] * Math.Sqrt(squeezed.VarPost[i]));
            var p = ModeratedPValue(t, dfTotal);

            // The reported effect. On a trend the coefficient is log2 per unit of x, so it is
            // scaled to the span actually measured; on a two-arm contrast the span is 1 by
            // construction and this is the coefficient itself.
            var effect = double.IsNaN(trendRange) ? coef : coef * trendRange;

            double meanA, meanB;
            if (interaction is not null)
            {
                // Each arm's own modeled change across the span: A's slope, and A's plus the
                // difference. Their difference is the reported effect, as for every other design.
                meanA = slopeA![i] * trendRange;
                meanB = meanA + effect;
            }
            else if (isTrend)
            {
                // The fitted line's two ends, centered on the feature's own mean - so their
                // difference is exactly the reported effect. An intercept-based pair would be the
                // REFERENCE subject's trajectory under a within-subject design, not the average one.
                meanA = amean[i] - effect / 2.0;
                meanB = amean[i] + effect / 2.0;
            }
            else
            {
                // Each arm's mean over the samples where the feature was observed.
                groupA.Clear();
                groupB.Clear();
                for (var s = 0; s < nA; s++)
                    if (double.IsFinite(exprLog2FeaturesBySamples[fitted[i], cols[s]]))
                        groupA.Add(exprLog2FeaturesBySamples[fitted[i], cols[s]]);
                for (var s = 0; s < nB; s++)
                    if (double.IsFinite(exprLog2FeaturesBySamples[fitted[i], cols[nA + s]]))
                        groupB.Add(exprLog2FeaturesBySamples[fitted[i], cols[nA + s]]);
                meanA = groupA.Count > 0 ? NumpyMath.Mean(groupA.ToArray()) : double.NaN;
                meanB = groupB.Count > 0 ? NumpyMath.Mean(groupB.ToArray()) : double.NaN;
            }

            pList.Add(p);
            rowList.Add(new DifferentialRow(
                featureIds[fitted[i]], effect, Math.Pow(2.0, effect), amean[i], t, p,
                double.NaN, meanA, meanB));
        }

        var nTested = rowList.Count;
        var adj = Fdr.Adjust(pList.ToArray(), options.Correction);
        var rows = new DifferentialRow[nTested];
        for (var i = 0; i < nTested; i++)
            rows[i] = rowList[i] with { AdjPValue = adj[i] };

        var ordered = OrderByPValue(rows);

        return new DifferentialResult(ordered, nA, nB, nFeatures, nTested, nSamples - nParams,
            squeezed.DfPrior, variancePrior, covariatesUsed, messages, squeezed.Warnings,
            trendRange, nSubjects, priorLevel, blockCorrelation, subjectsA, subjectsB,
            DescribeAdjusted(options.Covariates, covariatesUsed), dfPooled, interaction);
    }

    /// <summary>
    /// Which covariates the design columns came from, for the residual-df refusal - a categorical
    /// covariate takes one column per level after the first, so one with many levels can use up the
    /// samples on its own, and the refusal has to say which.
    /// </summary>
    private static string ColumnsPerCovariate(IReadOnlyList<Covariate>? covariates, List<string> used)
    {
        if (covariates is not { Count: > 0 })
            return string.Empty;
        var inDesign = new HashSet<string>(used, StringComparer.Ordinal);
        var parts = covariates
            .Select(c => (c, n: c switch
            {
                NumericCovariate => inDesign.Contains(c.Name) ? 1 : 0,
                CategoricalCovariate cat => cat.Values.Where(v => v is not null).Distinct()
                    .Count(v => inDesign.Contains($"{c.Name}_{v}")),
                _ => 0,
            }))
            .Where(x => x.n > 0)
            .Select(x => $"{x.c.Describe()} takes {x.n} column{(x.n == 1 ? "" : "s")}")
            .ToList();
        if (parts.Count == 0)
            return string.Empty;
        var hint = covariates.Any(c => c.Kind == CovariateKind.Categorical)
            ? " A categorical covariate takes a column per level after the first; one with many levels may be meant as numeric."
            : string.Empty;
        return string.Join("; ", parts) + "." + hint + " ";
    }

    /// <summary>
    /// Each covariate that contributed at least one design column, named with its type. A numeric
    /// covariate's column carries its name; a categorical one's columns are <c>name_level</c>.
    /// </summary>
    private static List<string> DescribeAdjusted(IReadOnlyList<Covariate>? covariates, List<string> used)
    {
        var inDesign = new HashSet<string>(used, StringComparer.Ordinal);
        return covariates?
            .Where(c => c switch
            {
                NumericCovariate => inDesign.Contains(c.Name),
                CategoricalCovariate cat => cat.Values.Any(v => v is not null && inDesign.Contains($"{c.Name}_{v}")),
                _ => false,
            })
            .Select(c => c.Describe())
            .ToList() ?? new List<string>();
    }

    /// <summary>
    /// The consensus intra-subject correlation for a blocked contrast, over the features being tested.
    /// </summary>
    /// <remarks>
    /// Estimated on the same complete features the fit uses, as limma users pass one matrix to both
    /// <c>duplicateCorrelation</c> and <c>lmFit</c>. Where limma answers 0 without estimating - every
    /// subject sampled once, or the subjects already in the design - the fit is the ordinary unpaired
    /// one, and that is said. Where no feature yields an estimate at all, limma's <c>lmFit</c> stops
    /// with an error, and so does this, rather than fitting at a correlation nobody estimated.
    /// </remarks>
    private static double BlockCorrelation(double[,] mk, double[,] design, IReadOnlyList<string> block,
        List<string> messages)
    {
        var dc = DuplicateCorrelation.Estimate(mk, design, block);
        if (dc.Degenerate is { } why)
        {
            messages.Add($"The intra-subject correlation was set to 0 because {why}, so this is the "
                + "ordinary fit with every sample independent.");
            return 0.0;
        }

        if (double.IsNaN(dc.Consensus))
            throw new ArgumentException(
                "No feature had enough samples and subjects to estimate the intra-subject correlation: "
                + "each needs more samples than coefficients plus two, at least two subjects, and fewer "
                + "subjects than samples minus one.");

        var estimated = dc.AtanhCorrelations.Count(double.IsFinite);
        if (estimated < dc.AtanhCorrelations.Length)
            messages.Add($"The intra-subject correlation was estimated from {estimated} of "
                + $"{dc.AtanhCorrelations.Length} features; the rest gave no estimate.");
        return dc.Consensus;
    }

    /// <summary>
    /// Order rows by p-value with NaN LAST.
    /// </summary>
    /// <remarks>
    /// A plain <c>OrderBy(r =&gt; r.PValue)</c> puts them FIRST: .NET's double comparer ranks NaN
    /// below every number, so the features a test could not evaluate at all - a constant row, an
    /// empty arm - lead the hit table, the CSV and anything that takes the top n. The tests return
    /// NaN specifically to avoid an infinity sorting to the top; sorting has to agree with that
    /// intent rather than quietly undo it.
    /// </remarks>
    internal static DifferentialRow[] OrderByPValue(IEnumerable<DifferentialRow> rows) =>
        rows.OrderBy(r => double.IsNaN(r.PValue) ? 1 : 0)
            .ThenBy(r => r.PValue)
            .ToArray();

    /// <summary>
    /// Build the design matrix [intercept, groupB, covariate columns...]. Numeric covariates are
    /// mean-centered; categorical covariates are dummy-encoded with the first (sorted) level dropped.
    /// A covariate missing in any selected sample, or constant, is skipped; a dummy level collinear
    /// with the group is dropped. Every skip/drop is recorded in the returned messages.
    /// </summary>

    /// <summary>
    /// Append a fixed-effect subject block: one indicator per subject after the first, which the
    /// intercept already spans.
    /// </summary>
    /// <remarks>
    /// The general form of <see cref="WithSubjectBlock"/>, which can assume exactly two samples per
    /// subject in a known order. Here a subject has any number of samples, so the block is built
    /// from an explicit subject index per sample.
    /// </remarks>
    private static double[,] WithSubjectDummies(double[,] design, IReadOnlyList<int> subjectOf, int nSubjects)
    {
        var nSamples = design.GetLength(0);
        var nParams = design.GetLength(1);
        if (nSubjects < 2)
            return design;

        var widened = new double[nSamples, nParams + nSubjects - 1];
        for (var s = 0; s < nSamples; s++)
        {
            for (var c = 0; c < nParams; c++)
                widened[s, c] = design[s, c];
            // Subject 0 is the reference level and gets no column.
            if (subjectOf[s] > 0)
                widened[s, nParams + subjectOf[s] - 1] = 1.0;
        }

        return widened;
    }

    /// <summary>
    /// Drop covariate columns a subject block would make redundant, naming them.
    /// </summary>
    /// <remarks>
    /// A covariate constant within every subject - sex, genotype, birth year, the usual things to
    /// tick - is exactly a linear combination of the subject block, so leaving it in makes the
    /// design rank-deficient and the run dies on a check that names neither the covariate nor a
    /// block the user never asked for. This is not a limitation of the implementation: a
    /// within-subject slope cannot estimate a between-subject effect, because the block has already
    /// absorbed it.
    /// </remarks>
    private static (double[,] Design, List<string> Used) DropWithinSubjectCollinear(
        double[,] design, List<string> covariatesUsed, IReadOnlyList<int> subjectOf,
        List<string> messages)
    {
        var nSamples = design.GetLength(0);
        var nParams = design.GetLength(1);
        const int firstCovariate = 2; // [intercept, term, covariates...]
        if (nParams <= firstCovariate)
            return (design, covariatesUsed);

        var firstRowOfSubject = new Dictionary<int, int>();
        for (var s = 0; s < nSamples; s++)
            if (!firstRowOfSubject.ContainsKey(subjectOf[s]))
                firstRowOfSubject[subjectOf[s]] = s;

        var keep = new List<int>();
        var kept = new List<string>();
        var dropped = new List<string>();
        for (var c = 0; c < nParams; c++)
        {
            if (c < firstCovariate)
            {
                keep.Add(c);
                continue;
            }

            var constantWithinSubject = true;
            for (var s = 0; s < nSamples && constantWithinSubject; s++)
                if (design[s, c] != design[firstRowOfSubject[subjectOf[s]], c])
                    constantWithinSubject = false;

            var name = covariatesUsed[c - firstCovariate];
            if (constantWithinSubject)
                dropped.Add(name);
            else
            {
                keep.Add(c);
                kept.Add(name);
            }
        }

        if (dropped.Count == 0)
            return (design, covariatesUsed);

        messages.Add(
            $"{dropped.Count} covariate(s) are constant within every subject, so a within-subject "
            + $"slope cannot estimate them, and they were dropped ({string.Join(", ", dropped)}).");

        var reduced = new double[nSamples, keep.Count];
        for (var s = 0; s < nSamples; s++)
        for (var c = 0; c < keep.Count; c++)
            reduced[s, c] = design[s, keep[c]];

        return (reduced, kept);
    }

    /// <summary>
    /// Drop covariate columns that the subject block will make redundant, naming them.
    /// </summary>
    /// <remarks>
    /// A covariate constant within every subject carries no information a within-subject contrast
    /// can use - the subject block absorbs it entirely - so its column is exactly a linear
    /// combination of the block. Detected by the definition rather than by a rank test, because the
    /// definition is what can be explained to a reader.
    /// </remarks>
    private static (double[,] Design, List<string> Used) DropSubjectCollinear(
        double[,] design, List<string> covariatesUsed, int nPairs, List<string> messages)
    {
        var nSamples = design.GetLength(0);
        var nParams = design.GetLength(1);
        const int firstCovariate = 2; // [intercept, group, covariates...]
        if (nParams <= firstCovariate || nPairs < 1)
            return (design, covariatesUsed);

        var keep = new List<int>();
        var dropped = new List<string>();
        for (var c = 0; c < nParams; c++)
        {
            if (c < firstCovariate)
            {
                keep.Add(c);
                continue;
            }

            var constantWithinSubject = true;
            for (var j = 0; j < nPairs && constantWithinSubject; j++)
                if (design[j, c] != design[nPairs + j, c])
                    constantWithinSubject = false;

            if (constantWithinSubject)
            {
                var name = c - firstCovariate < covariatesUsed.Count
                    ? covariatesUsed[c - firstCovariate]
                    : $"column {c}";
                dropped.Add(name);
            }
            else
            {
                keep.Add(c);
            }
        }

        if (dropped.Count == 0)
            return (design, covariatesUsed);

        messages.Add($"Covariate(s) {string.Join(", ", dropped)} are constant within each subject, so "
            + "the paired design's subject block already accounts for them - they were dropped. A "
            + "within-subject contrast cannot estimate a between-subject effect.");

        var reduced = new double[nSamples, keep.Count];
        for (var r = 0; r < nSamples; r++)
            for (var k = 0; k < keep.Count; k++)
                reduced[r, k] = design[r, keep[k]];

        var used = covariatesUsed.Where(n => !dropped.Contains(n)).ToList();
        return (reduced, used);
    }

    /// <summary>
    /// Append a fixed-effect subject block to a paired design: one indicator per subject after the
    /// first, each marking that subject's two samples.
    /// </summary>
    /// <remarks>
    /// <para>This is what makes the contrast a WITHIN-subject one. Without it every subject's overall
    /// level is part of the residual, so between-subject variation - which a paired design exists to
    /// remove - inflates the variance and costs the test its power.</para>
    /// <para>A FIXED effect, not a random one, matching the lab's toolkit
    /// (<c>statistical_analysis.py:1321</c>). A random intercept would be a mixed model, which is a
    /// different estimator and is not implemented. The first subject is dropped, as always with
    /// indicator coding, because the intercept already spans it.</para>
    /// <para>The columns are positional: the caller has already reduced the arms to matched pairs in
    /// a common subject order, so subject j is at row j in arm A and row <c>nPairs + j</c> in arm B.</para>
    /// </remarks>
    private static double[,] WithSubjectBlock(double[,] design, int nPairs)
    {
        var nSamples = design.GetLength(0);
        var nParams = design.GetLength(1);
        var extra = nPairs - 1;
        if (extra <= 0)
            return design;

        var widened = new double[nSamples, nParams + extra];
        for (var r = 0; r < nSamples; r++)
        for (var c = 0; c < nParams; c++)
            widened[r, c] = design[r, c];

        for (var j = 1; j < nPairs; j++)
        {
            widened[j, nParams + j - 1] = 1.0;          // arm A half
            widened[nPairs + j, nParams + j - 1] = 1.0; // arm B half
        }

        return widened;
    }

    /// <summary>Pairing notes plus whatever the options themselves make unusable.</summary>
    private static List<string> Messages(DifferentialOptions options, List<string> pairingMessages)
    {
        var messages = new List<string>(pairingMessages);
        if (options.Covariates is { Count: > 0 } cov)
            messages.Add($"{options.Describe()} cannot adjust for covariates "
                + $"({string.Join(", ", cov.Select(c => c.Name))}) - it has no design matrix to put "
                + "them in. Use the moderated t for an adjusted contrast.");
        return messages;
    }

    /// <summary>
    /// What the design will do with <paramref name="covariate"/> in a two-arm contrast over these
    /// arms - skip it, drop it, warn about it - before anything is run: the messages
    /// <see cref="Run(double[,], IReadOnlyList{string}, IReadOnlyList{int}, IReadOnlyList{int}, DifferentialOptions)"/>
    /// would report for it, and none when it goes in as it is.
    /// </summary>
    /// <remarks>
    /// Produced by the same design builder the run uses, on the covariate alone, so a note shown
    /// beside a covariate cannot disagree with what the run then does with it. Alone, because the
    /// point is to say what is wrong with THIS column; a clash between two covariates still surfaces
    /// when the contrast runs.
    /// </remarks>
    public static IReadOnlyList<string> CovariateNotes(Covariate covariate,
        IReadOnlyList<int> groupAColumns, IReadOnlyList<int> groupBColumns, DifferentialOptions options)
    {
        // The same pairing the run does, so a paired design's preview sees the matched subjects and
        // the subject block - which is what drops a covariate constant within subject.
        int? nPairs = null;
        if (options.Design == DifferentialDesign.Paired)
        {
            if (options.SubjectLabels is null)
                return Array.Empty<string>();
            var pairs = PairedSamples.Resolve(options.SubjectLabels, groupAColumns, groupBColumns).Pairs;
            if (pairs.Count == 0)
                return Array.Empty<string>();
            groupAColumns = pairs.Select(p => p.AColumn).ToList();
            groupBColumns = pairs.Select(p => p.BColumn).ToList();
            nPairs = pairs.Count;
        }
        else if (options.Design == DifferentialDesign.BlockedBySubject && options.SubjectLabels is not null)
        {
            // The blocked run leaves out samples with no subject, so its preview does too.
            var blocked = BlockedSamples.Resolve(options.SubjectLabels, groupAColumns, groupBColumns);
            groupAColumns = blocked.A;
            groupBColumns = blocked.B;
        }

        var cols = groupAColumns.Concat(groupBColumns).ToArray();
        return TwoArmDesign(groupAColumns.Count, groupBColumns.Count, cols, new[] { covariate }, nPairs).Messages;
    }

    /// <summary>
    /// <see cref="CovariateNotes(Covariate, IReadOnlyList{int}, IReadOnlyList{int}, DifferentialOptions)"/>
    /// for a trend over <paramref name="sampleColumns"/>, resolved as
    /// <see cref="RunTrend"/> resolves it (<paramref name="xValues"/> indexed by matrix column).
    /// </summary>
    public static IReadOnlyList<string> CovariateNotes(Covariate covariate, IReadOnlyList<int> sampleColumns,
        double[] xValues, DifferentialOptions options)
    {
        var withinSubject = options.Design == DifferentialDesign.LinearTrendWithinSubject;
        var selection = TrendSamples.Resolve(sampleColumns, xValues, options.SubjectLabels?.ToArray(), withinSubject);
        if (selection.Columns.Count < 2 || !(selection.X.Max() - selection.X.Min() > 0))
            return Array.Empty<string>();
        return TrendDesign(selection.X.ToArray(), selection.Columns.ToArray(), new[] { covariate },
            withinSubject ? selection : null).Messages;
    }

    /// <summary>
    /// The two-arm design as the run fits it: <c>[1, group, covariates]</c>, then - for a paired
    /// design over <paramref name="nPairs"/> matched subjects - covariates constant within subject
    /// dropped and the subject block added. One path for the run and for its preview.
    /// </summary>
    private static (double[,] Design, List<string> CovariatesUsed, List<string> Messages) TwoArmDesign(
        int nA, int nB, int[] cols, IReadOnlyList<Covariate>? covariates, int? nPairs)
    {
        var (design, covariatesUsed, messages) = BuildDesign(nA, nB, cols, covariates);
        if (nPairs is { } n)
        {
            // Sex, age, genotype, diagnosis - the most natural things to tick in a paired design -
            // are all constant within a subject, and therefore exactly collinear with the subject
            // block. Left in, the design is rank-deficient and the run dies on a check that names
            // neither the covariate nor a block the user never asked for. Dropping them here, and
            // saying so, matches how BuildDesign already handles a dummy collinear with the group.
            // Note this is not a limitation of the implementation: a within-subject contrast cannot
            // estimate a between-subject effect, because the subject block has already absorbed it.
            (design, covariatesUsed) = DropSubjectCollinear(design, covariatesUsed, n, messages);
            design = WithSubjectBlock(design, n);
        }

        return (design, covariatesUsed, messages);
    }

    /// <summary>
    /// The trend design as the run fits it: <c>[1, x - mean(x), covariates]</c>, plus - within
    /// subject - covariates constant within subject dropped and the subject indicators added.
    /// </summary>
    private static (double[,] Design, List<string> CovariatesUsed, List<string> Messages) TrendDesign(
        double[] x, int[] cols, IReadOnlyList<Covariate>? covariates, TrendSelection? withinSubject)
    {
        var mean = x.Average();
        var (design, covariatesUsed, messages) =
            BuildTrendDesign(x.Select(v => v - mean).ToArray(), cols, covariates);
        if (withinSubject is { } selection)
        {
            (design, covariatesUsed) = DropWithinSubjectCollinear(
                design, covariatesUsed, selection.SubjectOf, messages);
            design = WithSubjectDummies(design, selection.SubjectOf, selection.SubjectCount);
        }

        return (design, covariatesUsed, messages);
    }

    private static (double[,] Design, List<string> CovariatesUsed, List<string> Messages) BuildDesign(
        int nA, int nB, int[] cols, IReadOnlyList<Covariate>? covariates)
    {
        var nSamples = nA + nB;
        var grp = new double[nSamples];
        for (var s = nA; s < nSamples; s++)
            grp[s] = 1.0;
        return BuildDesign(grp, "group", cols, covariates);
    }

    /// <summary>
    /// <c>[intercept, x, covariates...]</c> for a trend, where x is the CENTERED trend value.
    /// </summary>
    /// <remarks>
    /// The covariate handling is shared with the two-arm design rather than copied, because it is
    /// the part with the rules worth keeping identical - missing values skipped, constants skipped,
    /// numerics centered, categoricals dummy-coded dropping the first sorted level.
    /// </remarks>
    private static (double[,] Design, List<string> CovariatesUsed, List<string> Messages)
        BuildTrendDesign(double[] centeredX, int[] cols, IReadOnlyList<Covariate>? covariates)
        => BuildDesign(centeredX, "the trend", cols, covariates);

    /// <summary>
    /// Build <c>[intercept, term, covariates...]</c>. <paramref name="term"/> is the column being
    /// tested - a group indicator for a two-arm contrast, a centered numeric column for a trend -
    /// and <paramref name="termName"/> names it in the "confounded with" message.
    /// </summary>
    private static (double[,] Design, List<string> CovariatesUsed, List<string> Messages) BuildDesign(
        double[] grp, string termName, int[] cols, IReadOnlyList<Covariate>? covariates)
    {
        var nSamples = grp.Length;
        var extra = new List<double[]>();
        var names = new List<string>();
        var messages = new List<string>();
        // A two-arm contrast's term is a 0/1 group indicator; a trend's is a centered numeric column,
        // which nothing can be nested in.
        var twoArm = grp.All(g => g is 0.0 or 1.0);

        if (covariates != null)
        {
            foreach (var cov in covariates)
            {
                if (cov is NumericCovariate num)
                {
                    var v = new double[nSamples];
                    var missing = false;
                    for (var s = 0; s < nSamples; s++)
                    {
                        v[s] = num.Values[cols[s]];
                        if (double.IsNaN(v[s]))
                            missing = true;
                    }

                    if (missing)
                    {
                        messages.Add($"Covariate '{num.Name}' has missing values in selected samples - skipped.");
                        continue;
                    }

                    if (Distinct(v) < 2)
                    {
                        messages.Add($"Covariate '{num.Name}' is constant - skipped.");
                        continue;
                    }

                    var mean = NumpyMath.Mean(v);
                    var centered = new double[nSamples];
                    for (var s = 0; s < nSamples; s++)
                        centered[s] = v[s] - mean;
                    extra.Add(centered);
                    names.Add(num.Name);

                    // Only when numeric was asked for over an inferred categorical: a name word alone is
                    // not enough, or "Run order" and "Patient age" - inferred numeric, rightly - would
                    // carry it. Fitted anyway, as asked, but not in silence - an ID fitted as a number
                    // is a straight-line effect of an arbitrary label.
                    if (num.InferredKind == CovariateKind.Categorical
                        && CovariateTyping.CategoryWord(num.Name) is { } word)
                        messages.Add($"Covariate '{num.Name}' is fitted as numeric - one straight-line effect of "
                            + $"its value - although its name contains '{word}', which usually labels groups. If "
                            + "its values are IDs or batch labels, fit it as categorical. If it identifies "
                            + "subjects sampled more than once, no fixed covariate accounts for those "
                            + "repeated samples.");
                }
                else if (cov is CategoricalCovariate cat)
                {
                    var missing = false;
                    for (var s = 0; s < nSamples; s++)
                        if (cat.Values[cols[s]] is null)
                        {
                            missing = true;
                            break;
                        }

                    if (missing)
                    {
                        messages.Add($"Covariate '{cat.Name}' has missing values in selected samples - skipped.");
                        continue;
                    }

                    var vals = new string[nSamples];
                    for (var s = 0; s < nSamples; s++)
                        vals[s] = cat.Values[cols[s]]!;

                    // get_dummies(drop_first=True): sorted levels, drop the first, one indicator each.
                    var levels = vals.Distinct().OrderBy(x => x, StringComparer.Ordinal).ToArray();
                    if (levels.Length < 2)
                    {
                        messages.Add($"Covariate '{cat.Name}' is constant - skipped.");
                        continue;
                    }

                    // Nested in the groups: every level lies within one arm. Its indicators then
                    // span the group column between them, so as a fixed effect it absorbs the very
                    // contrast being tested and the design cannot be fitted. Two levels nested is one
                    // indicator equal to the group, which the confounding check below already drops;
                    // three or more used to reach the generic rank-deficiency error, naming nothing.
                    // Dropped and named instead, the same treatment that confounded indicator gets.
                    if (twoArm && levels.Length > 2 && levels.All(level =>
                            Enumerable.Range(0, nSamples).Where(s => vals[s] == level)
                                .Select(s => grp[s]).Distinct().Count() == 1))
                    {
                        messages.Add($"Covariate '{cat.Name}' is nested within the groups - each of its values "
                            + "occurs in one arm only - so as a fixed effect it would absorb the contrast, "
                            + "which could then not be estimated. It is dropped. If it identifies subjects "
                            + "sampled more than once, no fixed covariate accounts for those repeated samples.");
                        continue;
                    }

                    // Partly confounded: some levels, not all, lie within one arm. The design can be
                    // fitted, so it is kept, but each such level's indicator absorbs its samples' mean -
                    // they say nothing about the contrast, which is then estimated only from the samples
                    // whose value occurs in both arms. Said, because adjusting for (say) site reads as
                    // if every sample still counted. Two levels both within one arm are the group
                    // itself, which the confounding check below handles.
                    if (twoArm)
                    {
                        var oneArm = levels.Where(level => Enumerable.Range(0, nSamples)
                            .Where(s => vals[s] == level).Select(s => grp[s]).Distinct().Count() == 1).ToList();
                        if (oneArm.Count > 0 && oneArm.Count < levels.Length)
                        {
                            var inOneArm = Enumerable.Range(0, nSamples).Count(s => oneArm.Contains(vals[s]));
                            var shown = string.Join(", ", oneArm.Take(3).Select(l => $"'{l}'"))
                                + (oneArm.Count > 3 ? $" and {oneArm.Count - 3} more" : "");
                            var one = oneArm.Count == 1;
                            messages.Add($"Covariate '{cat.Name}' is partly confounded with the groups: {shown} "
                                + $"occur{(one ? "s" : "")} in one arm only, so the {inOneArm} sample(s) with "
                                + $"{(one ? "that value" : "those values")} do not inform the contrast, which is "
                                + "estimated from the samples whose value occurs in both arms.");
                        }
                    }

                    for (var li = 1; li < levels.Length; li++)
                    {
                        var level = levels[li];
                        var col = new double[nSamples];
                        for (var s = 0; s < nSamples; s++)
                            col[s] = vals[s] == level ? 1.0 : 0.0;

                        if (Distinct(col) < 2)
                            continue;
                        if (AllClose(col, grp, complement: false) || AllClose(col, grp, complement: true))
                        {
                            messages.Add(
                                $"Covariate level '{cat.Name}_{level}' is confounded with {termName} - dropped.");
                            continue;
                        }

                        extra.Add(col);
                        names.Add($"{cat.Name}_{level}");
                    }
                }
            }
        }

        var nCoef = 2 + extra.Count;
        var design = new double[nSamples, nCoef];
        for (var s = 0; s < nSamples; s++)
        {
            design[s, 0] = 1.0;
            design[s, 1] = grp[s];
            for (var c = 0; c < extra.Count; c++)
                design[s, 2 + c] = extra[c][s];
        }

        return (design, names, messages);
    }

    /// <summary>Number of exactly-distinct values (numpy.unique semantics), enough to spot a constant.</summary>
    private static int Distinct(double[] v)
    {
        var set = new HashSet<double>();
        foreach (var x in v)
            set.Add(x);
        return set.Count;
    }

    /// <summary>
    /// numpy.allclose(a, complement ? 1-grp : grp) with numpy's default tolerances (rtol 1e-5, atol
    /// 1e-8): true when the dummy column exactly tracks (or complements) the group assignment.
    /// </summary>
    private static bool AllClose(double[] a, double[] grp, bool complement)
    {
        for (var i = 0; i < a.Length; i++)
        {
            var b = complement ? 1.0 - grp[i] : grp[i];
            if (Math.Abs(a[i] - b) > 1e-8 + 1e-5 * Math.Abs(b))
                return false;
        }

        return true;
    }

    /// <summary>
    /// Two-sided moderated-t p-value: <c>2 * cdf(-|t|)</c> on <paramref name="dfTotal"/> degrees of
    /// freedom. An infinite prior gives an infinite total df, where the t-distribution is the standard
    /// normal (matching scipy's <c>t.cdf(df=inf)</c>).
    /// </summary>
    /// <summary>
    /// The non-moderated tests, which share this entry point but none of the linear-model machinery.
    /// </summary>
    /// <remarks>
    /// Covariates are reported as ignored rather than dropped in silence: a t-test has no design
    /// matrix to hold one, so a ticked covariate simply cannot be honored, and a reader who ticked
    /// one is entitled to know the contrast in front of them is unadjusted.
    /// </remarks>
    private static DifferentialResult RunSimple(
        double[,] exprLog2FeaturesBySamples,
        IReadOnlyList<string> featureIds,
        IReadOnlyList<int> groupAColumns,
        IReadOnlyList<int> groupBColumns,
        DifferentialOptions options,
        IReadOnlyList<string> pairingMessages)
    {
        var messages = new List<string>(pairingMessages);
        if (options.Covariates is { Count: > 0 } cov)
            messages.Add($"{options.Describe()} cannot adjust for covariates "
                + $"({string.Join(", ", cov.Select(c => c.Name))}) - it has no design matrix to put "
                + "them in. Use the moderated t for an adjusted contrast.");

        return SimpleTests.Run(exprLog2FeaturesBySamples, featureIds, groupAColumns, groupBColumns,
            options.Test, options.Correction, options.MinPerGroup, messages);
    }

    /// <summary>
    /// The variance prior the options asked for - or, with none named, the one the level calls for
    /// (<see cref="DifferentialOptions.ResolvedPrior"/>) - with the name to report it under. Where it
    /// cannot be fitted, limma-trend and the deprecated intensity trend fall back to the global prior
    /// and the default falls back as limma-trend would, each saying so in <paramref name="messages"/>,
    /// because a silently substituted prior is a silently different p-value. A peptide-count prior
    /// that was named refuses instead: its substitute would be a different p-value under its name.
    /// </summary>
    private static (SqueezeVarResult Squeezed, string Name, double Level) FitPrior(
        DifferentialOptions options, double[,] expr, IReadOnlyList<IReadOnlyList<int>> priorGroups,
        double[] variances, double[] dfResidual, double[] amean, List<int> tested, List<string> messages,
        IReadOnlyCollection<int> fitColumns)
    {
        // Peptide counts arrive per FEATURE of the input matrix; the fit is over the fitted subset,
        // so they have to be gathered in the same order or the trend would pair each variance with
        // another feature's count. dfResidual is per feature: a feature with missing values has fewer.
        double[]? counts = null;
        if (options.PeptideCounts is { } supplied)
        {
            counts = new double[tested.Count];
            for (var i = 0; i < tested.Count; i++)
                counts[i] = tested[i] < supplied.Count ? supplied[tested[i]] : double.NaN;
        }

        // Chosen by level when none was asked for (DifferentialOptions.ResolvedPrior). The count priors'
        // input was checked before the fit (ProteinLevelCounts); they refuse rather than fall back.
        var prior = options.ResolvedPrior;
        if (DifferentialTokens.UsesPeptideCounts(prior) && counts is null)
            throw new ArgumentException(
                $"The {DifferentialTokens.Prior(prior)} prior needs a peptide count per feature, which only "
                + "the protein-level matrix carries.");

        switch (prior)
        {
            case VariancePrior.LimmaTrendIntensityNPeptides:
            {
                var logCounts = new double[counts!.Length];
                for (var i = 0; i < logCounts.Length; i++)
                    logCounts[i] = Math.Log(counts[i]);
                // Named, it refuses what it cannot fit (SqueezeVarTrend throws). As the DEFAULT it must
                // still run, so it gives way to what limma-trend does with the same data - said here,
                // so it is not a silent substitution. proteomics-toolkit does the same for a handful of
                // proteins.
                if (options.Prior is null && !amean.All(double.IsFinite))
                {
                    messages.Add("Mean expression has non-finite values - the default "
                        + "limma-trend-intensity-n-peptides prior is unavailable, so the global prior was used.");
                    return (EmpiricalBayes.SqueezeVarGlobal(variances, dfResidual), "global", double.NaN);
                }

                if (options.Prior is null && !EmpiricalBayes.CanFitIntensityAndCounts(amean, logCounts))
                {
                    messages.Add($"Only {tested.Count} proteins have a usable residual variance: too few to "
                        + "fit the default limma-trend-intensity-n-peptides prior, so the default used "
                        + "limma-trend.");
                    return (EmpiricalBayes.SqueezeVarTrend(variances, dfResidual, amean),
                        "limma-trend", double.NaN);
                }

                return (EmpiricalBayes.SqueezeVarTrend(variances, dfResidual, amean, logCounts),
                    "limma-trend-intensity-n-peptides", double.NaN);
            }

            case VariancePrior.LimmaTrend when amean.All(double.IsFinite):
                return (EmpiricalBayes.SqueezeVarTrend(variances, dfResidual, amean),
                    "limma-trend", double.NaN);

            case VariancePrior.LimmaTrend:
                messages.Add("Mean expression has non-finite values - the limma-trend prior is "
                    + "unavailable, so the global prior was used.");
                break;

            case VariancePrior.IntensityTrend when priorGroups.Count == 0:
                // A trend design has no groups to take a within-group variance from, and the
                // estimator is only defined on groups. Inventing one - pooling every sample, say -
                // would fold the trend itself into the "noise" it is meant to describe, inflating
                // the prior for exactly the features that have a real slope and over-shrinking
                // them. So it degrades to the global prior and says how to get a real one back.
                messages.Add("The intensity-trend prior (deprecated) needs sample groups to take a "
                    + "within-group variance from, and a trend design has none - the global prior was used. "
                    + "The default priors need no groups.");
                break;

            case VariancePrior.IntensityTrend:
            {
                // Still available, so earlier results can be reproduced, but no longer the default,
                // and every result that uses it says why - see VariancePrior.IntensityTrend.
                messages.Add("The intensity-trend prior is deprecated: its shape comes from other samples "
                    + "than this contrast's residuals, which tilts it by intensity - shaped on the "
                    + "QC/reference pools it is optimistic for bright features and conservative for dim "
                    + "ones. The default priors fit their curves to the residuals themselves. See "
                    + "docs/differential-analysis.md.");
                // The prior is cleanest when its samples take no part in the fit - the usual case,
                // since control injections carry no timepoint and no study condition. They CAN
                // overlap: a contrast whose own arm is the QC samples, or a trend over something
                // every sample has, like injection order. That is not an error and not corrected
                // here - the prior is a smoothed curve over thousands of features, so one sample's
                // influence on it is slight - but it is said out loud, because "fitted on the
                // controls" then means something weaker than it usually does.
                var shared = priorGroups.SelectMany(g => g).Distinct().Intersect(fitColumns).Count();
                if (shared > 0)
                    messages.Add($"{shared} sample(s) are both in the fit and in the variance "
                        + "prior's groups, so the prior is not independent of the data it moderates.");

                // The shape is fitted over EVERY row of the matrix, as the toolkit's
                // _fit_intensity_trend_prior fits it - including a feature too sparse in the contrast's
                // samples to leave a residual df, whose control-pool replicates still trace noise
                // against intensity - and then read at the features fitted here.
                var allRows = Enumerable.Range(0, expr.GetLength(0)).ToList();
                var shapeAll = VariancePriors.IntensityTrend(expr, allRows, priorGroups);
                var shape = shapeAll is null ? null : tested.Select(f => shapeAll[f]).ToArray();
                if (shape is not null)
                {
                    // The groups give the trend its SHAPE. Its level and the prior df are fitted to
                    // this design's residuals, because neither source measures the noise the
                    // design is tested against - see WithCalibratedLevel. The source is still named:
                    // it decides the shape, and two results are comparable only on the same one.
                    var squeezed = WithCalibratedLevel(variances, dfResidual, shape, out var level);
                    return (squeezed,
                        options.PriorGroupColumns is not null
                            ? "intensity-trend from controls"
                            : "intensity-trend from design groups",
                        level);
                }

                messages.Add("Too few usable (feature, group) points to fit the intensity trend - "
                    + "the global prior was used instead.");
                break;
            }

            case VariancePrior.PeptideCount:
            {
                var countPrior = VariancePriors.PeptideCountTrend(variances, counts!);
                if (countPrior is not null)
                    return (WithGlobalDf(variances, dfResidual, countPrior), "peptide-count", double.NaN);
                // As proteomics-toolkit refuses: a substituted prior would be a different p-value.
                throw new ArgumentException(
                    "Too few features carry a usable peptide count to fit the peptide-count prior.");
            }
        }

        return (EmpiricalBayes.SqueezeVarGlobal(variances, dfResidual), "global", double.NaN);
    }

    /// <summary>
    /// The groups the variance prior is fitted over: the two contrast arms by default, or whichever
    /// replicates the caller nominated.
    /// </summary>
    /// <remarks>
    /// The override takes the intensity trend's SHAPE from dedicated QC or reference injections,
    /// which trace noise against intensity with no biology mixed in. Its level is fitted to the
    /// residuals either way (<see cref="WithCalibratedLevel"/>). Those replicates take no part in the
    /// contrast, so their columns exist only in the FULL matrix, which is why these indices are
    /// absolute.
    /// </remarks>
    private static IReadOnlyList<IReadOnlyList<int>> PriorGroups(
        DifferentialOptions options, int[] cols, int nA, int nB)
    {
        if (options.PriorGroupColumns is not null)
            return options.PriorGroupColumns;

        // No arms means no groups. Returning empty rather than one pooled group is deliberate: see
        // the IntensityTrend case in FitPrior for why a pooled "group" would be worse than none.
        return nA == 0 && nB == 0
            ? Array.Empty<IReadOnlyList<int>>()
            : new IReadOnlyList<int>[]
            {
                cols.Take(nA).ToArray(),
                cols.Skip(nA).Take(nB).ToArray(),
            };
    }

    /// <summary>
    /// A per-feature prior scale paired with the GLOBAL prior degrees of freedom - the DEqMS
    /// peptide-count prior, kept exactly as DEqMS defines it.
    /// </summary>
    /// <remarks>
    /// DEqMS is limma with one change: the prior scale follows a LOWESS of log residual variance on
    /// log peptide count, and limma's own global <c>d0</c> is kept. So this is NOT calibrated the way
    /// the intensity trend is (<see cref="WithCalibratedLevel"/>): the fitted curve keeps the low bias
    /// of a smoothed log variance, and <c>d0</c> is measured around the global mean rather than around
    /// the curve. That is deliberate. The estimator is DEqMS's, reproducing it is the requirement
    /// (<c>peptide_count_prior.json</c>), and a calibrated variant would be a different method under
    /// DEqMS's name.
    /// </remarks>
    private static SqueezeVarResult WithGlobalDf(double[] variances, double[] dfResidual, double[] prior)
    {
        var global = EmpiricalBayes.SqueezeVarGlobal(variances, dfResidual);
        return EmpiricalBayes.SqueezeVarWithScale(
            variances, dfResidual, prior, global.DfPrior, global.Warnings);
    }

    /// <summary>
    /// An intensity trend used for its SHAPE, with its level and the prior degrees of freedom fitted
    /// to the design's own residual variances.
    /// </summary>
    /// <remarks>
    /// <para>The trend is fitted on within-group variances, and no source of groups measures the noise
    /// a design is tested against. Control pools carry instrument noise only, while a study residual
    /// also carries biology. On the Verapamil serum cohort the residuals ran about 2x above the pools'
    /// trend. Design groups under a paired or within-subject model still contain the between-subject
    /// spread the subject block removes, about 0.7x on the same cohort. And a LOWESS of log variance
    /// is biased low by the log of a chi-square draw: a factor of 0.81 at six samples per group, 0.28
    /// at two.</para>
    /// <para>Up to dotnet-v26.27.0 the trend was used at its source's level, with the prior df taken
    /// from the residuals around their own global mean - a df measured against one level and applied
    /// to another. With controls, a large df made the posterior the pools' technical variance outright.
    /// On simulated nulls that put 40% of p-values under 0.05 for an unpaired contrast, and 0.17% for a
    /// paired one fitted on its design groups.</para>
    /// <para>The fix is limma's fitFDist with the trend as a known covariate offset: the moment fit
    /// runs on <c>s^2 / trend</c>, so its scale is the factor the trend is multiplied by and its df
    /// measures how tightly the residuals follow the scaled trend. It is the same estimator
    /// <c>proteomics-toolkit</c> uses from v26.8.0 (<c>_calibrate_trend_to_design</c>), and the
    /// composition is pinned to it by <c>toolkit_end_to_end.json</c>.</para>
    /// </remarks>
    /// <param name="level">The factor the trend was multiplied by.</param>
    private static SqueezeVarResult WithCalibratedLevel(
        double[] variances, double[] dfResidual, double[] shape, out double level)
    {
        var ratio = new double[variances.Length];
        for (var i = 0; i < ratio.Length; i++)
            ratio[i] = variances[i] / shape[i];
        var calibrated = EmpiricalBayes.SqueezeVarGlobal(ratio, dfResidual);
        level = calibrated.VarPrior[0];

        var prior = new double[shape.Length];
        for (var i = 0; i < prior.Length; i++)
            prior[i] = level * shape[i];
        return EmpiricalBayes.SqueezeVarWithScale(
            variances, dfResidual, prior, calibrated.DfPrior, calibrated.Warnings);
    }

    /// <summary>
    /// The moderated t's degrees of freedom as limma's <c>eBayes</c> sets them:
    /// <c>df.total = pmin(df.residual + df.prior, sum(df.residual))</c>.
    /// </summary>
    /// <remarks>
    /// It binds whenever the prior df is infinite - uncapped, the t would be read off a normal,
    /// claiming more certainty than the residuals hold - and otherwise only when few features are
    /// tested and the prior df is large. <paramref name="dfPooled"/> is limma's: the residual df summed
    /// over every feature fitted, including the reduced df of a feature with missing values and the df
    /// of one with no estimable contrast, whose variance went into the prior too.
    /// </remarks>
    internal static double CappedDfTotal(double dfResidual, double dfPrior, double dfPooled) =>
        Math.Min(dfResidual + dfPrior, dfPooled);

    private static double ModeratedPValue(double t, double dfTotal)
    {
        return Distributions.TwoSidedT(t, dfTotal);
    }
}
