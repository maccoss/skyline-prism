using System.Collections.Generic;

namespace SkylinePrism.Core.DifferentialAnalysis;

/// <summary>How the samples are related to each other - the design the contrast is estimated under.</summary>
public enum DifferentialDesign
{
    /// <summary>Two independent groups.</summary>
    Unpaired,

    /// <summary>
    /// Two measurements of the same subject. Fitted as a FIXED-effect subject block
    /// (<c>[1, treat, subject one-hot]</c>), which is what the lab's toolkit does - not a random
    /// effect. For subjects sampled several times in a contrast BETWEEN subjects, see
    /// <see cref="BlockedBySubject"/>.
    /// </summary>
    Paired,

    /// <summary>
    /// A slope against a numeric time or dose, testing whether it differs from zero. Assumes every
    /// sample is INDEPENDENT - one sample per subject, as in a dose-response where each animal
    /// receives one dose.
    /// </summary>
    LinearTrend,

    /// <summary>
    /// The same slope where the SAME subjects are followed across the trend column, fitted as
    /// <c>[1, x, subject one-hot]</c>.
    /// </summary>
    /// <remarks>
    /// This is <see cref="Paired"/> generalized from a two-level column to a numeric one, and it
    /// exists because <see cref="LinearTrend"/> is wrong for a repeated-measures study: treating one
    /// subject's several samples as independent understates the standard error, so the test reports
    /// more hits than the data support. The subject block absorbs each subject's overall level, so
    /// the slope is estimated purely WITHIN subject.
    ///
    /// <para>A fixed effect, not a random intercept - the same choice <see cref="Paired"/> makes,
    /// for the same reason. On a balanced design the two give very similar slopes; they diverge on
    /// unbalanced designs, on missing timepoints, and when a random SLOPE per subject is wanted. A
    /// mixed model is a different estimator and is still not implemented.</para>
    /// </remarks>
    LinearTrendWithinSubject,

    /// <summary>
    /// Two groups where a subject can contribute several samples: the samples of one subject are
    /// modeled as CORRELATED rather than independent, limma's
    /// <c>duplicateCorrelation(block = subject)</c> followed by <c>lmFit(block =, correlation =)</c>.
    /// </summary>
    /// <remarks>
    /// <para>This is the design for a contrast between subjects - sex, onset site, any grouping that
    /// is constant within a subject - when subjects were sampled more than once. A fixed subject
    /// block (<see cref="Paired"/>) cannot fit that: the subject is nested in the group and absorbs
    /// the contrast. Treating the samples as independent (<see cref="Unpaired"/>) can, but it counts
    /// a subject's repeated samples as separate evidence, which understates the standard error.</para>
    /// <para>One correlation is estimated for every feature at once: a REML estimate per feature,
    /// averaged on the atanh scale with 15% trimmed from each end (Smyth, Michaud &amp; Scott 2005).
    /// The contrast is then fitted by generalized least squares at that correlation and moderated
    /// as usual. It is not a per-feature mixed model. Hoffman &amp; Roussos 2021 (dream,
    /// doi:10.1093/bioinformatics/btaa687) show its costs: a slight increase in type I error at
    /// larger sample sizes in their simulations, and under-correction - so more false positives -
    /// for any feature whose own intra-subject correlation is above the shared one. They also show
    /// that ignoring the correlation altogether does not control the false-positive rate.</para>
    /// <para>A subject may appear in both groups; the correlation then also covers a within-subject
    /// contrast, as in limma. Moderated t only: the simple tests have no way to use it.</para>
    /// </remarks>
    BlockedBySubject,

    /// <summary>
    /// Whether two groups CHANGE DIFFERENTLY along a numeric axis: the group-by-axis interaction in
    /// <c>log2 ~ 1 + group + x + group:x</c> (plus any covariates), limma's test of the
    /// <c>group:x</c> coefficient. Group A is the reference, so a positive effect means B rises
    /// faster than A across the axis.
    /// </summary>
    /// <remarks>
    /// <para>The reported effect is the coefficient times the span of x over the samples used - the
    /// difference between the two arms' modeled changes across the observed range - the same scaling
    /// a <see cref="LinearTrend"/> uses, so one <c>--min-log2fc</c> means the same thing on every
    /// design.</para>
    /// <para>With a subject column the samples of one subject are modeled as correlated, exactly as
    /// <see cref="BlockedBySubject"/> does it (one consensus correlation, then generalized least
    /// squares): the design for subjects followed along the axis. Without one, every sample is
    /// independent. Moderated t only.</para>
    /// </remarks>
    Interaction,
}

/// <summary>Questions about a <see cref="DifferentialDesign"/> that several callers ask.</summary>
public static class DifferentialDesigns
{
    /// <summary>Whether the design fits a slope rather than two arms.</summary>
    public static bool IsTrend(this DifferentialDesign design) =>
        design is DifferentialDesign.LinearTrend or DifferentialDesign.LinearTrendWithinSubject;

    /// <summary>Whether the design needs a subject column.</summary>
    public static bool UsesSubjects(this DifferentialDesign design) =>
        design is DifferentialDesign.Paired or DifferentialDesign.LinearTrendWithinSubject
            or DifferentialDesign.BlockedBySubject;

    /// <summary>
    /// Whether the design can read a subject column: every design that needs one, and the
    /// interaction, for which one is optional.
    /// </summary>
    public static bool AcceptsSubjects(this DifferentialDesign design) =>
        design.UsesSubjects() || design == DifferentialDesign.Interaction;

    /// <summary>Whether the design tests a group-by-axis interaction - two arms AND a numeric axis.</summary>
    public static bool IsInteraction(this DifferentialDesign design) =>
        design == DifferentialDesign.Interaction;

    /// <summary>Whether the design reads a numeric axis (<c>--trend-over</c>): a trend or an interaction.</summary>
    public static bool UsesAxis(this DifferentialDesign design) =>
        design.IsTrend() || design.IsInteraction();
}

/// <summary>The estimator applied to the design.</summary>
public enum DifferentialTest
{
    /// <summary>limma empirical-Bayes moderated t. The only test that uses a variance prior.</summary>
    ModeratedT,

    /// <summary>Two-sample t with unequal variances (Welch-Satterthwaite df).</summary>
    WelchT,

    /// <summary>Two-sample t with a pooled variance.</summary>
    StudentT,

    /// <summary>One-sample t on the within-subject differences.</summary>
    PairedT,

    /// <summary>Wilcoxon signed-rank on the within-subject differences.</summary>
    Wilcoxon,

    /// <summary>Mann-Whitney U, two-sided.</summary>
    MannWhitney,
}

/// <summary>
/// Where the moderated-t prior variance comes from. Only meaningful for
/// <see cref="DifferentialTest.ModeratedT"/>.
/// </summary>
public enum VariancePrior
{
    /// <summary>One global <c>(s0^2, d0)</c> for every feature - Smyth (2004).</summary>
    Global,

    /// <summary>
    /// DEPRECATED, kept to reproduce earlier results. A LOWESS of log(within-group variance) on
    /// log(within-group MEAN INTENSITY), fitted on RAW pre-log intensities, one point per (feature,
    /// group), converted back to log space by the delta method. That gives the prior's SHAPE; its
    /// level and the prior degrees of freedom are then fitted to the design's residuals around it.
    /// </summary>
    /// <remarks>
    /// <para>This is <c>proteomics-toolkit</c>'s <c>moderation="intensity-trend"</c>, and it is NOT the
    /// same estimator as <see cref="LimmaTrend"/> despite both being called an intensity trend: they
    /// differ in the smoother, the space and what contributes a point.</para>
    /// <para>It was the default until the release after dotnet-v26.28.0. With its shape taken from the
    /// QC/reference pools - its default source - it is calibrated on average but tilted by intensity:
    /// the pools carry technical variance only, whose log-scale variance falls with intensity, while
    /// the samples add biological variance that is roughly flat on that scale, so one scale factor
    /// leaves the prior too low for bright features and too high for dim ones. Random-split nulls put
    /// the brightest fifth at 6-9% false positives at p &lt; 0.05 and the dimmest at 2-5%, and the
    /// mismatch roughly halves the prior df, costing power. Shaped on the design groups instead, it
    /// tilts the other way in a paired design. See <c>docs/differential-analysis.md</c>.</para>
    /// </remarks>
    IntensityTrend,

    /// <summary>
    /// limma's own <c>trend=TRUE</c>, a natural cubic spline of log(residual variance) on mean LOG2
    /// expression, re-estimating the prior degrees of freedom as well as the scale. An
    /// intensity-dependent prior whose curve is fitted to the residuals the test uses, so it follows
    /// whatever mix of technical and biological variance the design leaves - calibrated by intensity
    /// in every design tested (unpaired, paired, within- and between-subject trend). Pinned to limma
    /// by the inmoose and R goldens. The default when there are no peptide counts - every
    /// peptide-level analysis - see <see cref="DifferentialOptions.ResolvedPrior"/>.
    /// </summary>
    LimmaTrend,

    /// <summary>
    /// DEqMS (Zhu 2020): a LOWESS of log(residual variance) on log(peptide count). Needs a peptide
    /// count per feature, so it is protein-level only, and refuses anything else.
    /// </summary>
    PeptideCount,

    /// <summary>
    /// PROTEIN LEVEL ONLY, and the default there: <see cref="LimmaTrend"/> with the protein's log
    /// peptide count as a second covariate. limma's fitFDist regression of the bias-corrected log
    /// residual variance on the natural spline of mean LOG2 expression, plus a natural spline of
    /// log(n_peptides) with one interior knot at the median (a straight line in log count when the
    /// counts take two values, or the median falls on the end of their range), all fitted to the
    /// residuals; then the same trigamma inversion for the prior df.
    /// </summary>
    /// <remarks>
    /// At matched intensity a protein's residual variance falls with its peptide count - measurement
    /// error averages over peptides - but less than 1/n, because biology does not. limma-trend cannot
    /// see that, so on protein-level data it tilts by peptide count: on random-label nulls of a
    /// 3,595-protein serum cohort, 6.9% of null p &lt; 0.05 for one-peptide proteins and 3.0% for ten
    /// or more (unpaired 5 vs 5). This prior gave 4.4% and 4.2%, with 50-60% more prior df. It is the
    /// same estimator as <c>proteomics-toolkit</c>'s <c>moderation="limma-trend-intensity-n-peptides"</c>,
    /// pinned to the same R golden. Refuses input that is not protein-level
    /// (<see cref="ProteinLevelCounts"/>).
    /// </remarks>
    LimmaTrendIntensityNPeptides,
}

/// <summary>How the raw p-values are corrected for multiple testing.</summary>
public enum MultipleTesting
{
    /// <summary>Benjamini-Hochberg step-up FDR.</summary>
    BenjaminiHochberg,

    /// <summary>Benjamini-Yekutieli, valid under arbitrary dependence.</summary>
    BenjaminiYekutieli,

    /// <summary>Bonferroni family-wise correction.</summary>
    Bonferroni,

    /// <summary>Holm step-down family-wise correction.</summary>
    Holm,

    /// <summary>No correction - the adjusted column repeats the raw p.</summary>
    None,
}

/// <summary>
/// Everything that selects WHICH analysis <see cref="Differential.Run"/> performs, as opposed to the
/// data it performs it on.
/// </summary>
/// <remarks>
/// <para>Three orthogonal axes, which is how the lab's toolkit models it too: a
/// <see cref="Design"/>, a <see cref="Test"/>, and - for the moderated test alone - a
/// <see cref="Prior"/>. Kept as one record rather than a widening parameter list because the
/// combinations are what a caller reasons about, and because a record can gain an axis without
/// breaking every call site.</para>
/// <para>The defaults are the lab's defaults: an unpaired moderated-t with a prior chosen by level
/// (<see cref="ResolvedPrior"/>) - limma-trend with peptide count for protein-level data with peptide
/// counts, limma-trend otherwise - both fitted to the contrast's own residuals. limma-trend replaced
/// the deprecated <see cref="VariancePrior.IntensityTrend"/> as the default in dotnet-v26.29.0;
/// see the release notes and <see cref="VariancePrior"/>.</para>
/// </remarks>
public sealed record DifferentialOptions
{
    /// <summary>The lab's defaults.</summary>
    public static readonly DifferentialOptions Default = new();

    /// <summary>The unpaired global-prior moderated t, which is what <c>trend: false</c> used to mean.</summary>
    public static readonly DifferentialOptions GlobalPrior = new() { Prior = VariancePrior.Global };

    public DifferentialDesign Design { get; init; } = DifferentialDesign.Unpaired;

    public DifferentialTest Test { get; init; } = DifferentialTest.ModeratedT;

    /// <summary>
    /// The prior asked for, or null - the default - for the one the level calls for
    /// (<see cref="ResolvedPrior"/>). <c>proteomics-toolkit</c>'s <c>moderation=None</c>.
    /// </summary>
    public VariancePrior? Prior { get; init; }

    /// <summary>
    /// The prior a run uses: <see cref="Prior"/> when one was asked for; otherwise chosen by level, as
    /// <c>proteomics-toolkit</c> chooses it - <see cref="VariancePrior.LimmaTrendIntensityNPeptides"/>
    /// when <see cref="PeptideCounts"/> are supplied, which only the protein-level matrix carries, and
    /// <see cref="VariancePrior.LimmaTrend"/> otherwise. A peptide has no peptide count, so every
    /// peptide-level analysis gets limma-trend.
    /// </summary>
    public VariancePrior ResolvedPrior =>
        Prior ?? (PeptideCounts is not null ? VariancePrior.LimmaTrendIntensityNPeptides : VariancePrior.LimmaTrend);

    public MultipleTesting Correction { get; init; } = MultipleTesting.BenjaminiHochberg;

    /// <summary>
    /// Subject per sample column, for <see cref="DifferentialDesign.Paired"/>, the paired tests,
    /// <see cref="DifferentialDesign.LinearTrendWithinSubject"/> and
    /// <see cref="DifferentialDesign.BlockedBySubject"/>. Indexed by the ORIGINAL matrix column, so it
    /// is read through the selected columns.
    /// </summary>
    public IReadOnlyList<string?>? SubjectLabels { get; init; }

    /// <summary>
    /// The name of the trend column, for the status line and the axis. Display only - the values
    /// come from <see cref="TimeValues"/>.
    /// </summary>
    public string? TrendColumn { get; init; }

    /// <summary>Numeric time or dose per sample column, for <see cref="DifferentialDesign.LinearTrend"/>.</summary>
    public IReadOnlyList<double>? TimeValues { get; init; }

    /// <summary>
    /// Peptides behind each FEATURE (not sample), for the count-based priors. Parallel to the feature
    /// ids. Null where the matrix does not carry <c>n_peptides</c>, which is the peptide-level case.
    /// </summary>
    public IReadOnlyList<double>? PeptideCounts { get; init; }

    /// <summary>
    /// Sample-column GROUPS to fit the variance prior on, instead of the contrast arms - the
    /// toolkit's <c>variance_prior_group_column</c>. Null uses the contrast arms.
    /// </summary>
    /// <remarks>
    /// <para>Pointing this at dedicated QC or reference replicates takes the intensity trend's SHAPE
    /// from samples with no biology in them, which trace noise against intensity cleanly. It does not
    /// set the trend's level: that is fitted to the design residuals whichever groups give the shape,
    /// because control pools lack the biology the residuals carry and would otherwise make every test
    /// optimistic (see <c>Differential.WithCalibratedLevel</c>).</para>
    /// <para>A LIST OF GROUPS, not one pooled set, and the distinction matters: the variance is
    /// computed WITHIN each group, so pooling QC and reference replicates into one would count the
    /// systematic difference between two different materials as measurement noise. Grouping by the
    /// nominated column's distinct values is what the toolkit does, and it also yields more points
    /// for the trend to be fitted from.</para>
    /// <para>These are ABSOLUTE sample-column indices into the full matrix, because the replicates
    /// nominated here usually take no part in the contrast and so appear nowhere else.</para>
    /// </remarks>
    public IReadOnlyList<IReadOnlyList<int>>? PriorGroupColumns { get; init; }

    /// <summary>
    /// The default <see cref="MinPerGroup"/>. Named rather than repeated as a literal because three
    /// places need to agree on it: this initializer, the CLI's <c>--min-per-group</c> fallback, and
    /// <see cref="QuantCommand"/>, which omits the flag from a recorded command when the run used the
    /// default. A drift between them would make a recorded command reproduce a different minimum.
    /// </summary>
    public const int DefaultMinPerGroup = 2;

    /// <summary>Minimum samples per arm before the contrast is refused.</summary>
    public int MinPerGroup { get; init; } = DefaultMinPerGroup;

    /// <summary>Covariates to adjust the contrast for. Ignored by the rank-based tests.</summary>
    public IReadOnlyList<Covariate>? Covariates { get; init; }

    /// <summary>A short human-readable name for what this asks for, for the status line and provenance.</summary>
    /// <param name="actualPrior">
    /// The prior that was actually fitted (<see cref="DifferentialResult.VariancePrior"/>), when the
    /// result is in hand. A requested prior can fall back - a trend design has no groups for the
    /// intensity trend, and the default gives way to limma-trend on too few proteins to fit peptide
    /// count - and naming the requested one then would put a prior in the headline that did not
    /// produce the numbers underneath it.
    /// </param>
    public string Describe(string? actualPrior = null)
    {
        var priorName = actualPrior switch
        {
            null => ResolvedPrior switch
            {
                VariancePrior.Global => "global prior",
                VariancePrior.IntensityTrend => "intensity-trend prior",
                VariancePrior.LimmaTrend => "limma-trend prior",
                VariancePrior.PeptideCount => "peptide-count prior",
                VariancePrior.LimmaTrendIntensityNPeptides => "limma-trend-intensity-n-peptides prior",
                _ => "intensity-trend prior",
            },
            "global" => "global prior",
            "intensity-trend" => "intensity-trend prior",
            "intensity-trend from controls" => "intensity-trend prior from controls",
            "intensity-trend from design groups" => "intensity-trend prior from design groups",
            "limma-trend" => "limma-trend prior",
            "peptide-count" => "peptide-count prior",
            var other => other + " prior",
        };
        var test = Test switch
        {
            DifferentialTest.ModeratedT => $"moderated t ({priorName})",
            DifferentialTest.WelchT => "Welch t",
            DifferentialTest.StudentT => "Student t",
            DifferentialTest.PairedT => "paired t",
            DifferentialTest.Wilcoxon => "Wilcoxon signed-rank",
            _ => "Mann-Whitney U",
        };
        var over = TrendColumn is null ? string.Empty : $" over {TrendColumn}";
        var design = Design switch
        {
            DifferentialDesign.Paired => "paired",
            DifferentialDesign.LinearTrend => $"linear trend{over}",
            DifferentialDesign.LinearTrendWithinSubject => $"linear trend{over}, within subject",
            DifferentialDesign.BlockedBySubject => "unpaired, blocked by subject",
            DifferentialDesign.Interaction => $"group by trend interaction{over}"
                + (SubjectLabels is null ? string.Empty : ", blocked by subject"),
            _ => "unpaired",
        };
        return $"{test}, {design}";
    }
}
