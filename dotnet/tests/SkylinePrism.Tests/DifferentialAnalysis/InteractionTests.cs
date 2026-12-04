using System;
using System.IO;
using System.Linq;
using SkylinePrism.Core.DifferentialAnalysis;
using SkylinePrism.Tests.TestSupport;
using Xunit;

namespace SkylinePrism.Tests.DifferentialAnalysis;

/// <summary>
/// The interaction design's behaviour around the numbers <see cref="InteractionGoldenTests"/> pins: what
/// it refuses, which samples it drops and says so, what the effect and the two arm columns mean, and
/// how it is recorded - in <c>differential.csv</c>'s header, <c>quant_parameters</c> and the command.
/// </summary>
public class InteractionTests
{
    // 2 features x 16 samples: A = columns 0-7, B = 8-15, x = 0..3 twice in each arm. Feature 0 rises
    // 0.1 per unit in A and 0.4 in B; feature 1 rises 0.2 in both. A small fixed wobble keeps the
    // residual variance away from zero.
    private static readonly double[] X = { 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3 };
    private static readonly int[] A = Enumerable.Range(0, 8).ToArray();
    private static readonly int[] B = Enumerable.Range(8, 8).ToArray();
    private static readonly string[] Ids = { "diverging", "parallel", "flat1", "flat2" };

    private static double[,] Expr()
    {
        var m = new double[Ids.Length, X.Length];
        for (var s = 0; s < X.Length; s++)
        {
            var inB = s >= 8;
            var wobble = 0.05 * Math.Sin(3.7 * s + 1.3);
            m[0, s] = 12 + (inB ? 0.4 : 0.1) * X[s] + wobble;
            m[1, s] = 14 + 0.2 * X[s] + (inB ? 1.0 : 0.0) + wobble * 1.3;
            m[2, s] = 10 + 0.1 * Math.Cos(2.1 * s);
            m[3, s] = 11 + 0.1 * Math.Sin(1.7 * s + 0.4);
        }

        return m;
    }

    private static DifferentialOptions Options(string?[]? subjects = null) => new()
    {
        Design = DifferentialDesign.Interaction,
        Prior = VariancePrior.Global,
        TrendColumn = "day",
        SubjectLabels = subjects,
    };

    [Fact]
    public void Effect_IsTheDifferenceInChangeAcrossTheSpan_AndTheArmsAreEachArmsChange()
    {
        var res = Differential.RunInteraction(Expr(), Ids, A, B, X, Options());
        var diverging = res.Rows.Single(r => r.FeatureId == "diverging");
        var parallel = res.Rows.Single(r => r.FeatureId == "parallel");

        Assert.Equal(3.0, res.TrendRange);
        Assert.Equal(new InteractionAxis("day", 0, 3), res.Interaction);
        // (0.4 - 0.1) x 3, A's change 0.1 x 3 and B's 0.4 x 3, within the wobble.
        Assert.Equal(0.9, diverging.LogFc, 1);
        Assert.Equal(0.3, diverging.MeanA, 1);
        Assert.Equal(1.2, diverging.MeanB, 1);
        Assert.Equal(diverging.LogFc, diverging.MeanB - diverging.MeanA, 12);
        Assert.Equal(Math.Pow(2, diverging.LogFc), diverging.Fc, 12);
        // A shared slope and a shift between the arms are not an interaction.
        Assert.Equal(0.0, parallel.LogFc, 1);
        Assert.True(diverging.PValue < parallel.PValue);
        Assert.Equal((8, 8), (res.NA, res.NB));
        Assert.False(res.IsTrend);
        Assert.False(res.IsBlocked);
    }

    [Fact]
    public void TheTwoArmEntryPoint_RefusesIt_AndTheSimpleTestsCannotRunIt()
    {
        var ex = Assert.Throws<ArgumentException>(() => Differential.Run(Expr(), Ids, A, B, Options()));
        Assert.Contains("RunInteraction", ex.Message);
        ex = Assert.Throws<ArgumentException>(() => Differential.RunInteraction(Expr(), Ids, A, B, X,
            Options() with { Test = DifferentialTest.WelchT }));
        Assert.Contains("moderated t", ex.Message);
        Assert.Throws<ArgumentException>(() => Differential.RunInteraction(Expr(), Ids, A, B, X,
            Options() with { Design = DifferentialDesign.BlockedBySubject }));
    }

    [Fact]
    public void AnArmAtOneAxisValue_HasNoSlope_AndIsRefusedByName()
    {
        var x = (double[])X.Clone();
        for (var s = 8; s < 16; s++)
            x[s] = 2;

        var ex = Assert.Throws<ArgumentException>(() => Differential.RunInteraction(Expr(), Ids, A, B, x, Options()));
        Assert.Contains("two distinct axis values in each arm", ex.Message);
        Assert.Contains("B has 8 at 1)", ex.Message);
    }

    [Fact]
    public void SamplesWithNoAxisValue_OrNoSubject_AreLeftOut_AndSaid()
    {
        var x = (double[])X.Clone();
        x[0] = double.NaN;
        var subjects = Enumerable.Range(0, 16).Select(s => (string?)$"S{s / 4}").ToArray();
        subjects[15] = " ";

        var res = Differential.RunInteraction(Expr(), Ids, A, B, x, Options(subjects));

        Assert.Equal((7, 7), (res.NA, res.NB));
        Assert.Contains(res.Messages, m => m.StartsWith("1 sample(s) have no value on the trend axis", StringComparison.Ordinal));
        Assert.Contains(res.Messages, m => m.StartsWith("1 sample(s) have no subject", StringComparison.Ordinal));
        Assert.True(res.IsBlocked);
        Assert.Equal(4, res.NSubjects);
        Assert.Contains("blocked by subject", Options(subjects).Describe());
    }

    [Fact]
    public void AFeatureMissingAWholeArm_IsNotTested_ButTheRestAre()
    {
        var m = Expr();
        for (var s = 8; s < 16; s++)
            m[3, s] = double.NaN;

        var res = Differential.RunInteraction(m, Ids, A, B, X, Options());

        Assert.DoesNotContain(res.Rows, r => r.FeatureId == "flat2");
        Assert.Equal(3, res.NFeaturesTested);
        Assert.Contains(res.Messages, m => m.Contains("no estimable contrast", StringComparison.Ordinal));
    }

    [Fact]
    public void OverlappingArms_AndBadColumns_AreRefused()
    {
        Assert.Throws<ArgumentException>(() => Differential.RunInteraction(Expr(), Ids, A, A, X, Options()));
        Assert.Throws<ArgumentException>(() => Differential.RunInteraction(Expr(), Ids, A, new[] { 99 }, X, Options()));
        Assert.Throws<ArgumentException>(() => Differential.RunInteraction(Expr(), Ids.Take(2).ToArray(), A, B, X, Options()));
    }

    [Fact]
    public void ACovariateFittedBesideIt_IsNamed_AndOneNestedInTheGroups_IsDropped()
    {
        var batch = Enumerable.Range(0, 16).Select(s => (string?)(s < 4 ? "p1" : s < 8 ? "p2" : "p3")).ToArray();
        var age = Enumerable.Range(0, 16).Select(s => 40.0 + (s * 7 % 11)).ToArray();

        var res = Differential.RunInteraction(Expr(), Ids, A, B, X, Options() with
        {
            Covariates = new Covariate[] { new CategoricalCovariate("batch", batch), new NumericCovariate("age", age) },
        });

        Assert.Contains("age (numeric)", res.CovariatesAdjusted);
        Assert.Contains(res.Messages, m => m.Contains("'batch' is nested within the groups", StringComparison.Ordinal));
    }

    [Fact]
    public void Describe_AndTheToken_NameTheDesign()
    {
        Assert.Equal("moderated t (global prior), group by trend interaction over day", Options().Describe());
        Assert.Equal("interaction", DifferentialTokens.Design(DifferentialDesign.Interaction));
        Assert.True(DifferentialDesign.Interaction.AcceptsSubjects());
        Assert.False(DifferentialDesign.Interaction.UsesSubjects());
        Assert.True(DifferentialDesign.Interaction.UsesAxis());
        Assert.False(DifferentialDesign.Interaction.IsTrend());
        Assert.False(DifferentialDesign.Unpaired.AcceptsSubjects());
    }

    [Fact]
    public void TheCsvHeader_StatesTheSpanAndTheSign()
    {
        var ds = DifferentialDataset.Load(Fixtures.Path2("mini", "e2e-sum", "output"), FeatureLevel.Protein);
        var res = Differential.RunInteraction(Expr(), Ids, A, B, X, Options());
        var path = Path.Combine(Path.GetTempPath(), $"prism-interaction-{Guid.NewGuid():N}.csv");
        try
        {
            DifferentialCsv.Write(path, res, ds, Options(), SignificanceRule.Default, "arm", "Sham", "Treated",
                QuantAnalysis.InteractionEffectName("day"));
            var lines = File.ReadAllLines(path);

            Assert.Equal("# interaction: arm = Treated vs Sham along day from 0 to 3 (span 3); "
                + "log2fc = (Treated slope - Sham slope) x span, the difference between the two arms' modeled "
                + "changes across that span (positive = Treated rises faster than Sham along day); "
                + "mean_a and mean_b are each arm's own modeled change across the span", lines[0]);
            Assert.StartsWith("# method: moderated t (global prior), group by trend interaction over day", lines[1]);
            Assert.StartsWith("# n: 8 vs 8", lines[2]);
            Assert.Contains("|difference in log2 change across day| >= 1", lines[3]);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void Enrichment_NamesTheDirectionsAsSlopes()
    {
        Assert.Equal("rising faster in Treated",
            Core.DifferentialAnalysis.Enrichment.Enrichment.DescribeDirection(
                Core.DifferentialAnalysis.Enrichment.EnrichmentDirection.Up, "Treated", interaction: true));
        Assert.Equal("rising slower in Treated",
            Core.DifferentialAnalysis.Enrichment.Enrichment.DescribeDirection(
                Core.DifferentialAnalysis.Enrichment.EnrichmentDirection.Down, "Treated", interaction: true));
    }

    [Fact]
    public void QuantContrast_RecordsArmsAndAxis()
    {
        var contrast = new QuantContrast("arm", new[] { "Sham" }, new[] { "Treated" }, "day");
        Assert.True(contrast.IsInteraction);
        Assert.Equal("Treated vs Sham by arm: difference in trend over day", contrast.Describe());

        var yaml = new QuantConfig("protein", contrast, "interaction", "moderated", "global", "global", "bh",
            Array.Empty<string>(), "adj.P < 0.05", false, 0.01, false, Array.Empty<string>(), "separate",
            Array.Empty<string>(), Subject: "Subject_ID").ToYaml().Replace("\r\n", "\n");
        Assert.Contains("contrast:\n  group_by: arm\n  group_a: [Sham]\n  group_b: [Treated]\n  trend_over: day\n"
            + "design: interaction\nsubject: Subject_ID\n", yaml);
        Assert.DoesNotContain("is_interaction",
            new QuantConfig("protein", contrast, "interaction", "moderated", "global", "global", "bh",
                Array.Empty<string>(), "adj.P < 0.05", false, 0.01, false, Array.Empty<string>(), "separate",
                Array.Empty<string>()).ToJson());
    }
}
