using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using SkylinePrism.Core.DifferentialAnalysis;
using Xunit;
using Xunit.Abstractions;

namespace SkylinePrism.Tests.DifferentialAnalysis;

/// <summary>
/// <see cref="Differential.RunInteraction"/> end to end against limma: unblocked against
/// <c>interaction.json</c> (inmoose's <c>lmFit</c> and <c>eBayes</c> on <c>~ group * x</c>, written by
/// <c>generate.py</c>), and blocked by subject against <c>blocked.json</c>'s <c>time_by_group</c> case
/// (R limma's <c>duplicateCorrelation</c>, <c>lmFit(block =, correlation =)</c> and <c>eBayes</c>).
/// </summary>
/// <remarks>
/// Both priors each time - limma's global prior and <c>trend = TRUE</c>, which PRISM's
/// <see cref="VariancePrior.LimmaTrend"/> is - through the whole public entry point, so the design
/// construction (centering, column order, covariates), the fit, the moderation, the df cap and BH are
/// all under test together.
/// </remarks>
public class InteractionGoldenTests
{
    private readonly ITestOutputHelper _out;

    public InteractionGoldenTests(ITestOutputHelper output) => _out = output;

    public static IEnumerable<object[]> Cases() => Golden.CaseNames("interaction.json");

    // Measured worst cases on the committed fixtures (printed by each test), each held with about
    // 100x of margin for another platform's floating point. Unblocked: t 7.5e-14 relative to
    // max(|t|, 1); p 8.5e-13 relative; prior df 7.5e-14 (the trend prior's spline and optimizer add a
    // few bits over the global prior's 2e-15). Blocked, where PRISM estimates the correlation itself
    // rather than being handed limma's: t 1.4e-14 and p 5.7e-14, the correlation within the 1e-12
    // BlockedGoldenTests holds it to. The effect and the arm changes are the coefficients times the
    // span, held as t is.
    private const double EffectTolerance = 1e-11;
    private const double TTolerance = 1e-11;
    private const double PTolerance = 1e-10;
    private const double DfPriorTolerance = 1e-11;
    private const double BlockedTTolerance = 1e-11;
    private const double BlockedPTolerance = 1e-11;
    private const double CorrelationTolerance = 1e-12;

    [Theory]
    [MemberData(nameof(Cases))]
    public void Unblocked_MatchesLimma(string name)
    {
        var c = Golden.Case("interaction.json", name);
        var expr = Golden.Mat(c, "expr_log2");
        var groupB = Golden.Vec(c, "group_b");
        var x = Golden.Vec(c, "x");
        var span = Golden.Num(c, "x_span");
        var ids = Enumerable.Range(0, expr.GetLength(0)).Select(i => $"F{i}").ToArray();
        var a = Enumerable.Range(0, groupB.Length).Where(s => groupB[s] == 0).ToArray();
        var b = Enumerable.Range(0, groupB.Length).Where(s => groupB[s] == 1).ToArray();
        IReadOnlyList<Covariate>? covariates = c.TryGetProperty("covariate", out var cov)
            ? new Covariate[] { new NumericCovariate("age", Golden.Vec(cov)) }
            : null;

        var coef = Golden.Vec(c, "coef");
        var slopeA = Golden.Vec(c, "slope_a");
        var amean = Golden.Vec(c, "amean");
        foreach (var (prior, variancePrior) in new[] { ("global", VariancePrior.Global), ("trend", VariancePrior.LimmaTrend) })
        {
            var e = c.GetProperty(prior);
            var res = Differential.RunInteraction(expr, ids, a, b, x, new DifferentialOptions
            {
                Design = DifferentialDesign.Interaction,
                Prior = variancePrior,
                TrendColumn = "day",
                Covariates = covariates,
            });

            Assert.True(res.IsInteraction);
            Assert.False(res.IsTrend);
            Assert.Equal(span, res.TrendRange);
            Assert.Equal(a.Length, res.NA);
            Assert.Equal(b.Length, res.NB);
            Golden.Close(Golden.Num(e, "df_prior"), res.DfPrior, DfPriorTolerance, $"{name} {prior} df_prior");

            var t = Golden.Vec(e, "t");
            var p = Golden.Vec(e, "p");
            var adj = Golden.Vec(e, "adj_p");
            var byId = res.Rows.ToDictionary(r => r.FeatureId);
            Assert.Equal(coef.Count(double.IsFinite), res.NFeaturesTested);
            double worstT = 0, worstP = 0;
            for (var i = 0; i < ids.Length; i++)
            {
                var r = byId[ids[i]];
                Near(coef[i] * span, r.LogFc, EffectTolerance, $"{name} {prior} logfc[{i}]");
                Near(slopeA[i] * span, r.MeanA, EffectTolerance, $"{name} {prior} mean_a[{i}]");
                Near((slopeA[i] + coef[i]) * span, r.MeanB, EffectTolerance, $"{name} {prior} mean_b[{i}]");
                Near(amean[i], r.AveExpr, EffectTolerance, $"{name} {prior} amean[{i}]");
                Near(t[i], r.T, TTolerance, $"{name} {prior} t[{i}]");
                Golden.Close(p[i], r.PValue, PTolerance, $"{name} {prior} p[{i}]");
                Golden.Close(adj[i], r.AdjPValue, PTolerance, $"{name} {prior} adj_p[{i}]");
                worstT = Math.Max(worstT, Math.Abs(t[i] - r.T) / Math.Max(Math.Abs(t[i]), 1));
                worstP = Math.Max(worstP, Math.Abs(p[i] - r.PValue) / p[i]);
            }

            _out.WriteLine($"{name} {prior}: worst t {worstT:E2}, worst p {worstP:E2}, df_prior "
                + $"{Math.Abs(res.DfPrior - Golden.Num(e, "df_prior")) / Golden.Num(e, "df_prior"):E2}");
        }
    }

    /// <summary>
    /// The interaction blocked by subject, against R limma: the correlation PRISM estimates, and the
    /// moderated t and p of the <c>groupB_time</c> coefficient under both priors.
    /// </summary>
    [Fact]
    public void BlockedBySubject_MatchesRLimma()
    {
        var c = Golden.Case("blocked.json", "time_by_group");
        var expr = Golden.Mat(c, "expr");
        var design = Golden.Mat(c, "design");
        var block = c.GetProperty("block").EnumerateArray().Select(e => e.GetString()).ToArray();
        var n = design.GetLength(0);
        var ids = Enumerable.Range(0, expr.GetLength(0)).Select(i => $"F{i}").ToArray();
        var a = Enumerable.Range(0, n).Where(s => design[s, 1] == 0).ToArray();
        var b = Enumerable.Range(0, n).Where(s => design[s, 1] == 1).ToArray();
        var x = Enumerable.Range(0, n).Select(s => design[s, 2]).ToArray();
        var span = x.Max() - x.Min();
        var coefficients = Golden.Mat(c, "coefficients");

        foreach (var (prior, variancePrior) in new[] { ("global", VariancePrior.Global), ("trend", VariancePrior.LimmaTrend) })
        {
            var e = c.GetProperty(prior);
            var res = Differential.RunInteraction(expr, ids, a, b, x, new DifferentialOptions
            {
                Design = DifferentialDesign.Interaction,
                Prior = variancePrior,
                SubjectLabels = block,
                TrendColumn = "time",
            });

            Assert.True(res.IsBlocked);
            Assert.True(res.IsInteraction);
            Near(Golden.Num(c, "consensus_correlation"), res.BlockCorrelation, CorrelationTolerance,
                $"{prior} consensus");
            Golden.Close(Golden.Num(e, "df_prior"), res.DfPrior, BlockedTTolerance, $"{prior} df_prior");
            var t = Golden.Mat(e, "t");
            var p = Golden.Mat(e, "p");
            var byId = res.Rows.ToDictionary(r => r.FeatureId);
            double worstT = 0, worstP = 0;
            for (var i = 0; i < ids.Length; i++)
            {
                var r = byId[ids[i]];
                Near(coefficients[i, 3] * span, r.LogFc, BlockedTTolerance, $"{prior} logfc[{i}]");
                Near(coefficients[i, 2] * span, r.MeanA, BlockedTTolerance, $"{prior} mean_a[{i}]");
                Near(t[i, 3], r.T, BlockedTTolerance, $"{prior} t[{i}]");
                Golden.Close(p[i, 3], r.PValue, BlockedPTolerance, $"{prior} p[{i}]");
                worstT = Math.Max(worstT, Math.Abs(t[i, 3] - r.T) / Math.Max(Math.Abs(t[i, 3]), 1));
                worstP = Math.Max(worstP, Math.Abs(p[i, 3] - r.PValue) / p[i, 3]);
            }

            _out.WriteLine($"blocked {prior}: worst t {worstT:E2}, worst p {worstP:E2}");
        }
    }

    private static void Near(double expected, double actual, double tol, string what) =>
        Assert.True(Math.Abs(actual - expected) <= tol * Math.Max(Math.Abs(expected), 1.0),
            $"{what}: expected {expected:R}, actual {actual:R}");
}
