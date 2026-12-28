using System;
using System.Collections.Generic;
using SkylinePrism.App;
using SkylinePrism.Core.DifferentialAnalysis;
using Xunit;

namespace SkylinePrism.Tests.Windows;

/// <summary>
/// After a load the Differential pane reruns by itself only the analysis the user last asked for. Each
/// choice that can change with the data has to count as a difference, or another analysis runs unasked.
/// </summary>
public class DiffSetupTests
{
    private static readonly DiffSetup Contrast = new(DifferentialDesign.BlockedBySubject, "Diagnosis",
        new[] { "AD", "MCI" }, new[] { "Control" }, "Subject", null,
        new[] { ("Age", CovariateKind.Numeric) }, null);

    private static readonly string[] Groups = { "AD", "Control", "MCI", "Other" };

    private static readonly DiffSetup Trend = new(DifferentialDesign.LinearTrend, null,
        Array.Empty<string>(), Array.Empty<string>(), null, "Week",
        Array.Empty<(string, CovariateKind)>(), new QuantRestriction("Drug", new[] { "Verapamil", "None" }));

    [Fact]
    public void SameChoices_AreTheSameAnalysis_WhateverTheirOrder()
    {
        Assert.Empty((Contrast with { ArmA = new[] { "MCI", "AD" } }).DifferencesFrom(Contrast, Groups));
        Assert.Empty((Trend with { Restriction = new QuantRestriction("Drug", new[] { "None", "Verapamil" }) })
            .DifferencesFrom(Trend, Groups));
    }

    public static IEnumerable<object[]> Changes() => new[]
    {
        new object[] { Contrast with { Design = DifferentialDesign.Unpaired }, Contrast, "design has changed" },
        new object[] { Trend with { Design = DifferentialDesign.Unpaired }, Trend, "no numeric column" },
        new object[] { Contrast with { GroupBy = "Sex" }, Contrast, "no column Diagnosis" },
        new object[] { Contrast with { ArmA = new[] { "AD" } }, Contrast, "groups are now AD and Control" },
        new object[] { Contrast with { ArmB = new[] { "Control", "Other" } }, Contrast, "groups are now" },
        new object[] { Contrast with { Subject = null }, Contrast, "no Subject column Subject" },
        new object[] { Contrast, Contrast with { Subject = null }, "Subject column is now" },
        new object[] { Trend with { Axis = "Age" }, Trend, "no trend column Week" },
        new object[] { Contrast with { Covariates = Array.Empty<(string, CovariateKind)>() }, Contrast, "no covariate Age" },
        new object[] { Contrast with { Covariates = new[] { ("Age", CovariateKind.Categorical) } }, Contrast, "now categorical, not numeric" },
        new object[] { Contrast, Contrast with { Covariates = Array.Empty<(string, CovariateKind)>() }, "Age is ticked again" },
        new object[] { Trend with { Restriction = null }, Trend, "no Drug = Verapamil or None" },
        new object[] { Trend with { Restriction = new QuantRestriction("Drug", new[] { "None" }) }, Trend, "no Drug = Verapamil" },
        new object[] { Trend, Trend with { Restriction = null }, "now restricted to Drug" },
    };

    [Theory]
    [MemberData(nameof(Changes))]
    public void AnyChange_IsNamed(object now, object asked, string expected) =>
        Assert.Contains(expected, Assert.Single(((DiffSetup)now).DifferencesFrom((DiffSetup)asked, Groups)), StringComparison.Ordinal);

    /// <summary>
    /// With one arm's only value renamed both arms go back to defaults, and Control lands in the first. It is
    /// still in the data, so only the renamed value is reported.
    /// </summary>
    [Fact]
    public void OnlyValuesTheDataLacks_AreCalledGone()
    {
        var asked = Contrast with { ArmA = new[] { "AD" } };
        var now = asked with { ArmA = new[] { "Control" }, ArmB = new[] { "MCI" } };
        Assert.Equal(new[] { "Diagnosis has no AD" }, now.DifferencesFrom(asked, new[] { "Control", "MCI" }));
    }

    [Fact]
    public void Complete_NeedsWhatTheDesignUses()
    {
        Assert.True(Contrast.IsComplete);
        Assert.True(Trend.IsComplete); // a trend has no arms
        Assert.False((Contrast with { ArmB = Array.Empty<string>() }).IsComplete);
        Assert.False((Contrast with { Subject = null }).IsComplete);
        Assert.False((Trend with { Axis = null }).IsComplete);
    }
}
