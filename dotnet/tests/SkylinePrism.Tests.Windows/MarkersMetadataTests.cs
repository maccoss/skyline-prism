using System;
using System.IO;
using SkylinePrism.App;
using SkylinePrism.Core.DifferentialAnalysis;
using Xunit;

namespace SkylinePrism.Tests.Windows;

/// <summary>
/// The matrix the Markers pane loads for itself, when the Differential pane is not on the same one. A
/// metadata file that adds nothing must not stop it loading, and must not go unmentioned either.
/// </summary>
public class MarkersMetadataTests
{
    private static readonly string OutputDir = Path.GetFullPath(Path.Combine(
        AppContext.BaseDirectory, "..", "..", "..", "..", "..",
        "tests", "fixtures", "mini", "e2e-sum", "output"));

    [Fact]
    public void AMissingMetadataFile_LoadsTheMatrixAndSaysSo()
    {
        var gone = Path.Combine(Path.GetTempPath(), $"prism-gone-{Guid.NewGuid():N}.csv");

        var ds = MainWindow.LoadWithMetadata(OutputDir, FeatureLevel.Protein, gone);

        Assert.NotEmpty(ds.FeatureIds);
        Assert.Contains("not found", ds.AdditionalMetadataStatus, StringComparison.Ordinal);
    }

    [Fact]
    public void NoMetadataFile_HasNothingToReport()
        => Assert.Null(MainWindow.LoadWithMetadata(OutputDir, FeatureLevel.Protein, null).AdditionalMetadataStatus);
}
