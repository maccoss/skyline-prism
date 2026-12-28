using System;
using System.IO;
using System.Linq;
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

    // Under its own name it would replace PRISM's Sample Type, which the QC pane opens on.
    [Fact]
    public void ASampleTypeColumnInTheMetadata_DoesNotStandInForPrismsInQc()
    {
        var path = Path.Combine(Path.GetTempPath(), $"prism-type-{Guid.NewGuid():N}.csv");
        try
        {
            var names = DifferentialDataset.Load(OutputDir, FeatureLevel.Protein).MetadataValues("sample").Distinct();
            File.WriteAllLines(path, names.Select(n => n + ",Plasma,S1").Prepend("Patient,Sample Type,Site"));

            var joined = QcGroupColumns.JoinedAnnotations(
                MainWindow.LoadWithMetadata(OutputDir, FeatureLevel.Protein, path));

            Assert.Equal(new[] { "Sample Type (additional metadata)", "Site" }, joined.Columns);
            Assert.Equal(new[] { "Sample Type", "Sample Type (additional metadata)", "Site" },
                QcGroupColumns.Offer(Array.Empty<string>(), joined.Columns));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void NoMetadataFile_HasNothingToReport()
        => Assert.Null(MainWindow.LoadWithMetadata(OutputDir, FeatureLevel.Protein, null).AdditionalMetadataStatus);
}
