using System;
using System.IO;
using Xunit;

namespace SkylinePrism.Tests.Windows;

/// <summary>
/// What the Differential pane hands to its Quant report and to the covariate list.
///
/// <para>Two defects, both silent. The Quant report button built its request without the pane's
/// Restrict-to choice, so a report fitted the trend over every sample while the pane showed a subset -
/// and its recorded command left out <c>--restrict-to</c>. And the tested term was dropped from the
/// covariates by the axis LABEL ("Longitudinal Draw Description (Week)"), which names no column, so
/// the column's own categories stayed in the design, collinear with the timepoints tested.</para>
///
/// <para>Source checks, in the same style and for the same reason as <see cref="FastaPickerTests"/>:
/// the code lives in <c>MainWindow</c> and needs a real window, a loaded run and a dispatcher to
/// exercise, but the defect is visible in the source. The restriction itself is tested where it is
/// computed (<c>TrendRestrictionTests</c>), which is the one place both the pane and the report call.</para>
/// </summary>
public class DifferentialReportWiringTests
{
    private static string AppDir =>
        Path.GetFullPath(Path.Combine(
            AppContext.BaseDirectory, "..", "..", "..", "..", "..", "src", "SkylinePrism.App"));

    // Line endings normalized: a checkout may hold either, and the markers below are written with LF.
    private static string Source(string file) => File.ReadAllText(Path.Combine(AppDir, file)).Replace("\r\n", "\n");

    [Fact]
    public void TheQuantReport_CarriesThePanesRestriction()
    {
        var request = Between(Source("MainWindow.QuantReport.cs"), "request = new QuantRequest", "};");
        Assert.Contains("Restrictions = DiffIsTrend() ? DiffRestrictions()", request, StringComparison.Ordinal);
    }

    /// <summary>
    /// Detection is opt-in from the pane as from the CLI: the report runs it only when the Detection
    /// box is ticked, and never under a design with no two groups to compare.
    /// </summary>
    [Fact]
    public void TheQuantReport_RunsDetectionOnlyWhenTicked()
    {
        var request = Between(Source("MainWindow.QuantReport.cs"), "request = new QuantRequest", "};");
        Assert.Contains("RunDetection = QuantDetectionCheck.IsChecked == true && !options.Design.UsesAxis()",
            request, StringComparison.Ordinal);
        Assert.Contains("x:Name=\"QuantDetectionCheck\" Content=\"Detection\" IsChecked=\"False\"",
            File.ReadAllText(Path.Combine(AppDir, "MainWindow.xaml")), StringComparison.Ordinal);
    }

    /// <summary>
    /// The Organism box and the Human orthologs box reach the report, and so its recorded
    /// <c>--organism</c> / <c>--enrichment-orthologs</c>, the same way they reach the Enrichment view:
    /// the box's choice (null while it holds the guess) and orthologs only as ticked.
    /// </summary>
    [Fact]
    public void TheOrganismAndOrthologChoices_ReachTheReportAndTheEnrichmentView()
    {
        var request = Between(Source("MainWindow.QuantReport.cs"), "request = new QuantRequest", "};");
        Assert.Contains("Organism = DiffOrganismRequested(),", request, StringComparison.Ordinal);
        Assert.Contains("EnrichmentOrthologs = DiffOrthologs(),", request, StringComparison.Ordinal);

        var view = Between(Source("MainWindow.Differential.cs"), "private async Task RunEnrichmentAsync(", "\n    }\n");
        // The choice, else the guess the load made off the UI thread (which read the FASTA headers).
        Assert.Contains("var requested = DiffOrganismRequested();", view, StringComparison.Ordinal);
        Assert.Contains("requested ?? _diffOrganismInferred", view, StringComparison.Ordinal);
        var load = Between(Source("MainWindow.Differential.cs"), "private async Task LoadDifferentialAsync(", "\n    }\n");
        Assert.Contains("loaded.FastaPath", load, StringComparison.Ordinal);
        Assert.Contains("DiffPoster, orthologs)", view, StringComparison.Ordinal);

        var xaml = File.ReadAllText(Path.Combine(AppDir, "MainWindow.xaml"));
        Assert.Contains("x:Name=\"DiffOrganismCombo\" IsEditable=\"True\"", xaml, StringComparison.Ordinal);
        Assert.Contains("x:Name=\"DiffOrthologsCheck\" Content=\"Human orthologs (g:Orth)\" IsChecked=\"False\"",
            xaml, StringComparison.Ordinal);
    }

    /// <summary>
    /// A run made with the removed vsn is flagged in the panes that read it, not only in the log on another tab.
    /// </summary>
    [Fact]
    public void ALoadedRunsWarning_IsShownInThePanesThatReadIt()
    {
        var diff = Between(Source("MainWindow.Differential.cs"), "private async Task LoadDifferentialAsync(", "\n    }\n");
        Assert.Contains("ShowRunWarning(DiffRunWarningText, ds);", diff, StringComparison.Ordinal);
        var markers = Between(Source("MainWindow.Markers.cs"), "private async Task LoadMarkersAsync(", "\n    }\n");
        Assert.Contains("ShowRunWarning(MarkersRunWarningText, ds);", markers, StringComparison.Ordinal);
    }

    /// <summary>
    /// Show Command Line carries the Differential pane's <c>prism differential</c> line, built by
    /// QuantCommand from the SAME request the Quant report button runs - one builder, so the line and
    /// the report cannot describe different analyses.
    /// </summary>
    [Fact]
    public void ShowCommandLine_CarriesTheDifferentialCommand_FromTheReportsOwnRequest()
    {
        var show = Between(Source("MainWindow.xaml.cs"), "private void OnShowCommandLine(", "\n    }\n");
        Assert.Contains("DifferentialCommandLine(outputDir)", show, StringComparison.Ordinal);
        var line = Between(Source("MainWindow.QuantReport.cs"), "private string? DifferentialCommandLine(", "\n    }\n");
        Assert.Contains("TryBuildQuantRequest(", line, StringComparison.Ordinal);
        Assert.Contains("QuantCommand.For(", line, StringComparison.Ordinal);
        var generate = Between(Source("MainWindow.QuantReport.cs"), "private async Task GenerateQuantReportAsync()", "\n    }\n");
        Assert.Contains("TryBuildQuantRequest(dir, out var request", generate, StringComparison.Ordinal);
    }

    /// <summary>The pane's interaction runs Core's RunInteraction - the call the report and the CLI make.</summary>
    [Fact]
    public void TheInteractionDesign_RunsCoresInteraction()
    {
        var source = Source("MainWindow.Differential.cs");
        Assert.Contains("\"Interaction\" => DifferentialDesign.Interaction", source, StringComparison.Ordinal);
        var run = Between(source, "private async Task RunInteractionVolcanoAsync(", "\n    }\n");
        Assert.Contains("Differential.RunInteraction(", run, StringComparison.Ordinal);
        Assert.Contains("Tag=\"Interaction\"", File.ReadAllText(Path.Combine(AppDir, "MainWindow.xaml")),
            StringComparison.Ordinal);
    }

    [Fact]
    public void ThePanesTrend_AndItsReport_RestrictThroughTheSameResolver()
    {
        // The pane's own trend uses the restrictions the report is given, through the resolver the
        // report runs - so the samples the pane shows and the samples the report fits cannot differ.
        var columns = Between(Source("MainWindow.Differential.cs"), "private int[] DiffTrendColumns()", ";\n");
        Assert.Contains("QuantAnalysis.KeptColumns(DiffRestrictions()", columns, StringComparison.Ordinal);
    }

    [Fact]
    public void TheTrendPicker_IsRebuiltWhenAnAxisReadsDifferently_NotOnlyWhenItsLabelChanges()
    {
        // Another output directory can offer the same label at a different position; compared on
        // labels alone, the old option kept reading every sample as NaN.
        var populate = Between(Source("MainWindow.Differential.cs"),
            "private void PopulateTrendColumns(", "\n    }\n");
        Assert.Contains("a.Position", populate, StringComparison.Ordinal);
        Assert.Contains("TrendAxis.DescribePreview(a)", populate, StringComparison.Ordinal);
    }

    [Fact]
    public void TheTestedTerm_IsDroppedByItsColumn_NotItsLabel()
    {
        var drop = Between(Source("MainWindow.Differential.cs"),
            "private IReadOnlyList<Covariate>? WithoutTestedTerm(", "\n    }\n");
        Assert.Contains("axis.Column", drop, StringComparison.Ordinal);
        Assert.DoesNotContain("DiffTrendColumn()", drop, StringComparison.Ordinal);
    }

    private static string Between(string source, string start, string end)
    {
        var from = source.IndexOf(start, StringComparison.Ordinal);
        Assert.True(from >= 0, $"'{start}' not found - the test needs updating with the code.");
        var to = source.IndexOf(end, from, StringComparison.Ordinal);
        Assert.True(to >= 0, $"'{end}' not found after '{start}' - the test needs updating with the code.");
        return source[from..to];
    }
}
