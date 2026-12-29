using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using System.Windows;
using SkylinePrism.Core.DifferentialAnalysis;
using SkylinePrism.Core.IO;

namespace SkylinePrism.App;

/// <summary>
/// The "Quant report" button: run the Differential pane's current contrast across every view and write a
/// self-contained quant_report.html plus the result tables (CSV) to a quant/ folder, the way the pipeline
/// writes its own outputs. The pane only gathers its controls into a <see cref="QuantRequest"/>; the
/// analysis is <see cref="QuantAnalysis.Run"/>, the same code <c>prism differential --report</c> runs.
/// </summary>
public partial class MainWindow
{
    private async void OnGenerateQuantReport(object sender, RoutedEventArgs e)
    {
        try
        {
            using (BeginDiffBusy())
                await GenerateQuantReportAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnGenerateQuantReport), ex);
        }
    }

    private async Task GenerateQuantReportAsync()
    {
        if (_diffDataset is null)
        {
            DiffStatusText.Text = "Load a run and set up a contrast before writing a quant report.";
            return;
        }

        var dir = OutputDirBox.Text?.Trim();
        if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir))
        {
            DiffStatusText.Text = "Set a PRISM output directory above.";
            return;
        }

        if (_isRunning)
        {
            DiffStatusText.Text = "A PRISM run is in progress - wait for it to finish.";
            return;
        }

        if (RunDirectoryMustNotBeRead(dir))
        {
            DiffStatusText.Text = ResultsKeptText; // the report reads the files again
            return;
        }

        if (!TryBuildQuantRequest(dir, out var request, out var problem))
        {
            DiffStatusText.Text = problem;
            return;
        }

        DiffStatusText.Text = "Generating quant report...";
        var wait = _quantReportWait.Token;
        QuantReportButton.IsEnabled = false;
        try
        {
            var result = await Task.Run(() =>
            {
                using var waiting = DuckDbGate.Waiting(wait);
                return QuantAnalysis.Run(request);
            });

            // Cache the detection matrix so a later Detection-pane run on the same folder reuses it.
            if (result.DetectionMatrix is not null)
            {
                _detectionData = result.DetectionMatrix;
                _detectionDir = dir;
            }

            DiffStatusText.Text = $"Quant report written to {result.HtmlPath}."
                + string.Concat(result.Notes.Select(n => " " + n));
            try
            {
                Process.Start(new ProcessStartInfo(result.HtmlPath) { UseShellExecute = true });
            }
            catch
            {
                // Opening the browser is best-effort; the file is written regardless.
            }
        }
        catch (OperationCanceledException)
        {
            DiffStatusText.Text = "Quant report not written: a PRISM run started. Wait for it to finish.";
        }
        catch (IOException ex)
        {
            // A file the report rewrites is open elsewhere (QuantReport refuses before writing and names
            // it), or a write failed. Say so where the user is looking: left to the handler, the message
            // went only to the Log tab and this line stayed on "Generating quant report...".
            App.WriteLog($"Quant report failed: {ex}");
            DiffStatusText.Text = "Quant report not written: " + ex.Message;
        }
        finally
        {
            QuantReportButton.IsEnabled = true;
            // A quant report is enough to publish, so a directory written with the QC report turned off
            // becomes publishable here.
            UpdateReportButtons();
        }
    }

    /// <summary>
    /// The pane's current contrast as the <see cref="QuantRequest"/> its Quant report button runs -
    /// the one place it is gathered, so the report and Show Command Line's <c>prism differential</c>
    /// line (<see cref="QuantCommand"/>) cannot describe two different analyses. False, with what is
    /// missing, when the contrast is not complete.
    /// </summary>
    /// <remarks>Reads WPF controls: call it on the UI thread.</remarks>
    private bool TryBuildQuantRequest(string dir, out QuantRequest request, out string problem)
    {
        request = null!;
        problem = string.Empty;
        if (_diffDataset is null)
        {
            problem = "Load a run and set up a contrast before writing a quant report.";
            return false;
        }

        if (_diffNotRun)
        {
            problem = "The analysis was not run with this data. Change its settings, or click Run as set, first.";
            return false;
        }

        var ds = _diffDataset;
        var options = DiffOptions(WithoutTestedTerm(SelectedCovariatesFor(ds.SampleIds)));
        string? groupBy = null;
        List<int> groupA = new(), groupB = new();
        List<string> aLevels = new(), bLevels = new();
        if (options.Design.UsesAxis() && DiffTrendColumn() is null)
        {
            problem = "Pick a numeric trend column first.";
            return false;
        }

        if (!DiffIsTrend())
        {
            if (!TryGetGroups(out var col, out groupA, out groupB, out _, out _))
            {
                problem = "Pick a group-by column and two values before writing a report.";
                return false;
            }

            groupBy = col;
            (aLevels, bLevels) = SelectedArmLevels();
        }

        request = new QuantRequest
        {
            OutputDir = dir,
            Dataset = ds,
            Options = options,
            Rule = DiffRule(),
            SubjectColumn = DiffSubjectColumn(),
            GroupBy = groupBy,
            GroupA = groupA,
            GroupB = groupB,
            ALevels = aLevels,
            BLevels = bLevels,
            // The pane's restriction, or the report would fit the trend over every sample while the
            // pane shows a subset - and its recorded command would leave out --restrict-to.
            Restrictions = DiffIsTrend() ? DiffRestrictions() : Array.Empty<QuantRestriction>(),
            MarkerPanels = _markersPanelItems.Where(i => i.IsSelected).Select(i => i.List).ToList(),
            MarkerGroupBy = MarkersGroupByCombo.SelectedItem as string,
            // Enrichment always runs from the button; with no network it becomes a note, not a failure.
            EnrichmentPoster = DiffPoster,
            // The Enrichment view's own choice, so the report enriches the way the pane just did.
            EnrichmentPooled = DiffEnrichPooled(),
            // The Organism box: its choice, or null while it holds the guess, which the report then
            // infers again and says where from. Orthologs only as ticked, and never for human.
            Organism = DiffOrganismRequested(),
            EnrichmentOrthologs = DiffOrthologs(),
            // Opt-in, as --detection is, and only where the design has two groups to compare.
            RunDetection = QuantDetectionCheck.IsChecked == true && !options.Design.UsesAxis(),
            CachedDetection = _detectionData is not null && _detectionDir == dir ? _detectionData : null,
        };
        return true;
    }

    /// <summary>
    /// The <c>prism differential ... --report</c> line for the pane's current contrast - what its
    /// Quant report would record as its command - for Show Command Line, or a sentence saying why
    /// there is none; null when no run is loaded in the pane.
    /// </summary>
    private string? DifferentialCommandLine(string outputDir)
    {
        if (_diffDataset is null)
            return null;
        if (!TryBuildQuantRequest(outputDir, out var request, out var problem))
            return "# Differential pane: " + problem;
        var options = QuantAnalysis.EffectiveOptions(request.Options, out _);
        return QuantCommand.For(request, options, out var reason)
               ?? "# Differential pane: no command-line equivalent - " + reason;
    }
}
