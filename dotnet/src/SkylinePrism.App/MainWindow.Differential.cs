using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using SkylinePrism.Core.DifferentialAnalysis;
using SkylinePrism.Core.DifferentialAnalysis.Detection;
using SkylinePrism.Core.DifferentialAnalysis.Enrichment;
using SkylinePrism.Core.IO;
using SkylinePrism.Core.Pipeline;
using SkylinePrism.Core.Qc;
using SkylinePrism.Core.Visualization;
using SkylinePrism.Skyline;

namespace SkylinePrism.App;

/// <summary>
/// The Differential visualization pane: load the corrected matrix from the current output directory
/// and offer three views over a two-group contrast - a limma moderated-t Volcano, a sample PCA, and a
/// peptide Detection-frequency test. All statistics live in SkylinePrism.Core; this is presentation.
/// </summary>
public partial class MainWindow
{
    private static readonly string[] DiffPalette =
    {
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    };

    /// <summary>
    /// Columns PRISM writes into sample_metadata.csv itself, never a default to group by. Taken from
    /// the writer rather than listed here: acquired_time and run_order were added to the file, a
    /// copy of the list here did not move, and every document with Skyline's Acquired Time then
    /// defaulted to a column unique per run.
    /// </summary>
    private static readonly HashSet<string> ReservedMetaColumns =
        new(PrismPipeline.SampleMetadataColumns, StringComparer.Ordinal);

    /// <summary>
    /// Marker sizes for the scatter views (Volcano and the two Detection plots), the significant
    /// series a little larger so it still reads as the emphasized one.
    /// </summary>
    /// <remarks>
    /// Raised from 6/7. At that size a point on a full-screen Volcano was a two-pixel speck: hard to
    /// see at all on a sparse plot, and much smaller than the 18 px
    /// <see cref="QcPlotChrome.HoverRadiusPx"/> that decides what a click lands on - so the target
    /// was far bigger than the thing it was aiming at, which reads as a plot that does not respond.
    /// Named rather than repeated at each call site, because the three views must agree for the
    /// hover radius to mean the same thing on each.
    /// </remarks>
    private const float DiffPointSize = 9;

    /// <summary><see cref="DiffPointSize"/> for the significant series.</summary>
    private const float DiffSigPointSize = 11;

    private DifferentialDataset? _diffDataset;
    private Dictionary<string, string> _diffLabelById = new(StringComparer.Ordinal);

    /// <summary>
    /// What enrichment calls each feature - its gene symbol(s), else its UniProt accession(s) - the
    /// same <see cref="EnrichmentIdentifiers"/> the quant report submits. No entry where neither is known.
    /// </summary>
    private EnrichmentIdentifiers _diffEnrichIds = EnrichmentIdentifiers.FromGenes(_ => null);
    private DetectionMatrixData? _detectionData;
    private string? _detectionDir;
    private string? _clinicalCsvPath;

    // One chosen while the output directory's files are incomplete and results read from them before are
    // still loaded. Until it can be used, _clinicalCsvPath stays the file those results were joined to.
    private string? _pendingClinicalCsvPath;

    // Whether a run has begun into this directory since the loaded results were read, so that they can no
    // longer be read back from it.
    private bool _diffReadBeforeRun;
    private bool _markersReadBeforeRun;

    // Whether the metadata file in use took the place of another.
    private bool _metadataFileReplaced;

    // Set when a file is chosen: the next load opens on its first column rather than on the last one used.
    private bool _diffOpenOnJoined;
    private List<DiffCovariateChoice> _diffCovariateValues = new();

    /// <summary>The ticked covariates, one row each, in the order they appear in the picker.</summary>
    private readonly System.Collections.ObjectModel.ObservableCollection<DiffCovariateChoice> _diffCovariateRows = new();

    /// <summary>A row's x: stop adjusting for that column, and rerun.</summary>
    private async void OnDiffCovariateRemove(object sender, RoutedEventArgs e)
    {
        try
        {
            if ((sender as FrameworkElement)?.DataContext is not DiffCovariateChoice choice)
                return;
            choice.IsSelected = false;
            if (_diffDataset is not null && !_diffSuppress)
                await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffCovariateRemove), ex);
        }
    }

    /// <summary>A type switched on a row: the model changed, so rerun.</summary>
    private async void OnDiffCovariateKindChanged()
    {
        try
        {
            RefreshDiffCovariateRows();
            UpdateDiffMethodSummary();
            if (_diffDataset is not null && !_diffSuppress)
                await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffCovariateKindChanged), ex);
        }
    }

    /// <summary>
    /// Rebuild the covariate rows from the ticks, and write each one's note - what the design will
    /// do with it over the arms as they stand now (<see cref="Differential.CovariateNotes(Covariate, IReadOnlyList{int}, IReadOnlyList{int}, DifferentialOptions)"/>).
    /// </summary>
    /// <remarks>
    /// Called whenever something the note depends on changes: a tick, a type, the arms, the design.
    /// It reads metadata only, so it is cheap. With no arms picked yet there is nothing to be nested
    /// in, and the note stays empty rather than guessing.
    /// </remarks>
    private void RefreshDiffCovariateRows()
    {
        var ticked = _diffCovariateValues.Where(v => v.IsSelected).ToList();
        if (!ticked.SequenceEqual(_diffCovariateRows))
        {
            _diffCovariateRows.Clear();
            foreach (var t in ticked)
                _diffCovariateRows.Add(t);
        }

        if (_diffDataset is null)
            return;
        // The options the run would use, so the preview takes the same design path (pairing,
        // subject block, trend selection) and reports what that path will do.
        var options = DiffOptions(null);
        var trend = DiffIsTrend();
        int[]? trendColumns = trend ? DiffTrendColumns() : null;
        var x = trend ? DiffTrendValues() : null;
        // An interaction tests its axis as well as its groups, so the axis is left out there too.
        var testedColumn = DiffSelectedDesign().UsesAxis() ? DiffTrendAxis()?.Column : null;
        List<int>? a = null, b = null;
        if (!trend && !TryGetGroups(out _, out a, out b, out _, out _))
            a = b = null;

        foreach (var row in ticked)
        {
            if (testedColumn is not null && string.Equals(row.Name, testedColumn, StringComparison.Ordinal))
            {
                // WithoutTestedTerm removes it from the run; say so rather than preview a fit it gets no part in.
                row.Note = DiffIsInteraction()
                    ? "This is the axis the two arms are compared along, so it is left out of the adjustment."
                    : "This is the column the trend is fitted against, so it is left out of the adjustment.";
                continue;
            }

            var cov = DetectionAnalysis.CovariatesFor(_diffDataset, new[] { row.Name }, _diffDataset.SampleIds,
                row.Overridden ? new Dictionary<string, CovariateKind> { [row.Name] = row.Kind } : null)!.Single();
            IReadOnlyList<string> notes = trend
                ? trendColumns is { Length: > 0 } && x is not null
                    ? Differential.CovariateNotes(cov, trendColumns, x, options)
                    : Array.Empty<string>()
                : a is { Count: > 0 } && b is { Count: > 0 }
                    ? Differential.CovariateNotes(cov, a, b, options)
                    : Array.Empty<string>();
            row.Note = string.Join(" ", notes);
        }
    }

    // The two contrast arms, as tick lists. An arm is a SET of metadata values whose samples are
    // pooled, not a single value - which is what lets two control classes be contrasted against the
    // rest as one arm.
    private List<QcGroupValue> _diffAValues = new();
    private List<QcGroupValue> _diffBValues = new();

    /// <summary>The Group-by column the arm lists were built for, or null while the pickers are empty.</summary>
    private string? _diffArmsColumn;

    /// <summary>The contrast the user set up, kept by name across every rebuild of the pickers.</summary>
    private readonly DiffContrastMemory _diffMemory = new();

    private HttpJsonPoster? _diffPoster;
    private bool _diffSuppress;
    private int _diffRequest;

    /// <summary>
    /// Generation counter for the VIEW computations, separate from the loader's.
    /// </summary>
    /// <remarks>
    /// The loader has always had one; the views did not, and every selector in this pane now
    /// re-runs on change - design, test, prior, correction, level, view - so two contrasts are
    /// routinely in flight at once. Without a token the SLOWER one wins whenever it happens to
    /// finish last, painting a plot and a hit table that the controls no longer describe. Checked
    /// after every await, because that is where another run can have started.
    /// </remarks>
    private int _diffViewRequest;
    private bool _diffLoaded;
    private string? _diffLoadedDir;
    private FeatureLevel _diffLoadedLevel;

    // Volcano click-to-boxplot state: each plotted point's location + feature id, the per-feature row for
    // the title, and the two groups' sample indices so the boxplot can pull that feature's abundances.
    private List<(ScottPlot.Coordinates Loc, string FeatureId)> _volcanoPoints = new();
    private Dictionary<string, DifferentialRow> _volcanoRowById = new(StringComparer.Ordinal);
    private List<int> _volcanoGroupA = new();
    private List<int> _volcanoGroupB = new();
    private string _volcanoAName = "A";
    private string _volcanoBName = "B";
    private FeatureDetailWindow? _featureDetailWindow;

    // Hover readout and selection ring, both created hidden by RenderVolcano and then only moved.
    // Moving a plottable and refreshing is far cheaper than re-rendering, and it means the highlight
    // does not depend on keeping the DifferentialResult alive to redraw from.
    private ScottPlot.Plottables.Marker? _volcanoHoverMarker;
    private ScottPlot.Plottables.Text? _volcanoHoverText;
    private ScottPlot.Plottables.Marker? _volcanoSelMarker;

    /// <summary>The feature the plot ring and the grid row are both pointing at, or null.</summary>
    private string? _volcanoSelectedId;

    /// <summary>
    /// Set while one of the two selections is being driven from the other. The grid raises
    /// SelectionChanged when its SelectedItem is set in code, so without this a plot click would
    /// select the row, which would re-enter and select the point, and each hop would re-issue the
    /// Skyline selection and reopen the detail window.
    /// </summary>
    private bool _volcanoSyncing;

    private enum DiffView
    {
        Volcano,
        Detection,
        Enrichment,
    }

    private sealed record VolcanoRow(string Feature, double Log2FC, double P, double AdjP, string FeatureId);

    private sealed record DetRow(string Peptide, double RateA, double RateB, double P, double Q);

    /// <summary>
    /// A paired detection row. OnlyA and OnlyB are the DISCORDANT pair counts - the only observations
    /// McNemar's test uses - so a result resting on three pairs cannot look like one resting on
    /// thirty.
    /// </summary>
    private sealed record DetPairedRow(
        string Peptide, double RateA, double RateB, int OnlyA, int OnlyB, double P, double Q);

    private sealed record DetGlmRow(string Peptide, double RateA, double RateB, double LogOR, double P, double Q);

    /// <summary>
    /// One enriched term in the table. <paramref name="Direction"/> leads because with up and down
    /// enriched separately the same term can be listed twice; <paramref name="TermKey"/> - direction
    /// and term id - is what a click looks the term up by.
    /// </summary>
    private sealed record EnrichRow(string Direction, string Source, string Term, double PValue, double Fold, string TermKey);

    /// <summary>The lookup key of a term: its id within one direction's list.</summary>
    private static string EnrichKey(EnrichmentTerm t) => $"{t.Direction}|{t.TermId}";

    /// <summary>A significant protein that a clicked enrichment term contains.</summary>
    private sealed record TermProtein(string Protein, string Gene, double Log2FC, double AdjP);

    // Enrichment click-to-members state: the terms just shown, keyed by id, and the significant
    // features of the run behind them, keyed by gene - so a clicked term names its member proteins.
    private Dictionary<string, EnrichmentTerm> _enrichTermsById = new(StringComparer.Ordinal);
    private Dictionary<string, List<TermProtein>> _enrichFeaturesByGene =
        new(StringComparer.OrdinalIgnoreCase);
    private TermProteinsWindow? _termProteinsWindow;

    private HttpJsonPoster DiffPoster => _diffPoster ??= new HttpJsonPoster();

    /// <summary>Forget the loaded matrix so the pane reloads on its next show (new dir / new run).</summary>
    private void InvalidateDifferential()
    {
        if (_diffBusy?.IsBusy == true && DiffStatusText.Text != DiffLoadingText)
            DiffStatusText.Text = "Stopped: the output directory changed, or a run finished. Open the pane again to load it.";
        DropDiffDataset();
        // A new directory is a new run with its own controls, so the prior-source default applies
        // again. Without this, opening a run WITHOUT controls and then one WITH them would leave
        // the second fitting its prior on design groups with nothing said.
        _diffPriorSourceDefaulted = false;
        _detectionData = null;
        _detectionDir = null;
        _detectionVersion++; // one still being read is the previous run's
        _detectionWait.Cancel(); // and one still waiting for its turn is not read at all
        _detectionWait = new CancellationTokenSource();
        // Blank the Organism box until a run loads; null-checked, as this can run before the XAML has.
        if (DiffOrganismCombo is not null)
            ShowDiffOrganism();
    }

    /// <summary>
    /// Drop the loaded matrix and its metadata, and any still being read, so the next visit loads again.
    /// All that another metadata file needs: the run is the same one, so its detection matrix and the
    /// user's choice of prior stand.
    /// </summary>
    private void DropDiffDataset()
    {
        _diffLoaded = false;
        _diffLoadedDir = null;
        _diffDataset = null;
        DiffRunAsSetButton.Visibility = Visibility.Collapsed;
        _diffReadBeforeRun = false;
        EnableDiffDataPickers();
        _diffViewRequest++; // a contrast still running was asked for with this data
        _diffRequest++;
        _diffLoading = false;
    }

    /// <summary>
    /// Show what a reader of the loaded run has to know (<see cref="DifferentialDataset.RunWarning"/>) above
    /// the pane's plot. Its own line, not the status line, which the next contrast overwrites. Changed only
    /// where the plot is cleared or replaced: invalidating the pane leaves the old plot up, still in need of it.
    /// </summary>
    private static void ShowRunWarning(System.Windows.Controls.TextBlock box, DifferentialDataset? ds)
    {
        box.Text = ds?.RunWarning is { } warning ? "WARNING: " + warning : "";
        box.Visibility = box.Text.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    /// <summary>
    /// Show what became of the additional metadata file
    /// (<see cref="DifferentialDataset.AdditionalMetadataStatus"/>), on its own line for the same reason as
    /// <see cref="ShowRunWarning"/>: its columns are in the Group by list only if the join worked, and a
    /// sample it did not match is in no group, which has to stay readable after a contrast has run.
    /// </summary>
    private void ShowMetadataStatus(System.Windows.Controls.TextBlock box, DifferentialDataset? ds)
    {
        ShowMetadataText(box, ds?.AdditionalMetadataStatus);
    }

    private void ShowMetadataText(System.Windows.Controls.TextBlock box, string? text)
    {
        box.Text = _pendingClinicalCsvPath is { } pending
            ? $"{Path.GetFileName(pending)} will be used once a PRISM run into this directory finishes: until then "
                + $"its files are incomplete, and the results loaded before are kept. {text}".TrimEnd()
            : text ?? "";
        box.Visibility = box.Text.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    private FeatureLevel DiffSelectedLevel() =>
        (DiffLevelCombo.SelectedItem as ListBoxItem)?.Content as string == "Peptide"
            ? FeatureLevel.Peptide
            : FeatureLevel.Protein;

    /// <summary>
    /// The variance prior the Prior combo is pointing at, or null for the default - chosen by level
    /// in Core (<see cref="DifferentialOptions.ResolvedPrior"/>) - which is also the answer before the
    /// combo has been populated (the first render happens during window construction).
    /// </summary>
    private VariancePrior? DiffSelectedPrior() =>
        ((DiffPriorCombo.SelectedItem as ComboBoxItem)?.Tag as string) switch
        {
            "Global" => VariancePrior.Global,
            "LimmaTrend" => VariancePrior.LimmaTrend,
            "LimmaTrendIntensityNPeptides" => VariancePrior.LimmaTrendIntensityNPeptides,
            "PeptideCount" => VariancePrior.PeptideCount,
            "IntensityTrend" => VariancePrior.IntensityTrend,
            _ => null,
        };

    /// <summary>The design the Design combo is pointing at.</summary>
    private DifferentialDesign DiffSelectedDesign() =>
        ((DiffDesignCombo.SelectedItem as ListBoxItem)?.Tag as string) switch
        {
            "Paired" => DifferentialDesign.Paired,
            "BlockedBySubject" => DifferentialDesign.BlockedBySubject,
            "LinearTrend" => DifferentialDesign.LinearTrend,
            "LinearTrendWithinSubject" => DifferentialDesign.LinearTrendWithinSubject,
            "Interaction" => DifferentialDesign.Interaction,
            _ => DifferentialDesign.Unpaired,
        };

    /// <summary>The Subject picker's "no subject" entry: an interaction's subject is optional.</summary>
    private const string SubjectNone = "(none)";

    /// <summary>The Subject column picked, or null for none (or "(none)").</summary>
    private string? DiffSubjectColumn() =>
        _diffDataset is not null && DiffPairByCombo.SelectedItem is string col
                                 && _diffDataset.MetadataColumns.Contains(col)
            ? col
            : null;

    /// <summary>
    /// The subject key per sample, aligned to the dataset's sample order, or null when no subject
    /// column is chosen.
    /// </summary>
    private string?[]? DiffSubjectLabels() =>
        DiffSubjectColumn() is { } col ? _diffDataset!.MetadataValues(col) : null;

    /// <summary>The estimator the Test combo is pointing at.</summary>
    private DifferentialTest DiffSelectedTest() =>
        ((DiffTestCombo.SelectedItem as ComboBoxItem)?.Tag as string) switch
        {
            "WelchT" => DifferentialTest.WelchT,
            "StudentT" => DifferentialTest.StudentT,
            "MannWhitney" => DifferentialTest.MannWhitney,
            "PairedT" => DifferentialTest.PairedT,
            "Wilcoxon" => DifferentialTest.Wilcoxon,
            _ => DifferentialTest.ModeratedT,
        };

    /// <summary>
    /// Keep the trend-column picker in step with the run's numeric columns.
    /// </summary>
    /// <remarks>
    /// Rewritten only when the list actually changes, because this is called from
    /// <c>UpdateDiffControls</c> - which runs on every control change - and reassigning ItemsSource
    /// clears the selection. Attaching a clinical CSV is what makes the list grow mid-session, and
    /// losing the user's pick every time they touched an unrelated combo would be worse than the
    /// comparison costs.
    /// </remarks>
    private void PopulateTrendColumns(IReadOnlyList<TrendAxisOption> axes)
    {
        // Compared on everything the option READS with and shows, not the label alone: another output
        // directory can offer the same label at a different position ("Visit (Week)" out of
        // "V1_Week 4" and out of "Week 4"), and keeping the old option read every sample as NaN while
        // the preview went on showing the previous run's values.
        static string Key(TrendAxisOption a) =>
            string.Join("|", a.Label, a.Column, a.Position, a.Distinct, a.Covered, TrendAxis.DescribePreview(a));
        if (DiffTrendOverCombo.ItemsSource is IEnumerable<TrendAxisOption> current
            && current.Select(Key).SequenceEqual(axes.Select(Key), StringComparer.Ordinal))
            return;

        // Kept by LABEL, not by reference: the options are rebuilt from the metadata each time, so
        // the equal option is a different object and holding the old one would drop the selection.
        var keep = _diffAsked?.Axis ?? (DiffTrendOverCombo.SelectedItem as TrendAxisOption)?.Label;
        using (SuppressDiff())
        {
            DiffTrendOverCombo.ItemsSource = axes;
            // Defaults only to an axis that needed no interpreting (Position 0 - the column IS a
            // number). An axis read OUT of text is a judgement with a wrong answer available:
            // "V2_Week 8" yields the visit as readily as the week, and a pane that opened on one of
            // them would have the user fitting slopes against patient numbers without ever choosing
            // to. With none to default to, the picker opens empty and the status line asks.
            DiffTrendOverCombo.SelectedItem =
                axes.FirstOrDefault(a => string.Equals(a.Label, keep, StringComparison.Ordinal))
                ?? axes.FirstOrDefault(a => a.Position == 0);
        }
    }

    /// <summary>
    /// Show what the chosen trend axis parsed, or hide the line when there is nothing to check.
    /// </summary>
    /// <remarks>
    /// Shown rather than tucked into a tooltip because it is the only guard against the axis being
    /// the wrong number. "V2_Week 8" reads as 2 or as 8 and both are legitimate columns; a slope
    /// fitted against the visit index when the week was meant is wrong in a way no other part of the
    /// output reveals.
    /// </remarks>
    private void UpdateTrendPreview()
    {
        var axis = DiffTrendOverCombo.SelectedItem as TrendAxisOption;
        var line = axis is null ? string.Empty : TrendAxis.DescribePreview(axis);
        if (!DiffSelectedDesign().UsesAxis() || line.Length == 0)
        {
            DiffTrendPreviewText.Visibility = Visibility.Collapsed;
            return;
        }

        DiffTrendPreviewText.Text = "Reading " + line;
        DiffTrendPreviewText.Visibility = Visibility.Visible;
    }

    private async void OnDiffTrendOverChanged(object sender, SelectionChangedEventArgs e)
    {
        try
        {
            if (!IsInitialized || _diffSuppress || _diffDataset is null)
                return;
            if (!DiffSelectedDesign().UsesAxis())
                return; // the column is only consulted by a trend or an interaction
            await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffTrendOverChanged), ex);
        }
    }

    /// <summary>
    /// What fitting the prior on controls does, and why it is the default.
    /// </summary>
    /// <remarks>
    /// Held here rather than in the XAML because the disabled case prefixes it with a reason, and
    /// two copies of a paragraph this long would drift.
    /// </remarks>
    private const string PriorFromControlsHelp =
        "For the deprecated toolkit intensity trend only, kept to reproduce earlier results: take its "
        + "shape - how noise changes with intensity - from the run's QC and reference replicates, as "
        + "it does by default wherever the run has them. The pools carry technical noise only, so the "
        + "shape they give is tilted: the prior is optimistic for bright features and conservative "
        + "for dim ones. How high the trend sits, and how much weight it gets, are fitted to the "
        + "contrast's own residuals either way, and the status line shows how far it was scaled. "
        + "Untick to take the shape from the contrast groups instead. The default priors - limma's "
        + "intensity trend, with peptide count at protein level - fit their curves to the residuals "
        + "themselves and need neither.";

    /// <summary>
    /// Suppress the pane's selector handlers until the returned scope is disposed.
    /// </summary>
    /// <remarks>
    /// Saves and RESTORES the previous value rather than setting false on the way out, because these
    /// nest: assigning a combo's SelectedIndex raises SelectionChanged synchronously, whose handler
    /// calls UpdateDiffControls, which suppresses around its own assignments. A plain
    /// <c>= false</c> at the end of the inner one ended the OUTER window too, so the remaining
    /// assignments in a load ran their handlers unsuppressed - each re-running a contrast against a
    /// half-initialized pane. Disposal also makes it exception-safe: a throw inside used to leave
    /// the whole pane suppressed for the rest of the session, with every selector silently inert.
    /// </remarks>
    private SuppressScope SuppressDiff() => new(this);

    private readonly struct SuppressScope : IDisposable
    {
        private readonly MainWindow _owner;
        private readonly bool _previous;

        public SuppressScope(MainWindow owner)
        {
            _owner = owner;
            _previous = owner._diffSuppress;
            owner._diffSuppress = true;
        }

        public void Dispose() => _owner._diffSuppress = _previous;
    }

    /// <summary>Whether the current design fits a slope rather than contrasting two arms.</summary>
    private bool DiffIsTrend() => DiffSelectedDesign()
        is DifferentialDesign.LinearTrend or DifferentialDesign.LinearTrendWithinSubject;

    /// <summary>Whether the current design asks whether the two arms change differently along an axis.</summary>
    private bool DiffIsInteraction() => DiffSelectedDesign() == DifferentialDesign.Interaction;

    /// <summary>
    /// The trend axis's name, or null when none is picked. The LABEL, not the bare column: on a
    /// column offering two readings it is the only form that says which one ran, and it is what a
    /// recorded command carries back to the CLI.
    /// </summary>
    private string? DiffTrendColumn() => DiffTrendAxis()?.Label;

    /// <summary>The picked trend axis, or null; its <see cref="TrendAxisOption.Column"/> is the metadata column tested.</summary>
    private TrendAxisOption? DiffTrendAxis() => DiffTrendOverCombo.SelectedItem as TrendAxisOption;

    /// <summary>
    /// The trend value per sample, read through the picked axis: NaN where the sample has no value on
    /// it. The Restrict-to picker does not appear here - it removes samples from
    /// <see cref="DiffTrendColumns"/> instead, so a deliberate subset is never counted as missing data.
    /// </summary>
    private double[]? DiffTrendValues() =>
        _diffDataset is null || DiffTrendOverCombo.SelectedItem is not TrendAxisOption axis
            || !_diffDataset.MetadataColumns.Contains(axis.Column)
            ? null
            : TrendAxis.Read(_diffDataset.MetadataValues(axis.Column), axis);

    /// <summary>
    /// The sample columns a trend runs over: every sample, less those the Restrict-to picker excludes.
    /// </summary>
    /// <remarks>
    /// The restriction leaves the COLUMN LIST rather than NaN-ing the x values, though both would fit
    /// the same samples. NaN reaches <see cref="TrendSamples.Resolve"/> as "no value in the trend
    /// column", so a deliberate subset was counted and reported as missing data - 46 left out, of
    /// which 30 were the user's own choice. Removing the column instead means the only samples that
    /// message ever counts are ones that genuinely have no value on the axis.
    /// </remarks>
    private int[] DiffTrendColumns() =>
        _diffDataset is null ? Array.Empty<int>() : QuantAnalysis.KeptColumns(DiffRestrictions(), _diffDataset);

    /// <summary>
    /// The Restrict-to choice as restrictions - empty for all samples - the one form both this pane's
    /// trend and its Quant report take, so the report fits the samples the pane shows and its recorded
    /// command carries the same <c>--restrict-to</c>.
    /// </summary>
    private IReadOnlyList<QuantRestriction> DiffRestrictions() =>
        DiffRestrictColumn() is { } col && DiffRestrictValues() is { Count: > 0 } keep
            ? new[] { new QuantRestriction(col, keep) }
            : Array.Empty<QuantRestriction>();

    /// <summary>The Restrict-to column, or null for "(all samples)".</summary>
    private string? DiffRestrictColumn() =>
        DiffRestrictColumnCombo.SelectedItem as string is { } s && s != RestrictNone ? s : null;

    /// <summary>The ticked Restrict-to values, or null when none are ticked.</summary>
    private List<string>? DiffRestrictValues() =>
        (DiffRestrictValuesCombo.ItemsSource as IEnumerable<QcGroupValue>)
            ?.Where(v => v.IsSelected).Select(v => v.Name).ToList() is { Count: > 0 } picked
            ? picked
            : null;

    /// <summary>The "no restriction" entry, first in the column picker.</summary>
    private const string RestrictNone = "(all samples)";

    /// <summary>
    /// Every axis a trend can be fitted against: each column whose values are numbers, and each
    /// readable position of a number inside a text column ("V2_Week 8" offers the visit and the week).
    /// </summary>
    /// <remarks>
    /// Built by <see cref="TrendAxis.AllFor"/>, the list the CLI's <c>--trend-over</c> is checked
    /// against, so a label offered here is one the command line accepts. An axis needs two DISTINCT
    /// values to carry a slope, so a constant column offers none.
    /// </remarks>
    private IReadOnlyList<TrendAxisOption> DiffTrendAxes() =>
        _diffDataset is null
            ? Array.Empty<TrendAxisOption>()
            : TrendAxis.AllFor(_diffDataset.MetadataColumns, c => _diffDataset.MetadataValues(c));

    private string? _diffRestrictValuesColumn; // the column the Restrict-to values were listed for

    /// <summary>
    /// Fill the Restrict-to pickers: every metadata column, and the ticked values of the chosen one.
    /// </summary>
    /// <remarks>
    /// Only under a trend, where the Group by / A / B triple is hidden - so the row does not grow,
    /// and the control appears exactly where a reader is already looking for "which samples".
    /// </remarks>
    private void UpdateRestrictControls(bool trend)
    {
        var visible = trend ? Visibility.Visible : Visibility.Collapsed;
        DiffRestrictLabel.Visibility = visible;
        DiffRestrictColumnCombo.Visibility = visible;

        if (_diffDataset is not null)
        {
            var columns = new List<string> { RestrictNone };
            columns.AddRange(_diffDataset.MetadataColumns);
            if (DiffRestrictColumnCombo.ItemsSource is not IEnumerable<string> have
                || !have.SequenceEqual(columns, StringComparer.Ordinal))
            {
                var keep = _diffAsked?.Restriction?.Column ?? DiffRestrictColumnCombo.SelectedItem as string;
                using (SuppressDiff())
                {
                    DiffRestrictColumnCombo.ItemsSource = columns;
                    DiffRestrictColumnCombo.SelectedItem =
                        keep is not null && columns.Contains(keep, StringComparer.Ordinal) ? keep : RestrictNone;
                }
            }
        }

        var col = DiffRestrictColumn();
        DiffRestrictValuesCombo.Visibility = trend && col is not null ? Visibility.Visible : Visibility.Collapsed;
        if (col is null || _diffDataset is null)
            return;

        var distinct = _diffDataset.MetadataValues(col)
            .Where(v => !string.IsNullOrEmpty(v)).Select(v => v!)
            .Distinct(StringComparer.Ordinal).OrderBy(v => v, StringComparer.Ordinal).ToList();
        if (_diffRestrictValuesColumn == col
            && DiffRestrictValuesCombo.ItemsSource is IEnumerable<QcGroupValue> existing
            && existing.Select(v => v.Name).SequenceEqual(distinct, StringComparer.Ordinal))
            return;

        // The same column with other values - a corrected metadata file, another run - keeps its ticks.
        var ticked = _diffAsked?.Restriction is { } asked && asked.Column == col ? asked.Values
            : _diffRestrictValuesColumn == col ? DiffRestrictValues() : null;
        _diffRestrictValuesColumn = col;
        using (SuppressDiff())
        {
            // Changed refreshes the closed-state text as boxes are ticked, the way the arm lists do.
            DiffRestrictValuesCombo.ItemsSource = distinct
                .Select(v => new QcGroupValue
                {
                    Name = v, IsSelected = ticked?.Contains(v) == true, Changed = UpdateDiffArmSummaries,
                })
                .ToList();
            UpdateDiffArmSummaries();
        }
    }

    private async void OnDiffRestrictColumnChanged(object sender, SelectionChangedEventArgs e)
    {
        try
        {
            if (!IsInitialized || _diffSuppress || _diffDataset is null)
                return;
            UpdateDiffControls();
            _diffNotRun = false; // a choice, also where it leaves every sample in, as no ticked value does
            await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffRestrictColumnChanged), ex);
        }
    }

    /// <summary>The multiple-testing correction the Correct combo is pointing at.</summary>
    private MultipleTesting DiffSelectedCorrection() =>
        ((DiffCorrectionCombo.SelectedItem as ComboBoxItem)?.Tag as string) switch
        {
            "BenjaminiYekutieli" => MultipleTesting.BenjaminiYekutieli,
            "Holm" => MultipleTesting.Holm,
            "Bonferroni" => MultipleTesting.Bonferroni,
            "None" => MultipleTesting.None,
            _ => MultipleTesting.BenjaminiHochberg,
        };

    /// <summary>
    /// The run's QC and reference sample columns, for fitting the variance prior on controls rather
    /// than on the contrast groups. Null when there are too few to fit anything.
    /// </summary>
    /// <remarks>Grouping and the two-sample floor are <see cref="ControlSampleTypes.PriorGroups"/>.</remarks>
    private IReadOnlyList<IReadOnlyList<int>>? DiffControlColumns()
    {
        if (_diffDataset is null || !_diffDataset.MetadataColumns.Contains("sample_type"))
            return null;

        return ControlSampleTypes.PriorGroups(_diffDataset.MetadataValues("sample_type"));
    }

    /// <summary>
    /// The hit rule the pane is currently showing: which p, what cut, and how big an effect.
    /// </summary>
    /// <remarks>
    /// Read on the UI thread and passed down, never re-read inside a Task.Run - touching a WPF
    /// control from a worker thread throws, and this pane has already shipped that bug once.
    /// </remarks>
    private SignificanceRule DiffRule() => new()
    {
        UseAdjusted = (DiffPKindCombo.SelectedItem as ListBoxItem)?.Tag as string != "Raw",
        // The floor is not 0: -log10(0) is +infinity, and the volcano draws its guide line at
        // exactly that, which leaves the plot with a non-finite axis limit and nothing on it. A cut
        // of zero admits no feature either, so nothing is lost by refusing to go below the
        // smallest p a double can carry.
        PThreshold = ComboNumber(DiffPCutCombo, fallback: 0.05, min: 1e-300, max: 1.0),
        Log2FcThreshold = ComboNumber(DiffEffectCutCombo, fallback: 1.0, min: 0.0, max: double.MaxValue),
    };

    /// <summary>
    /// The number an editable combo is showing, or <paramref name="fallback"/> when it is not a
    /// usable one.
    /// </summary>
    /// <remarks>
    /// Silently falling back rather than refusing, because this runs on every keystroke-completed
    /// edit and a half-typed "0.0" is a normal intermediate state, not an error worth a dialog. The
    /// status line always prints the rule actually applied, so a rejected entry is visible there
    /// rather than being swallowed. Out-of-range is clamped for the same reason: a p-value cut of 2
    /// is a typo, and admitting every feature is a worse answer than admitting the usual ones.
    /// </remarks>
    private static double ComboNumber(ComboBox combo, double fallback, double min, double max)
    {
        var text = (combo.SelectedItem as ComboBoxItem)?.Content as string ?? combo.Text;
        return double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out var v)
               && double.IsFinite(v)
            ? Math.Clamp(v, min, max)
            : fallback;
    }

    /// <summary>
    /// A threshold changed. Only the hit RULE moved, not the model, so nothing needs refitting -
    /// but re-running is what keeps every view agreeing, and a contrast is milliseconds once the
    /// matrix is loaded.
    /// </summary>
    private async void OnDiffThresholdChanged(object sender, EventArgs e)
    {
        try
        {
            if (_diffSuppress || _diffDataset is null)
                return;
            await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffThresholdChanged), ex);
        }
    }

    // WPF gives these three events three different delegate types, and a handler has to match its
    // own exactly - so they are thin wrappers over the one body above rather than three copies that
    // could drift.
    private void OnDiffThresholdSelected(object sender, SelectionChangedEventArgs e)
        => OnDiffThresholdChanged(sender, e);

    private void OnDiffThresholdLostFocus(object sender, System.Windows.RoutedEventArgs e)
        => OnDiffThresholdChanged(sender, e);

    /// <summary>Enter in an editable threshold box commits it, the way tabbing away does.</summary>
    private void OnDiffThresholdKeyDown(object sender, System.Windows.Input.KeyEventArgs e)
    {
        if (e.Key != System.Windows.Input.Key.Enter)
            return;
        // Moving focus raises LostFocus, which is the one handler that runs the contrast - so the
        // two routes commit through exactly the same path rather than two that can drift.
        if (sender is System.Windows.UIElement el)
            el.MoveFocus(new System.Windows.Input.TraversalRequest(
                System.Windows.Input.FocusNavigationDirection.Next));
    }

    /// <summary>
    /// What the effect on the volcano's x-axis is called, for the status line and the hit rule.
    /// </summary>
    /// <remarks>
    /// A trend does not report a fold change between arms - it reports the modeled change across
    /// the trend column's observed range - so calling it log2FC would name the wrong quantity in
    /// the one place a reader checks what a threshold meant.
    /// </remarks>
    private string DiffEffectName() => DiffIsTrend()
        ? $"log2 change across {DiffTrendColumn() ?? "the trend"}"
        : DiffIsInteraction()
            ? QuantAnalysis.InteractionEffectName(DiffTrendColumn() ?? "the axis")
            : "log2FC";

    /// <summary>The volcano's x-axis name.</summary>
    private string DiffXAxisLabel()
    {
        if (DiffIsInteraction())
        {
            // As short as the trend's own title: the long form ("difference in log2 change across
            // Days_to_Whelp (-83 to 46)") ran off both ends of the plot in the launched pane.
            var axis = DiffTrendAxis()?.Short is { Length: > 0 } s ? s : DiffTrendColumn() ?? "axis";
            return _diffTrendRange is { } span
                ? $"B - A log2 change, {axis} {span.Min:0.###} to {span.Max:0.###}"
                : $"B - A log2 change across {axis}";
        }
        if (!DiffIsTrend())
            return "log2 fold change (B / A)";
        // The SHORT name ("Week"), not the label: the label is what tells two readings of one column
        // apart in the picker, but as an axis title it ran past both ends of the plot.
        var col = (DiffTrendOverCombo.SelectedItem as TrendAxisOption)?.Short is { Length: > 0 } shortName
            ? shortName
            : DiffTrendColumn() ?? "trend";
        // The observed span is in the label, because the axis is a change ACROSS it and the number
        // is meaningless without knowing across what.
        return _diffTrendRange is { } r
            ? $"log2 change across {col} ({r.Min:0.###} to {r.Max:0.###})"
            : $"log2 change across {col}";
    }

    /// <summary>The trend column's observed span in the last run, for the axis label.</summary>
    private (double Min, double Max)? _diffTrendRange;

    /// <summary>
    /// Whether the "fit prior on controls" default has been applied to the loaded dataset yet.
    /// </summary>
    /// <remarks>
    /// A default, not a lock: it is applied once when a dataset with controls is loaded, and never
    /// re-applied, so unticking it stays unticked.
    /// </remarks>
    private bool _diffPriorSourceDefaulted;

    /// <summary>What the contrast views should run: the current selections, as Core sees them.</summary>
    private DifferentialOptions DiffOptions(IReadOnlyList<Covariate>? covariates) =>
        new()
        {
            Covariates = covariates,
            Design = DiffSelectedDesign(),
            Test = DiffSelectedTest(),
            Prior = DiffSelectedPrior(),
            Correction = DiffSelectedCorrection(),
            SubjectLabels = DiffSubjectLabels(),
            TrendColumn = DiffSelectedDesign().UsesAxis() ? DiffTrendColumn() : null,
            TimeValues = DiffIsTrend() ? DiffTrendValues() : null,
            PeptideCounts = _diffDataset?.PeptideCounts,
            PriorGroupColumns = DiffSelectedPrior() == VariancePrior.IntensityTrend
                                && DiffPriorFromControlsCheck.IsChecked == true
                ? DiffControlColumns()
                : null,
            MinPerGroup = 2,
        };

    /// <summary>
    /// Show only the controls the selected test actually uses.
    /// </summary>
    /// <remarks>
    /// The same two rules the QC pane's <c>UpdateQcControls</c> documents, for the same reasons.
    /// The variance prior is <b>hidden</b> outside the moderated t, because it means nothing there
    /// and this row is already crowded - a disabled control still invites a click. "Adjust for" is
    /// <b>grayed</b> rather than hidden, because it is a real and common setting that simply cannot
    /// be honored by a test with no design matrix; hiding it would make a ticked covariate vanish
    /// with the control, and leaving it live would imply the contrast had been adjusted when it had
    /// not.
    /// </remarks>
    private void UpdateDiffControls()
    {
        var design = DiffSelectedDesign();
        var paired = design == DifferentialDesign.Paired;
        var trend = design is DifferentialDesign.LinearTrend
            or DifferentialDesign.LinearTrendWithinSubject;
        var blocked = design == DifferentialDesign.BlockedBySubject;
        var interaction = design == DifferentialDesign.Interaction;

        // A trend design needs an axis to fit against. With none - no run loaded, or a run with no
        // numeric column - both trend entries are GRAYED, with a tooltip saying what would enable
        // them, and a selected one falls back to Unpaired (a clinical CSV was detached, say).
        // Grayed rather than collapsed: collapsed, the entries were on screen when the window opened
        // (nothing had applied this rule yet) and vanished at the first click, with nothing to say
        // they existed or how to get them back.
        // Not while data is being read: that there are no columns yet says nothing about what is coming.
        if (_diffDataset is not null || !_diffLoading)
        {
            var axes = DiffTrendAxes();
            PopulateTrendColumns(axes);
            GrayUnlessTrendable(DiffDesignTrendItem, axes.Count > 0);
            GrayUnlessTrendable(DiffDesignTrendSubjectItem, axes.Count > 0);
            GrayUnlessTrendable(DiffDesignInteractionItem, axes.Count > 0);
        }

        if (DiffDesignCombo.SelectedItem is ListBoxItem { IsEnabled: false })
        {
            using (SuppressDiff())
            {
                DiffDesignCombo.SelectedIndex = 0; // Unpaired
            }
            UpdateDiffControls();
            return;
        }

        RefreshDiffCovariateOffer();
        EnableDiffDataPickers();

        // The subject column is meaningful under a paired design, a blocked one and a within-subject
        // trend, and - optional there, "(none)" to leave it out - an interaction; nowhere else.
        var pairVisibility = design.AcceptsSubjects() ? Visibility.Visible : Visibility.Collapsed;
        DiffPairByLabel.Visibility = pairVisibility;
        DiffPairByCombo.Visibility = pairVisibility;

        // "Trend over" replaces the whole Group by / A / B triple: a trend has no arms, so leaving
        // them on screen would invite a selection that takes no part in the result.
        // An interaction keeps both: two arms AND the axis they are compared along.
        var trendVisibility = trend || interaction ? Visibility.Visible : Visibility.Collapsed;
        var armVisibility = trend ? Visibility.Collapsed : Visibility.Visible;
        DiffTrendOverLabel.Visibility = trendVisibility;
        DiffTrendOverCombo.Visibility = trendVisibility;
        DiffGroupByLabel.Visibility = armVisibility;
        DiffGroupByCombo.Visibility = armVisibility;
        DiffALabel.Visibility = armVisibility;
        DiffACombo.Visibility = armVisibility;
        DiffBLabel.Visibility = armVisibility;
        DiffBCombo.Visibility = armVisibility;
        UpdateRestrictControls(trend);
        UpdateTrendPreview();

        // The effect on a trend is a change across a range, not a fold change between arms.
        DiffEffectLabel.Text = trend ? "|log2 change| >=" : interaction ? "|change diff| >=" : "|log2FC| >=";

        // A test belongs to one design or the other. Collapsed AND disabled, because WPF's
        // arrow-key and type-ahead selection skip only disabled items, so hiding alone would leave
        // an inapplicable test one keypress away. Every two-sample test is meaningless on a trend:
        // there are no two samples to compare, only a slope.
        // The blocked design runs the moderated t alone: the other tests count every sample as
        // independent and have nowhere to put the correlation.
        // So does an interaction: a difference between two slopes has no two-sample test.
        ShowTest(DiffTestWelchItem, !paired && !trend && !blocked && !interaction);
        ShowTest(DiffTestStudentItem, !paired && !trend && !blocked && !interaction);
        ShowTest(DiffTestMannWhitneyItem, !paired && !trend && !blocked && !interaction);
        ShowTest(DiffTestPairedTItem, paired);
        ShowTest(DiffTestWilcoxonItem, paired);

        // Detection tests observed-versus-not between two GROUPS (Fisher, or McNemar when paired).
        // Its trend equivalent is a logistic regression of detection on x, which is not
        // implemented - so the view goes rather than running the wrong test under its name.
        // An interaction has two groups but asks about slopes, which an on/off rate cannot answer.
        ShowTest(DiffViewDetectionItem, !trend && !interaction);
        QuantDetectionCheck.IsEnabled = !trend && !interaction;
        // Enrichment takes its hit list from a two-arm contrast; under a trend it would run
        // TryGetGroups against the hidden arm pickers and surface Core's "call RunTrend instead"
        // message, which is written for a caller and not for a reader.
        ShowTest(DiffViewEnrichmentItem, !trend);
        if (DiffViewCombo.SelectedItem is ListBoxItem { IsEnabled: false })
        {
            using (SuppressDiff())
            {
                DiffViewCombo.SelectedIndex = 0; // Volcano
            }
        }

        UpdateEnrichDirectionVisibility();

        // Changing the design can strand the selection on a test that no longer applies. Fall back
        // to the moderated t, which is valid under both, rather than leaving an invisible selection.
        if (DiffTestCombo.SelectedItem is ComboBoxItem { IsEnabled: false })
        {
            using (SuppressDiff())
            {
                DiffTestCombo.SelectedIndex = 0;
            }
        }

        var moderated = DiffSelectedTest() == DifferentialTest.ModeratedT;
        var priorVisibility = moderated ? Visibility.Visible : Visibility.Collapsed;
        DiffPriorLabel.Visibility = priorVisibility;
        DiffPriorCombo.Visibility = priorVisibility;

        // The count-based priors need n_peptides, which only the protein matrix carries.
        var hasCounts = _diffDataset?.PeptideCounts is not null;
        ShowTest(DiffPriorPeptideCountItem, hasCounts);
        ShowTest(DiffPriorIntensityNPeptidesItem, hasCounts);
        // The default item says which prior it resolves to for the loaded matrix. Text only: no
        // selection changes, so no handler runs. Short enough for the closed combo: "Default:
        // intensity and peptide count (limma)" was cut off at "(limi" in the launched pane.
        DiffPriorDefaultItem.Content = hasCounts
            ? "Default: intensity + peptide count"
            : "Default: intensity trend (limma)";
        if (DiffPriorCombo.SelectedItem is ComboBoxItem { IsEnabled: false })
        {
            using (SuppressDiff())
            {
                DiffPriorCombo.SelectedIndex = 0; // the default, chosen by level, valid at either level
            }
        }

        // Only the deprecated intensity trend takes a shape from anywhere: limma-trend fits its curve
        // to the residuals, so a "from controls" box beside it would be ticked and do nothing. And it
        // can be fitted on controls only where the run actually has control replicates.
        var controls = DiffControlColumns();
        var scaled = DiffSelectedPrior() == VariancePrior.IntensityTrend;
        DiffPriorFromControlsCheck.Visibility = moderated && scaled
            ? Visibility.Visible
            : Visibility.Collapsed;
        DiffPriorFromControlsCheck.IsEnabled = controls is not null;
        // GRAYED, not hidden, so the box beside the deprecated prior does not appear and vanish as
        // runs change, and the tooltip says why it is off. It no longer suggests setting sample
        // types in Skyline to enable it: the pool shape is what tilts this prior, so there is
        // nothing to gain. The tooltip is rewritten rather than appended to, so the disabled case
        // leads with the reason instead of burying it under a paragraph about what the option does.
        DiffPriorFromControlsCheck.ToolTip = controls is not null
            ? PriorFromControlsHelp
            : "Unavailable: this run has no sample type with two or more replicates, so the intensity "
              + "trend takes its shape from the contrast groups."
              + Environment.NewLine + Environment.NewLine + PriorFromControlsHelp;
        if (controls is null && DiffPriorFromControlsCheck.IsChecked == true)
            using (SuppressDiff())
                DiffPriorFromControlsCheck.IsChecked = false;

        // DEFAULT ON wherever the run has controls to fit on. The controls give the trend's SHAPE
        // cleanly - noise against intensity with no biology mixed in - and they are not the samples
        // being moderated. They do NOT give its level: that, and the prior df, are fitted to the
        // contrast's residuals (Differential.WithCalibratedLevel), because pooled injections lack
        // the biology the residuals carry. Up to dotnet-v26.27.0 the controls' own level was used,
        // on the argument that a design-group prior "shrinks genuine effects toward nothing". That
        // made every between-subject test optimistic; see docs/differential-analysis.md. Matches
        // proteomics-toolkit's variance_prior_group_column from v26.8.0.
        //
        // Set once per loaded dataset, not on every control change, or unticking it would be
        // undone by the next keystroke elsewhere in the toolbar.
        if (!_diffPriorSourceDefaulted && controls is not null)
        {
            _diffPriorSourceDefaulted = true;
            using (SuppressDiff()) // a default, not the user's click, which would run a contrast
                DiffPriorFromControlsCheck.IsChecked = true;
        }

        DiffCovariatesLabel.IsEnabled = moderated;
        DiffCovariatesCombo.IsEnabled = DiffCovariateRows.IsEnabled = moderated && _diffDataset is not null;
        RefreshDiffCovariateRows();
    }

    /// <summary>
    /// What each trend design is for - the one place it is written; the Compare list's own tooltip
    /// points here rather than repeating it.
    /// </summary>
    private const string TrendHelp =
        "Fit a slope against a numeric column - a time, a dose, a numeric stage - instead of "
        + "contrasting two arms. Every sample counts as independent, so use it when each subject gives "
        + "one sample.";

    private const string TrendBySubjectHelp =
        "The same slope when the same subjects are followed across the column: each subject gets its "
        + "own level, so the slope is estimated within subject. Treating one subject's repeated samples "
        + "as independent understates the standard error.";

    private const string InteractionHelp =
        "Do the two arms change differently along a numeric column? Fits each arm's own slope and tests "
        + "their difference (the group-by-axis interaction). The effect is the difference in modeled change "
        + "across the observed range; positive means B rises faster than A. Pick the arms and the axis; a "
        + "Subject column is optional and, when picked, treats each subject's samples as correlated. Moderated "
        + "t only; Detection does not apply.";

    /// <summary>Whether a run is being read, so the trend tooltip does not call it "not loaded".</summary>
    private bool _diffLoading;

    /// <summary>A trend design entry: enabled when the run has an axis to fit against, otherwise grayed.</summary>
    /// <remarks>
    /// Its tooltip is written when it opens (<see cref="OnTrendItemToolTipOpening"/>), from the state
    /// at that moment, because the reason - no run, a run still loading, a run with no numeric
    /// column - can change between this running and the reader hovering. The XAML sets
    /// <c>ToolTipService.ShowOnDisabled</c>, without which WPF hides a disabled element's tooltip at
    /// exactly the moment it is the only explanation (see DisabledControlHelpTests). The placeholder
    /// set here is what makes WPF raise ToolTipOpening at all.
    /// </remarks>
    private static void GrayUnlessTrendable(ListBoxItem item, bool hasAxis)
    {
        item.Visibility = Visibility.Visible;
        item.IsEnabled = hasAxis;
        item.ToolTip ??= string.Empty;
    }

    private void OnTrendItemToolTipOpening(object sender, ToolTipEventArgs e)
    {
        if (sender is not ListBoxItem item)
            return;
        var help = ReferenceEquals(item, DiffDesignTrendSubjectItem) ? TrendBySubjectHelp
            : ReferenceEquals(item, DiffDesignInteractionItem) ? InteractionHelp
            : TrendHelp;
        item.ToolTip = item.IsEnabled
            ? help
            : _diffLoading
                ? "Unavailable until the run finishes loading. A trend needs a numeric column to fit a slope against."
                : _diffDataset is null
                    ? "Unavailable: no run is loaded. Set the output directory above to a finished PRISM run. "
                      + "A trend needs a numeric column to fit a slope against."
                    : "Unavailable: this run has no numeric column to fit a slope against. Attach an "
                      + "additional metadata CSV that has one (a time, a dose, a numeric stage), or annotate one in the Skyline "
                      + "document and re-export." + Environment.NewLine + Environment.NewLine + help;
    }

    /// <summary>
    /// Empty every picker that lists the run's columns or values, for when there is no run - so the
    /// previous run's Group by, arms, covariates and subject columns are not left on screen under a
    /// path they do not belong to.
    /// </summary>
    private void ClearDiffPickers()
    {
        // Kept before it is emptied, so the next run that loads - a retry, the other level, a
        // re-run - comes back with the same contrast rather than the defaults.
        RememberDiffChoices();
        _diffArmsColumn = null;
        using (SuppressDiff())
        {
            DiffGroupByCombo.ItemsSource = null;
            _diffAValues = new List<QcGroupValue>();
            _diffBValues = new List<QcGroupValue>();
            DiffACombo.ItemsSource = null;
            DiffBCombo.ItemsSource = null;
            // The covariate rows are rebuilt from these ticks by UpdateDiffArmSummaries below, so
            // emptying the list empties the rows too.
            _diffCovariateValues = new List<DiffCovariateChoice>();
            DiffCovariatesCombo.ItemsSource = null;
            DiffPairByCombo.ItemsSource = null;
            DiffRestrictColumnCombo.ItemsSource = null;
        }

        UpdateDiffArmSummaries();
    }

    private static void ShowTest(UIElement item, bool applies)
    {
        item.Visibility = applies ? Visibility.Visible : Visibility.Collapsed;
        item.IsEnabled = applies;
    }

    private void OnDiffSettingsCollapse(object sender, RoutedEventArgs e) => SetDiffSettingsVisible(false);

    private void OnDiffSettingsExpand(object sender, RoutedEventArgs e) => SetDiffSettingsVisible(true);

    /// <summary>
    /// Show or hide the settings panel. Hidden, it leaves a thin strip to bring it back, because a
    /// control that vanishes without a way home is a control nobody hides twice.
    /// </summary>
    private void SetDiffSettingsVisible(bool visible)
    {
        DiffSettingsPanel.Visibility = visible ? Visibility.Visible : Visibility.Collapsed;
        DiffSettingsExpandButton.Visibility = visible ? Visibility.Collapsed : Visibility.Visible;
    }

    private void OnDiffMethodExpanderToggled(object sender, RoutedEventArgs e) => UpdateDiffMethodSummary();

    /// <summary>
    /// The Method section in one line - "Moderated t; intensity trend from controls; BH" - shown
    /// while the section is folded away.
    /// </summary>
    /// <remarks>
    /// The method is folded by default because its defaults are the right ones and most analyses
    /// never touch it. Folding it must not HIDE it, though: a p-value means something different
    /// under a different prior or correction, so what ran has to be readable without opening
    /// anything. Refreshed from <see cref="RunCurrentViewAsync"/>, which every control change
    /// funnels through, so no change to the method can leave the line stale.
    /// </remarks>
    private void UpdateDiffMethodSummary()
    {
        if (DiffMethodExpander.IsExpanded)
        {
            DiffMethodSummary.Visibility = Visibility.Collapsed;
            return;
        }

        static string? Shown(ComboBox c) =>
            (c.SelectedItem as ComboBoxItem)?.Content as string;

        var parts = new List<string>();
        if (Shown(DiffTestCombo) is { } test)
            parts.Add(test);
        if (DiffPriorCombo.Visibility == Visibility.Visible && Shown(DiffPriorCombo) is { } prior)
        {
            var fromControls = DiffPriorFromControlsCheck.Visibility == Visibility.Visible
                && DiffPriorFromControlsCheck.IsChecked == true;
            parts.Add(prior.ToLowerInvariant() + (fromControls ? " from controls" : string.Empty));
        }

        var covariates = (DiffCovariatesCombo.ItemsSource as IEnumerable<DiffCovariateChoice>)
            ?.Where(v => v.IsSelected).Select(v => $"{v.Name} ({CovariateTyping.Token(v.Kind)})").ToList();
        if (covariates is { Count: > 0 })
            parts.Add("adjusted for " + string.Join(", ", covariates));
        if (Shown(DiffCorrectionCombo) is { } correction)
            parts.Add(correction);

        DiffMethodSummary.Text = string.Join("; ", parts);
        DiffMethodSummary.Visibility = parts.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    private DiffView DiffSelectedView() =>
        ((DiffViewCombo.SelectedItem as ListBoxItem)?.Content as string) switch
        {
            "Detection" => DiffView.Detection,
            "Enrichment" => DiffView.Enrichment,
            _ => DiffView.Volcano,
        };

    /// <summary>Load the corrected matrix + metadata for the current output directory and level.</summary>
    private async Task LoadDifferentialAsync()
    {
        var dir = OutputDirBox.Text?.Trim();
        if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir))
        {
            InvalidateDifferential();
            ClearDiffOutput();
            ShowRunWarning(DiffRunWarningText, null);
            ShowMetadataStatus(DiffMetadataText, null);
            ClearDiffPickers();
            // Applied now, not at the first click: until something ran it the Trend entries looked
            // available, and then grayed the moment anything was clicked.
            UpdateDiffControls();
            DiffStatusText.Text = "Set a PRISM output directory above to run a contrast.";
            return;
        }

        // Not while a run is writing this directory: its matrices and sample_metadata.csv are being
        // rewritten, and a read that lands part way through takes a prefix of the rows. The run
        // invalidates this pane when it finishes, so the next visit loads the finished files.
        if (_isRunning && SameRunDirectory(_incompleteRunDir, dir))
        {
            if (_diffLoaded)
                using (SuppressDiff())
                    SelectLevel(DiffLevelCombo, _diffLoadedLevel); // what the pane still shows
            DiffStatusText.Text = "A PRISM run is writing this directory. The Differential pane loads "
                + "its results once the run finishes.";
            return;
        }

        using (SuppressDiff())
        {
            if (DiffViewCombo.SelectedItem is null)
                DiffViewCombo.SelectedIndex = 0;
            if (DiffLevelCombo.SelectedItem is null)
                DiffLevelCombo.SelectedIndex = 0;
            // Index 0 is the default, chosen by level - deliberately NOT set in the XAML.
            if (DiffPriorCombo.SelectedItem is null)
                DiffPriorCombo.SelectedIndex = 0;
            if (DiffTestCombo.SelectedItem is null)
                DiffTestCombo.SelectedIndex = 0; // Moderated t
            if (DiffDesignCombo.SelectedItem is null)
                DiffDesignCombo.SelectedIndex = 0; // Unpaired
            // The hit rule's three controls. Index 0 is the conventional cut in each - adjusted p,
            // 0.05, two-fold - and none of them is preselected in the XAML, because a Selector that
            // raises SelectionChanged from EndInit runs the handler part way through
            // InitializeComponent. See XamlInitializationOrderTests.
            if (DiffPKindCombo.SelectedItem is null)
                DiffPKindCombo.SelectedIndex = 0;
            if (DiffPCutCombo.SelectedItem is null)
                DiffPCutCombo.SelectedIndex = 0;
            if (DiffEffectCutCombo.SelectedItem is null)
                DiffEffectCutCombo.SelectedIndex = 0;
            if (DiffCorrectionCombo.SelectedItem is null)
                DiffCorrectionCombo.SelectedIndex = 0; // Benjamini-Hochberg
            if (DiffEnrichDirectionCombo.SelectedItem is null)
                DiffEnrichDirectionCombo.SelectedIndex = 0; // up and down separately
            InitDiffOrganismItems();
        }

        var level = DiffSelectedLevel();
        if (_diffLoaded && _diffLoadedDir == dir && _diffLoadedLevel == level)
            return; // already current for this directory + level

        // Nor one that a run left incomplete, while results from before that run are loaded.
        if (RunDirectoryMustNotBeRead(dir))
        {
            if (_diffLoaded)
                using (SuppressDiff())
                    SelectLevel(DiffLevelCombo, _diffLoadedLevel);
            DiffStatusText.Text = ResultsKeptText;
            return;
        }

        ClearDiffOutput();
        ShowRunWarning(DiffRunWarningText, null);
        ShowMetadataStatus(DiffMetadataText, null);
        DiffStatusText.Text = DiffLoadingText;
        DiffRunAsSetButton.Visibility = Visibility.Collapsed;
        var request = ++_diffRequest;
        _diffViewRequest++; // as in DropDiffDataset: the plot of the other level must not come up over this

        DifferentialDataset ds;
        string? inferredOrganism;
        string organismSource;
        _diffLoading = true;
        try
        {
            // The organism is guessed here, off the UI thread, because the fallback reads the run's
            // FASTA headers - a large database takes a moment, and the result is cached for later.
            using (BeginDiffBusy())
                (ds, inferredOrganism, organismSource) = await Task.Run(() =>
                {
                    var loaded = DifferentialDataset.Load(dir, level);
                    var guess = Enrichment.ResolveOrganism(null, loaded.FeatureProteinNames, loaded.FastaPath,
                        out var source);
                    return (loaded, guess, source);
                });
        }
        catch (Exception ex)
        {
            if (request == _diffRequest)
            {
                _diffLoading = false;
                InvalidateDifferential();
                // No run: the previous run's columns and values must not stay on screen under the
                // new path, and with nothing to fit a trend against those entries gray now, as the
                // no-directory case does, rather than looking available.
                ClearDiffPickers();
                UpdateDiffControls();
                DiffStatusText.Text = "Load failed: " + ex.Message;
            }
            else
            {
                SayIfDiffLoadWasDropped();
            }

            return;
        }

        if (request == _diffRequest)
            _diffLoading = false;

        if (request != _diffRequest)
        {
            SayIfDiffLoadWasDropped();
            return;
        }

        _diffDataset = ds;
        // A run may have begun while this was read.
        _diffReadBeforeRun = _isRunning && SameRunDirectory(_incompleteRunDir, dir);
        ShowRunWarning(DiffRunWarningText, ds);
        _diffLoaded = true;
        _diffLoadedDir = dir;
        _diffLoadedLevel = level;
        _diffLabelById = new Dictionary<string, string>(StringComparer.Ordinal);
        // Enrichment identifiers are kept apart from the label: there is NO falling back to the feature
        // id, because a protein group id or a peptide sequence names nothing g:Profiler knows.
        for (var i = 0; i < ds.FeatureIds.Length; i++)
            _diffLabelById[ds.FeatureIds[i]] = ds.FeatureLabels[i]; // never empty: Load falls back to the id
        _diffEnrichIds = EnrichmentIdentifiers.Of(ds);
        SetDiffOrganismGuess(dir, inferredOrganism, organismSource);

        // Re-apply a previously attached clinical CSV to the freshly loaded dataset (best-effort).
        if (_clinicalCsvPath is not null)
            ds.TryAttachClinical(_clinicalCsvPath);
        ShowMetadataStatus(DiffMetadataText, ds);
        // Kept by name, then emptied: a tick for a column this data does not have would be looked up in it.
        RememberDiffChoices();
        _diffCovariateValues = new List<DiffCovariateChoice>();
        ChooseDiffDesignAndGroup(ds);
        RefreshMarkersGroupBy(ds);

        using (SuppressDiff())
        {
            DiffGroupByCombo.ItemsSource = ds.MetadataColumns;
            // The column the user last chose, wherever this run has it - the other level of the same
            // run, a re-run, or a load retried after a failure - and the default only otherwise.
            DiffGroupByCombo.SelectedItem =
                _diffMemory.GroupBy is { } kept && ds.MetadataColumns.Contains(kept)
                    ? kept
                    : DefaultContrastColumn(ds);
        }

        var priorDefaulted = _diffPriorSourceDefaulted;
        // Nothing set here may start a run: whether one follows is decided below, once all of it is in place.
        using (SuppressDiff())
        {
            PopulateDiffGroupValues();
            UpdateDiffControls();
        }

        DiffStatusText.Text =
            $"Loaded {ds.FeatureIds.Length} {level.ToString().ToLowerInvariant()} features x " +
            $"{ds.SampleIds.Length} samples. "
            + (DiffIsTrend() ? "Pick the column to fit the trend over" : "Pick the arms to contrast")
            + "; it runs as you choose.";

        // The same analysis on the new data - the other level, a corrected file - is what the user asked
        // for, so it runs at once rather than leaving its pickers over an empty plot. Another one is not.
        if (_diffAsked is not { } asked)
        {
            // Nothing asked for yet: a run with controls opens on the default contrast, once.
            if (!priorDefaulted && _diffPriorSourceDefaulted)
                await RunCurrentViewAsync();
            return;
        }

        if (CurrentDiffSetup().DifferencesFrom(asked, DiffGroupNames()) is { Count: > 0 } changes)
        {
            _diffNotRun = true;
            _diffLeftOver = CurrentDiffSetup();
            DiffStatusText.Text = $"Not run, because this data does not fit the last analysis: {string.Join("; ", changes)}. "
                + "Change the settings, or run it as they are now.";
            DiffRunAsSetButton.Visibility = Visibility.Visible;
            return;
        }

        _diffNotRun = false; // the data has all of it again
        await RunCurrentViewAsync();
    }

    // The analysis last asked for, or null; and whether the last load did not run it because the data does
    // not fit it. Until the user acts, the pickers then hold what was left of it, which nobody chose.
    private DiffSetup? _diffAsked;
    private bool _diffNotRun;
    private DiffSetup? _diffLeftOver;

    // The Group by column the user picked, as against one a load opened on.
    private string? _diffGroupPicked;

    private List<string> DiffGroupNames() => _diffAValues.Select(v => v.Name).ToList();

    /// <summary>
    /// The pickers that list what is in the data are off while there is none: a choice made in what the last
    /// data left there would be undone by the load, without a word.
    /// </summary>
    private void EnableDiffDataPickers()
    {
        if (DiffRestrictValuesCombo is null)
            return; // the window is still being built
        foreach (var picker in new[]
                 {
                     DiffGroupByCombo, DiffACombo, DiffBCombo, DiffPairByCombo, DiffTrendOverCombo,
                     DiffRestrictColumnCombo, DiffRestrictValuesCombo,
                 })
            picker.IsEnabled = _diffDataset is not null;
        if (_diffDataset is null)
            DiffCovariatesCombo.IsEnabled = DiffCovariateRows.IsEnabled = false; // else as the test allows
    }

    /// <summary>What the pickers say now, with only what the current design uses.</summary>
    private DiffSetup CurrentDiffSetup()
    {
        var design = DiffSelectedDesign();
        var (a, b) = DiffIsTrend() ? (new List<string>(), new List<string>()) : SelectedArmLevels();
        return new DiffSetup(design,
            DiffIsTrend() ? null : DiffGroupByCombo.SelectedItem as string, a, b,
            design.AcceptsSubjects() ? DiffSubjectColumn() : null,
            design.UsesAxis() ? DiffTrendColumn() : null,
            _diffCovariateValues.Where(v => v.IsSelected).Select(v => (v.Name, v.Kind)).ToList(),
            DiffIsTrend() ? DiffRestrictions().FirstOrDefault() : null);
    }

    /// <summary>Take what the pickers say as what the user asks for: an incomplete setup is no request.</summary>
    private void NoteAskedAnalysis()
    {
        var setup = CurrentDiffSetup();
        _diffAsked = setup.IsComplete ? setup : null;
        _diffNotRun = false;
        DiffRunAsSetButton.Visibility = Visibility.Collapsed;
    }

    private void ForgetAskedAnalysis()
    {
        _diffAsked = null;
        _diffNotRun = false;
        DiffRunAsSetButton.Visibility = Visibility.Collapsed;
    }

    /// <summary>
    /// Before the pickers are filled from <paramref name="ds"/>: the design and Group by to open on. What was
    /// asked for comes back wherever this data has it, also after a load between that did not.
    /// </summary>
    private void ChooseDiffDesignAndGroup(DifferentialDataset ds)
    {
        if (_diffAsked is { } asked && asked.Design != DiffSelectedDesign())
            using (SuppressDiff())
                DiffDesignCombo.SelectedItem = DiffDesignCombo.Items.OfType<ListBoxItem>()
                    .FirstOrDefault(i => i.Tag as string == asked.Design.ToString()) ?? DiffDesignCombo.SelectedItem;

        // A first file was chosen to group by. One that replaces another is a correction: keep the grouping.
        // Not a column that cannot form two groups, such as a subject ID, which is often the first.
        var fileChosen = _diffOpenOnJoined;
        var firstFile = fileChosen && !_metadataFileReplaced;
        _diffOpenOnJoined = false;
        if ((_diffAsked?.GroupBy ?? _diffGroupPicked) is { } group && ds.MetadataColumns.Contains(group)
            && (!firstFile || ds.JoinedColumns.Contains(group)))
        {
            _diffMemory.RememberGroupBy(group);
        }
        else if (fileChosen
            && (_diffMemory.GroupBy is not { } inUse || !ds.JoinedColumns.Contains(inUse))
            && FirstGroupingColumn(ds.JoinedColumns, ds.MetadataValues) is { } joined)
        {
            _diffMemory.RememberGroupBy(joined);
            if (firstFile)
                _diffGroupPicked = null;
            if (firstFile && !DiffIsTrend())
                ForgetAskedAnalysis();
        }
    }

    private const string DiffLoadingText = "Loading...";

    /// <summary>
    /// A load that finished or failed after it was no longer wanted: a newer one speaks for itself, but a
    /// change of directory drops a load without starting another, and "Loading..." must not stay up.
    /// </summary>
    private void SayIfDiffLoadWasDropped()
    {
        if (!_diffLoading && !_diffLoaded && DiffStatusText.Text == DiffLoadingText)
            DiffStatusText.Text = "The output directory changed while this was loading. Open the pane again to load it.";
    }

    /// <summary>
    /// Copy what the pickers show into <see cref="_diffMemory"/>, before anything rebuilds or empties
    /// them: the arms under the column they were built for, the Subject, and the Adjust-for ticks.
    /// </summary>
    /// <remarks>
    /// Taken at the moments state would otherwise be lost rather than on every tick, because the
    /// pickers ARE the live state between those moments - a second copy kept in step on every click
    /// would be one more thing to drift.
    /// </remarks>
    private void RememberDiffChoices()
    {
        if (_diffArmsColumn is null || _diffNotRun)
            return; // nothing on the pickers to keep, or only what was left of the choices kept already
        var (a, b) = SelectedArmLevels();
        _diffMemory.RememberArms(_diffArmsColumn, a, b);
        _diffMemory.RememberSubject(DiffSubjectColumn());
        _diffMemory.RememberCovariates(_diffCovariateValues.Select(v =>
            (v.Name, v.IsSelected, v.Overridden ? v.Kind : (CovariateKind?)null)));
    }

    /// <summary>
    /// The column the Differential and Markers panes group by when they open a run: the first
    /// non-reserved column with at least two values, one of them shared by two samples; else
    /// sample_type.
    /// </summary>
    /// <remarks>
    /// A column with no value shared by two samples - a well, a barcode, a time - cannot form an arm
    /// of two, so as a default it only opens the pane on an error. Blanks are not a shared value.
    /// </remarks>
    private static string? DefaultContrastColumn(DifferentialDataset ds) =>
        DefaultContrastColumn(ds.MetadataColumns, ds.MetadataValues);

    /// <inheritdoc cref="DefaultContrastColumn(DifferentialDataset)"/>
    internal static string? DefaultContrastColumn(IReadOnlyList<string> columns, Func<string, string?[]> valuesOf) =>
        FirstGroupingColumn(columns, valuesOf)
            ?? columns.FirstOrDefault(c => c == "sample_type")
            ?? columns.FirstOrDefault();

    /// <summary>The first column that can form two arms, one of them of two samples, or null.</summary>
    internal static string? FirstGroupingColumn(IReadOnlyList<string> columns, Func<string, string?[]> valuesOf)
    {
        foreach (var col in columns)
        {
            if (ReservedMetaColumns.Contains(col))
                continue;
            var counts = valuesOf(col)
                .Where(v => !string.IsNullOrEmpty(v))
                .GroupBy(v => v, StringComparer.Ordinal)
                .Select(g => g.Count())
                .ToList();
            if (counts.Count >= 2 && counts.Any(n => n >= 2))
                return col;
        }

        return null;
    }

    /// <summary>
    /// Build the arm, Subject and Adjust-for pickers for the selected Group-by column, putting back
    /// whatever the user last chose for it (<see cref="DiffContrastMemory"/>).
    /// </summary>
    private void PopulateDiffGroupValues()
    {
        if (_diffDataset is null || DiffGroupByCombo.SelectedItem is not string col)
            return;

        // What the pickers hold now belongs to the column they were built for; keep it before they
        // are rebuilt, so coming back to that column brings its arms back.
        RememberDiffChoices();
        // Rebuilt below. Until then a tick for a column this dataset does not have - from another run, or
        // the metadata file before this one - would be looked up in it, and throw.
        _diffCovariateValues = new List<DiffCovariateChoice>();

        // The column on screen is the remembered one even when nobody chose it: a load that opened on
        // the default and only had its arms changed must reopen on the same column, not on whatever a
        // later run's metadata makes the default. Not over a remembered column this matrix lacks,
        // though - another run without it falls back to its own default, and coming back here should
        // still find the column the user picked.
        if (_diffMemory.GroupBy is not { } remembered || _diffDataset.MetadataColumns.Contains(remembered))
            _diffMemory.RememberGroupBy(col);

        var values = _diffDataset.MetadataValues(col)
            .Where(v => !string.IsNullOrEmpty(v))
            .Select(v => v!)
            .Distinct()
            .OrderBy(v => v, StringComparer.Ordinal)
            .ToList();

        // The arms last ticked under this column; else the first two values, which is what the
        // single pickers did - anything more is an explicit choice by the user.
        var restored = _diffMemory.TryGetArms(col, values, out var keptA, out var keptB);
        _diffAValues = values
            .Select((v, i) => new QcGroupValue
            {
                Name = v, IsSelected = restored ? keptA.Contains(v) : i == 0, Changed = UpdateDiffArmSummaries,
            })
            .ToList();
        _diffBValues = values
            .Select((v, i) => new QcGroupValue
            {
                Name = v, IsSelected = restored ? keptB.Contains(v) : i == 1, Changed = UpdateDiffArmSummaries,
            })
            .ToList();
        _diffArmsColumn = col;

        DiffACombo.ItemsSource = _diffAValues;
        DiffBCombo.ItemsSource = _diffBValues;
        UpdateDiffArmSummaries();

        // Any metadata column can identify a subject except the one being contrasted - pairing by
        // the contrast column itself would put every subject in one arm.
        // "(none)" first, so a Subject picked for an interaction - where it is optional - can be taken
        // back; under the designs that need one it reads as not picked yet.
        var pairCandidates = _diffDataset.MetadataColumns
            .Where(m => !string.Equals(m, col, StringComparison.Ordinal))
            .Prepend(SubjectNone)
            .ToList();
        // From memory too, not only the picker: a failed load empties the picker, and the retry
        // should not quietly lose the Subject a paired design needs.
        var keepPair = _diffAsked is { } asked && asked.Design.AcceptsSubjects()
            ? asked.Subject ?? SubjectNone
            : DiffPairByCombo.SelectedItem as string ?? _diffMemory.Subject;
        using (SuppressDiff())
        {
            DiffPairByCombo.ItemsSource = pairCandidates;
            DiffPairByCombo.SelectedItem = keepPair is not null && pairCandidates.Contains(keepPair)
                ? keepPair
                : null;
        }

        PopulateDiffCovariates(col);
    }

    /// <summary>
    /// The closed-state text of the two arm pickers, and of the covariates picker beside them.
    /// </summary>
    /// <remarks>
    /// A tick-list ComboBox has no SelectedItem, so WPF has nothing to display when it is closed and
    /// the text stays at whatever the XAML set. Every other tick list in this window writes its own
    /// summary; the covariates one did not, so it read "(none)" however many covariates were ticked -
    /// fixed here rather than left as the odd one out.
    /// </remarks>
    private void UpdateDiffArmSummaries()
    {
        DiffACombo.Text = SummarizeArm(_diffAValues);
        DiffBCombo.Text = SummarizeArm(_diffBValues);
        // The rows below the picker carry the names and types, so the closed picker only counts.
        var ticked = _diffCovariateValues.Count(v => v.IsSelected);
        DiffCovariatesCombo.Text = ticked == 0 ? "(none - tick columns to add)" : $"{ticked} column{(ticked == 1 ? "" : "s")} - see below";
        // The Restrict-to values are a tick list too, and were added without this - so a ticked study
        // closed to a blank box, reading as though nothing had been chosen.
        DiffRestrictValuesCombo.Text = DiffRestrictValues() is { Count: > 0 } kept
            ? string.Join(", ", kept)
            : "(tick values to keep)";
        RefreshDiffCovariateRows();
    }

    /// <summary>
    /// " + " rather than ", ": the values are POOLED into one arm, and a comma reads like a list of
    /// separate things to compare.
    /// </summary>
    private static string SummarizeArm(IReadOnlyList<QcGroupValue> values)
    {
        var on = values.Where(v => v.IsSelected).Select(v => v.Name).ToList();
        return on.Count == 0 ? "(pick one or more)" : string.Join(" + ", on);
    }

    /// <summary>Offer the covariates again if the design has gained or lost its Group by since.</summary>
    private void RefreshDiffCovariateOffer()
    {
        if (_diffCovariatesForTrend == DiffIsTrend() || _diffDataset is null || _diffArmsColumn is not { } col)
            return;
        RememberDiffChoices();
        PopulateDiffCovariates(col);
    }

    private bool _diffCovariatesForTrend; // what the list was built for

    private void PopulateDiffCovariates(string groupByColumn)
    {
        if (_diffDataset is null)
            return;

        // Any metadata column can be a covariate except the sample id itself and the contrast column, which
        // a trend does not have: its Group by is hidden, and may be one the user adjusts for.
        var contrast = DiffIsTrend() ? null : groupByColumn;
        _diffCovariatesForTrend = DiffIsTrend();
        _diffCovariateValues = _diffDataset.MetadataColumns
            .Where(c => c != contrast && c != "sample")
            .Select(c =>
            {
                var inferred = CovariateTyping.Infer(c, _diffDataset.MetadataValues(c));
                // The tick and type the user last gave this column, so a new Group by, a level switch
                // or a reload does not silently drop an adjustment. A switched type comes back only
                // where the column can still take it (a column of numbers).
                var ticked = _diffMemory.TryGetCovariate(c, out var switched);
                // Kind and tick before the callbacks, so setting them raises nothing.
                return new DiffCovariateChoice
                {
                    Name = c, Inferred = inferred,
                    Kind = switched is { } k && inferred.AllNumeric ? k : inferred.Kind,
                    IsSelected = ticked,
                    Changed = OnDiffCovariateChoiceChanged, KindChanged = OnDiffCovariateKindChanged,
                };
            })
            .ToList();
        DiffCovariatesCombo.ItemsSource = _diffCovariateValues;
        DiffCovariateRows.ItemsSource = _diffCovariateRows;
        // The closed picker's text and the method line, not just the rows: ticks restored from memory
        // were set in the initializer, which raises no Changed callback, so the picker went on reading
        // "(none - tick columns to add)" over covariates that were in the model.
        UpdateDiffArmSummaries(); // also rebuilds the covariate rows
        UpdateDiffMethodSummary();
    }

    /// <summary>Ticked covariates, with values aligned to <paramref name="targetSampleIds"/>, or null if none.</summary>
    /// <summary>
    /// Drop the term being tested from a covariate list, whichever term that is.
    /// </summary>
    /// <remarks>
    /// The covariate picker excludes the Group-by column, but a trend is tested on the Trend-over
    /// column instead - and adjusting a slope for the very column it is a slope in gives the design
    /// [1, x, x], which is exactly singular. Dropped here rather than filtered out of the picker so
    /// that switching design back to a two-arm contrast does not silently lose a tick the user made.
    /// </remarks>
    private IReadOnlyList<Covariate>? WithoutTestedTerm(IReadOnlyList<Covariate>? covariates)
    {
        // The axis's COLUMN, not its label: a covariate is a metadata column, and the label of a
        // reading ("Longitudinal Draw Description (Week)") names none, so comparing with it kept the
        // column's own categories in the design - collinear with the very timepoints tested.
        if (covariates is null || !DiffSelectedDesign().UsesAxis() || DiffTrendAxis() is not { } axis)
            return covariates;

        var kept = covariates
            .Where(c => !string.Equals(c.Name, axis.Column, StringComparison.Ordinal))
            .ToList();
        return kept.Count == covariates.Count ? covariates : kept;
    }

    private IReadOnlyList<Covariate>? SelectedCovariatesFor(IReadOnlyList<string> targetSampleIds) =>
        _diffDataset is null
            ? null
            : DetectionAnalysis.CovariatesFor(_diffDataset, SelectedCovariateNames(), targetSampleIds,
                SwitchedCovariateKinds());

    /// <summary>
    /// The ticked covariates whose type was switched from the inferred one. Only those: a type that
    /// was left alone is inferred again in Core, so the result records it as inferred, with the reason.
    /// </summary>
    private Dictionary<string, CovariateKind> SwitchedCovariateKinds() =>
        _diffCovariateValues.Where(v => v.IsSelected && v.Overridden).ToDictionary(v => v.Name, v => v.Kind);

    /// <summary>A tick or a type switch: refresh the closed-state text and the method line.</summary>
    private void OnDiffCovariateChoiceChanged()
    {
        UpdateDiffArmSummaries();
        UpdateDiffMethodSummary();
    }

    /// <summary>The metadata columns ticked in Adjust for.</summary>
    private List<string> SelectedCovariateNames() =>
        _diffCovariateValues.Where(v => v.IsSelected).Select(v => v.Name).ToList();

    private async void OnDiffLevelChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_diffSuppress || !IsInitialized)
            return;
        try
        {
            await LoadDifferentialAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffLevelChanged), ex);
        }
    }

    /// <summary>
    /// A new grouping column: rebuild the arm pickers for it, then run, like every other selector.
    /// </summary>
    /// <remarks>
    /// PopulateDiffGroupValues reseeds both arms with the new column's first two levels and rewrites
    /// the closed-state text of both pickers. Without the run, the toolbar then reads "Control vs
    /// Disease" over a volcano and a status line still describing the PREVIOUS column's contrast -
    /// the one state this pane promises cannot happen, since the load line says "it runs as you
    /// choose" and the Run button is only a manual refresh.
    /// </remarks>
    private async void OnDiffGroupByChanged(object sender, SelectionChangedEventArgs e)
    {
        try
        {
            if (!IsInitialized || _diffSuppress || _diffDataset is null)
                return;
            _diffGroupPicked = DiffGroupByCombo.SelectedItem as string;
            _diffMemory.RememberGroupBy(_diffGroupPicked);
            PopulateDiffGroupValues();
            // A trend ignores the arms entirely, so changing the grouping column cannot move it.
            if (DiffIsTrend())
                return;
            await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffGroupByChanged), ex);
        }
    }

    /// <summary>
    /// Choose an external clinical metadata CSV (a top-level input, beside the metadata report). The
    /// path is remembered and applied whenever a differential dataset is loaded; if one is already
    /// loaded, it is joined immediately and the Differential pane's selectors refresh.
    /// </summary>
    private async void OnBrowseClinical(object sender, RoutedEventArgs e)
    {
        var dlg = new Microsoft.Win32.OpenFileDialog
        {
            Title = "Choose additional metadata CSV",
            Filter = "CSV files (*.csv)|*.csv|All files (*.*)|*.*",
            CheckFileExists = true,
        };
        if (dlg.ShowDialog(this) != true)
            return;

        try
        {
            await UseMetadataFileAsync(dlg.FileName);
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnBrowseClinical), ex);
        }
    }

    /// <summary>Make <paramref name="path"/> the additional metadata file, in place of any chosen before.</summary>
    private async Task UseMetadataFileAsync(string path)
    {
        ClinicalCsvBox.Text = path;
        _pendingClinicalCsvPath = path;
        if (RunDirectoryMustNotBeRead(OutputDirBox.Text))
        {
            ShowMetadataText(QcMetadataText, null);
            ShowMetadataText(DiffMetadataText, null);
            ShowMetadataText(MarkersMetadataText, null);
            return;
        }

        TakePendingMetadataFile();
        await ReloadForMetadataFileAsync();
    }

    /// <summary>
    /// Whether <paramref name="dir"/> must not be read, by any pane, nor what was read from it dropped: a run
    /// is writing it, or one stopped part way and left what was loaded before it as the only good copy.
    /// Half-written files must not come up beside those, or be served to another pane in their place.
    /// </summary>
    private bool RunDirectoryMustNotBeRead(string? dir) =>
        SameRunDirectory(_incompleteRunDir, dir)
        && (_isRunning || _diffReadBeforeRun || _markersReadBeforeRun);

    private const string ResultsKeptText =
        "The last PRISM run into this directory did not finish, so its files are incomplete. The results loaded "
        + "before that run are kept. To load others, run PRISM again, or enter the directory again to read it as it is.";

    /// <summary>Make the file chosen last the one in use. The caller drops what was read with the other.</summary>
    private void TakePendingMetadataFile()
    {
        if (_pendingClinicalCsvPath is not { } path)
            return;
        _pendingClinicalCsvPath = null;
        _metadataFileReplaced = _clinicalCsvPath is not null;
        _clinicalCsvPath = path;
        _diffOpenOnJoined = true;
    }

    /// <summary>
    /// When a run ends without finishing, or does not start: use the file chosen meanwhile, if nothing
    /// loaded has to be kept from the incomplete directory. A run that finishes takes it itself.
    /// </summary>
    private async Task UsePendingMetadataFileAsync()
    {
        try
        {
            if (_pendingClinicalCsvPath is null || RunDirectoryMustNotBeRead(OutputDirBox.Text))
                return;
            TakePendingMetadataFile();
            await ReloadForMetadataFileAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(UsePendingMetadataFileAsync), ex);
        }
    }

    /// <summary>
    /// Drop everything read with the previous metadata file, and load the pane on screen again; the others
    /// load on their next visit.
    /// </summary>
    /// <remarks>
    /// Joining to the data already loaded instead would leave the previous file's columns on offer and its
    /// contrast on screen under the new pickers. Only the panes that use the file are loaded: Spectrum
    /// density reads merged_data through DuckDB, and starting that again while it is still being read is two
    /// readers on two threads, which crashes the process (CLAUDE.md, the DuckDB.NET caution).
    /// </remarks>
    private async Task ReloadForMetadataFileAsync()
    {
        RememberDiffChoices();
        DropDiffDataset();
        InvalidateMarkers();

        var pane = VizNavigation.Current(
            ReferenceEquals(MainTabs.SelectedItem, VisualizationTab), VizNav.SelectedIndex);
        if (pane == VizPane.Qc)
            await EnsureQcLoadedAsync();
        else if (pane == VizPane.Differential)
            await LoadDifferentialAsync();
        else if (pane == VizPane.Markers)
            await LoadMarkersAsync();
    }

    private async void OnDiffViewChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!IsInitialized)
            return;
        UpdateEnrichDirectionVisibility(); // outside the guards: the switch follows the view even mid-load
        if (_diffSuppress || _diffDataset is null)
            return;
        try
        {
            await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffViewChanged), ex);
        }
    }


    private async Task RunCurrentViewAsync()
    {
        UpdateDiffMethodSummary();
        if (_diffDataset is null)
        {
            DiffStatusText.Text = "Load a run first (point the output directory at a finished PRISM run).";
            return;
        }

        // What is left of an analysis that was not run runs when the user changes it or clicks Run as set, not
        // because focus left a box or a list was closed.
        if (_diffNotRun && _diffLeftOver is { } left && CurrentDiffSetup().DifferencesFrom(left, DiffGroupNames()).Count == 0)
            return;
        NoteAskedAnalysis();

        // Anything already in flight is now stale, whatever order it finishes in.
        var request = ++_diffViewRequest;
        using var busy = BeginDiffBusy();
        switch (DiffSelectedView())
        {
            case DiffView.Detection:
                await RunDetectionAsync(request);
                break;
            case DiffView.Enrichment:
                await RunEnrichmentAsync(request);
                break;
            default:
                await RunVolcanoAsync(request);
                break;
        }
    }

    // ---------------------------------------------------------------- busy indicator

    /// <summary>How long work runs before the bar beside the status line appears.</summary>
    private static readonly TimeSpan DiffBusyDelay = TimeSpan.FromSeconds(1);

    private DelayedBusyIndicator? _diffBusy;

    /// <summary>
    /// Mark Differential-pane work as running until the returned scope is disposed: the progress bar
    /// shows once work has run past <see cref="DiffBusyDelay"/> and hides when nothing is left
    /// running (<see cref="DelayedBusyIndicator"/>). Indeterminate: neither the loader nor the tests
    /// report how far along they are, and a bar that invents a fraction is worse than one that only
    /// says "working".
    /// </summary>
    private IDisposable BeginDiffBusy() =>
        (_diffBusy ??= new DelayedBusyIndicator(
            visible => DiffProgress.Visibility = visible ? Visibility.Visible : Visibility.Collapsed,
            AfterDelay)).Begin();

    /// <summary>Run <paramref name="action"/> once after <see cref="DiffBusyDelay"/> on the UI thread.</summary>
    private static IDisposable AfterDelay(Action action)
    {
        var timer = new System.Windows.Threading.DispatcherTimer { Interval = DiffBusyDelay };
        timer.Tick += (_, _) =>
        {
            timer.Stop();
            action();
        };
        timer.Start();
        return new TimerCancel(timer);
    }

    private sealed class TimerCancel(System.Windows.Threading.DispatcherTimer timer) : IDisposable
    {
        public void Dispose() => timer.Stop();
    }

    /// <summary>Whether this run is still the current one. False means drop everything and paint nothing.</summary>
    private bool StillCurrent(int request) => request == _diffViewRequest;

    /// <summary>The levels ticked for each arm - what <see cref="TryGetGroups"/> resolves into columns.</summary>
    private (List<string> A, List<string> B) SelectedArmLevels() => (
        _diffAValues.Where(v => v.IsSelected).Select(v => v.Name).ToList(),
        _diffBValues.Where(v => v.IsSelected).Select(v => v.Name).ToList());

    private bool TryGetGroups(out string col, out List<int> groupA, out List<int> groupB,
        out string aVal, out string bVal)
    {
        col = string.Empty;
        aVal = string.Empty;
        bVal = string.Empty;
        groupA = new List<int>();
        groupB = new List<int>();
        if (_diffDataset is null || DiffGroupByCombo.SelectedItem is not string c)
            return false;

        var (aSet, bSet) = SelectedArmLevels();
        var arms = ContrastArms.Resolve(_diffDataset.MetadataValues(c), aSet, bSet);
        if (!arms.Ok)
            return false;

        col = c;
        aVal = ContrastArms.Describe(aSet);
        bVal = ContrastArms.Describe(bSet);
        groupA = arms.A.ToList();
        groupB = arms.B.ToList();
        return true;
    }

    /// <summary>
    /// The sample columns the contrast actually ran over, which under a paired design is the matched
    /// subset rather than everything ticked.
    /// </summary>
    /// <remarks>
    /// The per-feature boxplot reads these. Showing the picked columns there would draw subjects that
    /// took no part in the contrast, and contradict the status line, which reports the arms the test
    /// used. Resolving the pairs twice - here and in Core - is cheap and keeps the two honest; the
    /// alternative is Core returning its column sets, which widens its result type for a display
    /// concern.
    /// </remarks>
    private (List<int> A, List<int> B) ContrastColumns(List<int> pickedA, List<int> pickedB) =>
        PairedSamples.ColumnsUsed(DiffSelectedDesign(), DiffSubjectLabels(), pickedA, pickedB);

    /// <summary>
    /// The Volcano under a trend design: a slope against a numeric column, plotted as the modeled
    /// change across that column's observed range.
    /// </summary>
    /// <remarks>
    /// Its own method rather than a branch threaded through the two-arm one, because almost nothing
    /// is shared past the inputs - there are no arms to resolve, no arm names to print, and the
    /// per-feature view is a scatter rather than two boxes. What IS shared is everything after the
    /// result: the same rule, the same renderer, the same grid.
    /// </remarks>
    private async Task RunTrendVolcanoAsync(int request)
    {
        if (_diffDataset is null)
            return;
        if (DiffTrendColumn() is not { } trendColumn || DiffTrendValues() is not { } xValues)
        {
            // Named rather than "pick a numeric column": with an interpreted axis available the
            // picker deliberately opens empty, and a reader needs to know that is a choice waiting
            // on them rather than a run with nothing to offer.
            DiffStatusText.Text = DiffTrendOverCombo.HasItems
                ? "Pick what to fit the trend against. A column whose values embed a number is "
                  + "offered once per number it holds - check the line underneath says the one you mean."
                : "This run has no column a trend can be fitted against.";
            ClearDiffOutput();
            return;
        }

        // Each early return below clears the plot. Left up, the previous run's volcano - another design,
        // another axis label - sat under a status line saying nothing had run, and read as this result.
        //
        // An empty Subject picker under a within-subject trend is a choice not yet made, not a failure:
        // asked for here rather than letting the run start and come back as "Cannot run this trend".
        if (DiffSelectedDesign() == DifferentialDesign.LinearTrendWithinSubject
            && DiffSubjectColumn() is null)
        {
            DiffStatusText.Text = "Pick the Subject column - the one that identifies each person or "
                + "donor - so the slope is estimated within each subject.";
            ClearDiffOutput();
            return;
        }

        var dataset = _diffDataset;
        var covariates = WithoutTestedTerm(SelectedCovariatesFor(dataset.SampleIds));
        var options = DiffOptions(covariates);
        var rule = DiffRule();
        var columns = DiffTrendColumns();
        var restricted = dataset.SampleIds.Length - columns.Length;
        if (columns.Length == 0)
        {
            DiffStatusText.Text = "Restrict to: no sample matches the ticked values.";
            ClearDiffOutput();
            return;
        }

        DifferentialResult res;
        try
        {
            res = await Task.Run(() =>
                Differential.RunTrend(dataset.ExprLog2, dataset.FeatureIds, columns, xValues, options));
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException)
        {
            if (StillCurrent(request))
            {
                DiffStatusText.Text = "Cannot run this trend: " + ex.Message;
                ClearDiffOutput();
            }

            return;
        }

        if (!StillCurrent(request))
            return;

        // The span the effect is measured across, for the axis label - over the samples the fit
        // USED. This read every finite x in the column while its comment said otherwise, so with a
        // restriction a Verapamil-only fit was labeled "-2 to 12", -2 being a Liraglutide timepoint:
        // a range the model never saw, on the axis whose numbers are a change across it.
        var used = columns.Select(c => xValues[c]).Where(double.IsFinite).ToList();
        _diffTrendRange = used.Count > 0 ? (used.Min(), used.Max()) : null;

        // A trend has no arms, so the per-feature view has no two groups to box. The scatter reads
        // the trend column instead; these are what it plots against.
        _volcanoGroupA = columns.ToList();
        _volcanoGroupB = new List<int>();
        _volcanoAName = trendColumn;
        _volcanoBName = string.Empty;
        _volcanoTrendX = xValues;
        _volcanoInteraction = false;

        RenderVolcano(res, rule);
        DiffGrid.ItemsSource = res.Rows.Select(r => new VolcanoRow(
            _diffLabelById.GetValueOrDefault(r.FeatureId, r.FeatureId), r.LogFc, r.PValue, r.AdjPValue,
            r.FeatureId))
            .ToList();

        var nSig = res.Rows.Count(rule.IsSignificant);
        var adj = res.CovariatesAdjusted.Count > 0
            ? $"; adjusted for {string.Join(", ", res.CovariatesAdjusted)}"
            : string.Empty;
        var note = res.Messages.Count > 0 ? " " + string.Join(" ", res.Messages) : string.Empty;
        // A restriction removes samples from the column list (DiffTrendColumns), so TrendSamples never
        // counts them as having no value on the axis; how many it removed is said here, separately
        // and FIRST, so a deliberate subset never reads as missing data.
        if (restricted > 0 && DiffRestrictColumn() is { } restrictCol)
            note = $" Restricted to {restrictCol}: {restricted} sample(s) outside the"
                + " ticked values were left out." + note;
        // Samples AND subjects, because under a within-subject design the second is what the test
        // has to work with and the first alone would overstate it.
        var n = res.NSubjects > 0
            ? $"n={res.NA} samples in {res.NSubjects} subjects"
            : $"n={res.NA} samples";
        DiffStatusText.Text =
            $"{options.Describe(res.VariancePrior)}: {n}, {trendColumn} {FormatRange(_diffTrendRange)} - "
            + $"{res.NFeaturesTested} tested, {nSig} significant ({rule.Describe(DiffEffectName())})"
            + $"{adj}.{PriorFitNote(res)}{note} "
            + "Click a point (or a row) for its trajectory; it also selects in Skyline. Hover for the gene.";
    }

    /// <summary>
    /// How the intensity-trend prior was fitted - the trend's source and how far it was scaled to the
    /// residuals - led by a space for appending to a status line, or empty for any other prior.
    /// </summary>
    /// <remarks>
    /// The source sets only the trend's shape; the factor is how far its own level was from the noise
    /// the contrast is tested against, and the same words the CLI and the CSV header print.
    /// </remarks>
    private static string PriorFitNote(DifferentialResult res)
        => res.DescribePriorFit() is { } fit
            ? $" {char.ToUpperInvariant(fit[0])}{fit[1..]}."
            : string.Empty;

    private static string FormatRange((double Min, double Max)? range) =>
        range is { } r
            ? $"{r.Min.ToString("0.###", CultureInfo.InvariantCulture)} to "
              + r.Max.ToString("0.###", CultureInfo.InvariantCulture)
            : "(no range)";

    /// <summary>
    /// The trend column's value per sample from the last trend run, or null when the current view
    /// is a two-arm contrast. The per-feature window plots against it.
    /// </summary>
    private double[]? _volcanoTrendX;

    /// <summary>
    /// Whether the last volcano was an interaction: the per-feature window then plots each arm
    /// against <see cref="_volcanoTrendX"/>, with its own line, rather than one trajectory.
    /// </summary>
    private bool _volcanoInteraction;

    /// <summary>
    /// The Volcano under the interaction design: do arms A and B change differently along the
    /// Trend-over axis? Core's <see cref="Differential.RunInteraction"/>, the same call the quant
    /// report and <c>prism differential --design interaction</c> make.
    /// </summary>
    private async Task RunInteractionVolcanoAsync(int request)
    {
        if (!TryGetGroups(out _, out var a, out var b, out var aVal, out var bVal))
        {
            DiffStatusText.Text = "Pick a group-by column, then tick at least one value for each "
                + "arm. A value cannot be in both.";
            ClearDiffOutput();
            return;
        }

        if (DiffTrendColumn() is not { } axis || DiffTrendValues() is not { } xValues)
        {
            DiffStatusText.Text = "Pick what to compare the two arms' change along (Trend over).";
            ClearDiffOutput();
            return;
        }

        var dataset = _diffDataset!;
        var options = DiffOptions(WithoutTestedTerm(SelectedCovariatesFor(dataset.SampleIds)));
        var rule = DiffRule();
        DifferentialResult res;
        try
        {
            res = await Task.Run(() =>
                Differential.RunInteraction(dataset.ExprLog2, dataset.FeatureIds, a, b, xValues, options));
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException)
        {
            if (StillCurrent(request))
            {
                DiffStatusText.Text = "Cannot run this interaction: " + ex.Message;
                ClearDiffOutput();
            }

            return;
        }

        if (!StillCurrent(request))
            return;

        // The samples the fit used: each arm's, less those with no value on the axis (and, blocked,
        // no subject) - the same resolution Core made.
        var used = InteractionSamples.Resolve(a, b, xValues, DiffSubjectLabels());
        _volcanoGroupA = used.A.ToList();
        _volcanoGroupB = used.B.ToList();
        _volcanoAName = aVal;
        _volcanoBName = bVal;
        _volcanoTrendX = xValues;
        _volcanoInteraction = true;
        _diffTrendRange = res.Interaction is { } range ? (range.Min, range.Max) : null;

        RenderVolcano(res, rule);
        DiffGrid.ItemsSource = res.Rows.Select(r => new VolcanoRow(
            _diffLabelById.GetValueOrDefault(r.FeatureId, r.FeatureId), r.LogFc, r.PValue, r.AdjPValue,
            r.FeatureId))
            .ToList();

        var nSig = res.Rows.Count(rule.IsSignificant);
        var adj = res.CovariatesAdjusted.Count > 0
            ? $"; adjusted for {string.Join(", ", res.CovariatesAdjusted)}"
            : string.Empty;
        var note = res.Messages.Count > 0 ? " " + string.Join(" ", res.Messages) : string.Empty;
        var blocking = res.DescribeBlocking() is { } blocked ? $" Blocked by subject: {blocked}." : string.Empty;
        var sign = res.Interaction is { } ax
            ? $" {ax.DescribeRange()}; {ax.SignConvention(aVal, bVal)}."
            : string.Empty;
        DiffStatusText.Text =
            $"{options.Describe(res.VariancePrior)}: {aVal} (n={res.NA}) vs {bVal} (n={res.NB}) along {axis} - "
            + $"{res.NFeaturesTested} tested, {nSig} significant ({rule.Describe(DiffEffectName())})"
            + $"{adj}.{sign}{PriorFitNote(res)}{blocking}{note} "
            + "Click a point (or a row) for both arms against the axis; it also selects in Skyline.";
    }

    private async Task RunVolcanoAsync(int request)
    {
        if (DiffIsTrend())
        {
            await RunTrendVolcanoAsync(request);
            return;
        }

        if (DiffIsInteraction())
        {
            await RunInteractionVolcanoAsync(request);
            return;
        }

        if (!TryGetGroups(out _, out var a, out var b, out var aVal, out var bVal))
        {
            DiffStatusText.Text = "Pick a group-by column, then tick at least one value for each "
                + "arm. A value cannot be in both.";
            ClearDiffOutput();
            return;
        }

        var dataset = _diffDataset!;
        var covariates = WithoutTestedTerm(SelectedCovariatesFor(dataset.SampleIds));
        var options = DiffOptions(covariates);
        // Read BEFORE the worker starts. Reading it after the await would also work today, but the
        // pane has already shipped one cross-thread control read from inside a Task.Run lambda, and
        // a local captured up here cannot become one.
        var rule = DiffRule();
        DifferentialResult res;
        try
        {
            res = await Task.Run(() =>
                Differential.Run(dataset.ExprLog2, dataset.FeatureIds, a, b, options));
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException)
        {
            if (StillCurrent(request))
            {
                DiffStatusText.Text = "Cannot run this contrast: " + ex.Message;
                ClearDiffOutput();
            }

            return;
        }

        if (!StillCurrent(request))
            return;

        (_volcanoGroupA, _volcanoGroupB) = ContrastColumns(a, b);
        _volcanoAName = aVal;
        _volcanoBName = bVal;
        // Cleared, not merely unset: left over from a previous trend run it would send the next
        // per-feature click to the trajectory view against a column this contrast never used.
        _volcanoTrendX = null;
        _volcanoInteraction = false;
        _diffTrendRange = null;
        RenderVolcano(res, rule);
        DiffGrid.ItemsSource = res.Rows.Select(r => new VolcanoRow(
            _diffLabelById.GetValueOrDefault(r.FeatureId, r.FeatureId), r.LogFc, r.PValue, r.AdjPValue,
            r.FeatureId))
            .ToList();

        var nSig = res.Rows.Count(rule.IsSignificant);
        var adj = res.CovariatesAdjusted.Count > 0 ? $"; adjusted for {string.Join(", ", res.CovariatesAdjusted)}" : string.Empty;
        // Name the method. With a menu this size the status line is the only record of what
        // produced a hit list, and any message Core raised (an unhonored covariate, a prior that
        // could not be fitted) belongs beside it rather than nowhere.
        var note = res.Messages.Count > 0 ? " " + string.Join(" ", res.Messages) : string.Empty;
        // res.NA/NB, not a.Count/b.Count: a paired design drops unmatched subjects, so the arms the
        // test actually used can be smaller than the arms that were picked. Reporting the picked
        // sizes would credit the result with samples that took no part in it.
        // Under a blocked design the subjects are what a between-subject contrast has to work with,
        // so they are counted beside the samples, with the correlation the fit used.
        var arms = res.IsBlocked
            ? $"{aVal} (n={res.NA}, {res.SubjectsA} subjects) vs {bVal} (n={res.NB}, {res.SubjectsB} subjects)"
            : $"{aVal} (n={res.NA}) vs {bVal} (n={res.NB})";
        var blocking = res.DescribeBlocking() is { } b2 ? $" Blocked by subject: {b2}." : string.Empty;
        DiffStatusText.Text =
            $"{options.Describe(res.VariancePrior)}: {arms} - "
            + $"{res.NFeaturesTested} tested, {nSig} significant ({rule.Describe(DiffEffectName())})"
            + $"{adj}.{PriorFitNote(res)}{blocking}{note} "
            + "Click a point (or a row) for its boxplot; it also selects in Skyline. Hover for the gene.";
    }

    /// <summary>
    /// A paired design's "ran unpaired" note (<see cref="DetectionAnalysis.UnpairedNote"/>), led by a
    /// space for appending to a status line, or empty when the design was honored.
    /// </summary>
    private static string UnpairedSuffix(UnpairedReason reason) =>
        DetectionAnalysis.UnpairedNote(reason) is { } note ? " " + note : string.Empty;

    // The detection read in flight, if any, and which run's it is: InvalidateDifferential moves on the
    // version, so a read that finishes after the run was replaced is not kept.
    private Task<DetectionMatrixData>? _detectionReading;
    private int _detectionVersion;
    private CancellationTokenSource _detectionWait = new();

    /// <summary>
    /// The directory's detection matrix, read at most once at a time. The view can be asked for again while
    /// the first read is going - another metadata file reloads the pane - and a second DuckDB read beside it
    /// crashes the process (CLAUDE.md, the DuckDB.NET caution), so a later caller waits and takes that one.
    /// </summary>
    /// <returns>Null when the read was not started: the request is stale, or a run has begun.</returns>
    private async Task<DetectionMatrixData?> GetDetectionAsync(string dir, int request)
    {
        while (_detectionReading is { IsCompleted: false } running)
            await Task.WhenAny(running); // not awaited itself: its failure belongs to whoever started it
        if (_detectionData is not null && _detectionDir == dir)
            return _detectionData;
        // Asked again after the wait: a run reads and writes through DuckDB too.
        if (!StillCurrent(request) || _isRunning)
            return null;

        _detectionReading = ReadDetectionAsync(dir, _detectionVersion, _detectionWait.Token);
        try
        {
            return await _detectionReading;
        }
        catch (OperationCanceledException)
        {
            return null; // a run started, or the data changed, before this had its turn
        }
    }

    private async Task<DetectionMatrixData> ReadDetectionAsync(string dir, int version, CancellationToken wait)
    {
        var det = await Task.Run(() =>
        {
            using var waiting = DuckDbGate.Waiting(wait);
            return DetectionMatrix.Load(dir, 0.01, null);
        });
        if (version == _detectionVersion)
        {
            _detectionData = det;
            _detectionDir = dir;
        }

        return det;
    }

    private async Task RunDetectionAsync(int request)
    {
        if (!TryGetGroups(out _, out var a, out var b, out var aVal, out var bVal))
        {
            DiffStatusText.Text = "Pick a group-by column, then tick at least one value for each "
                + "arm. A value cannot be in both.";
            ClearDiffOutput();
            return;
        }

        var dir = OutputDirBox.Text?.Trim();
        if (string.IsNullOrEmpty(dir))
        {
            DiffStatusText.Text = "Set a PRISM output directory above.";
            return;
        }

        DetectionMatrixData det;
        if (_detectionData is not null && _detectionDir == dir)
        {
            det = _detectionData;
        }
        else
        {
            const string runInProgress =
                "A PRISM run is in progress - wait for it to finish before reading detection.";
            if (_isRunning)
            {
                DiffStatusText.Text = runInProgress;
                return;
            }

            if (RunDirectoryMustNotBeRead(dir))
            {
                DiffStatusText.Text = ResultsKeptText; // merged_data may be another run's than the arms and matrix
                ClearDiffOutput();
                return;
            }

            DiffStatusText.Text = "Loading detection matrix from merged_data..." + DensityWaitNote;
            try
            {
                var read = await GetDetectionAsync(dir, request);
                if (!StillCurrent(request))
                    return;
                if (read is null)
                {
                    DiffStatusText.Text = runInProgress;
                    return;
                }

                det = read;
            }
            catch (Exception ex)
            {
                if (StillCurrent(request))
                    DiffStatusText.Text = "Detection load failed (needs merged_data in the output dir): " + ex.Message;
                return;
            }
        }

        // Everything read off a WPF control is read here, on the UI thread, never inside the Task.Run:
        // touching a control from a worker throws "The calling thread cannot access this object".
        var dataset = _diffDataset!;
        var design = DiffSelectedDesign();
        var subjects = DiffSubjectLabels();
        var covariateNames = SelectedCovariateNames();
        var correction = DiffSelectedCorrection();
        var corrected = correction != MultipleTesting.None;

        // Which test runs is decided in Core (DetectionAnalysis), so the quant report and the CLI make
        // the same choice this pane does: Firth GLM when covariates are ticked, McNemar when paired,
        // Fisher otherwise.
        DetectionAnalysisResult result;
        try
        {
            result = await Task.Run(() => DetectionAnalysis.Run(det, dataset, a, b, design, subjects,
                covariateNames, correction, SwitchedCovariateKinds()));
        }
        catch (DetectionSamplesNotFoundException ex)
        {
            DiffStatusText.Text = ex.Message;
            return;
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException)
        {
            DiffStatusText.Text = "Detection test failed: " + ex.Message;
            return;
        }

        // AFTER the await, not before it: the Firth GLM is the slowest path in the pane, so it is the
        // one most likely to be superseded while it runs.
        if (!StillCurrent(request))
            return;

        var droppedNote = result.DroppedSamples > 0
            ? $" ({result.DroppedSamples} samples not in merged_data)"
            : string.Empty;
        if (result.SamplesWithoutSubject > 0)
            droppedNote += $" ({result.SamplesWithoutSubject} samples with no subject left out)";

        switch (result.Method)
        {
            case DetectionMethod.McNemarPaired:
            {
                // Only the discordant pairs carry information - a subject that agreed with itself is
                // its own control - so the counts that drove the test are in the table beside the
                // rates rather than left implied. The plot takes the unpaired shape, with the pair
                // count standing in for each arm's n.
                var pairedRows = result.PairedRows!;
                RenderDetection(result.Rows, DiffRule(), corrected);
                DiffGrid.ItemsSource = pairedRows.Take(1000)
                    .Select(r => new DetPairedRow(r.PeptideId, r.RateA, r.RateB, r.OnlyA, r.OnlyB, r.P, r.Q))
                    .ToList();

                var lost = result.PairMessages.Count > 0
                    ? " " + string.Join(" ", result.PairMessages)
                    : string.Empty;
                var missing = result.PairsNotInMerged > 0
                    ? $" {result.PairsNotInMerged} matched pair(s) are not in merged_data."
                    : string.Empty;
                DiffStatusText.Text =
                    $"Paired detection (McNemar exact): {aVal} vs {bVal} over {result.NA} matched "
                    + $"subject(s), {pairedRows.Count} peptides.{lost}{missing} Only discordant pairs "
                    + "carry information - the two counts are in the table.";
                return;
            }

            case DetectionMethod.FirthGlm:
            {
                var glm = result.Glm!;
                if (!glm.Identifiable)
                {
                    ClearDiffOutput();
                    DiffStatusText.Text = "Adjusted detection is not identifiable (group confounded with the "
                        + $"covariates, R^2={glm.GroupCollinearityR2:0.00}). Use the unadjusted view.";
                    return;
                }

                RenderDetectionGlm(glm.Rows, DiffRule(), corrected);
                DiffGrid.ItemsSource = glm.Rows.Take(1000)
                    .Select(r => new DetGlmRow(r.PeptideId, r.RateA, r.RateB, r.LogOr, r.P, r.Q)).ToList();
                DiffStatusText.Text =
                    $"Adjusted detection (Firth GLM): {aVal} (n={result.NA}) vs {bVal} (n={result.NB}), "
                    + $"adjusted for {string.Join(", ", glm.CovariatesUsed)}, {glm.Rows.Count} peptides{droppedNote}."
                    + UnpairedSuffix(result.UnpairedReason);
                return;
            }

            default:
                RenderDetection(result.Rows, DiffRule(), corrected);
                DiffGrid.ItemsSource = result.Rows.Take(1000)
                    .Select(r => new DetRow(r.PeptideId, r.RateA, r.RateB, r.P, r.Q)).ToList();
                DiffStatusText.Text =
                    $"Detection (peptide-level, DetectionQValue < 0.01): {aVal} (n={result.NA}) vs " +
                    $"{bVal} (n={result.NB}) over {result.Rows.Count} peptides{droppedNote}."
                    + UnpairedSuffix(result.UnpairedReason);
                return;
        }
    }

    private async Task RunEnrichmentAsync(int request)
    {
        if (!TryGetGroups(out _, out var a, out var b, out var aVal, out var bVal))
        {
            DiffStatusText.Text = "Pick a group-by column, then tick at least one value for each "
                + "arm. A value cannot be in both.";
            ClearDiffOutput();
            return;
        }

        var dataset = _diffDataset!;

        // Enrichment is about GENES, so it reads FeatureGenes and never the display label. At
        // peptide level the label is the modified sequence, and a sequence passes CleanSymbols
        // untouched - it only drops empty/"nan" and splits delimiters - so using the label asked
        // g:Profiler about a list of peptide sequences and captioned the empty answer as a gene
        // enrichment. leading_gene_name is stamped onto corrected_peptides for exactly this, so
        // peptide-level enrichment works; it is only impossible on a peptide file written before
        // that column existed, and then we say so rather than guess.
        if (dataset.FeatureGenes.All(string.IsNullOrEmpty) && dataset.FeatureUniProtAccessions.All(string.IsNullOrEmpty))
        {
            ClearDiffOutput();
            DiffStatusText.Text =
                "Enrichment needs gene symbols or UniProt accessions and this run carries neither - its "
                + (dataset.Level == FeatureLevel.Protein ? "protein" : "peptide")
                + " matrix has no leading_gene_name or leading_uniprot_id column. Re-run the pipeline to add them.";
            return;
        }

        // An unknown species is not queried as human; said before the contrast runs, since nothing
        // would be sent anyway.
        // The Organism box's choice, else the guess made when the run loaded - taken from the fields
        // rather than resolved again, which could read the whole FASTA here on the UI thread.
        var requested = DiffOrganismRequested();
        var organism = requested ?? _diffOrganismInferred;
        var organismSource = requested is not null ? "as requested" : _diffOrganismInferredSource;
        if (organism is null)
        {
            ClearDiffOutput();
            DiffStatusText.Text = "Enrichment not run: " + organismSource + ".";
            return;
        }
        // Read here, on the UI thread, like the organism.
        var orthologs = DiffOrthologs();

        var covariates = WithoutTestedTerm(SelectedCovariatesFor(dataset.SampleIds));
        var options = DiffOptions(covariates);
        // Same reason as the volcano path: read on the UI thread, before the worker exists.
        var rule = DiffRule();
        // An interaction's hits are the features whose arms change differently along the axis; the
        // axis is read here, on the UI thread, like every other control.
        var axisValues = DiffIsInteraction() ? DiffTrendValues() : null;
        if (DiffIsInteraction() && axisValues is null)
        {
            DiffStatusText.Text = "Pick what to compare the two arms' change along (Trend over).";
            ClearDiffOutput();
            return;
        }
        DifferentialResult res;
        try
        {
            res = await Task.Run(() => axisValues is not null
                ? Differential.RunInteraction(dataset.ExprLog2, dataset.FeatureIds, a, b, axisValues, options)
                : Differential.Run(dataset.ExprLog2, dataset.FeatureIds, a, b, options));
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException)
        {
            if (StillCurrent(request))
            {
                DiffStatusText.Text = "Cannot run this contrast: " + ex.Message;
                ClearDiffOutput();
            }

            return;
        }

        if (!StillCurrent(request))
            return;

        // The map this load built, taken now: the query runs off the UI thread, and a reload started
        // meanwhile replaces the field and fills the new map in place, which a concurrent read must
        // never see.
        var ids = _diffEnrichIds;

        // Counted before anything is sent, so "no hits" is said without a network round trip.
        var (anySig, _) = Enrichment.SigAndBackgroundGenes(res, ids.Get, rule);
        if (anySig.Count == 0)
        {
            ClearDiffOutput();
            DiffStatusText.Text =
                $"No significant genes ({rule.Describe(DiffEffectName())}) for {aVal} vs {bVal} - "
                + "nothing to enrich.";
            return;
        }

        var pooled = DiffEnrichPooled();
        DiffStatusText.Text = $"Querying g:Profiler ({organism}"
            + (orthologs is null ? "" : $", via {orthologs} orthologs") + $") for {anySig.Count} genes"
            + (pooled ? "..." : ", higher and lower separately...");
        EnrichmentRun run;
        try
        {
            run = await Task.Run(() => Enrichment.RunByDirection(res, ids,
                rule, pooled, organism, organismSource, DiffPoster, orthologs));
            if (!StillCurrent(request))
                return;
        }
        // A timeout is named apart from a connectivity failure. HttpClient surfaces its own timeout as
        // a cancellation, so the blanket message sent someone to check their network when the request
        // had in fact been answered too slowly - and with per-gene evidence in the response, a
        // proteome-scale query is exactly the one that takes longest.
        catch (TaskCanceledException)
        {
            DiffStatusText.Text =
                $"Enrichment timed out after {HttpJsonPoster.DefaultTimeout.TotalSeconds:0}s with "
                + $"{anySig.Count} genes. The server is "
                + "reachable but slow - try a stricter hit rule to send fewer genes.";
            return;
        }
        catch (Exception ex)
        {
            DiffStatusText.Text = "Enrichment request failed (needs internet access): " + ex.Message;
            return;
        }

        // Index the terms and map each significant gene to its protein(s), so clicking a term row can
        // list the proteins behind it. Genes come out of the same rule the volcano/enrichment used.
        // Keyed by direction as well as id: run separately, one term can be enriched both ways.
        var terms = run.Terms;
        _enrichTermsById = terms.ToDictionary(EnrichKey, t => t, StringComparer.Ordinal);
        _enrichFeaturesByGene = BuildEnrichFeaturesByGene(res, rule);

        RenderEnrichment(run, bVal, res.IsInteraction);
        // Most significant first across both lists, so the table leads with the strongest term
        // whichever way it went; the direction column says which.
        DiffGrid.ItemsSource = terms.OrderBy(t => t.PValue).Take(1000)
            .Select(t => new EnrichRow(EnrichDirectionWord(t.Direction, bVal, res.IsInteraction), t.Source, t.TermName, t.PValue,
                t.FoldEnrichment, EnrichKey(t)))
            .ToList();
        var perQuery = string.Join("; ", run.Queries.Select(q =>
            $"{Enrichment.DescribeDirection(q.Direction, bVal, res.IsInteraction)}: {q.Terms} term{(q.Terms == 1 ? "" : "s")} "
            + $"from {q.SignificantGenes} gene{(q.SignificantGenes == 1 ? "" : "s")}"));
        DiffStatusText.Text = $"{perQuery} (background {run.Background}). Organism {run.Organism} - {run.OrganismSource}. {run.DescribeMode()}";
    }

    /// <summary>The direction column's word for a term: "up in KO", "down in KO", or "pooled".</summary>
    private static string EnrichDirectionWord(EnrichmentDirection direction, string bLabel,
        bool interaction = false) => direction switch
    {
        EnrichmentDirection.Up => (interaction ? "faster in " : "up in ") + bLabel,
        EnrichmentDirection.Down => (interaction ? "slower in " : "down in ") + bLabel,
        _ => "pooled",
    };

    /// <summary>
    /// Whether the Enrichment view pools every hit into one query rather than enriching the features
    /// higher and lower in B separately (the default).
    /// </summary>
    private bool DiffEnrichPooled() =>
        (DiffEnrichDirectionCombo.SelectedItem as ListBoxItem)?.Tag as string == "Pooled";

    /// <summary>The up/down switch is shown only on the view it changes.</summary>
    private void UpdateEnrichDirectionVisibility() =>
        DiffEnrichDirectionCombo.Visibility = DiffSelectedView() == DiffView.Enrichment
            ? Visibility.Visible
            : Visibility.Collapsed;

    private async void OnDiffEnrichDirectionChanged(object sender, SelectionChangedEventArgs e)
    {
        try
        {
            if (!IsInitialized || _diffSuppress || _diffDataset is null)
                return;
            if (DiffSelectedView() == DiffView.Enrichment)
                await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffEnrichDirectionChanged), ex);
        }
    }

    /// <summary>
    /// The enriched terms as horizontal bars: run separately, the top terms higher in B (red) above
    /// the top terms lower in B (blue), each block most significant first; pooled, one green block.
    /// </summary>
    private void RenderEnrichment(EnrichmentRun run, string bLabel, bool interaction = false)
    {
        DiffPlot.Reset();
        var plt = DiffPlot.Plot;
        // Fewer per block when there are two, so the labels on the y-axis stay legible.
        var perBlock = run.Queries.Count > 1 ? 10 : 15;
        var blocks = run.Queries
            .Select(q => (q.Direction, Terms: run.Terms.Where(t => t.Direction == q.Direction)
                .OrderBy(t => t.PValue).Take(perBlock).ToList()))
            .Where(b => b.Terms.Count > 0)
            .ToList();
        if (blocks.Count > 0)
        {
            // Horizontal bars with the term on the y-axis: a vertical bar chart cannot carry a term
            // name at all, so the plot said nothing the table did not. Positions count down from the
            // top, with a one-row gap between the two blocks.
            var rows = blocks.Sum(b => b.Terms.Count) + blocks.Count - 1;
            var positions = new List<double>();
            var labels = new List<string>();
            var pos = rows - 1;
            foreach (var (direction, terms) in blocks)
            {
                var bars = new List<ScottPlot.Bar>(terms.Count);
                foreach (var t in terms)
                {
                    bars.Add(new ScottPlot.Bar
                    {
                        Position = pos,
                        Value = -Math.Log10(Math.Max(t.PValue, 1e-300)),
                        Orientation = ScottPlot.Orientation.Horizontal,
                        FillColor = ScottPlot.Color.FromHex(Enrichment.DirectionColor(direction)),
                    });
                    positions.Add(pos);
                    labels.Add(TruncateTerm(t.TermName));
                    pos--;
                }

                var barPlot = plt.Add.Bars(bars);
                barPlot.LegendText = direction == EnrichmentDirection.Both
                    ? "all hits (pooled)"
                    : Enrichment.DescribeDirection(direction, bLabel, interaction);
                pos--; // the gap before the next block
            }

            plt.Axes.Left.TickGenerator = new ScottPlot.TickGenerators.NumericManual(positions.ToArray(), labels.ToArray());
            plt.Axes.Left.TickLabelStyle.FontSize = 11;
            plt.Axes.SetLimitsY(-0.7, rows - 0.3);
            plt.XLabel("-log10 p (g:SCS)");
            if (blocks.Count > 1 || blocks[0].Direction != EnrichmentDirection.Both)
                plt.ShowLegend(ScottPlot.Alignment.LowerRight);
        }

        PlotRenderer.StyleQcPlot(plt);
        DiffPlot.Refresh();
    }

    /// <summary>Keep a long GO term readable on an axis; the full name is in the table beside the plot.</summary>
    private static string TruncateTerm(string name) =>
        string.IsNullOrEmpty(name) || name.Length <= 45 ? name ?? string.Empty : name[..44] + "...";

    private void RenderDetectionGlm(IReadOnlyList<DetectionGlmRow> rows, SignificanceRule rule, bool corrected)
    {
        DiffPlot.Reset();
        var plt = DiffPlot.Plot;

        var bgX = new List<double>();
        var bgY = new List<double>();
        var sigX = new List<double>();
        var sigY = new List<double>();
        foreach (var r in rows)
        {
            var p = rule.UseAdjusted ? r.Q : r.P;
            if (!double.IsFinite(r.LogOr) || !double.IsFinite(p))
                continue;
            var y = -Math.Log10(Math.Max(p, 1e-300));
            if (p < rule.PThreshold)
            {
                sigX.Add(r.LogOr);
                sigY.Add(y);
            }
            else
            {
                bgX.Add(r.LogOr);
                bgY.Add(y);
            }
        }

        AddMarkers(plt, bgX, bgY, "#b8c4d0", DiffPointSize, "not significant");
        PlotRenderer.AddVolcanoHits(plt, sigX, sigY, DiffSigPointSize); // by direction, as the Volcano
        PlotRenderer.AddVolcanoGuides(plt, rule.PThreshold, 0.0);
        plt.HideLegend(); // as on the Volcano: the lines and the status line say what the colors mean
        plt.XLabel("log odds ratio (B / A)");
        plt.YLabel(rule.YAxisLabel(corrected));
        PlotRenderer.StyleQcPlot(plt);
        DiffPlot.Refresh();
    }

    private void OnDiffGridAutoGeneratingColumn(object sender, DataGridAutoGeneratingColumnEventArgs e)
    {
        // FeatureId backs click-to-boxplot and TermKey backs click-to-members; neither is a column the
        // user needs to see.
        if (e.PropertyName is "FeatureId" or "TermKey")
        {
            e.Cancel = true;
            return;
        }

        var (header, format) = e.PropertyName switch
        {
            "Log2FC" => ("log2FC", "0.###"),
            "AdjP" => ("adj.P", "0.##e0"),
            "P" => ("P", "0.##e0"),
            "PValue" => ("p", "0.##e0"),
            "Q" => ("q", "0.##e0"),
            "LogOR" => ("logOR", "0.###"),
            "RateA" => ("rate A", "0.00"),
            "RateB" => ("rate B", "0.00"),
            "VariancePct" => ("variance %", "0.0"),
            "Fold" => ("fold", "0.0"),
            "Source" => ("source", null),
            "Term" => ("term", null),
            "Direction" => ("direction", null),
            _ => (e.PropertyName, (string?)null),
        };

        e.Column.Header = header;
        if (format is not null && e.Column is DataGridTextColumn text && text.Binding is Binding binding)
            binding.StringFormat = format;
    }

    private void ClearDiffOutput()
    {
        DiffGrid.ItemsSource = null;
        DiffPlot.Reset();
        DiffPlot.Refresh();
        // With the points gone, a click or a selection in Skyline must not find the last contrast's.
        _volcanoPoints = new List<(ScottPlot.Coordinates, string)>();
        _volcanoRowById = new Dictionary<string, DifferentialRow>(StringComparer.Ordinal);
        _volcanoGroupA = new List<int>();
        _volcanoGroupB = new List<int>();
    }

    /// <summary>
    /// On the Volcano view, a click near a point makes that feature the selection: it rings the
    /// point, selects its row in the hit table, opens the per-feature boxplot, and selects the
    /// protein or peptide in Skyline.
    /// </summary>
    private void OnDiffPlotMouseDown(object sender, System.Windows.Input.MouseButtonEventArgs e)
    {
        try
        {
            if (DiffSelectedView() != DiffView.Volcano || _volcanoPoints.Count == 0 || _diffDataset is null)
                return;

            var plt = DiffPlot.Plot;
            var pos = e.GetPosition(DiffPlot);
            var scale = DiffPlot.DisplayScale;
            var cursor = new ScottPlot.Pixel(pos.X * scale, pos.Y * scale);
            var idx = QcPlotChrome.NearestPoint(
                _volcanoPoints.Select(p => plt.GetPixel(p.Loc)).ToList(), cursor);
            if (idx < 0)
                return;

            SelectVolcanoFeature(_volcanoPoints[idx].FeatureId);
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffPlotMouseDown), ex);
        }
    }

    /// <summary>
    /// Changing the design changes which tests apply and whether a pairing column is needed, so the
    /// controls are updated before anything is re-run.
    /// </summary>
    private async void OnDiffDesignChanged(object sender, SelectionChangedEventArgs e)
    {
        try
        {
            if (!IsInitialized)
                return;
            UpdateDiffControls();
            if (_diffSuppress)
                return;
            ForgetAskedAnalysis(); // another design is another question, also while the data is still loading
            if (_diffDataset is null)
                return;
            // A paired design with no pairing column yet is an incomplete request, not an error:
            // say what is missing and wait rather than throwing from the run.
            if (DiffSelectedDesign() == DifferentialDesign.Paired && DiffSubjectLabels() is null)
            {
                DiffStatusText.Text = "Paired: pick the Subject column - the one that identifies each "
                    + "person or donor - so their two samples can be matched.";
                ClearDiffOutput();
                return;
            }

            if (DiffSelectedDesign() == DifferentialDesign.BlockedBySubject && DiffSubjectLabels() is null)
            {
                DiffStatusText.Text = "Blocked by subject: pick the Subject column - the one that "
                    + "identifies each person or donor - so each subject's samples are treated as correlated.";
                ClearDiffOutput();
                return;
            }

            await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffDesignChanged), ex);
        }
    }

    /// <summary>Choosing the pairing column completes a paired request, so run it.</summary>
    private async void OnDiffPairByChanged(object sender, SelectionChangedEventArgs e)
    {
        try
        {
            if (!IsInitialized || _diffSuppress || _diffDataset is null)
                return;
            _diffMemory.RememberSubject(DiffSubjectColumn());
            if (!DiffSelectedDesign().AcceptsSubjects())
                return; // only those designs consult the subject column
            await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffPairByChanged), ex);
        }
    }

    /// <summary>
    /// Changing the estimator re-runs the current view, and shows or hides the controls that only
    /// some estimators use.
    /// </summary>
    private async void OnDiffTestChanged(object sender, SelectionChangedEventArgs e)
    {
        try
        {
            if (!IsInitialized)
                return;
            // Outside the suppress guard: the controls must follow the combo even while a load is
            // populating the pane, or they would be left describing the previous test.
            UpdateDiffControls();
            if (_diffSuppress || _diffDataset is null)
                return;
            await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffTestChanged), ex);
        }
    }

    /// <summary>
    /// Fitting the prior on controls rather than on the contrast groups changes every moderated
    /// p-value, so it re-runs.
    /// </summary>
    private async void OnDiffPriorSourceChanged(object sender, RoutedEventArgs e)
    {
        try
        {
            if (!IsInitialized || _diffSuppress || _diffDataset is null)
                return;
            await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffPriorSourceChanged), ex);
        }
    }

    /// <summary>
    /// A tick list re-runs when its dropdown CLOSES, not on every tick.
    /// </summary>
    /// <remarks>
    /// <para>Closing the dropdown is the moment the choice is finished. Running on each tick instead
    /// would fire once per click while an arm is being assembled from several values, and would show
    /// "tick at least one value for each arm" in passing every time the last value was cleared before
    /// the next was set - a complaint about a state the user was moving through, not one they
    /// chose.</para>
    /// <para>It also matters for the Enrichment view, which posts to g:Profiler: once per
    /// interaction is reasonable, once per tick is not.</para>
    /// </remarks>
    private async void OnDiffTickListClosed(object sender, EventArgs e)
    {
        try
        {
            if (!IsInitialized || _diffSuppress || _diffDataset is null)
                return;
            await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffTickListClosed), ex);
        }
    }

    /// <summary>Run after a reload that did not, because the new data lacks something that was chosen.</summary>
    private async void OnDiffRunAsSet(object sender, RoutedEventArgs e)
    {
        try
        {
            if (_diffDataset is not null)
                NoteAskedAnalysis();
            await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffRunAsSet), ex);
        }
    }

    /// <summary>Changing the correction re-runs: it changes every adjusted p in the table.</summary>
    private async void OnDiffCorrectionChanged(object sender, SelectionChangedEventArgs e)
    {
        try
        {
            if (!IsInitialized || _diffSuppress || _diffDataset is null)
                return;
            await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffCorrectionChanged), ex);
        }
    }

    /// <summary>
    /// Changing the variance prior re-runs the current view, the way changing the View already does -
    /// it is a different estimator, so the plot on screen is no longer the one the controls describe.
    /// </summary>
    private async void OnDiffPriorChanged(object sender, SelectionChangedEventArgs e)
    {
        try
        {
            // IsInitialized as well as the suppress flag: this combo has a SelectionChanged handler,
            // and if it ever gains a XAML-side default it would fire part way through
            // InitializeComponent. See XamlInitializationOrderTests.
            if (!IsInitialized)
                return;
            UpdateDiffControls(); // the control-prior checkbox does not apply to the global prior
            if (_diffSuppress || _diffDataset is null)
                return;
            await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffPriorChanged), ex);
        }
    }

    /// <summary>
    /// Selecting a hit row does everything a volcano click does - the same selection, reached from
    /// the other side - so the ring moves to that feature's point and Skyline follows too.
    /// </summary>
    private void OnDiffGridSelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        try
        {
            if (DiffGrid.SelectedItem is VolcanoRow vr)
                SelectVolcanoFeature(vr.FeatureId);
            else if (DiffGrid.SelectedItem is EnrichRow er)
                ShowTermProteins(er);
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffGridSelectionChanged), ex);
        }
    }

    /// <summary>
    /// Map each significant feature to its gene(s), so a clicked enrichment term can name the proteins
    /// behind it. Only the features the rule counts as hits are included - they are the query
    /// g:Profiler was given, so a term can only contain these.
    /// </summary>
    private Dictionary<string, List<TermProtein>> BuildEnrichFeaturesByGene(
        DifferentialResult res, SignificanceRule rule)
    {
        var byGene = new Dictionary<string, List<TermProtein>>(StringComparer.OrdinalIgnoreCase);
        foreach (var r in res.Rows)
        {
            if (!rule.IsSignificant(r))
                continue;
            var label = _diffLabelById.GetValueOrDefault(r.FeatureId, r.FeatureId);
            foreach (var gene in Enrichment.CleanSymbols(new[] { _diffEnrichIds.Get(r.FeatureId) }))
            {
                if (!byGene.TryGetValue(gene, out var list))
                    byGene[gene] = list = new List<TermProtein>();
                list.Add(new TermProtein(label, gene, r.LogFc, r.AdjPValue));
            }
        }

        return byGene;
    }

    /// <summary>Open (or refresh) the popup listing the significant proteins in a clicked term.</summary>
    private void ShowTermProteins(EnrichRow row)
    {
        if (!_enrichTermsById.TryGetValue(row.TermKey, out var term))
            return;

        // A term from the "higher in B" list lists only the proteins that went up: a gene can carry
        // features moving both ways (two peptides, two isoform groups), and the other direction's took
        // no part in this term's query.
        var proteins = term.IntersectingGenes
            .SelectMany(g => _enrichFeaturesByGene.GetValueOrDefault(g) ?? Enumerable.Empty<TermProtein>())
            .Where(p => term.Direction switch
            {
                EnrichmentDirection.Up => p.Log2FC > 0,
                EnrichmentDirection.Down => p.Log2FC < 0,
                _ => true,
            })
            .GroupBy(p => p.Protein)
            .Select(g => g.First())
            .OrderByDescending(p => Math.Abs(p.Log2FC))
            .Select(p => new TermProteinsWindow.TermProteinRow(p.Protein, p.Gene, p.Log2FC, p.AdjP))
            .ToList();

        if (_termProteinsWindow is null)
        {
            _termProteinsWindow = new TermProteinsWindow { Owner = this };
            _termProteinsWindow.Closed += (_, _) => _termProteinsWindow = null;
        }

        _termProteinsWindow.ShowTerm($"{term.TermId}  {term.TermName}", proteins.Count, term.PValue, proteins);
        _termProteinsWindow.Show();
        _termProteinsWindow.Activate();
    }

    /// <summary>
    /// Select the feature's protein or peptide in the running Skyline document, and say what
    /// happened in the status line.
    /// </summary>
    /// <remarks>
    /// <para>Shares the Dynamic Range pane's locator machinery rather than repeating it: the same
    /// cached document tree, the same "try each of PRISM's groups then fall back to the sequence's
    /// first occurrence" precedence, and the same distinction between "could not read the tree" and
    /// "this one is not in it" - which look identical to a user but need opposite responses.</para>
    /// <para>Nothing happens at all when PRISM is running standalone; that is reported once, in the
    /// status line, rather than being silent.</para>
    /// </remarks>
    private void SelectFeatureInSkyline(string featureId)
    {
        var identity = _diffDataset?.IdentityOf(featureId);
        if (identity is null)
            return;

        var label = identity.Describe();
        if (_session is null)
        {
            // Said rather than skipped: the click asked for something specific and nothing at all
            // happened, which is indistinguishable from a click that missed the point.
            DiffStatusText.Text = $"{label} - not attached to a running Skyline, so nothing to select.";
            return;
        }

        // The DATASET's level, not _diffLoadedLevel: the identity just came out of this dataset, and
        // resolving it against the other level's document tree would look up a peptide among
        // proteins.
        var level = AbundanceLevelOf(_diffDataset!);
        var entry = AsLocatorEntry(identity);

        var locator = ResolveLocatorLocked(entry, level, out var viaFallback, out var treeUnavailable);
        if (locator is null)
        {
            DiffStatusText.Text = treeUnavailable
                ? $"{label} - could not read the document tree from Skyline (it may be busy; see the "
                  + "Log tab). Click again to retry."
                : $"{label} - no matching element in the Skyline document (PRISM's protein grouping "
                  + "can differ from the document's).";
            return;
        }

        var driver = new SkylineReportDriver(_session, Log);
        if (!driver.SelectElement(locator))
        {
            DiffStatusText.Text = $"Could not select {label} in Skyline.";
            return;
        }
        // Already followed: the poll must not read this selection back. Two features can resolve to
        // one document node, and the reverse index would hand back whichever came first - moving the
        // ring, and the detail window, off the point that was just clicked.
        _diffFollowedLocator = locator;
        _diffFollowedFeatureId = featureId;
        _volcanoReringPending = false;

        DiffStatusText.Text = $"Selected {label} in Skyline"
            + (viaFallback
                ? " - under the first protein in the document tree, since PRISM's grouping did not "
                  + "match a protein node."
                : ".");
    }

    private static AbundanceLevel AbundanceLevelOf(DifferentialDataset ds) =>
        ds.Level == FeatureLevel.Protein ? AbundanceLevel.Protein : AbundanceLevel.Peptide;

    /// <summary>
    /// A feature's identity presented as the <see cref="AbundanceEntry"/> ResolveLocator speaks. Only
    /// the identity fields matter - the abundance/rank fields are never read on this path.
    /// </summary>
    private static AbundanceEntry AsLocatorEntry(FeatureIdentity identity) => new(
        Key: identity.FeatureId,
        Label: identity.Label,
        // The first group's own names, null where that group's is unknown (an empty slot), as
        // DynamicRange.FirstGroup gives them - never a later group's name in its place.
        Accession: NamePlaceholder.FirstMember(identity.Accessions),
        Gene: NamePlaceholder.FirstMember(identity.Genes),
        ProteinName: NamePlaceholder.FirstMember(identity.ProteinNames),
        MeanAbundance: 0, Log10Abundance: 0, Rank: 0, SamplesUsed: 0)
    {
        ProteinGroups = identity.ProteinGroups,
        ProteinNames = identity.ProteinNames,
    };

    // ---------------------------------------------------------------- follow Skyline's selection
    //
    // Picking a protein or peptide in Skyline's tree or document grid rings it here. The polling is
    // SkylineSelectionFollower's (SetSkylineFollow); this pane supplies PrepareVolcanoFollow.
    private string? _diffFollowedLocator;

    /// <summary>
    /// The feature <see cref="_diffFollowedLocator"/> stands for. Kept rather than looked up again,
    /// because two features can share a document node and the reverse index returns the first - after
    /// a click on the second, re-ringing by lookup would move the ring to the other one.
    /// </summary>
    private string? _diffFollowedFeatureId;
    private DifferentialDataset? _diffIdByLocatorFor;
    private Dictionary<string, string>? _diffIdByLocator;

    /// <summary>
    /// Set by a re-render, which drops the ring: the next poll puts Skyline's selection back on the
    /// new plot even though the selection itself has not changed - and does it quietly, leaving the
    /// status line on the new contrast's result rather than replacing it with "Following Skyline".
    /// </summary>
    private bool _volcanoReringPending;

    /// <summary>
    /// The Volcano's side of a poll, on the UI thread: what to ask Skyline for at the dataset's
    /// level, and the dataset to resolve against, captured here so the worker never reads a control.
    /// Null unless the Volcano is the view and has points.
    /// </summary>
    private SkylineSelectionFollower.Poll? PrepareVolcanoFollow()
    {
        if (_diffDataset is null || DiffSelectedView() != DiffView.Volcano || _volcanoPoints.Count == 0)
            return null;
        var ds = _diffDataset;
        var level = AbundanceLevelOf(ds);
        return new SkylineSelectionFollower.Poll(
            level == AbundanceLevel.Protein ? "MoleculeGroup" : "Molecule",
            locator => FindFeatureByLocator(locator, level, ds),
            (locator, item) => ApplyVolcanoFollow(locator, item as string, ds));
    }

    /// <summary>
    /// Make what Skyline has selected the Volcano's selection - the ring, the hit-table row, and the
    /// detail window if it is already open - when it has changed, or when a re-render dropped the
    /// ring. Never sent back to Skyline: the selection came from there.
    /// </summary>
    private void ApplyVolcanoFollow(string locator, string? resolvedId, DifferentialDataset ds)
    {
        var changed = locator != _diffFollowedLocator;
        if (!changed && !_volcanoReringPending)
            return;
        if (changed)
        {
            _diffFollowedLocator = locator;
            _diffFollowedFeatureId = resolvedId;
        }
        _volcanoReringPending = false;

        // The level, the run or the view may have changed while the call was in flight.
        var featureId = _diffFollowedFeatureId;
        if (!ReferenceEquals(ds, _diffDataset) || DiffSelectedView() != DiffView.Volcano
            || featureId is null || featureId == _volcanoSelectedId
            || ds.IdentityOf(featureId) is null)
            return;

        FollowVolcanoFeature(featureId, announce: changed);
    }

    /// <summary>
    /// The feature a Skyline locator refers to, by resolving every feature through the same locator
    /// map a click uses - so the two directions agree by construction, as on the Dynamic Range pane.
    /// Built once per dataset, on the poll's worker thread.
    /// <para>The shared lock is taken per feature, not around the whole build: a click resolves
    /// through the same map on the UI thread, and holding the lock across 70,000 peptides froze the
    /// window for as long as the build took.</para>
    /// </summary>
    private string? FindFeatureByLocator(string locator, AbundanceLevel level, DifferentialDataset ds)
    {
        Dictionary<string, string>? index;
        lock (_locatorLock)
            index = ReferenceEquals(_diffIdByLocatorFor, ds) ? _diffIdByLocator : null;

        if (index is null)
        {
            index = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            for (var i = 0; i < ds.FeatureIds.Length; i++)
            {
                string? featureLocator;
                bool unavailable;
                lock (_locatorLock)
                    featureLocator = ResolveLocator(
                        AsLocatorEntry(ds.IdentityOf(i)), level, out _, out unavailable);
                if (unavailable)
                    return null; // could not read the tree; do not cache a half-built index
                if (featureLocator is not null)
                    index.TryAdd(featureLocator, ds.FeatureIds[i]); // first wins, as the forward map does
            }
            lock (_locatorLock)
            {
                _diffIdByLocator = index;
                _diffIdByLocatorFor = ds;
            }
        }
        return index.TryGetValue(locator, out var hit) ? hit : null;
    }

    /// <summary>
    /// Make a feature selected in Skyline the Volcano's selection: <see cref="SelectVolcanoFeature"/>
    /// without the trip back to Skyline, and without opening or raising the detail window, which
    /// would take the focus from the window the user is clicking in.
    /// </summary>
    /// <param name="announce">
    /// Whether to say so in the status line: true for a new selection in Skyline, false when only
    /// re-ringing the same one on a re-rendered plot, whose status line is the new result.
    /// </param>
    private void FollowVolcanoFeature(string featureId, bool announce)
    {
        _volcanoSyncing = true;
        try
        {
            _volcanoSelectedId = featureId;
            HighlightVolcanoPoint(featureId);
            HighlightGridRow(featureId);
            if (_featureDetailWindow is not null)
                ShowFeatureDetail(featureId, activate: false);
            if (announce)
                DiffStatusText.Text = $"Following Skyline: {DescribeFeature(featureId)}"
                    + (_volcanoPoints.Any(p => string.Equals(p.FeatureId, featureId, StringComparison.Ordinal))
                        ? "."
                        : " - not on the plot (no finite fold change or p-value in this contrast).");
        }
        finally
        {
            _volcanoSyncing = false;
        }
    }

    private void ShowFeatureDetail(string featureId, bool activate = true)
    {
        if (_diffDataset is null)
            return;
        var row = Array.IndexOf(_diffDataset.FeatureIds, featureId);
        if (row < 0)
            return;

        // Values and replicate names are collected together so they stay index-aligned: the
        // non-finite cells are skipped, and a name list built separately would silently shift.
        var aVals = new List<double>();
        var aReps = new List<string>();
        foreach (var s in _volcanoGroupA)
        {
            var v = _diffDataset.ExprLog2[row, s];
            if (!double.IsFinite(v))
                continue;
            aVals.Add(v);
            aReps.Add(_diffDataset.SampleIds[s]);
        }

        var bVals = new List<double>();
        var bReps = new List<string>();
        foreach (var s in _volcanoGroupB)
        {
            var v = _diffDataset.ExprLog2[row, s];
            if (!double.IsFinite(v))
                continue;
            bVals.Add(v);
            bReps.Add(_diffDataset.SampleIds[s]);
        }

        var label = _diffLabelById.GetValueOrDefault(featureId, featureId);
        _volcanoRowById.TryGetValue(featureId, out var dr);

        var window = FeatureDetail();

        // An interaction plots both arms against the axis, each with the line of its own modeled
        // change - the two slopes whose difference was tested.
        if (_volcanoInteraction && _volcanoTrendX is { } axisX)
        {
            (List<double> X, List<double> Y, List<string> Reps) Arm(IEnumerable<int> columns)
            {
                var xs = new List<double>();
                var ys = new List<double>();
                var reps = new List<string>();
                foreach (var s in columns)
                {
                    var v = _diffDataset.ExprLog2[row, s];
                    if (!double.IsFinite(v) || s >= axisX.Length || !double.IsFinite(axisX[s]))
                        continue;
                    xs.Add(axisX[s]);
                    ys.Add(v);
                    reps.Add(_diffDataset.SampleIds[s]);
                }
                return (xs, ys, reps);
            }

            var armA = Arm(_volcanoGroupA);
            var armB = Arm(_volcanoGroupB);
            window.ShowInteractionFeature(label, featureId, dr?.LogFc ?? double.NaN, dr?.AdjPValue ?? double.NaN,
                DiffTrendAxis()?.Short is { Length: > 0 } s2 ? s2 : DiffTrendColumn() ?? "axis",
                _diffTrendRange,
                new FeatureDetailWindow.InteractionArm(_volcanoAName, armA.X, armA.Y, armA.Reps, dr?.MeanA ?? double.NaN),
                new FeatureDetailWindow.InteractionArm(_volcanoBName, armB.X, armB.Y, armB.Reps, dr?.MeanB ?? double.NaN));
            PresentFeatureDetail(activate);
            return;
        }

        // A trend has no arms to box, so it gets the trajectory instead: abundance against the
        // trend column, the fitted line, and one faint line per subject where there are subjects.
        if (_volcanoTrendX is { } trendX)
        {
            var xs = new List<double>();
            var ys = new List<double>();
            var reps = new List<string>();
            var subs = new List<string>();
            var subjectLabels = DiffSubjectLabels();
            foreach (var s in _volcanoGroupA)
            {
                var v = _diffDataset.ExprLog2[row, s];
                if (!double.IsFinite(v) || s >= trendX.Length || !double.IsFinite(trendX[s]))
                    continue;
                xs.Add(trendX[s]);
                ys.Add(v);
                reps.Add(_diffDataset.SampleIds[s]);
                subs.Add(subjectLabels is not null && s < subjectLabels.Length
                    ? subjectLabels[s] ?? string.Empty
                    : string.Empty);
            }

            window.ShowTrendFeature(label, featureId, dr?.LogFc ?? double.NaN,
                dr?.AdjPValue ?? double.NaN, _volcanoAName, xs, ys, reps,
                DiffSelectedDesign() == DifferentialDesign.LinearTrendWithinSubject ? subs : null);
        }
        else
        {
            window.ShowFeature(label, featureId, dr?.LogFc ?? double.NaN,
                dr?.AdjPValue ?? double.NaN,
                _volcanoAName, aVals, aReps, _volcanoBName, bVals, bReps);
        }
        PresentFeatureDetail(activate);
    }

    /// <summary>
    /// The one per-feature window, shared by the Volcano and the Dynamic Range pane; created on first
    /// use and forgotten when the user closes it.
    /// </summary>
    private FeatureDetailWindow FeatureDetail()
    {
        if (_featureDetailWindow is null)
        {
            _featureDetailWindow = new FeatureDetailWindow { Owner = this };
            _featureDetailWindow.Closed += (_, _) => _featureDetailWindow = null;
        }
        return _featureDetailWindow;
    }

    /// <summary>
    /// Show the per-feature window, bringing it forward only when <paramref name="activate"/> - a
    /// selection that came from Skyline must not take the focus from Skyline.
    /// </summary>
    private void PresentFeatureDetail(bool activate)
    {
        var window = FeatureDetail();
        window.Show();
        if (activate)
            window.Activate();
    }

    /// <summary>
    /// Draw the volcano. <paramref name="rule"/> is passed in rather than read here, so the points'
    /// coloring, the guide lines and the caller's hit count are one decision made once - and so
    /// this method never touches a WPF control that a worker thread might own.
    /// </summary>
    private void RenderVolcano(DifferentialResult res, SignificanceRule rule)
    {
        DiffPlot.Reset();
        var plt = DiffPlot.Plot;

        var bgX = new List<double>();
        var bgY = new List<double>();
        var sigX = new List<double>();
        var sigY = new List<double>();
        _volcanoPoints = new List<(ScottPlot.Coordinates, string)>(res.Rows.Count);
        _volcanoRowById = new Dictionary<string, DifferentialRow>(StringComparer.Ordinal);
        foreach (var r in res.Rows)
        {
            // The value the rule judges by, which is also what the axis is labeled with - so
            // the cut-off line always sits where the coloring changes. Plotting one p while
            // deciding on the other used to put the line at whatever raw p the weakest surviving
            // hit happened to have: a number that moved with the data and matched nothing the
            // reader could see.
            var y = -Math.Log10(Math.Max(rule.PValueOf(r), 1e-300));
            if (double.IsFinite(r.LogFc) && double.IsFinite(y))
                _volcanoPoints.Add((new ScottPlot.Coordinates(r.LogFc, y), r.FeatureId));
            _volcanoRowById[r.FeatureId] = r;
            if (rule.IsSignificant(r))
            {
                sigX.Add(r.LogFc);
                sigY.Add(y);
            }
            else
            {
                bgX.Add(r.LogFc);
                bgY.Add(y);
            }
        }

        AddMarkers(plt, bgX, bgY, "#b8c4d0", DiffPointSize, "not significant");
        // Hits in their direction's color - red higher in B, blue lower - the colors the Enrichment
        // view's bars use, so the two views of one contrast read the same way. The report's volcano
        // draws its hits through the same helper.
        PlotRenderer.AddVolcanoHits(plt, sigX, sigY, DiffSigPointSize);
        // The guides ARE the rule, read from the same object that colored the points, so the colored
        // region and the lines cannot disagree.
        PlotRenderer.AddVolcanoGuides(plt, rule);

        // Both overlays belong to this Plot instance, so they are recreated with it and must be
        // re-seeded rather than carried over from the previous contrast.
        AddVolcanoOverlays(plt);

        // No legend. The colors mean only "past the lines drawn on the plot", on the side of zero the
        // point sits, and the status line gives the count and the rule; the legend box was the one
        // element that sat on the data.
        // Hidden explicitly: ScottPlot draws one by default for any series with LegendText.
        plt.HideLegend();
        plt.XLabel(DiffXAxisLabel());
        var corrected = DiffSelectedCorrection() != MultipleTesting.None;
        // Name what is actually on the axis - the rule decides, because the reader can now ask for
        // the raw p explicitly. Ties in an adjusted value show up as horizontal bands, which is a
        // property of the step-up transform and not a rendering fault. With Correct = None the
        // adjusted column simply holds the raw p, and calling it adjusted either way would be the
        // plainest kind of mislabeling.
        plt.YLabel(rule.YAxisLabel(corrected));
        PlotRenderer.StyleQcPlot(plt);
        DiffPlot.Refresh();
    }

    /// <summary>
    /// The Volcano's hidden hover readout (ring + text) and its selection ring, seeded anywhere -
    /// they are positioned when something is hovered or selected.
    /// </summary>
    private void AddVolcanoOverlays(ScottPlot.Plot plt)
    {
        var hover = plt.Add.Marker(
            0, 0, ScottPlot.MarkerShape.OpenCircle, DiffPointSize + 11, ScottPlot.Colors.Black);
        hover.IsVisible = false;
        _volcanoHoverMarker = hover;

        var text = plt.Add.Text(" ", 0, 0);
        // 20 to match the QC pane's readout: StyleQcPlot draws tick labels at 24, so a smaller size
        // makes the one piece of text a user leans in to read the smallest on the plot.
        PlotRenderer.StyleTextLabel(text, 20, bold: true);
        text.LabelFontColor = ScottPlot.Colors.Black;
        text.LabelBackgroundColor = ScottPlot.Colors.White.WithAlpha(0.85);
        text.LabelAlignment = ScottPlot.Alignment.LowerLeft;
        text.IsVisible = false;
        _volcanoHoverText = text;

        // Distinguishable from the hover ring at a glance: bigger, thicker, and orange rather than
        // black, because the two can be on screen at the same time. Not red or blue: those are the
        // hits' own colors, and a red ring around a red hit was hard to find.
        var sel = plt.Add.Marker(
            0, 0, ScottPlot.MarkerShape.OpenCircle, DiffSigPointSize + 15,
            ScottPlot.Color.FromHex("#ff7f0e"));
        sel.MarkerLineWidth = 3;
        sel.IsVisible = false;
        _volcanoSelMarker = sel;

        // A re-render is a new contrast, so nothing is selected until the user picks again - and the
        // old id would point into a hit list that no longer contains it. The next poll puts Skyline's
        // selection back on the new plot, without touching the status line.
        _volcanoSelectedId = null;
        _volcanoReringPending = true;
    }

    /// <summary>
    /// Show what the cursor is over: the feature's label plus the gene and protein it belongs to,
    /// which for a peptide is the only place that context appears on this plot.
    /// </summary>
    private void OnDiffPlotMouseMove(object sender, System.Windows.Input.MouseEventArgs e)
    {
        try
        {
            if (_volcanoHoverMarker is null || _volcanoHoverText is null)
                return;
            if (DiffSelectedView() != DiffView.Volcano || _volcanoPoints.Count == 0 || _diffDataset is null)
                return;

            var plt = DiffPlot.Plot;
            var pos = e.GetPosition(DiffPlot);
            var scale = DiffPlot.DisplayScale;
            var idx = QcPlotChrome.NearestPoint(
                _volcanoPoints.Select(pt => plt.GetPixel(pt.Loc)).ToList(),
                new ScottPlot.Pixel(pos.X * scale, pos.Y * scale));

            if (idx >= 0)
            {
                var point = _volcanoPoints[idx];
                _volcanoHoverMarker.Location = point.Loc;
                _volcanoHoverMarker.IsVisible = true;
                _volcanoHoverText.Location = point.Loc;
                _volcanoHoverText.LabelText = DescribeFeature(point.FeatureId);
                _volcanoHoverText.IsVisible = true;
                DiffPlot.Refresh();
            }
            else if (_volcanoHoverMarker.IsVisible)
            {
                _volcanoHoverMarker.IsVisible = false;
                _volcanoHoverText.IsVisible = false;
                DiffPlot.Refresh();
            }
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffPlotMouseMove), ex);
        }
    }

    /// <summary>
    /// One line for a feature: its label, and the gene / protein / sharing behind it. Falls back to
    /// the id when the matrix carried no identity columns, rather than inventing any.
    /// </summary>
    private string DescribeFeature(string featureId)
    {
        var identity = _diffDataset?.IdentityOf(featureId);
        if (identity is not null)
            return identity.Describe();
        return _diffLabelById.GetValueOrDefault(featureId, featureId);
    }

    /// <summary>
    /// Make <paramref name="featureId"/> the selected feature everywhere: the ring on the plot, the
    /// row in the hit table, the per-feature boxplot, and the selection in Skyline.
    /// </summary>
    /// <remarks>
    /// One entry point for both directions deliberately. The grid and the plot each raise an event
    /// when the other drives it, so routing both through here with <see cref="_volcanoSyncing"/> set
    /// is what stops a click echoing back and forth - each echo would otherwise re-issue the Skyline
    /// RPC and reopen the detail window.
    /// </remarks>
    private void SelectVolcanoFeature(string featureId)
    {
        if (_volcanoSyncing)
            return;

        _volcanoSyncing = true;
        try
        {
            _volcanoSelectedId = featureId;
            HighlightVolcanoPoint(featureId);
            HighlightGridRow(featureId);
            ShowFeatureDetail(featureId);
            SelectFeatureInSkyline(featureId);
        }
        finally
        {
            _volcanoSyncing = false;
        }
    }

    /// <summary>Move the selection ring onto a feature's point, or hide it if it has none plotted.</summary>
    private void HighlightVolcanoPoint(string featureId)
    {
        if (_volcanoSelMarker is null)
            return;

        foreach (var (loc, id) in _volcanoPoints)
        {
            if (!string.Equals(id, featureId, StringComparison.Ordinal))
                continue;
            _volcanoSelMarker.Location = loc;
            _volcanoSelMarker.IsVisible = true;
            BringIntoView(loc);
            DiffPlot.Refresh();
            return;
        }

        // A feature with a non-finite fold change or p-value is in the table but not on the plot.
        _volcanoSelMarker.IsVisible = false;
        DiffPlot.Refresh();
    }

    /// <summary>
    /// Pan the Volcano so a selected point is actually on screen, keeping the current zoom.
    /// </summary>
    /// <remarks>
    /// Selecting from the hit table can name a point that is outside the view - the table is ranked
    /// by significance and is not affected by zooming, so after zooming into one corner most rows
    /// refer to points that are not visible. Ringing one of those rings nothing the user can see,
    /// which looks identical to the selection having failed.
    /// <para>A minimal pan rather than a re-fit or a re-center: the zoom the user chose is
    /// deliberate, and re-centering on every off-screen pick makes the plot jump further than it
    /// needs to. The point is brought just inside the edge it was past, with a margin so it does not
    /// sit under the axis.</para>
    /// </remarks>
    private void BringIntoView(ScottPlot.Coordinates loc)
    {
        var plt = DiffPlot.Plot;
        var limits = plt.Axes.GetLimits();
        var xSpan = limits.Right - limits.Left;
        var ySpan = limits.Top - limits.Bottom;
        if (!(xSpan > 0) || !(ySpan > 0))
            return; // an unrendered plot has no meaningful limits to preserve

        const double marginFraction = 0.08;
        var xMargin = xSpan * marginFraction;
        var yMargin = ySpan * marginFraction;

        var dx = 0.0;
        if (loc.X < limits.Left + xMargin)
            dx = loc.X - (limits.Left + xMargin);
        else if (loc.X > limits.Right - xMargin)
            dx = loc.X - (limits.Right - xMargin);

        var dy = 0.0;
        if (loc.Y < limits.Bottom + yMargin)
            dy = loc.Y - (limits.Bottom + yMargin);
        else if (loc.Y > limits.Top - yMargin)
            dy = loc.Y - (limits.Top - yMargin);

        if (dx == 0 && dy == 0)
            return; // already comfortably in view: leave the axes exactly as the user set them

        plt.Axes.SetLimits(
            limits.Left + dx, limits.Right + dx,
            limits.Bottom + dy, limits.Top + dy);
    }

    /// <summary>Select a feature's row in the hit table and scroll it into view.</summary>
    private void HighlightGridRow(string featureId)
    {
        if (DiffGrid.ItemsSource is not IEnumerable<VolcanoRow> rows)
            return;

        var row = rows.FirstOrDefault(r => string.Equals(r.FeatureId, featureId, StringComparison.Ordinal));
        if (row is null)
            return;

        DiffGrid.SelectedItem = row;
        DiffGrid.ScrollIntoView(row);
    }

    private void RenderDetection(IReadOnlyList<DetectionRow> rows, SignificanceRule rule, bool corrected)
    {
        DiffPlot.Reset();
        var plt = DiffPlot.Plot;

        var bgX = new List<double>();
        var bgY = new List<double>();
        var sigX = new List<double>();
        var sigY = new List<double>();
        foreach (var r in rows)
        {
            // Judge and plot the SAME p the rule uses (raw or adjusted), so the axis label, the
            // threshold line and the coloring all agree - matching the Volcano. The effect-size cut
            // does not apply here: a detection effect is a rate difference, not a log2 fold change.
            var p = rule.UseAdjusted ? r.Q : r.P;
            if (!double.IsFinite(p))
                continue;
            var x = r.RateB - r.RateA;
            var y = -Math.Log10(Math.Max(p, 1e-300));
            if (p < rule.PThreshold)
            {
                sigX.Add(x);
                sigY.Add(y);
            }
            else
            {
                bgX.Add(x);
                bgY.Add(y);
            }
        }

        AddMarkers(plt, bgX, bgY, "#b8c4d0", DiffPointSize, "not significant");
        PlotRenderer.AddVolcanoHits(plt, sigX, sigY, DiffSigPointSize); // by direction, as the Volcano
        PlotRenderer.AddVolcanoGuides(plt, rule.PThreshold, 0.0);
        plt.HideLegend(); // as on the Volcano: the lines and the status line say what the colors mean
        plt.XLabel("detection rate difference (B - A)");
        plt.YLabel(rule.YAxisLabel(corrected));
        PlotRenderer.StyleQcPlot(plt);
        DiffPlot.Refresh();
    }

    private static void AddMarkers(ScottPlot.Plot plt, List<double> xs, List<double> ys, string hex,
        float size, string? legend)
    {
        if (xs.Count == 0)
            return;
        var m = plt.Add.Markers(xs.ToArray(), ys.ToArray());
        m.Color = ScottPlot.Color.FromHex(hex);
        m.MarkerSize = size;
        if (legend is not null)
            m.LegendText = legend;
    }
}
