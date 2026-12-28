using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using ScottPlot;
using SkylinePrism.Core.Config;
using SkylinePrism.Core.DifferentialAnalysis;
using SkylinePrism.Core.IO;
using SkylinePrism.Core.Pipeline;
using SkylinePrism.Core.Parsimony;
using SkylinePrism.Core.Qc;
using SkylinePrism.Core.Rollup;
using SkylinePrism.Core.Visualization;
using SkylinePrism.Skyline;

namespace SkylinePrism.App;

/// <summary>
/// The "Dynamic Range" tab: log10 abundance against abundance rank - Skyline's Relative Abundance shape -
/// over the CORRECTED PRISM matrices. Clicking a point selects that protein/peptide in the Skyline
/// document tree; user-defined protein lists highlight sets of interest in their own colors.
/// </summary>
public partial class MainWindow
{
    private bool _rangeLoaded;
    private bool _suppressRangeRender;

    /// <summary>
    /// A load or a re-rollup is running. Re-entry is not merely wasteful here: a second recompute would
    /// race the first to assign <see cref="_rangeEntries"/>, and the loser's plot could land last.
    /// </summary>
    private bool _rangeBusy;

    /// <summary>
    /// Whether the tab has ever been shown, i.e. whether a level change is a real user action rather
    /// than the combo being populated at startup.
    /// <para>
    /// Kept separate from <see cref="_rangeLoaded"/> deliberately. Gating the level-change handler on
    /// "a load succeeded" meant that once a load FAILED, switching level did nothing at all - the
    /// handler returned before reloading and the previous level's error stayed on screen, so the
    /// only way out was to leave the tab and come back.
    /// </para>
    /// </summary>
    private bool _rangeTabShown;
    private string? _rangeOutputDir;
    private List<AbundanceEntry> _rangeEntries = new();
    private List<string> _rangeSampleColumns = new();
    private ProteinListSet _proteinLists = ProteinListSet.Load();

    // Points as plotted, for the click hit-test, plus what is currently labeled.
    private List<AbundanceEntry> _rangePlotted = new();
    private AbundanceEntry? _rangeSelected;

    /// <summary>
    /// Whether to label the element selected in Skyline. Independent of the protein lists: which
    /// LISTS are labeled is each list's own <c>ShowLabels</c>, set in the Protein lists editor.
    /// </summary>
    private bool _rangeLabelSelection;

    // ---------------------------------------------------------------- follow Skyline's selection
    //
    // The other direction: picking a protein or peptide in Skyline highlights it here, and on the
    // Volcano. SkylineSelectionFollower does the polling for both; each pane only says what to ask
    // for and what to do with the answer (PrepareRangeFollow, PrepareVolcanoFollow).
    private System.Windows.Threading.DispatcherTimer? _followTimer;
    private SkylineSelectionFollower? _follower;
    private string? _rangeFollowedLocator;
    private Dictionary<string, AbundanceEntry>? _rangeEntryByLocator;
    private AbundanceLevel _rangeEntryByLocatorLevel = AbundanceLevel.Protein;

    private static readonly TimeSpan FollowInterval = TimeSpan.FromMilliseconds(750);

    /// <summary>
    /// Start/stop following Skyline's selection as a pane comes into and out of view. One timer
    /// serves every pane that follows it, since only one is ever on screen.
    /// </summary>
    private void SetSkylineFollow(VizPane? pane)
    {
        Func<SkylineSelectionFollower.Poll?>? prepare = pane switch
        {
            _ when !VizNavigation.ShouldFollowSkylineSelection(pane) => null,
            VizPane.DynamicRange => PrepareRangeFollow,
            VizPane.Differential => PrepareVolcanoFollow,
            _ => null,
        };
        if (prepare is null || _session is null) // standalone: nothing to follow
        {
            _follower?.Follow(null);
            _followTimer?.Stop();
            return;
        }

        if (_follower is null)
        {
            var session = _session;
            _follower = new SkylineSelectionFollower(
                elementType => session.Execute(c => c.GetSelectedElementLocator(elementType)),
                App.WriteLog,
                Log);
        }
        _follower.Follow(prepare);

        if (_followTimer is null)
        {
            _followTimer = new System.Windows.Threading.DispatcherTimer { Interval = FollowInterval };
            _followTimer.Tick += (_, _) => OnFollowTick();
        }
        _followTimer.Start();
    }

    /// <summary>One tick: poll, and stop the timer once the follower has given up.</summary>
    private async void OnFollowTick()
    {
        // async void on a timer: PollOnceAsync never throws, and this catches anyway, because an
        // exception escaping here is an error dialog every 750 ms until the tool is killed.
        try
        {
            if (_follower is null)
                return;
            await _follower.PollOnceAsync();
            if (_follower.Stopped)
                _followTimer?.Stop();
        }
        catch (Exception ex)
        {
            App.WriteLog("Following Skyline's selection failed: " + ex);
            _followTimer?.Stop();
        }
    }

    /// <summary>
    /// The Dynamic Range pane's side of a poll, on the UI thread: what to ask Skyline for at the
    /// plotted level, and the entries to resolve against, captured here so the worker never reads
    /// a control. Null while nothing is plotted.
    /// </summary>
    private SkylineSelectionFollower.Poll? PrepareRangeFollow()
    {
        if (!_rangeLoaded || _rangeEntries.Count == 0)
            return null;
        var level = RangeLevel;
        var entries = _rangeEntries;
        return new SkylineSelectionFollower.Poll(
            level == AbundanceLevel.Protein ? "MoleculeGroup" : "Molecule",
            locator => FindEntryByLocator(locator, level, entries),
            (locator, item) => ApplyRangeFollow(locator, item as AbundanceEntry, level, entries));
    }

    /// <summary>Highlight what Skyline has selected, when it has changed.</summary>
    private void ApplyRangeFollow(
        string locator, AbundanceEntry? entry, AbundanceLevel level, List<AbundanceEntry> entries)
    {
        if (locator == _rangeFollowedLocator)
            return;
        _rangeFollowedLocator = locator;

        // Level or data may have changed while the call was in flight.
        if (RangeLevel != level || !_rangeLoaded || !ReferenceEquals(entries, _rangeEntries))
            return;
        if (entry is null || ReferenceEquals(entry, _rangeSelected))
            return;

        _rangeSelected = entry;
        RenderDynamicRange();
        RangeStatusText.Text =
            $"Following Skyline: {entry.Label} (rank {entry.Rank:N0}, "
            + $"log10 {entry.Log10Abundance:0.00}){DescribeProteins(entry)}";
        // Redraws the detail window if it is open; never opens or raises it from here.
        ShowRangeFeatureDetail(entry, activate: false);
    }

    /// <summary>
    /// The plotted point a Skyline locator refers to. Built by resolving every entry through the same
    /// locator map a click uses, so the two directions agree by construction rather than by two
    /// separate pieces of string matching.
    /// </summary>
    private AbundanceEntry? FindEntryByLocator(
        string locator, AbundanceLevel level, List<AbundanceEntry> entries)
    {
        // Called from the poll's worker thread while a click may be resolving on the UI thread, and
        // both go through the same lazily-built locator map. The lock is taken per entry rather than
        // around the whole build, so a click is never held up for the length of it.
        Dictionary<string, AbundanceEntry>? index;
        lock (_locatorLock)
            index = _rangeEntryByLocatorLevel == level ? _rangeEntryByLocator : null;

        if (index is null)
        {
            index = new Dictionary<string, AbundanceEntry>(StringComparer.OrdinalIgnoreCase);
            foreach (var entry in entries)
            {
                string? entryLocator;
                bool unavailable;
                lock (_locatorLock)
                    entryLocator = ResolveLocator(entry, level, out _, out unavailable);
                if (unavailable)
                    return null; // could not read the tree; do not cache a half-built index
                if (entryLocator is not null)
                    index.TryAdd(entryLocator, entry); // first wins, as the forward map does
            }
            lock (_locatorLock)
            {
                // Only if the entries are still the plotted ones; a reload cleared the index meanwhile.
                if (ReferenceEquals(entries, _rangeEntries))
                {
                    _rangeEntryByLocator = index;
                    _rangeEntryByLocatorLevel = level;
                }
            }
        }
        return index.TryGetValue(locator, out var hit) ? hit : null;
    }

    /// <summary>Guards the locator map and its reverse index, which the click and the poll share.</summary>
    private readonly object _locatorLock = new();

    /// <summary>
    /// The rollup that produced the matrix now plotted, read from the run's own parameters.json (null
    /// when the directory has none, or it cannot be read - the plot still draws, it just cannot name the
    /// method). Cached per directory: this is read on every redraw, and a redraw is a mouse move away.
    /// </summary>
    private PrismConfig? RangeRunConfig(string outputDir)
    {
        if (string.Equals(_rangeConfigDir, outputDir, StringComparison.OrdinalIgnoreCase))
            return _rangeConfig;
        _rangeConfigDir = outputDir;
        _rangeConfig = null;
        try
        {
            var path = Path.Combine(outputDir, "parameters.json");
            if (File.Exists(path))
                _rangeConfig = Provenance.LoadConfig(path);
        }
        catch
        {
            // A truncated or hand-made parameters.json must not take the plot down with it.
        }
        return _rangeConfig;
    }

    private string? _rangeConfigDir;
    private PrismConfig? _rangeConfig;

    /// <summary>
    /// The rollup method behind the plotted values: the protein rollup at protein level, the transition
    /// rollup at peptide level. Empty when the run recorded none.
    /// <para>
    /// The level is a parameter rather than a read of <see cref="RangeLevel"/> because this runs on the
    /// worker thread that computes the entries, where touching a WPF control throws.
    /// </para>
    /// </summary>
    private string RangeRollupMethod(string outputDir, AbundanceLevel level)
    {
        var config = RangeRunConfig(outputDir);
        if (config is null)
            return "";
        return (level == AbundanceLevel.Protein
            ? config.ProteinRollup.Method
            : config.TransitionRollup.Method) ?? "";
    }

    /// <summary>
    /// The y-axis label: what is plotted, in the two words it takes.
    /// </summary>
    /// <remarks>
    /// <para>It used to read <c>Log10 abundance (sum)</c>, where the parenthesis named the ROLLUP -
    /// how peptides were combined into a protein - and a reader reasonably took it for the quantity
    /// on the axis. The quantity is the MEAN across the selected replicates of whatever that rollup
    /// produced, and the label said nothing about the mean at all.</para>
    ///
    /// <para>That is the difference that sends someone to Skyline's relative-abundance view
    /// wondering why the numbers sit a replicate count apart: Skyline sums across replicates, this
    /// averages. Both are defensible - a sum scales with how many replicates happened to be
    /// acquired, a mean does not - and the axis now says which one it is rather than leaving it to
    /// the status bar, which does not travel with a copied image.</para>
    ///
    /// <para>Singular when one replicate is selected, where a mean of one thing is just the thing.</para>
    ///
    /// <para>The parenthesis names the method alone - "(median polish)", not "(median_polish
    /// rollup)". The longer form was clipped mid-word on the vertical axis of a normal-height pane,
    /// and the word added nothing a reader of this plot did not know; the status line, which has
    /// room, keeps it. The config spelling's underscore becomes a space, since this is prose.</para>
    /// </remarks>
    internal static string RangeYLabel(string rollup, int replicates)
    {
        var mean = replicates > 1 ? "mean " : "";
        return rollup.Length > 0
            ? $"Log10 {mean}abundance ({RollupDisplayName(rollup)})"
            : $"Log10 {mean}abundance";
    }

    /// <summary>The config spelling of a rollup method as prose: "median_polish" reads "median polish".</summary>
    internal static string RollupDisplayName(string rollup) => rollup.Replace('_', ' ');

    /// <summary>
    /// What that method's numbers ARE, in one clause - the thing worth knowing before comparing this
    /// plot against Skyline's relative-abundance view, which sums peak areas.
    /// <para>
    /// The distinction is not cosmetic. A summing rollup scales with how many peptides a protein has;
    /// median polish estimates the level of a typical one and does not. On a real cohort that reordered
    /// the top of the plot - C4A (121 peptides) leads Skyline's summed view and sits below ITIH2
    /// (44 peptides) here - and neither is wrong, they are different quantities.
    /// </para>
    /// </summary>
    internal static string RollupMeaning(string method) => method.ToLowerInvariant() switch
    {
        "median_polish" => "a typical peptide's level, not a sum - so it does not scale with peptide count",
        "sum" => "summed over the level below, so it scales with how many were measured",
        "topn" => "summed over the top few only, so it is a partial total",
        "maxlfq" => "a ratio-based level, not a sum",
        "ibaq" => "divided by the theoretical peptide count - the one method meant for comparing proteins",
        "consensus" => "an inverse-variance weighted level, not a sum",
        "library_assist" => "a library-scaled level, not a sum",
        _ => "",
    };

    private AbundanceLevel RangeLevel =>
        ComboText(RangeLevelCombo, "Protein").StartsWith("Pep", StringComparison.OrdinalIgnoreCase)
            ? AbundanceLevel.Peptide
            : AbundanceLevel.Protein;

    /// <summary>
    /// The rollup picker's entries, in the combo's own order. The first is null - "As run", which reads
    /// corrected_proteins.parquet rather than recomputing anything.
    /// </summary>
    private static readonly ProteinRollupMethod?[] RangeRollupChoices =
    {
        null,
        ProteinRollupMethod.Sum,
        ProteinRollupMethod.MedianPolish,
        ProteinRollupMethod.TopN,
        ProteinRollupMethod.MaxLfq,
        ProteinRollupMethod.Ibaq,
    };

    /// <summary>
    /// Which rollup to recompute, or null to plot the run's own protein matrix. Always null at peptide
    /// level: there is no protein rollup below a peptide, and re-rolling transitions would need the
    /// merged report rather than an output file.
    /// </summary>
    private ProteinRollupMethod? RangeRollupOverride
    {
        get
        {
            if (RangeLevel != AbundanceLevel.Protein || RangeRollupCombo is null)
                return null;
            var i = RangeRollupCombo.SelectedIndex;
            return i > 0 && i < RangeRollupChoices.Length ? RangeRollupChoices[i] : null;
        }
    }

    /// <summary>The method name as the config spells it, for the axis label and the status line.</summary>
    private static string RollupConfigName(ProteinRollupMethod method) => method switch
    {
        ProteinRollupMethod.MedianPolish => "median_polish",
        ProteinRollupMethod.Sum => "sum",
        ProteinRollupMethod.TopN => "topn",
        ProteinRollupMethod.MaxLfq => "maxlfq",
        ProteinRollupMethod.Ibaq => "ibaq",
        _ => method.ToString().ToLowerInvariant(),
    };

    /// <summary>
    /// Grey the rollup picker out at peptide level rather than hiding it, so it does not appear and
    /// disappear as the level changes - and say why in the tooltip, which is the only place there is
    /// room. Every control that would start a competing computation is disabled while one is running:
    /// a change made mid-flight would otherwise be dropped on the floor by the re-entry guard, leaving
    /// a combo showing a method the plot is not.
    /// </summary>
    private void UpdateRangeRollupEnabled()
    {
        if (RangeRollupCombo is null || RangeRollupLabel is null)
            return;
        var protein = RangeLevel == AbundanceLevel.Protein;
        RangeRollupCombo.IsEnabled = protein && !_rangeBusy;
        RangeRollupLabel.Opacity = protein ? 1.0 : 0.5;
        if (RangeLevelCombo is not null)
            RangeLevelCombo.IsEnabled = !_rangeBusy;
        if (RangeSampleCombo is not null)
            RangeSampleCombo.IsEnabled = !_rangeBusy;
        if (RangeReloadButton is not null)
            RangeReloadButton.IsEnabled = !_rangeBusy;
    }

    /// <summary>
    /// The theoretical peptide counts iBAQ divides by, cached against the FASTA they came from. Digesting
    /// a whole proteome takes seconds, and the picker invites flipping back and forth.
    /// </summary>
    private string? _rangeIbaqKey;
    private IReadOnlyDictionary<string, int>? _rangeIbaqCounts;

    /// <summary>
    /// Theoretical counts for an iBAQ view, or null when the run recorded no FASTA. Null is not a
    /// failure: the rollup falls back to observed peptide counts, which the status line then says,
    /// because that is a materially different quantity from a real iBAQ.
    /// </summary>
    private IReadOnlyDictionary<string, int>? IbaqCounts(
        string outputDir, ParquetTable peptides, CancellationToken cancellationToken)
    {
        var config = RangeRunConfig(outputDir);
        var fasta = config?.ProteinRollup.Ibaq.FastaPath ?? config?.Parsimony.FastaPath;
        if (string.IsNullOrWhiteSpace(fasta) || !File.Exists(fasta))
            return null;

        var ibaq = config!.ProteinRollup.Ibaq;
        var key = string.Join("|", fasta, ibaq.Enzyme, ibaq.MissedCleavages, ibaq.MinPeptideLength,
            ibaq.MaxPeptideLength);
        if (_rangeIbaqKey == key && _rangeIbaqCounts is not null)
            return _rangeIbaqCounts;

        cancellationToken.ThrowIfCancellationRequested();
        var counts = FastaParser.GetTheoreticalPeptideCounts(
            fasta!, DynamicRangeRollup.LeadingProteins(peptides), ibaq.Enzyme, ibaq.MissedCleavages,
            ibaq.MinPeptideLength, ibaq.MaxPeptideLength);
        _rangeIbaqKey = key;
        _rangeIbaqCounts = counts;
        return counts;
    }

    /// <summary>What the last computed view actually was, for the axis label and the status line.</summary>
    private string _rangeRollupShown = "";
    private string _rangeRollupNote = "";

    private void InvalidateDynamicRange()
    {
        _rangeLoaded = false;
        _rangeEntries = new List<AbundanceEntry>();
        _rangePlotted = new List<AbundanceEntry>();
        _rangeSelected = null;
        // The locator index is keyed to the entries it was built from.
        _rangeEntryByLocator = null;
        _rangeFollowedLocator = null;
    }

    private async void OnRangeReload(object sender, RoutedEventArgs e)
    {
        try
        {
            InvalidateDynamicRange();
            await LoadDynamicRangeAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnRangeReload), ex);
        }
    }

    private async void OnRangeLevelChanged(object sender, SelectionChangedEventArgs e)
    {
        try
        {
            // Not gated on a successful previous load: switching level after a failure has to try the
            // other level, which is the natural way out of an error.
            // IsInitialized: XAML preselects this combo, so this also runs once during
            // InitializeComponent, when controls declared later do not exist yet.
            if (!IsInitialized || _suppressRangeRender || !_rangeTabShown)
                return;
            UpdateRangeRollupEnabled();
            await LoadDynamicRangeAsync(force: true);
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnRangeLevelChanged), ex);
        }
    }

    private async void OnRangeRollupChanged(object sender, SelectionChangedEventArgs e)
    {
        try
        {
            if (!IsInitialized || _suppressRangeRender || !_rangeTabShown)
                return;
            // Recomputing changes every abundance, so the ranking moves and the plot must be rebuilt
            // from the file - a re-render of the existing entries would show the old method's numbers
            // under the new method's label.
            await LoadDynamicRangeAsync(force: true);
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnRangeRollupChanged), ex);
        }
    }

    /// <summary>
    /// Read the corrected matrix for the current level and rank it. Parquet I/O runs off the UI thread;
    /// these files are small compared with the merged report but can still sit on a slow share.
    /// <para>
    /// Under a rollup override the file read is the PEPTIDE matrix, whatever the level combo says, and
    /// the protein rows are recomputed from it - see <see cref="ComputeRangeEntries"/>.
    /// </para>
    /// </summary>
    private async Task LoadDynamicRangeAsync(bool force = false)
    {
        var outputDir = OutputDirBox.Text?.Trim();
        if (string.IsNullOrWhiteSpace(outputDir))
        {
            ShowRangeMessage("Set an output directory to plot its corrected abundances.");
            return;
        }

        var level = RangeLevel;
        var rollup = RangeRollupOverride;
        // A recomputed protein view is built from the peptide matrix, so that is the file that has to
        // exist - and the message when it does not has to name it, or it points at the wrong problem.
        var fileName = level == AbundanceLevel.Peptide || rollup is not null
            ? "corrected_peptides"
            : "corrected_proteins";
        var path = CorrectedMatrixPath(outputDir, fileName);
        if (path is null)
        {
            _rangeLoaded = false;
            // Distinguish "nothing here" from "here, but written as CSV" - the pipeline honours
            // output.format, and this tab reads parquet.
            var textForm = new[] { ".csv", ".tsv" }
                .Select(ext => Path.Combine(outputDir, fileName + ext))
                .FirstOrDefault(File.Exists);
            ShowRangeMessage(textForm is not null
                ? $"{Path.GetFileName(textForm)} is not parquet. This plot reads the parquet matrices - "
                  + "re-run with output.format: parquet."
                : rollup is not null
                    ? $"No {fileName}.parquet in the output directory. A recomputed rollup is built from "
                      + "the peptide matrix, so that file has to be there - re-run PRISM, or switch the "
                      + "rollup back to 'As run' to read the protein matrix instead."
                    : $"No {fileName}.parquet in the output directory. Run PRISM, or point the output "
                      + "directory at a previous run.");
            return;
        }
        if (_rangeLoaded && !force && string.Equals(_rangeOutputDir, outputDir, StringComparison.OrdinalIgnoreCase))
            return;

        await RunRangeComputation(
            outputDir, level, rollup, path, chosen: null,
            starting: "Reading " + Path.GetFileName(path) + "...",
            apply: result =>
            {
                _rangeOutputDir = outputDir;
                _rangeSampleColumns = result.Samples;
                PopulateRangeSamples(result.Samples);
            });
    }

    /// <summary>
    /// Run one computation off the UI thread, with the progress bar up and the pickers disabled, and
    /// apply the result. The two callers differ only in whether the replicate picker is rebuilt.
    /// </summary>
    private async Task RunRangeComputation(
        string outputDir, AbundanceLevel level, ProteinRollupMethod? rollup, string path,
        IReadOnlyList<string>? chosen, string starting, Action<RangeResult> apply)
    {
        if (_rangeBusy)
            return;
        _rangeBusy = true;
        UpdateRangeRollupEnabled();
        RangeStatusText.Text = starting;
        // Determinate only where there is something to count. Reading and ranking a matrix reports
        // nothing, and a bar frozen at 0% reads as a hang - the very thing it is here to prevent.
        RangeProgress.IsIndeterminate = rollup is null;
        RangeProgress.Value = 0;
        RangeProgress.Visibility = Visibility.Visible;
        try
        {
            var progress = new Progress<double>(v => RangeProgress.Value = v);
            var result = await Task.Run(
                () => ComputeRangeEntries(outputDir, level, rollup, path, chosen, progress));

            _rangeEntries = result.Entries;
            _rangeEntryByLocator = null; // new entry objects, so the locator index is stale
            _rangeRollupShown = result.RollupShown;
            _rangeRollupNote = result.Note;
            _rangeLoaded = true;
            apply(result);
            RenderDynamicRange();
        }
        catch (Exception ex)
        {
            _rangeLoaded = false;
            App.WriteLog("Dynamic range load failed: " + ex);
            ShowRangeMessage("Could not read the corrected matrix: " + ex.Message);
        }
        finally
        {
            _rangeBusy = false;
            RangeProgress.Visibility = Visibility.Collapsed;
            RangeProgress.IsIndeterminate = false;
            UpdateRangeRollupEnabled();
        }
    }

    private sealed record RangeResult(
        List<AbundanceEntry> Entries, List<string> Samples, string RollupShown, string Note);

    /// <summary>
    /// The worker-thread half: read the parquet and produce ranked entries, either straight from the
    /// run's own matrix or re-rolled from the peptide matrix under <paramref name="rollup"/>.
    /// </summary>
    private RangeResult ComputeRangeEntries(
        string outputDir, AbundanceLevel level, ProteinRollupMethod? rollup, string path,
        IReadOnlyList<string>? chosen, IProgress<double> progress)
    {
        var table = ParquetTable.Load(path);

        if (rollup is null)
        {
            var cols = DynamicRange.SampleColumns(table, level);
            var use = chosen is { Count: > 0 } ? chosen : cols;
            return new RangeResult(
                DynamicRange.Compute(table, level, use), cols, RangeRollupMethod(outputDir, level), "");
        }

        if (!DynamicRangeRollup.CanRecompute(table))
        {
            throw new InvalidOperationException(
                "corrected_peptides.parquet has no protein_group column, so it cannot be rolled up to "
                + "proteins. Re-run PRISM, or switch the rollup back to 'As run'.");
        }

        var sampleCols = DynamicRange.SampleColumns(table, AbundanceLevel.Peptide);
        var config = RangeRunConfig(outputDir);
        IReadOnlyDictionary<string, int>? counts = null;
        var note = "recomputed from corrected_peptides";
        if (rollup == ProteinRollupMethod.Ibaq)
        {
            counts = IbaqCounts(outputDir, table, CancellationToken.None);
            note += counts is null
                ? "; NO FASTA, so iBAQ divides by the OBSERVED peptide count - not a real iBAQ"
                : $"; {counts.Count:N0} theoretical peptide counts";
        }

        var options = new DynamicRangeRollupOptions
        {
            Method = rollup.Value,
            // The run's own thresholds, so the only thing that changes between choices is the method.
            MinPeptides = config?.ProteinRollup.MinPeptides ?? 3,
            TopN = config?.ProteinRollup.Topn.N ?? 3,
            TopNSelection = config?.ProteinRollup.Topn.Selection ?? "median_abundance",
            TheoreticalCounts = counts,
        };
        var entries = DynamicRangeRollup.Recompute(
            table, options, chosen is { Count: > 0 } ? chosen : sampleCols, progress);
        return new RangeResult(entries, sampleCols, RollupConfigName(rollup.Value), note);
    }

    // Replicate picker: same checkbox-combo pattern as the QC tab's group filter; none ticked = All.
    private List<QcGroupValue> _rangeSampleValues = new();

    private void PopulateRangeSamples(IReadOnlyList<string> samples)
    {
        _suppressRangeRender = true;
        try
        {
            // Carry the ticks across the rebuild. Switching rollup or level reloads the picker, and
            // silently reverting to "All replicates" would change the plot for a reason the user did
            // not ask for and cannot see.
            var ticked = _rangeSampleValues.Where(v => v.IsSelected).Select(v => v.Name)
                .ToHashSet(StringComparer.Ordinal);
            var display = StripSharedBatchSuffix(samples.ToList(), samples.ToList());
            _rangeSampleValues = samples
                .Select((s, i) => new QcGroupValue
                {
                    Name = display[i],
                    IsSelected = ticked.Contains(display[i]),
                    Changed = OnRangeSampleToggled,
                })
                .ToList();
            RangeSampleCombo.ItemsSource = _rangeSampleValues;
            UpdateRangeSampleSummary();
        }
        finally
        {
            _suppressRangeRender = false;
        }
    }

    private void OnRangeSampleToggled()
    {
        UpdateRangeSampleSummary();
        if (_suppressRangeRender)
            return;
        // Averaging over a different replicate set changes every abundance, so recompute rather than
        // re-draw: the ranking itself moves.
        RecomputeForSelectedSamples();
    }

    private void UpdateRangeSampleSummary()
    {
        if (RangeSampleCombo is null)
            return;
        var selected = _rangeSampleValues.Where(v => v.IsSelected).Select(v => v.Name).ToList();
        RangeSampleCombo.Text = selected.Count == 0
            ? "All replicates"
            : QcGroupFilter.Summarize(selected, _rangeSampleValues.Count);
    }

    private async void RecomputeForSelectedSamples()
    {
        // async void: nothing can catch what escapes this, so it catches its own.
        try
        {
            if (!_rangeLoaded || _rangeOutputDir is null)
                return;
            var level = RangeLevel;
            var rollup = RangeRollupOverride;
            var chosen = Enumerable.Range(0, _rangeSampleValues.Count)
                .Where(i => _rangeSampleValues[i].IsSelected)
                .Select(i => _rangeSampleColumns[i])
                .ToList();
            var fileName = level == AbundanceLevel.Peptide || rollup is not null
                ? "corrected_peptides"
                : "corrected_proteins";
            var path = CorrectedMatrixPath(_rangeOutputDir, fileName);
            if (path is null)
                return;

            // The replicate picker is NOT rebuilt here - it is what the user just changed.
            await RunRangeComputation(
                _rangeOutputDir, level, rollup, path, chosen,
                starting: "Recomputing...", apply: _ => { });
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(RecomputeForSelectedSamples), ex);
        }
    }

    private void RenderDynamicRange()
    {
        if (_rangeEntries.Count == 0)
        {
            ShowRangeMessage("No abundances to plot.");
            return;
        }

        RangePlot.Reset();
        var plt = RangePlot.Plot;

        // Split into the grey background and one group per visible protein list.
        var matcher = _proteinLists.BuildMatcher();
        var byList = new Dictionary<ProteinList, List<AbundanceEntry>>();
        var background = new List<AbundanceEntry>();
        foreach (var entry in _rangeEntries)
        {
            var list = matcher.Match(entry);
            if (list is null)
            {
                background.Add(entry);
                continue;
            }
            if (!byList.TryGetValue(list, out var bucket))
                byList[list] = bucket = new List<AbundanceEntry>();
            bucket.Add(entry);
        }

        var highlights = matcher.Lists
            .Where(byList.ContainsKey)
            .Select(l => (l.Name, l.ColorHex, (IReadOnlyList<AbundanceEntry>)byList[l]))
            .ToList();

        // On the y axis, not just the status line: the axis travels with the image when the plot is
        // copied into a slide or a paper, and "log10 abundance" alone does not say abundance OF WHAT.
        var rollup = _rangeRollupShown;
        // Sized as Skyline sizes its Relative Abundance points, by the pane being drawn on - in
        // device-independent pixels and capped, because nothing else on a ScottPlot WPF plot scales
        // with the display (see InteractivePointPixels). It is the pane's size at render time; a
        // window resize keeps it until the next render, which any control change triggers.
        var pointSize = PlotRenderer.InteractivePointPixels(RangePlot.ActualWidth, RangePlot.ActualHeight);
        PlotRenderer.DrawDynamicRange(
            plt, background, highlights,
            yLabel: RangeYLabel(rollup, SelectedReplicateCount()),
            xLabel: RangeLevel == AbundanceLevel.Protein ? "Protein rank" : "Peptide rank",
            pointSize: pointSize);

        AddRangeLabels(plt, matcher, byList, pointSize);
        BuildRangeMenu();
        RangePlot.Refresh();
        _rangePlotted = _rangeEntries;

        var matched = byList.Sum(kv => kv.Value.Count);
        RangeStatusText.Text =
            $"{_rangeEntries.Count:N0} {(RangeLevel == AbundanceLevel.Protein ? "protein groups" : "peptides")}; "
            + $"{_rangeEntries[^1].Log10Abundance:0.#}-{_rangeEntries[0].Log10Abundance:0.#} log10 "
            + $"({_rangeEntries[0].Log10Abundance - _rangeEntries[^1].Log10Abundance:0.#} orders of magnitude); "
            + $"averaged over {SelectedReplicateCount():N0} replicate(s)"
            + (rollup.Length > 0
                ? $"; {RollupDisplayName(rollup)} rollup"
                  + (RollupMeaning(rollup) is { Length: > 0 } meaning ? $" - {meaning}" : "")
                : "")
            + TransitionsUsed(_rangeOutputDir)
            + (_rangeRollupNote.Length > 0 ? $" [{_rangeRollupNote}]" : "")
            + (matched > 0 ? $"; {matched:N0} in {highlights.Count} list(s)" : "");
    }

    /// <summary>
    /// Which transitions the abundances were built from, for the status line.
    /// </summary>
    /// <remarks>
    /// <para>The one thing that makes this plot comparable to Skyline's relative-abundance view, and
    /// the one thing neither plot showed. Skyline's peptide quantification settings choose the MS
    /// level too - "All" there means <c>MsLevel == null</c>, which skips nothing and sums MS1
    /// precursor areas alongside the MS2 fragments. PRISM has its own switch,
    /// <c>transition_rollup.use_ms1</c>, off by default.</para>
    ///
    /// <para>Set differently, the two plots sit about two orders of magnitude apart on DIA data,
    /// where the precursor areas dominate - and nothing on either plot says why. It cost a real
    /// afternoon, so the answer is now on the plot that prompts the question.</para>
    /// </remarks>
    private string TransitionsUsed(string? outputDir)
    {
        var config = outputDir is null ? null : RangeRunConfig(outputDir);
        if (config is null)
            return "";
        return config.TransitionRollup.UseMs1
            ? "; MS1 precursor + MS2 fragment transitions"
            : "; MS2 fragment transitions only (set transition_rollup.use_ms1 to include precursors)";
    }

    private int SelectedReplicateCount()
    {
        var ticked = _rangeSampleValues.Count(v => v.IsSelected);
        return ticked > 0 ? ticked : _rangeSampleColumns.Count;
    }

    /// <summary>
    /// Draw the point labels. Two independent controls, deliberately: a list is labeled when its own
    /// <c>ShowLabels</c> is ticked in the Protein lists editor, and the Skyline selection is labeled
    /// when the right-click menu says so.
    /// <para>
    /// The per-list tick used to be a FILTER on a right-click label MODE that defaulted to "none", so
    /// ticking "Label this list's members on the plot" did nothing whatsoever until a mode was also
    /// set from a menu the user had no reason to open. The checkbox states what it does, so it now
    /// does it by itself.
    /// </para>
    /// </summary>
    private void AddRangeLabels(
        Plot plt, ProteinListMatcher matcher, Dictionary<ProteinList, List<AbundanceEntry>> byList,
        double pointSize)
    {
        // The current selection always gets a marker, whether or not labels are on. Without it,
        // following Skyline's selection would move a highlight nobody can see.
        if (_rangeSelected is not null)
            AddSelectionMarker(plt, _rangeSelected, pointSize);

        var wanted = new List<(AbundanceEntry Entry, Color Color)>();
        if (_rangeLabelSelection && _rangeSelected is not null)
            wanted.Add((_rangeSelected, Colors.Black));
        foreach (var (list, entries) in byList)
        {
            if (!list.ShowLabels)
                continue;
            var color = Color.FromHex(list.ColorHex);
            foreach (var entry in entries)
                wanted.Add((entry, color));
        }
        if (wanted.Count == 0)
            return;

        // Highest-abundance first, so when the curve is crowded the labels that get the roomiest
        // positions are the ones at the top of the plot where the eye starts.
        wanted.Sort((a, b) => b.Entry.Log10Abundance.CompareTo(a.Entry.Log10Abundance));

        // Lay the plot out once at the size it is drawn at, so the placer works on the real axis
        // limits and the real data area rather than guessing how much of the pane the axes take.
        // In RENDERED pixels throughout: ScottPlot's WPF control never sets Plot.ScaleFactor, so the
        // text and markers are a fixed number of rendered pixels whatever the display's scaling (see
        // PlotRenderer.InteractivePointPixels). The data area divided by the display scale, as this
        // first did, made every label twice its drawn size against the space at 200%. This render
        // is an extra one, but measured at about 16 ms for a 6,650-point plot, against about 600 ms
        // for the placement itself, and it also gives the legend's real size.
        var scale = RangePlot.DisplayScale > 0 ? RangePlot.DisplayScale : 1;
        var paneW = RangePlot.ActualWidth > 50 ? RangePlot.ActualWidth : 900;
        var paneH = RangePlot.ActualHeight > 50 ? RangePlot.ActualHeight : 600;
        plt.RenderInMemory((int)(paneW * scale), (int)(paneH * scale));
        var limits = plt.Axes.GetLimits();
        var dataRect = plt.RenderManager.LastRender.DataRect;
        var dataW = (double)dataRect.Width;
        var dataH = (double)dataRect.Height;

        var placer = new RangeLabelPlacer(
            _rangeEntries, limits.Left, limits.Right, limits.Bottom, limits.Top,
            dataW, dataH, pointSize / 2 + 2, new[] { LegendObstacle(plt.Legend.LastRenderSize, dataW, dataH) },
            MeasureRangeLabel);
        var placements = placer.PlaceAll(wanted.Select(w => w.Entry).ToList());

        for (var i = 0; i < wanted.Count; i++)
            AddRangeLabel(plt, wanted[i].Entry, wanted[i].Color, placements[i]);
        // The labels must not move the axes the placer laid them out against.
        plt.Axes.SetLimits(limits);
    }

    private const float RangeLabelFontSize = 16;

    /// <summary>
    /// A label's text size as ScottPlot will draw it, in rendered pixels - the unit the placer works
    /// in, since the WPF control does not scale text with the display.
    /// </summary>
    private static (double Width, double Height) MeasureRangeLabel(string text)
    {
        var probe = new ScottPlot.Plottables.Text { LabelText = text };
        PlotRenderer.StyleTextLabel(probe, RangeLabelFontSize, bold: true);
        using var paint = Paint.NewDisposablePaint();
        var size = probe.LabelStyle.Measure(text, paint);
        return (size.Width, size.Height);
    }

    /// <summary>
    /// Where the legend sits - in the data area's upper right, at the size the layout render drew it
    /// - in data-area pixels, so no label is placed under it. The margin covers the legend's offset
    /// from the corner. It used to be estimated from the list names while the labels were measured,
    /// so a long list name or a larger legend font could leave part of it uncovered.
    /// </summary>
    private static RangeLabelPlacer.Box LegendObstacle(PixelSize legend, double dataW, double dataH)
    {
        if (legend.Width <= 0 || legend.Height <= 0)
            return new RangeLabelPlacer.Box(-1, -1, -1, -1);
        const double margin = 12;
        return new RangeLabelPlacer.Box(
            dataW - legend.Width - margin, dataW, dataH - legend.Height - margin, dataH);
    }

    /// <summary>
    /// A hollow ring around the selected point. Hollow so the point's own color still reads through
    /// it, and drawn whatever the label mode is: this is the only thing that shows on screen when
    /// the selection arrives FROM Skyline rather than from a click here.
    /// </summary>
    private static void AddSelectionMarker(Plot plt, AbundanceEntry entry, double pointSize)
    {
        var marker = plt.Add.Marker(entry.Rank, entry.Log10Abundance);
        marker.MarkerShape = MarkerShape.OpenCircle;
        // Around the point, whatever size the point is drawn at on this pane.
        marker.MarkerSize = (float)(pointSize + 8);
        marker.MarkerLineWidth = 3;
        marker.MarkerLineColor = Colors.Black;
    }

    /// <summary>
    /// A label offset from its point with a leader line back to it. Offsetting matters because the
    /// points sit on a dense curve - a label centered on its point buries the very point it names.
    /// </summary>
    private static void AddRangeLabel(
        Plot plt, AbundanceEntry entry, Color color, RangeLabelPlacer.Placement placement)
    {
        var leader = plt.Add.Line(entry.Rank, entry.Log10Abundance, placement.X, placement.Y);
        leader.LineColor = color.WithAlpha(0.75);
        leader.LineWidth = 1.5f;
        leader.MarkerSize = 0;

        var text = plt.Add.Text(entry.Label, placement.X, placement.Y);
        PlotRenderer.StyleTextLabel(text, RangeLabelFontSize, bold: true);
        text.LabelFontColor = color;
        text.LabelBackgroundColor = Colors.White.WithAlpha(0.75);
        text.LabelBorderColor = color.WithAlpha(0.4);
        text.LabelBorderWidth = 1;
        text.LabelAlignment = placement.Alignment;
    }

    /// <summary>
    /// Click a point -> select that protein/peptide in Skyline's document tree. The locator map is read
    /// from Skyline once and cached; in standalone mode there is nothing to drive, so the click just
    /// reports what was hit.
    /// </summary>
    private void OnRangePlotClick(object sender, MouseButtonEventArgs e)
    {
        if (_rangePlotted.Count == 0)
            return;

        var pos = e.GetPosition(RangePlot);
        var scale = RangePlot.DisplayScale;
        var plt = RangePlot.Plot;
        var mouse = new Pixel(pos.X * scale, pos.Y * scale);

        AbundanceEntry? best = null;
        var bestDistance = double.MaxValue;
        foreach (var entry in _rangePlotted)
        {
            var px = plt.GetPixel(new Coordinates(entry.Rank, entry.Log10Abundance));
            double dx = px.X - mouse.X, dy = px.Y - mouse.Y;
            var d2 = dx * dx + dy * dy;
            if (d2 < bestDistance)
            {
                bestDistance = d2;
                best = entry;
            }
        }

        const double thresholdPx = 14;
        if (best is null || bestDistance > thresholdPx * thresholdPx)
            return;

        _rangeSelected = best;
        // Redraw FIRST. RenderDynamicRange ends by rewriting the status line with the plot summary,
        // so selecting before redrawing threw away everything SelectInSkyline had just reported -
        // including the reason it could not select anything, which made a failure look identical to
        // a click that did nothing at all.
        RenderDynamicRange();
        SelectInSkyline(best);
        ShowRangeFeatureDetail(best, activate: true);
    }

    /// <summary>
    /// Open (or redraw) the per-feature window for a Dynamic Range point: its log2 abundance in each
    /// replicate the plot averages, a box per sample type - the window a Volcano click opens.
    /// </summary>
    /// <remarks>
    /// <para>The values come from the same corrected matrix, read through the Differential pane's
    /// dataset (shared with the Markers pane, so a run already open in either is not read again).
    /// That matrix is the run's own; under a rollup override the plotted protein abundance is a
    /// recomputation and the window says the values are the run's rollup.</para>
    /// <para><paramref name="activate"/> is false when the selection came from Skyline: bringing a
    /// window forward while the user is clicking through Skyline's tree would take the focus away
    /// from the window they are working in. An unopened window is not opened then either.</para>
    /// </remarks>
    private async void ShowRangeFeatureDetail(AbundanceEntry entry, bool activate)
    {
        try
        {
            if (!activate && _featureDetailWindow is null)
                return;
            var dir = _rangeOutputDir;
            if (dir is null)
                return;
            var level = RangeLevel == AbundanceLevel.Protein ? FeatureLevel.Protein : FeatureLevel.Peptide;
            var recomputed = RangeRollupOverride is not null;
            var ticked = Enumerable.Range(0, _rangeSampleValues.Count)
                .Where(i => _rangeSampleValues[i].IsSelected)
                .Select(i => _rangeSampleColumns[i])
                .ToHashSet(StringComparer.Ordinal);

            // Not from files a run is writing: the other panes would then be served what was read of them.
            if (_isRunning && SameRunDirectory(_incompleteRunDir, dir) && !CorrectedDatasetIsLoaded(dir, level))
            {
                const string wait = " (the per-replicate values can be read once the PRISM run finishes)";
                if (!RangeStatusText.Text.Contains(wait, StringComparison.Ordinal))
                    RangeStatusText.Text += wait;
                return;
            }

            DifferentialDataset ds;
            try
            {
                ds = await GetCorrectedDatasetAsync(dir, level);
            }
            catch (Exception ex)
            {
                RangeStatusText.Text += $" (could not read the per-replicate values: {ex.Message})";
                return;
            }

            // The pane may have moved on while the matrix was read.
            if (!ReferenceEquals(entry, _rangeSelected))
                return;

            // A protein point is keyed by its leading name, the matrix row by its protein group.
            var featureId = level == FeatureLevel.Protein
                ? entry.ProteinGroups.FirstOrDefault(g => ds.IdentityOf(g) is not null) ?? entry.Key
                : entry.Key;
            var row = Array.IndexOf(ds.FeatureIds, featureId);
            if (row < 0)
            {
                // Said, not skipped: the click asked for a window, and nothing appearing at all looks
                // like a click that missed.
                if (activate)
                    RangeStatusText.Text += $" (no per-replicate values for {entry.Label}: '{featureId}' is "
                        + $"not a row of corrected_{(level == FeatureLevel.Protein ? "proteins" : "peptides")})";
                return;
            }

            var byType = ds.MetadataColumns.Contains("sample_type") ? ds.MetadataValues("sample_type") : null;
            var groups = new SortedDictionary<string, (List<double> Values, List<string> Replicates)>(
                StringComparer.Ordinal);
            for (var s = 0; s < ds.SampleIds.Length; s++)
            {
                if (ticked.Count > 0 && !ticked.Contains(ds.SampleIds[s]))
                    continue;
                var v = ds.ExprLog2[row, s];
                if (!double.IsFinite(v))
                    continue;
                var name = byType?[s] is { Length: > 0 } t ? t : "all replicates";
                if (!groups.TryGetValue(name, out var g))
                    groups[name] = g = (new List<double>(), new List<string>());
                g.Values.Add(v);
                g.Replicates.Add(ds.SampleIds[s]);
            }

            var n = groups.Values.Sum(g => g.Values.Count);
            var subtitle =
                $"Rank {entry.Rank:N0}, log10 mean {entry.Log10Abundance:0.00}   -   n={n} "
                + "(non-missing values" + (byType is null ? ")" : ", by sample_type)")
                + (recomputed ? "   -   values are the run's own rollup, not the recomputed one" : "");

            var window = FeatureDetail();
            window.ShowGroups(entry.Label, featureId, subtitle,
                groups.Select(kv => new FeatureDetailWindow.DetailGroup(kv.Key, kv.Value.Values, kv.Value.Replicates))
                    .ToList());
            PresentFeatureDetail(activate);
        }
        catch (Exception ex)
        {
            // async void: nothing can catch what escapes this, so it catches its own.
            ReportHandlerFailure(nameof(ShowRangeFeatureDetail), ex);
        }
    }

    private void SelectInSkyline(AbundanceEntry entry)
    {
        // Always report every protein the entry belongs to. PRISM runs its OWN parsimony, which can group
        // proteins differently from the Skyline document, so "which proteins is this peptide in" is a
        // question about the PRISM result and is worth stating outright rather than implying the single
        // protein we happened to navigate to.
        var where = DescribeProteins(entry);

        if (_session is null)
        {
            RangeStatusText.Text = $"{entry.Label} (rank {entry.Rank:N0}, log10 {entry.Log10Abundance:0.00})"
                + where + " - not connected to Skyline, so nothing to select.";
            return;
        }

        var locator = ResolveLocatorLocked(entry, out var viaFallback, out var treeUnavailable);
        if (locator is null)
        {
            // "Could not read the tree" and "this one is not in the tree" look the same to a user
            // but need completely different actions, so they are never reported as the same thing.
            RangeStatusText.Text = treeUnavailable
                ? $"{entry.Label}{where} - could not read the document tree from Skyline "
                  + "(it may be busy; see the Log tab). Click again to retry."
                : $"{entry.Label}{where} - no matching element in the Skyline document "
                  + "(PRISM's protein grouping can differ from the document's).";
            return;
        }

        var driver = new SkylineReportDriver(_session, Log);
        if (!driver.SelectElement(locator))
        {
            RangeStatusText.Text = $"Could not select {entry.Label} in Skyline.";
            return;
        }
        // Already followed: the poll must not read this selection back. Two entries can resolve to
        // one document node, and the reverse index would hand back whichever came first - moving the
        // ring, and the detail window, off the point that was just clicked.
        _rangeFollowedLocator = locator;

        RangeStatusText.Text =
            $"Selected {entry.Label} in Skyline (rank {entry.Rank:N0}, log10 {entry.Log10Abundance:0.00}){where}"
            + (viaFallback
                ? " - selected under the first protein in the document tree, since PRISM's grouping did "
                  + "not match a protein node."
                : "");
    }

    /// <summary>", in PG0002 (sp|P68871|HBB_HUMAN) and PG0007 (sp|Q9Y6K9|NEMO_HUMAN)" - every group.</summary>
    private static string DescribeProteins(AbundanceEntry entry)
    {
        if (entry.ProteinNames.Count == 0)
            return "";
        // Names are by position, an unknown one empty: that group is shown by its id alone.
        var parts = entry.ProteinNames
            .Select((name, i) => i >= entry.ProteinGroups.Count ? name
                : name.Length == 0 ? entry.ProteinGroups[i]
                : $"{entry.ProteinGroups[i]} ({name})")
            .Where(p => p.Length > 0)
            .ToList();
        if (parts.Count == 0)
            return "";
        return entry.IsShared
            ? $" - shared across {parts.Count} protein groups: {string.Join(", ", parts)}"
            : $" - in {parts[0]}";
    }

    private Dictionary<string, string>? _rangeLocatorMap;
    private AbundanceLevel _rangeLocatorLevel = AbundanceLevel.Protein;

    /// <summary>
    /// The Skyline element to select for a plotted point. At peptide level this selects the PEPTIDE node
    /// (which is what shows its chromatograms), not its protein.
    /// <para>Precedence, because PRISM's parsimony can group proteins differently from the document: try
    /// the peptide under each of its PRISM groups in order, then fall back to the first occurrence of that
    /// sequence in the document tree. <paramref name="viaFallback"/> reports which happened, so the user
    /// is told when the tree's grouping decided it.</para>
    /// </summary>
    /// <param name="level">
    /// Passed in, never read from the combo box. This runs on the selection poll's worker thread as
    /// well as the UI thread, and touching a WPF control off the UI thread throws
    /// "The calling thread cannot access this object because a different thread owns it".
    /// </param>
    private string? ResolveLocator(
        AbundanceEntry entry, AbundanceLevel level, out bool viaFallback, out bool treeUnavailable)
    {
        viaFallback = false;
        treeUnavailable = false;
        if (_session is null)
            return null;
        if (_rangeLocatorMap is null || _rangeLocatorLevel != level)
        {
            var driver = new SkylineReportDriver(_session, Log);
            var map = driver.GetLocatorMap(level == AbundanceLevel.Protein ? "group" : "molecule");
            // An empty map means the call failed (Skyline busy, RPC timed out) rather than that the
            // document has no proteins. Do NOT cache that - the next click should try again, and
            // caching it turned one slow moment into a tab that never worked until it was reopened.
            if (map.Count == 0)
            {
                treeUnavailable = true;
                Log($"Could not read the {level} tree from Skyline; selection is unavailable "
                    + "until it responds.");
                return null;
            }
            _rangeLocatorMap = map;
            _rangeLocatorLevel = level;
        }

        if (level == AbundanceLevel.Peptide)
        {
            // The exact sequence first, then its notation-free signature: PRISM's peptides carry the
            // report's Unimod form and the tree names them by mass delta, so every modified peptide
            // reaches here only through the signature (see SkylineReportDriver.ModificationSignature).
            var signature = SkylineReportDriver.ModificationSignature(entry.Key);
            var forms = string.Equals(signature, entry.Key, StringComparison.Ordinal)
                ? new[] { entry.Key }
                : new[] { entry.Key, signature };

            // "<protein>/<peptide>" per group, in PRISM's group order.
            foreach (var form in forms)
                foreach (var protein in entry.ProteinNames)
                    if (protein.Length > 0 && _rangeLocatorMap.TryGetValue($"{protein}/{form}", out var byProtein))
                        return byProtein;

            // Nothing matched a PRISM group, so take the sequence's first occurrence in the tree - the
            // map keeps the FIRST element for an ambiguous bare key, and GetLocations returns them in
            // document order.
            foreach (var form in forms)
            {
                if (_rangeLocatorMap.TryGetValue(form, out var firstInTree))
                {
                    viaFallback = entry.ProteinNames.Count > 0;
                    return firstInTree;
                }
            }
            return null;
        }

        foreach (var key in ProteinLocatorKeys.For(entry))
            if (_rangeLocatorMap.TryGetValue(key, out var locator))
                return locator;
        return null;
    }

    /// <summary>
    /// <see cref="ResolveLocator"/> under the shared lock, for the UI thread. The poll's worker
    /// already holds it while building the reverse index.
    /// </summary>
    private string? ResolveLocatorLocked(AbundanceEntry entry, out bool viaFallback, out bool unavailable)
    {
        var level = RangeLevel; // read on the UI thread, before taking the lock
        return ResolveLocatorLocked(entry, level, out viaFallback, out unavailable);
    }

    /// <summary>
    /// <see cref="ResolveLocatorLocked(AbundanceEntry, out bool, out bool)"/> for a caller whose level
    /// is not the Dynamic Range pane's - the Volcano runs at its own protein/peptide setting. The
    /// locator map and its lock are deliberately shared: it is the same document either way, and one
    /// cached tree read serves both panes.
    /// </summary>
    private string? ResolveLocatorLocked(
        AbundanceEntry entry, AbundanceLevel level, out bool viaFallback, out bool unavailable)
    {
        lock (_locatorLock)
            return ResolveLocator(entry, level, out viaFallback, out unavailable);
    }

    private static string? CorrectedMatrixPath(string outputDir, string stem)
    {
        var parquet = Path.Combine(outputDir, stem + ".parquet");
        return File.Exists(parquet) ? parquet : null;
    }

    /// <summary>
    /// Right-click menu for the label modes, alongside ScottPlot's own Save/Copy items - the same place
    /// Skyline puts its plot options. Rebuilt on each render so the ticks reflect the current mode.
    /// </summary>
    private void BuildRangeMenu()
    {
        var menu = RangePlot.Menu;
        if (menu is null)
            return;
        menu.Reset(); // start from ScottPlot's defaults (Save Image, Copy, Autoscale)
        menu.AddSeparator();
        menu.Add(Tick("Label the Skyline selection", _rangeLabelSelection),
            _ => SetSelectionLabel(!_rangeLabelSelection));
        // Bulk operations on the per-list ticks, so the menu and the Protein lists editor drive the
        // same setting rather than two that have to be combined in the user's head.
        menu.Add("Label all protein lists", _ => SetAllListLabels(true));
        menu.Add("No labels", _ =>
        {
            _rangeLabelSelection = false;
            SetAllListLabels(false);
        });
        menu.AddSeparator();
        menu.Add("Protein lists...", _ => OnManageProteinLists(this, new RoutedEventArgs()));

        string Tick(string label, bool on) => (on ? "✓ " : "    ") + label;
    }

    private void SetSelectionLabel(bool on)
    {
        _rangeLabelSelection = on;
        if (_rangeLoaded)
            RenderDynamicRange();
    }

    /// <summary>
    /// Tick or clear every list's labels, and persist it - the same setting the Protein lists editor
    /// writes, so the menu is a shortcut rather than a second, competing switch.
    /// </summary>
    private void SetAllListLabels(bool on)
    {
        foreach (var list in _proteinLists.Lists)
            list.ShowLabels = on;
        _proteinLists.Save();
        if (_rangeLoaded)
            RenderDynamicRange();
    }

    private void ShowRangeMessage(string message)
    {
        RangeStatusText.Text = message;
        RangePlot.Reset();
        PlotRenderer.DrawEmptyState(RangePlot.Plot, message);
        RangePlot.Refresh();
    }

    private void OnManageProteinLists(object sender, RoutedEventArgs e)
    {
        var dialog = new ProteinListWindow(_proteinLists) { Owner = this };
        if (dialog.ShowDialog() != true)
            return;
        _proteinLists = dialog.Result;
        // A list created or renamed here is immediately selectable as a marker set on the Settings tab.
        RefreshMarkerListCombo();
        try
        {
            _proteinLists.Save();
        }
        catch (Exception ex)
        {
            App.WriteLog("Could not save protein lists: " + ex);
        }
        if (_rangeLoaded)
            RenderDynamicRange();
    }
}
