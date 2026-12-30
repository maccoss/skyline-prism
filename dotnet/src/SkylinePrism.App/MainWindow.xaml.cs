using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using Microsoft.Win32;
using ScottPlot;
using SkylinePrism.Core.Config;
using SkylinePrism.Core.DifferentialAnalysis;
using SkylinePrism.Core.IO;
using SkylinePrism.Core.Numerics;
using SkylinePrism.Core.Pipeline;
using SkylinePrism.Core.Qc;
using SkylinePrism.Core.RawData;
using SkylinePrism.Core.Visualization;
using SkylinePrism.Skyline;

namespace SkylinePrism.App;

/// <summary>
/// The Skyline external-tool window: connects to the launching Skyline instance over
/// JSON-RPC, drives it to export the PRISM + Replicates reports, runs the PRISM pipeline,
/// generates the QC report, and shows an interactive PCA of the corrected peptides.
/// </summary>
public partial class MainWindow : Window
{
    private SkylineSession? _session;
    private string? _openReportPath;
    private bool _isRunning;

    /// <summary>
    /// The inputs to combine in one run - one per batch. Populated with the launching Skyline document
    /// when started from the Tools menu, and freely extended with other open documents, closed .sky files,
    /// or already-exported reports. A non-empty list is all Run needs, so the window is equally usable as a
    /// standalone PRISM GUI with no Skyline running.
    /// </summary>
    private readonly System.Collections.ObjectModel.ObservableCollection<PrismInput> _inputs = new();

    /// <summary>
    /// Open at a size that suits the screen rather than a fixed 1040 x 740.
    /// </summary>
    /// <remarks>
    /// The fixed size was set when the panes were a single row of controls over a plot. The analysis
    /// panes now carry a settings column beside the plot, and at 1040 wide that left the plot about
    /// 600 px - while on a large monitor the window opened as a small box in one corner. 85% of the
    /// work area, capped where a bigger window stops helping, and never below the XAML minimum.
    /// </remarks>
    private void FitToScreen()
    {
        var area = SystemParameters.WorkArea;
        Width = Math.Max(MinWidth, Math.Min(1600, area.Width * 0.85));
        Height = Math.Max(MinHeight, Math.Min(1000, area.Height * 0.85));
        WindowStartupLocation = WindowStartupLocation.CenterScreen;
    }

    public MainWindow()
    {
        InitializeComponent();
        FitToScreen();
        // Long enough to read a paragraph. The default is five seconds, which was fine when the
        // pane carried the same text and is not now that the tooltip is the only copy.
        System.Windows.Controls.ToolTipService.ShowDurationProperty.OverrideMetadata(
            typeof(DependencyObject), new FrameworkPropertyMetadata(60_000));
        // The build, beside the name. PrismVersion.Current is the same string prism --version and
        // the QC report footer print, so a user reporting a problem and the artifacts they attach
        // cannot disagree about which build produced them.
        VersionText.Text = "v" + PrismVersion.Current;
        // The version is the same for every build between two releases, so it cannot tell one from
        // another. The tooltip can, and the folder is half the answer: the Skyline tool runs the
        // copy installed under Skyline's Tools directory, not a newly built zip sitting on disk.
        VersionText.ToolTip = PrismVersion.BuildLocation.Length > 0
            ? $"{PrismVersion.BuildStamp}\n{PrismVersion.BuildLocation}"
            : PrismVersion.BuildStamp;
        QcPlot.MouseMove += QcPlot_MouseMove; // show the replicate name when hovering a PCA point
        // Here, not only in ApplyConfigToUi: that runs when a provenance file is opened, so on a fresh
        // start the picker sat empty and the shipped panels looked as though they had not been installed.
        RefreshMarkerListCombo();
        InputsGrid.ItemsSource = _inputs;
        _inputs.CollectionChanged += (_, _) =>
        {
            UpdateRunEnabled();
            // The one place the document probe hangs off, so it fires once per input change rather
            // than once per keystroke in the output box.
            RefreshIonDocumentFacts();
        };

        // Run stays disabled until there is an output directory AND at least one input. When connected to a
        // saved document, SetDefaultOutputDirAsync pre-fills "<document folder>/PRISM-Output"; otherwise the
        // box stays empty so the user must choose (no defaulting into OneDrive-synced Documents).
        RunButton.IsEnabled = false;
        // Here, not only in ApplyConfigToUi: that runs when a provenance file is opened, so on a
        // fresh start the hint would be blank and the box would read as decoration.
        UpdateFastaHint();

        try
        {
            _session = SkylineSession.FromArguments(App.LaunchArgs);
            // Not "Connected" yet: nothing has been asked of Skyline. AttachLaunchingSkylineAsync says so
            // once it knows the Skyline has a JSON-RPC interface to connect to.
            StatusText.Text = $"Connecting to Skyline (pipe: {_session.PipeName})...";
        }
        catch (Exception ex)
        {
            _session = null;
            StatusText.Text =
                "Standalone mode - not attached to a running Skyline. Add exported reports or .sky files "
                + "on the Inputs tab, or launch this tool from Skyline's Tools menu to use the open document.";
            App.WriteLog("No Skyline connection at startup: " + ex.Message);
        }

        Log("Skyline-PRISM tool ready.");
        Log("Diagnostic log: " + App.LogFilePath);
        if (_session is null)
            Log(StandaloneLogLine);

        // Skyline reinstalls its tools into a NEW versioned folder on every update, so an existing
        // shortcut is re-pointed at this build whenever an installed copy of PRISM starts.
        StandaloneShortcut.Refresh(Log, App.WriteLog);
        UpdateShortcutButton();

        MetadataReportCombo.Items.Add(DefaultMetadataItem);
        MetadataReportCombo.SelectedIndex = 0;

        TransitionRollupCombo.SelectedIndex = 0;
        PeptideNormCombo.SelectedIndex = 0;
        SharedPeptideCombo.SelectedIndex = 0; // all_groups, matching PrismConfig's default
        ProteinRollupCombo.SelectedIndex = 0;
        ProteinNormCombo.SelectedIndex = 0;
        QcViewCombo.SelectedIndex = 0;
        QcLevelCombo.SelectedIndex = 0;
        QcPlotCombo.SelectedIndex = 0;
        // Marker normalization starts unticked, and the checkbox raises no event for its initial
        // state, so the marker plots have to be hidden here to start hidden.
        RefreshQcPlotKinds();
        // QcGroupByCombo / QcGroupCombo are populated from the Replicates report after a run.

        // The visualization nav rail starts on QC plots. Set here rather than in XAML for the reason
        // the whole block is here (see XamlInitializationOrderTests) and for a second one specific to
        // the rail: its handler reaches the panes beside it, which are declared AFTER it, so a XAML
        // SelectedIndex would call into null controls from EndInit.
        VizNav.SelectedIndex = (int)VizPane.Qc;

        // The analysis rail starts on Inputs, for exactly the same two reasons. InputsPane is the one
        // pane not collapsed in XAML, so the two agree on the first frame without the handler having
        // run - but the rail still needs a highlighted row, or the tab opens with nothing selected
        // beside content that is plainly showing.
        AnalysisNav.SelectedIndex = (int)AnalysisPane.Inputs;

        if (_session is not null)
            _ = AttachLaunchingSkylineAsync(_session);
        else
            EnterStandalone();

        // Last line of the constructor, and the ship gate's proof that the UI actually came up:
        // App's "tool started" entry is written before this window is built, so it cannot tell a
        // healthy launch from one that threw out of InitializeComponent. Keep this last, and keep the
        // wording in step with verify-tool.ps1.
        App.WriteLog("MainWindow loaded");
    }

    private const string StandaloneLogLine =
        "Standalone mode. Add inputs on the Inputs tab (exported reports, or .sky documents exported "
        + "via SkylineCmd), set an output directory, then click Run PRISM.";

    /// <summary>The window with no Skyline to talk to: the first thing to do is add an input.</summary>
    private void EnterStandalone()
    {
        AddOpenDocButton.IsEnabled = false; // re-enabled if a running instance turns up when clicked
        ShowAnalysis(AnalysisPane.Inputs);
    }

    /// <summary>
    /// Start using the Skyline that launched the tool - unless it has no JSON-RPC interface, in which case
    /// say which Skyline it is and what to install, and carry on standalone; or unless it is not listening
    /// at all any more, which says so in the status line.
    /// </summary>
    /// <remarks>
    /// A Skyline release (26.1 and earlier) launches the tool and passes it a connection, but listens only on
    /// its legacy pipe. Without this check every call timed out, the document was added as "the open (unsaved)
    /// document", the report lists stayed empty, and nothing said why.
    /// </remarks>
    private async Task AttachLaunchingSkylineAsync(SkylineSession session)
    {
        // Started fire-and-forget from the constructor, so a failure here would otherwise vanish - and with it
        // every load below, leaving the status on "Connecting..." with nothing in the log.
        try
        {
            await AttachLaunchingSkylineCoreAsync(session);
        }
        catch (Exception ex)
        {
            App.WriteLog("Attaching to the launching Skyline failed: " + ex);
            Log("Could not attach to the Skyline that launched PRISM: " + ex.Message);
        }
    }

    private async Task AttachLaunchingSkylineCoreAsync(SkylineSession session)
    {
        var legacyPipeName = App.LaunchArgs.Length > 0 ? App.LaunchArgs[0] : null;
        if (!string.IsNullOrWhiteSpace(legacyPipeName))
        {
            var state = await Task.Run(() => JsonRpcAvailability.Probe(legacyPipeName, JsonRpcAvailability.DefaultWait));
            App.WriteLog($"Skyline JSON-RPC pipe check: {state} (pipe {session.PipeName})");
            if (state == JsonRpcState.NoPipes)
            {
                _session = null;
                EnterStandalone();
                StatusText.Text = JsonRpcAvailability.NoSkylineLine("PRISM");
                Log(StatusText.Text);
                Log(StandaloneLogLine);
                return;
            }
            if (state == JsonRpcState.LegacyOnly)
            {
                var host = await Task.Run(SkylineHost.Launching);
                App.WriteLog($"Launching Skyline: {host?.ExeName ?? "(not a Skyline executable)"} {host?.Version}");
                _session = null;
                EnterStandalone();
                StatusText.Text = JsonRpcAvailability.StatusLine(host);
                var message = JsonRpcAvailability.Explain("PRISM", host)
                              + "\n\nPRISM also works without Skyline: add exported reports or .sky documents on the "
                              + "Inputs tab, set an output directory, then click Run PRISM.";
                Log(message.Replace("\n\n", " "));
                if (!IsLoaded)
                    await WhenLoadedAsync();
                MessageBox.Show(this, message, "Skyline-daily needed", MessageBoxButton.OK, MessageBoxImage.Information);
                return;
            }
        }

        StatusText.Text = $"Connected to Skyline (pipe: {session.PipeName}).";
        Log("Connected. Set an output directory and click Run PRISM.");
        _ = AddLaunchingDocumentAsync();
        _ = SetDefaultOutputDirAsync();
        _ = LoadReportsAsync();
        _ = LoadLibrariesAsync();
    }

    private Task WhenLoadedAsync()
    {
        var loaded = new TaskCompletionSource();
        RoutedEventHandler? handler = null;
        handler = (_, _) =>
        {
            Loaded -= handler;
            loaded.TrySetResult();
        };
        Loaded += handler;
        return loaded.Task;
    }

    /// <summary>Seed the Inputs list with the document of the Skyline that launched the tool.</summary>
    private async Task AddLaunchingDocumentAsync()
    {
        if (_session is null)
            return;
        var session = _session;
        var docPath = await Task.Run(() =>
        {
            try { return session.Execute(c => c.GetDocumentPath()); }
            catch { return null; }
        });
        AddInput(PrismInput.FromRunningSkyline(session, docPath));
        Log($"Input added: {(string.IsNullOrWhiteSpace(docPath) ? "the open (unsaved) document" : docPath)}");
    }

    /// <summary>
    /// Whether the ComBat boxes are the USER's choice rather than the one that follows the inputs.
    /// Set the moment either is clicked, and never cleared - a default that reasserted itself after
    /// being overruled would be worse than one that is simply wrong.
    /// </summary>
    private bool _batchChoiceIsUsers;

    /// <summary>Set while the code ticks the boxes, so doing so is not mistaken for the user doing it.</summary>
    private bool _suppressBatchChoice;

    private void OnBatchCorrectionToggled(object sender, RoutedEventArgs e)
    {
        if (!_suppressBatchChoice)
            _batchChoiceIsUsers = true;
    }

    /// <summary>
    /// Tick ComBat only once there is something to correct BETWEEN.
    /// </summary>
    /// <remarks>
    /// <para>ComBat estimates a per-batch effect and removes it, so with one batch there is nothing
    /// to estimate and the pipeline skips it - silently, because skipping is correct. Leaving the
    /// boxes ticked therefore advertised a correction that was not happening, and the first thing
    /// anyone does is run a single document.</para>
    ///
    /// <para><b>More than one INPUT is not the only way to get batches.</b> A single document with a
    /// Batch column naming plates has as many batches as the column has values, which is why that is
    /// checked too - tying this to the input count alone would leave someone with one annotated
    /// document wondering why the box would not stay ticked.</para>
    /// </remarks>
    private void UpdateBatchCorrectionDefault()
    {
        // Defensive like UpdateRunEnabled, which calls this: these controls are declared AFTER
        // OutputDirBox in the markup, so a TextChanged raised during InitializeComponent would
        // reach here before they exist - and an NRE there is a startup crash, not a handler error.
        if (BatchColumnBox is null || PeptideBatchCheck is null || ProteinBatchCheck is null)
            return;

        var suggested = BatchCorrectionDefault.Suggest(
            _inputs.Count, BatchColumnBox.Text, _batchChoiceIsUsers);
        if (suggested is null)
            return;   // the user has spoken; never overrule them

        _suppressBatchChoice = true;
        try
        {
            PeptideBatchCheck.IsChecked = suggested.Value;
            ProteinBatchCheck.IsChecked = suggested.Value;
        }
        finally
        {
            _suppressBatchChoice = false;
        }
    }

    /// <summary>Add an input, keeping batch labels unique, and refresh the grid + Run state.</summary>
    private void AddInput(PrismInput input)
    {
        _inputs.Add(input);
        PrismInput.EnsureUniqueLabels(_inputs);
        InputsGrid.Items.Refresh();
        UpdateRunEnabled();
    }

    private void UpdateRunEnabled()
    {
        if (RunButton is not null)
            RunButton.IsEnabled = !_isRunning && _inputs.Count > 0
                && !string.IsNullOrWhiteSpace(OutputDirBox?.Text);
        // A run writes into the directory in the box, and every pane reads from it, so it cannot change
        // under a run. Read-only rather than disabled, so the path can still be selected and copied.
        if (OutputDirBox is not null)
            OutputDirBox.IsReadOnly = _isRunning;
        if (OutputBrowseButton is not null)
            OutputBrowseButton.IsEnabled = !_isRunning;
        UpdateReportButtons();

        // Adding and removing an input both reach here, which makes it the one place the ComBat
        // default has to follow.
        UpdateBatchCorrectionDefault();
    }

    private int _ionFactsProbe;   // newest probe wins

    /// <summary>
    /// Ask the inputs what they can say about the acquisition, and shape the pane to the answer:
    /// hide the tolerance boxes when a document states one, and fill the data folder when a document
    /// records it.
    /// </summary>
    /// <remarks>
    /// <para><b>By ASKING, not by input kind.</b> Kind is the wrong proxy: an unsaved live Skyline
    /// document has no path, so <see cref="PrismInput.TryGetExtractionTolerances"/> returns nothing
    /// for it - and hiding the boxes on kind alone left that user with a run that skips ion
    /// accounting for a missing tolerance and no way on screen to supply one.</para>
    ///
    /// <para><b>One probe, from input changes and the checkbox only.</b> It used to hang off
    /// <c>UpdateRunEnabled</c>, which also runs for every output-directory keystroke - so typing a
    /// UNC path fanned out a document read and a network probe per character. Each call retires the
    /// one before it.</para>
    /// </remarks>
    private async void RefreshIonDocumentFacts()
    {
        try
        {
            if (IonTolerancePanel is null || IonRawDirText is null)
                return;

            var request = ++_ionFactsProbe;
            var inputs = _inputs.ToArray();
            if (inputs.Length == 0)
            {
                IonTolerancePanel.Visibility = Visibility.Collapsed;
                return;
            }

            // Snapshotted on the UI thread; the probe below touches no control.
            var wantFolder = IonAccountingCheck?.IsChecked == true
                && string.IsNullOrWhiteSpace(IonRawDirText.Text);

            var facts = await Task.Run(() =>
            {
                ProductMassTolerance? product = null;
                string? folder = null;
                PrismInput? from = null;
                foreach (var input in inputs)
                {
                    product ??= input.TryGetExtractionTolerances(App.WriteLog).Product;
                    if (wantFolder && folder is null)
                    {
                        var guess = input.GuessRawDirectory(App.WriteLog);
                        if (!string.IsNullOrWhiteSpace(guess) && Directory.Exists(guess))
                        {
                            folder = guess;
                            from = input;
                        }
                    }
                }
                return (Product: product, Folder: folder, From: from);
            });

            if (request != _ionFactsProbe)
                return;

            // Hidden only when something actually answered. A document that cannot say - unsaved,
            // unreadable, or a plain report - leaves the boxes available.
            var answered = facts.Product is not null;
            IonTolerancePanel.Visibility = answered ? Visibility.Collapsed : Visibility.Visible;

            // Emptied as it is hidden. A typed value still WINS at run time, so leaving one behind a
            // collapsed panel gave a run that silently overrode the document with a number the user
            // could no longer see, let alone clear.
            if (answered)
            {
                if (!string.IsNullOrWhiteSpace(IonProductTolText.Text)
                    || !string.IsNullOrWhiteSpace(IonPrecursorTolText.Text))
                {
                    Log($"Ion accounting: the document states {facts.Product!.Describe()}, so the "
                        + "tolerance you had entered has been cleared and the document's value is "
                        + "what will be used.");
                }
                IonProductTolText.Text = "";
                IonPrecursorTolText.Text = "";
            }

            if (facts.Folder is not null && string.IsNullOrWhiteSpace(IonRawDirText.Text))
            {
                IonRawDirText.Text = facts.Folder;
                Log($"Ion accounting: {facts.From!.DisplayName} imported its data from "
                    + $"{facts.Folder}, so that is where the files will be read from. Change it "
                    + "above if they have moved.");
            }
            else if (wantFolder && facts.Folder is null)
            {
                Log("Ion accounting: none of the inputs could say where its data files are - a "
                    + "pre-exported report records no paths, and a document whose files have moved "
                    + "records the old ones. Browse to the directory instead.");
            }
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(RefreshIonDocumentFacts), ex);
        }
    }

    private void OnBatchColumnChanged(object sender, System.Windows.Controls.TextChangedEventArgs e)
    {
        // TextChanged fires while the window is being built, before the boxes exist.
        if (IsInitialized)
            UpdateBatchCorrectionDefault();
    }

    // Offer the documents of every running Skyline instance we can reach. Discovery relies on Skyline having
    // registered itself in ~/.skyline-mcp/, so an instance may not be listed; a closed-document or
    // exported-report input always works as a fallback.
    private async void OnAddOpenDocument(object sender, RoutedEventArgs e)
    {
        AddOpenDocButton.IsEnabled = false;
        try
        {
            var launching = _session;
            var instances = await Task.Run(
                () => SkylineSession.DiscoverRunning(launching, log: Log));
            var already = _inputs
                .Where(i => i.Kind == PrismInputKind.RunningSkyline && !string.IsNullOrWhiteSpace(i.Path))
                .Select(i => i.Path)
                .ToHashSet(StringComparer.OrdinalIgnoreCase);
            var candidates = instances
                .Where(i => string.IsNullOrWhiteSpace(i.DocumentPath) || !already.Contains(i.DocumentPath!))
                .ToList();

            if (candidates.Count == 0)
            {
                MessageBox.Show(
                    instances.Count == 0
                        ? "No running Skyline instance answered.\n\n"
                          + "Skyline is only discoverable while its JSON-RPC server is running. Use "
                          + "\"Add Skyline document (.sky)...\" to export a document with SkylineCmd instead."
                        : "Every running document is already in the list.",
                    "Add open document", MessageBoxButton.OK, MessageBoxImage.Information);
                return;
            }

            var picked = PickFromList(
                "Add open document",
                "Documents open in running Skyline instances:",
                candidates.Select(c => c.DisplayName).ToList());
            if (picked < 0)
                return;
            var chosen = candidates[picked];
            AddInput(PrismInput.FromRunningSkyline(chosen.Session, chosen.DocumentPath));
            Log($"Input added (open in Skyline): {chosen.DocumentPath ?? chosen.DisplayName}");
        }
        catch (Exception ex)
        {
            Log("Could not list running Skyline instances: " + ex.Message);
            MessageBox.Show("Could not list running Skyline instances: " + ex.Message,
                "Add open document", MessageBoxButton.OK, MessageBoxImage.Warning);
        }
        finally
        {
            AddOpenDocButton.IsEnabled = true;
        }
    }

    private async void OnAddClosedDocument(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog
        {
            Title = "Select Skyline document(s)",
            // .sky.zip is how a document arrives from PanoramaWeb - the document, its .skyd and its
            // library in one file. PRISM extracts one before exporting; Skyline's command line cannot
            // open it directly. Listed first so both kinds show by default.
            Filter = "Skyline documents (*.sky;*.sky.zip)|*.sky;*.sky.zip"
                + "|Skyline documents (*.sky)|*.sky"
                + "|Shared document archives (*.sky.zip)|*.sky.zip"
                + "|All files (*.*)|*.*",
            Multiselect = true,
        };
        var start = DialogStartDir();
        if (start is not null)
            dlg.InitialDirectory = start;
        if (dlg.ShowDialog() != true)
            return;

        // The rows appear at once; each one's header is read in the background and fills its status
        // in when it lands. The read is file I/O - a .sky header, or the document entry inside a
        // .sky.zip - and on a network share (a Panorama download folder, say) doing it here would
        // freeze the window on the click that added the files, once per file.
        var pending = new List<PrismInput>();
        foreach (var path in dlg.FileNames)
        {
            var input = PrismInput.FromClosedDocument(path);
            input.Status = "reading the document header...";
            AddInput(input);
            pending.Add(input);
            Log($"Input added (closed document): {path}");
        }

        // async void, so this catches everything: an escaping exception here has no caller to reach
        // and becomes an unhandled application exception. See UiThreadSafetyTests.
        try
        {
            foreach (var input in pending)
            {
                var path = input.Path;
                var info = await Task.Run(() => SkyDocumentInfo.TryRead(path, Log));
                var status = info is null
                    ? "could not read the document header"
                    : $"{info.Replicates.Count} replicate(s)"
                      + (info.ReplicateAnnotationNames.Count > 0
                          ? "; annotations: " + string.Join(", ", info.ReplicateAnnotationNames)
                          : "");
                // Once a run starts it OWNS this column - it writes "exporting..." and then any
                // failure - so a header landing afterwards must not paint "43 replicate(s)" over a
                // FAILED row. The log keeps the header either way.
                if (!_isRunning)
                    input.Status = status;
                // No Items.Refresh(): Status raises PropertyChanged, and refreshing here - on a
                // continuation rather than in a click handler - throws if the user happens to be
                // editing a Batch label cell, which would kill the remaining reads.
                Log($"  {System.IO.Path.GetFileName(path)}: {status}");
            }
        }
        catch (Exception ex)
        {
            // The inputs are already added and usable - only their status lines are missing.
            Log("Could not read every document header: " + ex.Message);
            App.WriteLog("Reading closed-document headers failed: " + ex);
        }
    }

    private void OnAddReportFile(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog
        {
            Title = "Select exported PRISM report(s)",
            Filter = "PRISM reports (*.parquet;*.csv;*.tsv)|*.parquet;*.csv;*.tsv"
                     + "|Parquet (*.parquet)|*.parquet|CSV (*.csv)|*.csv|All files (*.*)|*.*",
            Multiselect = true,
        };
        var start = DialogStartDir();
        if (start is not null)
            dlg.InitialDirectory = start;
        if (dlg.ShowDialog() != true)
            return;

        foreach (var path in dlg.FileNames)
        {
            // Pick up a metadata CSV sitting next to the report under either naming convention.
            var dir = Path.GetDirectoryName(path);
            var stem = Path.GetFileNameWithoutExtension(path);
            string? metadata = null;
            if (dir is not null)
            {
                metadata = new[] { stem + ".metadata.csv", "Metadata.csv" }
                    .Select(n => Path.Combine(dir, n))
                    .FirstOrDefault(File.Exists);
            }
            var input = PrismInput.FromReportFile(path, metadata);
            input.Status = metadata is null ? "no metadata file found" : "metadata: " + Path.GetFileName(metadata);
            AddInput(input);
            Log($"Input added (report file): {path}"
                + (metadata is null ? " (no metadata CSV alongside)" : $" + {metadata}"));
        }
    }

    private void OnRemoveInput(object sender, RoutedEventArgs e)
    {
        foreach (var item in InputsGrid.SelectedItems.Cast<object>().OfType<PrismInput>().ToList())
            _inputs.Remove(item);
        InputsGrid.Items.Refresh();
        UpdateRunEnabled();
    }

    /// <summary>Minimal single-choice picker (WPF has no built-in one), returning the index or -1.</summary>
    private int PickFromList(string title, string prompt, IReadOnlyList<string> items)
    {
        var list = new System.Windows.Controls.ListBox { Margin = new Thickness(0, 6, 0, 8) };
        foreach (var i in items)
            list.Items.Add(i);
        list.SelectedIndex = 0;

        var ok = new System.Windows.Controls.Button
        { Content = "Add", Padding = new Thickness(16, 4, 16, 4), Margin = new Thickness(0, 0, 8, 0), IsDefault = true };
        var cancel = new System.Windows.Controls.Button
        { Content = "Cancel", Padding = new Thickness(16, 4, 16, 4), IsCancel = true };

        var buttons = new System.Windows.Controls.StackPanel
        {
            Orientation = System.Windows.Controls.Orientation.Horizontal,
            HorizontalAlignment = System.Windows.HorizontalAlignment.Right,
        };
        buttons.Children.Add(ok);
        buttons.Children.Add(cancel);

        var panel = new System.Windows.Controls.DockPanel { Margin = new Thickness(12) };
        var label = new System.Windows.Controls.TextBlock { Text = prompt, TextWrapping = TextWrapping.Wrap };
        System.Windows.Controls.DockPanel.SetDock(label, System.Windows.Controls.Dock.Top);
        System.Windows.Controls.DockPanel.SetDock(buttons, System.Windows.Controls.Dock.Bottom);
        panel.Children.Add(label);
        panel.Children.Add(buttons);
        panel.Children.Add(list);

        var win = new Window
        {
            Title = title,
            Width = 560,
            Height = 320,
            Content = panel,
            Owner = this,
            WindowStartupLocation = WindowStartupLocation.CenterOwner,
        };
        var result = -1;
        ok.Click += (_, _) => { result = list.SelectedIndex; win.Close(); };
        win.ShowDialog();
        return result;
    }

    // Suggest "<document folder>/PRISM-Output" as the output directory. The document path comes from
    // Skyline over RPC, so fetch it off the UI thread. Leaves the box empty (Run stays disabled) for
    // an unsaved document or if the user has already typed a directory.
    private async Task SetDefaultOutputDirAsync()
    {
        if (_session is null)
            return;
        try
        {
            var session = _session;
            var docPath = await Task.Run(() =>
            {
                try { return session.Execute(c => c.GetDocumentPath()); }
                catch { return null; }
            });
            var dir = string.IsNullOrWhiteSpace(docPath) ? null : Path.GetDirectoryName(docPath);
            if (!string.IsNullOrEmpty(dir) && string.IsNullOrWhiteSpace(OutputDirBox.Text))
                OutputDirBox.Text = Path.Combine(dir, "PRISM-Output");
        }
        catch (Exception ex)
        {
            Log("(could not derive a default output directory: " + ex.Message + ")");
        }
    }

    private async Task LoadLibrariesAsync()
    {
        if (_session is null)
            return;
        try
        {
            var session = _session;
            var libs = await Task.Run(() => new SkylineReportDriver(session).ListDocumentLibraries());
            LibraryCombo.Items.Clear();
            foreach (var l in libs)
                LibraryCombo.Items.Add(l);
            if (LibraryCombo.Items.Count > 0)
                LibraryCombo.SelectedIndex = 0;
            Log($"Found {libs.Count} spectral library file(s) next to the document.");
        }
        catch (Exception ex)
        {
            Log("(could not scan for spectral libraries: " + ex.Message + ")");
        }
    }

    private void OnParsimonyChanged(object sender, RoutedEventArgs e) => UpdateSharedPeptideRow();

    /// <summary>
    /// The list picker means nothing with marker normalization off, and a stale selection sitting
    /// enabled beside an unchecked box reads as though it were in effect.
    /// </summary>
    private void OnMarkerNormChanged(object sender, RoutedEventArgs e)
    {
        if (MarkerNormListCombo is not null)
            MarkerNormListCombo.IsEnabled = MarkerNormCheck?.IsChecked == true;
        RefreshQcPlotKinds();
    }

    /// <summary>
    /// Offer the marker plots only while marker normalization is switched on. They read
    /// marker_normalization.csv, which only a run with it on writes, so with it off the two entries led
    /// to "This run did not record marker loadings" - a dead end reached from a drop-down. Hidden rather
    /// than grayed out (see <see cref="QcPlotChrome.OffersPlotKind"/>), AND disabled: WPF's arrow-key
    /// and type-ahead selection on a closed ComboBox skip only disabled items, not collapsed ones, so a
    /// hidden entry alone was still one keypress away. A marker plot that was showing falls back to
    /// PCA, so the picker never names a plot it no longer lists.
    /// </summary>
    private void RefreshQcPlotKinds()
    {
        if (QcPlotCombo is null || QcPlotMarkerScoreItem is null || QcPlotMarkerLoadingsItem is null)
            return;
        var markers = MarkerNormCheck?.IsChecked == true;
        var visibility = markers ? Visibility.Visible : Visibility.Collapsed;
        QcPlotMarkerScoreItem.Visibility = visibility;
        QcPlotMarkerLoadingsItem.Visibility = visibility;
        QcPlotMarkerScoreItem.IsEnabled = markers;
        QcPlotMarkerLoadingsItem.IsEnabled = markers;
        if (!QcPlotChrome.OffersPlotKind(ComboText(QcPlotCombo, "PCA"), markers))
            QcPlotCombo.SelectedIndex = 0; // PCA; its SelectionChanged re-renders the pane
    }

    // One handler for the checkbox, the export option and the measure picker: they constrain each
    // other, so any change re-derives the whole row. RoutedEventArgs also accepts SelectionChanged's
    // arguments (delegate parameter contravariance), which is what lets one method serve all three.

    /// <summary>Whether any input is exported from Skyline (rather than a report file used in place).</summary>
    private bool HasInputToExport() =>
        _inputs.Count == 0 || _inputs.Any(i => i.Kind != PrismInputKind.ReportFile);

    /// <summary>
    /// Shared-peptide handling only means something once proteins are grouped: with parsimony off every
    /// accession is its own group, so there is nothing for a peptide to be shared between.
    /// </summary>
    private void UpdateSharedPeptideRow()
    {
        if (SharedPeptideRow is not null)
            SharedPeptideRow.IsEnabled = ParsimonyCheck?.IsChecked == true;
    }

    private void OnTransitionRollupChanged(object sender, System.Windows.Controls.SelectionChangedEventArgs e)
    {
        if (LibraryRow is not null)
            LibraryRow.IsEnabled = ComboText(TransitionRollupCombo, "sum") == "library_assist";
    }

    /// <summary>
    /// <c>protein_rollup.ibaq.fasta_path</c> as a loaded config set it, or null. The GUI has no control
    /// for it - it exists so iBAQ can digest a different database from the one parsimony groups against -
    /// so it is round-tripped rather than edited.
    /// </summary>
    private string? _ibaqFastaOverride;

    private void OnBrowseFasta(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog
        {
            Title = "Select the search FASTA",
            Filter = "FASTA (*.fasta;*.fa;*.faa)|*.fasta;*.fa;*.faa|All files (*.*)|*.*",
        };
        var start = DialogStartDir();
        if (start is not null)
            dlg.InitialDirectory = start;
        if (dlg.ShowDialog() == true)
            FastaBox.Text = dlg.FileName;
    }

    private void OnFastaChanged(object sender, System.Windows.Controls.TextChangedEventArgs e)
        => UpdateFastaHint();

    private void OnPeptideNormChanged(object sender, System.Windows.Controls.SelectionChangedEventArgs e)
        => UpdateProteinNormHint();

    private void OnProteinNormChanged(object sender, System.Windows.Controls.SelectionChangedEventArgs e)
        => UpdateProteinNormHint();

    /// <summary>
    /// Point out the pairs of settings that work against each other: TIC-scaled peptides whose proteins
    /// are then put back on a common level. Only said, not changed - both choices are the user's.
    /// </summary>
    private void UpdateProteinNormHint()
    {
        if (!IsInitialized)
            return; // raised while the XAML is still loading, before the protein row exists
        var protein = ComboText(ProteinNormCombo, "median");
        ProteinNormHint.Text = (ComboText(PeptideNormCombo, "rt_lowess"), protein) switch
        {
            ("tic", "median" or "quantile") =>
                $"{protein} removes the overall difference that tic keeps; choose tic or none to keep it",
            _ => "",
        };
        ProteinNormHint.Visibility =
            ProteinNormHint.Text.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    private void OnProteinRollupChanged(object sender, System.Windows.Controls.SelectionChangedEventArgs e)
    {
        if (IsInitialized)
            UpdateFastaHint();
    }

    /// <summary>
    /// Say what the current FASTA setting means, rather than leaving the box to be read as decoration.
    /// The case that matters is iBAQ without a database: the run still succeeds, dividing by the
    /// OBSERVED peptide count instead of the theoretical one, which is close to a per-peptide mean and
    /// not the absolute-abundance estimate iBAQ is chosen for. That fallback is only mentioned in the
    /// log today, which is not where someone picking a method is looking.
    /// </summary>
    /// <remarks>
    /// The existence probe runs off the UI thread. This is reached from the box's
    /// <c>TextChanged</c>, so on a FASTA held on a share it was one blocking round trip per
    /// keystroke - the same hazard the Ion Accounting and Spectrum Density panes were fixed for,
    /// and the last one left in this window.
    /// </remarks>
    private async void UpdateFastaHint()
    {
        try
        {
            if (FastaHint is null || FastaBox is null || ProteinRollupCombo is null)
                return;

            var path = FastaBox.Text?.Trim();
            var have = !string.IsNullOrWhiteSpace(path);
            var isIbaq = string.Equals(
                ComboText(ProteinRollupCombo, "median_polish"), "ibaq", StringComparison.OrdinalIgnoreCase);

            var missing = have && !await Task.Run(() => File.Exists(path!));
            // The box can have moved on while a slow share answered; a hint for a path that is no
            // longer typed is worse than none.
            if (!string.Equals(FastaBox.Text?.Trim(), path, StringComparison.Ordinal))
                return;

            if (missing)
            {
                FastaHint.Text = "File not found - the run will fall back to the Skyline accession column.";
                FastaHint.Foreground = System.Windows.Media.Brushes.Firebrick;
            }
            else if (isIbaq && !have)
            {
                FastaHint.Text = "iBAQ needs a FASTA. Without one it divides by the OBSERVED peptide count, "
                    + "which is not an iBAQ.";
                FastaHint.Foreground = System.Windows.Media.Brushes.Firebrick;
            }
            else if (isIbaq && !string.IsNullOrWhiteSpace(_ibaqFastaOverride))
            {
                // The loaded config points iBAQ at its own database. Say so, because the box does not show it
                // and the run will not use what is on screen for the iBAQ counts.
                FastaHint.Text = "iBAQ uses its own database from the loaded config: "
                    + Path.GetFileName(_ibaqFastaOverride);
                FastaHint.Foreground = System.Windows.Media.Brushes.Gray;
            }
            else if (have)
            {
                FastaHint.Text = "Enzyme-aware parsimony" + (isIbaq ? " and iBAQ counts." : ".");
                FastaHint.Foreground = System.Windows.Media.Brushes.Gray;
            }
            else
            {
                FastaHint.Text = "Optional - without it, protein groups come from the Skyline accession column.";
                FastaHint.Foreground = System.Windows.Media.Brushes.Gray;
            }
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(UpdateFastaHint), ex);
        }
    }

    private void OnBrowseLibrary(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog
        {
            Title = "Select spectral library",
            Filter = "Spectral library (*.blib;*.tsv)|*.blib;*.tsv|BiblioSpec (*.blib)|*.blib"
                + "|Carafe/DIA-NN (*.tsv)|*.tsv|All files (*.*)|*.*",
        };
        var start = DialogStartDir();
        if (start is not null)
            dlg.InitialDirectory = start;
        if (dlg.ShowDialog() == true)
        {
            if (!LibraryCombo.Items.Contains(dlg.FileName))
                LibraryCombo.Items.Add(dlg.FileName);
            LibraryCombo.Text = dlg.FileName;
        }
    }

    /// <summary>
    /// Create the Start Menu shortcut that opens PRISM standalone. A Skyline tool zip has no install
    /// script, so this is the only point at which a shortcut can be made.
    /// </summary>
    private void OnCreateShortcut(object sender, RoutedEventArgs e)
    {
        try
        {
            var path = StandaloneShortcut.Create();
            Log("Start Menu shortcut created: " + path);
            MessageBox.Show(
                "Created a Start Menu shortcut:" + Environment.NewLine + path + Environment.NewLine
                + Environment.NewLine
                + "It opens Skyline-PRISM on its own, without Skyline running." + Environment.NewLine
                + Environment.NewLine
                + "Note: Skyline installs its tools inside its own versioned program folder, so a Skyline "
                + "update moves this program. PRISM re-points the shortcut automatically the next time you "
                + "start it from Skyline's Tools menu.",
                "Skyline-PRISM shortcut", MessageBoxButton.OK, MessageBoxImage.Information);
            UpdateShortcutButton();
        }
        catch (Exception ex)
        {
            Log("Could not create the shortcut: " + ex.Message);
            MessageBox.Show("Could not create the shortcut: " + ex.Message,
                "Skyline-PRISM shortcut", MessageBoxButton.OK, MessageBoxImage.Warning);
        }
    }

    private void UpdateShortcutButton()
    {
        if (ShortcutButton is not null)
            ShortcutButton.Content = StandaloneShortcut.Exists
                ? "Start Menu shortcut installed"
                : "Add Start Menu shortcut";
    }

    private void OnOpenProvenance(object sender, RoutedEventArgs e)
    {
        var dlg = new OpenFileDialog
        {
            Title = "Open provenance (parameters.json)",
            Filter = "PRISM provenance|parameters.json;metadata.json|JSON (*.json)|*.json|All files (*.*)|*.*",
        };
        var start = DialogStartDir();
        if (start is not null)
            dlg.InitialDirectory = start;
        if (dlg.ShowDialog() != true)
            return;
        try
        {
            var config = Provenance.LoadConfig(dlg.FileName, out _, m => Log("NOTE: " + m));
            var replaced = config.ReplaceRemovedMethods();
            // As the command line does. A name no box holds would leave the box on its last choice, and the
            // run would use that while the log said the file's settings were loaded.
            config.ValidateNormalization();
            config.CanonicalizeNormalizationMethods();
            ApplyConfigToUi(config);
            Log($"Loaded settings from provenance: {dlg.FileName}");
            if (replaced is not null)
            {
                Log("WARNING: " + replaced);
                MessageBox.Show(replaced, "Open provenance", MessageBoxButton.OK, MessageBoxImage.Warning);
            }
        }
        catch (Exception ex)
        {
            Log("Could not load provenance: " + ex.Message);
            MessageBox.Show("Could not load provenance: " + ex.Message, "Open provenance",
                MessageBoxButton.OK, MessageBoxImage.Warning);
        }
    }

    /// <summary>
    /// Fill the marker-normalization picker from the protein lists - the user's own and the ones PRISM
    /// ships, which is the same set the Dynamic Range tab highlights, so a list curated for one purpose
    /// is available to the other.
    /// <para>
    /// Called at startup, whenever a config is applied, and after the lists are edited. It used to be
    /// filled ONLY from <see cref="ApplyConfigToUi"/>, which runs only when a provenance file is opened -
    /// so on a machine with no saved lists the picker was empty and the shipped panels looked as though
    /// they had not been installed at all.
    /// </para>
    /// <para>
    /// Reads <c>_proteinLists</c> rather than <see cref="ProteinListSet.Load"/> so a list created in the
    /// Protein lists editor is selectable without restarting the tool.
    /// </para>
    /// </summary>
    /// <param name="select">
    /// Name to select, or null to keep whatever is selected. A name this machine has no list for is
    /// added anyway: it came from a config written elsewhere, and silently dropping it would change the
    /// run without saying so.
    /// </param>
    private void RefreshMarkerListCombo(string? select = null)
    {
        if (MarkerNormListCombo is null)
            return;
        var keep = select ?? MarkerNormListCombo.SelectedItem as string;

        MarkerNormListCombo.Items.Clear();
        // Display-only panels are REFUSED by marker normalization, so listing them here would offer a
        // guaranteed error - and with readouts, pathways and disease panels shipped, they are now most of
        // the set. Omitting them halves the picker and removes a whole class of mistake before it is made.
        foreach (var list in _proteinLists.WithBuiltIns().Where(l => !l.DisplayOnly))
            MarkerNormListCombo.Items.Add(list.Name);

        if (!string.IsNullOrWhiteSpace(keep))
        {
            if (!MarkerNormListCombo.Items.Contains(keep))
                MarkerNormListCombo.Items.Add(keep);
            MarkerNormListCombo.SelectedItem = keep;
        }
        else if (MarkerNormListCombo.Items.Count > 0)
        {
            MarkerNormListCombo.SelectedIndex = 0;
        }
    }

    /// <summary>Populate the Settings controls from a loaded config (provenance reproduction).</summary>
    private void ApplyConfigToUi(PrismConfig c)
    {
        SelectCombo(TransitionRollupCombo, c.TransitionRollup.Method);
        MinTransitionsBox.Text = c.TransitionRollup.MinTransitions.ToString();
        UseMs1Check.IsChecked = c.TransitionRollup.UseMs1;
        MarkerNormCheck.IsChecked = c.MarkerNormalization.Enabled;
        RefreshMarkerListCombo(c.MarkerNormalization.ProteinList);
        MarkerNormListCombo.IsEnabled = c.MarkerNormalization.Enabled;

        if (!string.IsNullOrWhiteSpace(c.TransitionRollup.LibraryPath))
        {
            if (!LibraryCombo.Items.Contains(c.TransitionRollup.LibraryPath))
                LibraryCombo.Items.Add(c.TransitionRollup.LibraryPath);
            LibraryCombo.Text = c.TransitionRollup.LibraryPath;
        }
        LibraryRow.IsEnabled = c.TransitionRollup.Method == "library_assist";

        SelectCombo(PeptideNormCombo, c.GlobalNormalization.Method);
        ExcludeOutliersCheck.IsChecked = c.SampleOutlierDetection.Action == "exclude";
        // A config says what it wants, so it counts as the user's choice and stops the boxes
        // following the inputs - otherwise loading a config for a one-document run would have its
        // batch settings quietly overwritten a moment later.
        PeptideBatchCheck.IsChecked = c.BatchCorrection.Enabled && c.BatchCorrection.PeptideLevel;
        ProteinBatchCheck.IsChecked = c.BatchCorrection.Enabled && c.BatchCorrection.ProteinLevel;
        _batchChoiceIsUsers = true;
        ReferenceAnchoredCheck.IsChecked = c.BatchCorrection.ReferenceAnchored;
        ParsimonyCheck.IsChecked = c.Parsimony.Enabled;
        SelectCombo(SharedPeptideCombo, c.Parsimony.SharedPeptideHandling);
        UpdateSharedPeptideRow();
        SelectCombo(ProteinRollupCombo, c.ProteinRollup.Method);
        MinPeptidesBox.Text = c.ProteinRollup.MinPeptides.ToString();
        // The box shows the path it OWNS - parsimony.fasta_path. protein_rollup.ibaq.fasta_path is a
        // separate key the GUI does not edit (a smaller curated digest database is a legitimate reason to
        // set it), so it is remembered and written back untouched. Showing it here instead would mean
        // pressing Run silently re-pointed protein grouping at the iBAQ database.
        FastaBox.Text = c.Parsimony.FastaPath ?? "";
        _ibaqFastaOverride = c.ProteinRollup.Ibaq.FastaPath;
        UpdateFastaHint();
        SelectCombo(ProteinNormCombo, c.ProteinNormalization.Method);
    }

    private static void SelectCombo(System.Windows.Controls.ComboBox cb, string value)
    {
        foreach (var item in cb.Items)
        {
            if (item is System.Windows.Controls.ComboBoxItem ci
                && string.Equals(ci.Content?.ToString(), value, StringComparison.OrdinalIgnoreCase))
            {
                cb.SelectedItem = ci;
                return;
            }
        }
        if (cb.IsEditable)
            cb.Text = value;
    }

    /// <summary>Build the pipeline config from the Settings tab controls (call on the UI thread).</summary>
    private PrismConfig BuildConfigFromUi()
    {
        var c = new PrismConfig();
        c.TransitionRollup.Method = ComboText(TransitionRollupCombo, "sum");
        c.TransitionRollup.MinTransitions = ParseInt(MinTransitionsBox.Text, 3);
        c.TransitionRollup.UseMs1 = UseMs1Check.IsChecked == true;
        if (c.TransitionRollup.Method == "library_assist")
        {
            var lib = LibraryCombo.Text?.Trim();
            c.TransitionRollup.LibraryPath = string.IsNullOrWhiteSpace(lib) ? null : lib;
        }

        // Read unconditionally. This lived inside the library_assist branch above, which meant the
        // checkbox did nothing at all for every other transition rollup - i.e. for the default. The
        // control is independent of the library row, so its read has to be too.
        c.MarkerNormalization.Enabled = MarkerNormCheck.IsChecked == true;
        c.MarkerNormalization.ProteinList = c.MarkerNormalization.Enabled
            ? MarkerNormListCombo.SelectedItem as string
            : null;

        c.GlobalNormalization.Method = ComboText(PeptideNormCombo, "rt_lowess");

        c.SampleOutlierDetection.Enabled = true;
        c.SampleOutlierDetection.Action = ExcludeOutliersCheck.IsChecked == true ? "exclude" : "report";

        var pepBatch = PeptideBatchCheck.IsChecked == true;
        var protBatch = ProteinBatchCheck.IsChecked == true;
        c.BatchCorrection.Enabled = pepBatch || protBatch;
        c.BatchCorrection.PeptideLevel = pepBatch;
        c.BatchCorrection.ProteinLevel = protBatch;
        // reference_type stays at its default "reference", which is what Skyline's "Standard" sample
        // type maps to (ReplicateMetadata.MapSampleType) - so the checkbox's wording is literal.
        c.BatchCorrection.ReferenceAnchored = ReferenceAnchoredCheck.IsChecked == true;

        c.Parsimony.Enabled = ParsimonyCheck.IsChecked == true;
        c.Parsimony.SharedPeptideHandling = ComboText(SharedPeptideCombo, "all_groups");

        c.ProteinRollup.Method = ComboText(ProteinRollupCombo, "median_polish");
        c.ProteinRollup.MinPeptides = ParseInt(MinPeptidesBox.Text, 3);
        var fasta = FastaBox.Text?.Trim();
        c.Parsimony.FastaPath = string.IsNullOrWhiteSpace(fasta) ? null : fasta;
        // Carried through from a loaded config, never invented here. Dropping it would silently move the
        // iBAQ digest onto the parsimony database; overwriting it with the box would silently move
        // protein grouping onto the iBAQ one. The GUI edits one key and leaves the other alone.
        c.ProteinRollup.Ibaq.FastaPath = _ibaqFastaOverride;
        c.ProteinNormalization.Method = ComboText(ProteinNormCombo, "median");

        c.QcReport.Enabled = true;
        c.QcReport.SavePlots = false;
        return c;
    }

    private static string ComboText(System.Windows.Controls.ComboBox cb, string fallback)
        // SelectedItem is current during SelectionChanged; cb.Text lags a tick for string-item combos
        // (which would populate the value list for the previously selected Group-by column), so prefer it.
        => (cb.SelectedItem as System.Windows.Controls.ComboBoxItem)?.Content?.ToString()
           ?? (cb.SelectedItem as string)
           ?? (string.IsNullOrWhiteSpace(cb.Text) ? fallback : cb.Text);

    private static int ParseInt(string? s, int fallback)
        => int.TryParse(s, out var v) && v > 0 ? v : fallback;

    // Default: read Skyline's built-in "Replicates" document grid directly, dynamically capturing all of
    // its column headings (curated built-ins + every user annotation) into a custom metadata report.
    private const string DefaultMetadataItem = "(default) Replicates";

    private async Task LoadReportsAsync()
    {
        if (_session is null)
            return;
        try
        {
            var session = _session;
            var reports = await Task.Run(() => new SkylineReportDriver(session).ListAvailableReports());
            MetadataReportCombo.Items.Clear();
            MetadataReportCombo.Items.Add(DefaultMetadataItem);
            foreach (var r in reports.OrderBy(x => x, StringComparer.OrdinalIgnoreCase))
                MetadataReportCombo.Items.Add(r);
            MetadataReportCombo.SelectedIndex = 0;
            Log($"Loaded {reports.Count} report(s) from the document into the Metadata report list.");
        }
        catch (Exception ex)
        {
            Log("(could not load the document's report list: " + ex.Message + ")");
        }
    }

    // Nearest existing directory at or above the "Output directory" box, so Browse dialogs open there.
    // Walks up parents so a not-yet-created output dir still opens in its closest existing ancestor.
    private string? DialogStartDir()
    {
        var dir = OutputDirBox?.Text?.Trim();
        while (!string.IsNullOrEmpty(dir))
        {
            if (Directory.Exists(dir))
                return dir;
            dir = Path.GetDirectoryName(dir);
        }
        return null;
    }

    private void OnBrowse(object sender, RoutedEventArgs e)
    {
        if (_isRunning)
            return; // the button is disabled during a run; this covers a click already queued
        var dlg = new OpenFolderDialog { Title = "Select output directory" };
        var start = DialogStartDir();
        if (start is not null)
            dlg.InitialDirectory = start;
        if (dlg.ShowDialog() == true)
            OutputDirBox.Text = dlg.FolderName;
    }

    // Show the prism CLI command + config YAML that reproduces the current GUI settings, in a window
    // with buttons to copy the command or the config to the clipboard.
    private void OnShowCommandLine(object sender, RoutedEventArgs e)
    {
        var config = BuildConfigFromUi();
        var batchColumn = BatchColumnBox.Text?.Trim();
        if (!string.IsNullOrWhiteSpace(batchColumn))
            config.Metadata.BatchColumn = batchColumn;

        var outputDir = string.IsNullOrWhiteSpace(OutputDirBox.Text) ? "<output-dir>" : OutputDirBox.Text.Trim();
        var reportsDir = Path.Combine(outputDir, "skyline-reports");
        var configPath = Path.Combine(outputDir, "prism-config.yaml");
        var yaml = SerializeConfig(config);

        // One -i / -m pair per input, in the same order, named after each input's batch label - which is how
        // the CLI attributes replicates to their source document (see ReplicateMetadata document scoping).
        var labels = _inputs.Count > 0
            ? _inputs.Select(i => PrismInput.SanitizeLabel(i.BatchLabel)).ToList()
            : new List<string> { "PRISM" };
        var reportArgs = string.Join(" ", labels.Select(l =>
        {
            // A pre-exported report is read in place; exported ones land in skyline-reports as parquet (live
            // Skyline) or CSV (headless SkylineCmd).
            var input = _inputs.FirstOrDefault(i => PrismInput.SanitizeLabel(i.BatchLabel) == l);
            if (input?.Kind == PrismInputKind.ReportFile)
                return $"\"{input.Path}\"";
            var ext = input?.Kind == PrismInputKind.ClosedDocument ? ".csv" : ".parquet";
            return $"\"{Path.Combine(reportsDir, l + ext)}\"";
        }));
        var metadataArgs = string.Join(" ", labels.Select(l =>
        {
            var input = _inputs.FirstOrDefault(i => PrismInput.SanitizeLabel(i.BatchLabel) == l);
            if (input?.Kind == PrismInputKind.ReportFile)
                return input.MetadataPath is null ? null : $"\"{input.MetadataPath}\"";
            return $"\"{Path.Combine(reportsDir, l + ".metadata.csv")}\"";
        }).Where(s => s is not null));

        var command = $"prism run -i {reportArgs} -o \"{outputDir}\" -c \"{configPath}\""
                      + (metadataArgs.Length > 0 ? $" -m {metadataArgs}" : "");

        // Ion accounting is a SECOND command, not a config key: it reads the instrument files, which
        // a pipeline run never touches, and it needs a raw directory that no config carries. Showing
        // it here keeps this window honest - it claims to be the equivalent of the current settings.
        if (IonAccountingCheck.IsChecked == true)
        {
            var raw = string.IsNullOrWhiteSpace(IonRawDirText.Text)
                ? "<raw-dir>"
                : IonRawDirText.Text.Trim();
            command += "\r\n\r\nprism ion-accounting -d \"" + outputDir + "\" -r \"" + raw + "\""
                + " --product-tolerance \"10 ppm\" --precursor-tolerance \"10 ppm\"";
        }
        // The Differential pane's contrast, as its Quant report would record it - built by the same
        // QuantCommand from the same request the button runs, so the two cannot disagree.
        var differential = DifferentialCommandLine(outputDir);
        if (differential is not null)
            command += "\r\n\r\n" + differential;
        var body =
            "Command-line equivalent of the current GUI settings.\r\n\r\n" +
            "The tool exports each input into <output>\\skyline-reports\\ (named after its batch label) and\r\n" +
            "runs the pipeline once over all of them. To reproduce it with the prism CLI: save the config\r\n" +
            "below as prism-config.yaml, then run:\r\n\r\n" +
            command + "\r\n\r\n" +
            "The -i and -m lists are positional: metadata file N describes input N. That pairing is what\r\n" +
            "keeps identically named replicates in different documents from overwriting each other.\r\n\r\n" +
            "# ---------- prism-config.yaml ----------\r\n" + yaml;

        ShowCopyableTextWindow("PRISM command line", body, command, yaml);
    }

    // ConfigWriter emits only the keys that apply to the selected methods (a plain object dump
    // spells out all ~60 properties, including the ones the chosen methods ignore). Both the text
    // shown above and the "Copy config (YAML)" button use this same string.
    private static string SerializeConfig(PrismConfig config) => ConfigWriter.ToYaml(config);

    private void ShowCopyableTextWindow(string title, string body, string command, string yaml)
    {
        var box = new System.Windows.Controls.TextBox
        {
            Text = body,
            IsReadOnly = true,
            FontFamily = new System.Windows.Media.FontFamily("Consolas"),
            FontSize = 12,
            TextWrapping = TextWrapping.NoWrap,
            AcceptsReturn = true,
            VerticalScrollBarVisibility = System.Windows.Controls.ScrollBarVisibility.Auto,
            HorizontalScrollBarVisibility = System.Windows.Controls.ScrollBarVisibility.Auto,
            Margin = new Thickness(0, 0, 0, 8),
        };

        var copyCmd = new System.Windows.Controls.Button { Content = "Copy command", Padding = new Thickness(12, 4, 12, 4), Margin = new Thickness(0, 0, 8, 0) };
        var copyYaml = new System.Windows.Controls.Button { Content = "Copy config (YAML)", Padding = new Thickness(12, 4, 12, 4), Margin = new Thickness(0, 0, 8, 0) };
        var close = new System.Windows.Controls.Button { Content = "Close", Padding = new Thickness(12, 4, 12, 4) };
        copyCmd.Click += (_, _) => TrySetClipboard(command);
        copyYaml.Click += (_, _) => TrySetClipboard(yaml);

        var buttons = new System.Windows.Controls.StackPanel
        {
            Orientation = System.Windows.Controls.Orientation.Horizontal,
            HorizontalAlignment = System.Windows.HorizontalAlignment.Right,
        };
        buttons.Children.Add(copyCmd);
        buttons.Children.Add(copyYaml);
        buttons.Children.Add(close);

        var grid = new System.Windows.Controls.Grid { Margin = new Thickness(12) };
        grid.RowDefinitions.Add(new System.Windows.Controls.RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        grid.RowDefinitions.Add(new System.Windows.Controls.RowDefinition { Height = GridLength.Auto });
        System.Windows.Controls.Grid.SetRow(box, 0);
        System.Windows.Controls.Grid.SetRow(buttons, 1);
        grid.Children.Add(box);
        grid.Children.Add(buttons);

        var win = new Window
        {
            Title = title,
            Width = 860,
            Height = 580,
            Content = grid,
            Owner = this,
            WindowStartupLocation = WindowStartupLocation.CenterOwner,
        };
        close.Click += (_, _) => win.Close();
        win.ShowDialog();
    }

    private static void TrySetClipboard(string text)
    {
        try { System.Windows.Clipboard.SetText(text); }
        catch { /* the clipboard may be briefly locked by another app; ignore */ }
    }

    private async void OnRun(object sender, RoutedEventArgs e)
    {
        // Claimed BEFORE the first await, not after it. Everything from the click to the pipeline
        // starting used to be synchronous, so WPF could not deliver a second click in between; the
        // existence check below runs off-thread and yields the dispatcher, and a second click on a
        // still-enabled button would start a second pipeline into the same output directory.
        // UpdateRunEnabled owns the button's state, so every exit from here goes back through it.
        if (_isRunning)
            return;
        _isRunning = true;
        UpdateRunEnabled();

        // Consumed at once, on every path: left set by a run that returned early (inputs removed, a
        // setup error), it would let a later, unrelated run skip the overwrite question.
        var retryDir = _retryRunDir;
        _retryRunDir = null;

        // Everything between the claim and the run can throw - a control that will not parse, a
        // share that cannot be listed, a label collision - and this is an `async void` handler, so an
        // escaping exception never reaches the finally further down that releases the claim. The Run
        // button would then stay disabled until the tool was restarted, which is a worse outcome than
        // the double-start the claim exists to prevent. So: one gate, released on every exit that is
        // not the run actually beginning.
        var starting = false;
        try
        {
            if (_inputs.Count == 0)
            {
                Log("No inputs. Add a document or an exported report on the Inputs tab.");
                ShowAnalysis(AnalysisPane.Inputs);
                return;
            }

            // Asked BEFORE anything is touched - this is the last moment a person can change their
            // mind, and the answer decides whether a cohort's results survive.
            //
            // Asked whenever a finished analysis is there, NOT only when this run would produce
            // something different from it. A re-run with identical settings still deletes and
            // rewrites every file in the folder, and if those files are somebody's finished analysis
            // they are just as gone; whether the new numbers would match is no comfort to whoever
            // owned the old ones. The default output directory is <document folder>/PRISM-Output, so
            // landing on a previous analysis takes no mistake at all - it is what happens unless the
            // path is changed, which is precisely why this cannot be silent on the ordinary case.
            //
            // The controls are read here, on the UI thread; the directory is then looked at off it,
            // because an output directory is routinely a network share and a stat of six file names
            // plus a JSON read is not something to make the window sit through.
            var outputDirToCheck = OutputDirBox.Text;
            var configToCheck = BuildConfigFromUi();
            var existing = await Task.Run(
                () => ExistingResults.Inspect(outputDirToCheck, configToCheck));
            // A retry after a locked-file failure already had its answer; the folder now holds that
            // run's partial output, and asking again would be asking the same question twice. Only for
            // the folder that run was writing: pointed anywhere else, the question is a new one.
            var retrying = SameRunDirectory(retryDir, outputDirToCheck);
            if (!retrying && existing.OverwritePrompt() is { } prompt)
            {
                // The stage-level detail when there is any, under the sentence that matters. It says
                // which stages differ and is a lower bound; it is not the reason to stop.
                var detail = existing.Warning() is { } warning
                    ? Environment.NewLine + Environment.NewLine + warning
                    : "";
                var answer = MessageBox.Show(
                    prompt + detail + Environment.NewLine + Environment.NewLine
                    + "Overwrite it and run anyway?",
                    "Results already in this folder", MessageBoxButton.YesNo, MessageBoxImage.Warning);
                if (answer != MessageBoxResult.Yes)
                {
                    Log($"Run cancelled: {outputDirToCheck} already holds a finished analysis.");
                    ShowAnalysis(AnalysisPane.Log);
                    return;
                }
            }

            // Files the run will rewrite but another program - nearly always Excel - has open. Asked
            // now, because the first write to them is at Stage 5, after the whole pipeline: finding
            // out from the failure cost the user the run, and the message was a stack trace.
            if (!await ConfirmOutputsWritableAsync(outputDirToCheck, configToCheck))
            {
                Log("Run cancelled: files in the output directory are open in another program.");
                ShowAnalysis(AnalysisPane.Log);
                return;
            }

            // Labels double as exported file stems and as batch labels, so they must be unique
            // before the run.
            PrismInput.EnsureUniqueLabels(_inputs);
            InputsGrid.Items.Refresh();
            starting = true;
        }
        catch (Exception ex)
        {
            Log("ERROR: the run could not be started - " + ex.Message);
            App.WriteLog("Run setup failed: " + ex);
            // Where the message is. The empty-inputs path above shows its own pane for the same
            // reason: a button that flickers and a window that does nothing is not a report.
            ShowAnalysis(AnalysisPane.Log);
        }
        finally
        {
            if (!starting)
            {
                _isRunning = false;
                UpdateRunEnabled();
                await UsePendingMetadataFileAsync(); // chosen during the checks, or the run this retried
            }
        }

        if (!starting)
            return;

        OpenReportButton.IsEnabled = false;
        PublishButton.IsEnabled = false;
        LogBox.Clear();
        ShowAnalysis(AnalysisPane.Log); // show progress as it runs

        // The first line of every run log, so a log pasted into an issue says which build wrote it.
        Log($"PRISM {PrismVersion.BuildStamp}"
            + (PrismVersion.BuildLocation.Length > 0
                ? $" from {PrismVersion.BuildLocation}"
                : ""));

        var outputDir = OutputDirBox.Text;
        var batchColumn = BatchColumnBox.Text?.Trim();
        var metadataReport = MetadataReportCombo.Text?.Trim();
        if (string.IsNullOrWhiteSpace(metadataReport) || metadataReport == DefaultMetadataItem)
            metadataReport = null;
        var config = BuildConfigFromUi();
        if (!string.IsNullOrWhiteSpace(batchColumn))
            config.Metadata.BatchColumn = batchColumn;
        var inputs = _inputs.ToList(); // snapshot: the grid stays editable while the run proceeds

        // Captured HERE because RunPipeline runs on a worker and these are UI controls. The same
        // reason the metadata report and batch column are read above rather than inside the run.
        // The tolerance boxes were read INSIDE the run instead, which threw "the calling thread
        // cannot access this object because a different thread owns it" and cost the whole ion
        // accounting pass - the analysis above it had already finished, so it looked like a
        // measurement failure rather than a bug.
        // The tolerance boxes are read only while they are VISIBLE. Collapsed means something else
        // states the tolerance, and a value left behind a hidden box would otherwise still win.
        var typedTolerances = IonTolerancePanel.Visibility == Visibility.Visible;
        var ion = new IonRunSettings(
            IonAccountingCheck.IsChecked == true ? IonRawDirText.Text?.Trim() : null,
            typedTolerances ? IonProductTolText.Text?.Trim() : null,
            typedTolerances ? IonPrecursorTolText.Text?.Trim() : null);

        // Until this run finishes, the directory's reports belong to the run before it, and its parquet
        // files may be half rewritten - so a stop or failure leaves them unopenable (see
        // UpdateReportButtonsAsync). Cleared only by finishing.
        _incompleteRunDir = outputDir.Trim();
        StopWaitingReads();
        _diffReadBeforeRun = _diffDataset is not null;
        _markersReadBeforeRun = _markersActive is not null || _datasetCache?.Any == true;

        // Set by a locked-file failure the user chose to retry; acted on once the run is released.
        var retry = false;
        try
        {
            _runCancellation = new CancellationTokenSource();
            StopButton.IsEnabled = true;
            var token = _runCancellation.Token;
            await Task.Run(
                () => RunPipeline(inputs, outputDir, metadataReport, config, ion, token),
                token);
            // Load the QC matrices (parquet I/O) OFF the UI thread - reading the just-written outputs
            // can block for a long time when the output dir is on OneDrive / scanned by Defender, and
            // doing it on the UI thread would freeze the window.
            Log("Loading QC data for the plots...");
            _incompleteRunDir = null;
            await LoadQcAsync(outputDir);
            TakePendingMetadataFile(); // chosen during the run; everything is read again below
            // No button state here: Open QC Report and Publish follow the Output directory box, and the
            // finally below re-checks it once _isRunning is cleared - which is when the report the run
            // just wrote becomes openable.
            PopulateGroupCombos(); // fill Group-by / value from the Replicates report
            InvalidateDensity();      // new merged_data.parquet: reload the Spectrum density tab when shown
            InvalidateDynamicRange(); // and new corrected matrices for the Dynamic Range tab
            InvalidateIonAccounting(); // and a new ion_accounting.parquet for the Ion accounting pane
            InvalidateDifferential(); // and new corrected matrices + merged_data for the Differential pane
            InvalidateMarkers();      // and the Markers pane, whose cache is keyed on (dir, level) -
                                      // a re-run into the same directory matches it and would redraw
                                      // the PREVIOUS run's matrix under the new run's caption
            // Here too, not only on showing the pane: a run watched from the QC pane ends without showing it.
            if (await EnsureQcJoinedAsync(outputDir))
                RefreshGroupCombos();
            RenderQc(); // draws on the UI thread (cheap; the ScottPlot control requires it)
            Log("Done.");
            ShowVisualization(VizPane.Qc); // land on the plots when the run finishes
        }
        catch (Exception ex) when (RunOutcome.IsCancellation(ex, _runCancellation?.IsCancellationRequested == true))
        {
            // Cancelling is a normal outcome, not a failure: no dialog, no stack trace.
            Log("STOPPED: the run was cancelled. Partial files in the output directory are "
                + "intermediates of an incomplete run - re-run to rebuild them.");
        }
        catch (Exception ex) when (SharedFile.IsSharingViolation(ex))
        {
            // A file opened elsewhere after the check above - typically sample_metadata.csv opened in
            // Excel while the run went on. Not a fault: say what to do and offer to go again.
            Log("ERROR: " + ex.Message);
            App.WriteLog("Run failed on a file held open by another program: " + ex);
            retry = PrismMessageWindow.Show(this, "A file is open in another program",
                "PRISM could not write a file in the output directory because another program has it "
                + "open - usually Excel. Close it there, then click Retry to run again.",
                ex.Message, isError: false, new[] { "Retry", "Cancel" }, App.LogFilePath) == "Retry";
        }
        catch (Exception ex)
        {
            Log("ERROR: " + ex.Message);
            App.WriteLog("Run failed: " + ex);
            // Selectable, with a Copy button: a message box copies on Ctrl+C, but nothing on it says
            // so, and a screenshot of a stack trace is what got sent instead.
            PrismMessageWindow.ShowError(this, "PRISM run failed", ex.Message, ex, App.LogFilePath);
        }
        finally
        {
            _isRunning = false;
            RestoreDensityStatusAfterRun();
            _runCancellation?.Dispose();
            _runCancellation = null;
            StopButton.IsEnabled = false;
            UpdateRunEnabled();
        }

        if (!retry)
            await UsePendingMetadataFileAsync();

        if (retry)
        {
            _retryRunDir = outputDir;
            OnRun(sender, e);
        }
    }

    /// <summary>
    /// The output directory of a run that failed on a locked file and is being retried: the one run
    /// into that directory that skips the overwrite question. Consumed by the next <see cref="OnRun"/>
    /// whatever it does.
    /// </summary>
    private string? _retryRunDir;

    /// <summary>Whether two output directory entries name the same folder, ignoring case and a trailing separator.</summary>
    internal static bool SameRunDirectory(string? a, string? b)
    {
        static string? Norm(string? p)
        {
            if (string.IsNullOrWhiteSpace(p))
                return null;
            try
            {
                return System.IO.Path.TrimEndingDirectorySeparator(System.IO.Path.GetFullPath(p.Trim()));
            }
            catch (Exception ex) when (ex is ArgumentException or NotSupportedException or System.IO.PathTooLongException)
            {
                return null;
            }
        }

        var na = Norm(a);
        return na is not null && string.Equals(na, Norm(b), StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// Make sure no file the run will rewrite is held open by another program, asking the user to
    /// close any that are. Returns false if they cancel.
    /// </summary>
    private async Task<bool> ConfirmOutputsWritableAsync(string outputDir, PrismConfig config)
    {
        while (true)
        {
            var dir = outputDir.Trim();
            // Off the UI thread: the output directory is routinely a network share.
            var held = await Task.Run(() => SharedFile.HeldOpen(dir, PrismPipeline.UserOpenedOutputs(config)));
            if (held.Count == 0)
                return true;

            var which = held.Count == 1 ? held[0] : $"{held.Count} files";
            var answer = PrismMessageWindow.Show(this, "Close files to run PRISM",
                $"{which} in the output directory {(held.Count == 1 ? "is" : "are")} open in another "
                + "program - usually Excel. PRISM rewrites "
                + (held.Count == 1 ? "it" : "them")
                + " during the run, and Windows does not allow writing a file that another program has "
                + "open. Close " + (held.Count == 1 ? "it" : "them") + ", then click Retry.",
                string.Join(Environment.NewLine, held.Select(h => System.IO.Path.Combine(dir, h))),
                isError: false, new[] { "Retry", "Cancel" });
            if (answer != "Retry")
                return false;
        }
    }

    /// <summary>
    /// End every pane's read that still waits for its turn at DuckDB: behind a run it would wait for hours.
    /// One that has its turn goes on, and the run waits for it.
    /// </summary>
    private void StopWaitingReads()
    {
        _densityWait.Cancel();
        _detectionWait.Cancel();
        _detectionWait = new CancellationTokenSource();
        _quantReportWait.Cancel();
        _quantReportWait = new CancellationTokenSource();
    }

    private CancellationTokenSource _quantReportWait = new();

    /// <summary>
    /// Cancels the running pipeline. What that can and cannot reach is worth being precise about:
    /// the PRISM pipeline and any headless Skyline we launched stop within seconds, but a report
    /// export already handed to a RUNNING Skyline is Skyline's work, in Skyline's process, and there
    /// is no RPC to recall it - it will finish writing its file. Saying so here beats leaving the
    /// user watching a file grow after pressing Stop.
    /// </summary>
    private void OnStop(object sender, RoutedEventArgs e)
    {
        if (_runCancellation is null || _runCancellation.IsCancellationRequested)
            return;

        StopButton.IsEnabled = false;
        Log("Stopping...");
        if (_inputs.Any(i => i.Kind == PrismInputKind.RunningSkyline))
            Log("  NOTE: a report export already running inside Skyline cannot be recalled - Skyline "
                + "will finish writing that file. PRISM will not use it.");
        _runCancellation.Cancel();
    }

    /// <summary>
    /// Closing the window must not leave the run going. It previously did: the pipeline ran on a
    /// background thread with nothing watching the window, so closing PRISM left the export running
    /// and the file still growing.
    /// </summary>
    protected override void OnClosing(System.ComponentModel.CancelEventArgs e)
    {
        if (_isRunning)
        {
            var answer = MessageBox.Show(
                "A PRISM run is in progress. Close anyway and stop it?"
                + Environment.NewLine + Environment.NewLine
                + "A report export already running inside Skyline cannot be recalled and will finish "
                + "writing its file.",
                "PRISM is running", MessageBoxButton.YesNo, MessageBoxImage.Warning);
            if (answer != MessageBoxResult.Yes)
            {
                e.Cancel = true;
                return;
            }
            _runCancellation?.Cancel();
        }
        SetSkylineFollow(null); // stop polling Skyline's selection
        // The enrichment poster owns its HttpClient (HttpJsonPoster sets _ownsClient when it builds
        // one), and it is created lazily on the first query, so it may never have existed.
        _diffPoster?.Dispose();
        _diffPoster = null;
        base.OnClosing(e);
    }

    /// <summary>Non-null only while a run is in progress; the Stop button's handle on it.</summary>
    private CancellationTokenSource? _runCancellation;

    // Enable Run only once an output directory is set and an input exists (and no run is in progress).
    private void OnOutputDirChanged(object sender, System.Windows.Controls.TextChangedEventArgs e)
    {
        UpdateRunEnabled();
        // Every plot pane reads its inputs from this directory. Ion accounting was missing here,
        // so pointing the box at another run left the previous one's bars, status line and hover
        // readouts on screen under the new path.
        InvalidateQc();
        InvalidateDensity();
        InvalidateDynamicRange();
        InvalidateIonAccounting();
        InvalidateDifferential();
        // The shared dataset cache too: keyed by directory it would never serve the old run, but it
        // would keep both of its levels' matrices in memory until something else was read.
        InvalidateMarkers();
        TakePendingMetadataFile(); // nothing read with the other file is left to keep it for

        // Whether the Ion accounting pane exists AT ALL depends on this directory carrying measured
        // ion accounting, so the rail has to be re-checked here and not only when a pane changes -
        // otherwise pointing an already-open Visualization tab at a measured directory leaves the
        // entry hidden with nothing to suggest it should be there. Guarded because a TextChanged can
        // reach here before the rail exists.
        if (IsInitialized)
            UpdateIonNavVisibility();

        // Invalidating only drops caches. Nothing re-entered the QC pane, so the plots being looked at
        // kept showing the PREVIOUS directory until the user switched panes - while an empty pane
        // seemed to update, because reaching it was itself a switch. So it reloads once the box has
        // been still for a moment.
        _ = ReloadQcIfShownAsync();
    }

    // Each change of the Output directory box is numbered, and only the latest reloads the pane.
    private int _outputDirChange;

    /// <summary>
    /// Reload the QC pane, if it is on screen, for the Output directory box once the box has been still
    /// for <see cref="ReportProbeDelay"/> - the same pause the report buttons wait for, so a path typed
    /// a character at a time is read once rather than once per keystroke.
    /// </summary>
    /// <remarks>
    /// The QC pane only, deliberately. Its loads are Parquet.Net reads serialized through
    /// <see cref="LoadQcAsync"/>. Spectrum density and Differential read merged_data through DuckDB,
    /// and reloading them here could start a second DuckDB read while the previous directory's is
    /// still running - two readers on two threads, which crashes the process (CLAUDE.md, the DuckDB.NET
    /// caution). Those panes still reload on the next visit, as before.
    /// </remarks>
    private async Task ReloadQcIfShownAsync()
    {
        var change = ++_outputDirChange;
        try
        {
            await Task.Delay(ReportProbeDelay);
            if (change != _outputDirChange || !IsInitialized)
                return;
            var pane = VizNavigation.Current(
                ReferenceEquals(MainTabs.SelectedItem, VisualizationTab), VizNav.SelectedIndex);
            if (pane == VizPane.Qc)
                await EnsureQcLoadedAsync();
        }
        catch (Exception ex)
        {
            // Started and not awaited: a reload that fails is logged rather than taking the tool down
            // (UiThreadSafetyTests).
            Log("(Could not reload the pane for the new output directory: " + ex.Message + ")");
        }
    }

    /// <summary>Sample ids from sample_metadata.csv, in file order.</summary>
    private static List<string> ReadSampleIds(string path)
    {
        var ids = new List<string>();
        if (!File.Exists(path))
            return ids;
        var lines = SharedFile.ReadAllLines(path);
        if (lines.Length < 2)
            return ids;
        var header = lines[0].Split(',');
        var idx = Array.IndexOf(header, "sample_id");
        if (idx < 0)
            return ids;
        foreach (var line in lines.Skip(1))
        {
            var fields = line.Split(',');
            if (fields.Length > idx && !string.IsNullOrWhiteSpace(fields[idx]))
                ids.Add(fields[idx]);
        }
        return ids;
    }

    /// <param name="acquiredRawDir">
    /// Directory of instrument data files to read the acquired MS2 total from, or null to skip it.
    /// Captured on the UI thread by the caller, because this method runs on a worker.
    /// </param>
    /// <param name="ionRawDir">
    /// Directory of instrument data files to measure ion accounting from, or null to skip it.
    /// Captured on the UI thread by the caller, because this method runs on a worker.
    /// </param>
    /// <summary>
    /// Everything the ion accounting pass needs from the window, read on the UI thread before the
    /// run starts. Nothing below <see cref="RunPipeline"/> may touch a control.
    /// </summary>
    private sealed record IonRunSettings(
        string? RawDirectory, string? ProductTolerance, string? PrecursorTolerance);

    private void RunPipeline(
        IReadOnlyList<PrismInput> inputs, string outputDir, string? metadataReport, PrismConfig config,
        IonRunSettings ion, CancellationToken cancellationToken)
    {
        Directory.CreateDirectory(outputDir);
        var reportsDir = Path.Combine(outputDir, "skyline-reports");

        // Derive the digestion enzyme from the source document so FASTA-based parsimony matches the search
        // that produced the data instead of the config default. Only relevant when a FASTA map is used;
        // harmless otherwise. The first input that can answer wins.
        foreach (var input in inputs)
        {
            var enzyme = input.TryGetDigestionEnzyme(Log);
            if (enzyme is null)
                continue;
            config.Parsimony.Enzyme = enzyme;
            break;
        }

        // batchAnnotation ensures the user's batch column reaches the generated Replicates report. For a
        // live document the dynamic grid read already picks up every annotation; for a closed document it is
        // how the column gets into the .skyr at all.
        var batchAnnotation = metadataReport is null ? config.Metadata.BatchColumn : null;

        // Results are indexed BY INPUT POSITION, never appended: the pipeline pairs metadata to inputs
        // positionally, so completion order must not leak into the lists (see the assembly below).
        var exports = new ExportedReports?[inputs.Count];

        var degree = ExportParallelism(inputs);
        Log($"Preparing {inputs.Count} input(s) into {reportsDir}"
            + (degree > 1 ? $" ({degree} at a time)..." : "..."));

        var done = 0;
        try
        {
            Parallel.For(0, inputs.Count, new ParallelOptions { MaxDegreeOfParallelism = degree }, i =>
            {
                var input = inputs[i];
                Log($"[{Interlocked.Increment(ref done)}/{inputs.Count}] {input.KindLabel}: "
                    + $"{input.DisplayName} (batch '{input.BatchLabel}')");
                SetInputStatus(input, "exporting...");
                try
                {
                    var exported = input.Prepare(
                        reportsDir, metadataReport, batchAnnotation, SkylineCmdPathOverride, Log,
                        cancellationToken);
                    exports[i] = exported;
                    var size = File.Exists(exported.InputPath) ? new FileInfo(exported.InputPath).Length : 0;
                    SetInputStatus(input,
                        $"{(exported.InputIsParquet ? "parquet" : "CSV")}, {size / (1024.0 * 1024.0):N1} MB"
                        + (exported.ReplicatesCsv is null ? " (no metadata)" : ""));
                }
                catch (Exception ex)
                {
                    SetInputStatus(input, "FAILED: " + ex.Message);
                    throw new InvalidOperationException(
                        $"Input '{input.DisplayName}' (batch '{input.BatchLabel}') failed: {ex.Message}", ex);
                }
            });
        }
        catch (AggregateException ex)
        {
            // Parallel.For wraps worker failures; surface the first one so the user sees which INPUT
            // failed and why, not "One or more errors occurred."
            throw ex.Flatten().InnerExceptions[0];
        }

        var reportPaths = new List<string>(inputs.Count);
        var metadataPaths = new List<string>(inputs.Count);
        var missingMetadata = 0;
        foreach (var exported in exports)
        {
            if (exported is null)
                continue; // unreachable: Parallel.For propagates any failure as an AggregateException
            reportPaths.Add(exported.InputPath);
            if (exported.ReplicatesCsv is not null)
                metadataPaths.Add(exported.ReplicatesCsv);
            else
                missingMetadata++;
        }

        // Metadata is matched to inputs positionally, so a partial set would mis-assign sample types and
        // batches. Use it only when every input produced one; otherwise fall back to name-based typing.
        List<string>? metadata = metadataPaths;
        if (missingMetadata > 0)
        {
            Log($"WARNING: {missingMetadata} of {inputs.Count} input(s) produced no replicate metadata. "
                + "Sample types will be inferred from replicate names for ALL inputs, because per-document "
                + "metadata must line up 1:1 with the inputs to be attributed correctly.");
            metadata = null;
        }

        // Capture what each input knows about DIA isolation windows and save it beside the outputs, so the
        // Spectrum density tab can bin on the real windows later - including when this output directory is
        // reopened with no Skyline running.
        //
        // Runs ALONGSIDE the pipeline, not before it. This is an enrichment for one plot: reading the
        // windows means asking Skyline to open a raw data file, which is normally ~10 s but can take
        // minutes on a slow share - and every second of that used to be time the run had not started.
        // The catalog is written when it finishes; the tab reads the file when it is opened, so landing
        // late costs nothing. Failures are already non-fatal, and now they are not even in the way.
        var isolationTask = Task.Run(() =>
        {
            try
            {
                // Start from whatever this directory already records and merge into it. Save() writes
                // the whole file, so building a fresh catalog here DESTROYED what an earlier run into the
                // same directory had learned - and since the inclusion-list loader was removed there is no
                // way to put a lost scheme back. A batch re-collected now overwrites its own entry; every
                // other entry survives.
                var path = Path.Combine(outputDir, IsolationSchemeCatalog.FileName);
                var catalog = IsolationSchemeCatalog.Load(path) ?? new IsolationSchemeCatalog();
                foreach (var input in inputs)
                    input.CollectIsolationSchemes(catalog, Log, SkylineCmdPathOverride, cancellationToken);
                if (!catalog.IsEmpty)
                    catalog.Save(path);
            }
            catch (OperationCanceledException)
            {
                // Stop was pressed; the pipeline reports the cancellation.
            }
            catch (Exception ex)
            {
                Log("Could not collect isolation windows for the density map: " + ex.Message);
            }
        }, cancellationToken);

        Log($"Running the PRISM pipeline on {reportPaths.Count} report(s): "
            + string.Join(", ", reportPaths.Select(Path.GetFileName)));
        var result = PrismPipeline.Run(
            reportPaths, outputDir, config, metadata, Log, cancellationToken: cancellationToken,
            beforeQcReport: null);
        Log($"Pipeline complete: {result.NPeptides} peptides, {result.NProteins} proteins, "
            + $"{result.NSamples} samples, {result.Batches.Count} batch(es).");

        // Give the window read a little longer to land so the density map has real windows on the
        // first open, but never hold the run open for it - it is bounded and non-fatal either way.
        if (!isolationTask.IsCompleted)
            Log("Still reading the acquisition's isolation windows in the background; the density map "
                + "will use them once it finishes.");
        isolationTask.Wait(TimeSpan.FromSeconds(20));
        RecordIsolationProvenance(outputDir);

        RunIonAccounting(inputs, outputDir, ion, cancellationToken);
    }

    /// <summary>
    /// Copy whatever windows this directory knows about into the run's <c>parameters.json</c>.
    /// </summary>
    /// <remarks>
    /// <para>Runs AFTER the pipeline, because parameters.json does not exist until it writes one -
    /// the isolation read happens alongside the run precisely so it is not in the way, and the
    /// provenance stamp is the part that has to wait for both.</para>
    /// <para>A read still in flight past the wait above leaves an incomplete list here. That is the
    /// right trade: <c>isolation_schemes.xml</c> is the complete record either way, and a run is not
    /// held open for a plot's provenance. Ion accounting re-stamps it if it runs.</para>
    /// </remarks>
    private void RecordIsolationProvenance(string outputDir)
    {
        try
        {
            var catalog = IsolationSchemeCatalog.Load(
                Path.Combine(outputDir, IsolationSchemeCatalog.FileName));
            if (catalog is not null && Provenance.RecordIsolationSchemes(outputDir, catalog))
            {
                Log($"Recorded the acquisition's isolation windows in {Provenance.FileName}, so they "
                    + "survive the data files being moved or deleted.");
            }
        }
        catch (Exception ex)
        {
            Log("Could not record the isolation windows in the provenance file: " + ex.Message);
        }
    }

    /// <summary>
    /// The optional pass over the instrument files, after the pipeline has written its outputs.
    /// </summary>
    /// <remarks>
    /// <para><b>After, not during.</b> It needs <c>merged_data/</c> for the extraction geometry and
    /// <c>peptides_rollup.parquet</c> for which peptides the run kept, so it cannot start before
    /// those exist. Running it last also means a failure here costs the ion accounting and not the
    /// analysis - the pipeline's outputs are already on disk by the time this is called.</para>
    ///
    /// <para><b>Never fatal.</b> A missing reader, an unreadable share, a cohort whose files cannot
    /// be paired - each is reported and returns. The run that produced the peptides and proteins
    /// succeeded, and a QC section is not a reason to tell the user it did not.</para>
    /// </remarks>
    private void RunIonAccounting(
        IReadOnlyList<PrismInput> inputs, string outputDir, IonRunSettings ion,
        CancellationToken cancellationToken)
    {
        var rawDir = ion.RawDirectory;
        if (string.IsNullOrWhiteSpace(rawDir))
            return;

        try
        {
            if (!Directory.Exists(rawDir))
            {
                Log($"Ion accounting: no such data directory, so it was skipped: {rawDir}");
                return;
            }

            OptionalReaders.Register(Log);
            if (IonAccountingReaders.All.Count == 0)
            {
                Log("Ion accounting: this build has no instrument-file reader, so it was skipped.");
                return;
            }

            // Never a default: a guessed tolerance changes how much fragment sharing is found,
            // and nothing on the plot would say the number moved. Two ways to know it, and neither
            // is a guess - what the user typed, and what the document declares.
            var (product, precursor, source) = ResolveIonTolerances(inputs, outputDir, ion);
            if (product is null)
            {
                Log("Ion accounting: the product-ion extraction window is not known, so it was "
                    + "skipped rather than run against a guessed tolerance. A pre-exported report "
                    + "carries no Full-Scan settings, which is why nothing could state it - type it "
                    + "into the 'Product tolerance' box under Ion accounting on the Settings tab, as "
                    + "your document's Transition Settings > Full-Scan states it (e.g. \"10 ppm\").");
                return;
            }

            Log($"Ion accounting: reading {rawDir} with product {product.Describe()}"
                + (precursor is null
                    ? ", no precursor window (the MS2 half only)"
                    : $", precursor {precursor.Describe()}")
                + $" ({source}).");

            // Written down while it is known. The tolerances come from the Skyline document, and a
            // result outlives its document as surely as it outlives the instrument files - after
            // which nothing in the directory can say which window produced its assigned figures,
            // and the window is what decides how much fragment sharing is found. AFTER
            // Provenance.Write, which truncates parameters.json wholesale at Stage 5; this is the
            // same ordering RecordIsolationProvenance needs and for the same reason.
            if (Provenance.RecordExtraction(outputDir, product, precursor, source))
            {
                Log("Recorded the extraction windows in parameters.json, so the numbers stay "
                    + "interpretable once the document has moved on.");
            }

            var scheme = IsolationSchemeResolver.Resolve(outputDir, rawDir, Log);
            if (scheme is null)
            {
                Log("Ion accounting: no isolation scheme with windows could be resolved, so it was "
                    + "skipped.");
                return;
            }

            var result = IonAccountingRun.Compute(
                outputDir, rawDir, scheme, product, precursor,
                Array.Empty<ProteinList>(), sampleTypes: null, log: Log, ct: cancellationToken);

            if (result is null)
                Log("Ion accounting: nothing was measured.");
        }
        catch (OperationCanceledException)
        {
            Log("Ion accounting: stopped. Whatever it had already measured is cached.");
        }
        catch (Exception ex)
        {
            Log($"Ion accounting failed, which does not affect the analysis above: {ex.Message}");
        }
    }

    private void OnIonAccountingOptionChanged(object sender, RoutedEventArgs e)
    {
        var on = IonAccountingCheck.IsChecked == true;
        IonRawDirText.IsEnabled = on;
        IonRawDirBrowse.IsEnabled = on;
        IonProductTolText.IsEnabled = on;
        IonPrecursorTolText.IsEnabled = on;

        if (on)
            RefreshIonDocumentFacts();
    }

    /// <summary>
    /// The extraction tolerances to account against, and where they came from.
    /// </summary>
    /// <remarks>
    /// Reads both sources and hands the precedence to <see cref="IonToleranceChoice"/>, which is
    /// where that rule is documented and tested. What is decided HERE is the document half: across
    /// several documents the FIRST answer wins, with a warning when they disagree - the accounting
    /// applies one tolerance to the whole cohort, so plates acquired differently cannot all be right
    /// under it.
    /// </remarks>
    private (ProductMassTolerance? Product, ProductMassTolerance? Precursor, string Source)
        ResolveIonTolerances(IReadOnlyList<PrismInput> inputs, string outputDir, IonRunSettings ion)
    {
        var typedProduct = ProductMassTolerance.ParseSetting(ion.ProductTolerance);
        var typedPrecursor = ProductMassTolerance.ParseSetting(ion.PrecursorTolerance);
        if (!string.IsNullOrWhiteSpace(ion.ProductTolerance) && typedProduct is null)
        {
            Log($"Ion accounting: could not read the product tolerance \"{ion.ProductTolerance}\". "
                + "Write it as the +/- window the document states, e.g. \"10 ppm\" or \"0.4 m/z\".");
        }

        ProductMassTolerance? product = null;
        ProductMassTolerance? precursor = null;
        foreach (var input in inputs)
        {
            var (p, q) = input.TryGetExtractionTolerances(Log);
            if (p is null)
                continue;
            if (product is not null && !Equals(product, p))
            {
                Log($"Ion accounting: WARNING - {input.DisplayName} states {p.Describe()} where an "
                    + $"earlier input states {product.Describe()}. Using the first; plates acquired "
                    + "differently cannot all be right under one tolerance.");
                continue;
            }
            product ??= p;
            precursor ??= q;
        }

        if (typedProduct is not null && product is not null && !Equals(product, typedProduct))
        {
            Log($"Ion accounting: using the {typedProduct.Describe()} you entered rather than the "
                + $"{product.Describe()} the document states.");
        }

        return IonToleranceChoice.Pick(typedProduct, typedPrecursor, product, precursor);
    }


    private void OnBrowseIonRawDir(object sender, RoutedEventArgs e)
    {
        var dialog = new Microsoft.Win32.OpenFolderDialog
        {
            Title = "Instrument data files for these replicates",
        };

        // The box first when it already points somewhere, so re-browsing lands where you were; the
        // shared start directory otherwise, the way every other picker in this window behaves.
        var current = IonRawDirText.Text?.Trim();
        var start = !string.IsNullOrWhiteSpace(current) && Directory.Exists(current)
            ? current
            : DialogStartDir();
        if (start is not null)
            dialog.InitialDirectory = start;

        if (dialog.ShowDialog(this) == true)
            IonRawDirText.Text = dialog.FolderName;
    }

    /// <summary>
    /// How long Stage 5b waits for the isolation windows: long enough for the normal read (~10 s per
    /// input) plus a slow share, short enough that a read which never returns costs a QC section
    /// rather than the whole run.
    /// </summary>
    private const int IsolationWaitSeconds = 120;

    /// <summary>Optional explicit SkylineCmd.exe path; null means auto-discover (see SkylineCmdLocator).</summary>
    private string? SkylineCmdPathOverride { get; set; }

    /// <summary>
    /// FLOOR under the per-export budget, not the budget itself - see <see cref="PerExportGb"/>, which
    /// scales with the largest document and takes whichever is greater.
    ///
    /// <para>It comes from a measurement of a SMALL document: a 5 MB .sky with a 116 MB .skyd and 87
    /// replicates peaked at ~1.26 GB resident, three at once at 3.7 GB. At that size the figure is
    /// almost entirely Skyline's fixed baseline, which is exactly what makes it a good floor and a
    /// terrible estimate: this constant used to BE the budget, with a comment claiming it "leaves
    /// headroom for documents larger than that", and on 11.3 GB documents the real figure was 22.4 GB.
    /// Do not restore that reading of it.</para>
    /// </summary>
    internal const double GbPerConcurrentExport = 2.5;

    /// <summary>Hard cap on concurrent exports: past this the work is disk-bound, not CPU-bound.</summary>
    private const int MaxConcurrentExports = 4;

    /// <summary>
    /// How many inputs to export at once. Exporting several documents in parallel is a large win -
    /// measured 5.2 s versus ~23 s sequential for three documents - because each export is dominated by
    /// Skyline's startup and its single-threaded document load, so the machine is mostly idle otherwise.
    ///
    /// <para>The binding constraint is MEMORY, not CPU: every headless export is a whole Skyline process
    /// with the document loaded, so RAM scales linearly with concurrency. The degree is therefore budgeted
    /// against installed RAM rather than core count, and capped.</para>
    ///
    /// <para>Inputs that need no export (an already-exported report file) are excluded from the budget -
    /// they cost nothing and would otherwise inflate the estimate.</para>
    /// </summary>
    private int ExportParallelism(IReadOnlyList<PrismInput> inputs)
    {
        var exporting = inputs.Count(i => i.Kind != PrismInputKind.ReportFile);
        if (exporting <= 1)
            return 1; // nothing to overlap

        double totalGb;
        try
        {
            totalGb = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / (1024.0 * 1024 * 1024);
        }
        catch (Exception)
        {
            return 1; // can't size the budget - stay sequential
        }

        // The budget is a FUNCTION OF THE LARGEST DOCUMENT, not a constant. See PerExportGb.
        var perExportGb = PerExportGb(inputs, out var largest, out var largestGb);

        // What is FREE matters as much as what is installed, and this used to ignore it. PRISM normally
        // runs as a Skyline external tool, so the common case is a Skyline ALREADY holding one of these
        // documents - about 2x its .sky, so ~21 GB for the 10.6 GB plate in the logged run. Budgeting
        // against installed RAM counts that memory as available twice.
        //
        // The old code knew this - the warning below says "an open Skyline holding a big document is
        // usually the difference" - but only said it on the way to failing. Now it is part of the
        // decision.
        var machine = MachineMemory.Read();
        var availableGb = machine?.AvailableGb;
        var byMemory = ExportsThatFit(totalGb, availableGb, perExportGb);

        // byMemory == 0 means not even ONE export is expected to fit. Clamping silently to 1 - which is
        // what this did - tells the user nothing and then fails deep inside Skyline, which reports memory
        // exhaustion as a stall rather than an error. Say it plainly instead, with the number that would
        // let them act: an open Skyline holding a big document is usually the difference.
        if (byMemory == 0)
        {
            // Falling short of the BUDGET is not the same as not fitting the MACHINE, and only the second
            // is worth alarming about. The budget is deliberately conservative - 60%, and since free
            // memory is always <= installed it is the free bound that decides - so coming up short of it
            // usually just means "do not overlap". Alarming anyway cried wolf in a real run: 33 GB free,
            // one export needing 21 GB, and the user was told to close Skyline windows for an export that
            // fitted with 12 GB to spare. A warning whose advice is unnecessary gets ignored when it is not.
            if (OneExportFitsInFreeMemory(availableGb, perExportGb))
            {
                Log($"Exporting one document at a time: '{largest}' is {largestGb:N1} GB, so each export "
                    + $"is budgeted {perExportGb:N1} GB - more than the budget allows to overlap"
                    + (availableGb is not null ? $", though it fits the {availableGb:N0} GB free" : "")
                    + ".");
                return 1;
            }

            Log($"WARNING: '{largest}' is {largestGb:N1} GB, so one export alone is expected to need "
                + $"about {perExportGb:N0} GB, which does not fit the "
                + $"{availableGb:N0} GB free on this {totalGb:N0} GB machine. Exporting one at a time, but "
                + "close other Skyline windows first, because a Skyline that runs out of memory stops "
                + "making progress and does not recover when memory is freed.");
            return 1;
        }

        var degree = Math.Max(1, Math.Min(Math.Min(byMemory, MaxConcurrentExports), exporting));
        // Naming the free figure makes the choice auditable: "one at a time on a 64 GB machine" reads as
        // a bug until you know 23 GB of it was already spoken for.
        var freeNote = availableGb is not null ? $", {availableGb:N0} GB free" : "";
        if (degree > 1)
            Log($"Exporting up to {degree} documents at a time ({totalGb:N0} GB RAM{freeNote}, budgeting "
                + $"{perExportGb:N1} GB per export for '{largest}' at {largestGb:N1} GB).");
        else
            Log($"Exporting one document at a time: '{largest}' is {largestGb:N1} GB, so each export is "
                + $"budgeted {perExportGb:N1} GB and {totalGb:N0} GB RAM{freeNote} is not enough to "
                + "overlap safely.");
        return degree;
    }

    /// <summary>
    /// RAM to assume for ONE concurrent export, from the largest document being exported.
    ///
    /// <para><b>Why this cannot be a constant.</b> It was one - 2.5 GB - and the benchmark behind it
    /// varied CONCURRENCY while holding document size fixed: a 5 MB .sky with a 116 MB .skyd peaked at
    /// 1.26 GB, three at once at 3.7 GB, so 2.5 GB looked like generous headroom. At that size the
    /// figure is almost entirely Skyline's fixed baseline, so the measurement could not see the term
    /// that dominates on a big document. Measured on a 2-plate cohort of 11.3 GB documents: 22.4 GB and
    /// 17.2 GB resident, roughly 1.5-2x the .sky. The constant was off by about 8x, and PRISM chose two
    /// concurrent exports on a 64 GB machine, ran it down to 4.5 GB free, and starved one of them.</para>
    ///
    /// <para><b>Sized off the LARGEST input, not the mean.</b> One 11 GB document among ninety small
    /// ones still needs its own headroom, and an average would hide it entirely.</para>
    ///
    /// <para>The <see cref="GbPerConcurrentExport"/> floor keeps the many-small-documents case exactly
    /// as it was: for a 100 MB document the baseline still dominates, the floor still applies, and the
    /// chosen concurrency is unchanged.</para>
    ///
    /// <para><b>The DOCUMENT's size, not the input file's.</b> A <c>.sky.zip</c> is compressed and
    /// carries the chromatogram cache besides, so its own length says little about what Skyline will
    /// load: a measured Panorama plate is 13.7 GB as an archive and 4.4 GB as a document.
    /// <see cref="PrismInput.DocumentBytes"/> reads the entry's uncompressed length instead.</para>
    /// </summary>
    internal static double PerExportGb(
        IReadOnlyList<PrismInput> inputs, out string largest, out double largestGb)
    {
        largest = "";
        long largestBytes = 0;
        foreach (var input in inputs)
        {
            var bytes = input.DocumentBytes();   // 0 for an input that is not exported
            if (bytes <= largestBytes)
                continue;
            largestBytes = bytes;
            largest = input.DisplayName;
        }
        largestGb = largestBytes / (1024.0 * 1024 * 1024);
        return PerExportGbForBytes(largestBytes);
    }

    /// <summary>The budget arithmetic alone, so it can be tested without an 11 GB fixture on disk.</summary>
    internal static double PerExportGbForBytes(long largestSkyBytes) =>
        Math.Max(GbPerConcurrentExport, SkyToMemoryFactor * largestSkyBytes / (1024.0 * 1024 * 1024));

    /// <summary>
    /// How many exports of <paramref name="perExportGb"/> fit in 60% of this machine's RAM. ZERO is a
    /// meaningful answer - not even one is expected to fit - and the caller must say so rather than
    /// clamping silently, which is what hid the problem before.
    /// </summary>
    internal static int ExportsThatFit(double totalGb, double perExportGb) =>
        perExportGb <= 0 ? 0 : (int)Math.Floor(totalGb * MemoryFractionForExports / perExportGb);

    /// <summary>
    /// How many exports fit, bounded by BOTH the installed RAM and what is free right now - the smaller
    /// of the two, since either can be the binding constraint.
    ///
    /// <para>Free matters because PRISM normally runs as a Skyline external tool, so the usual case is a
    /// Skyline ALREADY holding one of the documents about to be exported - roughly 2x its .sky, so ~21 GB
    /// for the 10.6 GB plate in the logged run. Budgeting against installed RAM alone counts that memory
    /// as available twice, and the penalty for getting it wrong is not slowness: a starved Skyline stops
    /// making progress and does NOT recover when memory is freed.</para>
    ///
    /// <para>The same 60% fraction applies to the free figure. On Windows the available count includes the
    /// standby list, so a warm page cache does not make the machine look artificially full.</para>
    ///
    /// <para><paramref name="availableGb"/> is null when the query failed; the installed bound then stands
    /// alone, which is what this did before free memory was consulted at all.</para>
    /// </summary>
    internal static int ExportsThatFit(double totalGb, double? availableGb, double perExportGb) =>
        Math.Min(
            ExportsThatFit(totalGb, perExportGb),
            ExportsThatFit(availableGb ?? totalGb, perExportGb));

    /// <summary>
    /// Whether ONE export is expected to fit the memory that is actually free, keeping
    /// <see cref="SystemReserveGb"/> back. Deliberately a different question from the budget in
    /// <see cref="ExportsThatFit(double, double?, double)"/>: the budget decides how many exports may
    /// OVERLAP and is conservative on purpose, whereas this decides whether the run is likely to fail at
    /// all, which is the only thing worth warning about. Conflating the two produced a warning telling a
    /// user to close Skyline windows for an export that fitted in free memory with 12 GB to spare.
    ///
    /// <para>True when there is no reading, because an advisory number that could not be read must not be
    /// able to raise an alarm.</para>
    /// </summary>
    internal static bool OneExportFitsInFreeMemory(double? availableGb, double perExportGb) =>
        availableGb is null || perExportGb <= availableGb.Value - SystemReserveGb;

    /// <summary>
    /// Held back from free memory before deciding that an export cannot fit at all: the OS, this tool,
    /// and Skyline's own fixed baseline (measured at ~1.26 GB on a small document) all need room. A floor
    /// chosen to be comfortably enough rather than a measurement - the figure it guards is itself an
    /// estimate, so precision here would be false.
    /// </summary>
    internal const double SystemReserveGb = 4.0;

    /// <summary>
    /// Share of RAM exports may use. The merge that follows sizes itself against RAM too, but it runs
    /// after every export has exited, so the two never overlap.
    /// </summary>
    private const double MemoryFractionForExports = 0.6;

    /// <summary>
    /// Resident memory a headless Skyline needs per GB of .sky, measured at 1.5x and 2.0x on two 11.3 GB
    /// documents. 2.0 takes the worse of the two rather than the average: under-budgeting does not merely
    /// slow the run down, it wedges a Skyline permanently.
    /// </summary>
    internal const double SkyToMemoryFactor = 2.0;

    private void SetInputStatus(PrismInput input, string status)
    {
        if (Dispatcher.CheckAccess())
            input.Status = status;
        else
            Dispatcher.BeginInvoke(new Action(() => input.Status = status));
    }

    // Cached QC matrices ([features, samples], LOG2) keyed by "view|level" (view in raw/corrected).
    private readonly Dictionary<string, (double[,] FeaturesBySamples, List<string> Samples, double[]? MeanRt)> _qcData = new();

    /// <summary>
    /// The per-sample score and per-marker loadings the run recorded, or null when it did not use
    /// marker normalization. Read once, beside the matrices.
    /// </summary>
    private MarkerNormalizationReport? _markerReport;
    private Dictionary<string, string> _qcTypes = new();

    // Hover state, shared by every QC plot that supports it - PCA and Marker score today: the points
    // currently drawn (data coordinate + the replicate name to SHOW, already stripped of the merged
    // batch suffix) and the highlight overlay (a ring marker + a text label). Recreated on every render
    // because Plot.Clear() drops all plottables; left null by the plots that do not support hovering
    // (CV, intensity), which makes the handler a no-op for them.
    private List<(ScottPlot.Coordinates Loc, string Name)>? _hoverPoints;
    private ScottPlot.Plottables.Marker? _hoverMarker;
    private ScottPlot.Plottables.Text? _hoverText;
    private string? _qcOutputDir;
    // The QC pane's own snapshot of the Replicates-report annotations for _qcOutputDir. Its own, not the
    // window's: the Ion accounting pane holds a separate one for the directory IT is showing, so neither
    // pane can install annotations the other's cached data was not exported with.
    private ReplicateAnnotations _qcAnnotations = ReplicateAnnotations.Empty;

    /// <summary>
    /// Grouping columns that do NOT come from a Skyline Replicates report: the run's own
    /// <c>sample_metadata.csv</c> (which contributes <c>batch</c>). The additional metadata the
    /// Differential and Markers panes join is <see cref="_qcJoinedAnnotations"/>.
    ///
    /// <para>This is what let the QC PCA be used at all on a CLI-produced run. The Replicates
    /// report is written only when PRISM exported it from a Skyline document, so without it the
    /// Group-by dropdown offered nothing but Sample Type - and a batch-correction tool that cannot
    /// color its PCA by batch is the wrong way round. A second PCA was built elsewhere in the
    /// window partly to work around exactly this.</para>
    /// </summary>
    private SampleAnnotationTable _qcExtraAnnotations = SampleAnnotationTable.Empty;

    // The additional metadata file's columns for the run this pane shows, apart from the run's own so that
    // another file replaces them; and the directory and file they were joined for, null to join again.
    private SampleAnnotationTable _qcJoinedAnnotations = SampleAnnotationTable.Empty;
    private (string Dir, string File)? _qcJoinedFor;
    private int _qcJoinRequest; // the latest join; an earlier one still reading must not replace it
    private bool _suppressQcRender;

    /// <summary>
    /// Make the next visit to the QC pane read the box's directory again. Only the key is dropped: the
    /// matrices may be in the middle of being filled by a load on a worker, and the next load replaces
    /// them whole.
    /// </summary>
    private void InvalidateQc() => _qcOutputDir = null;

    // The QC load in flight, if any. A load fills _qcData from a worker thread, so two at once - a run
    // finishing while the pane reloads for a changed directory - would fill one dictionary from two
    // threads. Every load goes through LoadQcAsync, which waits for the previous one.
    private Task _qcLoading = Task.CompletedTask;

    private async Task LoadQcAsync(string outputDir)
    {
        // A loop, not one await: another caller may have started a load while this one waited.
        while (!_qcLoading.IsCompleted)
            await _qcLoading;
        _qcLoading = Task.Run(() => LoadQcMatrices(outputDir));
        await _qcLoading;
    }

    // Loads the QC parquet matrices into _qcData. Safe to call on a background thread (no UI access
    // except Log, which marshals to the dispatcher). RenderQc() is invoked separately on the UI thread.
    // Call it through LoadQcAsync, never directly.
    private void LoadQcMatrices(string outputDir)
    {
        try
        {
            _qcOutputDir = outputDir;
            _qcTypes = ReadSampleTypes(Path.Combine(outputDir, "sample_metadata.csv"));
            _qcData.Clear();
            // Reset BEFORE the reads, beside the matrices: a failure below must not leave the previous
            // directory's annotations installed under this directory's data.
            _qcAnnotations = ReplicateAnnotations.Empty;
            _qcExtraAnnotations = SampleAnnotationTable.Empty;
            LoadQcMatrix("raw|peptide", Path.Combine(outputDir, "peptides_rollup.parquet"), isLinear: false);
            LoadQcMatrix("corrected|peptide", Path.Combine(outputDir, "corrected_peptides.parquet"), isLinear: true);
            LoadQcMatrix("raw|protein", Path.Combine(outputDir, "proteins_raw.parquet"), isLinear: false);
            LoadQcMatrix("corrected|protein", Path.Combine(outputDir, "corrected_proteins.parquet"), isLinear: true);
            _markerReport = MarkerNormalizationReport.Read(outputDir);
            _qcAnnotations = ReplicateAnnotations.Read(Path.Combine(outputDir, "skyline-reports"), Log);
            // sample_type is left out: the QC pane already offers it as "Sample Type" from
            // _qcTypes, and the same grouping under two spellings is only confusing.
            _qcExtraAnnotations = SampleAnnotationTable.Read(
                Path.Combine(outputDir, "sample_metadata.csv"), "sample_id", "sample", "sample_type");
        }
        catch (Exception ex)
        {
            Log("(QC data load skipped: " + ex.Message + ")");
        }
    }

    private void LoadQcMatrix(string key, string path, bool isLinear)
    {
        if (!File.Exists(path))
            return;
        var table = ParquetTable.Load(path);
        var sampleCols = table.ColumnNames.Where(_qcTypes.ContainsKey).ToList();
        if (sampleCols.Count == 0)
            return;
        var n = table.RowCount;
        var m = new double[n, sampleCols.Count];
        for (var j = 0; j < sampleCols.Count; j++)
        {
            var col = table.GetDouble(sampleCols[j]);
            for (var i = 0; i < n; i++)
            {
                var v = col[i];
                m[i, j] = !v.HasValue ? double.NaN : (isLinear ? Math.Log2(v.Value) : v.Value);
            }
        }
        double[]? meanRt = null;
        if (table.HasColumn("mean_rt"))
        {
            var rt = table.GetDouble("mean_rt");
            meanRt = new double[n];
            for (var i = 0; i < n; i++)
                meanRt[i] = rt[i] ?? double.NaN;
        }
        _qcData[key] = (m, sampleCols, meanRt);
    }

    // Sample IDs carry a "<replicate>__@__<batch>" suffix, added during merge so identical replicate names
    // from different batches / source documents stay distinct. When every sample in the dataset shares the
    // SAME suffix (a single batch/source), it is redundant noise, so strip it for display. When suffixes
    // differ (a real multi-batch merge), keep them so the replicates remain distinguishable.
    private static List<string> StripSharedBatchSuffix(IReadOnlyList<string> display, IReadOnlyList<string> allSamples)
    {
        const string sep = "__@__";
        string? suffix = null;
        foreach (var n in allSamples)
        {
            var i = n.IndexOf(sep, StringComparison.Ordinal);
            if (i < 0)
                return display.ToList(); // a sample has no suffix -> leave everything as-is
            var s = n[i..];
            if (suffix is null)
                suffix = s;
            else if (!string.Equals(suffix, s, StringComparison.Ordinal))
                return display.ToList(); // suffixes differ -> keep them
        }
        return display.Select(n =>
        {
            var i = n.IndexOf(sep, StringComparison.Ordinal);
            return i >= 0 ? n[..i] : n;
        }).ToList();
    }

    /// <summary>
    /// The zero-based component a PC dropdown is pointing at, or <paramref name="fallback"/> before
    /// the combo has been populated (the first render happens during window construction).
    /// </summary>
    private static int SelectedPcIndex(System.Windows.Controls.ComboBox combo, int fallback)
    {
        var text = (combo?.SelectedItem as System.Windows.Controls.ComboBoxItem)?.Content as string;
        return int.TryParse(text, out var n) && n >= 1 ? n - 1 : fallback;
    }

    /// <summary>
    /// A QC sample's value in a Group-by column, from the QC pane's own annotation snapshot; the
    /// synthetic Sample Type column falls back to sample_metadata.csv when no Replicates report is available.
    /// </summary>
    // Source order is deliberate: the document's own Replicates report first (it is what the
    // person analysing the data curated in Skyline), then the run's sample_metadata.csv and any
    // joined clinical table, then the sample type. Each step only runs when the one before it had
    // nothing, so a richer source adds columns without overriding an annotation Skyline exported.
    private string SampleAnnotation(string sampleId, string column)
    {
        var value = _qcAnnotations.ValueOf(sampleId, column);
        if (!string.IsNullOrEmpty(value))
            return value;
        value = _qcExtraAnnotations.ValueOf(sampleId, column);
        if (!string.IsNullOrEmpty(value))
            return value;
        value = _qcJoinedAnnotations.ValueOf(sampleId, column);
        if (!string.IsNullOrEmpty(value))
            return value;
        if (column.Replace(" ", "").Equals("SampleType", StringComparison.OrdinalIgnoreCase))
            return _qcTypes.GetValueOrDefault(sampleId, "");
        return "";
    }

    // Fill the Group-by column combo from the Replicates report (default Sample Type) and its values.
    private void PopulateGroupCombos()
    {
        _suppressQcRender = true;
        // QcGroupColumns, not inline: which columns this offers is the whole point of reading
        // sample_metadata.csv and of publishing a clinical join here, and both are silent when
        // wrong. See QcGroupColumnsTests.
        var columns = QcGroupColumns.Offer(
            _qcAnnotations.Columns, _qcExtraAnnotations.Columns.Concat(_qcJoinedAnnotations.Columns));
        QcGroupByCombo.Items.Clear();
        foreach (var c in columns)
            QcGroupByCombo.Items.Add(c);
        QcGroupByCombo.SelectedIndex = QcGroupColumns.DefaultIndex(columns);
        PopulateValueCombo();
        _suppressQcRender = false;
    }

    /// <summary>
    /// Bring the additional metadata's columns in <see cref="_qcJoinedAnnotations"/> up to date for
    /// <paramref name="dir"/>. Returns whether they were read again.
    /// </summary>
    /// <remarks>
    /// Values are taken from the joined dataset rather than read from the CSV on purpose: the join picked
    /// a key column by best match rate, and re-deriving it here could pick a different one and color the
    /// plot by a slightly different assignment than the one the user is reading the Volcano against.
    /// </remarks>
    private async Task<bool> EnsureQcJoinedAsync(string dir)
    {
        if (_clinicalCsvPath is not { } file || _qcJoinedFor == (dir, file))
            return false;
        var level = File.Exists(Path.Combine(dir, "corrected_proteins.parquet"))
            ? FeatureLevel.Protein
            : FeatureLevel.Peptide;
        if (RunDirectoryMustNotBeRead(dir) && !CorrectedDatasetIsLoaded(dir, level))
            return false;

        var joined = SampleAnnotationTable.Empty;
        string? status;
        var failed = false;
        _qcJoinedFor = (dir, file);
        var request = ++_qcJoinRequest;
        try
        {
            var ds = await GetCorrectedDatasetAsync(dir, level);
            joined = QcGroupColumns.JoinedAnnotations(ds);
            status = ds.AdditionalMetadataStatus;
        }
        catch (Exception ex)
        {
            status = "Additional metadata: not added to these plots, because the run could not be read: " + ex.Message;
            failed = true;
        }

        if (request != _qcJoinRequest || _qcJoinedFor != (dir, file))
            return false; // another file or directory was chosen while this was read
        _qcJoinedAnnotations = joined;
        ShowMetadataText(QcMetadataText, status);
        if (failed)
            _qcJoinedFor = null; // tried again on the next visit
        return true;
    }

    /// <summary>Rebuild the grouping lists for changed columns, keeping what is selected where it still exists.</summary>
    private void RefreshGroupCombos()
    {
        var column = ComboText(QcGroupByCombo, "");
        var ticked = SelectedGroupValues();
        var all = _qcGroupValues.All(v => v.IsSelected);
        PopulateGroupCombos();
        if (!QcGroupByCombo.Items.Contains(column))
            return;
        _suppressQcRender = true;
        QcGroupByCombo.SelectedItem = column;
        PopulateValueCombo();
        // With nothing ticked every sample is shown. So it is left there if every value was ticked, or if one
        // that was has gone: under a new name its samples would be dropped from the plots unasked.
        if (!all && ticked.All(t => _qcGroupValues.Any(v => QcGroupFilter.Comparer.Equals(v.Name, t))))
            foreach (var v in _qcGroupValues)
                v.IsSelected = ticked.Contains(v.Name);
        UpdateGroupSummary();
        _suppressQcRender = false;
    }

    /// <summary>
    /// One tickable value in the Group-by value dropdown. Several can be on at once so related groups can
    /// be compared without the rest - the case that motivated it is the control-correlation heatmap, where
    /// you want Quality Control AND Standard together but not the unknowns.
    /// </summary>
    private sealed class QcGroupValue : System.ComponentModel.INotifyPropertyChanged
    {
        private bool _isSelected;

        public required string Name { get; init; }

        /// <summary>Raised on tick/untick so the window can re-render and refresh the summary text.</summary>
        public Action? Changed { get; init; }

        public bool IsSelected
        {
            get => _isSelected;
            set
            {
                if (_isSelected == value)
                    return;
                _isSelected = value;
                PropertyChanged?.Invoke(this, new System.ComponentModel.PropertyChangedEventArgs(nameof(IsSelected)));
                Changed?.Invoke();
            }
        }

        public event System.ComponentModel.PropertyChangedEventHandler? PropertyChanged;
    }

    private List<QcGroupValue> _qcGroupValues = new();

    /// <summary>
    /// The ticked values, or an empty set meaning "no filter - every sample". Callers compare with
    /// <see cref="StringComparer.OrdinalIgnoreCase"/> because annotation spellings vary by source.
    /// </summary>
    private HashSet<string> SelectedGroupValues()
    {
        var set = new HashSet<string>(QcGroupFilter.Comparer);
        foreach (var v in _qcGroupValues.Where(v => v.IsSelected))
            set.Add(v.Name);
        return set;
    }

    private void PopulateValueCombo()
    {
        var column = ComboText(QcGroupByCombo, "");
        var values = new SortedSet<string>(StringComparer.Ordinal);
        if (!string.IsNullOrEmpty(column) && _qcData.Count > 0)
        {
            foreach (var s in _qcData.Values.First().Samples)
            {
                var v = SampleAnnotation(s, column);
                if (!string.IsNullOrEmpty(v))
                    values.Add(v);
            }
        }

        _qcGroupValues = values
            .Select(v => new QcGroupValue { Name = v, Changed = OnGroupValueToggled })
            .ToList();
        QcGroupCombo.ItemsSource = _qcGroupValues;
        UpdateGroupSummary();
    }

    private void OnGroupValueToggled()
    {
        UpdateGroupSummary();
        if (!_suppressQcRender)
            RenderQc();
    }

    /// <summary>The closed-state text: the dropdown itself shows tick boxes, not a selected item.</summary>
    private void UpdateGroupSummary()
    {
        if (QcGroupCombo is null)
            return;
        var selected = _qcGroupValues.Where(v => v.IsSelected).Select(v => v.Name).ToList();
        QcGroupCombo.Text = QcGroupFilter.Summarize(selected, _qcGroupValues.Count);
    }

    /// <summary>
    /// Tick exactly <paramref name="wanted"/> (those that exist), leaving the rest clear. Used to default
    /// the control-correlation heatmap to the control types.
    /// </summary>
    private bool SelectGroupValues(IEnumerable<string> wanted)
    {
        var want = new HashSet<string>(wanted, StringComparer.OrdinalIgnoreCase);
        var matched = _qcGroupValues.Where(v => want.Contains(v.Name)).ToList();
        if (matched.Count == 0)
            return false;
        foreach (var v in _qcGroupValues)
            v.IsSelected = want.Contains(v.Name);
        UpdateGroupSummary();
        return true;
    }

    private void OnGroupByChanged(object sender, System.Windows.Controls.SelectionChangedEventArgs e)
    {
        if (_suppressQcRender)
            return;
        _suppressQcRender = true;
        try
        {
            PopulateValueCombo();
        }
        finally
        {
            // Or an exception here leaves the flag stuck and every later change to the pane silent.
            _suppressQcRender = false;
        }
        RenderQc();
    }

    private void OnQcChanged(object sender, System.Windows.Controls.SelectionChangedEventArgs e)
    {
        // IsInitialized, not just the suppress flag: the PC pickers preselect a component in XAML
        // (<ComboBoxItem IsSelected="True">), so WPF raises SelectionChanged from that ComboBox's
        // EndInit - part way through InitializeComponent, when QcPlot and QcImage are declared below
        // it and their fields are still null. RenderQc reaches them through ShowQcMessage on an empty
        // run, which threw an NRE out of the window's constructor: a startup crash, not a handler
        // error. See XamlInitializationOrderTests.
        if (!IsInitialized || _suppressQcRender)
            return;
        RenderQc();
    }

    // PCA / CV / Intensity are live ScottPlot; the rest are the qc_report.html plots rendered as
    // static images by the same PlotRenderer.
    private static readonly HashSet<string> InteractivePlots = new()
    {
        "PCA", "Marker score", "Marker loadings", "CV distribution", "Intensity distribution",
    };

    /// <summary>
    /// The plots that describe the marker normalization rather than the matrix. They read
    /// marker_normalization.csv, so View and Level do not apply to them.
    /// </summary>
    private static bool IsMarkerPlot(string kind) => QcPlotChrome.IsMarkerPlot(kind);

    /// <summary>
    /// Plots of the marker PANEL rather than the samples. These read marker_normalization.csv alone, so
    /// the replicate filter and the Group-by column cannot change them - which is why they both bypass
    /// the filter and grey those controls out.
    /// </summary>
    private static bool IsPerMarkerPlot(string kind) => kind is "Marker loadings";

    private void RenderQc()
    {
        if (QcViewCombo is null)
            return;
        if (_qcData.Count == 0)
        {
            // Before this, RenderQc simply returned and the panel kept ScottPlot's raw default -
            // unstyled, ungridded to no scale, and silent about why it was blank.
            ShowQcMessage("No results yet - run PRISM, or point the output directory at a finished run.");
            return;
        }
        var kind = ComboText(QcPlotCombo, "PCA");
        UpdateQcControls(kind); // may force Level=Peptide and grey out Level/View for RT plots
        var view = ComboText(QcViewCombo, "Corrected").ToLowerInvariant();
        var level = ComboText(QcLevelCombo, "Peptide").ToLowerInvariant();
        if (InteractivePlots.Contains(kind))
            RenderInteractiveQc(kind, view, level);
        else
            RenderStaticQc(kind, view, level);
    }

    // RT plots are peptide-only (proteins have no RT); RT-binned CV is inherently a before-vs-after plot.
    // Force Level to Peptide and grey out the selectors that don't apply so they can't be mis-set.
    private void UpdateQcControls(string kind)
    {
        var isRt = kind is "RT-lowess" or "RT-binned CV" or "RT-bin boxplot";
        var beforeAfter = kind == "RT-binned CV";

        // The component pair means nothing to a CV or intensity plot, so it is hidden rather than
        // grayed: a disabled control still invites a click, and this row is already crowded.
        var isPca = kind == "PCA";
        var pcVisibility = isPca ? Visibility.Visible : Visibility.Collapsed;
        QcPcLabel.Visibility = pcVisibility;
        QcPcXCombo.Visibility = pcVisibility;
        QcPcYCombo.Visibility = pcVisibility;
        if (isRt && QcLevelCombo.SelectedIndex != 0)
        {
            _suppressQcRender = true;
            QcLevelCombo.SelectedIndex = 0; // Peptide
            _suppressQcRender = false;
        }
        // The marker plots read marker_normalization.csv, which is one score per replicate for the whole
        // run - there is no before/after and no peptide/protein version of it, so grey both out rather
        // than letting a setting be changed that cannot change the plot.
        var isMarker = IsMarkerPlot(kind);
        QcLevelCombo.IsEnabled = !isRt && !isMarker;       // RT plots: peptide only
        QcViewCombo.IsEnabled = !beforeAfter && !isMarker; // RT-binned CV shows before AND after

        // Marker loadings is per-MARKER, not per-sample: it plots one bar for each protein in the panel,
        // so grouping and filtering replicates cannot change it. Leaving those live invites the reading
        // that the bars are group-specific, which they are not. Marker score is the opposite - Group-by
        // is the entire question there - so it keeps both.
        var perMarker = IsPerMarkerPlot(kind);
        QcGroupByCombo.IsEnabled = !perMarker;
        QcGroupCombo.IsEnabled = !perMarker;

        // "Control correlation" is about the CONTROLS: the useful reading is that QC samples correlate
        // with each other and standards with each other, but the two do not cross. Showing every sample
        // buries that in the unknowns, and disagrees with the HTML report, which computes this heatmap
        // over reference+QC only. So default to the control types - but only when nothing is ticked, so
        // an explicit choice is never overridden.
        if (kind == "Control correlation" && SelectedGroupValues().Count == 0)
        {
            // Only when this column actually has control values - on a Condition annotation there are
            // none, and ticking nothing would leave an empty plot.
            var controls = QcGroupFilter.ControlsAmong(_qcGroupValues.Select(v => v.Name));
            if (controls.Count > 0)
            {
                _suppressQcRender = true;
                SelectGroupValues(controls);
                _suppressQcRender = false;
            }
        }
    }

    private void RenderInteractiveQc(string kind, string view, string level)
    {
        QcImage.Visibility = Visibility.Collapsed;
        QcPlot.Visibility = Visibility.Visible;
        var plt = QcPlot.Plot;
        plt.Clear();
        QcPlotChrome.Reset(plt);
        if (!_qcData.TryGetValue($"{view}|{level}", out var d) || d.Samples.Count < 2)
        {
            ShowQcMessage($"No {view} {level} data yet - run PRISM first.");
            return;
        }
        // Optional group filter driven by a Replicates-report column; several values may be ticked.
        var column = ComboText(QcGroupByCombo, "Sample Type");

        // Marker loadings is per-MARKER: it reads marker_normalization.csv and never touches the sample
        // matrix, so it must not be gated on the replicate filter below. Gating it created a dead end -
        // a filter matching fewer than 2 samples bailed with a message, while the controls that would
        // clear the filter were disabled for this very plot kind, leaving no way out but to switch
        // plots, untick, and switch back.
        if (IsPerMarkerPlot(kind))
        {
            try
            {
                DrawMarkerLoadings(plt);
            }
            catch (Exception ex)
            {
                QcPlotChrome.Reset(plt);
                plt.Title("render failed: " + ex.Message);
            }
            PlotRenderer.StyleQcPlot(plt);
            plt.Axes.AutoScale();
            QcPlot.Refresh();
            return;
        }
        var selected = SelectedGroupValues();
        var cols = Enumerable.Range(0, d.Samples.Count).ToList();
        var groupLabel = "all";
        if (selected.Count > 0)
        {
            cols = cols.Where(i => selected.Contains(SampleAnnotation(d.Samples[i], column))).ToList();
            if (cols.Count < 2)
            {
                plt.Title($"Fewer than 2 samples with {column} = {GroupLabel()}.");
                QcPlot.Refresh();
                return;
            }
            groupLabel = GroupLabel();
        }
        var matrix = cols.Count == d.Samples.Count ? d.FeaturesBySamples : SelectColumns(d.FeaturesBySamples, cols);
        var types = cols.Select(i => _qcTypes.GetValueOrDefault(d.Samples[i], "unknown")).ToList();
        // PCA colors each point by its Group-by column value, so the groups show as distinct colors.
        var colorLabels = cols.Select(i =>
        {
            var v = SampleAnnotation(d.Samples[i], column);
            return string.IsNullOrEmpty(v) ? "(none)" : v;
        }).ToList();

        // Cleared first, then set by whichever draw supports hovering (PCA and Marker score do).
        // A plot that leaves it null gets no hover, which is what the CV and intensity plots want.
        _hoverPoints = null;
        _hoverMarker = null;
        _hoverText = null;
        // Replicate name per plotted column, with the shared __@__<batch> suffix stripped when redundant.
        var sampleNames = StripSharedBatchSuffix(cols.Select(i => d.Samples[i]).ToList(), d.Samples);
        try
        {
            switch (kind)
            {
                case "Marker score":
                    _hoverPoints = DrawMarkerScore(
                        plt, cols.Select(i => d.Samples[i]).ToList(), sampleNames, column);
                    break;
                case "CV distribution": DrawCv(plt, matrix, colorLabels, level, view, groupLabel); break;
                case "Intensity distribution": DrawIntensity(plt, matrix, colorLabels, level, view, groupLabel); break;
                default:
                    _hoverPoints = DrawPca(plt, matrix, colorLabels, sampleNames, level, view,
                        groupLabel, SelectedPcIndex(QcPcXCombo, 0), SelectedPcIndex(QcPcYCombo, 1));
                    break;
            }
        }
        catch (Exception ex)
        {
            _hoverPoints = null;
            // A draw method that threw part-way may already have installed its tick generators, so a
            // bare title would sit over another plot's axes - the state this whole change removes.
            QcPlotChrome.Reset(plt);
            plt.Title("render failed: " + ex.Message);
        }
        // The Plot is reused across view/level/type switches, so fit the axes to the current data.
        PlotRenderer.StyleQcPlot(plt); // big fonts, thick left+bottom axes (matches the static plots)
        plt.Axes.AutoScale();
        if (kind == "CV distribution") // bar plot: sit the bars on the x-axis (y starts at 0)
            plt.Axes.SetLimitsY(0, plt.Axes.GetLimits().Top);
        // Added AFTER autoscaling so the initially-hidden overlay doesn't skew the axis limits.
        if (_hoverPoints is { Count: > 0 })
            AddHoverOverlay(plt, _hoverPoints[0].Loc);
        QcPlot.Refresh();
    }

    private static double[,] SelectColumns(double[,] m, IReadOnlyList<int> cols)
    {
        var nF = m.GetLength(0);
        var sub = new double[nF, cols.Count];
        for (var j = 0; j < cols.Count; j++)
            for (var f = 0; f < nF; f++)
                sub[f, j] = m[f, cols[j]];
        return sub;
    }

    // Control-correlation heatmap + RT plots: the same plots qc_report.html generates, rendered as a
    // static image (they don't need zoom/pan). Reuses PlotRenderer so they match the report exactly.
    // Maps an interactive selection to the PNG stem the QC report writes under qc_plots/.
    // Column indices (into the given sample list) selected by the Group-by column + value; "All" = every sample.
    private List<int> GroupColumns(IReadOnlyList<string> samples)
    {
        var column = ComboText(QcGroupByCombo, "Sample Type");
        return QcGroupFilter.Matching(
            samples.Count, i => SampleAnnotation(samples[i], column), SelectedGroupValues());
    }

    /// <summary>Human-readable description of the current filter, for plot titles and messages.</summary>
    private string GroupLabel() => QcGroupFilter.Describe(SelectedGroupValues());

    // Control-correlation heatmap + RT plots, computed on the fly for the selected Group. delta-LOWESS
    // made recompute fast enough to do this per selection, which fixed report PNGs could not respect.
    private void RenderStaticQc(string kind, string view, string level)
    {
        try
        {
            if (!_qcData.TryGetValue($"{view}|{level}", out var d))
            {
                ShowQcMessage($"No {view} {level} data yet - run PRISM first.");
                return;
            }
            var groupCols = GroupColumns(d.Samples);
            var column = ComboText(QcGroupByCombo, "Sample Type");
            var groupLabel = GroupLabel();
            var types = d.Samples.Select(s => _qcTypes.GetValueOrDefault(s, "unknown")).ToList();
            var cap = view == "raw" ? "Raw" : "Corrected";
            double[,] Subset(double[,] m, List<int> c) => c.Count == d.Samples.Count ? m : SelectColumns(m, c);

            byte[]? png = null;
            switch (kind)
            {
                case "Control correlation":
                    if (groupCols.Count < 2) { ShowQcMessage($"Correlation needs >= 2 samples in '{groupLabel}'."); return; }
                    var corrTypes = groupCols.Select(i => _qcTypes.GetValueOrDefault(d.Samples[i], "unknown")).ToList();
                    png = PlotRenderer.CorrelationHeatmap(d.FeaturesBySamples, groupCols, "", corrTypes);
                    break;
                case "RT-lowess":
                    if (d.MeanRt is null) { ShowQcMessage("RT plots are peptide-level only."); return; }
                    if (groupCols.Count < 1) { ShowQcMessage($"No samples in '{groupLabel}'."); return; }
                    png = PlotRenderer.RtLowessCurves(Subset(d.FeaturesBySamples, groupCols), d.MeanRt,
                        groupCols.Select(i => SampleAnnotation(d.Samples[i], column)).ToList(), "");
                    break;
                case "RT-bin boxplot":
                    if (d.MeanRt is null) { ShowQcMessage("RT plots are peptide-level only."); return; }
                    if (groupCols.Count < 1) { ShowQcMessage($"No samples in '{groupLabel}'."); return; }
                    png = PlotRenderer.RtBinBoxplot(Subset(d.FeaturesBySamples, groupCols), d.MeanRt, "", "#1f77b4");
                    break;
                case "RT-binned CV":
                    // before vs after (View ignored), peptide only, over the selected Group's samples.
                    if (!_qcData.TryGetValue("raw|peptide", out var rawD) ||
                        !_qcData.TryGetValue("corrected|peptide", out var corrD) || rawD.MeanRt is null)
                    {
                        ShowQcMessage("RT-binned CV needs both raw and corrected peptide data.");
                        return;
                    }
                    var cvCols = GroupColumns(rawD.Samples);
                    if (cvCols.Count < 2) { ShowQcMessage($"RT-binned CV needs >= 2 samples in '{groupLabel}'."); return; }
                    png = PlotRenderer.RtBinCv(rawD.FeaturesBySamples, corrD.FeaturesBySamples, rawD.MeanRt, cvCols, "", "#1f77b4");
                    break;
            }
            if (png is not null)
                ShowStaticImage(png);
            else
                ShowQcMessage("(no plot)");
        }
        catch (Exception ex)
        {
            ShowQcMessage("render failed: " + ex.Message);
        }
    }

    private void ShowStaticImage(byte[] png)
    {
        var bmp = new System.Windows.Media.Imaging.BitmapImage();
        using (var ms = new MemoryStream(png))
        {
            bmp.BeginInit();
            bmp.CacheOption = System.Windows.Media.Imaging.BitmapCacheOption.OnLoad;
            bmp.StreamSource = ms;
            bmp.EndInit();
        }
        bmp.Freeze();
        QcImage.Source = bmp;
        QcPlot.Visibility = Visibility.Collapsed;
        QcImage.Visibility = Visibility.Visible;
    }

    // The image control cannot show text, so reuse the ScottPlot control to display a message.
    // Chrome is reset first and the empty state drawn second: Reset clears the title, so the other
    // order would wipe the message.
    private void ShowQcMessage(string msg)
    {
        QcImage.Visibility = Visibility.Collapsed;
        QcPlot.Visibility = Visibility.Visible;
        QcPlotChrome.Reset(QcPlot.Plot);
        PlotRenderer.DrawEmptyState(QcPlot.Plot, msg);
        QcPlot.Refresh();
    }

    // Create the (initially hidden) PCA hover overlay - a ring marker + a text label seeded at a point.
    private void AddHoverOverlay(Plot plt, Coordinates seed)
    {
        var marker = plt.Add.Marker(seed.X, seed.Y, MarkerShape.OpenCircle, 20, Colors.Black);
        marker.IsVisible = false;
        _hoverMarker = marker;

        var text = plt.Add.Text(" ", seed.X, seed.Y);
        // 20, not the 14 this started at: StyleQcPlot puts tick labels at 24, so the readout was
        // the smallest text on the plot when it is the only text a user leans in to read.
        PlotRenderer.StyleTextLabel(text, 20, bold: true);
        text.LabelFontColor = Colors.Black;
        text.LabelBackgroundColor = Colors.White.WithAlpha(0.85);
        text.LabelAlignment = Alignment.LowerLeft;
        text.IsVisible = false;
        _hoverText = text;
    }

    // Show the replicate name when the cursor is within QcPlotChrome.HoverRadiusPx of a plotted point.
    // Active on whichever plots populated _hoverPoints (PCA, Marker score); a no-op for the rest.
    private void QcPlot_MouseMove(object sender, System.Windows.Input.MouseEventArgs e)
    {
        var points = _hoverPoints;
        if (points is null || points.Count == 0 || _hoverMarker is null || _hoverText is null)
            return;

        var plt = QcPlot.Plot;
        var pos = e.GetPosition(QcPlot);
        var scale = QcPlot.DisplayScale;
        double mx = pos.X * scale, my = pos.Y * scale;

        var bestIdx = QcPlotChrome.NearestPoint(
            points.Select(pt => plt.GetPixel(pt.Loc)).ToList(), new Pixel(mx, my));

        if (bestIdx >= 0)
        {
            var p = points[bestIdx];
            _hoverMarker.Location = p.Loc;
            _hoverMarker.IsVisible = true;
            _hoverText.Location = p.Loc;
            _hoverText.LabelText = p.Name;
            _hoverText.IsVisible = true;
            QcPlot.Refresh();
        }
        else if (_hoverMarker.IsVisible)
        {
            _hoverMarker.IsVisible = false;
            _hoverText.IsVisible = false;
            QcPlot.Refresh();
        }
    }

    private static List<(Coordinates Loc, string Name)> DrawPca(
        Plot plt, double[,] featuresBySamples, List<string> types, List<string> names,
        string level, string view, string group, int pcX, int pcY)
    {
        var nS = featuresBySamples.GetLength(1);
        // Pca.Fit on the features x samples matrix, NOT a transpose into Fit2D. The transpose was
        // a full second copy of the largest object in the pipeline - 5.7 GB on a 100-document
        // peptide matrix, on the large object heap - built only to be read one feature at a time,
        // which is the layout it started in. Avoiding exactly that is why the overload exists.
        //
        // Standardize + impute-to-feature-mean stay the QC defaults: with hundreds of samples,
        // dropping every feature with one gap would discard most of the matrix, and without
        // scaling the few most abundant proteins would set the axes by themselves.
        var want = Math.Max(pcX, pcY) + 1;
        var fit = Pca.Fit(featuresBySamples, new PcaOptions { Components = want });
        var nComp = fit.Scores.GetLength(1);
        if (nComp == 0)
        {
            PlotRenderer.DrawEmptyState(plt, "Not enough data for a PCA.");
            return new List<(Coordinates Loc, string Name)>();
        }

        // Asking for PC6 of a five-sample run is a reasonable thing to do by accident; fall back
        // to what exists rather than throwing out of a draw.
        var ax = Math.Min(pcX, nComp - 1);
        var ay = Math.Min(pcY, nComp - 1);
        var scores = fit.Scores;
        var groups = new Dictionary<string, (List<double> X, List<double> Y)>();
        var points = new List<(Coordinates Loc, string Name)>(nS);
        for (var i = 0; i < nS; i++)
        {
            var t = types[i];
            if (!groups.TryGetValue(t, out var g))
                groups[t] = g = (new List<double>(), new List<double>());
            g.X.Add(scores[i, ax]);
            g.Y.Add(scores[i, ay]);
            points.Add((new Coordinates(scores[i, ax], scores[i, ay]), names[i]));
        }
        var colorIndex = 0;
        foreach (var (label, g) in groups.OrderBy(kv => kv.Key, StringComparer.Ordinal))
        {
            var markers = plt.Add.Markers(g.X.ToArray(), g.Y.ToArray());
            // Standardized colors (same across all plots): known sample types get their fixed color,
            // any other Group-by value (e.g. a Condition annotation) gets a distinct cycled color.
            markers.Color = PlotRenderer.GroupColor(label, colorIndex++);
            markers.MarkerSize = 15; // sized to match the figure-scale axis text
            markers.LegendText = label;
        }
        plt.ShowLegend();
        // No title in the tool - the View/Level/Group/Plot selectors above already describe the plot.
        // The variance each component carries goes on its axis, which is the one number that says
        // whether the separation on screen is worth anything.
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        plt.XLabel($"PC{ax + 1} ({(fit.VarianceRatio[ax] * 100).ToString("0.0", inv)}%)");
        plt.YLabel($"PC{ay + 1} ({(fit.VarianceRatio[ay] * 100).ToString("0.0", inv)}%)");
        return points;
    }

    /// <summary>
    /// The per-sample marker score, one column per Group-by value. This is the half of the panel's PC1
    /// that lives on the samples, taken from marker_normalization.csv - the numbers the run actually
    /// subtracted, not a recomputation that could drift from them.
    ///
    /// <para><b>What to look for.</b> A marker panel is supposed to measure how much of the captured
    /// material a sample contributed, so the score should track capture - section size, EV yield, input
    /// amount. Set Group-by to the study's condition: if the score separates the groups, the panel is
    /// tracking the phenotype, and residualizing on it removes the finding along with the capture. That
    /// judgement cannot be automated - the same separation is what you would expect if the biology
    /// really does change the marked material - which is why this is a plot rather than a warning.</para>
    /// </summary>
    /// <summary>
    /// Draws the strip plot and returns one hover point per plotted sample, in the same shape
    /// <see cref="DrawPca"/> returns: the jittered position actually drawn and the replicate name.
    /// The jitter is why this has to come from the draw - the x of a point is not recoverable from
    /// the data, only from the Random the loop below walked.
    /// </summary>
    /// <param name="samples">
    /// Merged sample ids (<c>&lt;replicate&gt;__@__&lt;batch&gt;</c>). Both lookups here need these
    /// rather than the display names: the marker report is keyed by them, and so are the replicate
    /// annotations.
    /// </param>
    /// <param name="displayNames">
    /// What to PUT on the hover label, parallel to <paramref name="samples"/> - the same list PCA
    /// labels with, already through <see cref="StripSharedBatchSuffix"/>. Kept separate rather than
    /// derived because the two uses genuinely differ: labelling with the merged id would show
    /// <c>EXP25033_A__@__2026-09-Levitt</c> where the user expects <c>EXP25033_A</c>, and looking up
    /// with the stripped name would find no score at all.
    /// </param>
    private List<(Coordinates Loc, string Name)> DrawMarkerScore(
        Plot plt, IReadOnlyList<string> samples, IReadOnlyList<string> displayNames, string? column)
    {
        if (_markerReport is null || _markerReport.Samples.Count == 0)
        {
            plt.Title("This run did not use marker normalization.\n"
                + "Tick \"Normalize to a protein list\" on the Settings tab to get this plot.");
            return new();
        }

        var byName = new Dictionary<string, double>(StringComparer.Ordinal);
        for (var i = 0; i < _markerReport.Samples.Count && i < _markerReport.Scores.Count; i++)
            byName[_markerReport.Samples[i]] = _markerReport.Scores[i];

        // Group by the same column every other QC plot colors by, so switching Group-by re-asks the
        // question of a different annotation without leaving the plot.
        // QcGroupFilter.Comparer, not Ordinal: annotation spellings vary in case between source
        // documents, and splitting "Control" from "control" would invent a group, mis-colour both, and
        // count twice toward the cap - while the Group filter itself matches them as one.
        // Display is what the hover shows; the id is what the two lookups above and below need. By
        // index so the two stay paired - see the parameter docs for why they are not the same string.
        var groups = new Dictionary<string, List<(double Score, string Display)>>(QcGroupFilter.Comparer);
        for (var i = 0; i < samples.Count; i++)
        {
            var sample = samples[i];
            if (!byName.TryGetValue(sample, out var score))
                continue;
            var label = string.IsNullOrEmpty(column) ? "all samples" : SampleAnnotation(sample, column);
            if (string.IsNullOrEmpty(label))
                label = "(none)";
            if (!groups.TryGetValue(label, out var list))
                groups[label] = list = new List<(double, string)>();
            list.Add((score, i < displayNames.Count ? displayNames[i] : sample));
        }
        if (groups.Count == 0)
        {
            plt.Title("None of the scored replicates are in this selection.");
            return new();
        }

        var ordered = groups.OrderBy(kv => kv.Key, StringComparer.Ordinal).ToList();
        if (QcPlotChrome.TooManyMarkerScoreGroups(ordered.Count))
        {
            // Grouping by a per-subject or per-replicate column gives one column per sample and answers
            // nothing: the question is whether the STUDY's groups separate, and 45 groups of two cannot
            // show that. Say which column to try instead of drawing something unreadable.
            plt.Title($"{column} has {ordered.Count} values - too many to compare.\n"
                + "Group by a study factor: condition, timepoint, batch.");
            return new();
        }
        var rng = new Random(11); // fixed seed: the jitter must not move when the plot is redrawn
        var colorIndex = 0;
        var hover = new List<(Coordinates Loc, string Name)>();
        for (var g = 0; g < ordered.Count; g++)
        {
            var (label, points) = (ordered[g].Key, ordered[g].Value);
            // Jittered strip rather than a box: with a handful of replicates per group the individual
            // points are the information, and a box would hide an outlier driving the whole score.
            var xs = points.Select(_ => g + (rng.NextDouble() - 0.5) * 0.35).ToArray();
            var markers = plt.Add.Markers(xs, points.Select(p => p.Score).ToArray());
            for (var i = 0; i < points.Count; i++)
                hover.Add((new Coordinates(xs[i], points[i].Score), points[i].Display));
            markers.Color = PlotRenderer.GroupColor(label, colorIndex++);
            markers.MarkerSize = 12;
            markers.LegendText = $"{label} (n={points.Count})";
        }
        // The x ticks already name every group, so past a handful the legend costs more than it earns.
        // The counts go on the ticks instead - a group of 2 and a group of 40 look identical otherwise,
        // and whether an apparent separation rests on two injections is the first thing to check.
        var withLegend = QcPlotChrome.ShowMarkerScoreLegend(ordered.Count);
        if (withLegend)
            plt.ShowLegend();
        plt.Axes.Bottom.TickGenerator = new ScottPlot.TickGenerators.NumericManual(
            ordered.Select((kv, i) => new ScottPlot.Tick(
                i, withLegend ? kv.Key : $"{kv.Key}\n(n={kv.Value.Count})")).ToArray());
        plt.YLabel("Marker score (PC1)");
        // Both axes, always: the shared plot is reset between kinds, so an axis this method leaves
        // unlabeled stays unlabeled rather than inheriting the previous plot's meaning.
        plt.XLabel(string.IsNullOrEmpty(column) ? "All samples" : column);
        // Short enough to survive the plot width. The reasoning lives in the docs; a title clipped
        // mid-sentence teaches nobody anything.
        // "not the capture" is the half that says which way is BAD. Without it a clean separation
        // reads as confirmation the panel works, when it means the opposite.
        plt.Title(ordered.Count > 1
            ? "Separation here means the panel tracks the phenotype, not the capture"
            : "Set Group-by to the study condition to check this panel");
        return hover;
    }

    /// <summary>
    /// The PC1 loading of each marker, largest contribution first - the half of the panel's PC1 that
    /// lives on the features. Answers the second way a panel fails: an axis carried by one protein is a
    /// single-protein normalization wearing a panel's clothes. Opposing signs are normal, and are the
    /// reason the score is PC1 rather than a mean of the markers.
    /// </summary>
    private void DrawMarkerLoadings(Plot plt)
    {
        if (_markerReport is null || _markerReport.MarkerNames.Count == 0)
        {
            plt.Title("This run did not record marker loadings.\n"
                + "They are written to marker_normalization.csv when marker normalization runs.");
            return;
        }

        var ordered = _markerReport.LoadingsByMagnitude();
        var bars = new List<ScottPlot.Bar>(ordered.Count);
        for (var i = 0; i < ordered.Count; i++)
        {
            // Horizontal and top-down in contribution order: marker names do not fit under an x axis.
            bars.Add(new ScottPlot.Bar
            {
                Position = ordered.Count - 1 - i,
                Value = ordered[i].Loading,
                Orientation = ScottPlot.Orientation.Horizontal,
                FillColor = ordered[i].Loading >= 0
                    ? ScottPlot.Color.FromHex("#1f77b4")
                    : ScottPlot.Color.FromHex("#d62728"),
            });
        }
        plt.Add.Bars(bars);
        plt.Axes.Left.TickGenerator = new ScottPlot.TickGenerators.NumericManual(
            ordered.Select((t, i) => new ScottPlot.Tick(ordered.Count - 1 - i, t.Marker)).ToArray());
        plt.XLabel("PC1 loading");
        plt.YLabel("Marker");

        var share = _markerReport.LargestLoadingShare();
        var opposing = ordered.Count(t => t.Loading < 0);
        plt.Title($"{ordered.Count} markers, {opposing} opposing"
            + (double.IsNaN(share) ? "" : $"; largest carries {share:P0} of the axis")
            + (share > 0.5 ? " - one marker is dominating this panel" : ""));
    }

    private static void DrawCv(Plot plt, double[,] featuresBySamples, List<string> labels, string level, string view, string group)
    {
        // Groups = distinct Group-by column values with >= 2 samples (e.g. Standard / Quality Control).
        var byLabel = new Dictionary<string, List<int>>(StringComparer.Ordinal);
        for (var i = 0; i < labels.Count; i++)
        {
            if (!byLabel.TryGetValue(labels[i], out var l))
                byLabel[labels[i]] = l = new List<int>();
            l.Add(i);
        }
        var present = byLabel.Where(kv => kv.Value.Count >= 2)
            .OrderBy(kv => kv.Key, StringComparer.Ordinal)
            .Select(kv => (Label: kv.Key, Cols: kv.Value))
            .ToList();
        var isAll = string.Equals(group, "all", StringComparison.OrdinalIgnoreCase);

        if (isAll && present.Count >= 2 && present.Count <= 4)
        {
            AddGroupedCvHists(plt, featuresBySamples, present); // bars side by side
        }
        else
        {
            // One group chosen, a single group present, or > 4 groups: a single aggregate histogram.
            var allIdx = Enumerable.Range(0, labels.Count).ToList();
            var lbl = !isAll && present.Count >= 1 ? present[0].Label
                : present.Count == 1 ? present[0].Label
                : "all samples";
            AddCvHist(plt, CvMetrics.PerFeatureCvs(featuresBySamples, allIdx), PlotRenderer.GroupColor(lbl), lbl);
        }
        plt.ShowLegend(Alignment.UpperRight); // upper-right so it doesn't overlap the histogram bars
        // No title in the tool - the selectors above already describe the plot.
        plt.XLabel("CV (%)");
        plt.YLabel("Count");
    }

    // Overlaid single-group CV histogram + median line.
    private static void AddCvHist(Plot plt, double[] cvs, Color color, string label)
    {
        var valid = cvs.Where(c => !double.IsNaN(c)).ToArray();
        if (valid.Length == 0)
            return;
        var maxCv = Math.Min(valid.Max(), 100.0);
        const int bins = 30;
        var binWidth = Math.Max(maxCv / bins, 1e-6);
        var counts = new double[bins];
        var centers = new double[bins];
        for (var b = 0; b < bins; b++)
            centers[b] = (b + 0.5) * binWidth;
        foreach (var cv in valid)
        {
            var b = (int)Math.Min(cv / binWidth, bins - 1);
            if (b >= 0)
                counts[b]++;
        }
        var bars = plt.Add.Bars(centers, counts);
        bars.Color = color.WithAlpha((byte)140);
        var med = Stats.NanMedian(cvs);
        var line = plt.Add.VerticalLine(med);
        line.Color = color;
        line.LineWidth = 4;
        line.LinePattern = LinePattern.Dashed;
        line.LegendText = $"{Cap(label)} median {med:0.0}%";
    }

    // 2-4 groups: histograms drawn as bars side by side per CV bin, with a median line each.
    private static void AddGroupedCvHists(Plot plt, double[,] matrix, List<(string Label, List<int> Cols)> groups)
    {
        const int bins = 30;
        var cvsPerGroup = groups
            .Select(g => CvMetrics.PerFeatureCvs(matrix, g.Cols).Where(c => !double.IsNaN(c)).ToArray())
            .ToList();
        var maxCv = 1.0;
        foreach (var cvs in cvsPerGroup)
            foreach (var c in cvs)
                if (c < 100.0 && c > maxCv) maxCv = c;
        maxCv = Math.Min(maxCv, 100.0);
        var binW = maxCv / bins;
        var nG = groups.Count;
        var slot = binW / (nG + 0.6); // width per group within a bin, leaving a small inter-bin gap

        for (var gi = 0; gi < nG; gi++)
        {
            var counts = new double[bins];
            foreach (var c in cvsPerGroup[gi])
            {
                var b = (int)Math.Min(c / binW, bins - 1);
                if (b >= 0) counts[b]++;
            }
            var color = PlotRenderer.GroupColor(groups[gi].Label, gi);
            var barList = new List<Bar>();
            for (var b = 0; b < bins; b++)
            {
                if (counts[b] <= 0) continue;
                var x = (b + 0.5) * binW + (gi - (nG - 1) / 2.0) * slot;
                barList.Add(new Bar { Position = x, Value = counts[b], Size = slot * 0.9, FillColor = color });
            }
            if (barList.Count > 0)
            {
                var bars = plt.Add.Bars(barList);
                bars.LegendText = Cap(groups[gi].Label);
            }
            var med = Stats.NanMedian(cvsPerGroup[gi]);
            var line = plt.Add.VerticalLine(med);
            line.Color = color;
            line.LineWidth = 3;
            line.LinePattern = LinePattern.Dashed;
        }
    }

    private static void DrawIntensity(Plot plt, double[,] featuresBySamples, List<string> labels, string level, string view, string group)
    {
        // Per-sample KDE density curves, colored by Group-by value (N groups -> N colors). All samples shown.
        PlotRenderer.DrawIntensityDensity(plt, featuresBySamples, labels);
        // No title in the tool - the selectors above already describe the plot.
        plt.XLabel("Log2 Abundance");
        plt.YLabel("Density");
    }

    private static string Cap(string s) => s.Length == 0 ? s : char.ToUpperInvariant(s[0]) + s[1..];

    /// <summary>
    /// Open QC Report and Publish to Panorama read a finished output directory, not a run, so both
    /// follow the Output directory box: Open QC Report whenever that directory holds a QC report,
    /// Publish whenever it holds a QC or quant report, and neither while something is running. Each
    /// was once tied to a run finishing in this window, which left it disabled for the usual case -
    /// an output directory produced earlier, whose plots all load from the same box.
    /// </summary>
    private void UpdateReportButtons() => _ = UpdateReportButtonsAsync();

    // Each look at the Output directory's reports is numbered, and only the latest may set the buttons.
    private int _reportProbe;

    // The directory the buttons' state was last decided for.
    private string? _reportProbedDir;

    // The output directory of a run that was stopped or failed, or null. Its qc_report.html is the
    // PREVIOUS run's, beside outputs the stopped run may have partly rewritten, so it is neither opened
    // nor published as though it were a result. Set when a run starts, cleared when one finishes.
    private string? _incompleteRunDir;

    /// <summary>How long the Output directory box must be still before its reports are looked for.</summary>
    private static readonly TimeSpan ReportProbeDelay = TimeSpan.FromMilliseconds(300);

    /// <remarks>
    /// The Output directory box's TextChanged reaches here on every keystroke, and on a network share -
    /// a UNC path half typed, a server that is slow to answer - one File.Exists can block for seconds.
    /// So the look waits until the box has been still for <see cref="ReportProbeDelay"/>, runs off the
    /// UI thread, and is dropped if a newer one has started meanwhile.
    /// </remarks>
    private async Task UpdateReportButtonsAsync()
    {
        if (PublishButton is null || OpenReportButton is null)
            return;
        var probe = ++_reportProbe;
        var dir = OutputDirBox?.Text?.Trim();
        if (_isRunning || string.IsNullOrEmpty(dir))
        {
            PublishButton.IsEnabled = false;
            OpenReportButton.IsEnabled = false;
            _reportProbedDir = null;
            return;
        }

        // Another directory is not the one the buttons were enabled for: off until it has been looked at,
        // or a click in the wait would act on whatever the box holds now. The same directory looked at
        // again (a report just written beside it) keeps its state meanwhile, so the buttons do not flicker.
        if (!string.Equals(dir, _reportProbedDir, StringComparison.OrdinalIgnoreCase))
        {
            PublishButton.IsEnabled = false;
            OpenReportButton.IsEnabled = false;
        }

        try
        {
            await Task.Delay(ReportProbeDelay);
            if (probe != _reportProbe)
                return;
            var qcReport = Path.Combine(dir, "qc_report.html");
            var (hasQc, hasQuant) = await Task.Run(() =>
                (File.Exists(qcReport), File.Exists(Path.Combine(dir, "quant", "quant_report.html"))));
            if (probe == _reportProbe)
            {
                var usable = !_isRunning
                    && !string.Equals(dir, _incompleteRunDir, StringComparison.OrdinalIgnoreCase);
                OpenReportButton.IsEnabled = hasQc && usable;
                _openReportPath = hasQc && usable ? qcReport : null;
                PublishButton.IsEnabled = (hasQc || hasQuant) && usable;
                _reportProbedDir = dir;
            }
        }
        catch (Exception)
        {
            // Started and not awaited: a look that fails leaves the buttons as they were rather than
            // taking the tool down (UiThreadSafetyTests).
        }
    }

    /// <summary>
    /// Opens the Publish to Panorama window on the current output directory - the same publish as
    /// <c>prism publish</c>, which its Show Command Line gives.
    /// </summary>
    private void OnPublishToPanorama(object sender, RoutedEventArgs e)
    {
        var dir = OutputDirBox.Text?.Trim();
        if (string.IsNullOrWhiteSpace(dir) || !Directory.Exists(dir))
            return;
        PanoramaPublishWindow.Open(this, dir);
        UpdateReportButtons();
    }

    private void OnOpenReport(object sender, RoutedEventArgs e)
    {
        if (_openReportPath is not null && File.Exists(_openReportPath))
            Process.Start(new ProcessStartInfo(_openReportPath) { UseShellExecute = true });
    }

    private static Dictionary<string, string> ReadSampleTypes(string metadataCsv)
    {
        var map = new Dictionary<string, string>(StringComparer.Ordinal);
        if (!File.Exists(metadataCsv))
            return map;
        var lines = SharedFile.ReadAllLines(metadataCsv);
        if (lines.Length < 2)
            return map;
        // Quote-aware - sample_metadata.csv carries the replicate annotations now, and their values
        // (like batch labels and sample names before them) can contain commas.
        var header = CsvLine.Split(lines[0]);
        var idIdx = CsvLine.IndexOf(header, "sample_id");
        var typeIdx = CsvLine.IndexOf(header, "sample_type");
        if (idIdx < 0 || typeIdx < 0)
            return map;
        for (var i = 1; i < lines.Length; i++)
        {
            if (string.IsNullOrWhiteSpace(lines[i]))
                continue;
            var f = CsvLine.Split(lines[i]);
            if (f.Length > Math.Max(idIdx, typeIdx))
                map[f[idIdx]] = f[typeIdx];
        }
        return map;
    }

    /// <summary>
    /// Report a failure that reached an <c>async void</c> event handler.
    /// <para>
    /// An exception escaping <c>async void</c> becomes an unhandled application exception - a modal
    /// error dialog - and for a handler on a timer that means one dialog per tick until the tool is
    /// killed, which is exactly how the Dynamic Range selection poll made the tool unusable. Every
    /// such handler catches, and reports here instead.
    /// </para>
    /// </summary>
    private void ReportHandlerFailure(string where, Exception ex)
    {
        App.WriteLog($"{where} failed: {ex}");
        Log($"{where} failed: {ex.Message}");
    }

    private void Log(string message)
    {
        // Persist to the diagnostic file first so a hard crash still leaves a trail.
        App.WriteLog(message);

        if (!Dispatcher.CheckAccess())
        {
            // BeginInvoke (async) so a UI-thread stall never deadlocks the worker.
            Dispatcher.BeginInvoke(() => AppendLine(message));
            return;
        }
        AppendLine(message);
    }

    private void AppendLine(string message)
    {
        LogBox.AppendText(message + Environment.NewLine);
        LogBox.ScrollToEnd();
    }
}
