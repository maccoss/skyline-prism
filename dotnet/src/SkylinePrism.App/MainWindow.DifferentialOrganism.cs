using System;
using System.Linq;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using SkylinePrism.Core.DifferentialAnalysis;
using SkylinePrism.Core.DifferentialAnalysis.Enrichment;

namespace SkylinePrism.App;

/// <summary>
/// The Differential pane's enrichment organism: the Organism box, filled with the guess when a run
/// loads and editable, and the Human orthologs box. Both feed the Enrichment view and the quant
/// report's <see cref="QuantRequest"/>, so the report and Show Command Line's
/// <c>--organism</c> / <c>--enrichment-orthologs</c> say what the pane queried.
/// </summary>
public partial class MainWindow
{
    /// <summary>The organism inferred for the loaded run, or null when nothing says which species it is.</summary>
    private string? _diffOrganismInferred;

    /// <summary>Where <see cref="_diffOrganismInferred"/> came from, or why there is none.</summary>
    private string _diffOrganismInferredSource = string.Empty;

    /// <summary>The organism chosen in the box, or null while the box holds the guess.</summary>
    private string? _diffOrganismChosen;

    /// <summary>The run directory the guess and the choice belong to: a level switch keeps both.</summary>
    private string? _diffOrganismDir;

    /// <summary>Set while code fills the box, so filling it is not taken for a choice.</summary>
    private bool _diffOrganismSetting;

    private static readonly Brush OrganismNoteBrush = new SolidColorBrush(Color.FromRgb(0x77, 0x77, 0x77));
    private static readonly Brush OrganismWarnBrush = new SolidColorBrush(Color.FromRgb(0xB4, 0x53, 0x09));

    /// <summary>The list the box offers: every organism PRISM knows, by common name. Set once.</summary>
    private void InitDiffOrganismItems()
    {
        if (DiffOrganismCombo.ItemsSource is null)
            DiffOrganismCombo.ItemsSource = GProfilerOrganisms.All.Select(o => o.Display).ToList();
    }

    /// <summary>
    /// A run has loaded: put its guess in the box. The choice made for this run directory survives a
    /// level switch (the same run reloaded at peptide level is the same species); a new directory
    /// starts again from its own guess.
    /// </summary>
    private void SetDiffOrganismGuess(string dir, string? inferred, string source)
    {
        if (!string.Equals(_diffOrganismDir, dir, StringComparison.OrdinalIgnoreCase))
            _diffOrganismChosen = null;
        _diffOrganismDir = dir;
        _diffOrganismInferred = inferred;
        _diffOrganismInferredSource = source;
        ShowDiffOrganism();
    }

    /// <summary>The organism enrichment will query, chosen or guessed; null when there is none.</summary>
    private string? DiffOrganismEffective() => _diffOrganismChosen ?? _diffOrganismInferred;

    /// <summary>
    /// The organism to pass as requested: the choice, or null while the box holds the guess, so the
    /// report says "inferred from ..." rather than "as requested" for an organism nobody picked.
    /// </summary>
    private string? DiffOrganismRequested() =>
        _diffOrganismChosen is { } chosen && !string.Equals(chosen, _diffOrganismInferred, StringComparison.Ordinal)
            ? chosen
            : null;

    /// <summary>
    /// <c>hsapiens</c> when the Human orthologs box is ticked and the organism is something else;
    /// null otherwise (human annotations are already the organism's own).
    /// </summary>
    private string? DiffOrthologs() =>
        DiffOrthologsCheck.IsChecked == true
        && DiffOrganismEffective() is { } organism
        && !string.Equals(organism, "hsapiens", StringComparison.Ordinal)
            ? "hsapiens"
            : null;

    /// <summary>Write the box, the line under it and the orthologs box's state from the fields.</summary>
    private void ShowDiffOrganism()
    {
        // No run loaded (none picked, or the load failed): nothing to show, rather than the previous
        // run's organism under the new path. The fields stay, so reloading the same run keeps a choice.
        var effective = _diffDataset is null ? null : DiffOrganismEffective();
        _diffOrganismSetting = true;
        try
        {
            DiffOrganismCombo.Text = effective is null ? string.Empty : GProfilerOrganisms.Describe(effective);
        }
        finally
        {
            _diffOrganismSetting = false;
        }

        if (_diffDataset is null)
        {
            SetOrganismNote(string.Empty, warn: false, tooltip: null);
        }
        else if (_diffOrganismChosen is not null)
        {
            // An id PRISM does not list is allowed - g:Profiler has many more - but said, so a typo is
            // seen before the query fails on it.
            var unlisted = GProfilerOrganisms.Find(_diffOrganismChosen) is null
                ? $" {_diffOrganismChosen} is not in PRISM's list, so g:Profiler must know that id."
                : "";
            SetOrganismNote((_diffOrganismInferred is { } guess && guess != _diffOrganismChosen
                ? $"Chosen here; the guess was {GProfilerOrganisms.Describe(guess)}, {_diffOrganismInferredSource}."
                : "Chosen here.") + unlisted, warn: unlisted.Length > 0, tooltip: null);
        }
        else if (_diffOrganismInferred is not null)
        {
            SetOrganismNote(Capitalize(_diffOrganismInferredSource) + ".", warn: false, tooltip: null);
        }
        else
        {
            // The full reason is long and names this box; the line says what to do, the tooltip why.
            SetOrganismNote("Unknown: choose one. Enrichment is not run without an organism.", warn: true,
                tooltip: Capitalize(_diffOrganismInferredSource) + ".");
        }

        UpdateDiffOrthologsEnabled();
    }

    private void SetOrganismNote(string text, bool warn, string? tooltip)
    {
        DiffOrganismSource.Text = text;
        DiffOrganismSource.Foreground = warn ? OrganismWarnBrush : OrganismNoteBrush;
        DiffOrganismSource.ToolTip = tooltip;
    }

    private void UpdateDiffOrthologsEnabled()
    {
        var organism = _diffDataset is null ? null : DiffOrganismEffective();
        var isHuman = string.Equals(organism, "hsapiens", StringComparison.Ordinal);
        DiffOrthologsCheck.IsEnabled = organism is not null && !isHuman;
    }

    private static string Capitalize(string s) =>
        string.IsNullOrEmpty(s) ? s : char.ToUpperInvariant(s[0]) + s[1..];

    private void OnDiffOrganismKeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter)
            OnDiffOrganismCommitted(sender, e);
    }

    /// <summary>
    /// The box was left, closed or Enter pressed: read it. An empty box goes back to the guess; an
    /// unreadable one says so and keeps the organism in force. Re-runs the Enrichment view only when
    /// the organism actually changed, since focus moves fire this without any edit.
    /// </summary>
    private async void OnDiffOrganismCommitted(object sender, EventArgs e)
    {
        try
        {
            if (!IsInitialized || _diffOrganismSetting || _diffDataset is null)
                return;

            var before = DiffOrganismEffective();
            if (!GProfilerOrganisms.TryParseChoice(DiffOrganismCombo.Text, out var id, out var problem))
            {
                SetOrganismNote(Capitalize(problem ?? "not an organism") + ". "
                                + (before is null ? "No organism is set." : $"Still using {GProfilerOrganisms.Describe(before)}."),
                    warn: true, tooltip: null);
                return;
            }

            // Picking the guess itself is not a choice: the report should keep saying where it came from.
            _diffOrganismChosen = id is not null && !string.Equals(id, _diffOrganismInferred, StringComparison.Ordinal)
                ? id
                : null;
            ShowDiffOrganism();

            if (!string.Equals(before, DiffOrganismEffective(), StringComparison.Ordinal)
                && DiffSelectedView() == DiffView.Enrichment && !_diffSuppress)
                await RunCurrentViewAsync();
        }
        catch (Exception ex)
        {
            ReportHandlerFailure(nameof(OnDiffOrganismCommitted), ex);
        }
    }

    private async void OnDiffOrthologsChanged(object sender, RoutedEventArgs e)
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
            ReportHandlerFailure(nameof(OnDiffOrthologsChanged), ex);
        }
    }
}
