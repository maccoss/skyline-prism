<p align="center">
  <img src="images/skyline-prism-logo.png" alt="Skyline-PRISM logo" width="280" />
</p>

# Skyline-PRISM

[![dotnet CI](https://github.com/maccoss/skyline-prism/actions/workflows/dotnet-ci.yml/badge.svg)](https://github.com/maccoss/skyline-prism/actions/workflows/dotnet-ci.yml)
[![Latest release](https://img.shields.io/github/v/release/maccoss/skyline-prism?display_name=tag&label=release)](https://github.com/maccoss/skyline-prism/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/maccoss/skyline-prism/total?label=downloads&color=success)](https://github.com/maccoss/skyline-prism/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![.NET 10](https://img.shields.io/badge/.NET-10.0-512BD4.svg)](https://dotnet.microsoft.com/)

**PRISM** normalizes transition-level LC-MS proteomics data exported from [Skyline](https://skyline.ms) and produces robust peptide- and
protein-level quantities. It uses Tukey median polish for outlier-tolerant rollups, retention-time-aware
normalization, and ComBat (optionally reference-anchored) batch correction, and reports reference/QC
sample CVs before normalization and after all corrections.

PRISM ships two ways to run the same pipeline:

- **`prism` CLI** — a cross-platform command-line tool (Windows, Linux, macOS).
- **Skyline external tool / PRISM GUI** — a Windows GUI that runs the pipeline and shows interactive QC
  plots. Launched from Skyline's Tools menu it drives the running document over JSON-RPC; it also runs
  **standalone** (no Skyline needed) on reports you already exported, and it can combine **several
  Skyline documents** — open or closed — into one multi-batch run.

> [!IMPORTANT]
> **The Python implementation has been retired.** PRISM began as a Python package (`skyline-prism` on
> PyPI); the C# tools above replaced it and reproduced its numbers to 1e-9 on the deterministic
> stages. The Python engine was removed from this repository after **`v26.4.4`**, its last release,
> and is **no longer maintained** — no fixes, no releases, and it will not track changes made here.
>
> If you still need it, every Python release remains downloadable:
>
> - **Source:** the [`v26.4.4` tag](https://github.com/maccoss/skyline-prism/releases/tag/v26.4.4)
>   (or any earlier `v*` tag) — the source archive on that release page, or, in a clone, `git worktree add ../skyline-prism-python v26.4.4`.
>   Use a separate folder as shown: checking an old tag out over a current clone replaces, then deletes,
>   your own `.claude/settings.local.json`, and those versions carry one that lets Claude Code run Python
>   without asking.
> - **PyPI:** `pip install skyline-prism==26.4.4`.
>
> Those versions are unsupported and frozen at the behavior of that release. Anything newer —
> bug fixes, new methods, performance work — happens only in the C# tools.

## What it does

- **Robust rollups** — sum (default), Tukey median polish, top-N, consensus or library-assisted for
  transition→peptide; Tukey median polish (default), sum, top-N, maxLFQ or iBAQ for peptide→protein.
  Library assist uses a spectral library to leave interfered fragments out of a peptide's scale,
  removing one only when its excess is beyond the cohort's measured fragment noise, and checks each
  peptide's precision against the signal it kept.
- **RT-aware normalization** — retention-time LOWESS normalization (default), plus median, quantile,
  or none. MS1 TIC normalization, at the peptide and protein level, is for comparing different
  matrices, such as total plasma and vesicles captured from it
  ([when to use it](docs/methods.md#ms1-tic-normalization)).
- **Skyline's Quantitative flag** — a transition marked non-quantitative in Skyline is left out, as
  Skyline leaves it out of its own peptide areas. One marked in any document of a run is left out of
  all of them.
- **Batch correction** — full empirical-Bayes ComBat, applied at the peptide and protein level; an
  opt-in reference-anchored variant estimates each batch's effect from a common reference material run
  in every batch. Use it when the batches are not well balanced and blocked, or when you want the
  results relative to that material, and compare the QC sample CVs with a run
  without it.
- **Protein parsimony** — indistinguishable-protein grouping, subset elimination, and shared-peptide
  handling (`all_groups`, `unique_only`, `razor`); mapping from Skyline's protein column or an
  enzyme-aware FASTA search (a peptide is attached to a protein only when its termini are consistent
  with the digestion enzyme, so it is not folded into homologs that merely share the subsequence).
- **Dual-control QC** — a self-contained HTML report with before/after intensity, PCA, and CV plots,
  a control-correlation heatmap, RT diagnostics, and a pass/fail validation banner.

Input peak areas are **linear**; the final `corrected_peptides` / `corrected_proteins` matrices are
written back in **linear** scale (all internal processing is on log2).

## Install

### Prerequisite: the .NET 10 runtime

Both the `prism` CLI and the Skyline external tool are **framework-dependent** — they share one
.NET 10 runtime that you install once (this keeps the downloads small). Install it before running
either tool:

| Platform | Install the .NET 10 runtime |
|---|---|
| **Windows** | `winget install Microsoft.DotNet.DesktopRuntime.10` — the **Desktop** Runtime covers both the CLI and the Skyline tool. |
| **macOS** | The installer from the link below (Apple Silicon = arm64, Intel = x64). Homebrew's `dotnet` formula tracks the current release; there may be no version-pinned `dotnet@10` formula. |
| **Linux** | The install script from the link below. A distro package (`dotnet-runtime-10.0`) exists only where the distro or the Microsoft feed carries .NET 10 - the script does not depend on that. |

All platforms and architectures — **x64 and ARM64** — are available at
<https://dotnet.microsoft.com/download/dotnet/10.0>.

The CLI needs the base **.NET Runtime**; the Skyline tool (WPF) needs the **.NET Desktop Runtime** on
Windows, which is a superset — so installing the Desktop Runtime covers both.

If you skip this step the tools say so rather than failing quietly: the CLI prints the version it needs
alongside the versions you have, and the Skyline tool opens a dialog asking you to install .NET. Both
name the required version, so it is recoverable without reading this page.

### CLI

Download the `prism` archive for your platform from the
[Releases](https://github.com/maccoss/skyline-prism/releases) page and put its folder on your `PATH`.
Available archives: `prism-win-x64.zip`, `prism-win-arm64.zip`, `prism-linux-x64.tar.gz`,
`prism-linux-arm64.tar.gz`, `prism-osx-x64.tar.gz`, `prism-osx-arm64.tar.gz`.

**Linux / WSL2** (use `prism-linux-arm64.tar.gz` on ARM, e.g. Graviton/Raspberry Pi)
```bash
curl -L https://github.com/maccoss/skyline-prism/releases/latest/download/prism-linux-x64.tar.gz | tar xz -C "$HOME/.local"
echo 'export PATH="$HOME/.local/prism-linux-x64:$PATH"' >> ~/.bashrc && source ~/.bashrc
prism --version
```
QC plots need the system font libraries: `sudo apt install libfontconfig1 libfreetype6`.

**Windows (PowerShell)** — download `prism-win-x64.zip` (or `prism-win-arm64.zip` on a
Windows-on-ARM PC) from Releases, then:
```powershell
Expand-Archive prism-win-x64.zip -DestinationPath $env:LOCALAPPDATA\Programs
# add  %LOCALAPPDATA%\Programs\prism-win-x64  to your PATH (System > Environment Variables)
prism --version
```

**macOS** — `prism-osx-arm64.tar.gz` (Apple Silicon) or `prism-osx-x64.tar.gz` (Intel):
```bash
curl -L https://github.com/maccoss/skyline-prism/releases/latest/download/prism-osx-arm64.tar.gz | tar xz -C "$HOME/.local"
echo 'export PATH="$HOME/.local/prism-osx-arm64:$PATH"' >> ~/.zshrc && source ~/.zshrc
xattr -dr com.apple.quarantine "$HOME/.local/prism-osx-arm64"   # if Gatekeeper blocks the unsigned binary
prism --version
```

**Build from source** instead (requires the [.NET 10 SDK](https://dotnet.microsoft.com/download)):
```bash
git clone https://github.com/maccoss/skyline-prism
cd skyline-prism/dotnet
dotnet build SkylinePrism.CrossPlatform.slnf -c Release
# the CLI is src/SkylinePrism.Cli/bin/Release/net10.0/prism(.exe)
```

### Skyline external tool (Windows)

Install the **.NET 10 Desktop Runtime** (see the prerequisite above —
`winget install Microsoft.DotNet.DesktopRuntime.10`), then download `SkylinePrism.zip` from
[Releases](https://github.com/maccoss/skyline-prism/releases) (or build it — see below) and install
it in Skyline via **Tools → Tool Store → Install from file**. The tool appears under the Tools menu
and connects to the running document.

Connecting to the running document needs **Skyline-daily**: the tool talks to Skyline over its
JSON-RPC interface, which no Skyline release has yet (a future one will). Started from a Skyline
release, PRISM says which version it found and that Skyline-daily, which installs beside Skyline, is
needed, then carries on without the connection - exported reports and closed `.sky` documents still
work as inputs.

![Skyline-PRISM on Skyline's Tools menu](images/gui/00-skyline-tools-menu.png)

![The PRISM window launched from Skyline, on the Inputs tab](images/gui/00b-prism-from-skyline.png)

On the **Inputs** tab you add one input per batch and PRISM runs them as a single cohort, so a study
split across several Skyline documents does not need each report exported by hand:

- **Add open document** — any running Skyline instance (exported over the live connection, as parquet).
- **Add Skyline document (.sky)** — a document that is *not* open; PRISM exports it in the background
  by running your installed Skyline (or Skyline-daily) headlessly, as parquet. Only if that cannot be
  found does it fall back to `SkylineCmd.exe`, which writes invariant CSV because its configuration
  lacks the parquet libraries. The document is opened read-only and never saved.
- **Add exported report** — a `.parquet`/`.csv`/`.tsv` PRISM report you already have.

A closed document may be a `.sky` or a **`.sky.zip`** shared document archive, which is how documents
download from [PanoramaWeb](https://panoramaweb.org). PRISM extracts an archive once and reuses it;
see [docs/skyline-tool.md](docs/skyline-tool.md#documents-from-panorama-skyzip).

Each input carries an editable **Batch label** (the document name by default) that becomes its batch in
the merged data, which keeps identically named reference/QC injections from different plates distinct.

Double-clicking the installed `SkylinePrism.exe` opens the same window in **standalone mode** — a plain
PRISM GUI with no Skyline running. See [dotnet/README.md](dotnet/README.md) for details.

Once a run finishes, the **Visualization** tab holds the interactive views: QC plots, Spectrum density,
Dynamic Range (with protein lists and two-way selection with the document tree), Ion accounting, a
**Differential** analysis pane (limma moderated-t volcano, sample PCA, peptide detection-frequency test,
and g:Profiler enrichment, with covariate adjustment and per-feature boxplots), and a **Markers** pane
(row z-scored heatmap + per-group boxplot for any protein panel). An additional metadata CSV (clinical
data, demographics) can be attached at the top of the window and joined to the samples for grouping and
covariate adjustment.

**[docs/skyline-tool.md](docs/skyline-tool.md)** covers what the window does once a run finishes: the
Dynamic Range and Spectrum density plots, protein lists, two-way selection with the document tree,
stopping a run, and the environment variables.

## Quick start (CLI)

```bash
# 1. Generate a configuration template and edit it to taste
prism config-template -o config.yaml

# 2. Run the full pipeline on one or more Skyline transition reports
prism run -i report.csv -o output/ -c config.yaml

# ...or merge several plates, with a Replicates metadata report
prism run -i plate1.csv plate2.csv -o output/ -c config.yaml -m replicates.csv

# ...or take the replicate metadata straight from the Skyline documents, every annotation included
prism run -i plate1.csv plate2.csv -o output/ -c config.yaml -m plate1.sky plate2.sky
```

`prism run` writes the corrected matrices, intermediate parquet, protein groups, provenance, and a QC
report to the output directory (see [Output](#output)). Run `prism --help` or `prism <command> --help`
for details.

Pointing a run at a directory that already holds results logs a `WARNING:` naming the version, the
date and the files that would be replaced, then proceeds — a scripted run should not stop to ask. It
is silent when the previous run used the same version and the same settings, which is the case for
regenerating a report or topping up a partial ion accounting. The Skyline tool asks instead of
warning.

### Commands

| Command | Purpose |
|---|---|
| `prism run` | Run the full pipeline (rollup → normalize → batch-correct → QC) |
| `prism merge` | Merge Skyline transition reports into one peptide-partitioned parquet dataset |
| `prism qc` | (Re)generate `qc_report.html` from an existing output directory |
| `prism differential` | Differential abundance on a finished output directory - two arms, or a slope against a numeric column. `--report` also writes the quant report (`quant/quant_report.html` plus its CSVs) |
| `prism ion-accounting` | Count acquired ions from the instrument files and the fraction assigned to a peptide |
| `prism isolation-scheme` | Read the acquisition's DIA isolation windows from a data file and record them |
| `prism publish` | Publish the QC and quant reports as Panorama wiki pages, upload the output directory beside the raw files, and link them all from the folder's page ([docs/panorama-publishing.md](docs/panorama-publishing.md)) |
| `prism compare` | Compare control-sample CVs between two runs |
| `prism config-template` | Emit an annotated configuration template (`--minimal` for common options) |

## Pipeline

```
Merge reports  →  Transition→Peptide rollup  →  Peptide normalization
                                                          │
                          ┌───────────────────────────────┴──────────────┐
                          ▼                                              ▼
              Protein parsimony + rollup                          Peptide ComBat
                          ▼                                              ▼
                Protein normalization                           corrected_peptides
                          ▼
                    Protein ComBat
                          ▼
                 corrected_proteins  →  QC report
```

The two arms split after peptide normalization and **before** any batch correction, so each output is
ComBat-corrected exactly once, at the level it reports: the protein arm starts from the normalized
peptides, not the corrected ones. Normalization (RT-LOWESS by default) is fitted across all samples.
The reference and QC samples are what PRISM evaluates the result on - their CVs before and after appear
in the QC report. The reference samples can also anchor the batch correction
(`batch_correction.reference_anchored`, off by default), for batches that are not well balanced and
blocked or for results relative to that material. Neither normalization nor ComBat is fitted to
the QC samples in particular, so their CV is an independent check - except that with
`batch_correction.auto_revert` on, it also decides whether the batch correction is kept.

Optionally, a final **marker normalization** (Stage 5a, off by default) estimates one per-sample score
from a set of marker proteins — PC1 of the z-scored markers, at the protein level — and removes from
both corrected outputs the part that tracks it. It answers "what changed per unit of the marked
material" rather than "what changed in whatever was captured", which is the question a capture-based
experiment cannot otherwise separate. See
**[docs/methods.md](docs/methods.md#marker-protein-normalization)**.

## Configuration

`prism config-template` emits a commented YAML file with every option and its default. Key sections:

```yaml
transition_rollup:    # sum (default) | median_polish | topn | consensus | library_assist
global_normalization: # rt_lowess (default) | median | tic | quantile | none
batch_correction:     # ComBat; peptide/protein levels; reference_anchored: true|false
parsimony:            # fasta_path; shared_peptide_handling; enzyme (default trypsin) + enzyme_specificity
protein_rollup:       # median_polish (default) | sum | topn | maxlfq | ibaq
protein_normalization:# median (default) | tic | quantile | none
marker_normalization: # off by default; PC1 of a named protein list, applied to both outputs
qc_report:            # HTML report + plots, including peak quality per run in acquisition order
```

See **[docs/parameters.md](docs/parameters.md)** for the full parameter reference — every key, what
it does, and its default.

To compare different matrices, set both `global_normalization.method` and
`protein_normalization.method` to `tic`. If each matrix is its own Skyline document, also set
`batch_correction.enabled: false`: documents are the batches, so ComBat would remove the difference
between the matrices.

> [!WARNING]
> `vsn` normalization, offered up to dotnet-v26.36, has been removed because it compressed fold
> changes: a true 2-fold change read as 1.6-fold at most. Run results made with it again with another
> method. See [docs/methods.md](docs/methods.md#variance-stabilizing-normalization-removed).

A run records its full configuration to `parameters.json`; `prism run --from-provenance
out/parameters.json` reproduces an earlier run's settings. Add `-c overrides.yaml` to change only the
keys that file sets and keep the rest from the earlier run.

## Output

| File | Scale | Contents |
|---|---|---|
| `corrected_peptides.parquet` | linear | Normalized, batch-corrected peptide quantities |
| `corrected_proteins.parquet` | linear | Normalized, batch-corrected protein quantities |
| `peptides_rollup.parquet` | log2 | Raw peptide abundances from the transition rollup |
| `proteins_raw.parquet` | log2 | Raw protein abundances from the peptide rollup |
| `protein_groups.csv` | — | Protein group / parsimony assignments |
| `sample_metadata.csv` | — | Resolved sample types and batches |
| `marker_normalization.csv` | — | Per-sample marker score and loadings (only with `marker_normalization`) |
| `tic_normalization.csv` | — | Per-sample MS1 TIC area and scaling (only with method `tic`) |
| `parameters.json` | — | Full run configuration (provenance) |
| `qc_report.html` + `qc_plots/` | — | QC report and diagnostic plots |

## Build the Skyline external tool

```bash
dotnet msbuild dotnet/build/package.proj /p:Configuration=Release
# -> dotnet/publish/SkylinePrism.zip  (SkylinePrism.exe + tool-inf/ + runtime DLLs)
```

## Documentation

- **[dotnet/README.md](dotnet/README.md)** — building, testing, project layout, and CI for the C# code.
- **[SPECIFICATION.md](SPECIFICATION.md)** — the authoritative algorithm/format specification.
- **[docs/](docs/)** — [the Skyline tool](docs/skyline-tool.md), [parameters](docs/parameters.md), [methods](docs/methods.md), [output files](docs/output_files.md), [protein parsimony](docs/parsimony.md), [publishing to Panorama](docs/panorama-publishing.md), and [building a Skyline external tool](https://github.com/uw-maccosslab/claude-plugin-skyline-external-tool) (its own repo now, a Claude plugin).

## License

MIT — see [LICENSE](LICENSE). Skyline is an external tool (<https://skyline.ms>); PRISM processes its
exports and does not modify Skyline.
