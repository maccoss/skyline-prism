# CLAUDE.md - AI Agent Guidelines for Skyline-PRISM

This document provides context and guidelines for AI agents working on the Skyline-PRISM project.
It is the single source of truth for agent guidance (it supersedes the former `AGENTS.md`).

> **Building or extending the Skyline external tool?** The canonical field guide (RPC, reports, `.blib`,
> chromatograms, packaging), a scaffolding skill, and a `dotnet new` template now live in the
> **[uw-maccosslab/claude-plugin-skyline-external-tool](https://github.com/uw-maccosslab/claude-plugin-skyline-external-tool)**
> Claude plugin (formerly `skyline-external-tools-ai`; the old address redirects). PRISM is one of the
> example tools it draws from.
>
> **Read it before touching anything under `dotnet/src/SkylinePrism.{Skyline,App}/`.** Load the
> `skyline-external-tool` skill if the plugin is installed (it carries the references), or read a clone
> of the repo. Everything is under `plugin/skills/skyline-external-tool/references/`: start with
> `CRITICAL-RULES.md` (the hard-won gotchas: transform `args[0]`, connect-per-call,
> `PipeTransmissionMode.Message`, invariant culture, `.blib` `Pooling=False`, the launch-verify ship
> gate), then the section you need of `skyline-external-tools.md` (the field guide; `TOC.md` at the repo
> root indexes it). `git pull` a clone if it looks stale; **update the guide there, not here** -
> `docs/skyline-external-tools.md` in this repo is only a pointer stub.

## Project Overview

**Skyline-PRISM** (PRISM for short) normalizes LC-MS proteomics data exported from [Skyline](https://skyline.ms), with robust protein quantification using Tukey median polish and ComBat batch correction. The name is no longer an acronym: do not expand it. It ships as a cross-platform `prism` CLI and a Windows Skyline external tool, both built from the .NET 10 code under `dotnet/`.

> [!NOTE]
> PRISM began as a Python package (`skyline-prism` on PyPI). That engine was **retired and removed** after its last release, `v26.4.4`; the C# code reproduced its numbers to 1e-9 on the deterministic stages. Older Python releases remain available from the `v*` tags and PyPI but are unmaintained. Do not add Python engine code back, and do not describe PRISM as a Python package.

### Key Concepts

- **Transition-level input required**: PRISM expects transition-level data from Skyline (not peptide or protein summaries)
- **Rollup defaults differ by stage**: transition→peptide defaults to **`sum`**, peptide→protein to **Tukey median polish**. Median polish is available at both levels and is the robust choice where a row can be an outlier - an interfered transition, a badly-behaved peptide - but summing transitions is what the transition→peptide stage does unless asked otherwise. Peptide normalization defaults to **`rt_lowess`**.
- **ComBat batch correction**: standard (grand-mean) by default. The reference-anchored variant is opt-in, needs a common reference material in every batch, and has two uses: batches that are not well balanced and blocked, and results relative to that material. `auto_revert` (off by default) backs out either one if the control CV worsens
- **Dual-control validation**: Uses intra-experiment QC samples to validate corrections without overfitting
- **Sample outlier detection**: Automatic detection of samples with abnormally low signal (one-sided, on LINEAR scale). Can report or exclude outliers.
- **Two-arm pipeline**: the arms split after peptide normalization and BEFORE any batch correction, so each output is ComBat-corrected exactly once, at its own reporting level (peptide or protein)
- **Optional RT correction**: RT-dependent correction is implemented but DISABLED by default (search engine RT calibration may not generalize between samples)

### Scale Conventions

> [!CAUTION]
> **PARQUET FILES MUST ALWAYS CONTAIN LINEAR VALUES (NOT LOG2)**
>
> This is a critical requirement that has been incorrectly regressed multiple times.
> Always verify that output parquet files contain linear abundance values, not log2-transformed values.

| Stage | Scale | Notes |
|-------|-------|-------|

| **Input** | LINEAR | Raw peak areas from Skyline |
| **Internal** | LOG2 | All rollup/normalization operates on log2 scale |
| **Output** | LINEAR | Final peptide/protein output matrices (parquet/CSV) are always written in LINEAR scale (values are 2^x, not log2(x)) |

**Implementation Location:**
The log2→linear conversion happens where each arm's corrected matrix is written -
`NormalizeCorrectStage` / `StreamingNormalizeCorrect` (`CorrectedLinearPath`), for the peptide arm at
Stage 2b/2c and the protein arm at Stage 4b/4c.

**Important:** Intermediate files (`peptides_rollup.parquet`, `proteins_raw.parquet`) remain in LOG2 scale for normalization and batch correction. Only the **final** output files (`corrected_peptides.parquet`, `corrected_proteins.parquet`) are converted to linear.

**Display conventions:**
- **Box plots**: Display LINEAR values (from parquet)
- **PCA plots**: Use LOG2 internally (convert from linear parquet for variance stabilization)
- **CV calculations**: Always on LINEAR values

**Do not write log2 values to final output files.**

The pipeline automatically handles transforms:
- Input linear values are log2-transformed for processing
- Output values are back-transformed to linear (2^x) before writing

When calling `SkylinePrism.Core` types directly, check the XML doc comments: every matrix-taking
method states whether it expects LOG2 or LINEAR.

### Data Density (CRITICAL - PRISM input is normally COMPLETE)

> [!IMPORTANT]
> **Skyline exports have no missing values.** Skyline integrates *imputed peak boundaries* for every
> replicate, so every transition has an area in every run - even where there is no real signal. The
> peptide x sample matrix that reaches Stage 2b/2c is therefore **dense**, and NaN is the rare
> exception, not the norm.

Do not design or justify an algorithm on the assumption that missing values are common. When
choosing between two behaviors, **the dense case is the one that matters**; the sparse case must be
*supported*, not optimized for. (This was got backwards once: a ComBat change was justified as
"matches the reference implementation on data with missing values - which is all real proteomics
data". The opposite is true.)

Supporting evidence in the repo: the `mini` golden fixtures contain 0 nulls and 0 NaNs; `#N/A`
tokens in a real export are imputed at the **transition** level (`tests/.../MissingValueTests.cs`);
`TransitionRollup` emits NaN for a peptide x sample cell only when that peptide had *no* transition
with data at all in that run.

Missing values do still occur, and must keep working:

- **Merging documents with different target lists.** PRISM takes a LIST of Skyline documents (one
  per plate/batch). A peptide present in one document but absent from another is NaN for every
  replicate of the second - which is also the "feature absent from a whole batch" case that
  `sva::ComBat` cannot express at all (it dies with a singular design).
- Peptides filtered out of one run but not another, and genuinely unintegrated data.

### CV Calculation (CRITICAL)

**CVs must ALWAYS be calculated on LINEAR scale data, NEVER on log-transformed data.**

Correct calculation (`CvMetrics`, which every CV in the QC report goes through):
```csharp
var linear = Math.Pow(2, log2Value);   // back-transform first
var cv = stdDev(linear) / mean(linear) * 100.0;   // CV as a percentage
```

Rationale: On log scale, variance is artificially compressed. A CV of 5% on log2 data would be meaningless - true biological CVs for proteomics control samples typically range from 10-30%.

### Ion Counts vs Signal (CRITICAL)

> [!CAUTION]
> **A scan's intensity is a RATE, in ions per SECOND. Ions = intensity x injection time in seconds.**
>
> Two separate mistakes live here and both were made:
>
> 1. **Dropping the injection time** leaves a rate, and a rate summed over scans is not a count.
>    Dividing a peak area by it gives a ratio carrying units of time - not a fraction at all - and it
>    looked like a perfectly plausible coverage percentage. No single factor describes how wrong it
>    was, because the numerator differed too; the dimensional argument is the whole of it.
> 2. **Using milliseconds** makes every total **1000x** too large. The cvParam is in milliseconds and
>    the intensity is per second, so the conversion is required. This one cannot be caught by looking
>    at the fraction - both sides carry the same weighting, so the ratio cancels exactly. It is
>    caught by per-scan plausibility against the AGC target: 3.7e8 ions in one MS1 scan is
>    impossible; 3.7e5 is right.
>
> | quantity | what it is | safe to divide by a TIC sum? |
> |---|---|---|
> | Skyline `Area` | intensity x time, **background-subtracted** | no - and the `Background` column needed to undo that is not always exported |
> | Skyline `LC Peak Transition Ion Count` | intensity x injection time (already ions) | yes, but Skyline computes it ~29x slower per row |
> | intensity x injection time in **ms** | 1000x an ion count | the FRACTION is right, the totals are not |
> | a scan's TIC cvParam | a sum of intensities, i.e. a rate | only against another rate |
> | PRISM's acquired/assigned ions | intensity x injection time, summed | yes - both sides measured identically |
>
> Rules that follow, all of them learned the hard way:
>
> - **Never divide a peak area by a summed TIC.** The removed MS2 signal accounting did exactly
>   this, with the hazard documented on its own enum, and produced a plausible-looking coverage
>   percentage that was a ratio carrying units of time. Documenting a trap does not stop it.
> - **Never sum per-transition areas or ion counts to get "assigned".** Two peptides whose fragments
>   fall within the extraction tolerance of each other in one isolation window extract the SAME
>   detector counts, so summing credits both and can push assigned past acquired. `ClaimedSignalIndex`
>   merges the claims into disjoint m/z ranges *first*, so there is one reading to count and nothing
>   to correct afterwards.
> - **Never clamp a fraction over 1.** It is impossible, so it means a defect - a units mismatch, an
>   isolation scheme that does not match the acquisition, or claims merged too loosely. Clamping turns
>   a visible bug into a plausible reading; `IonAccountingRow.Exceeded` exists so callers refuse to
>   draw it.
> - **`TicArea` is MS1 by construction** and must never be an MS2 denominator. On the committed
>   cohort fixture the *precursor* areas of 327 of 75,202 peptides alone come to 45.6% of it.

### Peptide Modification Format (CRITICAL)

> [!CAUTION]
> **Skyline exports and BLIB spectral libraries use DIFFERENT modification formats.**
>
> This has caused repeated issues. Always convert between formats when matching peptides to library spectra.

| Source | Format | Example |
|--------|--------|---------|
| **Skyline export** | Unimod IDs in parentheses | `C(unimod:4)`, `M(unimod:35)` |
| **BLIB library** | Mass deltas in brackets | `C[+57.02146]`, `M[+15.99491]` |

**Common modifications:**

| Modification | Unimod Format | BLIB Format |
|--------------|---------------|-------------|
| Carbamidomethyl (Cys) | `C(unimod:4)` | `C[+57.02146]` |
| Oxidation (Met) | `M(unimod:35)` | `M[+15.99491]` |
| Phosphorylation (Ser) | `S(unimod:21)` | `S[+79.96633]` |
| Phosphorylation (Thr) | `T(unimod:21)` | `T[+79.96633]` |
| Phosphorylation (Tyr) | `Y(unimod:21)` | `Y[+79.96633]` |

**How PRISM matches** (`SpectralLibrary.GetSpectrum`): rather than translating one notation into
the other - which needs a table entry per modification and silently fails on the next one - it looks up
the **exact** `modifiedSequence_charge` key first, then falls back to a key with **all** modification
notation stripped (`StripModifications` removes `(unimod:N)`, `[+57.02146]`, `[Carbamidomethyl]` and
`(...)` alike). So any notation matches any other, with no per-modification table to maintain.

> [!CAUTION]
> **I and L are deliberately NOT collapsed.** `NormalizeForMatching` exists but the library lookup does
> not use it: I/L give different predicted spectra and RTs, and every detected peptide has its own exact
> predicted spectrum in the library (it was detected against it), so collapsing them would force a match
> to the wrong spectrum. Do not "fix" the lookup by adding I/L normalization.

### Processing Pipeline

The current implementation follows this stage structure:

```text
Stage 1: Merge CSVs (streaming, memory-efficient)
    ↓
Stage 2: Transition → Peptide rollup (sum by default)
    ↓
Stage 2b: Peptide Global Normalization (rt_lowess by default)
    ↓ [Optional: RT correction - disabled by default]
    ├──────────────────────────────┐   <- the arms split HERE, before any ComBat
    ↓                              ↓
Stage 3: Protein Parsimony    Stage 2c: Peptide ComBat Batch Correction
    ↓                              ↓
    ↓                         PEPTIDE OUTPUT
    ↓                         (corrected_peptides.parquet)
Stage 4: Peptide → Protein Rollup (median polish)
    ↓
Stage 4b: Protein Global Normalization (median)
    ↓
Stage 4c: Protein ComBat Batch Correction
    ↓
Stage 5: Output Generation
    ↓
    PROTEIN OUTPUT
    (corrected_proteins.parquet)
    ↓
Stage 5b: QC Report Generation (HTML + plots)
```

**Key implementation details:**

- **Streaming processing**: Stage 1 uses DuckDB-based streaming to handle ~47GB datasets
- **Batch correction applied ONCE PER ARM, never twice to the same number**: the peptide output is
  corrected at Stage 2c, the protein output at Stage 4c, and the protein arm branches from the
  **normalized, pre-ComBat** peptide matrix so it does not inherit the peptide correction. Before
  dotnet-v26.15.0 the protein arm consumed the ComBat-corrected peptides and was then corrected
  again, which measurably hurt: on a 4-batch AD cohort the second correction moved held-out QC CV
  the wrong way (12.7% -> 13.0%) and tripped the control-asymmetry heuristic (reference improved
  3x more than QC; that heuristic was called "overfitting" at the time and is a NOTE now). Correcting once instead gives 16.3% -> 12.4% and no warning.
- **Independent outputs**: the two arms are genuinely independent - `corrected_peptides` is
  bit-identical whether or not protein-level ComBat runs, and vice versa.
- **Log files**: Automatically saved to output directory with timestamp (`prism_run_YYYYMMDD_HHMMSS.log`)
- **Metadata columns**: Uses `sample`, `sample_type`, `batch` (with automatic normalization from Skyline formats)

## Project Structure

```
skyline-prism/
├── dotnet/
│   ├── src/
│   │   ├── SkylinePrism.Core/       # Platform-neutral engine (net10.0)
│   │   │   ├── Pipeline/            # PrismPipeline (stage orchestration), NormalizeCorrectStage,
│   │   │   │                        #   StreamingNormalizeCorrect, Provenance (parameters.json)
│   │   │   ├── Rollup/              # TukeyMedianPolish, TransitionRollup, ProteinRollup,
│   │   │   │                        #   Sum/TopN/Consensus rollups
│   │   │   ├── BatchCorrection/     # ComBat, ComBatCore, ReferenceAnchoredComBat, StreamingComBat
│   │   │   ├── Normalization/       # Normalizer (median/rt_lowess/quantile), TicNormalization,
│   │   │   │                        #   OutlierDetector
│   │   │   ├── Parsimony/           # ParsimonyEngine, FastaParser, ProteinGroup
│   │   │   ├── Library/             # SpectralLibrary (.blib), LibraryRollup (noise-gated ratio +
│   │   │   │                        #   median fits), FragmentNoise, LibraryAssistPrecision
│   │   │   ├── Qc/                  # QcReport, CvMetrics, ValidationStatus, DynamicRange,
│   │   │   │                        #   PrecursorDensity, IsolationScheme
│   │   │   ├── IO/                  # DuckDbMerge, parquet readers/writers, SkylineColumns
│   │   │   ├── Numerics/            # Stats, Lowess, Pca, LinAlg, Kde
│   │   │   ├── Config/              # PrismConfig, ConfigTemplate, ConfigWriter
│   │   │   └── Visualization/       # PlotRenderer (ScottPlot/SkiaSharp)
│   │   ├── SkylinePrism.Cli/        # `prism` CLI (net10.0, cross-platform)
│   │   ├── SkylinePrism.Skyline/    # Skyline JSON-RPC + headless export (Windows)
│   │   └── SkylinePrism.App/        # WPF Skyline external tool / standalone GUI (Windows)
│   ├── tests/
│   │   ├── SkylinePrism.Tests/          # Core + CLI (xUnit, cross-platform)
│   │   ├── SkylinePrism.Tests.Windows/  # Skyline + App
│   │   └── fixtures/                    # Committed cross-engine goldens + bit-exact digests
│   ├── build/                       # Skyline-tool packaging (package-and-verify.ps1)
│   └── Directory.Build.props        # <Version> - one of the two release version sources
├── docs/                            # Parameter reference, methods, output files, parsimony
├── release-notes/                   # One file per release + the rolling dotnet-next draft
├── SPECIFICATION.md                 # Algorithm/format specification
└── CLAUDE.md                        # This file
```

## Key Algorithms

### Tukey Median Polish (Default for Protein Rollup)

The default for peptide→protein, and available for transition→peptide (whose default is `sum`). Decomposes a matrix into:
- Row effects (see table below)
- Column effects (sample abundance - **this is the output**)
- Residuals (noise/outliers - **preserved for biological analysis**)

| Rollup Stage | Row Effects Represent | Column Effects |
|--------------|----------------------|----------------|
| Transition → Peptide | Transition interference (co-eluting analytes) | Peptide abundance |
| Peptide → Protein | Peptide ionization efficiency | Protein abundance |

The median operation automatically downweights outliers without explicit filtering.

**Important**: Following Plubell et al. 2022 (doi:10.1021/acs.jproteome.1c00894), residuals are **preserved, not discarded**. Peptides/transitions with large residuals may indicate biologically interesting proteoform variation, PTMs, or protein processing.

**Implementation**:
- `Core/Rollup/TukeyMedianPolish.cs` → returns `MedianPolishResult` (row/column effects + residuals)
- `Core/Rollup/TransitionRollup.cs` → transition → peptide, writes `peptides_rollup_residuals.parquet`
- `Core/Rollup/ProteinRollup.cs` → peptide → protein, writes `proteins_raw_residuals.parquet`
- `Core/Pipeline/ResidualScaler.cs` → the batch-corrected copies of both residual files

### RT-LOWESS Normalization (the default)

Removes RT-dependent systematic variation (ion suppression, gradient drift) on top of the overall
loading difference. Per sample: fit a LOWESS curve of log2 abundance against `mean_rt`, evaluated on a
grid. The median of those curves across samples is the global curve; each peptide is shifted by the global
curve less its sample's curve, interpolated at the peptide's RT.

**Implementation**: `Core/Normalization/Normalizer.cs` → `RtLowessNormalize()`, with the smoother in
`Core/Numerics/Lowess.cs`. Tuned by `global_normalization.rt_lowess.{frac,n_grid_points}`; set
`global_normalization.method: median` for a plain per-sample median shift.

### MS1 TIC Normalization (`tic`)

Each sample is shifted by log2(its MS1 TIC area / the cohort median), from the report's `TicArea`. For
cohorts of different matrices (total plasma vs. captured vesicles), where every peptide-derived method
removes the difference being measured. It is Skyline's own "Total Ion Current" normalization, and the
golden (`dotnet/tests/fixtures/tic_normalization/`) is Skyline's export.

> [!CAUTION]
> **A sample is scaled by its TIC once, however many levels say `tic`.** Median can run on the peptides
> and again on the proteins because it is recomputed each time; the TIC area is a fixed property of the
> run, and subtracting it twice over-corrects by the whole difference (8-fold becomes 8-fold the other
> way). The protein step applies `TicNormalization.Remaining`: the scaling less what peptide
> normalization, of whatever method, already did. And this is a relative scale between samples, not a
> denominator for a fraction of signal - the rule against dividing a peak area by a summed TIC stands.

**Implementation**: `Core/Normalization/TicNormalization.cs`, `Core/IO/SampleTicAreas.cs`; the warning
when batches look like the matrices is `Core/BatchCorrection/BatchConfounding.cs`.

### ComBat Batch Correction

Full empirical Bayes implementation (Johnson et al. 2007):
- Estimates additive (location) and multiplicative (scale) batch effects
- Uses empirical Bayes shrinkage for robust estimation
- Supports reference batch, parametric/non-parametric priors, mean-only correction

**Implementation**: `Core/BatchCorrection/ComBat.cs` (+ `ComBatCore` for the estimator,
`ReferenceAnchoredComBat` for the opt-in anchored variant, `StreamingComBat` for the bounded-memory
path). `Core/Qc/BatchCorrectionEvaluator.cs` decides the opt-in `auto_revert`.

### Library-Assisted Rollup

A sample's abundance is one scale times the library's total; a fragment reading far above its library
share is interference and is left out of the scale (filled in at scale x library, so its share counts
but its measurement does not). Default fit `noise_gated_ratio`: scale = kept signal / kept library
intensity, and a fragment is removed only when it is above twice its prediction AND beyond
`library_noise_sigma` SDs of the cohort's fragment noise, measured within the reference/QC pools
before the fit. `median_polish` (median of log ratios, ungated 2x removal) is the earlier default,
kept so earlier results reproduce.

> [!CAUTION]
> **Judge a change here on accuracy as well as precision - pool CVs alone reward the wrong method.**
> An interferent that is the same in every injection of a pool reads as signal, so `sum` looks MORE
> precise under interference while compressing every fold change. What settled the method choice
> (FLARE-Extended, see `docs/methods.md`) was a known-truth test: synthetic interference of known size
> added to real fragment data, scored by the slope of each method's profile against its own clean
> profile across subjects. MS1 is not a usable yardstick on these ion-trap DIA data (more variance and
> interference than MS2, often absent). And do not "fix" noise by discarding zero areas or the
> interference removal: zeros are ~23% of fragment cells and are real near-zero signal, and removal
> is the method's purpose. The shipped median fit's noise came from removing fragments that were only
> noise-high - which the noise gate prevents - not from removal as such.

**Implementation**: `Core/Library/LibraryRollup.cs` (both fits), `FragmentNoise.cs` (the noise and
expected-CV curves, `library_assist_noise.json`), `LibraryAssistPrecision.cs` (the per-peptide
precision check, `library_assist_precision.csv`); golden `dotnet/tests/fixtures/library_assist/`.

## Development Guidelines

### Style Guidelines

- **No emojis**: Do not use emojis in code, documentation, comments, or output messages. Use plain text instead (e.g., "PASSED" instead of "✓", "WARNING" instead of "⚠️").
- **This is a strict requirement**: All status indicators, section headers, and documentation must use plain ASCII text. Use prefixes like "[WORKING]", "[ISSUE]", "[TODO]" instead of emoji symbols.
- Unicode arrows (→) for flow diagrams are acceptable.

### Building

Requires the [.NET 10 SDK](https://dotnet.microsoft.com/download).

> [!NOTE]
> **Why .NET 10, and what a bump costs.** .NET 10 is the current LTS (support to Nov 2028); .NET 8's LTS
> ends 10 November 2026, which is what prompted the move.
>
> The version lives in **three kinds of place**, and the third is the one that gets missed:
> 1. `global.json` at the repo root - the single SDK pin. It governs the whole tree, and both workflows
>    read it via `global-json-file:` rather than repeating a version, so CI cannot drift from it.
> 2. Every `<TargetFramework>`.
> 3. `dotnet/src/SkylinePrism.App/tool-inf/info.properties` - the Skyline tool manifest, which states the
>    required runtime **inside the shipped zip**. It is the closest thing to documentation at the point
>    of failure, and the .NET 10 migration shipped it still saying 8 until review caught it.
>
> Prose in `README.md`, `dotnet/README.md`, the workflow headers and the `<!-- Plain net8.0 ... -->`
> comments above the target lines all need it too - a mechanical rename leaves comments contradicting the
> line beneath them.
>
> The artifacts are **framework-dependent by design**, so a major bump means every user installs a new
> runtime before the tool will start. That is a coordinated upgrade for a lab, not a silent one; do not
> do it for a minor gain.
>
> **Verify DuckDB, not just the test suite.** A runtime change moves GC and marshalling behavior, which
> is precisely where DuckDB.NET has failed here before (see the caution below: `AccessViolation` and bare
> segfaults, reproduced across two DuckDB versions and four configurations). A green `dotnet test` says
> nothing about it - run a real cohort through Stage 1 and Stage 2. The .NET 10 move was checked that
> way on a 47M-row, 93-sample cohort.

```bash
cd dotnet
dotnet build                                  # whole solution (Windows: includes the WPF tool)
dotnet build SkylinePrism.CrossPlatform.slnf  # Core + CLI only (Linux/macOS)
```

### Running Tests

**Always run the tests after making changes:**

```bash
cd dotnet
dotnet test                                                  # everything
dotnet test tests/SkylinePrism.Tests/SkylinePrism.Tests.csproj   # Core + CLI only
dotnet test --filter "FullyQualifiedName~QcReport"           # one area
dotnet test --filter "FullyQualifiedName~QcReportTests.MedianCv_MatchesHandComputed"  # one test
```

**Test expectations:**
- All tests must pass before committing
- New features need tests; a bug fix starts with a failing test that reproduces it
- `dotnet/tests/fixtures/` holds committed goldens: cross-engine parity references and the
  **bit-exact quantity digests**. A digest failure is the gate working - find out which quantity moved
  and why before even considering regeneration (see `dotnet/tests/fixtures/README.md`)

### Code Style

- Follow the surrounding code: same naming, same comment density, same idiom
- `dotnet build` must be **warning-free**; do not silence a warning you can fix
- XML doc comments on public types/members, especially the scale a matrix argument expects

> [!CAUTION]
> **A reader must never take a file hostage, and a writer must not demand exclusivity.**
> `File.OpenRead` shares Read and NOTHING else, so while it is open nobody can write, replace or
> delete the file - including the program that owns it. PRISM reads its own output directory from
> the GUI while the pipeline writes to it, so that default turned an ordinary read into a lock: a
> 48-replicate ion accounting measurement, hours of instrument reads, failed to save because PRISM
> was holding the file it was trying to write. Every parquet reader now goes through
> `ParquetColumnIo.OpenRead` (`FileShare.ReadWrite | Delete`) and every writer opens with
> `FileShare.Read`, which still excludes a second writer.
>
> Measured on Windows with one holder open and everything else tried against it. Do not reason
> about this from first principles - the answers are not symmetric:
>
> | holder shares | create-write | copy-over | rename-over | delete |
> |---|---|---|---|---|
> | `Read` (what `File.OpenRead` gives) | refused | refused | refused | refused |
> | `ReadWrite \| Delete` | OK | OK | **refused** | OK |
>
> So **a rename-over is the strictest operation available**: it is refused while ANY handle is open
> on the target, even a fully permissive one. An "atomic rename" is therefore not automatically
> safer than an overwriting copy - it fails in exactly the case it tends to be reached for, and
> shipping one here made a narrow failure wider.
>
> **And `File.Move` reports the DESTINATION path in its error whatever went wrong**, so a locked
> source is reported against a file that may not even exist. Two rounds of investigation went to
> the wrong file on the strength of that sentence. The two cases do have distinct text - a held
> source gives "The process cannot access the file ... because it is being used by another
> process", a held destination gives "Access to the path is denied" - but both quote the
> destination. Use `FileHolders.Describe` to name the actual holder (Restart Manager, no elevation
> required) rather than trusting the message.

> [!CAUTION]
> **`dotnet build SkylinePrism.sln` does NOT build `SkylinePrism.Pwiz`.** The reader is opt-in
> (`-p:PrismWithPwiz=true`), so a warning in it - or a break in it - is invisible to the ordinary
> solution build, to `dotnet test`, and to the cross-platform CI jobs. It surfaces only in the ship
> gate, `dotnet-release.yml`, and the `cli-reader` CI job, and **none of those fail on a warning**, so
> it can ship silently. A malformed XML doc comment reached a packaged zip this way. After touching
> anything under `dotnet/src/SkylinePrism.Pwiz/`, build it explicitly:
>
> ```bash
> dotnet build src/SkylinePrism.Pwiz/SkylinePrism.Pwiz.csproj -p:PrismWithPwiz=true -p:IAgreeToVendorLicenses=true
> ```
>
> Pass `-p:PwizDir=<root of a ProteoWizard/pwiz master checkout>` if it is not cloned to
> `../../ProteoWizard/pwiz` from this repository. Expect 0 warnings in total: pwiz master builds
> warning-free (it treats its own warnings as errors), so any warning is PRISM's.

### Documentation Updates

**Keep README.md updated:**
- When adding new features, update the README.md to document them
- When changing CLI commands, update the usage examples
- When adding new configuration options, update every config surface (see below)

**CRITICAL: Configuration is a contract - keep the template, schema, and docs in sync**

A config-driven feature has multiple surfaces that MUST stay consistent. Whenever you **add, rename, or
remove** a configuration key, update ALL of the relevant surfaces in the SAME change:

1. The config class property in `dotnet/src/SkylinePrism.Core/Config/PrismConfig.cs`
2. `ConfigTemplate.Default()` (and `.Minimal()` if common) in `ConfigTemplate.cs` - the emitted YAML
3. The `KnownKeys` schema (`BuildSchema()`) in `PrismConfig.cs` - so `FindUnknownKeys` accepts it while
   still warning on typos/unknown keys
4. `ConfigWriter` - the minimal round-trippable YAML, which is also what the QC report's Processing
   Parameters table renders from (`QcReport.ParameterRows`), so a key added there reaches both
5. `StageDependencies.ByStage` - which pipeline stage(s) the key can change the OUTPUT of, or
   `OutputIrrelevant` with the reason. **This one is a correctness surface, not a documentation one:**
   the stage cache reuses a stage whose declared keys are unchanged, so a key missing from this table
   means a re-run silently keeps output computed with the OLD value.
   `StageDependencyCoverageTests` fails the build on an unclassified key, and separately asserts that
   mutating a key changes exactly the fingerprints of the stages that declare it - so this cannot be
   satisfied by listing the key in the wrong place.
6. `docs/parameters.md` - the parameter reference (key, default, description).

Confirmation is MANDATORY, not optional:
- **Adding a feature:** run `prism config-template` and confirm the new key appears in the generated YAML
  (active, or a commented example for method-specific keys), and add a row to `docs/parameters.md`. The
  C# test `ConfigValidationTests.ConfigTemplate_HasNoUnknownKeysAndValidates` fails if the emitted
  template contains a key the schema does not know - fix the schema/template, do not silence it.
- **Removing a feature:** delete the key from the template AND the schema AND `docs/parameters.md`. A
  removed key must never linger in the generated YAML.
- **A key PRISM does not implement** (including one left over from the retired Python engine) must
  never be silently ignored - make it warn (`FindUnknownKeys`) or abort (`PrismConfig.Validate`).

Users generate their configs via:
```bash
prism config-template -o config.yaml           # Full template
prism config-template --minimal -o config.yaml  # Minimal template
```

**SPECIFICATION.md** contains the detailed technical specification. Reference it for algorithm details but avoid modifying it unless the fundamental approach changes.

## Key Files to Understand

### SPECIFICATION.md
The authoritative technical specification. Contains:
- Input/output formats (Skyline report columns)
- Algorithm details (RT correction, median polish, parsimony)
- Processing pipeline stages (two-arm design)
- Configuration parameters

### Configuration Templates (IMPORTANT)

**The templates are generated from `ConfigTemplate.Default()` / `.Minimal()` in
`dotnet/src/SkylinePrism.Core/Config/ConfigTemplate.cs`** - there is no checked-in template file to
edit. Keep them in step with the `KnownKeys` schema in `PrismConfig.cs`; the test
`ConfigValidationTests.ConfigTemplate_HasNoUnknownKeysAndValidates` fails if the emitted template
contains a key the schema does not know. See "Configuration is a contract" above for the full
checklist.

Users generate templates via:
- `prism config-template -o config.yaml` (full template)
- `prism config-template --minimal -o config.yaml` (common options only)

Key sections:
- `transition_rollup`: Transition→peptide rollup (method: sum, median_polish, topn, consensus, library_assist)
- `global_normalization`: Peptide normalization (method: rt_lowess (default), median, tic, quantile, none)
- `sample_outlier_detection`: Detect low-signal samples (method: iqr or fold_median, action: report or exclude)
- `batch_correction`: ComBat settings (enabled, peptide_level, protein_level, reference_anchored, auto_revert)
- `protein_rollup`: Peptide→protein rollup (method: median_polish, sum, topn, maxlfq, ibaq)
- `protein_normalization`: Protein-level normalization (method: median (default), tic, quantile, none)
- `parsimony`: Shared peptide handling (all_groups, unique_only, razor) + enzyme / enzyme_specificity
- `qc_report`: QC report generation (enabled, save_plots, peak_quality)

### Core/BatchCorrection/
- `ComBat.Run()`: the entry point for a wide LOG2 matrix + batch labels
- `ComBatCore`: the empirical-Bayes estimator itself (shared by every path)
- `ReferenceAnchoredComBat`: the opt-in variant anchored on reference samples across batches
- `StreamingComBat`: the same result with bounded memory, a row group at a time
- `Qc/BatchCorrectionEvaluator`: the `auto_revert` decision (control CV worsened by >10%)

### Core/Panorama/
- `OutputPublishing`: one publish, shared by `prism publish` and the tool's Publish to Panorama window -
  upload first (so the pages can link to it), then the QC page, then the quant page, then the links
  page and the Wiki web part that shows it on the folder's page. Targets are remembered in the output
  directory's `panorama.json` (folders, page names and that web part's id, never a credential: that
  file is uploaded with the outputs).
- `PanoramaClient` (+ `.WebDav`, `.Wiki`, `.Portal`): ported from LabOps, which built on PanoramaBridge's
  measurements. `PanoramaSignIn` tries `PRISM_PANORAMA_API_KEY`, then PanoramaBridge's Credential
  Manager entry, then LabOps's, then PRISM's own, and writes only PRISM's.
- `WikiReport`: a report as a page Panorama accepts. `PanoramaPublisher`: pages owned through a
  fingerprinted footer, uploads verified against the server's own MD5s.

> [!CAUTION]
> **Panorama refuses HTML that a browser would happily render, and says only "403".** Measured on
> panoramaweb.org (October 2026); see `docs/panorama-publishing.md`:
> - a wiki body with a `<style>`, `<link>`, `<script>` or form element, an `on*` attribute, or `url()`
>   in a style attribute is refused outright for anyone not a trusted developer - so the reports' CSS
>   is inlined (`WikiReport.FromReport`);
> - an uploaded `.html` file gets the same rules **plus a `<!doctype>` is refused** - the same bytes
>   named `.txt` go through. So the reports are uploaded as `WikiReport.ToPanoramaFile`. Any new
>   element or style added to a report must keep `WikiReport.Refusals` empty;
>   `CliIntegrationTests.Publish_DryRun_SaysThePlan_AndTheRealReportPassesPanoramasRules` checks the
>   real generated report, not a hand-made one.
> - MKCOL on an existing folder answers **200**, not the 405 PanoramaBridge measured; an attachment
>   whose name is taken is refused with a *warning* in a 200 response, not replaced; a wiki POST needs
>   the CSRF token from `login-whoami.api` with that session's cookie, even with an API key.
> - **`project-addWebPart.view` takes the column by LabKey's internal name, and a wrong one fails
>   silently.** The body is `!content` (`WebPartFactory.LOCATION_BODY`); `project-getWebParts.api`
>   reports it as `body`. Sent `body`, the action still saves the part - in a column no page renders
>   and the listing omits - and answers with the same redirect a success gives. Ten invisible Wiki
>   parts were left on the test folder this way before the cause was found. Go through
>   `PanoramaClient.InternalLocation`, which refuses a column it does not know.
> - **Wiki attachments are not versioned** - they belong to the page, not a version of it. A plot is
>   attached under a name carrying a hash of its bytes (`WikiReport.FromReport`), and the previous
>   publish's plots are removed only after the new body is saved. Reusing a fixed name per position,
>   as the first version did, made every older version in the page history show the newest run's
>   plots.
> - A Panorama (Targeted MS) folder's page is `DefaultDashboard`, not `portal.default`
>   (`MainPageIdAsync` goes by the folder type, and for a type it does not know, by which page holds
>   the parts the start page renders), and adding a web part needs folder administrator permission -
>   without it the links page is published and the outcome says why.
> - **`panorama.json` holds the directory's `publish_id`, so a publish reads it strictly**
>   (`PanoramaTargets.LoadForPublish`): unreadable after retries, the publish stops. `Load`'s leniency
>   (anything wrong reads as "nothing remembered") is for showing remembered folders only - used for a
>   publish, a moment's lock replaced the id and every page the directory had published was then
>   refused as another's.

### Core/Qc/
- `QcReport.Generate()`: builds the self-contained `qc_report.html` from an output directory
- `IonAccountingRun` / `IonAccountingStore` / `ClaimedRegionLoader` / `ClaimedSignalIndex` /
  `AssignedPeptides`: ion accounting - how many ions reached the detector and what fraction a peptide
  sequence explains, at each MS level. Cached as `ion_accounting.parquet` + `ion_cycles.parquet`.
  **The cycles file is created at the start of a measurement and one row group is APPENDED per
  replicate** (`IonAccountingStore.BeginCycles` / `AppendCycles`), so `ion_cycles.parquet` is valid
  and current under its own name from the first replicate onward - parquet rewrites its footer on
  every close, so a run killed at replicate 499 of 500 leaves 499 readable replicates. Two shapes
  this must never turn back into. **Rewriting the whole accumulated table** each time is O(N^2):
  measured at 883 MB written to persist 36 MB over 48 replicates, ~92 GB projected at 500. **Writing
  to a staging file and renaming it over the real one** is worse than it sounds - a rename-over is
  the strictest operation available (see the file-sharing table under "Code Style"), refused while
  ANY handle is open on the target, so it fails in exactly the case it is reached for; that shipped
  once and made a narrow failure wider. `RecoverStagedCycles` / `CyclesPathFor` still read an
  `ion_cycles.parquet.new` left by a build before dotnet-v26.25.1, taking the newer of the two. That is
  a migration path for one release, not a design to extend.

  > [!CAUTION]
  > **An append is NOT atomic, and what it damages is the WHOLE file.** Parquet keeps its metadata
  > at the end, so appending overwrites the existing footer with the new row group and writes a fresh
  > footer after it; in between, the file has no footer and reads as **nothing** - not "everything
  > except the replicate in flight". Measured: a four-replicate file truncated at its footer offset,
  > which is exactly what the first write of an append does, gives 0 rows instead of 3,000.
  >
  > So `ParquetWideWriter.Append` copies the bytes it is about to overwrite to
  > `<file>.footer` first, and `IonAccountingStore.RepairCycles` puts them back - automatically, from
  > the read path, because the reader is where the damage is noticed. The footer is ~1,577 bytes per
  > row group (measured, linear from 8 to 120 groups), so the protection costs about 188 MB over a
  > 500-replicate run against 376 MB of data. Never remove the backup to save those bytes: without
  > it, a run killed at replicate 499 of 500 loses all 499, which is the exact promise appending was
  > introduced to keep.
  >
  > **Starting the file over is part of the OPEN** (`Append(..., replace: true)` -> `FileMode.Create`),
  > never a `File.Delete` before it. A delete can be refused and then succeed a moment later - a
  > scanner or an SMB holder letting go inside the append's own retry window - and the next open
  > finds the file and APPENDS, mixing two measurements and two settings keys in one file with
  > nothing said.
  **The cache is keyed on `IonAccountingStore.SettingsKeyFor`, and the key is stored in the file:**
  it covers both extraction tolerances, the isolation scheme, the selected lists AND a fingerprint of
  the instrument files and `merged_data/`. Add anything that changes the numbers and it must go in
  that key, or a re-run replots the previous run's numbers under the new run's caption with nothing
  failing loudly - both plots look right, and the caption comes from the cache.
  **A keyed cache is not necessarily a complete one:** `--max` measures a few replicates and writes a
  valid file, so reuse is decided by which replicates it covers, never by the key alone.

  > [!NOTE]
  > This replaced `Ms2SignalAccounting`, removed in dotnet-v26.25.1 along with `qc_report.ms2_signal`,
  > `prism ms2-signal` and the `PRISM-Ions` report. It divided a sum of Skyline peak areas by a
  > summed total ion current - an intensity-time integral over an intensity - so its "fraction" was
  > never one. Do not reintroduce any part of it; an output directory from dotnet-v26.24.x may still
  > hold `ms2_signal*.parquet`, which nothing reads.
- `CvMetrics`: every median CV in the report (always computed on the LINEAR scale)
- `PeakQuality` (+ `QcReport.PeakQuality`, `PlotRenderer.PeakQuality`): the "Peak Quality by
  Acquisition Order" section - Skyline's shape correlation, isotope dot product, RT and FWHM per
  precursor x run, scored as a robust z against each precursor's own median and summarized per run in
  acquisition order (`AcquisitionOrder`, the same rule that writes `run_order` into
  `sample_metadata.csv`). Read from `merged_data/` every time the report is made; pinned by
  `tests/fixtures/peak_quality/`.

  > [!CAUTION]
  > **Skyline writes a missing Shape Correlation as NaN, not null, and DuckDB sorts NaN above every
  > number** - so a `median()` over the raw column is biased upward by however many fragments lacked
  > one. Unfiltered, the worst Verapamil run read 0.81 instead of 0.66 and nearly vanished, because
  > the degraded runs are the ones with the most NaNs. Filter `isfinite()` before any median or
  > quantile over a Skyline metric. (A numpy check of the same query is no safer: `fetchnumpy()`
  > hands NULL back as a MASKED entry, and `np.asarray` turns it into a number.)
- `ValidationStatus`: the dual-control pass/fail verdict, its warnings and its notes
- `DynamicRange`, `PrecursorDensity`, `IsolationScheme`: the GUI's analysis tabs
- `IsolationSchemeCatalog` / `IsolationSchemeResolver` / `RawData/IsolationWindowProbe`: the
  acquisition's DIA isolation windows - where they come from and where they are kept.
  **A DIA analysis document declares none of its own** (`<isolation_scheme name="Results only" />`):
  Skyline reads them from the data at import and does not write them down, so the instrument files
  are the only original and the analysis outlives them. Two copies are therefore written beside the
  outputs and both matter: `isolation_schemes.xml` (what the density picker reloads, and the only
  place a per-batch document scheme is kept) and `parameters.json` -> `isolation_schemes` (window
  edges included, so a result archived on its own can still be re-binned). `IsolationWindowProbe`
  reads the windows for the cost of opening ONE file - they are scan headers in the first two
  acquisition cycles - so never reach for `Ms2SignalReaders.Read` to get them: that measures the
  whole run to use one field of the answer.
- `Pipeline/Provenance.RecordExtraction` / `ReadExtraction`: the EXTRACTION windows, recorded in
  `parameters.json` for the same reason the isolation windows are - the tolerances live in the
  Skyline document and a result outlives it. **Record the quadruple** (analyzer, resolution,
  resolution_mz, selective_extraction), never a setting string: `ProductMassTolerance.ToSetting()`
  returns null for tof, orbitrap, ft_icr and selective-extraction QIT, and an earlier version of
  this recorded exactly nothing on those instruments while looking correct on centroided.
- `Visualization/PlotRenderer`: every plot (ScottPlot/SkiaSharp), rendered headlessly

### dotnet/Directory.Build.props
`<Version>` - drives every assembly version, `prism --version`, and provenance `pipeline_version`.
It must match `SkylinePrism.App/tool-inf/info.properties` `Version =` and the release tag.

Every surface that prints a version goes through `Core/Pipeline/PrismVersion.Current`, which reads
`AssemblyInformationalVersion` (MSBuild's verbatim copy of `<Version>`). Do **not** reach for
`Assembly.GetName().Version`: it returns a `System.Version`, always normalized to four components, so
`<Version>26.24.2` surfaces as `26.24.2.0` - a fourth number PRISM's CalVer scheme does not have and
nothing can ever change. That padded form shipped in the QC report footer and `prism --version` up to
v26.24.2; `PrismVersionTests` now pins it out.

## CLI Commands

The `prism` CLI is the cross-platform entry point. The primary command is `prism run`:

```bash
# Run the full PRISM pipeline (recommended)
prism run -i skyline_report.csv -o output_dir/ -c config.yaml -m metadata.csv
```

This produces:
- `corrected_peptides.parquet` - Peptide-level normalized/batch-corrected quantities
- `corrected_proteins.parquet` - Protein-level normalized/batch-corrected quantities
- `peptides_rollup.parquet` - Raw peptide abundances from transition rollup (before normalization)
- `proteins_raw.parquet` - Raw protein abundances from peptide rollup (before normalization)
- `protein_groups.csv` - Protein group definitions
- `peptides_rollup_residuals.parquet` / `proteins_raw_residuals.parquet` - median-polish residuals,
  plus `corrected_*_residuals.parquet` (batch-corrected copies), if `output.include_residuals`
- `sample_metadata.csv` - resolved sample, batch and sample type per replicate
- `parameters.json` - complete processing parameters for reproducibility (provenance)
- `qc_report.html` - HTML QC report with embedded diagnostic plots
- `qc_plots/` - Directory containing PNG plot files (if `save_plots: true`)

### Reproducibility with --from-provenance

The `parameters.json` output contains all processing parameters, enabling exact re-runs:

```bash
# Re-run with exact same parameters on new data
prism run -i new_data.csv -o output2/ --from-provenance output1/parameters.json

# Override specific settings while keeping others from provenance
prism run -i new_data.csv -o output2/ --from-provenance output1/parameters.json -c overrides.yaml
```

With both, each key `overrides.yaml` sets replaces the provenance's value and every other key keeps
it; a subsection merges key by key, a list is replaced whole. Unknown keys warn exactly as a plain `-c`
does, the run log names the keys that were overridden, and a file that changes nothing says so.
Up to dotnet-v26.29.0 the `-c` was dropped without a word whenever a provenance was given.

**Implementation**: `Core/Pipeline/Provenance.cs` -> `Write()` / `LoadConfig()`; the overrides go
through `PrismConfig.ApplyOverrides` / `Overlay`, which binds each key with `Parse` so an override
means what the same YAML means alone. The QC report reads
the same file for its "Analysis Information" block, so a report always names the version, date, host
and inputs of the run that produced the numbers.

Additional utility commands:

```bash
# Count acquired ions and the fraction assigned to a peptide, from the instrument files
prism ion-accounting -d output_dir/ -r raw_dir/ --product-tolerance "10 ppm" \
    --precursor-tolerance "10 ppm" [--max 3] [--lanes N]

# How many files to read at once is a property of YOUR STORAGE, not of PRISM. Measure it:
prism ion-accounting -d output_dir/ -r raw_dir/ --probe-lanes

# Read the acquisition's DIA isolation windows from a data file and record them beside the outputs
prism isolation-scheme -d output_dir/ -r raw_dir/ [--force]

# Publish the QC and quant reports as Panorama wiki pages, and upload the outputs beside the raw files
prism publish -d output_dir/ --qc-wiki /MacCoss/maccoss/Project --quant-wiki /MacCoss/maccoss/Project \
    --beside-raw /MacCoss/maccoss/Project/@files/RawFiles [--links-wiki FOLDER] [--dry-run]

# Merge multiple Skyline reports into unified parquet
prism merge report1.csv report2.csv -o data.parquet -m metadata.tsv

# Regenerate QC report from existing output (without reprocessing)
prism qc -d output_dir/

# Compare control-sample CVs between two runs
prism compare -1 run1/ -2 run2/ -o comparison.html

# Generate annotated configuration template
prism config-template -o config.yaml

# Minimal config template (common options only)
prism config-template --minimal -o config.yaml
```

## Contributing a Pull Request

This applies to everyone, including the maintainer, and including changes written with an agent.
Most of it is checkable before you open the PR; do that rather than discovering it in review.

### The three gates

A PR is not ready until all three hold. They are not style preferences, and none of them is waived
because a change is small or because an agent is confident about it.

1. **CI is green.** `dotnet-ci.yml`, every job. A PR from a fork does not run CI until a maintainer
   approves it (`gh api -X POST repos/maccoss/skyline-prism/actions/runs/<id>/approve`) - an
   unapproved run shows as `action_required` with a 0s duration, which is not a pass.
   The workflow is limited by path, so some PRs get no checks. That is a pass only when the PR's
   file list shows nothing but documentation. If anything else that affects a build or a release gets
   no checks, run the ship gate, `dotnet/build/package-and-verify.ps1`, on the branch and put the
   result in the PR. `dotnet-release.yml` runs only on a tag, which the ship gate does not test, so
   say in the PR how you checked a change to it.
2. **You ran `/code-review xhigh` on your branch before opening the PR, and its findings are
   addressed or answered.** A draft PR counts as opened. Name the level: without one, the command
   reuses whichever level was typed last. Run it again before merging if the PR has gained commits
   since the last review, other than ones that only fix what that review found.
   For Dependabot, or a contributor who cannot run the command, the maintainer runs
   `/code-review xhigh <PR number>` before merging, from an up-to-date `main` and not from the PR's
   branch: a branch can change the `.claude/` settings and the `CLAUDE.md` that the review loads.
   The files on disk are then `main`'s, so first run `git fetch origin pull/<PR number>/head` and tell
   the review to read the PR's files with `git show FETCH_HEAD:<path>`.
   "Addressed" means fixed or explicitly rejected with a reason in the PR or the commit message - a
   finding that is simply not mentioned reads as one nobody looked at. Reviews are wrong sometimes:
   verify before acting, and say so when you reject one.
3. **A new algorithm is pinned to a golden, and the golden names its source.** See below - this is
   the gate that exists because this is a measurement tool.

### New algorithms must be pinned to a golden

**Any change that computes a quantity a user will read - a statistic, a normalization, a rollup, a
correction, a score - ships with a committed golden, or it does not ship.** A test that asserts your
implementation agrees with itself proves only that it is deterministic.

The golden goes in `dotnet/tests/fixtures/`, generated by a **checked-in generator** that imports
nothing from PRISM, and it must record **where its numbers came from** in a `reference` field that
names the actual library and call:

```json
{
  "reference": "scipy.stats.ttest_ind(equal_var=False) and inmoose.limma.squeezeVar",
  "note": "what the cases cover and any convention that had to be chosen",
  "cases": [ ... ]
}
```

`dotnet/tests/fixtures/differential/generate.py` is the pattern to copy. Its header pins exact
library versions (PEP 723), it writes floats as **strings** in shortest round-trip form so the
fixture does not depend on a JSON parser's float handling, and each generator function documents any
place the reference offers a choice (scipy's two rank tests disagree with each other about the
continuity correction, and PRISM follows each one's own convention - which is written down, because
copying one to the other silently shifted every signed-rank p-value by 10-20%).

Choosing the source, in order of preference:

1. **A published reference implementation of the same method** - scipy, statsmodels, numpy, inmoose
   (limma), R via a recorded transcript. This is the strongest evidence and is what "pinned"
   normally means.
2. **The lab's `proteomics-toolkit`, when it is the definition of the estimator** - as for the
   intensity-trend prior, where the toolkit *is* what PRISM is trying to match. Say so in the
   `reference` field, because this is deliberately an exception to "the generator imports nothing
   from PRISM's world": the golden then shares an author with the thing under test, and a reader
   must not mistake it for an independent check.
3. **A first-principles construction with the algebra written out** - acceptable only where no
   implementation exists (the Firth-penalized LRT is referenced this way, by maximizing the same
   penalized likelihood with a derivative-free optimizer: a different algorithm reaching the same
   fixed point).

Also required with the golden:

- **A stated tolerance, and why it is that number.** Closed-form arithmetic agrees to ~1e-13;
  anything behind an iterative solve agrees to that solver's tolerance and no better. A uniform
  `1e-6` everywhere tells a reader nothing and hides the one quantity that should have been exact.
- **A note on where PRISM and the reference deliberately differ**, if they do, with the reason.
- **Regenerating a golden to make a test pass is a red flag, not a fix.** A digest or golden failure
  is the gate working. Find out which quantity moved and why before even considering regeneration,
  and never regenerate the whole fixture directory to settle one case - library drift will silently
  rewrite the others (running the full differential generator here rewrote 7 of 10 pre-existing
  goldens purely from a numpy/scipy version difference).

### Before you open it

1. **`dotnet test` is green**, run from `dotnet/`. On Linux or macOS that is
   `dotnet test SkylinePrism.CrossPlatform.slnf`; say so in the PR, because the Windows-only tests
   (`SkylinePrism.Tests.Windows`, covering `SkylinePrism.Skyline` and `SkylinePrism.App`) did not
   run and CI is the first thing that will execute them.
2. **`dotnet build` is warning-free.** Do not silence a warning you can fix. If you touched
   anything under `dotnet/src/SkylinePrism.Pwiz/`, build it **explicitly** - the ordinary solution
   build skips it, so a warning there can reach a packaged zip unnoticed (see the caution under
   "Code Style").
3. **New behavior has a test; a bug fix starts with a failing one.** Coverage on the code you added
   should be in the same range as the area around it - roughly 85-90% of lines for `Core`. A
   reviewer will measure it, so measure it first:
   ```bash
   dotnet test tests/SkylinePrism.Tests/SkylinePrism.Tests.csproj \
     /p:CollectCoverage=true /p:Include="[SkylinePrism.Core]SkylinePrism.Core.YourArea*"
   ```
4. **Every config surface moved together.** Adding, renaming or removing a key means all six places
   in "CRITICAL: Configuration is a contract" - and `StageDependencies.ByStage` is a **correctness**
   surface, not documentation: a key missing from it makes a re-run silently reuse output computed
   with the old value.
5. **A release-note entry is in `release-notes/RELEASE_NOTES_dotnet-next.md`**, under the right
   heading, in past tense, leading with user impact. That file is published verbatim as the GitHub
   Release body.
6. **`docs/` and `README.md` match the code.** A stale doc comment is a defect here, not a nit -
   most of this repository's hard-won knowledge lives in prose, and prose that contradicts the code
   beneath it is worse than none.
7. **No leftovers.** No absolute paths, no machine names, no personal data directories, no
   commented-out debugging, no `TEMP:` commit surviving into the branch tip. Search your own diff
   for your username before pushing.
8. **No emojis**, anywhere - code, comments, output, docs, commit messages. Plain ASCII status
   words (`[WORKING]`, `PASSED`, `WARNING`). Unicode arrows in flow diagrams are fine.

### If your change computes a number

The golden is covered above and is a gate. The rest of what a measurement change owes a reader:

- **Say which scale you are on.** Every matrix-taking public method states LOG2 or LINEAR in its
  XML doc. CVs are always computed on LINEAR values; output parquet is always LINEAR.
- **Do not add a second implementation of something the repository already computes.** If the
  existing one cannot do what you need, extend it - the PCA used by the QC report and by the
  differential pane is one `Core/Numerics/Pca.cs` with options for exactly this reason, after
  briefly being two.
- **If the lab's `proteomics-toolkit` also implements it, check against that too** and write down
  where the two agree and where they do not. Two lab tools quietly disagreeing under the same
  method name is worse than either being wrong on its own. See `docs/differential-analysis.md`.

### Scope and shape

- **One change per PR.** A new feature and a refactor of the code around it are two PRs; the
  refactor hides the feature and the feature makes the refactor unreviewable.
- **Do not reopen a "Design Decisions to Preserve" item in passing.** Those are decided, with the
  measurement that decided them recorded. Propose it as its own PR with new evidence.
- **A performance claim needs a measurement, and the measurement needs a method.** Prefer ratios to
  absolute rates, compare against the previous release's binary built from its tag, and assert the
  two arms did the same work. `dotnet/bench/Stage2Bench` does all of that; read
  `dotnet/STAGE2_THROUGHPUT.md` before proposing anything that touches Stage 2 concurrency.

### Review and merge

- Gates 1 and 2 above - green CI, `/code-review xhigh` run and answered, and run again if gate 2
  calls for it - are checked here, not assumed.
- **Squash-merge, always**, and name the commit you checked:
  `gh pr merge <PR number> --squash --delete-branch --match-head-commit <sha>`. Use the full
  SHA of the newest commit you checked: the one CI passed on (or, with no CI, the last one you read),
  once you have confirmed that every commit after the reviewed one only fixes its findings. Without
  it the command merges whatever is newest, including a commit nobody checked; with it, the merge is
  refused if the PR has moved.
- Write the squash message deliberately - it is the permanent record, and the default concatenation
  of branch commits is not a description of the change.

### Working on PRISM with an agent

The gates above do not change when an agent writes the code. What changes is which mistakes are
likely, so this is what to watch for. Every example below actually happened in this repository.

**A plausible number is the failure mode.** An agent will produce code that runs, returns finite
values of the right magnitude, and is wrong. The removed MS2 signal accounting divided a sum of peak
areas by a summed total ion current and reported a "coverage percentage" that was a ratio carrying
units of time - it looked entirely reasonable, and the hazard was documented on its own enum at the
time. Nothing in the output said otherwise. **The golden is the only thing that catches this class
of error**, which is why it is a gate rather than a recommendation.

**Ask where a number came from, not whether it is right.** "Does this look correct?" invites
agreement. "Which reference produced this expected value, and what does its `reference` field say?"
does not. If the answer is "it matches our implementation", there is no golden.

**Measure rather than accept a performance claim.** Absolute throughput figures from this repo have
been wrong more than once because other software was running - an identical configuration measured
2.07 and 3.70 minutes hours apart, and the first explanation reached for was page-cache warmth
rather than the process list. Prefer ratios, compare against the previous release's binary built
from its tag in a `git worktree`, and **assert both arms did the same work**: one arm here once
looked 3.12x faster because it accumulated an index instead of the values, and rows and peptides
matched so the correctness check passed it. `dotnet/bench/Stage2Bench` does all of this.

**A GUI change is unverified until the app has been launched.** `SkylinePrism.App` is Windows-only,
so an agent on Linux cannot build it at all, and even on Windows a compiling XAML change is not a
working one. A `SelectionChanged` handler on a combo preselected in XAML crashed the tool on startup
here and passed every test. Launch it, drive the pane, and read the status line. If an agent says a
WPF change is verified, ask what it saw on screen.

**Findings from a review agent are claims, not facts.** They are usually right and occasionally
confidently wrong. Verify before acting - one review here asserted that removed methodology caveats
survived nowhere in the docs, when they were in `docs/skyline-tool.md`. Rejecting a finding is fine;
rejecting it silently is not, because the next reader cannot tell it was considered.

**Watch for the standard being quietly lowered.** The shapes to refuse:

- regenerating a golden so a test passes, rather than explaining which quantity moved;
- widening a tolerance to accommodate a change, rather than justifying the new number;
- `try`/`catch` that swallows the failure a test was about to find;
- clamping a value that is impossible, which turns a visible defect into a plausible reading
  (`IonAccountingRow.Exceeded` exists so a fraction over 1 is refused rather than clamped);
- adding a second implementation of something the repo already computes, because extending the
  existing one looked harder.

**Say what is not done.** A change that works for the case in front of it and silently degrades on
another is worse than one that refuses. PRISM's habit is to name what it could not honor in the
status line and in the result's messages - an unhonored covariate, a prior that could not be fitted,
subjects dropped from a paired design. Follow it: an agent that reports "done" without listing what
it skipped has made the next person's job harder, not easier.

**Keep this file honest.** `CLAUDE.md` is long because nearly every caution in it is the residue of
a specific mistake, and its value is that each one is still true. If you find a passage that
contradicts the code, fix the passage in the same PR - a stale doc comment is a defect here, not a
nit, since most of this repository's hard-won knowledge lives in prose.

### What a reviewer will check that a machine cannot

- Does the code read like the code around it - same naming, same comment density, same idiom?
- Is each comment saying *why*, especially where the obvious approach was tried and rejected?
- Does anything user-facing fail in a way that tells the user what to do next?
- Is a GUI change reachable from the CLI? Anything a headless or Linux user needs must be; the
  GUI's "Show Command Line" exists to keep that honest.

## Common Tasks

### Adding a New Feature

1. Read SPECIFICATION.md to understand the design
2. Implement it in the appropriate `SkylinePrism.Core` area
3. Add tests under `dotnet/tests/`
4. Run `dotnet test` to verify
5. Update README.md / `docs/` if user-facing, and add a release-note entry to
   `release-notes/RELEASE_NOTES_dotnet-next.md`
6. If configurable: update every config surface and confirm the generated YAML has the key - see
   "CRITICAL: Configuration is a contract" above (`PrismConfig.cs` + `ConfigTemplate.cs` +
   `ConfigWriter.cs` + `docs/parameters.md`). Run `prism config-template` and verify the key appears;
   remove it everywhere when removing a feature.
7. Commit with a descriptive message

### Fixing a Bug

1. Write a failing test that reproduces the bug
2. Fix the bug
3. Verify the test passes
4. Run full test suite
5. Commit with reference to the issue if applicable

## Important Notes

- **Skyline** is an external tool (https://skyline.ms) - we process its exports, we don't modify Skyline itself
- **Sample types**: `experimental`, `qc`, `reference` - these have specific meanings in the normalization workflow
- **Column naming**: input column names are auto-detected per document and matched ignoring case, spaces and underscores - see `Core/IO/SkylineColumns.cs` (the `data:` config section overrides it)
- **Log scale**: Most operations work on log2-transformed abundances
- **Rollup defaults**: `sum` for transition→peptide, Tukey median polish for peptide→protein
- **Two-arm pipeline**: Batch correction happens at the reporting level (peptide or protein), not before rollup

## FASTA-Based Protein Parsimony

`Core/Parsimony/FastaParser.cs` provides FASTA parsing for protein parsimony:

**Key members:**
- `Parse()`: UniProt/NCBI format FASTA
- `StripModifications()`: remove modifications from peptide sequences before matching
- `BuildMap()`: peptide→protein mapping via **enzyme-aware** substring search
- `CleavageBoundaries()`: the enzyme terminus check behind it
- `Digest()`: in-silico digestion, used for the iBAQ denominator

**Configuration** (`parsimony:` in the YAML - see `docs/parameters.md`):
```yaml
parsimony:
  fasta_path: /path/to/search.fasta
  enzyme: trypsin             # trypsin | trypsin/p | lys-c | ...
  enzyme_specificity: full    # full | semi | none
  shared_peptide_handling: all_groups
```

**Enzyme-aware membership (important):** substring containment is *necessary but not sufficient* for a
peptide to originate from a protein. The map attaches a peptide to a protein only when it occurs there
with termini consistent with the digestion enzyme (`parsimony.enzyme` / `parsimony.enzyme_specificity`,
default `trypsin` / `full`, with initiator-methionine excision handled). This removes "phantom"
assignments to homologs that share the subsequence but not the flanking cleavage site — e.g.
`AKEGVVAAAEK` is a substring of beta-synuclein (SNCB) but is preceded there by `M`, not `K/R`, so
trypsin cannot liberate it; it is proteotypic to alpha-synuclein (SNCA). Set `enzyme_specificity: none`
to restore the legacy pure-substring behavior. The check only applies on the FASTA path; the Skyline
Protein Accession column is already enzyme-aware.

**Note:** iBAQ's in-silico digestion (below) and the parsimony terminus check share the same enzyme
rules but are separate code paths.

## iBAQ Support

iBAQ (Intensity-Based Absolute Quantification) is now integrated. It normalizes protein abundances
by the number of theoretical peptides, enabling cross-protein abundance comparison.

**Implementation:** `FastaParser.Digest()` counts the theoretical peptides per protein; the counts
become the iBAQ denominator in `ProteinRollup`.

**Configuration:**
```yaml
protein_rollup:
  method: "ibaq"
  ibaq:
    fasta_path: "/path/to/database.fasta"
    enzyme: "trypsin"
    missed_cleavages: 0
```

---

## Interacting with Skyline (C# external tool)

The C# Skyline external tool (`dotnet/src/SkylinePrism.App`) exports the reports the pipeline consumes
and reads document settings — from a **running** Skyline over JSON-RPC, or from a **closed** `.sky` via
`SkylineCmd`. The authoritative how-to is the
field guide in **[uw-maccosslab/claude-plugin-skyline-external-tool](https://github.com/uw-maccosslab/claude-plugin-skyline-external-tool)**
(`plugin/skills/skyline-external-tool/references/skyline-external-tools.md`, also loaded by the
`skyline-external-tool` skill) — read it before extending the tool's Skyline integration. Key points (mirrored in the code under `dotnet/src/SkylinePrism.Skyline/`):

- **Transport:** JSON-RPC 2.0 over a **named pipe**. Skyline passes the pipe name as `args[0]`
  (`$(SkylineConnection)`); transform it with `JsonToolConstants.GetJsonPipeName`. **Connect per call**
  — open a fresh `NamedPipeClientStream` (message mode) for each request and close it; never hold the
  pipe open (idle reuse throws deserialization errors). `SkylineSession` implements this; the driver
  talks to it through the small `ISkylineClient` interface so tests can use a fake (no live Skyline).
- **A Skyline release has no JSON-RPC interface (only Skyline-daily does, so far) but still launches
  the tool and passes it `args[0]`.** It listens only on the legacy pipe, and a connect to a missing
  pipe times out exactly like one to a busy pipe. `JsonRpcAvailability.Probe` tells them apart from the
  pipe list, and `SkylineHost.Launching` reads the parent process for the message (the legacy protocol
  is BinaryFormatter, gone from .NET 9+, so it cannot be asked its version). Gate on the pipe, never on
  a version number, so a future release that has the interface just works.
- **Report export:** prefer exporting whole reports to **parquet** (typed, ~20× faster than paginating),
  falling back to invariant-culture CSV. `SkylineReportDriver.Export` does this and also reads the
  built-in "Replicates" document grid for metadata.
- **Reading document settings** (e.g. the digestion **enzyme**): use the settings-list RPCs —
  `GetSettingsListSelectedItems("Enzymes")` for the active enzyme name, then
  `GetSettingsListItem("Enzymes", name)` for its XML. An enzyme element looks like
  `<enzyme name="Trypsin" cut="KR" no_cut="P" sense="C" />` (`cut` = cleavage residues, `no_cut` =
  blocking residues, `sense` = `C` cleave-after / `N` cleave-before). `SkylineDigestion` parses that XML
  and maps it to a PRISM `parsimony.enzyme` name; `SkylineReportDriver.GetDigestionEnzyme()` wires it up.
  The same `GetSettingsListSelectedItems`/`GetSettingsListItem` pattern reads the active spectral library.
- **General rule (per Nick Shulman):** anything `SkylineCmd` can do is reachable via
  `RunCommand([...flags...])` against the live document — but SkylineCmd aborts the whole batch on the
  first bad flag, so send flags one per `RunCommand` (except fields Skyline mutually validates).

> [!CAUTION]
> **Annotation columns in a generated `.skyr` MUST be quoted:** `<column name="&quot;annotation_Plate&quot;" />`,
> never the bare `annotation_Plate`. Skyline parses `column/@name` as a databinding PropertyPath, whose
> bare-identifier syntax rejects `_` — and the `annotation_` prefix contains one. Unquoted, the export
> aborts with `Error parsing annotation_Plate at location 10: Invalid character _` and **no report is
> written**, so the annotation silently never reaches the metadata. Quoted, the exported column is headed
> with the plain annotation name (`Plate`). Both engines build the view through
> `ReplicatesReportBuilder`, which applies the quoting — go through it rather than hand-rolling XML.

> [!NOTE]
> **One transition report definition ships**, `Reports/Skyline-PRISM.skyr` (view `PRISM`), named by
> `PrismReport.Name`/`FileName` so the file, the view and the report Skyline is asked to export cannot
> disagree. There used to be a second, `PRISM-Ions` - the same columns plus
> `Results!*.Value.TransitionIonMetrics.LcPeakTransitionIonCount` - and it is gone with
> `qc_report.ms2_signal`. **Do not add that column back.** Skyline computes it by reading every
> transition's chromatogram points inside the peak, measured at 29x slower per row on a 46M-row
> document (about 4 hours against 9.5 minutes), and per-transition counts still cannot be summed to
> get an assigned total, because co-isolated peptides sharing a fragment extract the same detector
> counts. `prism ion-accounting` measures the same quantity from the instrument files in single-digit
> minutes per file and merges claims before counting.

> [!NOTE]
> **Skyline's `Quantitative` flag is honored at the merge, once** (`NonQuantitativeTransitions`), never
> in an individual reader: `merged_data/` holds no switched-off transition, so nothing that reads it can
> forget the rule. A transition switched off in ANY document is dropped from EVERY document - dropping
> only the flagged rows would have the rollup impute it on one plate and measure it on the next.

### Inputs: multiple documents, open or closed (`PrismInput`)

The tool takes a LIST of inputs — one per batch/plate — merged into a single cohort. `PrismInput.Prepare`
resolves each to a report + metadata file:

- **Running Skyline** (`SkylineSession`): the launching instance, or any other found by
  `SkylineSession.DiscoverRunning` (which reads `~/.skyline-mcp/connection-*.json` — Skyline only appears
  there while its JSON-RPC server runs, so treat that list as a convenience, not an inventory).
- **Closed `.sky`** (`HeadlessSkylineExporter` over `ISkylineCommandRunner`): the document is loaded once
  per report (`--report-name` takes one), always with `--in` and **never** `--save`. Two runners:
  - `SkylineAppRunner` (**preferred**) drives the installed Skyline headlessly — the SkylineRunner
    protocol, reimplemented so it finds Skyline *or* Skyline-daily. It runs the real `Skyline.exe`, so
    `Skyline.exe.config` applies and **parquet export works**. ⚠️ No exit code: failure is only visible as
    an `Error:` prefix in the piped output (`SkylineAppRunner.IsErrorLine`).
  - `SkylineCmdRunner` (fallback) uses `SkylineCmd.exe` via `SkylineCmdLocator` (ClickOnce **application**
    folder — the one with `Skyline*.exe` beside it; the sibling `…exe_…` copies fail with "Unable to find
    Skyline.exe" — newest first, overridable with `PRISM_SKYLINECMD`). It reports
    `SupportsParquet = false`: `SkylineCmd.exe.config` lacks the Parquet.Net assembly bindings, so a
    `.parquet` request dies with "Could not load file or assembly 'Parquet'".

  Format follows the output **extension** (`--report-format` only accepts `csv|tsv`), and the result is
  verified with `ParquetMagic` rather than trusted.
- **Pre-exported report**: used in place; no Skyline at all. This is what makes the window usable as a
  **standalone PRISM GUI** — `MainWindow` must never require a non-null `_session` to run.
- **Shared archives** (`.sky.zip`, how documents download from PanoramaWeb) are handled by
  `SharedDocumentArchive`. **Skyline's command line cannot open one** - `--in` XML-parses the path and
  its pre-flight check passes a `.sky.zip` on the extension alone, so the error is a generic "does not
  appear to be a Skyline document" (verified against SkylineCmd). Only the GUI extracts, so a LIVE
  document is unaffected. `PrismInput.ResolveDocumentForExport` extracts a closed archive once
  (`prism-extracted/<stem>/` beside it, or `PRISM_EXTRACT_DIR`) and reuses it on the archive's
  size+timestamp; header reads go through the archive's `.sky` entry with nothing extracted. Sizes are
  the reason for the caching: a measured plate is 13.7 GB compressed, 17.4 GB extracted, 12.0 GB of
  that the `.skyd`. Use `SharedDocumentArchive.StemOf`, never `Path.GetFileNameWithoutExtension`, or
  the batch label keeps a trailing `.sky`.
- **Closed-document metadata** comes from `SkyDocumentInfo`, which stream-parses the `.sky` header
  (stopping at `</settings_summary>`, so a 2 GB document reads in ~1 s) for the replicate-targeted
  `<annotation targets="…replicate…">` names, the `<enzyme>` element, and the replicate list. Read-only.

**Batch labels are file stems.** Each input's label is the exported report's file name, because
`DuckDbMerge` derives `Batch` / `Source Document` from the stem and builds sample IDs as
`<replicate>__@__<batch>`. Labels must therefore be unique and file-name safe
(`PrismInput.EnsureUniqueLabels`). Metadata files are passed to the pipeline **positionally**, 1:1 with
the inputs, so `ReplicateMetadata` can key rows by source document — see the caution below.

> [!CAUTION]
> **Replicate names collide across documents.** Reference and QC injections are normally named
> identically in every plate's document. `ReplicateMetadata` therefore stores each file's rows under the
> document-qualified key `<replicate>__@__<document>` in addition to the bare name, and
> `TypeFor`/`BatchFor`/`HasBatchFor` prefer the qualified entry. Keyed by bare name alone the last file
> silently wins — collapsing two batches into one label (so ComBat is skipped without a word) and giving
> every plate the last document's sample types. Do not "simplify" these lookups back to the bare map.

**Why PRISM reads the enzyme from the document:** PRISM's FASTA-based parsimony is enzyme-aware (see
"FASTA-Based Protein Parsimony"). The **CLI** takes the enzyme from `parsimony.enzyme` (default
`trypsin`), but the **external tool** overrides it from the document's digestion settings so the
membership check matches the search that produced the data. If the document enzyme has no PRISM
equivalent (or can't be read), the tool keeps the config default.

---

## Current Implementation Status

This section tracks what's currently working, what needs attention, and what's not yet implemented.

### [ISSUE] Known Issues / Needs Attention

**Reference-anchored ComBat degrades held-out QC on a real cohort - unexplained.** That cohort's biology
was balanced across batches, so it was not a case the anchored form is for (batches not well balanced and
blocked, or results relative to a common reference); how it does there has not been measured.

Measured on AD-Clean-SMTG (4 batches; 62 experimental, 5 `TRPR` reference, 5 `HADT` held-out QC,
biology balanced across batches):

| ComBat mode | peptide-level QC CV | protein-level QC CV |
|---|---|---|
| standard | 23.9% -> **19.8%** (helps) | see the two-arm note below |
| reference-anchored (`TRPR`) | 20.3% -> **25.7%** (worse, auto-reverted) | 16.2% -> **18.3%** (worse, auto-reverted) |

So on this cohort the anchored estimator is worse than the unanchored one, at both levels, and
`auto_revert` backed it out both times. The leading hypothesis is that **one reference injection per
batch is too thin an anchor**: with n=1 the scale term is not estimable at all (the run reports
`UnestimableScales`), and the location term is pinned to a single injection's idiosyncrasies rather
than to the batch. That is a hypothesis, not a diagnosis - it has not been confirmed, and the
alternative (a defect in the anchored estimator) has not been ruled out. `RefAnchoredCrossEngineTests`
pins the current implementation against the goldens the Python engine produced across five
scenarios, so if it is a defect it predates the port.

To investigate: whether the degradation tracks the reference count per batch (compare against a cohort
with >= 2 references per batch), and whether `no_reference_batch` policy or the location-only path
behaves differently. Until then, use standard ComBat for balanced batches, and set
`auto_revert: true` with the anchored form - it is what caught both reversions above.

**`auto_revert` is implemented and works** (`BatchCorrectionEvaluator`, `batch_correction.auto_revert`,
default `false`). It reverts when the control CV worsens by >10%, and separately logs a NOTE when
the reference improved far more than the independent control. That asymmetry is an observation only -
it reverts nothing and fails nothing (reference and QC are different materials at different injection
amounts, so their CVs need not improve together). It caught both reversions above.

### [TODO] Not Yet Implemented

- **Remove the deprecated intensity-trend prior** after a release or two. It was the default up to
  dotnet-v26.28.0 and is kept only so earlier results reproduce. Removing it also removes
  `--prior-from-controls` / `--prior-from-groups`, the pane's "from controls" box and
  `ControlSampleTypes.PriorGroups`' role in the differential. Do **not** reopen "a more general source
  for the prior's shape" (the toolkit's free-text `variance_prior_group_column`): the measurements in
  `docs/differential-analysis.md` ("Why limma-trend replaced the intensity trend") show the source
  itself is the problem - no set of OTHER samples has the residuals' mix of technical and biological
  variance.
- Per-batch RT models with cross-validation
- Quality-weighted protein rollup
- directLFQ (see below)

## Not Yet Implemented

### directLFQ

directLFQ is a protein quantification algorithm that offers linear O(n) runtime scaling, making it suitable for very large cohorts (100s-1000s of samples). It is fundamentally different from maxLFQ - not just an optimization.

**Why it's different from maxLFQ:**
- maxLFQ uses pairwise median log-ratios between samples (O(n²) complexity)
- directLFQ uses an "intensity trace" approach with anchor alignment (O(n) complexity)

**Citation:** Ammar C, Schessner JP, Willems S, Michaelis AC, Mann M. "Accurate label-free quantification by directLFQ to compare unlimited numbers of proteomes." Molecular & Cellular Proteomics. 2023;22(7):100581. doi:10.1016/j.mcpro.2023.100581

**GitHub:** https://github.com/MannLabs/directlfq

**Status:** Not implemented in PRISM. For very large cohorts, users should use the directLFQ package directly. May be added in a future version.

## Design Decisions to Preserve

1. **RT correction from reference only**: Never learn RT effects from experimental samples
2. **Batch correction at reporting level**: each arm is corrected once, at the level it reports, and
   the protein arm branches from the normalized (pre-ComBat) peptide matrix. `peptides_log2_internal.parquet`
   is therefore post-normalization and pre-ComBat - which is what `docs/output_files.md` always said it
   was. What the two flags mean:

   | `peptide_level` | `protein_level` | `corrected_peptides` | `corrected_proteins` |
   |---|---|---|---|
   | on | on (default) | corrected once | corrected once |
   | on | **off** | corrected once | **not batch-corrected at all** |
   | off | on | not corrected | corrected once |
   | off | off | not corrected | not corrected |

   > [!CAUTION]
   > The `on / off` row changed meaning in dotnet-v26.15.0 and does so **silently** - there is
   > deliberately no warning. Before, `protein_level: false` still gave batch-corrected proteins,
   > because the protein arm inherited the peptide correction through its inputs. Now it gives
   > proteins with no batch correction whatsoever. That is the setting someone would reach for to
   > avoid double correction by hand, so it is the one most likely to be misread. Leaving it silent
   > was a deliberate call (small, mostly in-lab user base); do not "fix" it by reintroducing the
   > coupling, which is the thing being removed.
3. **Median polish is the PROTEIN rollup default**: peptide→protein uses it; transition→peptide
   defaults to `sum`. Quality-weighted is an alternative to median polish, not the primary method.
4. **All charge states as transitions**: Don't separate precursor→peptide rollup; treat all transitions equally
5. **Cross-platform CLI, Windows-only GUI** (decided, not an interim state): the `prism` CLI ships for
   Windows/Linux/macOS and `SkylinePrism.Core` stays platform-neutral, while the GUI stays **WPF on
   Windows**. A cross-platform GUI (Avalonia et al.) was considered and declined - Skyline itself is
   Windows-only, so the attached mode could never be portable, and the standalone case is served by the
   CLI. Consequences to respect:
   - Do **not** port `SkylinePrism.App` to another UI framework, and do not add a `net10.0` target to it.
   - GUI-only helpers may sit in `SkylinePrism.App` and depend on the Windows-only
     `SkylinePrism.Skyline` (e.g. `PrismInput`, `StandaloneShortcut`); they do **not** need to move to
     Core "for portability".
   - Anything a headless/Linux user needs must be reachable from the CLI. The GUI's "Show Command Line"
     exists to keep that honest - it emits the exact `prism run` invocation for the current settings.
   - The one thing still worth extracting from `MainWindow` is a view-model for **testability**
     (it is ~1000 lines of code-behind at 0% coverage), not for portability.
6. **C# Stage 1 partitions, and does NOT sort** (measured, not stylistic). `merged_data/` is a
   hive-partitioned parquet directory (`_pep_bucket=N/`), hashed on the peptide column and unsorted
   (the retired Python engine wrote one sorted file instead, because its rollup consumed the file
   positionally). Every row of a peptide is in exactly one partition, which is what lets the rollup sort and stream one partition
   at a time instead of ordering the whole cohort - the only operator whose cost grew with the number
   of documents merged. See `MergedDataset` for the sizing trade (it was measured in both directions,
   and the intuitive answer was wrong) and `docs/output_files.md` for the layout. Row CONTENT remains
   the cross-engine parity contract; row ORDER and file layout explicitly are not.

   > [!CAUTION]
   > **Read `merged_data/` only through `MergedDataset.Open`, never by globbing it yourself.** A glob
   > cannot tell a stray partition from a real one, and stray partitions happen: an output folder
   > copied over an older copy of itself by a copy that never deletes keeps any partition the newer
   > merge did not write. A real cohort folder held three where its merge wrote two: 9.9 million rows
   > of 10,494 peptides, duplicated, in front of every reader of the glob. `Open` checks the directory
   > against the `_manifest.json` every merge writes (or, for an older merge, the row count in
   > `merged_data.cache.json`) and refuses one that does not match.
7. **The default moderated-t prior is chosen by level, exactly as `proteomics-toolkit` chooses it**
   (measured). On the protein matrix, which carries `n_peptides`, it is
   `limma-trend-intensity-n-peptides`; on the peptide matrix, `limma-trend`. Both fit their curves to
   the residuals the test uses. The lab's intensity trend took its shape from the QC/reference pools,
   and was calibrated on average but tilted by intensity - optimistic for bright features,
   conservative for dim - because the pools carry technical variance only. Its design-group variant
   tilts the other way in paired designs. At protein level limma-trend alone tilts by peptide count
   (a protein's measurement noise averages down over its peptides; its biology does not), and DEqMS
   tilts by intensity; the two-covariate prior is flat both ways. `docs/differential-analysis.md`
   ("Why limma-trend replaced the intensity trend", "At protein level: intensity and peptide count")
   has the real and simulated nulls. **Check a prior's calibration BY INTENSITY and, at protein level,
   BY PEPTIDE COUNT - not overall**: the overall rate was 5% the whole time, and every earlier
   calibration check measured only that.

   The two tools share the prior names (`DifferentialTokens.Prior` gives the toolkit's `MODERATIONS`,
   less its deprecated, toolkit-only `intensity-peptide-trend`) and one golden, `limma_trend_intensity_n_peptides.json`, written byte for byte the same by twin R
   generators in the two repositories. Change a case in both or in neither. The count priors refuse
   anything that is not protein level (`ProteinLevelCounts`) rather than fall back; only the DEFAULT,
   with too few proteins to fit peptide count, uses limma-trend - and says so.

> [!CAUTION]
> **DuckDB.NET has three defaults that will silently cost you memory or correctness.** All three were
> hit for real; each is documented at its call site, and `DuckDbTuning` exists to centralize the fixes.
>
> - **`DuckDBCommand.UseStreamingMode` defaults to `false`.** A non-streaming `ExecuteReader` runs the
>   query to completion and materializes *every* row client-side before the first `Read()` returns -
>   outside the buffer pool, so neither `memory_limit` nor `temp_directory` applies. This made the
>   "streaming" rollup reader hold an entire 186M-row cohort in memory. Any query whose result set
>   scales with the data must set it.
> - **A connection with no `memory_limit`/`temp_directory` takes 80% of RAM and cannot spill.** Set
>   both, always together: a bounded pool with nowhere to spill fails outright instead of spilling.
> - **Never read from DuckDB on more than one thread.** Open every connection with `DuckDbGate.Open()`,
>   or `DuckDbTuning.Open` for a bounded one, tests included: they let one reader through at a time across
>   the whole process (two panes of the tool, or a pane and a run, used to be able to read together). It
>   blocks, so never call it on the UI thread; dispose the connection on every path, or every later read
>   waits for good; and a task started inside a read shares that read's turn, so do not open a connection
>   in one. `DuckDbGate.Hold()` keeps the turn while files are replaced, and `DuckDbGate.Waiting` makes the
>   waits inside it cancellable. Concurrent streaming readers corrupt memory -
>   an `AccessViolationException` or a bare segfault, not an exception you can catch. This was tested
>   to destruction and fails in every configuration: a connection per partition; every connection
>   opened up front with none closed mid-stage and a keepalive pinning the instance refcount;
>   genuinely isolated **file-backed** databases; and on DuckDB.NET **1.5.5** as well as 1.5.3. The
>   first failure looked like `Connection.ConnectionManager` (a static cache of *refcounted* database
>   instances keyed by connection string, so every `"Data Source=:memory:"` in the process is the same
>   database) tearing an instance down under a live reader - but the later configurations rule that
>   out, because they fail with no teardown possible and no shared instance at all. Parallel partition
>   readers were built, crashed, and were reverted; see `TransitionRollup.RunParallel`.
> - **A long read can die of memory pressure that arrived AFTER it started, and the symptom is a
>   native access violation, not an exception.** `AutoMemoryBudgetMb()` bounds the pool against FREE
>   RAM, which is right - but it is evaluated ONCE, when the connection opens. A run that starts on an
>   idle machine takes a large budget and keeps it; if free memory later collapses, the native pool
>   cannot get what it was promised and DuckDB.NET faults inside
>   `DuckDBStreamFetchChunk`/`InitChunkData` with `0xC0000005`. Nothing managed sees it - no
>   `OutOfMemoryException`, no catch block, just `Fatal error.` and exit 139.
>
>   Observed on 2026-09-11: two independent `prism ion-accounting` processes, on different shares,
>   built from different commits, died three minutes apart with identical stacks - 13 and 16 minutes
>   into a 6.5 GB Skyline document being opened alongside them. One of them had run nine hours and 71
>   replicates successfully on the same data before the machine filled up.
>
>   Two practical consequences. **Do not run two cohort-scale reads at once**, and do not start one
>   beside something that will take many gigabytes later. And **save progress per unit of work**:
>   ion accounting writes its cache after every replicate, which is the only reason 72 of 82
>   replicates survived that crash instead of nine hours being lost.
>
> - **`memory_limit` is a *database*-level setting, not a connection one.** Connections sharing an
>   instance - which, per the above, means every `":memory:"` connection in the process - share one
>   budget. Setting it per connection does not give each its own pool.
>
> Stage 2 is consequently single-threaded, and the largest stage: on a 2-plate cohort it is ~58% of
> wall clock (1m21s of 2m20s). That is a measured ceiling, not a mystery.

> [!IMPORTANT]
> **Benchmarking here: check the machine before believing a number.** Absolute throughput figures from
> this repo have been wrong more than once because other software was running - an identical
> configuration measured 2.07 min and 3.70 min hours apart, and the first explanation reached for was
> page-cache warmth rather than the process list. Two rules follow:
>
> - **Prefer ratios to absolute rates.** Contention hits interleaved A/B arms roughly equally, so a
>   comparison survives a busy machine; a MB/s quoted across sessions does not.
> - **Compare against the previous release's binary**, built from its tag in a `git worktree`, rather
>   than against remembered numbers. It takes two minutes and removes the doubt entirely.
>
> - **Make the arms do the same WORK, and assert it.** Equal row counts are not enough. An arm here
>   once looked 3.12x faster because it accumulated an index instead of the values; rows and peptides
>   matched, so the correctness check passed it. `Stage2Bench` now counts values accumulated as well -
>   any new arm must keep that figure equal. A faster arm that does less work produces exactly the
>   number you were hoping for, which is what makes this the easiest benchmark mistake to miss.
>
> `dotnet/bench/Stage2Bench` does all of this automatically (interleaved arms, load sampling, contention
> labelling, and a cross-arm rows/peptides/values check) - use it rather than hand-rolling a timer.
> **`dotnet/STAGE2_THROUGHPUT.md` carries the measurements** - including the two candidate replacements
> for the Stage 2 reader (skip the sort and group in a dictionary; `COPY` a narrow projection and read
> it back with Parquet.Net) that were built, measured, and **both rejected** - plus the verification bar
> anything touching concurrency has to clear. Do not re-propose either without reading why they lost.

## Release Process

PRISM ships as the **C# (.NET 10)** tools - the `prism` CLI and the Windows Skyline external tool -
published to GitHub Releases. There is one release track.

> [!NOTE]
> There used to be a second, Python (`skyline-prism` on PyPI) track, tagged `v{version}`. It ended at
> `v26.4.4` and the engine has been removed; those tags and PyPI versions stay downloadable but are
> unmaintained. The `dotnet-v*` namespace is kept as-is rather than renamed, so existing tags, release
> URLs and the workflow's tag→notes-file mapping keep working.

### Versioning scheme

CalVer **`YY.feature.patch`** (e.g. `26.15.0` = year 2026, feature release 15, patch 0): **YY** =
two-digit year, **feature** bumps for new features, **patch** for bug-fix-only releases. The version is
bumped **only at release time**, not during development. Tags are `dotnet-v{version}`
(e.g. `dotnet-v26.15.0`).

### Release notes

All release notes live in `release-notes/`; **`release-notes/README.md` is the canonical convention**.
One file per release, with a rolling draft renamed at release time: `RELEASE_NOTES_dotnet-next.md` ->
`RELEASE_NOTES_dotnet-v{version}.md`. Content structure:
`## New Features / ## Bug Fixes / ## Performance / ## Breaking Changes` (omit empty sections); past
tense, lead with user impact, include concrete numbers, reference config keys by name.

> [!IMPORTANT]
> **The notes file IS the GitHub Release description - write it for that audience.**
> `dotnet-release.yml` publishes `release-notes/RELEASE_NOTES_${tag}.md` verbatim as the Release body,
> so whatever lands in that file is what users read on the Releases page. Two consequences:
>
> - **Rename the draft before tagging.** The workflow resolves the path from the tag and **fails** if
>   the file is missing - after the artifacts have already built.
> - It renders as GitHub-flavoured Markdown, so keep headings/links/code fences valid; the leading `#`
>   title is redundant with the release's own heading but harmless.
>
> Backfill an old Release with
> `gh release edit <tag> --notes-file release-notes/RELEASE_NOTES_<tag>.md`.

### Making a release

Two version sources MUST stay in lockstep; `dotnet-release.yml` fails the release if either differs
from the tag:

- `dotnet/Directory.Build.props` `<Version>` - drives every C# assembly version, the CLI's
  `prism --version`, and provenance `pipeline_version`.
- `dotnet/src/SkylinePrism.App/tool-inf/info.properties` `Version =` - the Skyline tool manifest.

Steps:

1. Finalize `release-notes/RELEASE_NOTES_dotnet-next.md`; `git mv` it to
   `RELEASE_NOTES_dotnet-v{version}.md`, update its heading, **delete every section heading with no
   entries under it** (the draft is seeded with all four, and this file is published verbatim as the
   GitHub Release body), and create a fresh empty `RELEASE_NOTES_dotnet-next.md`.
2. Bump the version to `{version}` in **both** `Directory.Build.props` and `info.properties` (they
   must match each other and the tag).
3. **Run the ship gate** locally:
   `pwsh -File dotnet/build/package-and-verify.ps1 -Configuration Release` (tests -> packages
   `SkylinePrism.zip` -> extracts and launch-verifies the exe). Confirm `prism --version` prints
   `{version}` exactly - no trailing `.0` (it printed one up to v26.24.2; see `PrismVersion`).
4. Commit, run `/code-review xhigh` and address its findings, open a PR to `main`, let CI go green
   (`dotnet-ci.yml`), review again if gate 2 calls for it, then **squash-merge** it with
   the command under "Review and merge", which names the commit you checked. Always squash, for every
   PR, not just releases - `main` keeps one commit per change. Write the squash commit message
   deliberately; it is the permanent record, and the default (a concatenation of the branch's
   commits) is not.
5. Tag the squashed commit on `main` and push the tag:
   ```bash
   git tag dotnet-v{version} origin/main
   git push origin dotnet-v{version}
   ```
   **Pushing the tag both builds the artifacts AND creates the GitHub Release**
   (`.github/workflows/dotnet-release.yml`). Do NOT hand-create the Release.

   The Release **body is the notes file**: the workflow reads
   `release-notes/RELEASE_NOTES_${tag}.md` (so tag `dotnet-v26.7.2` -> `RELEASE_NOTES_dotnet-v26.7.2.md`)
   and fails with an explicit message if it is missing. That is why step 1's rename must happen *before*
   tagging - a tag pushed without its notes file aborts the release job after the artifacts have built.
   (Releases up to and including v26.7.1 were published with an empty body, before the workflow checked
   out the repo; they have since been backfilled with `gh release edit --notes-file`.)

Artifacts (7 assets, all **framework-dependent** - the .NET 10 runtime is NOT bundled; users install
it once):

- `SkylinePrism.zip` - the Windows Skyline external tool (needs the .NET 10 **Desktop** Runtime).
- `prism-{win-x64,win-arm64,linux-x64,linux-arm64,osx-x64,osx-arm64}.{zip,tar.gz}` - the CLI, one
  native build per platform (needs the base .NET 10 Runtime).

Framework-dependent is deliberate (small downloads, one shared runtime). Archives are still ~20-45 MB
because they bundle the app's native deps (DuckDB, SkiaSharp), not the runtime. To publish a bare
`prism` CLI for a new OS/arch, add a row to the `cli` matrix in `dotnet-release.yml`.

Canonical references: `release-notes/README.md` (notes + step-by-step), `dotnet/README.md` (C#
build/package/CI), and the workflows under `.github/workflows/` (`dotnet-release.yml`, `dotnet-ci.yml`).

## Repository Information

- **GitHub**: https://github.com/maccoss/skyline-prism
- **Owner**: maccoss (MacCoss Lab, University of Washington)
- **License**: MIT
