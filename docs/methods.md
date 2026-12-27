# PRISM Methods Documentation

This document provides detailed descriptions of all computational methods implemented in PRISM (Proteomics Robust Integrated Skyline Methods). It is intended to serve as a reference for manuscript methods sections and as technical documentation for users.

## Table of Contents

1. [Data Formats and Schemas](#data-formats-and-schemas)
2. [Transition → Peptide Rollup](#transition--peptide-rollup)
3. [Global Normalization](#global-normalization)
4. [Batch Correction](#batch-correction)
5. [Protein Parsimony](#protein-parsimony)
6. [Peptide → Protein Rollup](#peptide--protein-rollup)
7. [Marker-Protein Normalization](#marker-protein-normalization)
8. [Quality Control and Outlier Detection](#quality-control-and-outlier-detection)
9. [Ion Accounting](#ion-accounting)

---

## Data Formats and Schemas

### Input Data

PRISM accepts Skyline transition-level exports in CSV format. Required columns include:

| Column | Description |
| ------ | ----------- |
| `Peptide Modified Sequence` | Modified peptide sequence (e.g., `C[+57]PEPTIDEK`) |
| `Protein Accession` | UniProt or other protein identifier |
| `Replicate Name` | Sample/replicate identifier |
| `Fragment Ion` | Transition identifier (e.g., `y6`, `b3`) |
| `Area` | Integrated peak area (linear scale) |
| `Retention Time` | Chromatographic retention time (minutes) |

Optional quality columns:

| Column | Description |
| ------ | ----------- |
| `Shape Correlation` | R² of the transition XIC trace to the median trace (0-1) |
| `Product Mz` | Fragment ion m/z |
| `Precursor Charge` | Precursor ion charge state |
| `Product Charge` | Fragment ion charge state |
| `Batch` | Batch identifier for batch correction |
| `Quantitative` | Whether the transition is to be used (`True`/`False`, set in Skyline) |

### Non-quantitative transitions

Skyline leaves a transition whose `Quantitative` flag is off out of its peptide areas. PRISM leaves it
out too, at the merge, so no later step - rollup, protein grouping, QC, ion accounting - uses it. Usually
the user switched it off, because of interference. Skyline also switches it off itself for some
transitions, for example fragments an EncyclopeDIA library does not list as quantitative. The run log
says how many were left out, and warns when a tenth of the input or more is flagged.

**A transition switched off in any document of a run is left out of all of them.** Leaving it out of one
plate only would make that plate's peptides a sum of different fragments, and the rollup would fill the
gap with a low value - a plate difference created by the flag. A transition is matched across documents
by modified peptide, precursor charge, fragment ion and product charge. The log also counts the ones
flagged in only some documents: if each plate's document has its own EncyclopeDIA library, these can be
many, and one library for all plates avoids it.

Switching off the light form of a transition leaves out its heavier forms too, because PRISM does not
tell label forms apart and would otherwise report the standard in its place. Switching off the heavy
form keeps the light.

A peptide with no transition left is not quantified; the run log counts these. A report with no
`Quantitative` column is used whole, with a `WARNING`, because nothing in it says what was switched off.
When something is switched off, every report needs those four columns, and one without them stops the run.

### Output Parquet Schemas

**[`docs/output_files.md`](output_files.md) is the authoritative column-by-column reference** for every file PRISM writes, including the intermediates. It is not repeated here — a second copy is a second thing to go stale, and these tables had already drifted from what the pipeline writes.

The shape of both matrices is the same: a few **metadata** columns, then one **sample** column per replicate named `<replicate>__@__<source document>`, holding LINEAR abundances.

| File | Metadata columns |
| ---- | ---------------- |
| `corrected_peptides.parquet` | the peptide column (**named as the Skyline export named it**), `n_transitions`, `mean_rt`, and — C# engine only — `protein_group`, `leading_protein`, `leading_name`, `leading_gene_name` |
| `corrected_proteins.parquet` | `protein_group`, `leading_protein`, `leading_name`, `leading_uniprot_id`, `leading_gene_name`, `leading_description`, `n_peptides`, `n_unique_peptides`, `low_confidence` |

**Leading metadata semantics:** the `leading_` prefix means these fields describe the canonical representative of the parsimony group, not all member proteins. Values come from the Skyline export columns (`Protein Accession`, `Protein Gene`, `Protein`).

> [!IMPORTANT]
> Identify sample columns **by type**, not by subtracting a list of expected metadata names. The peptide column's name is whatever the export used, so no such list can be complete. Every text column is metadata; the only numeric metadata are `n_transitions` and `mean_rt` (peptides) and `n_peptides` / `n_unique_peptides` (proteins).

---

## Transition → Peptide Rollup

Transitions (fragment ion peaks) from the same peptide are aggregated to produce peptide-level quantification. PRISM implements several methods.

Every method starts from the same transition x sample matrix. A transition is identified by its fragment
ion, precursor charge and product charge. When more than one row fills the same cell - a peptide listed
under several proteins is exported once per protein - the copies are normally identical and collapse to
one value. When they disagree, the largest area is kept and Stage 2 logs a `WARNING` with the number of
such cells. The usual cause is a document that also holds the heavy (isotope-labelled) form of a
peptide: the PRISM report has no isotope-label column, so light and heavy transitions get the same
identity. Export a single label type to avoid it.

### Sum (Default)

The simplest and most widely used approach. For each peptide, the linear-scale intensities of all fragment ions are summed:

$$
I_{peptide,s} = \sum_{t=1}^{T} I_{t,s}
$$

Where $I_{t,s}$ is the intensity of transition $t$ in sample $s$.

**Strengths:** Simple, interpretable, preserves total signal.

**Weaknesses:** All transitions weighted equally regardless of quality.

### Consensus (Inverse-Variance Weighted)

A novel approach that weights transitions by their consistency across samples. The key assumption is that all transitions from the same peptide should show identical fold-changes across samples.

**Algorithm:**

1. **Model:** For peptide P with transitions $T_1, ..., T_n$ across samples $S_1, ..., S_m$:
   $$\log_2(I_{ij}) = \alpha_i + \beta_j + \epsilon_{ij}$$
   
   Where:
   - $\alpha_i$ = transition-specific offset (fragmentation efficiency)
   - $\beta_j$ = sample-specific abundance (peptide quantity)
   - $\epsilon_{ij}$ = residual (measurement error, interference)

2. **Estimate offsets:**

   $$\hat\alpha_i = \mathrm{median_j}(\log_2(I_{ij}))$$

3. **Estimate sample effects:**

   $$\hat\beta_j = \mathrm{median_i}(\log_2(I_{ij}) - \hat\alpha_i)$$

4. **Calculate residuals:**

   $$\hat\epsilon_{ij} = \log_2(I_{ij}) - \hat\alpha_i - \hat\beta_j$$

5. **Compute weights:**

   $$w_i = \frac{1}{\mathrm{Var}(\hat\epsilon_{i,\cdot}) + \lambda}$$

   Where $\lambda$ is a regularization parameter (default: 0.1).

6. **Weighted aggregation:** 
   $$I_{peptide,s} = \sum_{t=1}^{T} w_t \cdot I_{t,s}$$
   
   With weights normalized to preserve the scale of the sum method.

**Strengths:** Down-weights transitions with interference or inconsistent behavior; learns from the data rather than relying on external quality metrics.

**Weaknesses:** Requires sufficient samples to estimate transition variance.

### Median Polish (Tukey)

Applies Tukey's median polish algorithm to the transition × sample matrix, fitting the additive model:

$$\log_2(I_{ij}) = \mu + \alpha_i + \beta_j + \epsilon_{ij}$$

The column effects ($\beta_j$) represent sample-specific peptide abundance.

**Algorithm:**

1. Initialize residuals $R = \log_2(I)$
2. Iterate until convergence:
   - Sweep row medians: $\alpha_i \leftarrow \alpha_i + \mathrm{median_j}(R_{i,\cdot});\; R \leftarrow R - \mathrm{median_j}(R_{i,\cdot})$
   - Sweep column medians: $\beta_j \leftarrow \beta_j + \mathrm{median_i}(R_{\cdot,j});\; R \leftarrow R - \mathrm{median_i}(R_{\cdot,j})$
3. Return $\beta_j$ as peptide abundances

**Strengths:** Robust to outliers; provides residuals for detecting sample × transition interactions.

**Weaknesses:** Requires log-transformation; slower than sum.

### Adaptive (Learned Weights)

Optimizes transition weights to minimize coefficient of variation (CV) on reference samples.

**Features used:**
- Product m/z
- Shape correlation outlier frequency

**Algorithm:**

1. Pre-compute per-transition metrics across reference samples
2. Optimize weight function:

   $$\log(w_t) = \beta_{mz} \cdot \mathrm{norm_{mz}} + \beta_{outlier} \cdot f_{outlier}$$
3. Minimize median CV on reference samples
4. Validate on QC samples
5. Fall back to sum if no improvement

### Top-N

Selects the N best transitions for each peptide and uses only those.

**Selection methods:**
- `correlation` (default): Highest median shape correlation. A missing shape correlation counts as 0, so
  ties are common; they go to the transition with the higher mean intensity, then to the transition id,
  so the selection never depends on row order.
- `intensity`: Highest mean intensity

### Library-Assisted Rollup

Uses a spectral library's relative fragment intensities to recognize interfered transitions and keep
them out of a peptide's abundance. In DIA a fragment's extracted signal can include other peptides
co-isolated in the same window, and interference only ever **adds** signal - so a fragment reading
far above its library share is the signature. Removing that signal has a price: less measured signal
is left, so values near the limit of detection get noisier. What it buys is less ratio compression -
signal from another molecule does not follow the peptide's abundance, and leaving it in shrinks every
fold change toward 1.

**Inputs:**
- Observed fragment areas (LINEAR), floored exactly as for `sum` (a zero or missing area becomes a
  small positive value; see `RollupPreprocess`)
- The library spectrum for the peptide and precursor charge, relative intensities with base peak = 1.0

**Library matching:** each transition is matched to a library fragment by product m/z, within
`library_mz_tolerance` (default 0.02 Da). The spectrum is looked up by exact modified sequence and
charge, then by a key with all modification notation stripped, so `C(unimod:4)` and `C[+57.02146]`
match each other (I and L are deliberately not collapsed). A precursor charge the library does not
have is summed plainly; one with fewer than `library_min_fragments` matched fragments contributes
nothing.

**Supported library formats:** BLIB (Skyline; SQLite with zlib-compressed peak arrays) and Carafe/DIA-NN
TSV, auto-detected by extension.

#### The model

For fragment $k$ of a precursor in sample $s$, with library intensity $L_k$:

$$O_{k,s} \approx c_s L_k \;(+\ \text{interference} \ge 0), \qquad I_s = c_s \sum_{k\,\in\,\text{matched}} L_k$$

A fragment left out of the scale is still counted - filled in at $c_s L_k$, its library-predicted
area. What it no longer contributes is its *measurement*: the scale rests on the fragments that were
kept. That is why removing a fragment costs precision, and why the precision check below compares each
peptide against the signal the fit kept.

Charge states are fitted separately (each has its own fragmentation pattern and library spectrum) and
summed on the linear scale: $I_{peptide,s} = \sum_z I_{z,s}$.

#### Noise-gated ratio (default: `library_fitting_method: noise_gated_ratio`)

Per sample, starting with every matched fragment kept:

1. **Scale:** $c_s = \sum_{\text{kept}} O_{k,s} \,/\, \sum_{\text{kept}} L_k$ - the measured signal over the share
   of the spectrum it represents (the least-squares fit when a fragment's variance grows with its
   intensity).
2. **Prediction:** $\hat O_{k,s} = c_s L_k$, and the relative excess $r_{k,s} = (O_{k,s} - \hat O_{k,s}) / \hat O_{k,s}$.
3. **Interference test** - a fragment is flagged only when **both** hold:
   - $r_{k,s} >$ `library_outlier_threshold` (default 1.0: above twice its prediction), and
   - $O_{k,s} - \hat O_{k,s} >$ `library_noise_sigma` $\times\ \sigma(\hat O_{k,s})$ (default 3), where
     $\sigma$ is the cohort's measured fragment noise at that predicted area.
4. **Drop and refit:** remove the flagged fragment with the largest $r$ and go back to step 1, at most
   5 times, never below `library_min_fragments`.
5. **Abundance:** $I_s = c_s \sum_{\text{matched}} L_k$.

Equivalently, $I_s$ = the observed areas of the kept fragments plus $c_s L_k$ for each dropped one, so
**with nothing dropped it is exactly the sum of the matched fragments** - on clean data it behaves like
`sum`, and its precision stays close to sum's.

The noise test is what keeps noise from being taken for interference. At high intensity it never
binds and the ratio test alone decides; at low intensity, noise by itself routinely pushes a fragment
past twice its prediction, and the gate keeps it. On FLARE-Extended's curve:

| Expected fragment area | Fragment SD | A fragment is removed only above |
|---|---|---|
| 100 | 195 (195%) | 6.9x its prediction |
| 300 | 361 (120%) | 4.6x |
| 1,000 | 733 (73%) | 3.2x |
| 3,000 | 1,419 (47%) | 2.4x |
| 10,000 and up | 29% or less | 2.0x (the ratio test) |

On that cohort the noise test decided every removal: in the measurements that chose the method, ratio
thresholds of 2x, 1.5x and 1.25x gave the same results to three decimals.

**The fragment-noise curve** is measured on the cohort itself, before the fit, from the transition
rows of the chosen injections. Per precursor charge with $m \ge 2$ fragments and a group of $n \ge 3$
injections, $f_j = T_j / \bar T$ (each injection's fragment total over the mean) removes the factor
every fragment of a precursor shares in an injection (loading, ionization); each cell's residual
$X_{k,j} - \mu_k f_j$, squared and scaled by the rank-1 fit's degrees of freedom
$nm / ((n-1)(m-1))$, is binned by its expected area $\mu_k f_j$. Each point of the curve is the
geometric-mean area and the root of the mean scaled square of at least $\max(200, N/40)$ cells. It is
used as measured, interpolated log-log: a parametric "additive plus counting noise, clipped at zero"
model was tried and could not reproduce the zero areas, which rise far more steeply at low intensity
than Gaussian noise allows. Where it comes from:

| Source | When | Effect |
|---|---|---|
| Reference and QC pools, kept apart | at least one of them has 3 or more injections | the intended case: replicate material, so the residual is noise |
| All samples | no pool has 3 injections | biological differences in how a precursor's fragments vary count as noise too, so the curve is wider and fewer fragments are removed |
| None | fewer than 3 usable samples | the noise test is off; the ratio test alone decides |

The curve is saved as `library_assist_noise.json` and recorded in `parameters.json` under
`library_assist_noise`. Re-typing a sample re-measures it (the pool membership is part of the stage's
fingerprint).

#### Median of log ratios (`library_fitting_method: median_polish`, the earlier default)

$$\hat\beta_s = \operatorname{median}_k\left(\log O_{k,s} - \log L_k\right), \qquad I_s = e^{\hat\beta_s} \sum_{k} L_k$$

with the same one-sided removal (above twice the prediction, at most 5 times) and **no** noise test.
Kept so results from earlier versions reproduce; not recommended. Measured on FLARE-Extended (93 runs,
7 reference + 7 QC pool injections), it was 43% noisier than the signal it kept allows, and the cause
was the fit, not the data: at low intensity its 2x removal fired on fragments that were only
noise-high, the fragments left behind read low by chance, and the median of log ratios then landed on
floored zero areas (in 35% of pool fits) - a scale biased low by an amount that changed from injection
to injection: against the noise-gated fit, its injection-to-injection SD was 1.2-1.6 log2 units in the
three dimmest intensity fifths.

#### Choosing, with numbers

FLARE-Extended. Precision on the real data; compression from a known-truth test - synthetic
interference on one fragment of 30% of peptides (2x a typical fragment's area, varying between people,
constant within each pool material), run through the whole pipeline. The slope is each method's
interfered result against its own result on the real data across the 70 subject samples, so 1.0 means
the interference did not shrink the fold changes:

| Rollup | Protein within-subject SD (log2) | Protein QC CV | Slope, proteins with >50% of peptides interfered | Slope, interfered peptides |
|---|---|---|---|---|
| `sum` | 0.502 | 19.3% | 0.785 | 0.752 |
| `library_assist`, `median_polish` | 0.965 | 30.2% | 0.857 | 0.861 |
| `library_assist`, `noise_gated_ratio` | 0.556 | 20.8% | 0.876 | 0.910 |
| `noise_gated_ratio`, `library_noise_sigma: 2` | 0.610 | 23.1% | 0.898 | 0.933 |

`sum` is the most precise and the most compressed; under interference its CVs even *improve*, because
an interferent that is the same in every injection of a pool reads as signal. The noise-gated fit costs
11% in within-subject SD against `sum` and halves its compression. Whether that trade is worth
it depends on how much interference a cohort has, which is why `sum` stays the default rollup.
Pool-replicate CVs alone cannot settle it: they measure precision, not accuracy.

#### The precision check

With the noise-gated fit and a pool of at least 3 injections, every peptide's precision is checked in
each pool: the **observed** CV of its library-assisted values across the pool's injections, against
the **expected** CV - what a plain sum of fragments achieves in those injections at the same total area
as the fragments the fit kept (from the same measurement as the noise curve: the median CV of
peptides' fragment sums, binned by their mean). Near 1, the peptide is as precise as its kept signal
allows: a high CV near the limit of detection is then the honest price of removing interference. Well
above 1, the fit added variation of its own. On FLARE-Extended the median was 1.02 in the reference
pool and 0.96 in the QC pool, and between 0.90 and 1.04 in every intensity fifth of both; the same
comparison gave 1.43 for `median_polish` in the measurements that chose the method. It is not
uniform: peptides whose fit kept 4 fragments on average ran at 1.20-1.27, and those that kept 3 or
fewer at 1.12-1.48 - where removal changes from injection to injection, the kept set does too, and
that adds variation the kept signal alone does not explain.

The QC report summarizes it by intensity fifth and by fragments kept ("Library-Assist Precision");
per peptide and pool it is in `library_assist_precision.csv`.

---

## Global Normalization

Corrects for systematic differences in sample loading.

### RT-Lowess (Default)

Retention time-dependent normalization using locally weighted scatterplot smoothing (LOWESS). Corrects for RT-dependent systematic effects such as ion suppression gradients.

**Algorithm:**

1. **Define RT grid:** Create uniform grid of N points (default: 100) across the RT range
2. **Fit per-sample curves:** For each sample, fit LOWESS to $\log_2(\text{abundance})$ vs. RT
3. **Compute global curve:** Take median of all sample curves at each RT point
4. **Calculate corrections:**

   $$C_{s,rt} = G_{rt} - S_{s,rt}$$

   Where $G$ is the global (median) curve and $S$ is the per-sample fitted curve.

5. **Apply corrections:**

   $$\log_2(I_{p,s}') = \log_2(I_{p,s}) + C_{s,RT_p}$$

**Parameters:**
- `frac`: Fraction of data used for local regression (default: 0.3)
- `n_grid_points`: Number of RT grid points (default: 100)

### Median Normalization

Simple global shift to align sample medians:

$$\log_2(I_{p,s}') = \log_2(I_{p,s}) - \mathrm{median_p}(\log_2(I_{p,s})) + M_{global}$$

Where $M_{global}$ is the global median across all samples.

### MS1 TIC Normalization

Scales each sample by its MS1 total ion current area, as Skyline measured it (`Total Ion Current Area`,
or `TicArea` in a parquet export):

$$\log_2(I_{p,s}') = \log_2(I_{p,s}) - \left(\log_2(\mathrm{TIC}_s) - \mathrm{median}_s(\log_2(\mathrm{TIC}_s))\right)$$

**When to use it.** Median and RT-LOWESS estimate a sample's loading from the peptides being normalized,
which assumes that most of them do not change between samples. That holds within one matrix. It does not
hold between total plasma and extracellular vesicles captured from the same plasma, where equalizing the
peptides removes the difference being measured. The TIC comes from the instrument rather than from the
peptide list. What it assumes instead is that equal MS1 signal means equal material, so it is a poor
choice when the TIC is dominated by something that is not sample (polymer, detergent, a carrier).

**It matches Skyline's "Total Ion Current" normalization**, area / (TIC / median TIC), and is tested
against Skyline's own export to 1e-13 relative. Two differences, neither of which changes a comparison
between samples: PRISM's median is over the whole cohort, where Skyline's is over one document (which is
what makes matrices in separate documents comparable), and it is taken on the log2 scale, which for an
even number of samples differs from the linear median by one constant shared by every sample.

**At the protein level** (`protein_normalization.method: tic`) the proteins, rolled up from the normalized
peptides, are put on the same MS1 TIC scale whether or not the peptides were. A sample is scaled by its
TIC once: where a median is recomputed from the matrix it is given, the TIC area is a fixed property of the
run, and applying it at both levels would over-correct by the whole difference. The protein step subtracts

$$\Delta_s = \left(\log_2(\mathrm{TIC}_s) - \mathrm{median}_s(\log_2(\mathrm{TIC}_s))\right) - \mathrm{median}_p\left(\log_2(I_{p,s}^{rollup}) - \log_2(I_{p,s}^{normalized})\right)$$

that is, the TIC scaling less what peptide normalization already did to that sample. After `tic` peptides
that is zero; after `none` it is the whole scaling; after `median` it is exact; after `rt_lowess` or
`quantile`, which move each peptide by its own amount, it uses the median peptide.
`tic` peptides followed by `median` proteins is allowed but works against itself, and the run log warns.

**Transitions without signal.** The factor is applied after the transition rollup, so
`peptides_rollup.parquet` stays raw. The rollup has by then filled each transition that has no signal with a
low value (half the 1st percentile of that peptide's positive areas, at least 1), and the fill is scaled
with everything else. In a sample scaled up several-fold, an absent peptide can therefore look present. The
log names samples scaled up at least 2-fold in which 5% or more of the transitions had no signal, and
`tic_normalization.csv` gives the fraction for every sample.

**With ComBat.** ComBat removes every consistent difference between batches. If each matrix is its own
Skyline document and documents are the batches, that includes the difference between the matrices. The log
warns when the batches look like the groups being compared (their TIC ranges do not overlap, or an
annotation has one value in each batch), but PRISM does not change the setting, and matrices loaded to the
same TIC with nothing annotated give no sign. Turn `batch_correction` off, or define batches that each hold
every matrix.

This is a relative scale between samples, with no units. It is not a fraction of signal assigned: see
[Ion Accounting](#ion-accounting) for why a peak area must not be divided by a summed TIC to get one.

### Variance Stabilizing Normalization (removed)

Releases up to dotnet-v26.36 offered `vsn` at both levels. It computed $\mathrm{arcsinh}(I_{p,s} / \mathrm{median}_p(I_{p,s}))$,
which is in natural-log units, and every later step read the result as log2. The abundances written were
therefore $2^{\mathrm{arcsinh}(\cdot)}$: a ratio between strong signals came out as its power $\ln 2 \approx 0.69$ (a 2-fold
change as 1.6-fold), one between signals below the sample median as much less, and CVs shrank with them.
Undoing the arcsinh gives exactly median normalization, so there was nothing to keep. It also was not the
published method (Huber et al. 2002), which fits an offset and a scale to each sample.

A config naming `vsn` now stops the run. Results made with it still open, with a warning in the differential
analysis, the Markers pane, and any QC or quant report made from now on; a report the earlier version wrote
has no warning until it is made again (`prism qc -d <dir>`). Run that data again with another method. Opening
such a run's `parameters.json` in the tool selects `median` in place of `vsn`, and says so. The retired Python
releases (`v26.*`) had the same fault, and their results get no warning: they recorded their settings in
`metadata.json`, which these views do not read.

### Quantile Normalization

Forces all samples to have identical intensity distributions by ranking and replacing with average quantiles.

---

## Batch Correction

Removes systematic differences between experimental batches while preserving biological variation.

### Where do batch labels come from?

ComBat needs to know which batch each sample belongs to. PRISM resolves this automatically by trying three sources in a fixed priority order, and the source it ended up using is printed in the console log (`Batch source: ...`) and shown in `qc_report.html`.

| Priority | Source | When it is used |
|---|---|---|
| 1 | `Source Document` column inside the merged transition parquet (one input file = one batch) | Only when there are **two or more** distinct source documents. Single-input-file runs skip this. |
| 2 | The `batch` column of your sample metadata CSV | Whenever Priority 1 produces nothing and a metadata file is provided. |
| 3 | Estimation from acquisition-time gaps | Fallback when the first two produce nothing. Controlled by the `batch_estimation:` block of the YAML. |

**Using the metadata `Batch` column.** This is the path most multi-batch single-file runs take. The metadata column is auto-detected by name. Any of `batch`, `Batch`, or `Batch Name` works (Skyline's default header is `Batch Name`); they are all renamed internally to `batch`. No YAML change is needed. When the metadata column is recognized, the console logs `Renamed 'Batch' column to 'batch'` during loading, and Stage 2c later logs `Batch source: metadata`.

**Verifying after a run.** Look for these three log lines:

```text
Renamed 'Batch' column to 'batch'     # metadata column was found
Batch source: metadata                # Priority 2 (your CSV) is what's driving ComBat
Batches found: [batch_a, batch_b, ...]  # the unique batch labels found
```

If `Batch source:` says `source documents` (Priority 1) or `acquisition time estimation` (Priority 3), then your metadata `Batch` column is not what is being used.

**Edge cases.**

- Samples missing a batch in metadata are reported with a warning (`N samples without batch assignment`) but the rest of the cohort is corrected normally.
- If every sample ends up in the same batch (`n_batches < 2`), batch correction is skipped automatically with a benign log line.
- For multi-input-file runs where you want metadata to override the Source Document split, no YAML option exists today; the workaround is to merge upstream into a single parquet so Priority 1 does not fire. Tell us if you would like a config flag for this.

### ComBat (Empirical Bayes)

Implementation of the ComBat algorithm (Johnson et al., 2007).

**Model:**
$$Y_{ijg} = \alpha_g + X\beta_g + \gamma_{ig} + \delta_{ig}\epsilon_{ijg}$$

Where:
- $\alpha_g$ = overall mean for feature g
- $X\beta_g$ = covariates (biological groups)
- $\gamma_{ig}$ = additive batch effect for batch i, feature g
- $\delta_{ig}$ = multiplicative batch effect

**Empirical Bayes shrinkage:**

Batch effect parameters are shrunken toward their prior distributions:
- $\gamma \sim N(\bar{\gamma}, \tau^2)$
- $\delta^2 \sim \text{InverseGamma}(a, b)$

This "borrows strength" across features to improve estimation when batches have few samples.

By default PRISM applies **standard grand-mean ComBat**: $\gamma_{ig}$ and $\delta_{ig}$ are estimated from all samples in batch $i$, aligning every batch to the across-batch grand mean. This assumes each batch has a comparable biological composition.

#### One implementation, two ways of pointing it

Standard and reference-anchored ComBat are the **same estimator**. Both build a *plan* and hand it to one core, and the plan is the whole of the difference between them:

| The plan says | Standard | Reference-anchored |
|---|---|---|
| Which samples a batch's effect is estimated **from** (the *fit set*) | every sample in the batch | the batch's reference replicates |
| Which samples it is applied **to** | every sample in the batch | every sample in the batch |
| Whether a batch gets a scale correction at all | always | only where the fit set has ≥ 2 replicates |
| What the pooled per-feature scale is | residual variance about the batch means | pooled *within-batch* variance of the replicates |

Everything else — the empirical-Bayes shrinkage, the missing-value handling, the refusal to invent quantities the data does not determine — is literally shared code. A fix to one is a fix to both.

#### Missing values

Every reduction ignores NaN, as `sva::ComBat` does. It is done by compacting a feature's observed values and running the ordinary reductions on them, so a **dense** cohort produces bit-identical results to an implementation that could not handle NaN at all. This matters because Skyline integrates imputed peak boundaries for every replicate, so PRISM's input is normally dense and NaN is the exception (see "Data Density" in `CLAUDE.md`).

> Until 26.9.0 a single missing value turned **every** corrected value in the cohort into NaN, because the empirical-Bayes priors are means taken *across* features and one NaN reached them.

#### What is not invented

A quantity the data does not determine is never given a placeholder value:

- **A feature is held out entirely** — returned unchanged — when it has no variance at all, or when some fitted batch never observed it. That batch's effect on it is *undefined*, which is not the same as zero.
- **A (batch, feature) scale is skipped** when the fit set has fewer than 2 observations or no resolvable spread. Its *location* effect is still estimable, so that correction is applied; only the rescaling is dropped. Crucially such a scale is also **excluded from that batch's prior** — feeding a placeholder `1.0` into a mean taken across features lets one unestimable feature perturb the shrinkage of every other feature in the batch.

Both are counted and reported in the run log rather than happening silently. "No resolvable spread" means a standard deviation below $10^{-12}$ of the values' own magnitude. An exact `variance == 0` test is knife-edge: the same 82 replicates once produced exactly `0.0` in Python and `7.99e-31` in C#, which flipped the feature between "no scale to estimate" and "a scale of 8e-31" — and left the two engines' protein abundances 3% apart.

#### Relationship to R's `sva::ComBat`

PRISM's ComBat is validated against `sva::ComBat` 3.58.0 by golden fixtures (`dotnet/tests/fixtures/sva/`), which hold **both** engines to an external reference rather than only to each other. **On dense input — the normal case — PRISM reproduces sva to floating-point noise.** Three differences remain, all deliberate:

- **`var_pooled`'s denominator.** sva uses $\sum r^2/n$ when the input is dense but `rowVars(na.rm = TRUE)` when it is not. PRISM uses the former throughout, so it matches sva on dense input and differs by ~0.3% on input with missing values. Following sva's switch would mean one peptide missing from one document shifts every corrected value in the cohort by ~0.3%.
- **Features constant within a batch** keep the location correction the data supports; sva drops them entirely.
- **Two inputs sva errors on outright**, PRISM handles: a feature observed once in a batch, and a feature absent from a batch.

#### Memory

Stage 2b/2c never holds the feature × sample matrix in memory. Normalization factors come from a column-at-a-time pass, the empirical-Bayes step is driven from two summary numbers per (batch, feature) instead of the standardized matrix, and both outputs are written one row group at a time. Peak memory is bounded by the input's row-group size rather than by the number of samples — measured at 102 MB against 798 MB on a 20,000-peptide × 600-sample cohort. This applies to standard **and** reference-anchored correction; only `quantile` normalization and a CSV/TSV `output.format` fall back to the in-memory implementation, and the log says which one ran.

### Reference-anchored ComBat (single-point calibration with empirical-Bayes shrinkage)

Enabled with `batch_correction.reference_anchored: true`, or in the Skyline tool by ticking **"Anchor ComBat on the Standard samples"** on the Settings tab. It is off by default, and needs inter-experiment **reference samples**: identical material run in every batch. **Use it when**

- **the batches are not well balanced and blocked** - different case/control ratios per plate, say. Standard ComBat assumes every batch holds comparable samples, and removes real signal where they do not; or
- **you want the results relative to a common reference material.**

With balanced, blocked batches and no need for a common reference, standard ComBat is the default choice. The anchored form combines single-point external reference calibration (Pino et al., 2020) with ComBat's empirical-Bayes shrinkage.

**Which samples are the references.** The samples whose PRISM sample type equals `batch_correction.reference_type` (default `reference`), which is what Skyline's **`Standard`** Sample Type maps to. So in practice: mark your inter-batch reference injections as `Standard` in Skyline and PRISM will anchor on them, with no metadata editing needed.

**Concept.** Rather than estimating the batch effect from all samples (which conflates technical and biological variation when batches differ biologically), PRISM estimates each batch's technical effect from the **reference samples only**. Because the reference is identical material, any per-batch difference in it is purely technical, so the correction removes no biology.

**Model, per feature $g$, batch $i$ (log2 abundance $Y$):**
- $\alpha_g$ = pooled mean of $Y_g$ over all reference samples across all batches (the reference material's level)
- $\gamma_{ig}$ = additive offset = (mean of $Y_g$ over references in batch $i$) $- \alpha_g$
- $\delta_{ig}$ = multiplicative scale = dispersion of the standardized reference replicates in batch $i$, estimated only when batch $i$ has $\geq 2$ reference replicates (otherwise $\delta_{ig}=1$, location-only for that batch)

**Empirical-Bayes shrinkage across features within a batch** stabilizes the per-analyte calibration: an analyte poorly measured in the reference borrows strength from the batch-wide consensus shift rather than being dictated by one noisy reference measurement. The additive shrinkage weight is $\tau^2 n / (\tau^2 n + 1)$ where $n$ is the number of reference replicates in the batch, so a single reference per batch produces heavy shrinkage and additional replicates progressively trust the directly measured per-analyte offset (converging to raw single-point calibration).

**Standardization scale.** The standardization variance is the pooled within-batch reference-replicate variance (the technical variance), mirroring standard ComBat's use of the within-batch pooled variance. This makes $\delta$ average $\approx 1$ across batches so dividing by $\sqrt{\delta}$ harmonizes technical dispersion rather than rescaling biology.

**Output.** Calibrated absolute log2 abundance on the input scale, applied to all samples (experimental, QC, and reference). The result is **not** a ratio to the reference; it is each sample's own abundance with the reference-derived technical offset (and, where estimable, dispersion) removed. "Relative to the reference" means that the reference material sets the common level the batches are aligned to.

**Check it on the QC samples.** The calibration is only as good as the reference injections. On a real 4-batch cohort with balanced batches and about one reference in each, the held-out QC CV got worse (20.3% to 25.7%, before and after ComBat alone). The before and after CVs in the QC report and the log do not show this, because their "before" is before normalization too: compare two runs, with and without anchoring (`prism compare`). `batch_correction.auto_revert: true` keeps the uncorrected data when the control CV worsens by more than 10%.

**Batches with few or no references.** The fit set decides what can be estimated, and the shortfall is handled per batch rather than by failing the run:

| References in the batch | What happens |
|---|---|
| ≥ 2 | Full location + scale correction, empirical-Bayes shrunk. |
| exactly 1 | **Location only.** One reference is a level, not a spread, so there is nothing to estimate a scale from. The log names the batch. |
| 0, `no_reference_batch="fallback"` (default) | **Location only, from the batch's own average**, which is put at the level the other batches' reference material is put at. The batch is not anchored, and wherever its samples differ from the reference material it is offset from the other batches by about that difference, even if the batches are balanced. Taken deliberately and only for that batch, and the log names the batch in a warning. A scale is *not* estimated here: that fit set's spread is biological, and rescaling by it would shrink real signal. |
| 0, `no_reference_batch="skip"` | Left exactly as it came in. It also gets no vote in the hold-out screening — a batch that is not being fitted cannot veto a feature. |
| 0, `no_reference_batch="error"` | The run stops. |

A feature that a batch's *references* never observed is held out and returned unchanged, for the same reason as in standard ComBat: the offset is unknown, not zero.

**Implementation:** shares one estimator with standard ComBat — `ComBatCore` +
`ComBatPlan.ReferenceAnchored` (`dotnet/src/SkylinePrism.Core/BatchCorrection/`).
Because there is no third-party implementation of this method to check against, the fixtures in
`dotnet/tests/fixtures/refanchored/` hold it to the output the original Python engine produced — they
agreed to $10^{-10}$, including on sparse input and both no-reference policies, and the goldens remain
the regression baseline.

---

## Protein Parsimony

Assigns peptides to protein groups using a minimal set cover approach. The
algorithm is aligned with the Osprey reference design documented in
`osprey/docs/16-protein-parsimony.md`, so PRISM and Osprey produce
deterministic, byte-identical razor assignments on the same peptide-protein
graph.

### Algorithm

1. **Build peptide-protein mappings** from Skyline export or FASTA database. A
   peptide can map to multiple proteins (paralogs, isoforms, homologs).

2. **Identify subsumable proteins.** A protein whose peptide set is a *strict*
   subset of another protein's peptide set provides no additional evidence and
   is removed. When a subsumed protein has multiple valid supersets, the
   lexicographically smallest accession is recorded as its subsumer so the
   `subsumed_proteins` list reported per group is deterministic.

3. **Identify indistinguishable proteins.** Proteins with *identical* peptide
   sets are collapsed into a single group with multiple member accessions. The
   alphabetically-first accession is selected as the canonical (leading)
   protein for the group.

4. **Classify peptides** as **unique** (map to exactly one canonical protein)
   or **shared** (map to two or more).

5. **Razor: iterative greedy set cover.** Shared peptides are assigned to a
   single group each:

   ```text
   while any shared peptides remain unassigned:
     pick the group G with the MOST unique peptides that still has at
       least one unassigned shared peptide (tiebreak: lowest group ID,
       i.e. lexicographically smallest canonical accession)
     claim ALL of G's unassigned shared peptides in one batch
   ```

   The iterative form looks at the **global state** at every step, so when a
   group claims peptides in one round, the updated unique counts are used to
   pick the winner of the next round. A naive single-pass approach can
   produce different (path-dependent) assignments.

   **Tiebreaker.** When two candidate groups have the same unique-peptide
   count, the group with the lexicographically smallest canonical accession
   wins. This matches Osprey's `max_by_key((unique_count, Reverse(group_id)))`.
   Earlier versions of PRISM used a coarser tiebreaker that only inspected the
   first character of the accession and then preferred the group with more
   shared peptides remaining, which produced different (and non-deterministic)
   assignments on tie cases.

   **Determinism.** Shared peptides are collected in sorted order at the start
   of the loop; canonical proteins are iterated in sorted order; claimed
   peptides per round are sorted alphabetically before being added to the
   razor set. Repeated runs on the same input produce identical razor
   assignments regardless of hash-table iteration order.

### Protein Groups

Each protein group contains:
- **Leading protein:** Canonical (alphabetically-first) accession of the group.
- **Leading metadata:** Group-level identifiers and names are taken from the
  leading protein and exposed as `leading_uniprot_id`, `leading_gene_name`,
  and `leading_description` in outputs.
- **Member proteins:** Indistinguishable proteins with identical peptide sets.
- **Subsumed proteins:** Proteins whose peptide sets are strict subsets of
  this group's; recorded against the lexicographically smallest valid superset.
- **Unique peptides:** Map exclusively to this group's canonical protein.
- **Razor peptides:** Shared peptides assigned to this group by the iterative
  greedy algorithm.

### Shared Peptide Handling Options

PRISM splits the three shared-peptide modes between two layers: parsimony
always produces the unique + razor split, and the rollup stage decides which
peptides to use for protein quantification.

| Option | Description |
|--------|-------------|
| `all_groups` | Include shared peptides in ALL groups they map to (full intensity, no splitting). Maximum sensitivity. |
| `razor` | Use only each group's unique peptides plus its razor-assigned shared peptides. Matches MaxQuant's razor logic. |
| `unique_only` | Use only unique peptides for quantification. Most conservative. |

The `razor` mode is where the iterative-greedy algorithm above directly
controls quantification; `all_groups` and `unique_only` are alternative views
on the same parsimony output.

### Example: cascading razor

```text
Group P1 peptides: {A, B, C, X, Y}    ← 3 unique (A, B, C), 2 shared (X, Y)
Group P2 peptides: {D, X, Z}          ← 1 unique (D),       2 shared (X, Z)
Group P3 peptides: {E, Y, Z}          ← 1 unique (E),       2 shared (Y, Z)

Round 1: P1 has 3 unique (most) → claims X and Y in one batch
         Remaining shared: {Z}
Round 2: P2 and P3 tie at 1 unique → P2 wins on lower group ID → claims Z
         Done.
```

---

## Peptide → Protein Rollup

Aggregates peptide-level abundance to protein-level.

### Sum

Simple sum of peptide abundances:
$$I_{protein,s} = \sum_{p \in \text{group}} I_{p,s}$$

### MaxLFQ

Maximum label-free quantification algorithm (Cox et al., 2014).

**Algorithm:**

1. For each pair of samples (i, j), compute median peptide log-ratio:
   $$r_{ij} = \mathrm{median_p}(\log_2(I_{p,i}) - \log_2(I_{p,j}))$$

2. Solve for protein abundances that best explain these ratios:

   $$\hat\beta_s = \mathrm{mean_j}(r_{sj})$$

3. Center and scale to preserve absolute level

**Strengths:** Robust to missing peptides; uses only peptides present in both samples being compared.

### Median Polish

Same algorithm as transition→peptide rollup, applied to peptide × sample matrix.

### Top-N

Uses only the N most abundant peptides per protein:
- Selection by median intensity
- Selection by number of transitions

### iBAQ (Intensity-Based Absolute Quantification)

Normalizes protein intensity by the number of theoretically observable peptides:

$$\text{iBAQ}_g = \frac{\sum_{p \in g} I_p}{N_{\text{theoretical}}}$$

Where $N_{\text{theoretical}}$ is computed by *in silico* trypsin digestion of the protein sequence.

---

## Marker-Protein Normalization

Enabled with `marker_normalization.enabled: true`, or in the Skyline tool by ticking **"Normalize to a
protein list"** on the Settings tab. Off by default: it changes every reported abundance.

### The question it answers

A capture-based experiment measures whatever the capture caught. If the amount of the thing you care
about varies between samples — extracellular vesicles pulled from plasma, a hand-dissected glomerulus,
a punch of tissue — then every protein's share of the signal moves with it. A loading normalization
cannot separate that from biology, because it makes total signal equal *by construction*: after median
or RT-LOWESS normalization, a sample with half the EVs and a sample with twice the EVs look the same
size, and the difference has been pushed into the composition of every protein.

Residualizing on a marker score turns **"what changed in what was captured"** into **"what changed per
unit of the marked material"**. Those are different questions, and only the second one is usually the
one being asked.

This is not a replacement for the ordinary normalization; it runs after it (see *Where it runs*).

### Algorithm

Given a marker set $M$ (rows of the protein matrix matched to a protein list) on the LOG2 scale, with
$m = |M|$ markers and $n$ samples:

**1. z-score each marker across samples**, using the sample standard deviation ($\text{ddof}=1$):

$$z_{ij} = \frac{y_{ij} - \bar{y}_i}{s_i}, \qquad s_i = \sqrt{\frac{1}{n-1}\sum_j (y_{ij} - \bar{y}_i)^2}$$

Without this a high-abundance marker would dominate the axis purely by scale. A marker with $s_i = 0$
is left at zero rather than dividing by zero: it carries no information about the axis, but stays in
the block.

**2. Take PC1 by SVD** of the $m \times n$ z-scored block $Z = U S V^{\mathsf{T}}$:

$$\text{score}_j = V^{\mathsf{T}}_{0j} \cdot S_0, \qquad \text{loading}_i = U_{i0},
\qquad \text{variance explained} = \frac{S_0^2}{\sum_k S_k^2}$$

This is the decomposition `numpy.linalg.svd(Z, full_matrices=False)` gives. A dense SVD is appropriate
here and nowhere else in PRISM: the marker block is a couple of dozen rows, not the tens of thousands
of features `Pca` must avoid materializing.

**3. Orient the sign.** The sign of a principal component is arbitrary. The score and loadings are
flipped, if needed, so the score correlates **positively** with the mean z-scored marker profile.
Without this, "higher score" would mean more marked material or less, at random, from run to run.

**4. Residualize every feature** on the score. Per feature, an ordinary least-squares fit of its LOG2
profile on $[1, \text{score}]$, keeping the residual **with the intercept added back**:

$$y'_{gj} = y_{gj} - \hat{\beta}_g \cdot \text{score}_j, \qquad
\hat{\beta}_g = \frac{n\sum x y - \sum x \sum y}{n \sum x^2 - (\sum x)^2}$$

Only $\hat{\beta}_g \cdot \text{score}_j$ is removed. The plain residual $y - \hat{\alpha} - \hat{\beta}x$
would put every feature at zero in log space — an abundance of 1 — which is not a quantity anything
downstream can use. Keeping the intercept means protein X stays 100× more abundant than protein Y
while acquiring the same fold change between conditions that the residuals have.

Sums run over the samples a feature was actually observed in. Fewer than 3 observations leaves the
feature untouched: a two-point fit through a two-parameter model has no residual to speak of, and
zeroing it would fabricate a result. A score that is constant across a feature's samples is likewise
skipped.

**Alternative score.** `method: mean` replaces step 2 with the plain mean of the z-scored markers.
Offered for comparison; see *Why PC1* below.

### Where it runs, and why there

Stage **5a** — after both arms are finished, after normalization *and* batch correction, and the score
is computed at the **protein** level then applied to **both** the peptide and the protein output.

- **After the loading normalization, never instead of it.** The score has to come from data whose
  per-sample loading is already removed. Computed on raw abundances, PC1 loads on injection volume,
  and residualizing then quietly re-does the loading step using a couple of dozen proteins' worth of
  noise instead of the whole matrix.
- **One score, from the protein level.** How much marked material a sample contributed is a property
  of *the sample*, not of the table being analyzed. Re-estimating it from the peptide matrix would
  mostly re-measure the same quantity with more noise, and would let the two outputs disagree about a
  fact that has one answer.
- `peptides_log2_internal.parquet` is deliberately **not** adjusted. It is what the protein rollup
  consumed, produced before the score existed; adjusting it would describe a rollup that never happened.

### Why PC1 rather than the mean of the markers

Markers do not have to move as one block. On the cohort the shipped `EV markers (core)` panel comes from, PC1
explains **70.4%** of marker variance and **4 of the 18** markers (`SDCBP`, `ANXA2`, `ANXA6`, `CD81`)
load with the *opposite* sign to the other 14. A mean therefore partially cancels and blunts the
estimate. PC1 weights each marker by its contribution and handles the sign structure, and it transfers
to a panel whose dominant axis is driven by different members.

On that cohort the two scores correlate at $r = +0.951$, with PC1 giving the more conservative answer.

### Diagnostics and failure modes

`marker_normalization.csv` records the per-sample score and the per-marker loadings, so a run can be
judged rather than trusted. The Skyline tool plots both on the **QC Plots** tab — **Marker score**
(per-sample, grouped by the Group-by column) and **Marker loadings** (per-marker PC1 contribution) —
which is the fastest way to see the two failure modes below. What to look at:

| Signal | Meaning |
|---|---|
| **Fewer than 3 quantified markers** | Hard error, not a silent fallback. A score cannot be defined. |
| **PC1 variance explained < 40%** | Warning. The markers are not moving together, so the score is a weak summary of them. |
| **Score correlates with total ion current / loaded material** | Expected to a degree, and ambiguous: compatible with a residual technical effect *or* with the capture biology. Worth reporting, not worth panicking about. |
| **Score separates cases from controls** | The danger sign. That is pathology, not capture, and residualizing on it removes the finding. Set **Group-by** to the study condition and look at **Marker score**. See below. |
| **One marker carries most of the loading** | A panel in name only — the axis is really that one protein. Visible on **Marker loadings**, which titles with the largest marker's share and flags it above 50%. |

**The markers themselves stay in the outputs**, flagged `normalization_marker`. Their residual is near
zero by construction, so **exclude them from any result read off these files** — a test among them is
circular.

**Choosing a panel is the whole game.** The markers must be proportional to the amount of material
captured and *not* to the phenotype. This is why the shipped `Glomerulus` panel is weighted toward
structural proteins and deliberately excludes `NPHS1`/`NPHS2` (podocyte loss *is* the phenotype in most
glomerular disease) and `COL4A1`/`COL4A2` (ubiquitous basement membrane, so the score would track any
BM rather than the GBM). It is also why `Tubular contamination` ships as a **readout** for the Dynamic
Range plot and never as a normalizer: its abundance *is* the contamination, so normalizing to it would
remove the thing being measured.

### Relationship to published methods

The mechanism — factor-analyze a *designated* subset of features, then regress the leading factor out
of everything — is well precedented. The **intent** is where PRISM's use differs from the closest
published family, and that difference is the thing to keep in mind when reading those papers.

**Closest formal precedent: RUV (Remove Unwanted Variation).** RUV-2 restricts a factor analysis to
negative control genes and removes the resulting factors from the whole matrix (Gagnon-Bartsch & Speed,
2012); RUVSeq/RUVg is the widely used implementation (Risso et al., 2014), with an unsupervised variant
for when the factor of interest is unobserved (Jacob et al., 2016) and RUV-III adding technical
replicates to the control set (Molania et al., 2019). RUV has been benchmarked favorably on large
clinical MS proteomics cohorts (Dubois et al., 2022).

> **The key difference.** RUV's control genes are chosen because they are *unaffected by the biology* —
> spike-ins, negative controls, housekeepers — so the factor they estimate is meant to be purely
> technical. PRISM's markers are the opposite: chosen **because** they are biological, and specifically
> because their abundance is proportional to how much of the material of interest was captured. The
> axis removed here is therefore a biological-but-nuisance quantity (input amount), which puts the
> intent closer to tumor-purity or cell-composition adjustment than to RUV proper.
>
> RUV's own safeguard states PRISM's main risk exactly: control features must be *a priori* not
> differentially expressed with respect to the factor of interest. Any marker that also tracks the
> phenotype gets the finding regressed out along with the capture.

**PC1 of a feature set as a summary quantity.** "Eigengenes" — SVD components of an expression matrix,
with the ones judged to be artifact filtered out — go back to Alter, Brown & Botstein (2000). WGCNA's
*module eigengene* is literally PC1 of a gene set (Langfelder & Horvath, 2007, 2008), though it is used
as a summary and a covariate rather than to residualize the matrix.

**Unsupervised cousins** estimate the factor from *all* features rather than a chosen set: SVA (Leek &
Storey, 2007; Leek et al., 2012) and, in our own field, **EigenMS** (Karpievitch et al., 2009), which
adapts SVA to LC-MS proteomics with SVD on the residuals. scLVM (Buettner et al., 2015) infers a latent
factor from a known cell-cycle gene set and regresses it out — a latent-variable model rather than PCA,
but the same shape of idea, and the closest published match to "known marker set → one factor → remove".

**Two things PRISM does differently from RUV**, worth knowing if the single-factor version turns out
to be too blunt:

- RUV treats the number of removed factors $k$ as a tuning parameter with its own diagnostics. PRISM
  removes exactly one.
- RUV-III uses technical replicates as part of the control set. PRISM already tracks reference and QC
  injections and could do the same, but does not today.

**What was not found.** A literature search on **2026-08-29** (PubMed, via the `search_articles` /
`get_article_metadata` tools) did not turn up a paper doing precisely this: PC1 of a *curated EV or
glomerular marker panel*, OLS-residualized out of an LC-MS proteomics matrix. Searches covering EV
marker normalization, glomerular/LCM proteomics normalization, and podocyte-marker normalization
returned nothing of that shape. So the machinery is well precedented and this particular application of
it may not be — which is either a gap in the search or a small novelty. Treat it as "not found", not as
"does not exist", and re-check before claiming novelty in print.

### Implementation

| Piece | Location |
|---|---|
| Score and residualization | `dotnet/src/SkylinePrism.Core/Normalization/MarkerNormalization.cs` |
| Stage 5a driver (matching, flagging, CSV) | `dotnet/src/SkylinePrism.Core/Pipeline/MarkerNormalizeStage.cs` |
| Marker panels and matching | `dotnet/src/SkylinePrism.Core/Qc/ProteinListSet.cs` |
| Config keys | [`parameters.md`](parameters.md#marker_normalization--normalize-to-a-set-of-proteins-stage-5a) |

---

## Quality Control and Outlier Detection

### Sample Outlier Detection

Methods for identifying problematic samples:

| Method | Description |
|--------|-------------|
| `iqr` | Flag samples with median intensity outside 1.5×IQR |
| `zscore` | Flag samples with z-score > threshold |
| `pca` | Flag samples that are PCA outliers |

### Sample Outlier Actions

| Action | Description |
|--------|-------------|
| `flag` | Mark but include in analysis |
| `exclude` | Remove from analysis |
| `review` | Require manual review |

### QC Metrics Computed

- **Reference CV:** Coefficient of variation across reference samples per peptide
- **QC CV:** Coefficient of variation across QC samples per peptide
- **Median intensity:** Per-sample and per-peptide
- **Missing rate:** Fraction of zero/missing values
- **PCA coordinates:** First N principal components for visualization

### Peak Quality by Acquisition Order

A QC report section (`qc_report.peak_quality`, on by default) that asks which runs are degraded, or
simply different, using Skyline's own peak-quality columns rather than the abundances. Every other
plot in the report is per sample or per retention time; this one is in the order the runs were
acquired, so drift and one-off failures read as what they are.

**Inputs**, read from `merged_data/` each time the report is made:

| Metric | Level in the export | A precursor's value in a run |
|---|---|---|
| Shape Correlation | transition | median over its fragment rows |
| Retention Time | transition | median over its fragment rows |
| Fwhm | transition | median over its fragment rows |
| Isotope Dot Product | precursor | median over its rows (all carry one value) |

MS1 rows are left out of the fragment medians, by the same rule Stage 2 uses. Non-finite values are
dropped **before** the median: Skyline writes a missing shape correlation as NaN, and a median taken
over NaNs sorts them above every number - on a 96-run cohort that read the worst run's median shape
correlation as 0.81 instead of 0.66. Heavy and light forms of a peptide at one charge are one
precursor here, as they are in the rollup.

**The score.** For each precursor and each metric, every run's value becomes a robust z against that
precursor's own median across runs:

```
center = median of the precursor's finite values      (needs >= 3 runs)
scale  = MAD / 0.6745                                   (needs scale > 0)
z      = max(0, (center - x) / scale)                   shape correlation, isotope dot product
z      = |x - center| / scale                           retention time, FWHM
score  = sqrt(mean of z^2 over the metrics with a z)
```

Comparing each precursor with itself is what makes the metrics comparable across precursors. The
z is one-sided where only one direction is bad and two-sided where either is different. A metric with
too few runs, or a zero MAD, is left out for that precursor rather than divided by: on the same
cohort 40% of precursors had an identical isotope dot product in most runs (85% of those exactly 0,
no MS1 isotope match). A missing value is left out of that run's score, not imputed as a bad one.

**The plots.**

1. Each run's median score and the 10-90% range of its precursors' scores, in acquisition order and
   colored by sample type. Runs whose median exceeds **twice the cohort's median** (the median of the
   runs' medians) are labeled and listed in a table beside the cohort's typical values. The y axis is
   set by the medians, so a run whose worst precursors score far higher has its range run off the
   top.
2. The per-run median of each raw metric, stacked on one axis: shape correlation, isotope dot
   product, retention time minus each precursor's median, and FWHM over each precursor's median. The
   labeled runs are marked in every panel, so which metric moved is read straight down.

Run order is each replicate's earliest `Acquired Time`, ties broken by sample id - the same rule that
writes `run_order` into `sample_metadata.csv`. If any run lacks a time, the axis falls back to sample
order and says so.

**Why not MSstats+.** MSstats+ (Kohler et al., Nat Commun 2026) scores the same Skyline columns with
an isolation forest, which is random, and PRISM pins every reported quantity to a golden. This score
is written from its definition above, not translated from MSstats+'s code. On the 96-run Verapamil
cohort it labels the same two runs MSstats+'s anomaly scores single out - the two Internal Control
injections, at a median shape correlation of 0.66 against 0.82 for the cohort and eluting 0.12 min
early. MSstats+ also fits cumulative sums (CUSUM) of each metric in run order; there it carried one
outlying run's deviation into about ten following runs, so this section plots each run's own values
only.

**Precision and cost.** The per-run quantiles are read from fixed-width histograms (about 80 KB per
run, whatever the number of precursors), which agree with the exact quantiles to within one bin:
0.01 for the score, 0.001 for shape correlation, RT deviation (minutes) and the FWHM ratio, 0.0005
for the dot product. The ranges cover where a working run's values fall (score up to 40, RT
deviation within 4 min, FWHM ratio up to 4); a value outside them is kept exactly rather than
counted at the edge, so a run far off the cohort is reported as far off as it is. Measuring a 30-million-row cohort takes about 20 s, most of it DuckDB's grouped
median. Pinned by `dotnet/tests/fixtures/peak_quality/` (numpy and scipy).

## Ion Accounting

Run separately from the pipeline, by `prism ion-accounting -d <output-dir> -r <raw-dir>`. It reads the
instrument data files, which no other stage does, so it is neither part of `prism run` nor a config
section; results are cached and `prism qc -d` renders them.

### The question it answers

**Of the ions that actually reached the detector, what fraction did this analysis put a peptide
sequence to?** Reported at MS1 and at MS2 separately, per replicate and per acquisition cycle.

It is a coverage question, not a quantification one: nothing here feeds an abundance. What it tells you
is how much of the acquisition the target list explains, and where across the gradient it does not.

### Why no Skyline export can answer it

Two of the three quantities you would reach for are the wrong kind of number.

| Quantity | What it is | Why it fails as a denominator |
|---|---|---|
| `TicArea` | one value per replicate | MS1 by construction, and used only to scale samples against each other (`tic` normalization). On the committed cohort fixture, the *precursor* areas of 327 of 75,202 peptides alone come to 45.6% of it |
| summed per-scan TIC | a sum of **intensities** | an intensity is a rate; a peak `Area` is an intensity-time integral. Their ratio carries units of time and is not a fraction |
| `LC Peak Transition Ion Count` | genuinely ions | correct per transition, but Skyline computes it about 29x slower per row, and per-transition counts cannot be summed (see *The union*) |

So both halves are measured from the spectra, on the same walk, in the same unit.

### The unit

**A scan's reported intensity is a rate — ions per second — so a count of ions is**

$$\text{ions} = \Big(\sum_{p \in \text{peaks}} I_p\Big) \times t_{\text{inj}}$$

with $t_{\text{inj}}$ the scan's ion injection time **in seconds**. The `MS:1000927` cvParam is
specified in milliseconds, so the conversion is required and is a factor of 1000.

Two distinct errors live here, and both have been made in this codebase:

- **Dropping $t_{\text{inj}}$ entirely** leaves a rate. A rate summed over scans is not a count, and
  dividing an intensity-time integral by it is dimensionally meaningless. This is the error the
  removed MS2 signal accounting made.
- **Using milliseconds** makes every absolute total 1000x too large. This one **cannot be caught from
  the fraction**: both numerator and denominator carry the same weighting, so the ratio cancels
  exactly. It is caught only by per-scan plausibility against the AGC target — $3.7 \times 10^8$ ions
  in one MS1 scan is impossible, $3.7 \times 10^5$ is right — which is why `IonAccountingRecord`
  reports mean ions per scan alongside every total.

A scan with no injection time is **excluded from both totals** rather than given an invented weight:
weighting it 1 would count it as a full second of injection, roughly 141x a typical scan here. The
count of excluded scans is reported per file.

### Acquired

$$A_{\ell} = \sum_{s\,:\,\text{level}(s)=\ell} \Big(\sum_p I_{sp}\Big)\, t_{\text{inj},s}, \qquad \ell \in \{1, 2\}$$

Summed from the spectrum's **own peak array**, not from the `total ion current` cvParam. That cvParam
is the instrument's pre-centroiding total and includes signal absent from the centroided peak list, so
dividing a centroided numerator by it would understate the fraction by however much centroiding
removed. The reported total is accumulated separately and printed beside the computed one, so the gap
between them is visible rather than assumed - on the Thermo files measured here the two agree to the
four significant figures the log prints, at both levels, which says centroiding removed little on this
instrument and not that the distinction is unnecessary.

### Assigned: the union, not a sum

A peptide claims a **region of signal space** — an m/z extraction window over a retention-time span,
within one isolation window:

$$R = (\ell,\; w,\; [m_{\text{lo}}, m_{\text{hi}}],\; [t_{\text{start}}, t_{\text{stop}}])$$

At MS2, $w$ is the isolation window the precursor was fragmented in and $[m_{\text{lo}}, m_{\text{hi}}]$
is the product m/z ± the product tolerance. At MS1 there is no window — a survey scan covers the whole
range, so every MS1 claim competes with every other — and the window is the precursor m/z ± the
precursor tolerance, one claim per isotope.

**Summing over regions would double-count.** In a DIA isolation window, two co-isolated peptides whose
fragments fall within the extraction tolerance of each other extract the *same detector counts*.
Crediting both can push the assigned total past the acquired one, which is impossible. `ClaimedSignalIndex`
therefore merges the active claims into **disjoint** m/z ranges *before* reading any peak, so a peak
lying inside two peptides' windows is counted once — because there is only one detector reading of it.
Nothing has to detect or subtract an overlap afterwards.

For a spectrum $s$ at level $\ell$ in window $w$, with $\mathcal{M}_s$ the merged disjoint ranges of
the claims active at $t_s$:

$$\text{assigned}_s = \Big(\sum_{p\,:\,m_{sp} \in \mathcal{M}_s} I_{sp}\Big)\, t_{\text{inj},s}$$

Working from the spectrum rather than from peak areas also removes two corrections the area route
needed and could not always make: no background is subtracted from a spectrum, so none has to be added
back (Skyline's `Area` is background-subtracted and the `Background` column is not always exported);
and both sides end in the same unit, so $\text{assigned}/\text{acquired}$ is a genuine dimensionless
fraction.

**Cost.** A replicate claims on the order of half a million regions, far too many to test against every
scan. Scans within one isolation window arrive in retention-time order, so each (level, window) lane
keeps a cursor: claims open as their peak begins and close as it ends, and only the few hundred active
at that moment are merged, with the merged ranges rebuilt only when the active set changes. Measured on
a 4.44 GB Thermo file of 168,920 spectra: **1.0 s of 206.7 s** is masking 465,307 claimed regions
against every spectrum. The other 99.5% is decoding spectra, which is why this is a separate cached
step and not part of every run.

### Two numerators: quantified, and explained

The assigned total above is the signal in the transitions the **document carries** - typically six
fragments per precursor, the ones Skyline integrates. That answers *what is this quantification
standing on*. It is the wrong numerator for *how much of the acquisition can this peptide account
for at all*, because the ions Skyline does not quantify on are still the peptide's:

$$\text{explained} \;=\; \underbrace{\{b_i, y_i \text{ at } 1^+, 2^+\}}_{\text{capped at the precursor charge}} \;\cup\; \{\text{precursor } M, M{+}1, M{+}2\} \;\cup\; \underbrace{\text{quantified}}_{\text{the union half}}$$

Both totals are measured in the same walk over the file, against two `ClaimedSignalIndex` instances.
Masking is about 0.5% of a file's cost, so the second pass is roughly 1%; the cost is in building the
claims, of which there are roughly ten times as many.

**The union with the quantified set is not cosmetic.** Skyline sometimes integrates an ion this
enumeration does not produce - a 3+ fragment, a neutral loss - and without the union such a transition
would raise the quantified total and not the explained one, making explained < quantified, which is
impossible and reads as a defect. Unioning makes the nesting true by construction rather than by
hope; `IonAccountingRecord.ExplainedBelowAssigned` exists to catch it if it ever is not.

**Every sequence is reconciled against Skyline's own `Precursor Mz` first.** The residue and Unimod
tables are PRISM's, so a modification they cannot resolve would place a peptide's worth of m/z windows
on masses belonging to nothing - and then count another peptide's signal as this one's. There is no
safe fallback for a wrong mass, so an unresolvable precursor is **skipped and counted**, and the count
is reported per replicate. Validated against every distinct precursor of the committed cohort fixture:
385 of them, worst deviation 0.0022 ppm.

| claimed | not claimed | why |
|---|---|---|
| b and y, 1+ and 2+ | 3+ and higher fragments | a 2+ precursor cannot make one; the cap is the precursor's own charge |
| precursor M, M+1, M+2 | charge-reduced precursor | real in ETD-family activation, speculative for HCD |
| | neutral losses (water, ammonia) | needs a loss table per residue; not enumerated |
| | a-ions, c/z ions | not produced in quantity by HCD |

> [!CAUTION]
> **Heavy isotope labels are not handled, and the export does not carry them.** PRISM exports
> `Precursor.Peptide.ModifiedSequence` - the PEPTIDE-level sequence, structural modifications only -
> while an isotope label is a property of the PRECURSOR. On a document with heavy internal standards
> the light mass is computed, fails to reconcile against the row's heavy `Precursor Mz`, and the
> precursor is excluded. That is safe, and it is silent apart from the reconciliation count, which is
> why the count is reported. Closing it means exporting `Precursor.ModifiedSequenceUnimodIds`, which
> carries the label AND its position - the position being why the delta cannot simply be derived from
> `Precursor Mz`, since a +8 on the C-terminal K belongs to every y ion and no b ion.

**MS2 only.** At MS1 the theoretical claim IS the precursor isotope envelope Skyline already extracts,
so the two totals cannot differ and a second index would cost memory to draw a line on top of another.

**Not measured is not zero.** An export with no `Precursor Charge` column builds no theoretical claims
at all. `HasExplained` keeps that apart from a measured zero - which would say the peptides explain
nothing - and the plots and captions then render exactly as they did before the feature existed.

### Protein lists

Each selected list gets its own total, carried as a bit per list on the claim (`ListMask`) and
accumulated in the same pass. Lists **nest inside** the assigned total and may overlap each other: the
question is what portion of the signal a panel accounts for, not which panel owns a peptide. A region
claimed by two lists counts in full for both, and once for `assigned`.

### Cycles

A cycle opens at each MS1 scan and closes at the next, giving the four totals across the gradient. There
is deliberately no isolation-wrap fallback for an MS2-only file: ion accounting needs MS1 totals, so a
file with no MS1 has nothing to bound a cycle with, and one cycle spanning the run is the honest answer.

### What it refuses to do

| Situation | Behavior | Why |
|---|---|---|
| A computed fraction exceeds 1 | reported as `Exceeded`; callers refuse to draw it | impossible, so it means a defect — a unit mismatch, a scheme that does not match the acquisition, or claims merged too loosely. Clamping turns a visible bug into a plausible reading |
| Mean ions per scan outside $[1, 10^8]$ | flagged `IonScaleImplausible` | the only check that catches a unit error, since the fraction cancels it |
| An MS2 scan outside the isolation scheme | its ions are still counted as acquired; no claim can match | the scan did acquire ions. Counted per file, because a nonzero count means the scheme is wrong |
| A spectrum with a non-ascending m/z array | sorted before masking, and counted | the sweep is forward-only, so an unsorted array would silently under-count. Zero across all 39 files of one cohort; a few hundred in every file of another, on a different instrument |
| A file that cannot be read | that replicate has no denominator; it is not counted as zero | a zero would read as "acquired nothing", which is a measurement, not a failure |

### Caching

Written as `ion_accounting.parquet` and `ion_cycles.parquet` (plus `ion_accounting_lists.parquet` when
lists are selected), keyed on a settings string covering both tolerances, the isolation scheme, the
selected lists, and a fingerprint of the instrument files and `merged_data/`. Progress is saved after
every replicate, so an interrupted run keeps what it measured.

**A keyed cache is not necessarily a complete one.** `--max N` measures N replicates and writes a
perfectly valid file, so reuse is decided by which replicates the cache *covers*, never by the key
alone.

---

## References

1. Johnson WE, Li C, Rabinovic A (2007). Adjusting batch effects in microarray expression data using empirical Bayes methods. *Biostatistics* 8(1):118-127.

2. Cox J, Hein MY, Luber CA, Paron I, Nagaraj N, Mann M (2014). Accurate proteome-wide label-free quantification by delayed normalization and maximal peptide ratio extraction, termed MaxLFQ. *Molecular & Cellular Proteomics* 13(9):2513-2526.

3. Tukey JW (1977). Exploratory Data Analysis. Addison-Wesley.

4. Schwämmle V, León IR, Jensen ON (2013). Assessment and improvement of statistical tools for comparative proteomics analysis of sparse data sets with few experimental replicates. *Journal of Proteome Research* 12(9):4215-4224.

### Marker-protein normalization: prior art

Retrieved from PubMed on 2026-08-29. See
[Relationship to published methods](#relationship-to-published-methods) for what each one contributes.

5. Gagnon-Bartsch JA, Speed TP (2012). Using control genes to correct for unwanted variation in microarray data. *Biostatistics* 13(3):539-552. [doi:10.1093/biostatistics/kxr034](https://doi.org/10.1093/biostatistics/kxr034)

6. Risso D, Ngai J, Speed TP, Dudoit S (2014). Normalization of RNA-seq data using factor analysis of control genes or samples. *Nature Biotechnology* 32(9):896-902. [doi:10.1038/nbt.2931](https://doi.org/10.1038/nbt.2931)

7. Jacob L, Gagnon-Bartsch JA, Speed TP (2016). Correcting gene expression data when neither the unwanted variation nor the factor of interest are observed. *Biostatistics* 17(1):16-28. [doi:10.1093/biostatistics/kxv026](https://doi.org/10.1093/biostatistics/kxv026)

8. Molania R, Gagnon-Bartsch JA, Dobrovic A, Speed TP (2019). A new normalization for Nanostring nCounter gene expression data. *Nucleic Acids Research* 47(12):6073-6083. [doi:10.1093/nar/gkz433](https://doi.org/10.1093/nar/gkz433)

9. Alter O, Brown PO, Botstein D (2000). Singular value decomposition for genome-wide expression data processing and modeling. *PNAS* 97(18):10101-10106. [doi:10.1073/pnas.97.18.10101](https://doi.org/10.1073/pnas.97.18.10101)

10. Langfelder P, Horvath S (2007). Eigengene networks for studying the relationships between co-expression modules. *BMC Systems Biology* 1:54. [doi:10.1186/1752-0509-1-54](https://doi.org/10.1186/1752-0509-1-54)

11. Langfelder P, Horvath S (2008). WGCNA: an R package for weighted correlation network analysis. *BMC Bioinformatics* 9:559. [doi:10.1186/1471-2105-9-559](https://doi.org/10.1186/1471-2105-9-559)

12. Leek JT, Storey JD (2007). Capturing heterogeneity in gene expression studies by surrogate variable analysis. *PLoS Genetics* 3(9):1724-1735. [doi:10.1371/journal.pgen.0030161](https://doi.org/10.1371/journal.pgen.0030161)

13. Leek JT, Johnson WE, Parker HS, Jaffe AE, Storey JD (2012). The sva package for removing batch effects and other unwanted variation in high-throughput experiments. *Bioinformatics* 28(6):882-883. [doi:10.1093/bioinformatics/bts034](https://doi.org/10.1093/bioinformatics/bts034)

14. Karpievitch YV, Taverner T, Adkins JN, Callister SJ, Anderson GA, Smith RD, Dabney AR (2009). Normalization of peak intensities in bottom-up MS-based proteomics using singular value decomposition. *Bioinformatics* 25(19):2573-2580. [doi:10.1093/bioinformatics/btp426](https://doi.org/10.1093/bioinformatics/btp426)

15. Buettner F, Natarajan KN, Casale FP, Proserpio V, Scialdone A, Theis FJ, Teichmann SA, Marioni JC, Stegle O (2015). Computational analysis of cell-to-cell heterogeneity in single-cell RNA-sequencing data reveals hidden subpopulations of cells. *Nature Biotechnology* 33(2):155-160. [doi:10.1038/nbt.3102](https://doi.org/10.1038/nbt.3102)

16. Dubois E, Núñez Galindo A, Dayon L, Cominetti O (2022). Assessing normalization methods in mass spectrometry-based proteome profiling of clinical samples. *Biosystems* 215-216:104661. [doi:10.1016/j.biosystems.2022.104661](https://doi.org/10.1016/j.biosystems.2022.104661)
