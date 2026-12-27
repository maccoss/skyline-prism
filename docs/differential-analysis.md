# Differential analysis

The Skyline tool's **Differential** pane runs a limma empirical-Bayes moderated-t contrast on a
PRISM output directory: protein or peptide level, two groups from any metadata column, including one joined from a separate table,
optional covariate adjustment, and a choice of empirical-Bayes variance prior. The statistics live
in `SkylinePrism.Core.DifferentialAnalysis` and are reachable without the GUI.

The **default prior is chosen by level.** On the protein-level matrix, which carries each protein's
peptide count, it is **limma-trend-intensity-n-peptides**: limma's `trend=TRUE` with log peptide
count as a second covariate. On the peptide-level matrix, which has no peptide counts, it is
**limma-trend**: limma's `trend=TRUE` alone, an intensity-dependent prior. Both curves are fitted to
the contrast's own residuals. The run names the prior it used. `proteomics-toolkit` uses the same
names and chooses its default the same way, and both tools are pinned to one R limma golden. On
the same matrix a default run gives the same p-values in either tool - from toolkit 26.9.0 with no
setting at all (see "PRISM, `proteomics-toolkit` and limma").

Up to dotnet-v26.28.0 the default was the lab's intensity trend, `VariancePriors.IntensityTrend`,
the same estimator as `proteomics-toolkit`'s `moderation="intensity-trend"` and pinned to it by
`intensity_trend.json` and `toolkit_end_to_end.json`. dotnet-v26.29.0 replaced it with limma-trend
at both levels, and the release after that gave protein level the peptide count too. The intensity
trend is deprecated and kept to reproduce earlier results, for the reason in "Why limma-trend
replaced the intensity trend" below. It and limma-trend are not the same estimator despite the
names.

## What each quantity is held to

Every component with a published reference implementation is pinned to it by committed goldens in
`dotnet/tests/fixtures/differential/`, regenerable with
`uv run dotnet/tests/fixtures/differential/generate.py`. See that directory's README for the
per-quantity reference table and for the tolerances, which are not uniform and are not arbitrary.

In summary: BH, Fisher exact, the polygamma functions and OLS agree with scipy/statsmodels/numpy to
around 1e-13 or better; `squeezeVar` and everything downstream of it agrees with inmoose to 1e-9,
which is the precision limma's own Newton solve for the prior degrees of freedom delivers.

## What the pane can run

Three orthogonal choices - a **design**, a **test**, and (for the moderated t alone) a **variance
prior** - which is how `proteomics-toolkit` models it too.

| Design | Test | Reference |
|---|---|---|
| unpaired | moderated t | lstsq + `squeezeVar`, composed as limma composes them |
| unpaired | Welch t / Student t | `scipy.stats.ttest_ind(equal_var=False/True)` |
| unpaired | Mann-Whitney U | `scipy.stats.mannwhitneyu(method="asymptotic")` |
| paired | moderated t | the same composition over `[1, group, subject dummies]` |
| paired | paired t | `scipy.stats.ttest_rel` |
| paired | Wilcoxon signed-rank | `scipy.stats.wilcoxon(method="asymptotic")` |
| blocked by subject | moderated t | R `limma::duplicateCorrelation` + `lmFit(block=, correlation=)` + `eBayes` |
| trend, independent | moderated t | the same composition over `[1, x]` |
| trend, within subject | moderated t | the same composition over `[1, x, subject dummies]` |
| group by trend interaction | moderated t | inmoose `lmFit` + `eBayes` on `~ group * x`; with a subject, R `limma::duplicateCorrelation` + `lmFit(block=, correlation=)` + `eBayes` |

Detection (the peptide on/off view) follows the design too: Fisher exact unpaired, McNemar's exact
test paired (`statsmodels.stats.contingency_tables.mcnemar(exact=True)`), and the Firth-penalized LRT
when covariates are set — the last being unpaired whatever the design, since a paired adjusted binary
outcome needs conditional logistic regression, which is not implemented. Under the blocked design
detection has no counterpart: it runs Fisher (or Firth) on samples and says that its p-values do not
account for subjects sampled more than once. Under the interaction design detection does not
apply at all: it compares how often a feature is seen in two groups, and has no way to ask whether
that changes differently along an axis.

Variance priors: **global** (Smyth 2004), **limma-trend** (`trend=TRUE`, the default at peptide
level), **limma-trend-intensity-n-peptides** (limma-trend plus peptide count, the default at protein
level, protein level only - see "At protein level: intensity and peptide count" below), **peptide
count** (DEqMS, protein level only, pinned to the toolkit's `_fit_count_dependent_prior`), and
**intensity trend** (deprecated - see below). The intensity trend and both limma-trend priors
estimate the prior *degrees of freedom* around their trend. The peptide-count prior keeps limma's global value, as DEqMS does, and
is used exactly as DEqMS defines it: limma with a prior scale that follows peptide count. It is not
calibrated to the residuals the way the intensity trend is (below), because that would be a different
method under DEqMS's name. The
intensity trend's shape can be fitted on the run's QC and reference replicates instead of on the
contrast groups.

Multiple-testing corrections: Benjamini-Hochberg, Benjamini-Yekutieli, Holm, Bonferroni, none - all
pinned to `statsmodels multipletests`, and all keeping PRISM's own NaN policy (a NaN passes through and
does not count toward *m*, where statsmodels returns all-NaN).

### Two things the rank tests do not do

**Neither implements an exact permutation distribution.** scipy's `method="auto"` uses one below n = 9
for Mann-Whitney and up to n = 50 for Wilcoxon; PRISM always uses the normal approximation with a tie
correction, so on a small group its p-value differs from a default-argument scipy run. The goldens pin
`method="asymptotic"` rather than encode a branch PRISM does not have.

**scipy's two rank tests disagree about the continuity correction** - `mannwhitneyu` applies one by
default, `wilcoxon` does not - and PRISM follows each one's own convention. Copying either to the other
shifts every p-value in that test by 10-20%, which is how this was found.

### A trend reports a change across a range, not a slope

The slope coefficient is in log2 **per unit of x**, so a threshold on it would mean something
different for a column measured in days than for the same column in hours. PRISM therefore reports
`slope x (x_max - x_min)` - the modeled change across the range actually measured - and the volcano's
x-axis is that quantity, labeled with the span. The raw slope is `log2fc / span`, and the span is in
`DifferentialResult.TrendRange` and in the CLI's CSV header.

This is a strict generalization, not a separate convention: code a two-level grouping as `x = 0` and
`x = 1` and the span is 1, so the reported change **is** the log2 fold change and the moderated t is
the same test. `TrendGeneralizesTheTwoArmContrastTests` pins both halves - the reduction to the
two-arm contrast, and the fact that rescaling the column (weeks to days) moves neither the reported
effect nor any p-value.

### Repeated measures need the subject block

**Trend, independent** treats every sample as its own observation. If the same subject contributes
several samples that is wrong: samples within a subject are correlated, the standard error is
understated, and the test reports more hits than the data support. Use **Trend, within subject** and
give it the subject column.

How much it matters is not a rounding difference. On the committed `trend.json` fixture - subjects
about two log2 units apart, a real slope of 0.09 per unit - the leading feature fits to
**t = 9.51, p = 1.8e-21** with the subject block and **t = 0.86, p = 0.39** without it. The naive fit
is stored in the fixture beside the correct one so the two designs cannot quietly become the same.

Like the paired design this is a **fixed** subject effect, not a random intercept. On a balanced
design the two give very similar slopes; they diverge on unbalanced designs, on missing timepoints,
and when a random *slope* per subject is wanted. A mixed model is a different estimator and is not
implemented.

A subject with fewer than two **distinct** trend values - one sample, or several all at the same
timepoint - carries no within-subject slope while still costing a parameter, so it is excluded and
counted in the status line. Covariates constant within every subject (sex, genotype, birth year) are
dropped for the same reason they are under a paired design: a within-subject slope cannot estimate a
between-subject effect.

### Why limma-trend replaced the intensity trend

Up to dotnet-v26.28.0 the default was the intensity trend with its shape taken from
the QC and reference pools (next section). Its overall false-positive rate was right - about 5% of null
p-values below 0.05 - but split by intensity it was not: optimistic for bright features and
conservative for dim ones, the two cancelling in the average. The calibration work in the next section
was all measured overall, which is how it went unseen.

The cause is the curve's shape. On the log2 scale the moderated t works on, a feature's variance is
roughly (CV / ln 2)^2. The pools carry technical noise only: its absolute SD rises with intensity
(shot noise goes as about the square root of the signal), so its CV - the log-scale noise - falls,
towards a floor set by multiplicative sources such as injection and integration. Study samples add
biological variation, which is multiplicative - a roughly constant CV - and so close to flat on the
log scale. One scale factor cannot fit a falling curve to a flatter one: scaled to fit on average, the
pool curve sits too low at high intensity and too high at low. The mismatch also roughly halves the
fitted prior df, so the prior moderates less and the test loses power. limma-trend has no source to
get wrong: it fits its curve to the contrast's own residual variances, so it follows whatever mix of
technical and biological variance the design leaves.

The share of null p-values below 0.05 in the dimmest and brightest fifth of features (a calibrated
test gives 5% in both), from random-label nulls - splits, label swaps within subject, or weeks
shuffled within subject:

| Data, design | intensity trend from pools | from design groups | limma-trend |
|---|---|---|---|
| `cohort` fixture (327 peptides), unpaired 3 vs 3 | 2.4% -> 8.9% | 6.2% -> 4.7% | 5.0% -> 5.3% |
| `cohort` fixture, between-subject trend, 10 samples | 3.5% -> 8.0% | n/a | 5.2% -> 6.0% |
| Verapamil serum (3,595 proteins), paired week 0 vs 12 | 4.6% -> 7.0% | 6.1% -> 3.7% | 5.2% -> 5.6% |
| Verapamil, within-subject trend over weeks 0-12 | 5.0% -> 6.2% | n/a | 5.2% -> 5.7% |
| Verapamil, unpaired 5 vs 5 (week-0 samples) | 3.8% -> 6.9% | 5.0% -> 4.5% | 4.7% -> 5.1% |
| simulated, paired, 6 subjects | 2.1% -> 9.4% | 9.2% -> 2.7% | 5.1% -> 5.3% |

The design-group shape is no fix: in a paired design the groups carry the between-subject spread that
the subject block removes, so it tilts the other way, and a trend design has no groups at all. Where a
paired or within-subject design's residual really is technical only - repeat draws from a person that
differ only by measurement - the pool shape is right, and simulation shows it flat at 5% there; real
people vary from visit to visit, and the Verapamil rows show it.

Power, simulated at BH 5% with a two-fold effect in 10% of features: the pool-shaped prior found 52%
of true effects against limma-trend's 71% (unpaired 5 vs 5; 30% against 58% of the dim ones), and 89%
against 95% (paired, 6 subjects), with its false hits piled on bright features. limma-trend matched
the best of everything tested in every design and size (100 to 3,000 features), including a prototype
that kept the pool curve and added a fitted flat floor.

The intensity trend is still available - `--prior intensity-trend`, or **Intensity trend, toolkit
(deprecated)** in the pane - so an earlier result can be reproduced. A recorded command always names
its prior, so one recorded before the change reproduces as it ran. Every result that uses it says it
is deprecated. `proteomics-toolkit` deprecated it too, in its 26.9.0, with the same measurements.

### At protein level: intensity and peptide count

limma-trend cannot see peptide counts, and at protein level variance depends on them: a protein's
measurement noise averages down over its peptides, while its biology does not. At the same
intensity, a one-peptide protein's residual variance on the Verapamil serum cohort was 2.3-2.9 times
a four-peptide protein's, leveling off at about 0.6-0.7 times from ten peptides on, where biology
dominates. So limma-trend tilts by peptide count: optimistic for proteins with few peptides,
conservative for proteins with many. DEqMS (`peptide-count`) is the mirror image: it uses the count
and not the intensity, and tilts by intensity.

**limma-trend-intensity-n-peptides** uses both. Each protein's bias-corrected log residual variance
is regressed on limma-trend's natural spline of mean log2 expression plus a natural spline of log
peptide count. The count spline has one interior knot, at the median. It is a straight line in log
count when the counts take only two values, or when more than half the proteins share the smallest
or largest count, which puts the knot on the boundary - where R's `ns()` refuses outright, so the
straight line is a convention the two tools share, pinned by the golden's
`protein_median_on_boundary` case. The prior df is then estimated around the
combined curve by limma's trigamma inversion. Everything is fitted to the contrast's own residuals,
as for limma-trend, so it needs no QC or reference samples and assumes nothing about how fast
variance falls with peptide count.

The share of null p-values below 0.05 (a calibrated test gives 5% everywhere), in the dimmest and
brightest fifth of proteins and from the fewest to the most peptides. These were measured with
`proteomics-toolkit`, whose numbers PRISM reproduces (below). The simulation is protein-level, with
peptide counts log-uniform from 1 to 64 and technical variance divided by the count. Six draws of
2,000 proteins, so a fifth's 5% has a binomial sd of 0.44 points. The serum rows are random-label
nulls on the Verapamil cohort's 3,595 protein groups (median 4 peptides; 23% have one), 40
permutations each, with peptide count in bins (1 to 10 or more) because so many proteins tie at one.

| Data, design, prior | intensity: dimmest -> brightest | peptides: fewest -> most | prior df |
|---|---|---|---|
| simulated, unpaired 5 vs 5, limma-trend | 4.8% -> 4.7% | 7.8% -> 2.6% | 6.3 |
| same, peptide-count | 6.8% -> 3.1% | 4.6% -> 4.1% | 4.7 |
| same, limma-trend-intensity-n-peptides | 4.4% -> 4.8% | 4.3% -> 4.9% | 10.0 |
| simulated, paired, 6 subjects, limma-trend | 5.7% -> 4.4% | 9.0% -> 2.3% | 5.1 |
| same, peptide-count | 8.8% -> 1.5% | 4.8% -> 4.3% | 3.5 |
| same, limma-trend-intensity-n-peptides | 5.7% -> 4.1% | 4.9% -> 5.0% | 10.3 |
| Verapamil, unpaired 5 vs 5, limma-trend | 5.0% -> 4.7% | 6.9% -> 3.0% | 3.4 |
| same, peptide-count | 5.5% -> 3.8% | 3.9% -> 3.9% | 2.6 |
| same, limma-trend-intensity-n-peptides | 4.9% -> 4.9% | 4.4% -> 4.2% | 5.2 |
| Verapamil, paired week 0 vs 12, limma-trend | 5.0% -> 4.6% | 6.8% -> 3.1% | 4.2 |
| same, peptide-count | 5.5% -> 3.0% | 3.8% -> 4.0% | 2.5 |
| same, limma-trend-intensity-n-peptides | 4.9% -> 4.6% | 4.3% -> 4.2% | 6.7 |

The serum rows' uncertainty is the spread across permutations, which share the cohort's proteins:
0.1-0.3 points per bin unpaired and up to 0.7 paired. On a second cohort (4,657 protein groups, 35
subjects sampled twice, two PRISM outputs of the same data), designs of 5 vs 5 and of 6 pairs
showed the same: limma-trend's one-peptide rate exceeded its ten-or-more rate by 4.0-5.0 points,
limma-trend-intensity-n-peptides's by -2.6 to +1.1 (standard errors 0.3-1.6). With all 35
subjects, neither tilted: with 33-34 residual df the prior barely matters.

It matters most in small designs, where the prior carries more of each protein's variance. In
spike-ins (one protein in ten shifted, Benjamini-Hochberg at 5%) it found 28.0% of two-fold
effects against limma-trend's 23.0% on the serum cohort, unpaired 5 vs 5, and 16.5% against
12.9% on the second cohort. The gain is in well-covered proteins (ten or more peptides: 55.0%
against 40.5%), and one-peptide proteins give some up (2.9% against 7.9%). Those are the proteins
where limma-trend's null rate was 6.9%, so part of what it found there was false. Expect fewer hits
among single-peptide proteins and more among well-covered ones.

**Protein level only, and enforced.** A peptide has no peptide count, so this prior - and
`peptide-count`, the other one that uses the count - refuses, with a message saying why, unless every
row is one protein with the number of peptides it was rolled up from. It stops when there are no
peptide counts (only `corrected_proteins.parquet` carries `n_peptides`), when any count is missing,
not a whole number or below 1, when every protein has the same count (what a peptide-level table
looks like), and when a feature id repeats. Named, it also refuses when too few proteins have a
usable residual variance to fit both covariates. As the default it then uses limma-trend and says
so in the run's messages; it never falls back without saying. Up to dotnet-v26.29.0 `peptide-count`
without usable counts ran the global prior instead, with a message; it now refuses, as the toolkit
does, because a substituted prior gives different p-values under the requested prior's name.

`ProteinLevelCounts` makes the checks and `EmpiricalBayes.SqueezeVarTrend` fits the prior.
`limma_trend_intensity_n_peptides.json` pins it to R limma 3.66.0, and
`LimmaTrendIntensityNPeptidesTests` holds it within 3.5-6.5% in every intensity and every
peptide-count fifth of a simulated protein-level null, where limma-trend tilts by count (7.7% of null
p-values below 0.05 in the fewest-peptide fifth, 3.0% in the most).

### The intensity prior: shape from the controls, level and weight from the design

This section describes the deprecated intensity trend - the default up to dotnet-v26.28.0.

A moderated t replaces each protein's own variance estimate, which is noisy with few samples, by a
weighted average of that estimate and a prior:

```
posterior variance = (d0 * prior + residual df * residual variance) / (d0 + residual df)
```

The prior has a **scale**, the variance expected for a protein at that intensity, and a **weight**,
`d0`, which says how far to trust that scale over the protein's own estimate. The intensity prior
builds them in two steps:

1. **Shape.** A LOWESS of log(within-group variance) on log(within-group mean intensity) says how
   noise changes with intensity: low-abundance proteins are noisier. By default it is fitted on the
   run's **QC and reference injections** whenever there are two or more of a control type, because
   they trace that dependence without any biology in the way. Otherwise it is fitted on the
   contrast's two arms. **Fit prior on controls** in the pane, `--prior-from-controls` /
   `--prior-from-groups` on the command line. The controls need not be in the design: they are
   selected from the full matrix, so QC injections with no timepoint are dropped from a trend's
   design and still give its prior a shape.
2. **Level and weight.** The trend is multiplied by one factor, and `d0` is estimated at the same
   time, both from the design's own residual variances. This is limma's `fitFDist` with the trend as
   a known covariate offset: Smyth's method of moments on `residual variance / trend`. The CLI, the
   CSV header and the quant report print the factor, for example
   `prior: intensity trend from the controls, scaled x2.01 to these residuals; prior df 3.2`.

Step 2 exists because no source of groups measures the noise a design is tested against:

- **Control pools** carry instrument and processing noise only. A study residual also carries
  biology: person-to-person spread in an unpaired design, and week-to-week variation within a person
  in a paired one. Their trend sits too **low**. On the Verapamil serum cohort, the residuals ran
  about 2x above the controls' trend, even within subject.
- **Design groups under a paired or within-subject model** contain the between-subject spread that
  the model's subject block removes. Their trend sits too **high**: about 0.7x on the same cohort.
- **Small groups** bias any trend low. A LOWESS fits the mean of log variance, and the log of a
  chi-square draw averages below the log of its mean: a factor of 0.81 at six samples per group,
  0.28 at two.

**Up to dotnet-v26.27.0 there was no step 2,** and neither was there in `proteomics-toolkit` before
v26.8.0. The trend was used at its source's level, and `d0` was estimated separately from the
residuals around their own global mean - a weight measured against one level and applied to another.
The argument for the controls was that a prior fitted on design groups "describes measurement noise
plus that biology and shrinks genuine effects toward nothing". That argument had it backwards for
any comparison between people. The spread within a group is the error a between-group effect is
tested against, not the effect itself. A prior that leaves it out makes every test optimistic. When
`d0` came out large, the posterior variance was the controls' technical variance outright.

How far off it was, as the share of null p-values below 0.05 (a calibrated test gives 5%):

| Null test | Prior shape from | Before | After |
|---|---|---|---|
| **Simulated**, 2,000 features, 5 seeds | | | |
| unpaired 6 vs 6 | control pools | 40% | 4.9% |
| unpaired 6 vs 6 | design groups | 7.4% | 5.0% |
| paired, 6 subjects | control pools | 18.5% | 4.7% |
| paired, 6 subjects | design groups | 0.17% | 5.1% |
| **Verapamil serum cohort**, 3,595 proteins, 40 permutations | | | |
| unpaired 5 vs 5 (random split of week 0) | controls | 6.1% | 4.6% |
| unpaired 5 vs 5 | design groups | 4.5% | 4.5% |
| paired week 0 vs 12 (labels flipped within subject) | controls | 7.0% | 5.8% |
| paired week 0 vs 12 | design groups | 4.4% | 5.5% |
| trend over weeks 0-12 (shuffled within subject) | controls | 5.1% | 4.8% |
| trend over weeks 0-12 | design groups (one per week)\* | 4.5% | 4.8% |
| trend, random weeks on the week-0 samples (between-subject) | controls | 6.3% | 4.8% |
| trend, random weeks on the week-0 samples | design groups (one per week)\* | 6.2% | 4.8% |

\* Measured with the toolkit, which groups a trend's samples by timepoint. PRISM has no groups for
a trend design and uses the global prior there unless the run has controls.

Both paired rows stay slightly above 5% after the change (5.5-5.8%), under either source. That
residue is not explained by the prior, and it is not investigated here.

The real cohort's prior weight is small (`d0` about 2.5 against 9 to 39 residual df), which is why
its errors were modest. The simulations have a large `d0`, which is where the old estimator failed
badly. The simulations are in `proteomics-toolkit`'s `tests/test_statistical_analysis.py`
(`TestTrendCalibration`).

On the real result this was checked against, the one finding survives: CHGA's within-subject trend
over weeks 0-12 goes from p = 5.3e-7 (adjusted 0.0019) to p = 1.0e-6 (adjusted 0.0036), and it is
still the only protein below FDR 0.05.

**What changes for an existing result.** P-values move, in a direction set by the design and the
source. A control-sourced prior gets less optimistic. A paired or within-subject analysis on design
groups gets more powerful. An unpaired analysis on design groups barely moves. Two results are not
comparable unless they used the same prior source and the same version, which is why the source and
the factor are printed everywhere the prior is.

Controls are found by looking up `sample_type` against a fixed vocabulary - Skyline's **Standard**
and **Quality Control**, plus PRISM's own `reference` and `qc`. A run whose replicates are all
Unknown therefore has no control set: the pane **grays** the option rather than hiding it, and its
tooltip says the shape then comes from the contrast groups. Up to dotnet-v26.28.0 it also suggested
setting those sample types in the Skyline document; it no longer does, because the pool shape is what
the deprecation is about. `proteomics-toolkit` can name any metadata column
here; PRISM deliberately does not, because the prior source changes every p-value and a free-text
picker invites pointing it at something that is not a set of technical replicates. See the note in
`CLAUDE.md`.

A trend design has no design groups at all, so forcing `--prior-from-groups` there falls back to the
global prior with a message. With controls present - the ordinary case - the intensity trend is
available on a trend design like any other.

### Covariate types: a column of numbers is not always a number

A covariate enters the design one of two ways: **numeric**, as one mean-centered column (a
straight-line effect of its value), or **categorical**, as one indicator per level after the first
(a separate shift per level). Up to dotnet-v26.28.0 every column whose values all parsed as numbers
was numeric. That made an integer-coded subject ID a straight-line effect of an arbitrary ID number,
and an integer-coded batch with three or more levels a linear trend across batches - both fitted
with no word to the user. On a 63-sample longitudinal cohort, "adjusting" a sex contrast for patient
IDs 1-15 this way changed the hit list from 86 peptides to 78, only 32 of them shared.

The default is now (`CovariateTyping.Infer`):

- text values: categorical;
- whole numbers that repeat across samples, where the column name contains one of the whole words
  patient, subject, participant, individual, donor, animal, mouse, id, batch, plate, site, center,
  cohort, group, cycle, set or run (split on spaces, punctuation, case changes and letter-digit
  boundaries, so `File set` and `PatientID` match and `Onset` and `Dataset` do not): categorical.
  The values have to look like labels as well: `Patient age` in decimals and `Run order` (1, 2, 3,
  ... never repeating) stay numeric. A whole-number measurement that does repeat under such a name,
  such as `Patient age` in whole years recorded once per patient, still comes out categorical, and
  its row in the pane says so and switches it;
- any other numbers: numeric (age, a clinical score, a dose, a visit number, years from diagnosis).

There is deliberately no rule on the number of distinct values. With one - at most ten whole numbers
made a column categorical - an integer age, a run order or a dose became a factor in a small cohort:
eight subjects' ages were eight levels, dropped as nested in the groups, or partly nested, leaving
the contrast estimated from the few subjects who shared an age. Whether such a column was fitted at
all then depended on how many subjects the study happened to have.

The type is shown and can be overridden: in the pane, as a Numeric | Categorical toggle on each
ticked Adjust-for column, which also shows before the run what the design will do with that column
(`Differential.CovariateNotes`, the same builder the run uses); on the command line, `--covariate-type COLUMN=numeric|categorical`. Results name each covariate with the type it was
fitted as (`adjusted for Patient (categorical)`), `quant_parameters` records `covariate_types`, and
a recorded command carries `--covariate-type` for every covariate, so a later change to this rule
cannot make it fit a different model.

A blank value, and one written exactly as `#N/A`, `N/A`, `n/a`, `NA`, `#NA`, `NULL`, `null`, `NaN` or
`Infinity`, is missing (case matters: `Na`, sodium, is a value), for text columns as well as numbers (so a numeric column whose QC pools hold `#N/A` stays numeric); a covariate missing in a selected sample is skipped, and the result says so. (A blank in a
text column used to be a level of its own.)

When a categorical covariate's levels use up the residual degrees of freedom, the refusal names it
and how many design columns it takes.

Three consequences are reported on the result, and noted in the pane before the run, rather than
left to a rank-deficiency error or to nothing:

- **A categorical covariate nested in the groups** - every value in one arm only, as a patient ID is
  under a sex contrast - would absorb the contrast as a fixed effect, so it is dropped and named. A
  fixed covariate cannot account for a subject's repeated samples in a between-subject contrast.
- **A categorical covariate partly confounded with the groups** - some of its values in one arm only -
  can be fitted, and is. But each such value's indicator absorbs its samples' mean, so those samples
  do not inform the contrast, which is estimated only from the samples whose value occurs in both
  arms. The note names the values and counts the samples.
- **A column forced numeric although its inferred type is categorical** - its name and its repeating
  whole numbers say it labels groups - is fitted as asked, with a warning. A column inferred numeric
  gets no warning, whatever its name.

### Between subjects, with repeated samples: the blocked design

**Blocked by subject** (`--design blocked --subject COL`) is for a two-arm contrast whose groups are
constant within a subject - sex, onset site, a decline category - when subjects were sampled more
than once. Neither of the other two-arm designs is right there:

- **Unpaired** counts each of a subject's samples as independent evidence. Samples from one person
  are correlated, so the standard error is understated and the test reports more hits than the data
  support.
- **Paired** (a fixed subject block) cannot be fitted at all: the subject is nested in the group,
  so the block absorbs the contrast.

The blocked design models a subject's samples as correlated. It is limma's approach (Smyth, Michaud
& Scott 2005, *Bioinformatics* 21(9):2067-2075): one intra-subject correlation, shared by every
feature, estimated as the 15%-trimmed mean on the atanh scale of each feature's REML estimate
(`duplicateCorrelation`). Each feature is then fitted by generalized least squares at that
correlation (`lmFit(block=, correlation=)`) and moderated as usual, under any of the priors. The
result names the correlation and counts subjects as well as samples per arm, because the subjects are
what a between-subject contrast has to work with.

It is pinned to R's limma by `blocked.json`, generated by `generate_blocked.R` (inmoose has neither
function). PRISM replays statmod's REML iterations step for step - including the 20-iteration cap
and 1e-6 stopping rule limma passes it, which leave limma short of the REML optimum by up to 2.4e-3
on the atanh scale - so the per-feature correlations agree with limma's to about 4e-14 and
everything downstream to about 1e-12. On a 7,602-peptide, 63-sample, 15-patient ALS CSF cohort
(sex, F vs M, global prior) the whole result agreed with limma to 2e-14 on log2FC and 5e-12 on p,
at a correlation of 0.441. That cohort is not committed; the comparison is, as
`dotnet/tests/fixtures/differential/check_blocked_cohort.py`, and repeats on any PRISM output
directory and subject column (see the fixture README).

On simulated null data with a correlation of 0.5 and 3-6 samples per subject, the blocked design's
false-positive rate at 0.05 was 4.3% where the unpaired one's was 22.8%
(`BlockedDesignTests.UnderTheNull_BlockedHoldsItsFalsePositiveRate_AndUnpairedDoesNot`).

What it is not:

- **Not a per-feature mixed model.** One correlation serves every feature, and that has a cost.
  Hoffman & Roussos 2021 (dream, *Bioinformatics* 37(2):192-201,
  [doi:10.1093/bioinformatics/btaa687](https://doi.org/10.1093/bioinformatics/btaa687)) report a
  slight increase in `duplicateCorrelation`'s type I error at larger sample sizes in their
  simulations, and point out that a feature whose own intra-subject correlation is above the shared
  one is under-corrected, which raises its false-positive rate. They also show that methods which
  ignore the correlation do not control the false-positive rate at all. `proteomics-toolkit`'s mixed
  model (a per-feature `statsmodels` `mixedlm`) is a per-feature estimator of that other kind, and
  the two are not expected to agree.
- **The intensity-trend prior on a blocked fit has no external golden.** limma has no intensity
  trend and the toolkit has no blocked fit. The prior's shape comes from the controls (or design
  groups) as always, and its level and `d0` are calibrated to the GLS residual variances by the same
  step `toolkit_end_to_end.json` pins; the GLS itself is pinned by `blocked.json`.
- **Two-arm only.** A trend with a subject block is not offered. Time by group with a subject block
  is: the interaction design below, whose GLS is pinned by `blocked.json`'s `time_by_group` case.
- Samples with no subject are left out and counted. A run where no subject has two samples is the
  unpaired fit, at a correlation of 0, and says so.
- Each arm needs at least two subjects (`--min-per-group`), however many samples it holds. Between
  subjects the subjects are the replicates, and with one subject per arm the subject indicators are
  the group column itself: `duplicateCorrelation` then answers 0, and the "blocked" fit would be the
  unpaired one under another name. It is refused instead, with each arm's subject count.

### Do two groups change differently? The interaction design

**Group by trend interaction** (`--design interaction`) asks whether two arms change DIFFERENTLY
along a numeric axis - whether pregnant animals' plasma changes over the days to whelping in a way
pseudopregnant animals' does not. Each feature is fitted as

```
log2 ~ 1 + group + x + group:x  (+ any --adjust-for covariates)
```

with `x` the `--trend-over` axis (any axis a trend takes, including one read out of a text column),
`group` from `--group-by` with `-a` as the reference arm, and the `group:x` coefficient - the
difference between the two arms' slopes - tested with the moderated t under any of the priors, then
corrected as usual.

**The effect is the difference in modeled change across the observed range**: the coefficient times
the span of `x` over the samples used, in log2 units, exactly as a trend reports a slope. So
`--min-log2fc 1` means "one arm's modeled change across the range differs from the other's by at
least two-fold", whatever units the axis is in. **Positive means B rises faster than A** (or falls
more slowly). `differential.csv`'s first line states the arms, the axis, its endpoints and span, and
the sign; its `mean_a` and `mean_b` columns are each arm's own modeled change across the span, so
`mean_b - mean_a = log2fc`, and a feature where only B moves reads that way at a glance. The quant
report's parameter table carries the same two lines.

**With `--subject`, each subject's samples are modeled as correlated**, exactly as the blocked design
models them: one consensus correlation from `duplicateCorrelation` on the interaction design, then
generalized least squares (`lmFit(block=, correlation=)`). That is the design for subjects followed
along the axis, which is the usual reason to ask this question. Without `--subject` every sample is
independent and, as everywhere else, a feature with missing values is fitted on its observed samples;
with it, only features observed in every selected sample are tested, as under the blocked design.

PRISM fits `[1, group:x, group, x, covariates]` with `x` centered on the samples used. Centering
moves the meaning of the group column (the difference at the mean of `x` rather than at `x = 0`) but
not the interaction coefficient or its standard error, so the test is limma's on the uncentered
`~ group * x`, and the goldens fit that uncentered design to prove it:

- `interaction.json` (`generate.py`'s `gen_interaction`): inmoose's `lmFit` and `eBayes`, global and
  `trend=TRUE`, on complete data and on data with a numeric covariate and scattered missing values.
  PRISM agrees to 7.5e-14 on t and 8.5e-13 relative on p.
- `blocked.json`'s `time_by_group` (R limma 3.68.5): the same design blocked by subject. PRISM
  estimates the correlation itself and agrees to 1.4e-14 on t and 5.7e-14 relative on p.

Each arm needs `--min-per-group` samples and at least two distinct axis values - otherwise its slope,
and the difference, cannot be estimated - and the refusal says which arm fell short. Samples with no
axis value, and (with `--subject`) samples with no subject, are left out and counted. Detection is not
run under this design (above), and a trend's `--restrict-to` does not apply: the arms already choose
the samples.

**Against the mink prototype.** The design was first prototyped by hand
(`interaction_prototype.py`: GLS at a fixed correlation, global eBayes, BH) on an 84-sample,
40-animal mink plasma EV run, Pregnant vs Pseudopregnant along Days_to_Whelp (-83 to 46). Run with
`--prior global`, PRISM reproduces it on all 5,719 proteins to 0.021 in log2fc and 2.8% relative in p,
with the same top 20 proteins in the same order of evidence (TJAP1 first) and the same verdict - no
protein at adjusted p < 0.05. All of that difference is the correlation: the prototype borrowed 0.0801
from PRISM's additive blocked model, where PRISM estimates 0.0829 on the interaction design itself,
as limma does when `duplicateCorrelation` is given the design that is fitted. Rerun at 0.0829, the
prototype and PRISM agree to 1.7e-13 in log2fc and 1.1e-10 relative in p.

### Paired is a fixed-effect subject block

`[1, group, subject dummies]`, matching `statistical_analysis.py:1321`. It is not a random intercept
and not a mixed model; those are a different estimator and are not implemented. What the block buys is
that each subject's overall level leaves the residual, so a within-subject shift is tested against
within-subject noise instead of against the spread between people.

### Missing values: each feature on the samples where it was observed

PRISM's matrices are normally complete - Skyline integrates every replicate - but merging documents
with different target lists, or filtering, leaves features with missing values. The moderated t fits
such a feature the way limma's `lmFit` does (`LinearModel.FitObserved`): on the samples where it was
observed, keeping the design columns those samples can estimate, left to right as R's `lm.fit` keeps
them, and dropping the rest. A value that is not finite - an infinity as well as a blank - is missing,
as limma takes it.

- **A subject with no value for a feature**, in a paired or within-subject design, drops out of that
  feature's comparison, which is made on the remaining subjects with fewer residual df. When it is
  the subject the intercept stands for, the other subjects' columns sum to the intercept and the last
  of them is the one dropped; the coefficient tested is the same either way.
- **A subject missing one timepoint** keeps the design full rank and costs the feature one residual df.
- **A feature missing a whole arm** has no contrast: it is not tested and has no row (limma's NA), but
  its residual variance is still an estimate of the noise, so it goes into the prior and its df into
  the pool behind the df cap (`DifferentialResult.DfPooled`). So does a feature whose tested column,
  on its observed samples, lies in the span of the others - a covariate that equals the group there,
  say - which limma would report with the covariate silently absorbed.

The run says how many features were fitted on fewer samples and how many had no estimable contrast.
Up to dotnet-v26.29.0 PRISM tested only features observed in every selected sample, so a protein
absent from one plate's document was dropped from any contrast that touched that plate.

Each feature then has its own residual df, and the prior is fitted with `fitFDist`'s moments over
unequal df: each log variance centered by its own df, the mean trigamma subtracted. limma 3.58 and
later switch to `fitFDistUnequalDF1` when the df differ; PRISM and the toolkit keep `fitFDist`, as
limma did before (`eBayes(legacy = TRUE)`), and the missing-value cases of `limma_ebayes.json` pin
exactly that. With complete data the two are the same, and the fit is the one PRISM always made.

The deprecated intensity trend's group statistics count the observed values too. A group left with
one has a mean but no sd, so it places no point on the trend, but its trend value is averaged into
the feature's prior with weight 1, as the toolkit - the definition of that estimator - does; PRISM
skipped such a group until dotnet-v26.30.0 (`intensity_trend.json` now has a
missing-value case). The trend's shape is fitted over every feature in the matrix, again as the
toolkit fits it: a feature too sparse in the contrast's samples to be tested still has pool
replicates that trace noise against intensity, and its points stay on the curve
(`toolkit_end_to_end.json`'s `unpaired_feature_only_in_pools` case).

Two things still test only complete features: the **blocked design** (limma refits a feature with
missing values on the correlation matrix of its observed samples, which the blocked fit here does not
do), and the **simple tests** - Welch, Student, Mann-Whitney, paired t and Wilcoxon - where the
toolkit drops a feature's missing values per feature.

## From the command line

The same analysis, against the same output directory, without Skyline or Windows:

```bash
prism differential -d output/ --group-by condition -a Control -b Disease
```

`prism differential` takes the whole menu above as flags - `--level`, `--design`, `--subject`,
`--trend-over`, `--restrict-to`, `--test`, `--prior`, `--prior-from-controls`, `--adjust-for`,
`--covariate-type`, `--correction`,
`--alpha`, `--raw-p`, `--min-log2fc` - and writes a results
CSV (`differential.csv` in the output directory unless `-o` says otherwise) whose header records the
contrast, its direction and the method that produced it. `prism differential --help` lists every
flag with its default.

Each arm takes several levels, and the arm is their **union**, so a three-level column can be
collapsed into a two-group contrast in one command:

```bash
prism differential -d output/ --group-by stage -a Control Mild -b Severe --adjust-for sex,age
```

Each `--adjust-for` column is fitted as the type the output names; `--covariate-type plate=numeric`
overrides one (see "Covariate types" above).

A level named on both sides is refused rather than dropped from one, because which side it was
dropped from would change the answer and nothing in the output would record the choice.

A contrast on a column from a separate table - diagnosis, age, sex from the clinical records - takes
`--additional-metadata`, which joins the table exactly as the tool's Additional metadata input does
(the key column is detected by value) before any column name is checked:

```bash
prism differential -d output/ --additional-metadata clinical.csv --group-by Diagnosis -a Control -b AD \
    --adjust-for Age,Sex
```

A table may list only the samples a contrast needs. A sample with no row gets no value in any of
the table's columns, so a contrast on one leaves it out of both arms, and the join reports how many
samples matched and names the first few that did not.

A sample is matched to a row by its whole name (for a data file such as `D:\runs\S1.raw`, the folder and
extension are ignored) or its `sample_id` from the run's `sample_metadata.csv`, or by
a whole ID within the name: `ALS-1` matches `Plate1_ALS-1_rep1` but not `Plate1_ALS-12_rep1`, and where
both `ALS-1` and `ALS-1-B` are in the table, the longer one is used. These are left unmatched and
reported, because a wrong match would silently give a sample another subject's diagnosis:

- the name holds the IDs of two different rows, or a name or ID that several differing rows share;
- a control (reference, QC or blank) and a study sample share an ID, as they do a plate or a well. No ID
  in that column is then used, only whole names;
- the ID is a bare number of up to four digits, or a date such as `20261201`, and the names have such numbers in more than one place
  or on controls too, as with `Plasma_1` and `Pool_3`;
- the ID is a bare word, such as `ALS` or `Pool`, that more than one sample has.

The key column is found by value, and must match at least half the samples or half of the table's rows;
matches on a bare number or word do not count toward the rows. Otherwise the table is refused rather than
silently ignored, since the command almost certainly depends on one of its columns. The surest key is a
column of the replicate names themselves, and a column that matches by whole names is preferred. Check the
column the join says it used: a plate or a well that no control shares cannot be told from a subject with
several samples. And a replicate name used in more than one document is taken to be the same material, so
where plates reuse names for different subjects, key the table on `sample_id`.

`--additional-metadata` can be given more than once; the tables are joined in the order given. It was called `--clinical` up to
dotnet-v26.30.0, and that name still works - every quant report written before then records its
command with it - but prints a deprecation warning.

With `--report`, the joined columns are written into the output directory:
`quant/sample_metadata.csv` holds every sample in the matrix with the run's metadata columns and every
joined column, so the grouping and covariates a report names can be read back from the output alone -
for instance once it has been uploaded to Panorama. The run's own `sample_metadata.csv` is left as it
was.

Annotations that live in the Skyline document need no separate table at all: give `prism run -m` the document
(see [Output Files](output_files.md#sample_metadatacsv)) and they are in `sample_metadata.csv` from the
start.

A between-subject contrast where subjects were sampled more than once takes the blocked design:

```bash
prism differential -d output/ --group-by Sex -a F -b M --design blocked --subject patient_id
```

Whether two arms change differently along an axis takes the interaction design: the arms and the
axis together, and optionally the subject column (see "Do two groups change differently?" above):

```bash
prism differential -d output/ --design interaction --group-by Sample_Group \
    -a Pseudopregnant -b Pregnant --trend-over Days_to_Whelp --subject Subject_ID
```

A trend takes `--trend-over` in place of the arms, and the within-subject form also takes
`--subject`:

```bash
prism differential -d output/ --design trend --trend-over dose_mg
prism differential -d output/ --design trend-within-subject --trend-over week --subject patient_id
```

**A timepoint written as text.** Study metadata usually names a timepoint for people, not for an
axis - `V2_Week 8`, `Day 14`, `T0`. Such a column is still a trend axis: it is offered once for each
number its values hold, and each axis is named after the word just before that number. `V2_Week 8`
holds two numbers, and they are different quantities - the visit index and the elapsed weeks - so it
gives two axes, `Longitudinal Draw Description (V)` and `Longitudinal Draw Description (Week)`.
Nothing picks one for you. Naming the wrong one gives a plausible slope against the wrong quantity,
and nothing else in the output would show it. The pane shows what the chosen axis parsed on the line
below the **Trend over** picker in its settings panel (`Reading V0_Week 0 -> 0, V1_Week 2 -> 2, ...`)
and only selects one automatically when the column is already plain numbers. On the command line, a
bare column name (`--trend-over "Longitudinal Draw Description"`) is refused when the column offers
more than one reading, and the message lists them: name the one you mean. A value with no number in it (`na`, an empty cell) leaves that
sample off the axis, and the status line counts it. A hyphen is a minus sign only at the start of a value
or after a space or other punctuation (`Week -2` is -2). Straight after a letter or a digit it is a
separator: `Week-4` is 4, `Day-14` is 14, and `Week 2-4` reads 2 and 4. Read the other way, timepoints
written with hyphens would give a negative axis and flip the sign of every slope.

**Fitting on some of the samples.** A trend pools every sample that has a value on the axis. When a
cohort holds two studies on one timescale, that merges them into one slope - two arms both drawn
"at week 4" become a single point on the line. `--restrict-to COLUMN=VALUE[,VALUE...]` keeps only the
samples whose column holds one of the values. It can be given more than once, and the restrictions
narrow together (study *and* on-drug window). A column or value the run doesn't have is refused,
with the values it does have, rather than silently keeping nothing. The pane's **Restrict to** picker
does the same. Restricted samples are counted apart from samples with no value on the axis, so a
deliberate subset never reads as missing data. A report records its restriction wherever it records
the contrast - its title (`trend over ... (restricted to Study = Verapamil)`), `quant_parameters`
(`restrict_to:`) and the `# restricted to:` line in `differential.csv` - and its marker panels use
the same samples.

```bash
prism differential -d output/ --design trend-within-subject \
    --trend-over "Longitudinal Draw Description (Week)" --subject "BRI Subject ID" \
    --restrict-to "Study=Waking Beta Cells - Verapamil"
```

The span the results header reports - "log2fc is the modeled change across *x* to *y*" - comes
from the samples the fit used, never from the whole column. Otherwise an excluded arm's earlier
timepoint would describe every row by a range the model never saw.

The pane and the command resolve their arms through the same `ContrastArms` in Core, and run the
same `Differential.Run`, so a contrast set up by clicking and one typed out mean the same samples
and give the same numbers - checked on a 192-sample cohort, where the two agree bit for bit on
log2FC, p and adjusted p.

One caveat worth knowing before comparing two runs of your own: **which arm is A and which is B is
not a pure sign flip.** Swapping them reverses the sign of log2FC as you would expect, but it also
changes the order values are accumulated in, so the magnitudes move in the last digit or two
(around 1e-13 relative on that cohort). That is floating-point summation order, not a difference in
what was computed - but it means two results are only comparable digit-for-digit if the arms were
given the same way round.

## The quant report

A self-contained `quant_report.html`, written to a `quant/` folder in the output directory - the
quantification counterpart to `qc_report.html`. It runs one contrast across every view and bundles
them into one page that shares the QC report's Analysis Information header (read from the run's
`parameters.json`), so the report always names the version, date, host and inputs of the run that
produced the numbers. The Quantification Parameters table then names the PRISM that ran the
analysis itself, with the date (`Analysis: PRISM v26.35.0 (C#), 2026-12-06 10:15`), and says when the
outputs were produced by another version: an output directory is often analyzed again by a later
release. `quant_parameters` records the same as `prism_version` and `analyzed_at`.

Two front ends, one implementation (`QuantAnalysis` in Core): the Differential pane's **Quant
report...** button, which uses the pane's current contrast and the panels ticked in the Markers pane,
and `prism differential --report`, which uses the command's own flags:

```bash
prism differential -d output/ --group-by condition -a Control -b Disease \
    --report --markers "EV markers (core)"
```

`--markers` names panels from the same set the Markers pane offers (your saved lists and the shipped
ones), `--markers-group-by` picks their grouping column (default: `--group-by`; required under a
trend), and `--no-enrichment` skips g:Profiler on a machine with no internet access. An unknown panel
or column is refused before anything is written.

Enrichment takes two more flags. `--enrichment-direction separate` (the default) submits the hits
higher in B and those lower in B as two lists against the same background, so every term says which
way its genes moved; `pooled` submits every hit as one list. Pooling is the weaker test when the
biology is directional: a pathway whose members all rise shares the list with an unrelated one whose
members all fall, each diluting the other's over-representation, and the term cannot say which way
it went. `--organism` names the g:Profiler organism (`hsapiens`, `mmusculus`, `nvison`, ...).
Without it, the organism is inferred from the species code most of the run's UniProt entry names
carry (`ICAM1_MOUSE`), taken as a majority so contaminants (human keratins, a yeast spike-in) do not
decide it. When no name carries a species code, the species most headers of the run's FASTA name is
used instead (UniProt `OX=` taxonomy id or `OS=`, or NCBI's trailing `[Genus species]`; the FASTA
is the one `parameters.json` records, or the run's archived copy). A run whose species is still
unknown, or has no g:Profiler organism mapped, is **not** queried as human: enrichment is skipped and
the report says why (see "Enrichment for non-model species" below). Name it with `--organism`; adding
`--enrichment-orthologs hsapiens` then reaches human annotations deliberately, through orthologs. The recorded command names the direction, the organism
when one was resolved, and the ortholog target, so a re-run queries what the report did.

The report contains:

- the analysis parameters, as a table and as YAML (also written to `quant_parameters.yaml` /
  `.json`), recorded in `prism differential`'s own flag values - `design: paired`, `test: moderated`,
  `prior: limma-trend`, `correction: bh`, and each arm as a list of its levels
  (`group_a: [qc, reference]`). The prior that actually ran is recorded beside the requested one as
  `prior_used`, since a requested prior can fall back;
- **the command that regenerates it** - the full `prism differential ... --report` line, every
  statistical choice spelled out, shown in the report and recorded as `command:` in the YAML. It is
  built from what the analysis actually ran: a covariate the pane still shows ticked under a test
  that cannot use one (anything but the moderated t) is dropped from the analysis, the detection test
  and the command alike, and the report says so. The test suite runs the recorded command through the
  CLI and requires every file it writes to be byte-identical to the pane's (the HTML apart from its
  timestamp) - adjusted, paired, stale-covariate and two-metadata-table reports included. The
  comparison runs with enrichment off, because g:Profiler answers from its current database and its
  output can change between two runs of anything. Rerun elsewhere, the command needs the additional metadata CSV
  at the path it names and any marker list you saved yourself on that machine (`PRISM_PROTEIN_LISTS`
  can point at a copy of your lists file). Where a value cannot be written on a command line at all -
  a level containing a comma, which `-a`/`-b` split on, or one with leading or trailing spaces - the
  report says so, and records `command_unavailable:` with the reason, in place of a command that
  would quietly select a different contrast;
- **differential abundance** - the volcano and a ranked hit table;
- **detection frequency, only when asked for** (`--detection`, or the **Detection** box beside the
  pane's Quant report button; off by default - see "Detection is off by default" below) - the peptide
  on/off test, for a two-group contrast, chosen exactly as the Detection pane chooses it
  (`DetectionAnalysis` in Core serves both): the Firth-penalized GLM when covariates are set,
  McNemar's exact test over the matched subjects when the design is paired, and Fisher exact
  otherwise. The section names the test, and a paired design that had to run unpaired says why. When
  it did not run, the section says why instead, and `quant_parameters` records
  `detection: enabled: false` with a `not_run:` reason. The recorded command carries `--detection`
  only when the test ran;
- **functional enrichment** - the g:Profiler bars and terms, one block for the hits higher in B and
  one for those lower (or a single block when pooled), with the organism, how it was chosen, and the
  mode (`native`, or `orthologs` with how many proteins mapped), when the network is reachable and
  there are significant genes. When it did not run - not asked for, an unknown species, no hits, no
  network - the section says why, and `quant_parameters` records `enrichment: not_run:`.
  `enrichment_terms.csv` leads with a `direction` column (`up`, `down` or `pooled`), since one term
  can be enriched both ways;
- **marker panels** - a heatmap and panel-score boxplot for each selected panel.

Beside the HTML it writes the result tables as CSVs (`differential.csv` - the same file, from the
same code, as `prism differential` writes - `detection.csv`,
`enrichment_terms.csv` with full gene lists, `markers_<panel>_zscores.csv`), and the **raw per-sample
abundances in LINEAR scale** (`differential_values.csv`, `markers_<panel>_values.csv`, values are
`2^log2`, matching `corrected_*.parquet`) so the export stands on its own for reanalysis. Long tables
are capped to a preview in the HTML; the full rows are in the companion CSV. A view with nothing to
show is omitted with a note rather than failing the report - no merged_data (detection), no network or
no significant genes (enrichment), no panels (markers), a trend (detection and the raw-value table),
an interaction (detection) - and each omission is printed on the console or the pane's status line
with its reason. A skipped detection test also says so in the report's own Detection section, so a
reader of the file knows it was not run rather than that it found nothing.

### Enrichment for non-model species

Enrichment used to assume a well-annotated species: it submitted gene symbols, and an organism it
could not identify was queried as human. Both fail for a species such as the American mink, which
g:Profiler carries (`nvison`, from Ensembl) but whose UniProt entries are mostly unreviewed TrEMBL
records without a gene name.

**More species.** The species-code table covers about 120 UniProt mnemonics - the model organisms,
primates, carnivores (`NEOVI` → `nvison`, `MUSPF` → `mpfuro`, `URSMA` → `umaritimus`,
`AILME` → `amelanoleuca`), livestock, cetaceans, rodents, birds, fish, insects and crop plants. Every
id was checked against g:Profiler's own organism list by scientific name, so the table never sends an
organism g:Profiler does not have.

**Accessions where there is no symbol.** Each protein is submitted by its gene symbol when it has
one, else by its UniProt accession (`leading_uniprot_id`, or the accession inside a FASTA-style
`leading_protein`). g:Profiler maps each identifier in a list on its own, whatever its namespace, so
one query carries both; it accepts accessions for the background as well as the query (checked on
the mink run: 260 of the top 300 accessions mapped, and the full 5,719-protein accession background
was taken as the custom domain). Measured with g:Convert on two real runs:

| Run | Proteins | With a symbol | Symbols map | Accessions map | Symbol, else accession |
|---|---|---|---|---|---|
| American mink plasma EVs (`nvison`) | 5,719 | 3,575 | 3,497 | 5,131 | **5,586** |
| Human plasma (`hsapiens`) | 6,660 | 6,650 | 6,620 | 6,603 | **6,620** |

Symbol-first rather than accessions everywhere, because for a well-annotated species the accession
is the worse identifier: in the human run it reached slightly fewer genes, and it mapped to more than
one Ensembl gene 482 times against 71 for a symbol (immunoglobulin and HLA entries). Symbol-first
leaves a human or mouse query exactly what it was and adds, for the mink, 2,089 proteins a symbol
could not name. The report counts how many proteins went by accession.

**Unknown species are skipped, not queried as human.** With no `--organism`, a run whose majority
species code has no g:Profiler organism here (the sea otter, `_ENHLU`, is not in g:Profiler at all)
- or whose protein names carry no species code - gets no enrichment, and the report, the console or
status line and `quant_parameters.yaml` say why. Querying it as human is what made mouse runs look
plausible before organism inference, and for a non-model species it is worse: the symbols that happen
to match a human gene are enriched against human annotations, the rest vanish from query and
background, and the result reads as the species' own. A species g:Profiler carries but this table
does not can be named with `--organism`, or in the Differential pane's **Organism** box, which
also lists every organism PRISM knows by common name.

**Orthologs, on request.** `--enrichment-orthologs hsapiens` maps every tested protein to its human
orthologs with g:Profiler's g:Orth (one request for the whole background), replaces the hits and the
background by those orthologs, and runs g:GOSt in `hsapiens`. A protein with no ortholog leaves both
lists, so the domain stays one the hits could have come from. Use it when a species' own annotation
is thin; most GO terms of a newly sequenced mammal are inferred electronically from human orthologs
anyway, while the human genes carry the curated annotation and the Reactome and KEGG pathways. It is
opt-in because it changes what a term means - the hits' human counterparts are enriched, not the hits
- and the report says so: `Mode: orthologs - N of M tested nvison identifiers have a hsapiens
ortholog`, with per-direction counts. A term still names the proteins that were measured (their
symbols or accessions), not the human gene ids. The organism the proteins came from must still be
known (inferred or `--organism`), because g:Orth needs it.

```bash
prism differential -d output/ --group-by Group_Stage -a Pseudopregnant_Late_pregnancy \
    -b Pregnant_Late_pregnancy --min-log2fc 0 --report --enrichment-orthologs hsapiens
```

## PRISM, `proteomics-toolkit` and limma

The lab's [`proteomics-toolkit`](https://github.com/uw-maccosslab/proteomics-toolkit) implements the
same moderated linear model in `run_moderated_linear_model`, independently of PRISM. How the three
compare depends on the prior:

The two tools use the same prior names - the toolkit's `config.moderation` takes PRISM's `--prior`
tokens, with underscores accepted for the hyphens - and, from toolkit 26.9.0, the same default,
chosen by level.

| prior | agreement |
|---|---|
| limma-trend-intensity-n-peptides (the default at protein level in both) | **one golden for both tools**: `limma_trend_intensity_n_peptides.json` is written byte for byte the same by twin R scripts in the two repositories, from limma 3.66.0's own pieces, and pins each tool to it (PRISM at 1e-9 on the prior df and p, 1e-10 on logFC and t). On the Verapamil serum cohort, paired week 0 vs 12, a default `prism differential --level protein` and the toolkit's default `run_moderated_linear_model` on the same matrix and `n_peptides` both chose this prior and agreed on all 3,595 proteins to **1.1e-12** relative on P.Value and 1e-14 on logFC |
| limma-trend (the default at peptide level in both) | **one golden for both tools**: `limma_ebayes.json`, R limma 3.66.0's own `lmFit` + `eBayes(trend = TRUE)` called whole, written byte for byte the same by twin R scripts in the two repositories - unpaired, paired, trend and within-subject trend designs, the df cap, missing values and zero variances. PRISM holds to it at 1e-9 on the prior df and p and 1e-10 on logFC and t, the toolkit at the same or tighter. The golden above also requires its own transcription of limma to reproduce limma-trend to 1e-12 before it writes a case |
| global (toolkit `moderation="global"`, formerly `"limma"`) | the same golden, `limma_ebayes.json`; **~1e-13** on logFC, t and P.Value between PRISM, the toolkit and limma, except P.Value in toolkit 26.8.0 and earlier where limma's df cap binds (an infinite prior df, or a small feature set); see below |
| peptide-count (DEqMS) | PRISM pinned to the toolkit's estimator by `peptide_count_prior.json`; the LOWESS inside it pinned in both to R's `lowess()` by `lowess.json` (below) |
| intensity trend (**deprecated** in both, `--prior intensity-trend`) | **PRISM and the toolkit are the same estimator**, pinned end to end by `toolkit_end_to_end.json` (toolkit v26.9.0) at 5e-8 on t, p and the prior - the allowance for the two tools' LOWESS algorithms (below) - and its LOWESS by `lowess.json`. P.Value differs from toolkit 26.8.0 and earlier wherever the df cap binds, as for the global prior |
| intensity trend vs limma `trend=TRUE` | **median 0.9% on P.Value, at most 18%**, identical hit lists at p < 0.05 (the `moderated_t.json` trend case) |

**Five conventions used to separate a toolkit run from PRISM.** From toolkit 26.9.0 and PRISM
dotnet-v26.30.0 the two tools share all five. Each bullet says how far it moved
results before; the last two could change a call outright - at an FDR threshold, or for a feature
one tool did not test:

- **No log pseudocount.** PRISM's matrix is log2 of a LINEAR parquet and adds nothing; a value of 0
  or less is missing. The toolkit's dispatcher added the smallest value / 100 before log2, which on
  the serum cohort moved low-abundance log ratios by up to 1.4e-3; from 26.9.0 it adds nothing either
  (an explicit `config.log_pseudocount` still adds one).
- **R's LOWESS, at its default interpolation distance.** The peptide-count and intensity-trend priors
  smooth with LOWESS. PRISM interpolates between points closer than 1% of the x range, R
  `lowess()`'s default and what a peptide-level contrast needs to return in under a second
  (`VariancePriors.SmoothTrend`). The toolkit fitted every point, which on the serum cohort moved the
  intensity trend by up to 1.4e-3 relative and p-values by up to 8e-4; from 26.9.0 it runs R's
  algorithm at the same distance. Both are pinned to R's own `lowess()` by `lowess.json` (twin
  generators, byte-identical): the toolkit to 5e-14, PRISM's `Lowess.Fit` to 2.5e-10. statsmodels'
  `lowess` at the same distance is not a substitute - it advances differently once a run of
  interpolated points reaches the end of the data, 2e-6 from R on the golden's crowded case. The
  remaining gap is in the weights: `Lowess.Fit` keeps statsmodels' pure tricube and bisquare,
  which RT-LOWESS normalization also runs on, where R sets a weight to 1 below 0.1% of its scale
  and to 0 beyond 99.9%, in the distance and the robustness weights alike. With those cutoffs
  removed, the toolkit's port agrees with `Lowess.Fit` to 2.4e-13 on `lowess.json`. Carried through
  a prior the gap is at most 1.8e-8 relative on the toolkit-parity goldens, which are compared at
  5e-8 for that reason.
- **Zero residual variances are floored,** at 1e-5 x the median with limma's warning, as limma's
  `fitFDist` floors them. PRISM always did; the toolkit dropped them from the prior fit until 26.9.0.
  The peptide-count prior's LOWESS, which cannot take the log of a zero, leaves out every variance at
  or below that floor, in both tools, so an exact 0 and the 1e-29 another least-squares solve leaves
  in its place are treated alike; counting the 1e-29, as PRISM did, moved p by 4e-3 between the
  tools on a cohort with three exactly constant proteins.
- **Adjusted p-values over the features tested.** A feature with no p-value is not a comparison
  made, so it is not counted: R's `p.adjust` leaves an `NA` out of `n`, as limma's `topTable` and
  PRISM do. The toolkit counted it as p = 1 until 26.9.0, which made every adjusted p larger by up
  to features / features tested (12/11 on `toolkit_end_to_end.json`'s case with one untested
  feature).
- **Missing values: each feature on its observed samples,** as limma's `lmFit` fits it (see "Missing
  values" above). The toolkit from 26.9.0, PRISM from dotnet-v26.30.0; before, PRISM
  tested only complete features and the toolkit dropped a feature whose observed design was singular.

**The intensity trend and limma's `trend=TRUE` are still different estimators** that happen to share
a name. limma fits a natural cubic spline of `log(s^2)` on mean **log2** expression, one point per
feature, with spline df `1 + (n>=3) + (n>=6) + (n>=30)`. The intensity trend fits a LOWESS of
log(within-group variance) on log(within-group mean) on **raw** intensities, one point per (feature,
group), converted to log space by the delta method. What they now share is the second step: each
estimates the prior's level and `d0` from the residuals around its own trend. The intensity trend
gained that step in the release after dotnet-v26.27.0, and in toolkit v26.8.0. Before it, the two
disagreed by a median 11.7%
and up to 265% on the same case, and 3 of 7 hits differed. Against the **global** prior either trend
differs more (median 5-13%), which is the point of a trend prior.

So: quote which tool, which prior and which version produced a hit list. To compare across tools,
leave the prior at its default in both (from toolkit 26.9.0), or name the same one in both.

One small difference from limma's `fitFDist` remains in the toolkit: it has no single-feature branch
(limma returns `df_prior = 0` there; the toolkit refuses fewer than two usable features).

**The moderated t's degrees of freedom are capped, as limma caps them.** limma's `eBayes` - and
PRISM from dotnet-v26.29.0, and the toolkit from 26.9.0 - never gives the t more degrees of freedom
than the residuals pooled over every feature fitted, including one with missing values (its reduced
df) and one with no estimable contrast (whose variance went into the prior):
`df.total = pmin(df.residual + df.prior, sum(df.residual))`. Toolkit 26.8.0 and earlier, and the
PRISM Differential Explorer, use `df.residual + df.prior` uncapped. The two agree whenever `df.prior` is finite and below
`(features tested - 1) x df.residual`, which on a real cohort of hundreds or thousands of features it
is. With an infinite prior df they always part, because the uncapped t is read off a normal: for
3,000 features at 8 residual df the capped p is higher by 0.1% at t = 3 and 4.5% at t = 8. On a
small feature set they part by far more: 8 features at 4 residual df with an infinite prior give a t
of 5.49 a p of 4.0e-8 uncapped and 4.8e-6 on limma's 32 df. `ebayes.json` pins PRISM to R limma's
own `eBayes`. `toolkit_end_to_end.json` holds PRISM to the toolkit's own p, which from 26.9.0 is
on the same capped df; its generator checks that against limma's formula before writing.

## Cross-checking a PRISM result against the toolkit

A default PRISM run and a default toolkit run (26.9.0 or later) choose the same prior: on the
protein matrix both take limma-trend-intensity-n-peptides from its `n_peptides` column, and on the
peptide matrix both take limma-trend. From toolkit 26.9.0 they also share the log, LOWESS,
zero-variance and missing-value conventions, so a cross-check of a default run needs no setting at
all - only the peptide counts in the data the toolkit is given:

```python
cfg.moderation = None                # the default: chosen by level, as PRISM chooses it
# Protein level: include corrected_proteins.parquet's n_peptides column in the data, or the
# toolkit has no counts and chooses limma-trend. config.peptide_count_column defaults to it.
# Toolkit 26.8.0 or earlier only: cfg.log_pseudocount = 0 (PRISM adds none).
```

For a run of PRISM's deprecated `--prior intensity-trend`:

```python
cfg.moderation = "intensity-trend"   # warns: deprecated in the toolkit too
# For a prior on the QC/reference injections, as PRISM's intensity trend takes when the run has them:
cfg.variance_prior_group_column = "sample_type"
cfg.variance_prior_groups = ["reference", "qc"]
```

On toolkit 26.8.0 or earlier, compare t, not P.Value, when the prior df is infinite or few features
are tested: PRISM's p is on limma's capped df (`DifferentialResult.DfTotal`) and that toolkit's is
not (see the df cap above). Read the PRISM side from the same matrix PRISM reported on
(`corrected_proteins.parquet` / `corrected_peptides.parquet`, which are **linear** - the toolkit's
`normalization_method = "prism"` log2s them; see the scale conventions in `CLAUDE.md`). PRISM's
trend log2fc is the change across the observed span; divide by the span to compare with the
toolkit's per-unit slope.

## Detection (peptide on/off)

### Detection is off by default

The quant report runs the detection test only when asked: `prism differential --report --detection`,
or the **Detection** box beside the pane's **Quant report...** button. The test is unchanged; it
moved out of the default because on ordinary data it does not earn its place.

- **On ordinary proteins it repeats the abundance test.** A peptide drops below detection in one
  group mostly because its protein is less abundant there, which the moderated t on the protein
  already measures, with far more information than a detected/not-detected call. On the mink plasma
  EV data, the top detection peptides all belonged to proteins the moderated t had already called.
- **It cannot reach significance at the scale it is run at.** It tests every peptide - about 60,000
  on that run - with Fisher's exact test at about 12 vs 12 samples. A peptide seen in every sample
  of one arm and none of the other reaches p = 7.4e-7, the smallest that design allows, which
  Benjamini-Hochberg over 60,000 tests raises to about 0.04. Only perfect separation can survive, and
  nothing short of it does: one sample out of place gives p = 9.6e-6 and, even ranked first, an
  adjusted p of about 0.6.
- **It is for features that are genuinely on or off**, where abundance is the wrong question: a
  cryptic-exon peptide that exists only where splicing failed, a variant peptide present only in
  carriers. Ask for it there.

When it does not run, the report's Detection section and `quant_parameters` (`detection: enabled:
false`, `not_run:`) say why, so a reader knows it was not run rather than that it found nothing. It
never runs under a trend or an interaction (no two groups to compare on detection); `--detection`
there is refused. The pane's own Detection view is separate and runs whenever it is opened.

The Detection view tests whether a peptide is observed at different rates between the groups. With
no covariates that is Fisher's exact test, pinned to `scipy.stats.fisher_exact`. With covariates it
is a **Firth-penalized** likelihood-ratio test - the full design against the same design with the
group column removed, referred to chi-square on 1 df.

Firth rather than an ordinary logistic regression because the interesting case is exactly the one
an unpenalized fit cannot express: a peptide detected in every sample of one group and none of the
other has no finite maximum-likelihood estimate. No standard library implements Firth, so the
golden reference maximizes the same penalized log-likelihood with a derivative-free optimizer
instead - a different algorithm reaching the same fixed point.
