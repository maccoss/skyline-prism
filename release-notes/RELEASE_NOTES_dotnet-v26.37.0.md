# Skyline-PRISM (C#) dotnet-v26.37.0 Release Notes

**MS1 TIC normalization makes samples of different kinds comparable, such as total plasma and the
vesicles captured from it.** Transitions marked non-quantitative in Skyline are now left out, and `vsn`
normalization is removed because it compressed fold changes.

**Three things to check when you upgrade:** results change for documents that have non-quantitative
transitions; anything normalized with `vsn` should be run again; and so should any differential or Markers
result that used an additional-metadata table not listing every sample, or not keyed on the replicate names,
because samples could be put in the wrong group.

## New Features

- **MS1 TIC normalization**, for comparing samples of very different matrices, such as total plasma and
  extracellular vesicles captured from the same plasma. The other methods estimate loading from the
  peptides themselves and so remove the difference between matrices. `global_normalization.method: tic`
  scales each sample's peptides by its MS1 total ion current area, which the Skyline-PRISM report already
  exports, relative to the cohort median. `protein_normalization.method: tic` puts the proteins on the same
  scale whichever method the peptides used, applying only what peptide normalization has not, so no sample is
  scaled twice. For different matrices set both: `median` proteins after `tic` peptides runs, with a
  warning. The results match Skyline's own Total Ion Current normalization. Both are also on the tool's
  Analysis tab.
  - `tic_normalization.csv` records each sample's TIC area and what was applied at each level.
  - The run stops before the rollup, naming the samples, if any has no TIC area or more than one.
  - The log warns when the ComBat batches look like the groups being compared (each matrix in its own
    document, for example), because ComBat would then remove the difference between them. No setting is
    changed.
  - The log names low-TIC samples in which many transitions had no signal. Those are filled with a low
    value before the rollup and scaled with the rest, so an absent peptide can look present there.
- The tool's Documentation page on skyline.ms has a new section, "Choosing a normalization": which method
  suits which samples, and what to check when comparing different kinds of sample.
- The tool and the docs now say when to use reference-anchored ComBat: when the batches are not well balanced
  and blocked, or when results are wanted relative to a common reference material. It needs that material in
  every batch. The correction itself has not changed.
- With `batch_correction.reference_anchored`, the run log now names each batch that has no reference sample
  (it is not anchored, and may not be comparable with the others) or only one. The tool's tooltip already said it did.

## Bug Fixes

- The tool's protein normalization box now offers `quantile`, which the pipeline always accepted.
  Opening an earlier run that used it left the box on whatever it showed before, so re-running it
  normalized the proteins differently without saying so.
- The transition-to-peptide rollup now stops with an error, naming the peptide and the partition,
  if the merged data comes back from DuckDB not grouped by peptide. Before, a peptide whose rows
  arrived apart was silently split into partial peptides, each written as its own row. This was seen
  with DuckDB.NET 2.0.1, which did not honor the per-partition `ORDER BY` with
  `preserve_insertion_order=false`: two runs of the same binary wrote 1205 and 1267 peptide rows,
  and nothing failed. PRISM does not ship that version; the check is there so a future one cannot do
  this quietly. It costs about 2 ms per 38,000 peptides, measured on a 6.3-million-row partition
  whose read takes 2.4 s.
- An additional-metadata table (formerly "clinical CSV") listing only some samples no longer puts
  the unlisted samples into a contrast arm. The join's substring fallback took the first row
  containing a matching token, and replicate names from one acquisition share tokens (a date, a
  project) that every key in such a table also contains - so each unlisted sample took the first
  row's values. On a 75-injection cohort with a table of 7 controls and 18 ALS cases,
  `prism differential -a HC -b ALS` compared 68 "ALS" samples against 7 (the 50 unlisted pools,
  blanks and other diagnoses included) and reported 100% of samples matched; it now compares 18
  against 7. A sample is now matched only by its whole name or by a whole ID within it, so `ALS-12` no
  longer takes the row of `ALS-1`, and one that could belong to more than one row is left unmatched,
  including a replicate name that is on two rows with different values. An ID that a control and a study
  sample share, such as a plate or a run number, is not used as a sample's ID.
- The join, in `prism differential --additional-metadata` and the Differential pane's Additional
  metadata input, now reports matched samples and table rows as counts and names the unmatched samples.
  A table is now also joined when its key column identifies at least half of the table's rows, even if
  that covers under half the samples; the old rule (half the samples) refused such partial tables. Any
  Differential or Markers result run with a table that did not list every sample, or that was keyed on
  something other than the replicate names, may have been affected; re-run it.
- Transitions marked non-quantitative in Skyline are now left out, as Skyline leaves them out of its own
  peptide areas. Before, PRISM did not export the `Quantitative` column and used every transition, so
  an interfered transition you had switched off was still added in. A transition switched off in any
  document of a run is left out of all of them, and from everything PRISM computes: rollup, protein
  grouping, QC and ion accounting. The run log says how many were left out, and warns when it is a
  tenth of the input or more: Skyline also marks some transitions itself, such as fragments an
  EncyclopeDIA library does not list as quantitative. **Results change for
  documents that have such transitions.** The Skyline tool exports again by itself; a report you
  exported earlier has no `Quantitative` column, still runs as before, and now logs a `WARNING` that
  its switched-off transitions cannot be recognized - export it again to have them honored.
- YamlDotNet, which reads PRISM's config files, was updated to 18.1.2 for a security fix
  (GHSA-r5w3-c3gf-w53h): a small crafted YAML file could end the program with a stack overflow.

## Breaking Changes

- **`vsn` normalization is removed, and results made with it should be run again.** At either level it
  compressed fold changes: its arcsinh output was read as log2, so a true 2-fold change came out as 1.6-fold
  at most, and as 1.07-fold for a signal at a tenth of the sample median. CVs shrank with them, which made
  the results look more precise. Comparing 3 vesicle and 3 plasma runs, log2 fold changes were half of those
  after `median`. A config that names `vsn` now stops with an explanation; use `median`, `rt_lowess` or `tic`.
  Opening an earlier `vsn` run's `parameters.json` in the tool selects `median` instead and says so.
  - Earlier `vsn` results still open, with a warning in the differential analysis, the Markers pane, and any
    QC or quant report made from now on.
  - A report already written has no warning until it is made again (`prism qc -d <dir>`), so check before
    sharing or publishing one.
  - Results of the retired Python releases had the same fault and get no warning.
- An unrecognized `global_normalization.method` or `protein_normalization.method` now stops the run and
  lists the valid names. Before, it silently ran `median`. This includes `protein_normalization.method:
  rt_lowess`, which was never available for proteins (a protein has no retention time).
- Those two names are now read ignoring case and surrounding spaces, and an empty one means the default
  (`rt_lowess` for peptides, `median` for proteins). Before, `RT_LOWESS`, `None` or an empty peptide method
  silently ran `median`, so a config written that way gives different abundances now. An earlier run's
  `parameters.json` is still read as the method that ran: its QC report says `median`, and
  `--from-provenance` runs `median` again.
