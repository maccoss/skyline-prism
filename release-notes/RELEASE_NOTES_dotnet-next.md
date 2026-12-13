# Skyline-PRISM (C#) dotnet-vNEXT Release Notes

Working draft for the next C# (.NET) release. Append entries as they land on the development branch;
rename to `RELEASE_NOTES_dotnet-v{version}.md` at release time - the release workflow publishes this file
as the GitHub Release description and fails if it is missing.

## New Features

## Bug Fixes

- **Two runs of the same binary on the same input now produce byte-identical output files.** On a
  real-sized cohort they did not. Measured on a 4-batch cohort (23.7M transition rows, 72 samples),
  1.6% of `peptides_rollup` cells differed in the last bit between identical runs, and every table
  downstream inherited it (`corrected_peptides` and `corrected_proteins` to about 1e-11 relative).
  With the fix, three consecutive runs gave the same SHA-256 for every output table. Two causes,
  both an order that DuckDB does not promise leaking into arithmetic or into a file:
  - **Transition rows within a peptide.** Stage 2 sorts by peptide only, so a peptide's rows arrive
    in whatever order the sort left them, and that became the row order of its transition matrix.
    The `sum` rollup (the default) adds down those rows, and floating-point addition is not
    associative. Rows are now put in a content-defined order (transition id, sample, area, retention
    time) before the matrix is built. Stage 2 time is unchanged (8.2-8.5 s against 7.8-8.4 s).
  - **Peptides within a protein group.** The lists came from hash sets filled in arrival order, and
    their order is the row order of `proteins_raw_residuals.parquet` and
    `corrected_proteins_residuals.parquet`: 36,133 of 40,662 residual rows sat in a different
    position between two runs. The lists are now sorted.

  **Your numbers move, almost always only in the last bits.** For `sum`, `consensus`,
  `library_assist` (noise-gated) and every protein rollup, the largest change on the test cohort was
  6e-13 relative in the corrected tables. `median_polish`, `topn` by intensity and `library_assist`
  with median-polish fitting are unchanged to the bit. Rows within a peptide in
  `peptides_rollup_residuals.parquet`, and within a protein group in the protein residual files, are
  now in sorted order.

- **`transition_rollup.topn_selection: correlation` now breaks ties by intensity, not arrival
  order.** When several of a peptide's transitions have the same median shape correlation - typically
  0, because the correlation is missing in most runs - the top N were filled from the tie in the
  order the rows happened to arrive, so the same input could select different transitions on a
  different run. Ties now go to the transition with the higher mean intensity (then, if that ties too,
  to the transition id), which is the choice you would make by hand. `correlation` is the default
  selection, so this affects every `method: topn` run that leaves it unset. This is the one case where
  values change materially: on the test cohort 14 of 327 peptides now select a different transition
  than before. For 10 of the 14 the per-peptide median change is under 0.3 log2 (the largest is 2.2),
  but individual samples move by 3 to 11 log2 units, where the tied transitions disagree.
  `topn_selection: intensity` is unaffected.

## Performance

## Breaking Changes
