# Skyline-PRISM (C#) dotnet-v26.34.2 Release Notes

**Two runs on the same input now give byte-identical output.** A patch release. Identical runs of
the same binary had disagreed in the last bits of about 1.6% of peptide values, and so of everything
downstream, because the order DuckDB returned rows in reached the arithmetic. Quantities move only in
the last bits (at most 6e-13 relative on the test cohort), with one exception: with `method: topn` and
the default `topn_selection: correlation`, tied transitions are now chosen by intensity, so 14 of 327
test-cohort peptides picked a different transition. Stage 2 also warns when two rows report different
areas for the same transition in the same run, which a document holding heavy-labelled peptides
causes. It also updated the bundled libraries, among them DuckDB.NET 1.5.6.1 and Microsoft.Data.Sqlite
11.0.0; outputs did not change.

## Bug Fixes

- **Fixed: two runs of the same binary on the same input did not produce byte-identical output
  files.** On a real-sized cohort they differed. Measured on a 4-batch cohort (23.7M transition rows,
  72 samples), 1.6% of `peptides_rollup` cells differed in the last bit between identical runs, and
  every table downstream inherited it (`corrected_peptides` and `corrected_proteins` to about 1e-11
  relative). After the fix, three consecutive runs gave the same SHA-256 for every output table. There
  were two causes, both an order that DuckDB does not promise leaking into arithmetic or into a file:
  - **Transition rows within a peptide.** Stage 2 sorted by peptide only, so a peptide's rows arrived
    in whatever order the sort left them, and that became the row order of its transition matrix.
    The `sum` rollup (the default) adds down those rows, and floating-point addition is not
    associative. Rows are now put in a content-defined order (transition id, sample, area, retention
    time, shape correlation, product m/z) before the matrix is built. Stage 2 time did not change
    (8.2-8.5 s against 7.8-8.4 s).
  - **Peptides within a protein group.** The lists came from hash sets filled in arrival order, and
    their order is the row order of `proteins_raw_residuals.parquet` and
    `corrected_proteins_residuals.parquet`: 36,133 of 40,662 residual rows sat in a different
    position between two runs. The lists are now sorted.

  **Numbers moved, almost always only in the last bits.** For `sum`, `consensus`, `library_assist`
  (noise-gated) and every protein rollup, the largest change on the test cohort was 6e-13 relative in
  the corrected tables. `median_polish`, `topn` by intensity and `library_assist` with median-polish
  fitting did not change at all. Rows within a peptide in `peptides_rollup_residuals.parquet`, and
  within a protein group in the protein residual files, are now in sorted order.

- **Fixed: when two rows claimed the same transition in the same run with different areas, the one
  kept was arbitrary, and nothing said so.** Stage 2 kept whichever row arrived first. A peptide
  listed under several proteins arrives once per protein, but those copies are identical (4.4M of the
  test cohort's 23.7M rows, and not one disagreed), so ordinary exports were not affected. Copies
  disagree when a document holds the heavy (isotope-labelled) form of a peptide: its transitions share
  a fragment ion and both charges with the light form, and the PRISM report carries no isotope label,
  so the two collide. Stage 2 now keeps the larger area and logs a `WARNING` that gives the number of
  such cells and up to five peptides with one. Export a single label type to avoid it.

- **Changed: `transition_rollup.topn_selection: correlation` broke ties by arrival order; it now breaks
  them by intensity.** When several of a peptide's transitions had the same median shape correlation -
  typically 0, because the correlation is missing in most runs - the top N were filled from the tie in
  the order the rows happened to arrive, so the same input could select different transitions on a
  different run. Ties now go to the transition with the higher mean intensity (then, if that ties too,
  to the transition id), which is the choice you would make by hand. `correlation` is the default
  selection, so this affects every `method: topn` run that leaves it unset. This was the one case
  where values changed materially: on the test cohort 14 of 327 peptides selected a different
  transition than before. For 10 of the 14 the per-peptide median change was under 0.3 log2 (the
  largest was 2.2), but individual samples moved by 3 to 11 log2 units, where the tied transitions
  disagree. `topn_selection: intensity` was not affected.
