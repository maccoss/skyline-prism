# Skyline-PRISM (C#) dotnet-vNEXT Release Notes

Working draft for the next C# (.NET) release. Append entries as they land on the development branch;
rename to `RELEASE_NOTES_dotnet-v{version}.md` at release time - the release workflow publishes this file
as the GitHub Release description and fails if it is missing.

## New Features

## Bug Fixes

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
  against 7. A substring match is accepted only when it points to a single row. The join, in
  `prism differential --additional-metadata` and the Differential pane's Additional metadata input,
  now reports matched samples and table rows as counts and names the unmatched samples. A table is
  now also joined when its key column matches at least half of its own rows, even if that covers
  under half the samples - the old rule (half the samples) would otherwise have refused exactly the
  partial tables this fix makes correct. Any Differential or Markers result run with a table that
  did not list every sample may have been affected; re-run it.

## Performance

## Breaking Changes
