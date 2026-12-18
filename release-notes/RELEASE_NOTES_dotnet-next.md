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

## Performance

## Breaking Changes
