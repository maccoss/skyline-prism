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

## Performance

## Breaking Changes
