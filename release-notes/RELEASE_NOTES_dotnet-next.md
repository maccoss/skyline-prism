# Skyline-PRISM (C#) dotnet-vNEXT Release Notes

Working draft for the next C# (.NET) release. Append entries as they land on the development branch;
rename to `RELEASE_NOTES_dotnet-v{version}.md` at release time - the release workflow publishes this file
as the GitHub Release description and fails if it is missing.

## New Features

## Bug Fixes

- The Markers pane now says what became of the additional metadata file: how many samples matched, or why
  nothing was added. Before, a file that did not match, could not be read or had been moved was ignored
  with nothing said, and its columns were just missing from Group by. The Differential pane now also
  reports a file that has been moved, and keeps the message on its own line: it used to be lost as soon as
  a contrast ran.
- Choosing another additional metadata file in the tool now replaces the one before, in the Differential,
  Markers and QC panes. Its columns were added to the previous file's, so a corrected table's `Diagnosis`
  came in as `Diagnosis_clin` beside the old one, and the plots kept the old values. The pane on screen now
  reloads with the new file, and the QC pane no longer needs the Differential pane to be opened first.
  Your last analysis runs again if it is still the same one with the new data. If a group, covariate,
  Subject, trend column or Restrict to value has gone, the Differential pane says which and does not run
  until you change the settings or click **Run as set**. The same goes for another level or output directory.
- A file chosen while a run is writing the output directory is used when the run finishes, and results
  loaded before the run are kept if it stops part way.
- An additional metadata table with blank column headers, as a spreadsheet can save, no longer adds unnamed
  columns, and a header used more than twice no longer loses values.
- A replicate with no sample type or batch in its own Skyline document no longer takes them from a
  replicate of the same name in another document. A pool left as `Unknown` in one plate's document was
  typed by a different plate's pool of that name, and the sample name patterns were never tried. The type
  now comes from those patterns, and a missing batch is the one every other replicate in the document has,
  if there is one. A replicate that is a blank in the other document is still taken as a blank. If you set
  the sample types in only one plate's document, set them in all of them: the run log now names each
  replicate this affects. Only runs that give one metadata file per report are affected.
- The tool no longer closes without a message when two panes, or a pane and a run, read the merged data at
  the same time, such as Spectrum density while Detection is loading. The second read now waits for the
  first, and the pane or the run log says so. Spectrum density no longer reads while a run is going, as
  Detection already did not.
- A run that fails while writing the peptide rollup, on a full disk for example, now always ends with that
  error. It could hang.
- A batch of one sample, which ComBat cannot correct, now stops the run before the rollup, not after it.

## Performance

## Breaking Changes
