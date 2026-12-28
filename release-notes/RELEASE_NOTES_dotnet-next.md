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
- An additional metadata table with blank column headers, as a spreadsheet can save, no longer adds unnamed
  columns, and a header used more than twice no longer loses values.

## Performance

## Breaking Changes
