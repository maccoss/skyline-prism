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
- Choosing a different additional metadata file now always reaches the Markers pane. It kept the previous
  file's columns when the new file matched nothing, or was chosen before the Differential pane had loaded.

## Performance

## Breaking Changes
