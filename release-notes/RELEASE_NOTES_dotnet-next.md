# Skyline-PRISM (C#) dotnet-vNEXT Release Notes

Working draft for the next C# (.NET) release. Append entries as they land on the development branch;
rename to `RELEASE_NOTES_dotnet-v{version}.md` at release time - the release workflow publishes this file
as the GitHub Release description and fails if it is missing.

## New Features

## Bug Fixes

- A replicate with no sample type or batch in its own Skyline document no longer takes them from a
  replicate of the same name in another document. A pool left as `Unknown` in one plate's document was
  typed by a different plate's pool of that name, and the sample name patterns were never tried. The type
  now comes from those patterns, and a missing batch is the one the rest of the replicate's document has,
  if there is just one. If you set the sample types in only one plate's document, set them in all of them:
  the run log now names each replicate this affects. Only runs that give one metadata file per report are
  affected.

## Performance

## Breaking Changes
