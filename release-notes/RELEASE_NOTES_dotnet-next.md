# Skyline-PRISM (C#) dotnet-vNEXT Release Notes

Working draft for the next C# (.NET) release. Append entries as they land on the development branch;
rename to `RELEASE_NOTES_dotnet-v{version}.md` at release time - the release workflow publishes this file
as the GitHub Release description and fails if it is missing.

## New Features

## Bug Fixes

- **Fixed: the Tool Store's "More Information" link went to skyline.ms instead of PRISM's own page.**
  The tool manifest gave `https://skyline.ms` as the provider URL, which Skyline shows as that link,
  both in Skyline's Tool Store and on the skyline.ms tool page. It now goes to
  https://github.com/maccoss/skyline-prism/, where the documentation is.

## Performance

## Breaking Changes
