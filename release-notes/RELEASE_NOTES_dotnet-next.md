# Skyline-PRISM (C#) dotnet-vNEXT Release Notes

Working draft for the next C# (.NET) release. Append entries as they land on the development branch;
rename to `RELEASE_NOTES_dotnet-v{version}.md` at release time - the release workflow publishes this file
as the GitHub Release description and fails if it is missing.

## New Features

- **Added a Documentation page to the Skyline Tool Store listing.** The tool zip now carries
  `tool-inf/docs/index.html`, which skyline.ms shows as a **Documentation** button: a one-page guide to
  installing PRISM, a first run, sample types and batches, the Visualization views, the output files and
  Panorama publishing, with six screenshots and links to the full documentation on GitHub. It is
  refreshed with every upload. `verify-zip-contents.ps1` now fails a package whose page refers to a
  file the zip lacks, and looks for the logo only directly in `tool-inf/`, as Skyline and the Store do.

## Bug Fixes

- **Fixed: the Tool Store's "More Information" link went to skyline.ms instead of PRISM's own page.**
  The tool manifest gave `https://skyline.ms` as the provider URL, which Skyline shows as that link,
  both in Skyline's Tool Store and on the skyline.ms tool page. It now goes to
  https://github.com/maccoss/skyline-prism/, where the documentation is.

## Performance

## Breaking Changes
