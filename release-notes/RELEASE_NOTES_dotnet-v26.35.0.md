# Skyline-PRISM (C#) dotnet-v26.35.0 Release Notes

**The Skyline Tool Store listing now has a Documentation page and links to PRISM's own site.** A feature
release for the tool's listing on skyline.ms; the pipeline and its numbers are unchanged from 26.34.2.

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
