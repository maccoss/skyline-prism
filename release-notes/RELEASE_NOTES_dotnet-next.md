# Skyline-PRISM (C#) dotnet-vNEXT Release Notes

Working draft for the next C# (.NET) release. Append entries as they land on the development branch;
rename to `RELEASE_NOTES_dotnet-v{version}.md` at release time - the release workflow publishes this file
as the GitHub Release description and fails if it is missing.

## New Features

- **`prism run` reads Skyline documents on Panorama in place, without Skyline.** An input can now be the
  https address of a `.sky.zip` on Panorama, or a `.skyp` pointer to one. PRISM fetches only the
  document's `.sky` from the archive with HTTP range requests, never the chromatograms (`.skyd`) or
  libraries, and writes the PRISM transition report and replicate metadata (sample types and replicate
  annotations) to `<output-dir>/remote_documents/`. On a 250 MB Panorama Public archive that was 233 KB
  downloaded in 3 requests, against downloading and extracting the whole archive and running Skyline
  before. It works on Linux and macOS, is reused on a re-run while the file on the server keeps its size,
  and reads a folder that is not public with the Panorama sign-in `prism publish` already uses
  (`PRISM_PANORAMA_API_KEY`, or one saved by PRISM, PanoramaBridge or LabOps), over https only. The report
  equals Skyline's own export of `Skyline-PRISM.skyr` cell for cell, except that AcquiredTime is the
  document's local time (see `docs/remote-documents.md`); small molecules and crosslinked peptides are
  not read this way. The reading comes from ProteoWizard's SkylineAlgorithms library. The Skyline tool's
  window does not take a Panorama address yet.

## Bug Fixes

## Performance

## Breaking Changes
