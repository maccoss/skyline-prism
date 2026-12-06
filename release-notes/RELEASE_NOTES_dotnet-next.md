# Skyline-PRISM (C#) dotnet-vNEXT Release Notes

Working draft for the next C# (.NET) release. Append entries as they land on the development branch;
rename to `RELEASE_NOTES_dotnet-v{version}.md` at release time - the release workflow publishes this file
as the GitHub Release description and fails if it is missing.

## New Features

## Bug Fixes

- **The quant report names the PRISM that ran the analysis.** Its Analysis Information header names the
  version that produced the output directory (from `parameters.json`), so a differential rerun with a
  later release read as if the earlier one had run it. The Quantification Parameters table now has an
  Analysis row with the version and date of the analysis, noting when the outputs came from another
  version, and `quant_parameters.yaml` / `.json` record `prism_version` and `analyzed_at`.

## Performance

## Breaking Changes
