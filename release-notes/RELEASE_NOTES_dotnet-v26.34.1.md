# Skyline-PRISM (C#) dotnet-v26.34.1 Release Notes

**The quant report now names the PRISM that ran the analysis.** A patch release with one fix: a
differential rerun on an existing output directory with a newer PRISM showed only the version that
produced the directory. No peptide or protein quantity, and no differential result, changed.

## Bug Fixes

- **The quant report names the PRISM that ran the analysis.** Its Analysis Information header names the
  version that produced the output directory (from `parameters.json`), so a differential rerun with a
  later release read as if the earlier one had run it. The Quantification Parameters table now has an
  Analysis row with the version and date of the analysis, noting when the outputs came from another
  version, and `quant_parameters.yaml` / `.json` record `prism_version` and `analyzed_at`.
