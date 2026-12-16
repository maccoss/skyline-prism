# Skyline-PRISM (C#) dotnet-vNEXT Release Notes

Working draft for the next C# (.NET) release. Append entries as they land on the development branch;
rename to `RELEASE_NOTES_dotnet-v{version}.md` at release time - the release workflow publishes this file
as the GitHub Release description and fails if it is missing.

## New Features

- **`prism run -m` takes the Skyline documents themselves** (`-m plate1.sky plate2.sky`, or
  `.sky.zip`), and every replicate annotation reaches `sample_metadata.csv`. A scripted run had to
  export a Replicates report first, and the shipped `Skyline-PRISM-Replicates.skyr` can name only the
  built-in columns - so the study's annotations (subject, group, stage, timepoint) were left out of
  the output although the document held every one of them, and nothing said so. PRISM now reads each
  replicate's Sample Type, Batch Name, Analyte Concentration, Sample Dilution Factor and annotation
  values from the document header, without Skyline, and parses them as it parses an exported report.
  The Skyline tool was never affected: it builds the report for each document.
- **Every quant report writes `quant/sample_metadata.csv`**: the samples the analysis ran on, with the
  run's metadata columns and every column joined from an additional metadata CSV. A contrast grouped
  on a joined column (`--additional-metadata`, or the tool's Additional metadata input) used to name a
  column that nothing in the output directory defined - `quant_parameters` recorded only the joined
  file's path, usually on the machine that ran it - so an output uploaded to Panorama could not be
  read back. The file holds the result of the join, which matches samples by value, so a reader needs
  no matching of its own. The run's own `sample_metadata.csv` is still never rewritten.

## Bug Fixes

## Performance

## Breaking Changes
