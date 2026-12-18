# Skyline-PRISM (C#) dotnet-vNEXT Release Notes

Working draft for the next C# (.NET) release. Append entries as they land on the development branch;
rename to `RELEASE_NOTES_dotnet-v{version}.md` at release time - the release workflow publishes this file
as the GitHub Release description and fails if it is missing.

## New Features

- **Every quant report writes `quant/sample_metadata.csv`**: the samples the analysis ran on, with the
  run's metadata columns and the columns joined from an additional metadata CSV that the analysis used
  (grouping, trend axis, restriction, subject, covariates, marker grouping). A contrast grouped on a
  joined column (`--additional-metadata`, or the tool's Additional metadata input) used to name a
  column that nothing in the output directory defined - `quant_parameters` recorded only the joined
  file's path, usually on the machine that ran it - so an output uploaded to Panorama could not be
  read back. The file holds the result of the join, which matches samples by value, so a reader needs
  no matching of its own. Joined columns the analysis did not read are left out: such a table is often
  clinical, and `prism publish` uploads this directory. The run's own `sample_metadata.csv` is still
  never rewritten.

## Bug Fixes

- **A quant report no longer fails part-way when one of its files is open in Excel.** It now checks
  first, names the open file, and writes nothing; before, it stopped at the first file it could not
  write, with some files from the new report and some from the previous one.

## Performance

## Breaking Changes
