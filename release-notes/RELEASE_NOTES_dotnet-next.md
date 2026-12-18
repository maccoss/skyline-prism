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
  replicate's Sample Type, Analyte Concentration and annotation values from the document header,
  without Skyline, as the Skyline tool's own Replicates report shows them - a true/false annotation is
  `True` or `False`, although the document stores only the checked ones. Batch Name and Sample
  Dilution Factor are added when a replicate sets them. A calculated annotation is left out, since
  Skyline stores no values for one, and the run log names it. The Skyline tool was never affected:
  it builds the report for each document.

- **Every quant report writes `quant/sample_metadata.csv`**: every sample in the matrix, with the
  run's metadata columns and every column joined from an additional metadata CSV. A contrast grouped
  on a joined column (`--additional-metadata`, or the tool's Additional metadata input) used to name a
  column that nothing in the output directory defined - `quant_parameters` recorded only the joined
  file's path, usually on the machine that ran it - so an output uploaded to Panorama could not be
  read back. The file holds the result of the join, which matches samples by value, so a reader needs
  no matching of its own. The run's own `sample_metadata.csv` is still never rewritten.

## Bug Fixes

- **A `-m` file that does not exist now stops `prism run`, before the merge.** It was skipped without
  a word, and that document's replicates were typed by their names instead - so a typo in a path
  could cost a plate its references and QCs, and ComBat its anchors, with nothing in the log.
- **A line break inside a replicate annotation no longer splits its row of `sample_metadata.csv`.** It
  is written as a space; every reader of the file reads it a line at a time.
- **A quant report no longer fails part-way when one of its files is open in Excel.** It now checks
  first, names the open file, and writes nothing; before, it stopped at the first file it could not
  write, with some files from the new report and some from the previous one.

## Performance

## Breaking Changes
