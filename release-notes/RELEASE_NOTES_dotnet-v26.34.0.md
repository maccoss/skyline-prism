# Skyline-PRISM (C#) dotnet-v26.34.0 Release Notes

**Two groups can now be compared along an axis, and enrichment works for species other than human
and mouse.** A new interaction design asks whether two groups change differently along a numeric
column such as days to whelping. Enrichment recognises about 120 species, submits a protein with no
gene symbol by its UniProt accession, can go through human orthologs, and no longer queries an
unknown species as human; the Differential pane now shows and chooses the organism. The quant
report's detection test is opt-in, and the instrument-file reader is built from ProteoWizard master.
No peptide or protein quantity changed.

## New Features

- **A new differential design asks whether two groups change differently along an axis.**
  `prism differential --design interaction --group-by Sample_Group -a Pseudopregnant -b Pregnant
  --trend-over Days_to_Whelp [--subject Subject_ID]` fits `log2 ~ 1 + group + x + group:x` (plus any
  `--adjust-for` covariates) and tests the `group:x` coefficient with the moderated t under any prior.
  The effect is the coefficient times the span of the axis - the difference between the two arms'
  modeled changes across the observed range - so `--min-log2fc` means what it means on a trend;
  positive means B rises faster than A, and `differential.csv`'s header and the quant report both say
  so, with the span. With `--subject`, each subject's samples are modeled as correlated, as the
  blocked design does it. Pinned to limma: unblocked by a new `interaction.json` (inmoose `lmFit` +
  `eBayes`), blocked by R limma's `time_by_group` case in `blocked.json`. On the mink plasma EV
  prototype it reproduced the hand-written analysis to 1.7e-13 in log2fc once both used the same
  intra-subject correlation. In the tool it is the Differential pane's **Group × trend** design, and
  clicking a point plots both arms against the axis with each arm's line. See "Do two groups change
  differently?" in `docs/differential-analysis.md`.
- **Show Command Line now includes the Differential pane's `prism differential ... --report` line**,
  built from the same request the Quant report button runs.
- **Enrichment works for non-model species.** The UniProt species codes PRISM recognises grew from 18
  to about 120 (the American mink, `_NEOVI` → `nvison`, the ferret, polar bear and giant panda among
  them), each checked against g:Profiler's organism list. A protein with no gene symbol - most of a
  mink run - is now submitted by its UniProt accession: on the mink plasma EV run, 5,586 of 5,719
  proteins reach a g:Profiler gene, against 3,497 by symbol alone; a human run is unchanged.
  `prism differential --report --enrichment-orthologs hsapiens` maps every tested protein to its
  human orthologs with g:Orth and enriches there, for a species whose own annotation is thin; the
  report says how many proteins mapped. The report, console and `quant_parameters` name the organism
  and the mode. See "Enrichment for non-model species" in `docs/differential-analysis.md`.
- **The Differential pane chooses the enrichment organism.** A new **Enrichment** section in its
  settings column holds an **Organism** box, filled with PRISM's guess and where it came from
  ("Inferred from the UniProt entry names (_NEOVI)"), which takes another organism from the list or
  any g:Profiler id, and a **Human orthologs (g:Orth)** box. Both reach the Quant report and Show
  Command Line. When the protein names carry no UniProt species code, the guess now comes from the
  species the run's FASTA headers name (`OS=` / `OX=`, or NCBI's `[Genus species]`), in the pane,
  the report and `prism differential` alike.

## Bug Fixes

- **A PRISM window left open across a .NET update now asks to be restarted** instead of showing
  stack traces. A window open for five days through a .NET 10.0.14 to 10.0.15 update showed a
  `DllNotFoundException` dialog seven times in six seconds when Windows reported a pen or touch device:
  the update had deleted the folder WPF was loaded from, and WPF had not yet loaded its pen support.
  PRISM now notices when the .NET runtime or its own tool folder has gone from disk since it started,
  shows one message naming the missing file and asking for a restart (from Skyline's Tools menu or
  the Start Menu shortcut), and only logs later faults to `prism-tool.log`. Errors in a normal session are shown as before. See
  `dotnet/src/SkylinePrism.App/StartupFiles.cs`.

## Breaking Changes

- **The quant report's detection test is now off unless asked for.** `prism differential --report
  --detection`, or the new **Detection** box beside the pane's Quant report button, runs it as before
  (Fisher, McNemar when paired, the Firth GLM when adjusted, on DetectionQValue < 0.01). Without it the
  report's Detection section, the console and `quant_parameters` (`detection: enabled: false` with a
  `not_run:` reason) say it was not run, and the recorded command does not ask for it. On ordinary
  proteins the test repeated the abundance test - on the mink plasma EV data its top peptides all
  belonged to proteins the moderated t had already called - and over about 60,000 peptides at 11 vs 13
  samples Benjamini-Hochberg leaves only perfectly separated peptides. It is for genuinely on/off
  features such as cryptic-exon peptides. See "Detection is off by default" in
  `docs/differential-analysis.md`.
- **Enrichment no longer queries an unknown species as human.** A run whose protein names carry no
  UniProt species code, or a code with no g:Profiler organism, used to be enriched as `hsapiens`;
  the symbols that happened to match human genes were enriched against human annotations and the
  result read as the species' own. Enrichment is now skipped with the reason in the report, on the
  console or status line, and in `quant_parameters` (`enrichment: not_run:`). Name the organism with
  `--organism`, and add `--enrichment-orthologs hsapiens` to reach human annotations deliberately.
- **Building the instrument-file reader from source now takes a ProteoWizard/pwiz master checkout**,
  passed as `-p:PwizDir=<repository root>` or cloned to `../../ProteoWizard/pwiz` from this repository.
  The .NET 10 pwiz port the reader is built from was merged into pwiz master (ProteoWizard/pwiz#4619)
  and its old `pwiz-sharp/` folder is gone, so a checkout of the former `chambem2/pwiz-sharp` branch,
  or a `-p:PwizSharpDir` pointing at its `pwiz-sharp/` folder, now builds PRISM without the reader
  (`PwizSharpDir` is still read as the repository root, with a warning). Released artifacts are
  unaffected in what they can read: the tool zip and every `prism` CLI archive still carry the
  Thermo reader, now built from a pinned pwiz master commit, and the checkout the release workflow
  makes for it shrank from ~243 MB to ~21 MB. See `dotnet/Pwiz.props` and
  `.github/actions/checkout-pwiz/action.yml`.
