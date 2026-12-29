# The Skyline external tool

PRISM ships as a Skyline external tool: a Windows window that runs the pipeline on one or more Skyline
documents and then shows interactive plots of the result. Installation is in the
[README](../README.md#skyline-external-tool-windows); this describes what the window does.

Once installed, it is on Skyline's **Tools** menu. Launched from there, it connects to that Skyline
instance, and the line under the title says so.

![Skyline-PRISM on Skyline's Tools menu](../images/gui/00-skyline-tools-menu.png)

It also runs **standalone** — double-click the installed `SkylinePrism.exe` and you get the same window
with no Skyline attached. Everything below works except the parts that talk to a document (exporting from
an open document, and the two-way selection on the Dynamic Range plot).

> Anything the tool can do, the `prism` CLI can do too. **Show Command Line** (bottom of the window)
> gives the exact `prism run` invocation for the current settings, which is the supported way to move a
> configuration to a headless or Linux machine.

## Tabs

The window splits in two at the top. **Analysis** is about producing results; **Visualization** is
about reading them. The output directory, **Run PRISM** and **Stop** sit above both, because they
apply either way.

**To look at an earlier run, point the output directory at its folder** (**Browse...**). Nothing
re-runs: every Visualization pane reads from that directory (QC Plots reloads at once if it is on
screen; the others reload when you next open them); **Open QC Report** opens the `qc_report.html` in
it, and **Publish to Panorama...** publishes it. After a run that was stopped or failed, neither button
is offered for that directory until a run there finishes, because its report is the previous run's. **Open provenance...**, beside **Run PRISM**, loads the settings that run used from its
`parameters.json` into the Settings tab. While a run is in progress the output directory is read-only
and **Browse...** is disabled, since the run is writing into it.

### Analysis

| Tab | What it is for |
|-----|----------------|
| **Inputs** | The documents/reports to process, one per batch, each with a batch label |
| **Settings** | Pipeline options, in the order the stages run |
| **Log** | The full run log — the first place to look when something is slower or emptier than expected |

![The Inputs tab with three Skyline documents, one per plate](../images/gui/01-inputs.png)

*Inputs: one Skyline document per plate, each with its own batch label. The status column shows each
document's report once it has been exported.*

![The Settings tab listing the pipeline stages in order](../images/gui/02-settings.png)

*Settings: the pipeline stages in the order they run, from transition rollup through ion accounting.*

**Peptide normalization** and **Protein normalization** are separate boxes, and the second is applied to
the proteins rolled up from the normalized peptides:

| Box | Choices | Default |
|-----|---------|---------|
| **2. Peptide normalization** | `rt_lowess`, `median`, `tic`, `quantile`, `none` | `rt_lowess` |
| **6. Protein normalization** | `median`, `tic`, `quantile`, `none` | `median` |

The defaults assume that most peptides do not change between samples, which holds within one kind of
sample. **To compare different kinds** - total plasma against vesicles captured from it - choose `tic` in
both boxes. It scales each sample by its MS1 total ion current area, which the PRISM report already
exports. Three things to know:

- With `tic` peptides, `median` or `quantile` proteins take the difference back out. The tool says so
  beside the box and leaves the choice to you.
- If each kind of sample is its own document, untick both ComBat boxes. Documents are the batches, so ComBat
  would remove the difference between them. The Log warns when the batches look like the groups being compared.
- The run stops before the rollup, naming the samples, if any has no TIC area (Skyline has none for a file
  without MS1 scans).

See [methods.md](methods.md#ms1-tic-normalization) for what `tic` assumes and
[output_files.md](output_files.md#tic_normalizationcsv) for the factors a run records.

`vsn` is no longer offered, because it compressed fold changes. **Open provenance...** on a run that used it
selects `median` in its place and says so.

**Anchor ComBat on the Standard samples** needs the same reference material in every batch. Tick it when the
batches are not well balanced and blocked (different case/control ratios per plate, say), or when you want
the results relative to that material. Run two or more Standard replicates per batch if you can, and compare
the QC sample CVs of a run with it on and a run with it off (into another output directory): on a real cohort
with about one per batch, anchoring made them worse (20.3% to 25.7%). The before and after CVs of a single
run do not show that, because "before" is before normalization too. The log names any batch with no Standard, or only one. The tool
has no setting for `batch_correction.auto_revert`, which keeps the uncorrected data when the control CV gets
worse, and does not carry it over from a `parameters.json` you open; for that, run `prism` from the command
line with it in the config. See
[methods.md](methods.md#reference-anchored-combat-single-point-calibration-with-empirical-bayes-shrinkage).

Transitions marked non-quantitative in Skyline are left out of every run, and one marked in any document is
left out of all of them; the Log says how many. A report exported by dotnet-v26.36 or earlier does not carry
the flag, so its marked transitions are still used and the Log warns: export it again to have them left out.
See [methods.md](methods.md#non-quantitative-transitions).

![The Log tab at the end of a run](../images/gui/03-log.png)

*Log: the full run log, here ending with the per-file ion-accounting summary.*

### Visualization

Chosen from the list down the left-hand side rather than from a tab strip, because the plots are
expected to keep arriving and a strip stops being readable at around eight of them. Each pane keeps
its own state — zoom, ticked replicates, matrices already read — while you are on another one.

| Pane | What it is for |
|------|----------------|
| **QC Plots** | Normalization and batch-correction diagnostics (CV, PCA, intensity, RT, correlation). The PCA groups by the Replicates report, `sample_metadata.csv` (`batch`) and any attached additional metadata CSV, and any component pair up to PC6 |
| **Spectrum density** | How many precursors a single DIA spectrum had to resolve at once |
| **Dynamic Range** | Log10 abundance against abundance rank, over the corrected matrices |
| **Ion accounting** | How many ions reached the detector, and what share of them a peptide sequence explains |
| **Differential** | limma moderated-t contrast (volcano, peptide detection, enrichment) between two sample groups |
| **Markers** | Row z-scored heatmap + per-group boxplot for a protein panel |

A pane with nothing to draw yet shows a sentence saying why, on a panel with no axes — deliberately,
so an empty result cannot be misread as a flat measurement.

![QC Plots showing a sample PCA of the raw protein matrix, colored by sample type](../images/gui/04b-qc-pca-raw.png)

*QC Plots, PCA of the raw protein matrix colored by `SampleType`. Each kind of control injection
(orange, red) forms a tight cluster, while the study samples (blue) spread much more widely.*

![The same PCA with View set to Corrected](../images/gui/04c-qc-pca-corrected.png)

*The same plot with **View** set to **Corrected**. Toggling **View** is how you compare a matrix before
and after normalization (and batch correction, when ComBat is on); **PCs** picks any component pair up
to PC6.*

![QC Plots showing the control-correlation heatmap](../images/gui/04-qc-plots.png)

*QC Plots, **Control correlation**: pairwise correlation of the control samples. Each control type
should correlate tightly within itself.*

---

## How PRISM reaches Skyline

Three different mechanisms, chosen by what each input is. Worth knowing, because they have different
capabilities and only one of them is currently affected by a Skyline bug.

| Input on the Inputs tab | Mechanism | Report format |
|---|---|---|
| **Open in Skyline** | Live JSON-RPC to the running instance | **parquet** |
| **Skyline document (.sky)**, closed | `SkylineRunner` — launches the installed Skyline headlessly and opens the document with `--in` | **parquet** |
| **Shared archive (.sky.zip)**, e.g. from PanoramaWeb | extracted once, then as above — Skyline’s command line cannot open an archive | **parquet** |
| **Exported report** | Nothing; the file is used in place | as supplied |

A run may mix all three freely: the merge reads parquet and CSV in the same pass, so ten closed
documents, an open one and a report you exported last week combine into one cohort.

The live connection needs a Skyline with the JSON-RPC interface: so far that is Skyline-daily only, not
any Skyline release, nor an older Skyline-daily. Such a Skyline still launches the tool and passes it a
connection, but listens only on its legacy tool-service pipe. So before using the connection, PRISM looks
in the pipe list (`JsonRpcAvailability`): the JSON pipe is normally there at once, and if after 3 s only the
legacy pipe is, PRISM reads the launching Skyline's executable (its parent process), says which Skyline it
was started from and what to do - install Skyline-daily, which sits beside a Skyline release, or restart or
update an old Skyline-daily - and carries on as if started standalone. If neither pipe is there, the
Skyline that launched PRISM has closed, and the status line says so rather than "Connected". The check is
on the pipe, not the version number, so a Skyline release that has the interface connects without PRISM
knowing its version.

`SkylineCmd.exe` is a fourth way to reach Skyline, used for one job only: reading a DIA acquisition's
isolation windows out of a data file for the Spectrum density tab. That runs against a **throwaway**
document (`--new`) so your own is never touched, and `--new` currently **hangs** through SkylineRunner —
observed on Skyline-daily 26.1.1.209, reproducible with Skyline's own runner, and raised with the Skyline
developers. `SkylineCmd` does the same work in ~9 s.

> The reverse trade also exists: `SkylineCmd` cannot write parquet at all (its `.exe.config` lacks the
> Parquet.Net binding), which is why report export uses SkylineRunner. Report export opens an existing
> document, so it is unaffected by the `--new` stall. `PRISM_SKYLINECMD` forces `SkylineCmd` if you ever
> need to — at the cost of CSV instead of parquet.

---

## Dynamic Range

Log10 abundance against abundance rank — the shape of Skyline's Relative Abundance plot — computed from
the **corrected** PRISM matrices (`corrected_proteins.parquet` / `corrected_peptides.parquet`).

![Dynamic Range plot of protein abundance against rank, with an EV marker list labeled](../images/gui/06-dynamic-range.png)

*Dynamic Range at the protein level, with the **EV markers (extended)** protein list switched on and
labeled. Clicking a point selects that protein in Skyline.*

Switch between **Protein** and **Peptide**, and average over **All** replicates or any subset you tick.
Abundances are averaged on the **linear** scale and only then log-transformed, and anything never measured
in the selection is dropped rather than plotted at zero. Changing the replicate selection re-ranks
everything, because the ordering depends on what is being averaged.

### Viewing another rollup

The **Rollup** drop-down re-rolls the proteins under any method — **sum**, **median polish**, **top N**,
**MaxLFQ**, **iBAQ** — whatever the run itself used. This is not cosmetic: the method decides what the y
axis *is*. A summing method carries the peptide count into the answer, so a protein with 121 peptides
outranks one with 44 partly for having more of them; median polish estimates the level of a typical
peptide and does not; **iBAQ divides by the theoretical peptide count and is the only one of them meant
for comparing one protein against another**. Sum is what Skyline's Relative Abundance plot shows.

- **As run** (the default) reads `corrected_proteins.parquet` — the run's own numbers.
- Any other choice re-rolls `corrected_peptides.parquet` with that method, using the run's own
  `min_peptides` / `topn` settings so the method is the only thing that changes. It does **not** re-run
  parsimony or the protein-level normalization and batch correction, so it shows the shape and ordering
  that method gives rather than the numbers a re-run would produce. The status line says
  `[recomputed from corrected_peptides]` whenever that is what you are looking at.
- Shared peptides count toward every group they map to (the pipeline's default `all_groups`). A run
  configured for `unique_only` or `razor` is not reproduced here — which group parsimony gave a shared
  peptide to is not recorded per peptide in the peptide matrix.
- **iBAQ** needs a FASTA, taken from the run's `protein_rollup.ibaq.fasta_path` or `parsimony.fasta_path`.
  Without one it divides by the *observed* peptide count instead, and the status line says so — that is a
  materially different quantity, closer to a per-peptide mean than to an absolute-abundance estimate.

The digest and the rollup run off the UI thread with a progress bar, so a large cohort does not look like
a hang; the theoretical counts are cached, so flipping back to iBAQ is instant. The drop-down is grayed
out at peptide level — there is no protein rollup below a peptide.

The rollup needs `corrected_peptides.parquet`, so an output directory without one — an older run, or
one whose peptide arm never finished — can only show **As run**.

### Selection works in both directions

- **Click a point** → that protein or peptide is selected in Skyline's document tree. At peptide level it
  selects the *peptide* node, so its chromatograms come up.
- **Select in Skyline** → the matching point is ringed on the plot. This follows the Targets tree and the
  document grids, and it follows a selection made at *any* depth: with a transition selected, the protein
  plot rings the protein containing it.
- **The per-feature window** opens on a click, as on the Volcano: that protein or peptide's log2
  abundance in every replicate the plot averages, one box per sample type, with each replicate named on
  hover. While it is open it follows a selection made in Skyline as well (it is not raised over Skyline
  when it does). Under a rollup override the plotted protein is recomputed but the window shows the run's
  own rollup, and says so.

Modified peptides are matched by modification *position*, not by name, because PRISM carries the
report's Unimod form (`C(unimod:4)`) and Skyline's tree names peptides by mass (`C[+57.021464]`). The
exact name is always tried first.

The status line under the plot names whatever was matched. Because PRISM runs its own parsimony, which can
group proteins differently from the document, it reports **every** protein group a peptide belongs to
rather than implying a single assignment.

> Following Skyline's selection polls the document (Skyline cannot notify us), so it runs only while this
> tab or the Differential pane is on screen. It stops when you switch away or close the window.

### Checking a marker normalization

Two extra entries appear in the **Plot** picker on the QC Plots tab while **Normalize to a protein
list** is ticked on the Settings tab - hidden otherwise, since only a run with it on writes the file
they read. They are the two halves of the panel's PC1, read from `marker_normalization.csv` — the numbers the
run actually subtracted, not a recomputation — so **Level** and **View** are grayed out for them: there
is one score per replicate for the whole run, with no before/after and no peptide/protein version.

- **Marker score** — the per-sample score, one column per **Group-by** value. Set Group-by to the
  study's condition. The score is supposed to measure how much of the captured material a sample
  contributed, so it should track section size or input amount. **If it separates the study groups, the
  panel is tracking the phenotype**, and normalizing on it removes the finding along with the capture.
  That judgement cannot be automated — the same separation is what you would see if the biology really
  does change the marked material — which is why it is a plot and not a warning.

  **Hover a point to read its replicate name**, as on the PCA plot. Points are jittered within their
  column so that overlapping scores stay separable, so the horizontal position carries no meaning —
  hovering is how you tell which injection an outlying score belongs to.
- **Marker loadings** — each marker's PC1 contribution, largest first, with opposing markers in red.
  Opposing signs are normal and are why the score is PC1 rather than a mean. The title gives the largest
  marker's share of the axis and says so when it is over half: a panel carried by one protein is a
  single-protein normalization wearing a panel's clothes.

The replicate picker applies to **Marker score**, so a suspicious group can be isolated. **Group-by** is
grayed out for **Marker loadings**, which draws one bar per protein in the panel — grouping or filtering
replicates cannot change it.

Marker score refuses to draw above 12 Group-by values and names a better column instead: one column per
subject cannot show whether the *study's* groups separate, which is the only question it asks. Past six
groups the legend gives way to per-group counts on the tick labels, so a group of 2 and a group of 40
stay distinguishable.

### Protein lists

Named sets of proteins — plasma contaminants, EV markers, endothelial markers — each with its own color
and an on/off tick. Define them in **Protein lists…**, or import from a text/CSV file. They are saved per
user, so the same lists are available in every project and output directory.

The **Protein lists…** button is on the Settings tab as well, beside the marker-normalization picker,
because a panel usually has to be curated before it can be selected there. It is the same editor and the
same one set of lists; a list created from either place is immediately selectable in the picker.

### Predefined and your own

The editor has two tabs. **Predefined** holds the 65 panels PRISM ships, under collapsible category
headings; **My lists** holds yours, as a flat list. The
split is not cosmetic: a predefined panel is **read-only**, so it means the same thing on every machine,
which is what makes one citable in a methods section. **Duplicate to my lists** makes an editable copy.
Ticking a predefined panel stores only whether it is shown and labeled — not a copy of its members — so a
panel you have turned on still picks up any later correction to it.

A list of yours with the same name as a shipped one **wins that name**; the shipped panel stays reachable
as `<name> (PRISM)`. Worth knowing, because a saved list curated for *highlighting* will otherwise stand
in for a shipped panel built for *normalizing* — same name, different purpose, different answer.

Shipped panels arrive **unticked**, so nothing is colored until you ask for it. All of them can also name
a marker normalization (`marker_normalization.protein_list` — see [parameters.md](parameters.md) for the
keys and [methods.md](methods.md#marker-protein-normalization) for what the normalization does).

The headings are not cosmetic - they separate panels by **what they are for**, which matters more than
their membership:

| Category | Panels | What it is for |
|---|---|---|
| **Normalizers** | `EV markers (core)`, `Glomerulus`, `Histones (proteomic ruler)`, `Ribosomal proteins`, `Mitochondrial content`, `White matter`, `Gray matter` | Proportional to how much material was captured, and *not* to the phenotype. Each answers a different "per unit of": marked material, glomerulus, **cell** (histones), biosynthetic capacity, mitochondrion, dissected tissue |
| **Plasma and blood** | `Classic plasma proteins`, `Free soluble acidic plasma proteins`, `Immunoglobulin and complement`, `Lipoproteins (LDL/VLDL/HDL)`, `Platelet microparticles`, `EV markers (extended)` | What is in the sample matrix. Good for highlighting; usable as a denominator only where the biology under study does not move them |
| **Endothelial** | Arterial, venous, capillary, pan-endothelial, brain/BBB, liver sinusoidal, kidney glomerular | Vascular bed identity — which endothelium a signal comes from |
| **Epithelial** | Pan-epithelial, kidney tubule, intestine, lung | Epithelial identity, kept separate from endothelial: different tissues that happen to alliterate |
| **Readouts and contamination** | `Hemolysis`, `Fibrinogen`, `Keratin contamination`, `Tubular contamination`, `Common contaminants (cRAP)`, `Housekeeping proteins` | Their abundance **is** the problem being looked for, so dividing by it removes the evidence |
| **Pathways and processes** | Oxidative phosphorylation, glycolysis, TCA cycle, proteasome, lysosome, spliceosome/hnRNP, extracellular matrix, actin cytoskeleton, antigen presentation, acute phase response, chaperones, redox, DNA damage repair, autophagy, unfolded protein response, innate immune signaling, apoptosis, fatty acid oxidation, cell cycle, epithelial-mesenchymal transition, hypoxia response, glucose and lipid metabolism, insulin signaling | For seeing where a process sits on a plot. Normalizing to one would remove the biology under study |
| **Brain and neurodegeneration** | `Neuronal markers`, `Astrocyte markers`, `Microglia markers`, `Oligodendrocyte and myelin` (identity); `Alzheimer's disease`, `Parkinson's disease` (+ RAB substrates, lysosomal), `ALS and FTD`, `Huntington's disease`, `Synaptic proteins`, `Brain fluid-like proteins` (display) | Cell types can be denominators; the disease panels cannot — in a study of them, their abundance *is* the result. `White matter`/`Gray matter` sit under Normalizers, with the caution below |

**Readouts and pathways are refused by `marker_normalization`** rather than merely discouraged — naming
one gives an error explaining why. Both fail for the same reason: their abundance is the signal, not the
scale, so dividing by it removes exactly what you were looking for. That failure is otherwise silent —
the run succeeds and the numbers look plausible.

The pathways are hand-written and sized for a plot (15–35 members) rather than imported from an ontology,
which keeps them free of anyone's redistribution terms (KEGG in particular cannot be shipped) and stops a
single panel coloring a tenth of the points. For a pathway that is not here, import a gene list from
Reactome or MSigDB into a list of your own.

One pathway is read differently from the rest. **`Insulin signaling` is regulated by phosphorylation, not
by abundance**: its members are present whether or not the cascade is active, so a flat panel is the
expected result and says nothing. It earns its place on a phospho-enriched run, where the sites are the
measurement. For abundance work, `Glucose and lipid metabolism` measures what the pathway *does* rather
than what it is made of. `Epithelial-mesenchymal transition` is also read as a **balance** — its
epithelial and mesenchymal halves move in opposite directions — rather than as a total.

Two details worth knowing:

- **`Histones (proteomic ruler)`** follows Wisniewski et al., *Mol Cell Proteomics* 2014
  ([doi:10.1074/mcp.M113.037309](https://doi.org/10.1074/mcp.M113.037309)): summed histone signal tracks
  DNA, and therefore cell number. It is deliberately comprehensive and carries both the current HGNC and
  the legacy `HIST1H*` nomenclatures. PRISM gives a *relative* per-cell adjustment, not the paper's
  absolute copy-number scaling.
- **`Common contaminants (cRAP)` is listed by accession, not gene symbol** — deliberately. These are
  non-human proteins: `ALB` for bovine serum albumin would match *human* albumin, and `ENO1` would match a
  yeast enolase spike-in rather than the housekeeper. Nor is the UniProt entry name safe: `ALBU_BOVIN`
  reduces to `ALBU`, and so does human `ALBU_HUMAN`, because species suffixes are stripped so panels work
  across human and mouse. The panel carried `ENO1_YEAST` and `TRYP_PIG` until that was noticed, which
  colored human alpha-enolase as a contaminant on every human run; a test now holds every member of the
  panel to the UniProt accession pattern.

  So that the panel is still readable, a member may be written `<accession> = <name>` —
  `P00761 = Trypsin (porcine)`. **Everything left of the `=` is matched; everything right of it is only
  displayed.** The syntax works in your own lists too, and is worth using anywhere you list accessions.
  It is a starting set; import your search's cRAP FASTA to extend it.

Panels carry mouse symbols wherever the ortholog is named differently (`Hbb-bs`, `Ighg2a`, `Lyz1`).
Matching is case-insensitive, so a conserved symbol needs no help.

Two things about the kidney panels are deliberate and worth knowing before trusting them on a new cohort:

- The glomerular panel is weighted toward **structure**. `NPHS1`/`NPHS2` are left out because podocyte
  loss *is* the phenotype in most glomerular disease, and a score dominated by them would regress out the
  finding along with the capture; `COL4A1`/`COL4A2` are left out because they are ubiquitous basement
  membrane and would make the score track any basement membrane rather than the GBM. Check how many of
  the panel are quantified, and whether PC1 separates large sections from small ones (capture — what you
  want) rather than diseased from control (pathology — what you do not).
- **Tubular contamination is not a normalizer.** Its abundance *is* the contamination; normalizing to it
  would remove the thing being measured. Tick it on the plot, do not name it in `marker_normalization`.

Members may be written as UniProt accessions, gene names, or full protein names, with or without `sp|`
prefixes, species suffixes or isoform numbers — all forms are matched.

Tick **"Label this list's members on the plot"** to label a list. The plot's **right-click menu** adds
"Label the Skyline selection", and bulk "Label all protein lists" / "No labels".

---

## Documents from Panorama (.sky.zip)

Documents shared through [PanoramaWeb](https://panoramaweb.org) download as **`.sky.zip`** shared
document archives - the `.sky`, its `.skyd` chromatogram cache, any spectral library and the audit log
in one file. Add one on the **Inputs** tab exactly like a `.sky`; the file picker lists both.

Skyline's *command line* cannot open an archive, which is why PRISM has to do something about it.
`--in` hands the path straight to an XML reader, and the pre-flight check waves a `.sky.zip` through on
its extension, so the failure is a generic parse error whose text contradicts itself:

```
Error: There was an error opening the file ...\Plate1.sky.zip
The file you are trying to open (...) does not appear to be a Skyline document. Skyline documents
normally have a ".sky" or ".sky.zip" filename extension and are in XML format.
```

Only Skyline's **window** extracts (File > Open). So a document already open in Skyline needs none of
this - it was extracted on the way in - and PRISM handles the closed case itself:

- **The header is read from inside the archive, with nothing extracted.** Adding one shows its
  replicates, annotations, digestion enzyme and extraction tolerance immediately, because the parsers
  stop at the end of the settings. On a measured Panorama plate the `.sky` entry alone was 4.4 GB, so
  this is the difference between instant and minutes.
- **The archive is extracted once, when the run needs it**, into `prism-extracted/<name>/` beside the
  archive - the same place Skyline would put it, so it is a folder you recognize and can delete to
  reclaim the space. A later run reuses it as long as the archive has not changed (matched on its size
  and timestamp, like the export cache), so re-running to change a downstream setting does not repeat
  the extraction. Re-downloading the archive does re-extract it.
- **Budget for the disk.** A measured plate was 13.7 GB compressed and **17.4 GB extracted** - 12.0 GB
  of that the `.skyd`, which the report export needs, so nothing selective is worth attempting. PRISM
  refuses before starting if the drive has no room for it. Set **`PRISM_EXTRACT_DIR`** to send every
  extraction to a fast local disk instead of back over the share.
- **The batch label drops both extensions**, so `Plate1.sky.zip` and `Plate1.sky` give the same batch -
  `Plate1`, not `Plate1.sky`.

An archive with no `.sky` inside, or with several, is refused by name with the reason; PRISM will not
guess which document you meant.

## Ion accounting

**Of the ions that actually reached the detector, what fraction did this analysis put a peptide
sequence to?** Measured from the instrument files at each MS level, so both sides of the ratio are the
same quantity and the fraction is a genuine one.

![Ion accounting: acquired, explained and quantified MS2 signal for each of 264 replicates](../images/gui/07-ion-accounting.png)

*Ion accounting, per replicate at MS2: the acquired signal (gray) with the explained and quantified
portions stacked inside it, colored by sample type. The title gives the median shares across the run.*

At MS2 the question is asked twice, because it has two honest answers:

| | what it counts | what it tells you |
|---|---|---|
| **quantified** | the transitions the document carries - the fragments Skyline integrates | what your quantification is standing on |
| **explained** | every theoretical b and y ion at 1+ and 2+, plus the surviving precursor and its first two isotopes | what the peptide can account for at all |

The gap between them is signal the peptide genuinely produced that no transition in the document
integrates. Low-m/z fragments and unfragmented precursor are poor quantifiers - which is why Skyline
does not pick them - and they are still part of the mass balance. Both appear on every plot: a third
bar per replicate, a third trace across the gradient, and a second line on the share profile.

No Skyline export can answer this. `TicArea` is one value per replicate and is MS1 by construction,
and a peak area is an intensity-time integral where a summed total ion current is an intensity - so
their ratio carries units of time rather than being a fraction. Both sides have to come from the
instrument files, which is why this is a separate, cached command rather than part of `prism run`.

Run it from the command line:

```
prism ion-accounting -d <output-dir> -r <raw-dir> --product-tolerance "10 ppm" \
    --precursor-tolerance "10 ppm"
```

`--product-tolerance` and `--precursor-tolerance` are the +/- windows your document states under
**Transition Settings > Full-Scan** (`product_res` and `precursor_res`). Omit the precursor one and
only the MS2 half is computed — a guessed extraction window changes how much fragment sharing is
found, with nothing on the plot to say the number moved. `--max N` measures N replicates for a spot
check; `--lanes N` sets how many files are read at once; `--force` recomputes over a valid cache.
Progress is written after **every** replicate, so an interrupted run keeps what it measured.

The isolation scheme is imported from the first data file when the document has none, which is the
usual case: a DIA analysis document stores `<isolation_scheme name="Results only" />` and Skyline
keeps the windows in the data files. On the cohort this was built against that import gives 167
windows, 400.4–901.7 m/z, 3.001 Th, and it costs under a second because it reads headers only.

### Reading the plots

The **Ion accounting** pane has three views and an MS1/MS2 switch:

| View | What it shows |
|------|---------------|
| **Ions per replicate** | Acquired ions as a neutral background bar, with assigned drawn inside it |
| **Ions across the gradient** | Both totals per acquisition cycle for one replicate, acquired filled and assigned as a line over it |
| **Assigned share across the gradient** | The ratio of the two, on an axis anchored at zero |

The third is the one to look at when the first two look fine. Both absolute traces rise and fall with
the elution envelope, so a stretch of the gradient the analysis cannot explain is invisible in them
and obvious in the ratio. On the Levitt cohort it shows the analysis explaining about 4% of MS2 ion
current through the main elution window and falling steadily to under 1% by the end of the gradient —
late-eluting species are much less well assigned, which neither absolute trace reveals.

Its y-axis always starts at zero and fits the data above it. A fixed 0–100% axis was the first design
— a fraction is bounded, after all — but at 3.4% it leaves the line flat on the baseline with no
structure visible, which defeats the plot. A non-zero origin is what makes a chart lie; a fitted top
with the scale on the ticks does not.

Expect the two levels to differ, and by a lot. On a real Astral cohort: **40.5% of acquired MS1 ions
assigned, against 3.4% of acquired MS2 ions.** That is not an error. MS1 is dominated by the
precursors that were identified; each 3 Th DIA window fragments everything co-isolated in it, and the
identified peptides' fragments account for a twentieth of what comes out. The two are never drawn on
one axis.

Three pickers, each answering one question. **View** is the shape: *Per replicate*, one bar per run
so the cohort can be compared and an outlier found, or *Across the gradient*, the same totals per
acquisition cycle for one replicate. **Quantity** is what is measured: *Signal (TIC)* or *Ions*.
**Show** is how: *Totals*, or *Fraction of acquired*.

Quantity opens on **Signal** — what the instrument reports, and what a mass spectrometrist reads a
run in. A cache measured before the summed TIC was recorded falls back to Ions rather than greeting
you with an error. The gradient bin defaults to **0.01 min**: 0.6 s, shorter than one acquisition
cycle on these instruments, so it bins essentially nothing and the trace is drawn at the rate the
run was acquired at. The QC report uses the same bin.

*Per replicate* also carries the QC Plots' **Group by** controls. Pick any column of the Replicates
report (Sample Type by default) and every bar of a group takes the group's color, with the legend
naming the groups; tick one or more values to show only those replicates, or tick none to show them
all. The plot title says which replicates are shown, and the hover readout names a replicate's group
beside it.

The pane is a pure read of `ion_accounting.parquet` and `ion_cycles.parquet`, so switching replicate,
level, view, quantity or bin width is instant. It opens on the **median** replicate by assigned
fraction rather than the first alphabetically. **The nav entry does not appear at all until those
files exist** — every plot on it needs a measured denominator, and a fraction taken against a
guessed one reads as coverage without being coverage.

`ion_cycles.parquet` is written **a replicate at a time**, appended as each instrument file is
measured, so a run that is interrupted — or one you stop yourself — leaves every replicate it got
through, readable under that name. There is no separate progress file and nothing to recover by hand:
if a process is killed in the middle of a save, PRISM repairs the file from the copy of the footer it
keeps beside it, the next time anything reads the directory.

**Re-measuring with different settings replaces the whole cache**, and the log says so before the
reads begin — how many replicates are there, what they were measured with, and what this run uses.
Two settings cannot be merged into one cache, so if those replicates are worth keeping, stop and
point the output at another directory; re-measuring reads every instrument file again.

You may still see `ion_cycles.parquet.new` beside the cache in a directory written by an older
build, which staged its progress there and renamed it into place at the end of a run. PRISM reads
whichever of the two is newer and replaces it on the next measurement. Nothing is lost by its
presence, but do not read either file as proof that the cohort is complete: how many replicates it
covers is what the pane and the report show.

### What it costs, and why it is a separate step

Reading one 4.44 GB Thermo file of 168,920 spectra takes about three and a half minutes, essentially
all of it decoding spectra: of 206.7 s measured, 204.5 s is inside the reader and **1.0 s** is
masking all 465,307 of that replicate's claimed regions against every spectrum. So the union
arithmetic is half a percent of the work and the file read is the whole cost — which is why this is
a separate, cached command rather than part of `prism run`, and why the cache is keyed on the files
themselves as well as on the settings.

---

## Spectrum density

A map of how many peptide precursors a single DIA spectrum had to resolve at once: retention time across,
precursor m/z up, color = co-eluting precursors per cell. A cell is the most that overlapped at any one
**instant**, not a tally of everything that passed through it - two peptides, one finishing before the
other starts, are one and one. The busiest cell therefore does not grow when you widen the RT bin. What
widening changes is which spectrum a cell speaks for: at about one acquisition cycle it is the spectrum
acquired then, wider it is the worst of the several spectra inside the column, and the histogram and
load curve shift right accordingly. Pick the run from the drop-down, set the **RT bin** (default
0.01 min, which is 0.6 s - about one acquisition cycle, and the same bin the Ion accounting views use)
and the **max q-value** that counts as a detection (default 0.01). A very wide m/z range widens the RT
bin to keep the grid bounded; the status line always names the bin actually used, and says when it had
to widen it. Hovering reads out the isolation window and exact count under the cursor.

The pane reads `merged_data`, which PRISM reads once at a time: while Detection or a quant report is reading
it, the status line says that the map waits. During a PRISM run the pane does not read at all. Click
**Reload** when the run is over.

![Spectrum density heatmap: precursor m/z against retention time, colored by precursors per spectrum](../images/gui/05a-spectrum-density-heatmap.png)

*The **Heatmap** view for one run: each row is one of the acquisition's isolation windows, each column
a 0.01 min RT bin.*

![Spectrum density load histogram: number of spectra against precursors co-eluting in a spectrum](../images/gui/05b-spectrum-density-histogram.png)

*The **Load histogram** view of the same run: how many spectra had to resolve 0, 1, 2… co-eluting
precursors, with the mean marked.*

**The rows are the acquisition's real isolation windows**, not an assumed bin width, so a cell really is
one DIA spectrum — including for variable-width and staggered schemes. This matters more than it sounds:
a real forbidden-zone scheme has 3.0014 Th windows starting at 400.4319, so a uniform 3 Th grid starting
at 400 sits ~14% of a window off and cuts through the very precursor clusters the scheme exists to keep
intact.

PRISM gets those windows from the document's Full-Scan settings when it defines a scheme, and otherwise —
the usual `Results only` case, where Skyline keeps the windows only inside the raw files — by reading
them out of one of the run's data files. Two routes do that, and the tab prefers whichever answers:

- **PRISM's own reader**, when the build carries one. The windows are scan headers in the first two
  acquisition cycles, so the whole cost is opening the file: about 4 s on a 3.3 GB Thermo file over an
  SMB share, no Skyline launch involved. The Spectrum density tab does this itself when it opens on a
  directory whose windows are not already known, *after* the map is already drawn on the fallback grid,
  and defaults the picker to the result — labeled **(from the data files)** so it is clear which entry
  is the acquisition's own answer and which are guesses.
- **Skyline**, asked to import a repeating cycle from a data file. This happens when you click **Run
  PRISM**, while the raw data is most likely still where the document says it is. It runs **alongside**
  the pipeline, not before it, so a slow or unreachable data file delays nothing.

Either way the result is saved to `isolation_schemes.xml` in the output directory, and summarized with
its window edges in `parameters.json`, so the map still bins correctly when the tab is reopened later
with no Skyline running **and no data files left** — which is the normal state of a finished analysis.
Headless, `prism isolation-scheme -d <output-dir> -r <raw-dir>` does the same thing and prints the
scheme. If nothing can read the windows, the map falls back to clearly-labeled uniform bins or a
built-in layout, and says which.

The picker never overrules you: once you have named a scheme, a later data-file read records what it
found and leaves your choice alone.

**The tab is for DIA.** Skyline's importer can only read a repeating isolation cycle out of a data file,
so targeted methods (PRM, MTM) have no route to their real windows — getting them means walking the file's
scan headers, which belongs in Skyline or ProteoWizard rather than in an external tool. When a document's
acquisition method is not DIA, the map is still drawn — on whatever grid is available — but the status line
**warns** that the rows are not the windows the data was acquired with and that a cell is therefore not a
co-fragmentation load, and it calls a cell a "row" rather than a "spectrum".

The tab reads the merged data from the output directory, so it works for a run that has just
finished *and* for any previous run's output directory, with no Skyline connection. Either layout
opens: the partitioned `merged_data/` directory, or the single `merged_data.parquet` written before
dotnet-v26.12.0.

---

## Differential

A local differential-abundance workflow over the corrected matrix, run entirely inside the tool — no
notebook, no Python, no network except the optional enrichment call. It reads
`corrected_proteins.parquet` / `corrected_peptides.parquet` and `sample_metadata.csv` from the output
directory, so it works on a finished run or any previous run's output directory, with or without a live
Skyline connection.

![Differential pane: settings column, volcano plot and sortable hit table](../images/gui/08-differential.png)

*Differential: an unpaired protein-level contrast of two sample types. The settings column is on the
left, the volcano plot in the middle and the sortable hit table on the right. Clicking a point or a row
opens that feature's boxplot and selects it in Skyline.*

**Where the settings are.** They sit in a column on the left of the plot rather than a toolbar above
it, grouped in the order you decide them: **Compare** (the design: Unpaired, Paired, Trend, Trend by
subject), **Level**, **Comparison** (the samples: Group by and the arms, or the trend axis and
restriction), **Hits** (the significance rule), and **Method** (test, prior, covariates, correction).
**Method** is folded away by default because its defaults are the right ones for most analyses, but its
current state is always shown underneath in one line - `Moderated t; default: intensity + peptide
count; Benjamini-Hochberg` - so you can see what ran without opening it. The button at the top right of the
settings column hides the whole column to give the plot the window's width; the strip it leaves brings it back. The **View** (Volcano,
Detection, Enrichment) is a set of tabs above the plot, beside **Quant report...**. Every setting reruns
the contrast as you change it; there is no Run button. Anything that takes more than a second shows a
progress bar beside the status line.

Switching **Level** keeps the comparison: the Group by column, both arms, and the Adjust for ticks (with
any type you switched) carry over to the other level and the contrast reruns there. A value or column the
other level does not have is left at its default.

Pick the **Level** (protein or peptide), a **Group by** metadata column, and the values to contrast
(**A** vs **B**); a positive log2 fold change means higher in B. Both arms are tick lists, so either
can be the **union** of several values — `experimental + reference` against `qc` as one arm, say. A
value ticked in both arms is refused rather than dropped from one, because which side lost it would
change the answer.

**Adjust for** ticks any metadata column as a covariate — numeric columns are mean-centered,
categorical ones dummy-coded — which is how a disease-vs-control contrast is run with batch (or sex,
PMI, ...) held. Only the moderated t can honor a covariate; it is the only test with a design matrix
to put one in, so the control grays out for the others rather than letting a ticked covariate look
like it was applied. It sits in the Comparison section, not inside Method, because what a
covariate is fitted as changes every p-value. Each ticked column gets its own box below the picker:
a **Numeric | Categorical** toggle (grayed for a text column, which can only be categorical), a line
saying why it has that type, and - before anything runs - an orange note when the design will drop
or skip it, such as a patient ID nested in the groups. Switching the type or removing the column
(its x) reruns the contrast. See "Covariate types" in `differential-analysis.md` for the rule.

**Design** says how the samples are related:

| Design | What it fits |
|---|---|
| **Unpaired** (default) | Two independent groups. |
| **Trend, independent** | Fits a slope against a **numeric** column - a timepoint, a dose, a numeric stage - and tests whether it differs from zero. No arms. Assumes one sample per subject. |
| **Trend, within subject** | The same slope where the same subjects are followed across that column, fitted as `[1, x, subject dummies]` - the paired design generalized from a two-level column to a numeric one. Use this whenever a subject contributes more than one sample, or the standard error is understated. |
| **Group × trend** | Do the two arms change differently along a numeric column? Keeps **Group by / A / B** and adds **Trend over**; fits `log2 ~ group + x + group:x` and tests the difference between the arms' slopes. The effect is that difference times the observed span - positive means B rises faster than A - and the status line states the span and the sign. **Subject** is optional (`(none)` to leave it out); picked, each subject's samples are modeled as correlated, as Blocked by subject does. Moderated t only; Detection does not apply. Clicking a point plots both arms against the axis, each with the line of its own modeled change. |
| **Paired** | Matches each subject's two samples by a **Subject** column and tests the within-subject change. The moderated t fits it as `[1, group, subject dummies]` — a *fixed*-effect subject block, as the lab's toolkit does, which takes each subject's overall level out of the residual. That is the whole point: a within-subject shift gets tested against within-subject noise rather than against the spread between people. Subjects present in only one arm, or with more than one sample in an arm, are left out and counted in the status line. |

A trend design replaces **Group by / A / B** with a **Trend over** picker and a **Restrict to** picker.
**Trend over** lists every axis the metadata can give. A column of plain numbers is listed under its own
name. A column whose values hold a number inside text (`V2_Week 8`) is listed once per number, named
after the word in front of it - `(Week)`, `(V)`. Those are different quantities, so the picker only
selects an axis automatically when the column is plain numbers. A line below the **Trend over** picker
shows what the chosen axis parsed, so you can check it is the one you meant. **Restrict to** fits the trend on
only some samples (one study of two, say). Without it, studies that share a timescale are merged into
one slope. With no run loaded, or no axis anywhere in the run, both trend entries are grayed, and
their tooltip says what would enable them. See
[`differential-analysis.md`](differential-analysis.md) for the details. **Detection** is hidden too: it compares
observed-versus-not between two groups, and a trend has none. Clicking a point opens the feature's
**trajectory** - abundance against the trend column with the fitted line, plus one faint line per
subject under a within-subject design, which is that design's whole point made visible.

**Test** picks the estimator, and the list follows the design:

| Test | Notes |
|---|---|
| **Moderated t** (default) | limma empirical Bayes. Borrows variance information across features, which is what makes it the right default on the small-n designs proteomics usually has. The only test that uses a variance prior, and the only one that can adjust for covariates. |
| **Welch t** / **Student t** | Ordinary two-sample t, independent per feature — what a reader means by "a t-test", and less powerful here. Welch does not assume equal variances; Student pools them. Unpaired only. |
| **Mann-Whitney** | Rank test, assumes nothing about the distribution, reports a *median* shift rather than a mean difference. Unpaired only. |
| **Paired t** | One-sample t on the within-subject differences. Paired only. |
| **Wilcoxon** | Signed-rank on those differences; reports a median shift. Paired only. |

> [!NOTE]
> Both rank tests use the normal approximation with a tie correction. scipy's defaults switch to an
> exact permutation distribution on small samples (below n = 9 for Mann-Whitney, up to n = 50 for
> Wilcoxon), which PRISM does not implement — so on a very small group its p-value will differ from a
> default-argument scipy run. Note also that scipy's two rank tests disagree with each other about the
> continuity correction, and PRISM follows each one's own convention.

**Correct** chooses the multiple-testing correction: Benjamini-Hochberg (default), Benjamini-Yekutieli,
Holm, Bonferroni, or None. BY is the one to reach for at peptide level, where peptides from one protein
are strongly correlated — the dependence BH's assumptions do not cover.

**Prior** chooses the empirical-Bayes variance prior, and the choice is not cosmetic:

| Prior | What it fits |
|---|---|
| **Default** | Chooses by level, as `prism differential` and `proteomics-toolkit` do, and says which: **Default: intensity + peptide count** on the protein matrix, which carries each protein's peptide count, and **Default: intensity trend (limma)** at peptide level. With too few proteins to fit peptide count, the protein default uses the intensity trend and the status line says so. |
| **Intensity and peptide count (limma)** | limma-trend with the protein's log peptide count as a second covariate: each protein's residual variance is fitted against a spline of its mean **log2** intensity plus a spline of log peptide count, all on the contrast's own residuals. At the same intensity a protein measured by more peptides varies less, and limma's intensity trend alone, blind to that, is optimistic for few-peptide proteins and conservative for many. This prior is calibrated in both directions and fits the largest prior *degrees of freedom*, which matters most in small designs. Protein level only, so it is hidden at peptide level. The CLI and the toolkit call it `limma-trend-intensity-n-peptides`; see "At protein level: intensity and peptide count" in [`differential-analysis.md`](differential-analysis.md). |
| **Intensity trend (limma)** | limma's `trend=TRUE` (`limma-trend`): a natural cubic spline of each feature's residual variance against its mean **log2** intensity, fitted to the contrast's own residuals, which also re-estimates the prior *degrees of freedom*. It follows whatever mix of technical and biological variance the design leaves, so it is calibrated at every intensity. The default at peptide level. |
| **Global** | One prior for every feature - Smyth (2004). |
| **Peptide count** | DEqMS (Zhu 2020): a LOWESS against `log(peptide count)`. What it adds is that a protein rolled up from many peptides is better determined than one rolled up from few *at the same intensity* — information abundance alone does not carry. But it ignores intensity, and tilts by it. Protein level only, so it is hidden at peptide level. |
| **Intensity trend, toolkit (deprecated)** | The default up to dotnet-v26.28.0, matching `proteomics-toolkit`'s `moderation="intensity-trend"`: a LOWESS of within-group variance against within-group mean intensity on the **raw linear** scale, giving the prior's *shape* from the QC/reference pools (or the contrast groups); its level and *degrees of freedom* are then fitted to the contrast's own residuals. Kept to reproduce earlier results. Shaped on the pools it is optimistic for bright features and conservative for dim ones - see "Why limma-trend replaced the intensity trend" in [`differential-analysis.md`](differential-analysis.md). |

The two peptide-count priors refuse anything that is not one row per protein with the number of
peptides it was rolled up from, with a message saying why, rather than run a different prior.

**The two intensity trends are different estimators despite the similar names** - different
smoother, different scale, different source for the curve's shape - so a hit list should say which one
produced it.

**from controls**, shown only beside the deprecated intensity trend, takes that trend's *shape* from
the run's QC and reference replicates instead of from the contrast groups, as it did by default up to
dotnet-v26.28.0. That shape is what the deprecation is about: the pools carry technical noise only,
whose log-scale variance falls with intensity, while study samples add biology that is roughly flat,
so the prior is optimistic for bright features and conservative for dim ones. How high the trend sits
is fitted to the contrast's own residuals; taken at the pools' own level, as up to dotnet-v26.27.0,
every test was optimistic. The status line says how far the trend was scaled
(`scaled x2.01 to these residuals`). Each control type is its own group: pooling QC with reference
would count the systematic gap between two materials as measurement noise. The box is grayed on a run
with fewer than two replicates of any control type. See `docs/differential-analysis.md` for the
numbers.

Whichever combination is chosen, **the status line names the method that produced the result**, along
with the sample counts the test actually used and anything it could not honor (a covariate a rank test
cannot take, a prior that could not be fitted and fell back). With a menu this size that line is the
record of what a hit list came from.
The status line names the prior that ran. The **View** selector gives three things over the same
contrast:

- **Volcano** — moderated-t log2 fold change against -log10 p, with a ranked hit table beside it.
  Hits are red when higher in B and blue when lower - the Enrichment bars' colors - and pale grey
  points are not hits; the grey lines are the p and fold-change cuts. Clicking a point, or a row in the table, opens a per-feature boxplot of that feature's log2 abundance
  split by the two groups, and selects the protein or peptide in Skyline. Selection works the other way
  too, as on the Dynamic Range plot: select a protein or peptide in Skyline's Targets tree or a document
  grid and it is ringed on the Volcano and its row selected in the table (the boxplot window, if it is
  open, follows it). Modified peptides match in both directions even though PRISM names them in Unimod
  form (`C(unimod:4)`) and Skyline's tree by mass (`C[+57.021464]`).
- **Detection** — *is the peptide seen more often in one group than the other?* Skyline integrates a
  peak for every peptide in every run, even where there is nothing there, so the abundance matrix has no
  gaps and the Volcano cannot tell "low" from "absent". This view asks the presence/absence question
  instead: for each peptide it counts, in each group, the runs where the precursor passed the detection
  q-value cut (`DetectionQValue < 0.01`, read from the transition-level `merged_data`), and tests whether
  those detection RATES differ. The plot is the rate difference (B - A: +0.5 means detected in 50 percentage points
  more of B's runs, say 30% against 80%) against -log10 p, hits red when detected more often in B and blue
  when less, as on the Volcano; the table gives each group's rate. Peptide level only. Use it
  for things that switch on or off between groups rather than shift in amount. Which test runs follows the
  design: Fisher exact when unpaired, **McNemar's exact test** over the matched pairs when the design is
  paired, and a Firth-penalized logistic regression when covariates are set. Under McNemar only the
  *discordant* pairs carry information — a subject detected in both conditions, or in neither, is its own
  control and says nothing — so the two discordant counts are in the table beside the rates; a result
  resting on three pairs should not look like one resting on thirty. Ticking a covariate under a paired
  design falls back to the unpaired GLM, because adjusting a paired binary outcome needs conditional
  logistic regression, which is not implemented; the status line says so rather than letting it pass.
- **Enrichment** — g:Profiler functional enrichment of the significant hits against the tested
  background. By default the hits **higher in B** and those **lower in B** go as two separate lists
  (**Up and down separately**, beside the view tabs): each term then says which way its genes moved,
  and a pathway that went up is not diluted by an unrelated one that went down. **Pooled** sends every
  hit as one list, as earlier versions did. The bars are red for higher in B and blue for lower; the
  table's direction column says the same, and clicking a term lists only the proteins that moved its
  way. The status line names the organism and how the proteins were named — by gene symbol, or by
  UniProt accession where a protein has none.

  The **Enrichment** section of the settings column chooses the organism:

  - **Organism** is filled in when a run loads, with where the guess came from on the line beneath
    it. The guess is the UniProt species code most protein names carry (`ICAM1_MOUSE` →
    `mmusculus`, `A0A8C7ATY9_NEOVI` → `nvison`), else the species most of the run's FASTA headers
    name (UniProt `OS=` / `OX=`, or NCBI's trailing `[Genus species]`), for a database whose names
    carry no species code. Pick another organism from the list (by common name), or type any
    g:Profiler organism id; clear the box to go back to the guess. When nothing says which species
    the run is, the box is empty, the line says to choose one, and enrichment is not run rather than
    query human annotations.
  - **Human orthologs (g:Orth)** maps every tested protein to its human orthologs and enriches
    against human annotations, for a species whose own annotations are thin. Off by default, and
    grayed when the organism is human.

  Both go into the Quant report and into Show Command Line's `prism differential` line, as
  `--organism` (when chosen here) and `--enrichment-orthologs hsapiens`.

  > [!IMPORTANT]
  > **This sends data off the machine, to a third party.** Running it POSTs gene symbols (and UniProt
  > accessions, for proteins with no symbol) to
  > `biit.cs.ut.ee` (g:Profiler) and, on the disease-association view, to
  > `api.platform.opentargets.org` — and not only the significant hits: the enrichment *background*
  > is every gene quantified in the run, so the full tested gene list is submitted with each query.
  > Nothing else about the samples goes with it — no abundances, no replicate names, no clinical
  > annotations — but the gene list itself describes the experiment. Nothing is sent until the view
  > is opened; no other part of PRISM makes a network request. If your data is under an agreement
  > that restricts sending derived data to third parties, do not use this view.

> [!NOTE]
> **The sample PCA is in the QC Plots pane, not here.** There were briefly two - this pane had its own
> because the QC one could only be grouped by a Skyline Replicates report, which a run from the CLI does
> not have. The QC pane now groups by that report *plus* the run's own `sample_metadata.csv` (so `batch`
> is always available) *plus* any additional metadata CSV attached below, and lets you pick which component pair to
> plot, so there is one PCA and it can do what both could.

A `WARNING:` line above the plot, here and in the Markers pane, means the run was normalized with `vsn`,
which PRISM has since removed: its fold changes are compressed, so run the data again with another method
([methods.md](methods.md#variance-stabilizing-normalization-removed)). Results of the retired Python
releases (v26.4.4 and earlier) get no such line even if they used `vsn`, so check those yourself.

Read every view against the same caveats: the corrected matrix is dense, so an "undetected" peptide is
imputed baseline rather than missing and a fold change can reflect baseline noise (the Detection view is
the on/off signal); peptide-level q-values are anti-conservative because peptides from one protein are
correlated; and enrichment only re-describes whatever hit list it was handed. The
statistics all live in `SkylinePrism.Core.DifferentialAnalysis`, are covered by the cross-platform test
suite, and are pinned to scipy/statsmodels/inmoose by committed goldens - see
[differential-analysis.md](differential-analysis.md), which also records where PRISM and the lab's
`proteomics-toolkit` agree and where they do not.

> [!NOTE]
> **The same contrasts run headlessly.** `prism differential -d <output-dir> --group-by <column>
> -a <level...> -b <level...>` takes the whole menu this pane offers - level, design, pairing column,
> test, variance prior, covariates, correction - and writes a results CSV. It shares the arm
> resolution and the estimators with this pane, so the two cannot disagree. See
> [differential-analysis.md](differential-analysis.md#from-the-command-line).

### The quant report

**Quant report...** (above the plot, beside the view tabs) writes a self-contained `quant_report.html` to a `quant/` folder
in the output directory — the quantification counterpart to the QC report. It runs the pane's current
contrast across every view and bundles them into one page that shares the QC report's Analysis
Information header, so the report names the version, date, host and inputs of the run behind the
numbers. It records the analysis parameters as a table and as YAML in `prism differential`'s own flag
values, then renders a section per view (differential, enrichment, each panel ticked in the Markers
pane, and - when the **Detection** box beside the button is ticked - detection) with embedded plots.
Detection is off by default and grayed under a trend or Group × trend design; unticked, the report's
Detection section says it was not run. When it runs, it is the same test this pane's Detection view
would run for the contrast - Fisher, McNemar when paired, the Firth GLM when covariates are ticked -
because both call the same code. **Show Command Line** (bottom of the window) adds the
`prism differential ... --report` line for the pane's current contrast, built from the same request the
button runs.

Beside the HTML it writes the underlying tables as CSVs, including the **raw per-sample abundances in
linear scale** (`differential_values.csv`, `markers_<panel>_values.csv`) so the export stands on its
own for reanalysis — see [output_files.md](output_files.md#quant-report) for the full list.
Enrichment needs network access; a view with nothing to show (no network, no ticked panels, a trend
design with no two-group detection) is omitted with a note rather than failing the report. The report
opens in your browser when it finishes.

> [!NOTE]
> **The same report runs headlessly.** Every report the button writes shows, near the top, the exact
> `prism differential ... --report` command that regenerates it - contrast, design, prior, hit rule,
> additional metadata CSV and marker panels included - built from what the analysis actually ran (a covariate
> left ticked under a test that cannot use it is not in it; the report says it was not applied).
> Rerun elsewhere it writes the same files, with three conditions: the additional metadata CSV must exist at the
> path the command names; a marker list you saved yourself must exist on that machine too (point
> `PRISM_PROTEIN_LISTS` at a copy of your lists file); and the enrichment section is whatever
> g:Profiler returns on the day, so it can change as g:Profiler updates its annotations. Where a value
> cannot be written as a command at all - a level containing a comma, say - the report says so in
> place of a command. See [differential-analysis.md](differential-analysis.md#the-quant-report).

### Attaching additional metadata

The **Additional metadata** input at the top of the window (beside the metadata report) joins an
external per-sample table to the samples - clinical data, demographics, anything that is not annotated
in the Skyline document. (It was labeled *Clinical CSV* up to dotnet-v26.30.0, and the CLI flag was
`--clinical`.) The identifier column is detected by value — the column whose entries best
match the sample names, preferring a near one-to-one match so a low-cardinality column cannot win by
coincidence — and every other column is added to the metadata, so it becomes available in **Group by**
and **Adjust for** across the Differential and Markers panes. The table may list only some samples:
the rest get no value, which leaves them out of any contrast on one of its columns, and the status line
gives the true matched count and names the first few unmatched samples. A sample is matched by its whole
name or by a whole ID within it, never by part of an ID, and one that fits more than one row is left
unmatched. If no column matches at least half the samples or half of the table's rows, nothing is added
and the status line says so. [The matching rules](differential-analysis.md) are described with the command
line; the surest key is a column of the replicate names.

Choosing another file replaces the one before, and the pane on screen reloads with it. The Differential pane
runs your last analysis again if it is still the same one with the new data. If a group, covariate, Subject,
trend column or **Restrict to** value has gone, or a covariate is no longer numeric, it says so and does not
run until you change the settings or click **Run as set**. The same goes for another level or output
directory. A file chosen while a run is writing the output directory is used when the
run finishes. If the run stops part way, the results loaded before it are kept, with the metadata file they
were joined to, until a run into that directory finishes.

The same join runs headless as `prism differential --additional-metadata <csv>`, and a quant report records which file it
used.

---

## Markers

Evaluates a **protein panel** — a marker set — against the corrected matrix. Pick one or more panels from
**Panels** (the same lists the Dynamic Range plot uses: your own plus PRISM's shipped panels; tick
several to union them), a **Level**, a **Group by** column, and **Heatmap columns** - group means or per
sample. The settings sit in a collapsible column on the left, as on the Differential pane.

- The **heatmap** shows each matched member's abundance, **row z-scored on log2**, as marker × group
  (group means) or marker × sample (per-sample). Blue-white-red is centered at zero; the colorbar is the
  scale. The heatmap labels only what can be read. In the per-sample view with more than 15 columns, each
  group is named once, centered under its block of columns, with a line between groups, and sample IDs
  aren't shown: there are too many to read at cohort size, and the group is what you need from that view.
  With 15 or fewer columns every sample is named, since they fit. A group narrower than its
  name drops its label a line so neighbors don't run together. A panel with more than 30 members names
  every k-th row rather than every row in unreadable type. The full lists are in the quant report's
  CSVs.
- The **boxplot** below shows, per group, each sample's mean marker z-score — the panel's overall level in
  that group.

The status line reports how many of the panel's members matched a feature (`found N/total`), and the note
bar lists the members that were not detected in this run. Matching is by gene symbol (and accession/name),
so it is a protein-level view by nature; peptide level matches sparsely. Panels are managed from the
Dynamic Range pane's **Protein lists...** editor; click **Reload** here to pick up newly-saved lists.

---

## Choosing a FASTA

**Protein FASTA** on the Settings tab is the search database, and it is optional. It writes
`parsimony.fasta_path`, which two things read:

- **Enzyme-aware parsimony.** With a FASTA, a peptide is attached to a protein only where the digestion
  enzyme could actually have produced it — the enzyme itself is read from the Skyline document, so the
  check matches the search that produced the data. Without one, protein groups come from the Skyline
  **Protein Accession** column instead. The difference is not cosmetic: `AKEGVVAAAEK` is a substring of
  beta-synuclein but is preceded there by `M`, not `K`/`R`, so trypsin cannot liberate it — it is
  proteotypic to alpha-synuclein. See [parsimony.md](parsimony.md).
- **iBAQ's denominator.** `protein_rollup: ibaq` divides by the theoretical peptide count from an
  in-silico digest of this database. Without a FASTA it divides by the *observed* count instead, which
  is closer to a per-peptide mean than to an absolute-abundance estimate — so the Settings tab says so
  in red rather than leaving it to the log.

The same setting feeds the Dynamic Range tab's **iBAQ** rollup view, which reads it back from the run's
`parameters.json`.

**The run keeps a copy.** Whatever FASTA a run used is copied into `fasta/` in the output directory, and
`parameters.json` records where it came from and where the copy sits. An absolute path describes a run;
it does not let anyone repeat it once the database has been reorganized, renamed, or the output directory
handed to a collaborator. `--from-provenance` prefers the original whenever it is still there — so a
re-run is not invalidated by the copy existing — and falls back to the copy only when the original has
gone, saying so rather than substituting a database silently.

The rollup picker offers `topn`, `maxlfq` and `ibaq` alongside `median_polish` and `sum`; iBAQ was
previously absent because nothing in the tool could give it a database.

---

## Running onto a folder that already holds results

**Run** checks the output folder before anything is touched. If a finished analysis is already there,
the tool says whose it is — the PRISM version, the date, and the machine that produced it when that
was not this one — lists the files, and asks whether to overwrite them. Answering no costs nothing;
the run has not started.

**It asks every time there is something to lose**, not only when this run would produce different
numbers. A re-run with identical settings still deletes and rewrites every file in the folder, and if
those files are somebody's finished analysis they are just as gone. The default output folder is the
document's own `PRISM-Output`, so landing on a previous analysis takes no mistake at all — it is what
happens unless the path is changed, which is exactly why the question cannot be skipped on the
ordinary case.

Underneath that question, when this run *would* produce something different, the dialog also says what
and why — and it works **per stage**. A setting no stage reads — thread count, whether plots are saved
— changes nothing and adds nothing; a setting that moves only the protein rollup names the protein
rollup and the stages below it, and leaves the peptide results out of it. The check reads
`parameters.json`, so a folder with results but no provenance beside them — or an unreadable one — is
reported rather than assumed to match.

Saying yes costs as little as it can. A closed document whose file and export settings have not
changed is not exported again — that export is recorded in the run's own `stage_cache.json`, beside
the merge and the rollups — and every stage whose inputs and settings still match is reused. Because
an input under the output directory is stamped by its path relative to it, that holds **across
machines on a shared drive**: a cohort another computer already processed is left alone rather than
recomputed because the share is mounted under a different drive letter. A document open in Skyline is
always exported, since unsaved edits do not move the file on disk and the tool interface reports no
document hash or revision to ask with.

The `prism` CLI logs a `WARNING:` line when the results would differ, then carries on: a command-line
run is usually scripted, and stopping to ask a question is worse than the surprise it prevents. Because the
CLI knows its input files, it answers the two most expensive stages exactly rather than predicting
them — a report re-exported from Skyline with no setting changed at all is still caught, since the
merge is checked against the same stamp of path, size and write time the pipeline itself uses. The
tool cannot do that at the moment it asks, because the documents have not been exported yet, so its
answer covers settings only.

---

## Stopping a run

**Stop** cancels the pipeline, and closing the window while a run is in progress asks first and then stops
it. Cancellation is checked *inside* the long stages — the merge query is interrupted through DuckDB, and
the rollup and normalization check per peptide block and per row group — so it takes effect in seconds
rather than at the end of whatever stage was running. A stopped run says so in the Log and shows no
error dialog; a run that fails shows one, and Ctrl+C copies its text.

Files already written are left in place. They are intermediates of an incomplete run, and the next run
rebuilds them.

> **One limit:** a report export already running inside a live Skyline cannot be recalled. That work
> belongs to Skyline's process and there is no way to stop it from here, so Skyline finishes writing that
> file — PRISM just stops waiting for it and does not use it.

---

## Publishing to Panorama

**Publish to Panorama...** (bottom right, beside Open QC Report) publishes the current output directory:
the QC report and the quant report as wiki pages, each in a Panorama folder you choose with **Browse...**,
the whole output directory uploaded next to the folder holding the raw files, and a links page shown on a
folder's own page, right after Targeted MS Runs (**Links on the folder's page**; it follows the QC folder,
or the quant folder without a QC page, until you choose another, and adding it to the page needs folder
administrator permission). The window opens on
the folders this output directory was last published to (its `panorama.json`), signs in with the sign-in
PanoramaBridge saved on this computer when there is one, and shows the plan before anything is sent.
Publishing again updates the same pages - Panorama keeps the earlier versions of their text - uploads only files that
changed, and refuses to overwrite a page someone edited on Panorama unless **Replace a page edited on
Panorama** is ticked, or a page published from another output directory unless **Take over a page
published from a different output directory** is. The button is available whenever the Output directory holds a QC or quant report,
not only after a run. **Show Command Line** gives the equivalent `prism publish` command. See
[panorama-publishing.md](panorama-publishing.md) for where things go and what Panorama requires of a page.

## Environment variables

Escape hatches for when an automatic choice picks badly. None are needed normally.

| Variable | Effect |
|----------|--------|
| `PRISM_TEMP_DIR` | Where DuckDB spills the Stage 1 sort. By default this sits beside the output, unless the output is on a network drive, in which case it falls back to the machine's temp directory. Set this when the automatic choice lands on a small or quota'd disk. Stage 1 logs the directory it chose. |
| `PRISM_ISOLATION_TIMEOUT_SEC` | How long to let Skyline read isolation windows out of a data file before giving up (default 300). Reading them normally takes ~10 s; raise this only if your data really is that slow to reach. |
| `PRISM_EXTRACT_DIR` | Where `.sky.zip` archives are extracted, instead of beside the archive. One folder per archive underneath. For a Panorama download folder on a slow share, or one you would rather keep clean. |
| `PRISM_PANORAMA_API_KEY` | A Panorama API key for publishing, tried before any saved sign-in. The only sign-in source for `prism publish` on Linux and macOS, which have no Credential Manager. |
| `PRISM_SKYLINECMD` | Full path to `SkylineCmd.exe`, when the automatic discovery finds the wrong installation. |
| `PRISM_PROTEIN_LISTS` | The saved protein-lists file to use instead of `%LOCALAPPDATA%\SkylinePrism\protein-lists.json`. Read by the tool and by the CLI (`prism differential --markers`), so a cluster account can use the same lists as the Windows machine a quant report was made on. The shipped panels are always available either way. |

Memory for the Stage 1 merge is sized from the machine's **free** memory and is set with the
`processing.merge_memory_mb` config key rather than an environment variable — see
[parameters.md](parameters.md#processing--parallelism--memory).
