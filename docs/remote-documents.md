# Reading Skyline documents on Panorama

`prism run` can take a Skyline document where it is stored on Panorama (or any web server that answers
HTTP range requests) and read it without Skyline and without downloading it:

```bash
# the WebDAV address of the archive, as the folder's file browser links to it
prism run -i "https://panoramaweb.org/_webdav/Lab/Study/%40files/Plate1.sky.zip" -o out/

# or the .skyp file Panorama offers instead of a download
prism run -i Plate1.skyp Plate2.skyp -o out/

# mixed with exported reports
prism run -i Plate1.skyp plate2.parquet -o out/ -m plate2.metadata.csv
```

## What is downloaded

A `.sky.zip` holds the document (`.sky`), its chromatograms (`.skyd`), and often a spectral library. The
chromatograms and libraries are most of the archive - 12 GB of a 13.7 GB plate measured for this
feature - and nothing in the PRISM report needs them. PRISM reads the end of the file, where the zip
keeps its directory, then streams the `.sky` entry alone, inflating and parsing it as it arrives. A
250 MB Panorama Public archive took 3 requests and 233 KB.

The `.sky` is read by ProteoWizard's `ProteoWizard.SkylineAlgorithms` package, the same reader Skyline's
own code is tested against. Rows are made on several threads and written in document order, so memory
does not grow with the document.

## What is written

For each remote input, in `<output-dir>/remote_documents/`:

| File | Content |
|---|---|
| `<label>.parquet` | The PRISM transition report: the columns of `Skyline-PRISM.skyr`, under the invariant names, in the shape Skyline's Parquet export gives them |
| `<label>.metadata.csv` | Replicate, SampleType (as Skyline captions it: Unknown, Standard, Quality Control, ...) and one column per replicate annotation |
| `<label>.remote.json` | The address and size of the file on the server, and the PRISM version, once the export is complete |

The label is the document's file name without `.sky.zip` or `.skyp`, made unique among the run's
inputs; it becomes the batch label, as for an exported report.

**A re-run reuses the files** while the server's file has the same size and PRISM the same version, and
costs one request. Size is the comparison because it is what changes when a document is replaced on
Panorama: LabKey's ETags are weak, and it refuses HEAD to anonymous readers.

**Metadata stays with its own document.** The pipeline pairs metadata files with inputs by position
when there is one file per input, and then keys each file's replicates by its document, so a replicate
name used in two documents (every plate's reference injection) keeps its own sample type. With remote
documents that happens when there is one `-m` file per exported report given, or no `-m` and no
reports: each document's file then goes at its place, and the `-m` files at the reports' places in the
order given. With any other number of `-m` files, every file is keyed by replicate name, as before.

**A run repeated with `--from-provenance` reads the document again**: `parameters.json` names the
exported report, and PRISM maps it back to the document's address through its `.remote.json`, so the
repeat has the document's metadata too. Into the same output directory that is one request.

## Signing in

A public folder (Panorama Public, say) needs nothing. When the server refuses anonymous access, PRISM
tries the Panorama sign-ins this computer has, in the order `prism publish` uses them:
`PRISM_PANORAMA_API_KEY`, then the Credential Manager entries of PanoramaBridge, LabOps and PRISM. The
log names the one accepted (never the secret), and an error names every one tried. Credentials are sent
**only over https**; an http address is read anonymously or not at all.

## Differences from Skyline's export

The report is compared with Skyline's own export of `Skyline-PRISM.skyr` in every cell, by
`RemoteDocumentTests` against a committed golden (see `dotnet/tests/fixtures/README.md`), and was
compared the same way on a 124-replicate Panorama Public document.

- **AcquiredTime** comes from the `.sky`, which records the acquisition time in the local time of the
  computer that saved the document, without saying which zone that was. Skyline takes the exact time
  from the `.skyd`, so the two can differ by that computer's UTC offset - 9 hours on the Panorama Public
  document above, none on the committed fixture. The offset is the same for every run in a document, so
  acquisition order and gap-based batch estimation within it are unaffected; across documents saved in
  different time zones, acquisition order between them can be.
- **Not read:** small molecules (left out), crosslinked peptides (the linked peptides and crosslinkers
  are left out of Peptide and the Unimod sequence) and custom ion names. Export such a document with
  Skyline.
- **The metadata** carries the replicate, its sample type and the replicate annotations; it has no
  AnalyteConcentration column, which the Skyline tool's metadata export has. A batch given as a
  replicate annotation (for example `Batch`) arrives like any other annotation.

## Not yet

The Skyline tool's window takes a `.sky.zip` only once it is downloaded. Reading a Panorama address
from it is planned as a separate change.
