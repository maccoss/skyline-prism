#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Generate the MS1 TIC normalization golden (`global_normalization.method: tic`) from Skyline.

The reference is Skyline itself: its "Total Ion Current" normalization method, run by SkylineCmd on a
document from the ProteoWizard repository. Nothing here imports PRISM, and nothing here computes a
normalized area - every expected value is one Skyline wrote.

    document  pwiz_tools/Skyline/TestConnected/ArdiaFileUploadTest.data/
              MOBIE Quant Oct 2024_2024-10-09_13-20-22/MOBIE Quant Oct 2024.sky (with its .skyd, .imsdb)

Skyline's definition (Model/DocSettings/SrmSettings.cs, GetTicNormalizationDenominator):

    normalized area = area / (file's TicArea / median TicArea over the document's files)

Three exports of the same peaks are combined:

    raw       normalization="none"
    measured  normalization="tic", the TIC areas Skyline measured (they span about 1.2x)
    wide      normalization="tic", the TIC areas scaled by known factors of 1/8 to 2, because a cohort
              whose files all have the same TIC cannot show that the method handles samples that do not.
              Skyline takes the TIC area from the .skyd, so that is the file patched; Skyline then
              computes the median and the normalized areas from the patched values.

Only a scratch copy of the document is opened, and never saved. SkylineCmd keeps the report definition
it is given for that run only (it persists settings only under --save-settings).

Run from the repository root, on Windows with Skyline or Skyline-daily installed:

    uv run dotnet/tests/fixtures/tic_normalization/generate.py --document "<path to the .sky>" \
        --skyline-cmd "<path to SkylineCmd.exe>"
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOLECULES = 8  # enough to be a matrix; the arithmetic is the same for every one
SEED = 20261226


def export(cmd: str, folder: Path) -> dict[tuple[str, str], dict[str, str]]:
    out = folder / "report.csv"
    run = subprocess.run(
        [cmd, f"--in={folder / 'doc.sky'}", "--report-conflict-resolution=overwrite",
         f"--report-add={HERE / 'TicGolden.skyr'}", "--report-name=TicGolden",
         f"--report-file={out}", "--report-format=csv", "--report-invariant"],
        capture_output=True, text=True, check=False)
    if run.returncode != 0 or not out.exists():
        raise SystemExit(f"SkylineCmd failed for {folder.name}:\n{run.stdout}\n{run.stderr}")
    with out.open(encoding="utf-8-sig", newline="") as f:
        return {(r["Peptide"], r["Replicate"]): r for r in csv.DictReader(f)}


def prepare(document: Path, folder: Path, normalization: str) -> None:
    folder.mkdir()
    text = document.read_text(encoding="utf-8")
    text, n = re.subn(r'(<quantification [^>]*normalization=")[^"]*"', rf'\g<1>{normalization}"', text)
    if n != 1:
        raise SystemExit("expected exactly one <quantification normalization=...> in the document")
    (folder / "doc.sky").write_text(text, encoding="utf-8", newline="")
    shutil.copy(document.with_suffix(".skyd"), folder / "doc.skyd")
    for library in document.parent.glob("*.imsdb"):
        shutil.copy(library, folder)


def scale_tic_areas(skyd: Path, tic_areas: list[float]) -> None:
    """Multiply each file's TIC area (a float32 in the .skyd file table) by a factor in [1/8, 2]."""
    rng = random.Random(SEED)
    data = skyd.read_bytes()
    for area in tic_areas:
        old = struct.pack("<f", area)
        if data.count(old) != 1:
            raise SystemExit(f"TIC area {area} is in the .skyd {data.count(old)} times, not once")
        new = struct.pack("<f", float(round(area * 2 ** rng.uniform(-3, 1))))
        data = data.replace(old, new)
    skyd.write_bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document", type=Path, required=True)
    parser.add_argument("--skyline-cmd", required=True)
    args = parser.parse_args()

    version = subprocess.run(
        [args.skyline_cmd, "--version"], capture_output=True, text=True, check=False
    ).stdout.strip().splitlines()[0].strip()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, method in (("raw", "none"), ("measured", "tic"), ("wide", "tic")):
            prepare(args.document, root / name, method)
        raw = export(args.skyline_cmd, root / "raw")
        replicates = list(dict.fromkeys(rep for _, rep in raw))
        areas = {rep: float(row["TicArea"]) for (_, rep), row in raw.items()}
        scale_tic_areas(root / "wide" / "doc.skyd", [areas[rep] for rep in replicates])
        exports = {name: export(args.skyline_cmd, root / name) for name in ("measured", "wide")}

    # Molecules with a positive area in every replicate: PRISM works on log2 areas.
    def complete(molecule: str) -> bool:
        for rep in replicates:
            value = raw[(molecule, rep)]["NormalizedAreaRaw"]
            if value in ("", "#N/A") or not float(value) > 0:
                return False
        return True

    molecules = [m for m in dict.fromkeys(mol for mol, _ in raw) if complete(m)][:MOLECULES]
    if len(molecules) < 3 or len(replicates) % 2 == 0:
        raise SystemExit(f"unusable document: {len(molecules)} molecules, {len(replicates)} replicates")

    def matrix(rows: dict[tuple[str, str], dict[str, str]]) -> list[list[str]]:
        return [[repr(float(rows[(m, rep)]["NormalizedAreaRaw"])) for rep in replicates] for m in molecules]

    golden = {
        "reference": f"{version}: SkylineCmd report column Quantification.NormalizedArea.Raw, "
                     "normalization method Total Ion Current",
        "document": "ProteoWizard/pwiz pwiz_tools/Skyline/TestConnected/ArdiaFileUploadTest.data "
                    "(MOBIE Quant Oct 2024.sky)",
        "note": "LINEAR areas, molecules x replicates. 'wide' has the file TIC areas scaled by factors "
                "of 1/8 to 2 before Skyline normalized. The replicate count is odd, so Skyline's median "
                "TIC (linear) and PRISM's (log2) are the same file. For an even count the two differ by "
                "one constant shared by every sample, which no comparison between samples can see.",
        "raw_area": matrix(raw),
        "cases": [
            {
                "name": name,
                "tic_area": [repr(float(rows[(molecules[0], rep)]["TicArea"])) for rep in replicates],
                "normalized_area": matrix(rows),
            }
            for name, rows in exports.items()
        ],
    }
    path = HERE / "skyline_tic.json"
    path.write_text(json.dumps(golden, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path.name}: {len(molecules)} molecules x {len(replicates)} replicates, {version}")


if __name__ == "__main__":
    main()
