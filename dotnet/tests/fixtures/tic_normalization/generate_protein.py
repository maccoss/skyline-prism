#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.3"]
# ///
"""Generate the golden for protein-level TIC normalization (`protein_normalization.method: tic`).

No other implementation has this step, so it is built from first principles. Nothing here imports PRISM.

The step puts proteins on the MS1 TIC scale when the peptides they were rolled up from have already been
moved by some other normalization. With r = rolled-up and n = normalized peptide log2, sample s:

    t_s = log2(TIC_s) - median(log2 TIC)       the whole TIC scaling
    a_s = median over peptides of (r - n)      what peptide normalization already applied
    protein' = protein - (t_s - a_s)

For a method that shifts a whole sample by one amount, this must equal scaling the UNNORMALIZED proteins
by TIC, because a sum rollup commutes with a shift: log2(sum 2^(r - a)) = log2(sum 2^r) - a. So for the
cases `none` and `median` the expected proteins are computed that way, by a route that never uses a_s,
and the script checks that both routes agree. `per_peptide` moves every peptide by its own amount (as
rt_lowess does); there the definition above is all there is, with a_s from numpy.median.

    uv run dotnet/tests/fixtures/tic_normalization/generate_protein.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PEPTIDES, PROTEINS, SAMPLES = 24, 4, 6  # an even sample count, so the median TIC is an average


def text(a: np.ndarray) -> list:
    return [text(row) for row in a] if a.ndim > 1 else [repr(float(v)) for v in a]


def main() -> None:
    rng = np.random.default_rng(20261226)
    tic = 1e9 * 2.0 ** rng.uniform(-4, 0, SAMPLES)
    t = np.log2(tic) - np.median(np.log2(tic))
    rolled_up = (rng.uniform(18, 30, (PEPTIDES, 1)) + rng.normal(0, 0.7, (PEPTIDES, SAMPLES)) + t)
    protein_of = np.arange(PEPTIDES) % PROTEINS

    def rollup(m: np.ndarray) -> np.ndarray:
        return np.array([np.log2(np.sum(2.0 ** m[protein_of == p], axis=0)) for p in range(PROTEINS)])

    medians = np.median(rolled_up, axis=0)
    shifts = {
        "none": np.zeros((PEPTIDES, SAMPLES)),
        "median": np.tile(medians - np.median(medians), (PEPTIDES, 1)),
        "per_peptide": rng.normal(0, 0.3, (PEPTIDES, SAMPLES)) + 0.8 * t,
    }
    cases = []
    for name, shift in shifts.items():
        normalized = rolled_up - shift
        proteins = rollup(normalized)
        applied = np.median(rolled_up - normalized, axis=0)
        expected = proteins - (t - applied)
        if name != "per_peptide":
            independent = rollup(rolled_up) - t
            assert np.max(np.abs(independent - expected)) < 1e-13, name
            expected = independent
        cases.append({
            "name": name,
            "normalized_log2": text(normalized),
            "peptide_applied_log2": text(applied),
            "protein_applied_log2": text(t - applied),
            "protein_log2": text(proteins),
            "normalized_protein_log2": text(expected),
        })
    golden = {
        "reference": f"first-principles construction, algebra in generate_protein.py (numpy {np.__version__})",
        "note": "LOG2 matrices, rows x samples. For 'none' and 'median' the expected proteins are the "
                "unnormalized sum rollup scaled by TIC directly, a route that does not use the protein "
                "step's formula.",
        "tic_area": text(tic),
        "rolled_up_log2": text(rolled_up),
        "cases": cases,
    }
    path = Path(__file__).resolve().parent / "protein_tic.json"
    path.write_text(json.dumps(golden, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path.name}")


if __name__ == "__main__":
    main()
