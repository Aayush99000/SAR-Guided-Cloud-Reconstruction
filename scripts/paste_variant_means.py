"""Summarise eval_clear_paste.py output into variant_means.csv.

Mean of each metric per (split, protocol, variant).  Infinite PSNR is set to
50 dB before averaging: under the UnCRtainTS protocol the target can be one of
the inputs, and pasting it back gives an exact copy.  Run it on the full
per-patch output (all gates); the committed per-patch CSVs keep only the
off, D30_r0 and Dinf_r0 rows.

    python scripts/paste_variant_means.py results/paste_a08_s1_e100
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PSNR_CAP = 50.0
COLS = ["psnr", "ssim", "sam", "lpips", "psnr_cloud", "pasted_frac"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, help="default: <run_dir>/variant_means.csv")
    a = ap.parse_args()
    files = [p for p in sorted(a.run_dir.glob("paste_*_*.csv")) if "shard" not in p.name]
    d = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    d["psnr"] = d.psnr.replace([np.inf], PSNR_CAP)
    order = {"val": 0, "test": 1}
    m = (d.groupby(["split", "protocol", "variant"], sort=False)[COLS].mean().round(4).reset_index()
         .sort_values(["split", "protocol"], key=lambda s: s.map(order) if s.name == "split" else s, kind="stable"))
    m.to_csv(a.out or a.run_dir / "variant_means.csv", index=False)
    print(m.to_string(index=False))


if __name__ == "__main__":
    main()
