#!/usr/bin/env python
"""How often each training sampler poses a far-target task.

For every training patch of the official split, draws samples with
  ours        target uniform among dates with cloud cover < 0.1% (else the least
              cloudy date), three random other dates with 10-100% cover as inputs
              (any other dates if fewer qualify), as in configs/sen12mscrts.yaml;
  uncrtaints  the same target rule, inputs = the other three dates of the centred
              window of four consecutive time steps (UnCRtainTS random_sampler,
              external/UnCRtainTS/data/dataLoader.py:333);
and records the gap in days from the target to the nearest input.

    python scripts/train_sampler_gaps.py --root Dataset/SEN12MSCRTS \
        --mask-dir Dataset/SEN12MSCRTS/cloud_masks --draws 4 --out results/protocol/train_sampler_gaps.csv
"""

from __future__ import annotations

import argparse
import csv
from datetime import date
from pathlib import Path

import numpy as np
import torch

from data.sen12mscrts_dataset import SEN12MSCRTSDataset


def uncrtaints_inputs(target: int, n_t: int, n_input: int = 3) -> list[int]:
    windows = np.lib.stride_tricks.sliding_window_view(np.arange(n_t), n_input + 1)
    hits = [w for w in windows if target in w]
    return [int(t) for t in hits[len(hits) // 2] if t != target]


def gap_days(dates: list[str], target: int, inputs: list[int]) -> float:
    if not dates[target] or any(not dates[t] for t in inputs):
        return float("nan")
    td = date.fromisoformat(dates[target])
    return float(min(abs((date.fromisoformat(dates[t]) - td).days) for t in inputs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--mask-dir", required=True)
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.manual_seed(0)
    ds = SEN12MSCRTSDataset(a.root, split="train", mask_dir=a.mask_dir, target_policy="random_clear",
                            input_policy="random", exclude_target_from_inputs=True, clear_thresh=1e-3,
                            min_input_cov=0.1, max_input_cov=1.0, split_protocol="official", augment=False)
    rows = []
    for idx in range(len(ds)):
        t_idx, row = ds._index[idx]
        tile = ds._tiles[t_idx]
        dates = tile["s2_dates"]
        for _ in range(a.draws):
            target, inputs, _ = ds._select(tile["coverage"][row], tile["valid"][row])
            g_ours = gap_days(dates, target, inputs)
            g_unc = gap_days(dates, target, uncrtaints_inputs(target, len(dates)))
            rows.append([tile["key"], g_ours, g_unc])

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tile", "gap_ours", "gap_uncrtaints"])
        w.writerows(rows)
    g = np.array([[r[1], r[2]] for r in rows], dtype=float)
    for j, name in enumerate(("ours", "uncrtaints")):
        x = g[:, j][np.isfinite(g[:, j])]
        print(f"{name}: n={len(x)} median={np.median(x):.0f} d  >30 d {np.mean(x > 30):.3f}  >60 d {np.mean(x > 60):.3f}  >120 d {np.mean(x > 120):.3f}")


if __name__ == "__main__":
    main()
