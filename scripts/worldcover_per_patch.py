#!/usr/bin/env python
"""Per-patch ESA WorldCover class fractions for the SEN12MS-CR-TS test patches.

Reads the label files written by scripts/fetch_worldcover.py
(<wc_dir>/test/<region>__<roi>__<tile>_wc.npy, (P, H, W) class indices, rows in
cloud-mask index order) and the matching cloud-mask index
(<mask_dir>/test/<region>__<roi>__<tile>_meta.npz, patch_ids), and writes one row
per patch: patch_id (as in results/protocol/test_manifest.csv), the fraction of
labelled pixels in each class, the no-data fraction and the dominant class.

WorldCover is the 2020 map, two years after the 2018 imagery: it describes the
location, not a date.

    python scripts/worldcover_per_patch.py \
        --wc-dir Dataset/SEN12MSCRTS/worldcover --mask-dir Dataset/SEN12MSCRTS/cloud_masks \
        --out results/protocol/worldcover_per_patch.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

CLASS_NAMES = ["tree_cover", "shrubland", "grassland", "cropland", "built_up", "bare_sparse",
               "snow_ice", "water", "herbaceous_wetland", "mangroves", "moss_lichen"]
IGNORE_INDEX = 255


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wc-dir", required=True)
    ap.add_argument("--mask-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = []
    for f in sorted((Path(a.wc_dir) / "test").glob("*_wc.npy")):
        stem = f.name[: -len("_wc.npy")]
        region, roi, tile = stem.split("__")
        meta = np.load(Path(a.mask_dir) / "test" / f"{stem}_meta.npz")
        pids = meta["patch_ids"]
        wc = np.load(f, mmap_mode="r")
        assert wc.shape[0] == len(pids), (f, wc.shape, len(pids))
        for i, pid in enumerate(pids):
            lab = np.asarray(wc[i]).ravel()
            n_all = lab.size
            valid = lab != IGNORE_INDEX
            counts = np.bincount(lab[valid], minlength=len(CLASS_NAMES))[: len(CLASS_NAMES)]
            n_valid = int(valid.sum())
            frac = counts / n_valid if n_valid else np.full(len(CLASS_NAMES), np.nan)
            dom = CLASS_NAMES[int(np.argmax(counts))] if n_valid else ""
            rows.append([f"{region}/{roi}/{tile}/p{int(pid)}", *[f"{x:.4f}" for x in frac],
                         f"{1 - n_valid / n_all:.4f}", dom])

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["patch_id", *CLASS_NAMES, "nodata_frac", "dominant"])
        w.writerows(rows)
    print(f"{len(rows)} patches -> {out}")


if __name__ == "__main__":
    main()
