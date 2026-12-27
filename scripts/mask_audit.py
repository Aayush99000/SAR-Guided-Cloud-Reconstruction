"""How opaque are the input dates that the cloud mask marks as fully cloudy?

The s2cloudless masks (UnCRtainTS settings) decide which dates the temporal
attention can use and which pixels count as never observed.  For every input
date of every test patch this records the mask cover and the median top-of-
atmosphere reflectance of B2 (blue) and of the RGB mean; thick cloud is bright
in blue, while clear land and thin haze over land are not.  It also draws a grid
of randomly chosen fully masked input dates, all with the same fixed stretch,
for visual inspection.

    PYTHONPATH=. python scripts/mask_audit.py --config configs/sen12mscrts.yaml \\
        configs/sen12mscrts_temporal.yaml data.ts.exclude_target_from_inputs=true \\
        --out-dir outputs/eval/mask_audit [--n-show 64] [--limit 20]

Writes dates.csv (one row per patch and input date), sample.csv (the dates in
the grid, in grid order) and grid.png.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from data import build_dataset
from scripts.attention_stats import load_cfg

STRETCH = 0.3   # RGB reflectance mapped to white; brighter values saturate


def write_csv(path: Path, rows: list) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-show", type=int, default=64)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    args, extra = p.parse_known_args()
    cfg = load_cfg(args.config + extra)
    ds = build_dataset(cfg, split="test")
    idx = range(min(args.limit, len(ds))) if args.limit else range(len(ds))
    loader = DataLoader(Subset(ds, idx), batch_size=1, num_workers=args.workers, collate_fn=lambda b: b[0])

    rows = []
    for i, s in zip(idx, loader):
        stack, masks = s["cloudy_stack"], s["input_masks"][:, 0]                # (T,4,H,W), (T,H,W)
        for k in range(stack.shape[0]):
            rows.append({"index": i, "patch_id": s["metadata"]["patch_id"], "k": k,
                         "dt_days": round(float(s["input_dt"][k]) * 365.25),
                         "cover": float(masks[k].mean()),
                         "b2_median": float(stack[k, 0].median()),
                         "rgb_median": float(stack[k, :3].mean(0).median())})
        if (i + 1) % 250 == 0:
            print(f"{i + 1} patches", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "dates.csv", rows)

    full = [r for r in rows if r["cover"] >= 1.0]
    rng = np.random.default_rng(0)
    pick = [full[j] for j in rng.choice(len(full), size=min(args.n_show, len(full)), replace=False)]
    write_csv(args.out_dir / "sample.csv", [{"cell": c, **r} for c, r in enumerate(pick)])
    b2 = np.array([r["b2_median"] for r in full])
    print(f"{len(rows)} input dates, {len(full)} fully masked ({len(full) / len(rows):.1%}); "
          f"B2 median of fully masked dates: quartiles {np.round(np.quantile(b2, [.25, .5, .75]), 3).tolist()}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = 8
    rows_n = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 1.6, rows_n * 1.75))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for c, r in enumerate(pick):
        rgb = ds[int(r["index"])]["cloudy_stack"][int(r["k"]), [2, 1, 0]].permute(1, 2, 0).numpy()
        ax = np.atleast_1d(axes).ravel()[c]
        ax.imshow(np.clip(rgb / STRETCH, 0, 1))
        ax.set_title(f"{c}  B2 {r['b2_median']:.2f}", fontsize=7)
    fig.suptitle(f"Fully masked input dates (random, seed 0); RGB stretched 0-{STRETCH}", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out_dir / "grid.png", dpi=110)
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
