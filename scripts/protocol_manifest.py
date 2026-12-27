"""Describe the SEN12MS-CR-TS test protocol patch by patch, and score trivial baselines.

For each test patch and each protocol ("ours": target excluded from the inputs;
"uncrtaints": target may be an input, as in UnCRtainTS's fixed sampler) this
writes one manifest row: the target and input dates, each input's offset from
the target in days, the gap to the nearest input, whether the target is itself
an input, the cloud cover of target and inputs, and the fraction of the patch
that is cloudy in every input (the mask M of the paper).  It also records how
many dates tie for "least cloudy": np.argsort breaks such ties differently on
different CPUs, so the manifest, once written, is the protocol (the dataset
reads it through data.ts.test_selection_manifest).  To write it afresh, pass
data.ts.test_selection_manifest=null.

With --baselines it also scores reconstructions that need no model, with the
same metric code as train/evaluate.py (--baselines NAME ... scores a subset):
  composite      the cloud-aware composite x_1 that the bridge starts from
                 (each pixel from the least cloudy input in which it is clear)
  least_cloudy   the input date with the lowest cloud cover
  nearest_clear  each pixel from the input nearest in time to the target in
                 which it is clear, a best-available-pixel composite ranked by
                 date; pixels cloudy in every input take the per-band median of
                 the patch's filled pixels (the input mean if none is clear)

    PYTHONPATH=. python scripts/protocol_manifest.py --config configs/sen12mscrts.yaml \\
        --out-dir outputs/eval --baselines

Outputs (under --out-dir):
  protocol/test_manifest.csv
  trivial_<name>/<protocol>/test_metrics.csv
"""
from __future__ import annotations

import argparse
import csv
from datetime import date
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from data.sen12mscrts_dataset import SEN12MSCRTSDataset
from utils.metrics import per_sample_metrics

PROTOCOLS = {"ours": True, "uncrtaints": False}   # protocol -> exclude_target_from_inputs
BASELINES = ("composite", "least_cloudy", "nearest_clear")


def nearest_clear(s, least_cloudy: int) -> torch.Tensor:
    """Per pixel, the clear value from the input closest in time to the target;
    pixels clear in no input get the per-band median of the filled ones, and a
    patch with no clear pixel at all copies its least cloudy input."""
    stack, clear = s["cloudy_stack"], s["input_masks"][:, 0] < 0.5       # (T,C,H,W), (T,H,W)
    out = stack.mean(0)
    filled = torch.zeros_like(clear[0])
    for k in torch.argsort(s["input_dt"].abs(), stable=True).tolist():
        take = clear[k] & ~filled
        out[:, take] = stack[k][:, take]
        filled |= take
    if not filled.any():
        return stack[least_cloudy].clone()
    if not filled.all():
        out[:, ~filled] = out[:, filled].median(dim=1).values[:, None]
    return out


def load_cfg(configs):
    root = Path(__file__).resolve().parent.parent / "configs"
    cfg = OmegaConf.load(root / "default.yaml")
    if (root / "paths.yaml").exists():
        cfg = OmegaConf.merge(cfg, OmegaConf.load(root / "paths.yaml"))
    for c in configs:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist([c]) if "=" in c else OmegaConf.load(c))
    return cfg


def manifest_rows(ds: SEN12MSCRTSDataset, protocol: str):
    """Selection metadata for every patch, from the cloud-mask index only (no imagery)."""
    for idx, (t_idx, row) in enumerate(ds._index):
        tile = ds._tiles[t_idx]
        cov = tile["coverage"][row]
        target, inputs, _ = ds.selection(idx)
        c = np.where(tile["valid"][row], cov, np.inf)
        h, w = tile["hw"]
        packed = ds._masks(t_idx)[row, inputs]
        masks = np.unpackbits(packed, axis=-1, count=h * w).reshape(len(inputs), h, w).astype(bool)
        t_day = date.fromisoformat(tile["s2_dates"][target])
        dt = [(date.fromisoformat(tile["s2_dates"][t]) - t_day).days for t in inputs]
        yield {
            "protocol": protocol,
            "patch_id": f"{tile['key']}/p{int(tile['patch_ids'][row])}",
            "roi": tile["key"],
            "target_t": target,
            "input_t": " ".join(str(t) for t in inputs),
            "target_date": tile["s2_dates"][target],
            "input_dates": " ".join(tile["s2_dates"][t] for t in inputs),
            "input_dt_days": " ".join(str(d) for d in dt),
            "min_gap_days": min(abs(d) for d in dt),
            "target_in_inputs": int(target in inputs),
            "target_coverage": round(float(cov[target]), 5),
            "n_tied_least_cloudy": int((c == c.min()).sum()),
            "target_date_first_tied": tile["s2_dates"][int(np.argmin(c))],
            "input_coverage": " ".join(f"{cov[t]:.5f}" for t in inputs),
            "mean_input_coverage": round(float(np.mean([cov[t] for t in inputs])), 5),
            "never_clear_frac": round(float(masks.all(axis=0).mean()), 5),
        }


def write_csv(path: Path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


def score_baselines(ds: SEN12MSCRTSDataset, protocol: str, out_dir: Path, workers: int, limit: int | None,
                    names=BASELINES):
    n = len(ds) if limit is None else min(limit, len(ds))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, range(n)), batch_size=1, num_workers=workers,
        collate_fn=lambda b: b[0])
    recs = {name: [] for name in names}
    for i, s in enumerate(loader):
        meta = s["metadata"]
        k = int(s["input_masks"].flatten(1).mean(1).argmin())   # least-cloudy input (cover = mask mean)
        make = {"composite": lambda: s["cloudy"], "least_cloudy": lambda: s["cloudy_stack"][k],
                "nearest_clear": lambda: nearest_clear(s, k)}
        preds = {name: make[name]() for name in names}
        target, mask = s["clean"][None], s["cloud_mask"][None]
        base = {"patch_id": meta["patch_id"], "cloud_coverage": meta["cloud_coverage"],
                "season": meta["season"], "roi": f"{meta['region']}/{meta['roi']}/{meta['tile']}"}
        for name, p in preds.items():
            m = per_sample_metrics(p[None].clamp(0, 1), target, mask, use_lpips=True)[0]
            recs[name].append({**base, **{key: float(v) for key, v in m.items()}})
        if (i + 1) % 250 == 0:
            print(f"  {protocol}: {i + 1}/{n}", flush=True)
    for name, rows in recs.items():
        write_csv(out_dir / f"trivial_{name}" / protocol / "test_metrics.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", nargs="+", default=["configs/sen12mscrts.yaml"])
    p.add_argument("--out-dir", type=Path, default=Path("outputs/eval"))
    p.add_argument("--baselines", nargs="*", choices=BASELINES, default=None,
                   help="also score trivial baselines (all of them if no names are given)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=None, help="score only the first N patches (smoke test)")
    args = p.parse_args()

    rows = []
    for protocol, exclude in PROTOCOLS.items():
        cfg = load_cfg(args.config + [f"data.ts.exclude_target_from_inputs={str(exclude).lower()}"])
        ds = SEN12MSCRTSDataset.from_config(cfg, split="test")
        rows += list(manifest_rows(ds, protocol))
        if args.baselines is not None:
            score_baselines(ds, protocol, args.out_dir, args.workers, args.limit,
                            tuple(args.baselines) or BASELINES)
    write_csv(args.out_dir / "protocol" / "test_manifest.csv", rows)


if __name__ == "__main__":
    main()
