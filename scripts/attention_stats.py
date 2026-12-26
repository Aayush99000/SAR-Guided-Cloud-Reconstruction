"""Where does the temporal attention put its weight?  Per-patch statistics.

One forward pass per patch (one sampling step, t = 1), recording the
head-averaged attention weights of the finest fusion level.  At that level's
resolution, a pixel counts as clear in a date when its mask is clear on at
least half of the pixel's footprint.  For each patch this writes:

  null_never        mean null-token weight on pixels clear in no input
  null_seen         mean null-token weight on pixels clear in at least one input
  cloudy_seen       mean total weight on cloudy dates at those pixels
  share_nearest     at pixels clear in >= 2 inputs: share of the date weight
                    (null excluded) on the clear input nearest in time to the target
  share_leastcloudy same, on the clear input with the lowest patch cloud cover
                    (the composite's choice)
  share_chance      1 / (number of clear inputs), averaged over the same pixels
  n_never, n_seen, n_multi   pixel counts at that resolution

    PYTHONPATH=. python scripts/attention_stats.py --config configs/sen12mscrts.yaml \\
        configs/sen12mscrts_temporal.yaml data.ts.exclude_target_from_inputs=true \\
        --ckpt CKPT --out attn.csv [--shard K/N]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from data import build_dataset, collate_fn
from models.backbone import temporal as tmod
from train.evaluate import load_model


def load_cfg(items):
    root = Path(__file__).resolve().parent.parent / "configs"
    cfg = OmegaConf.load(root / "default.yaml")
    if (root / "paths.yaml").exists():
        cfg = OmegaConf.merge(cfg, OmegaConf.load(root / "paths.yaml"))
    for c in items:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist([c]) if "=" in c else OmegaConf.load(c))
    return cfg


def patch_stats(w: torch.Tensor, masks: torch.Tensor, dt: torch.Tensor, cov: torch.Tensor) -> dict:
    """w: (T+1, h, w) attention; masks: (T, H, W) cloudy=1; dt: (T,) offsets; cov: (T,) cover."""
    T, h = masks.shape[0], w.shape[-1]
    clear = F.adaptive_avg_pool2d(masks[None].float(), h)[0] < 0.5            # (T, h, w)
    n_clear = clear.sum(0)
    never, seen, multi = n_clear == 0, n_clear >= 1, n_clear >= 2
    wd = w[:T]
    out = {"n_never": int(never.sum()), "n_seen": int(seen.sum()), "n_multi": int(multi.sum())}
    out["null_never"] = float(w[T][never].mean()) if never.any() else float("nan")
    out["null_seen"] = float(w[T][seen].mean()) if seen.any() else float("nan")
    out["cloudy_seen"] = float((wd * ~clear).sum(0)[seen].mean()) if seen.any() else float("nan")
    if multi.any():
        share = wd / wd.sum(0, keepdim=True).clamp_min(1e-12)                  # date weights, null excluded
        big = torch.tensor(1e9)
        near = torch.where(clear, dt.abs()[:, None, None], big).argmin(0)      # nearest clear input
        least = torch.where(clear, cov[:, None, None], big).argmin(0)          # least cloudy clear input
        pick = lambda idx: share.gather(0, idx[None])[0][multi].mean()
        out["share_nearest"] = float(pick(near))
        out["share_leastcloudy"] = float(pick(least))
        out["share_chance"] = float((1.0 / n_clear[multi].float()).mean())
    else:
        out.update(share_nearest=float("nan"), share_leastcloudy=float("nan"), share_chance=float("nan"))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", nargs="+", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", default=None, metavar="K/N")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=4)
    args, extra = p.parse_known_args()
    cfg = load_cfg(args.config + extra)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = build_dataset(cfg, split="test")
    idx = range(len(ds))
    if args.limit:
        idx = range(min(args.limit, len(ds)))
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        idx = idx[k::n]
    loader = DataLoader(Subset(ds, idx), batch_size=args.batch_size, shuffle=False,
                        num_workers=cfg.training.num_workers, collate_fn=collate_fn)
    bridge = load_model(Path(args.ckpt), cfg, device)

    rows = []
    with torch.no_grad():
        for b, batch in enumerate(loader):
            tmod.RECORD = []
            bridge.sample(batch["cloudy"].to(device), batch["sar"].to(device),
                          cloud_mask=batch["cloud_mask"].to(device), num_steps=1,
                          composite=cfg.data.get("composite_output", True),
                          temporal=bridge.temporal_inputs(batch))
            w = max(tmod.RECORD, key=lambda a: a.shape[-1]).cpu()              # finest fusion level
            tmod.RECORD = None
            masks = batch["input_masks"][:, :, 0]                               # (B, T, H, W)
            cov = masks.flatten(2).mean(2)
            for i, meta in enumerate(batch["metadata"]):
                rows.append({"patch_id": meta["patch_id"], "res": int(w.shape[-1]),
                             **patch_stats(w[i], masks[i], batch["input_dt"][i], cov[i])})
            if (b + 1) % 25 == 0:
                print(f"{len(rows)} patches", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
