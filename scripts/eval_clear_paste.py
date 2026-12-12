#!/usr/bin/env python
"""Date-gated clear-pixel paste-back for the SEN12MS-CR-TS bridge, scored without retraining.

The bridge regenerates every pixel, including those that are clear in an input
date, and loses detail there (UnCRtainTS beats it by 2–3 dB on patches under 30%
cloud).  Pasting the clear input pixels back helps only when they still look like
the target: a pixel from another season carries stale radiometry.  This script
runs the model once per batch and scores, from that one output, every variant

    off                       the model output as is
    D<days>_r<px>             keep the composite's clear pixel when the input
                              date it came from is within <days> of the target,
                              and that input is clear within <px> pixels (cloud
                              edges and haze the mask misses)

on each requested split and protocol.  Choose the variant on val, then report
that one variant on test.

Output: one long-form CSV per split/protocol (a row per patch per variant) and a
mean table printed at the end.

    PYTHONPATH=. python scripts/eval_clear_paste.py --ckpt .../latest.ckpt \
        --config configs/sen12mscrts.yaml configs/sen12mscrts_temporal.yaml \
        --splits val test --protocols ours uncrtaints --out-dir outputs/eval/paste_a08_s1
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data import build_dataset, collate_fn  # noqa: E402
from train.evaluate import load_model  # noqa: E402
from utils.metrics import per_sample_metrics  # noqa: E402

log = logging.getLogger("clear_paste")

PROTOCOL_ARGS = {"ours": True, "uncrtaints": False}   # data.ts.exclude_target_from_inputs
INF_DAYS = 100_000


def composite_source(cloudy: torch.Tensor, stack: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Index of the input date each composite pixel was copied from; -1 where all inputs are cloudy.

    The dataset copies clear pixels verbatim, so the source is the clear input equal
    to the composite in every band (ties, e.g. identical no-data, take the first).

    cloudy (B,C,H,W), stack (B,T,C,H,W), masks (B,T,1,H,W) with 1 = cloudy.
    """
    match = (stack == cloudy[:, None]).all(dim=2) & (masks[:, :, 0] < 0.5)       # (B,T,H,W)
    found = match.any(dim=1)
    src = match.float().argmax(dim=1)
    return torch.where(found, src, torch.full_like(src, -1))


def paste_masks(src: torch.Tensor, masks: torch.Tensor, dt_days: torch.Tensor,
                days_list: List[int], radii: List[int]) -> Dict[str, torch.Tensor]:
    """(B,1,H,W) float masks, 1 = keep the composite pixel, per variant name."""
    out: Dict[str, torch.Tensor] = {}
    has_src = src >= 0
    src_c = src.clamp(min=0)
    src_dt = dt_days.abs().gather(1, src_c.flatten(1)).view_as(src)                 # (B,H,W)
    for r in radii:
        m = masks[:, :, 0]
        if r > 0:
            m = F.max_pool2d(m, kernel_size=2 * r + 1, stride=1, padding=r)
        clear_r = (m.gather(1, src_c[:, None]).squeeze(1) < 0.5) & has_src         # source clear within r px
        for d in days_list:
            out[f"D{d if d < INF_DAYS else 'inf'}_r{r}"] = (clear_r & (src_dt <= d)).float()[:, None]
    return out


def load_cfg(configs: List[str], overrides: List[str]):
    root = Path(__file__).resolve().parent.parent / "configs"
    cfg = OmegaConf.load(root / "default.yaml")
    if (root / "paths.yaml").exists():
        cfg = OmegaConf.merge(cfg, OmegaConf.load(root / "paths.yaml"))
    files = [c for c in configs if "=" not in c]
    overrides = [c for c in configs if "=" in c] + overrides
    for f in files:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(f))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg


@torch.no_grad()
def run(bridge, cfg, split: str, protocol: str, args, device) -> Tuple[Path, Dict[str, Dict[str, float]]]:
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(
        [f"data.ts.exclude_target_from_inputs={str(PROTOCOL_ARGS[protocol]).lower()}"]))
    ds = build_dataset(cfg, split=split)
    if args.limit:
        ds = torch.utils.data.Subset(ds, range(min(args.limit, len(ds))))
    shard = ""
    if args.shard:
        k, n = map(int, args.shard.split("/"))
        ds = torch.utils.data.Subset(ds, range(k * len(ds) // n, (k + 1) * len(ds) // n))
        shard = f"_shard{k}of{n}"
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        pin_memory=True, collate_fn=collate_fn)
    log.info("%s / %s: %d samples", split, protocol, len(ds))
    use_amp = cfg.training.mixed_precision and device.type == "cuda"
    amp_dtype = torch.bfloat16   # as train/evaluate.py

    out_csv = Path(args.out_dir) / f"paste_{split}_{protocol}{shard}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sums: Dict[str, Dict[str, float]] = {}
    counts: Dict[str, int] = {}
    with out_csv.open("w", newline="") as fh:
        writer = None
        for bi, batch in enumerate(loader):
            cloudy = batch["cloudy"].to(device)
            clean = batch["clean"].to(device).float().clamp(0, 1)
            sar = batch["sar"].to(device)
            cm = batch["cloud_mask"].to(device)
            stack = batch["cloudy_stack"].to(device)
            masks = batch["input_masks"].to(device)
            dt_days = batch["input_dt"].to(device) * 365.25
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred = bridge.sample(cloudy, sar, cloud_mask=cm, num_steps=args.nfe, composite=False,
                                     temporal=bridge.temporal_inputs(batch))
            pred = pred.float().clamp(0, 1)

            src = composite_source(cloudy, stack, masks)
            # sanity: every composite-clear pixel (cloud_mask 0) must have a source date
            bad = ((cm[:, 0] < 0.5) & (src < 0)).float().mean().item()
            if bad > 1e-4:
                log.warning("batch %d: %.4f of clear composite pixels have no source date", bi, bad)
            variants = {"off": torch.zeros_like(cm)}
            variants.update(paste_masks(src, masks, dt_days, args.days, args.radii))

            cloudy_c = cloudy.float().clamp(0, 1)
            for name, keep in variants.items():
                out = keep * cloudy_c + (1 - keep) * pred
                ms = per_sample_metrics(out, clean, cm, use_lpips=args.lpips)
                frac = keep.flatten(1).mean(1).tolist()
                for i, m in enumerate(ms):
                    meta = batch["metadata"][i]
                    row = {"patch_id": meta["patch_id"], "variant": name, "split": split, "protocol": protocol,
                           "cloud_coverage": meta.get("cloud_coverage"),
                           "composite_coverage": meta.get("composite_coverage"),
                           "pasted_frac": frac[i], **m}
                    if writer is None:
                        writer = csv.DictWriter(fh, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    s = sums.setdefault(name, {})
                    for k, v in m.items():
                        s[k] = s.get(k, 0.0) + float(v)
                    s["pasted_frac"] = s.get("pasted_frac", 0.0) + frac[i]
                    counts[name] = counts.get(name, 0) + 1
            if bi % 20 == 0:
                log.info("  batch %d/%d", bi, len(loader))
    means = {n: {k: v / counts[n] for k, v in s.items()} for n, s in sums.items()}
    return out_csv, means


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--config", nargs="+", default=[], help="YAMLs merged on default.yaml, then dotlist overrides")
    p.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    p.add_argument("--protocols", nargs="+", default=["ours", "uncrtaints"], choices=list(PROTOCOL_ARGS))
    p.add_argument("--days", nargs="+", type=int, default=[15, 30, 60, 90, 180, INF_DAYS],
                   help=f"date gates in days ({INF_DAYS} = no gate)")
    p.add_argument("--radii", nargs="+", type=int, default=[0, 3], help="cloud-mask dilation in pixels")
    p.add_argument("--nfe", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="first N samples only (smoke test)")
    p.add_argument("--shard", default="", help="K/N: score only the K-th of N contiguous chunks (0-based), "
                   "written to paste_<split>_<protocol>_shardKofN.csv; concatenate the chunks afterwards")
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--out-dir", required=True)
    args, overrides = p.parse_known_args()

    cfg = load_cfg(args.config, overrides)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bridge = load_model(Path(args.ckpt), cfg, device)

    for split in args.splits:
        for protocol in args.protocols:
            path, means = run(bridge, cfg, split, protocol, args, device)
            log.info("wrote %s", path)
            print(f"\n== {split} / {protocol}  (NFE {args.nfe})")
            keys = ["psnr", "ssim", "sam", "lpips", "psnr_cloud", "pasted_frac"]
            print(f"{'variant':14s}" + "".join(f"{k:>12s}" for k in keys))
            for name, m in means.items():
                print(f"{name:14s}" + "".join(f"{m[k]:12.4f}" if k in m else f"{'—':>12s}" for k in keys))


if __name__ == "__main__":
    main()
