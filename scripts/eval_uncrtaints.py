"""Evaluate pretrained UnCRtainTS / U-TAE checkpoints on our SEN12MS-CR-TS test samples.

The published models (github.com/PatrickTUM/UnCRtainTS, checkpoints linked
from its README) run on inputs from OUR data loader, so they see exactly the
patches, input dates and targets that train/evaluate.py scores our bridge on.
The per-sample CSV has the same columns as train/evaluate.py (metrics on our
4 bands B2 B3 B4 B8, from utils.metrics), plus ``*_13`` columns computed with
UnCRtainTS's own ``img_metrics`` on all 13 bands, which check the reproduction
against their paper (Table 1: UnCRtainTS 27.84 dB, U-TAE 27.05 dB).

Their model takes per input date [S1 VV, VH, S2 13 bands] in [0, 1] and the
acquisition dates in days since the Sentinel-1 launch, averaged over S1/S2.
``--dates repo`` applies their expression for those dates (``torch.tensor`` of
the per-date collated lists, see their ``prepare_data_multi``) to the batch;
``--dates bt`` passes a (B, T) tensor.

    PYTHONPATH=. python scripts/eval_uncrtaints.py \\
        --repo external/UnCRtainTS --ckpt-dir external/uncrtaints_ckpt/diagonal_1 \\
        --config configs/sen12mscrts.yaml data.ts.exclude_target_from_inputs=false \\
        --out outputs/eval/uncrtaints_diagonal_1/uncrtaints/test_metrics.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
import types
from datetime import date
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from data import build_dataset, collate_fn
from train.evaluate import _to_uint8
from utils.metrics import per_sample_metrics

log = logging.getLogger(__name__)

S1_LAUNCH = date(2014, 4, 3)
OUR_BANDS = [1, 2, 3, 7]          # B2 B3 B4 B8, as configs/default.yaml data.optical_bands


def _import_uncrtaints(repo: Path):
    """Import their model code; fvcore is only used for FLOP counting, so stub it."""
    try:
        import fvcore.nn  # noqa: F401
    except ImportError:
        fv = types.ModuleType("fvcore")
        fv.nn = types.ModuleType("fvcore.nn")
        fv.nn.FlopCountAnalysis = fv.nn.flop_count_table = None
        sys.modules["fvcore"], sys.modules["fvcore.nn"] = fv, fv.nn
    sys.path[:0] = [str(repo / "model"), str(repo)]
    from parse_args import create_parser
    from src import utils as unc_utils
    from src.learning.metrics import img_metrics
    from src.model_utils import get_model
    return create_parser, unc_utils, get_model, img_metrics


def _load_model(ckpt_dir: Path, create_parser, unc_utils, get_model, device):
    """Mirror their test_reconstruct.py: parser defaults, updated by the checkpoint's conf.json."""
    config = create_parser(mode="test").parse_args([])
    conf = json.loads((ckpt_dir / "conf.json").read_text())
    keep = {"device", "batch_size", "input_t", "region", "min_cov", "max_cov"}
    for k, v in conf.items():
        if k not in keep:
            setattr(config, k, v)
    config.device = str(device)
    config = unc_utils.str2list(config, ["encoder_widths", "decoder_widths", "out_conv"])
    model = get_model(config).to(device)
    state = torch.load(ckpt_dir / "model.pth.tar", map_location=device)["state_dict"]
    # The released checkpoints predate their ModuleList refactor: in_block1 -> in_block.0,
    # out_block1..5 -> out_block.0..4 (same rename as their load_checkpoint, but kept strict).
    renamed = {}
    for key, val in state.items():
        parts = key.split(".")
        m = re.fullmatch(r"(in_block|out_block)(\d+)", parts[1]) if len(parts) > 1 else None
        if m:
            parts[1] = f"{m.group(1)}.{int(m.group(2)) - 1}"
        renamed[".".join(parts)] = val
    model.load_state_dict(renamed, strict=True)
    model.eval()
    log.info("Loaded %s (%s, loss %s, T=%s, SAR=%s)", ckpt_dir.name, config.model, config.loss,
             config.input_t, config.use_sar)
    return model, config


def _days(d: str) -> int:
    return (date.fromisoformat(d) - S1_LAUNCH).days


def _dates(metadata, mode: str, device) -> torch.Tensor:
    s1 = [[_days(d) for d in m["sar_dates"]] for m in metadata]      # (B, T)
    s2 = [[_days(d) for d in m["input_dates"]] for m in metadata]
    if mode == "bt":
        return torch.stack((torch.tensor(s1), torch.tensor(s2))).float().mean(dim=0).to(device)
    # their prepare_data_multi, on what default_collate makes of a per-sample list: T tensors of shape (B,)
    s1_col = [torch.tensor([row[t] for row in s1]) for t in range(len(s1[0]))]
    s2_col = [torch.tensor([row[t] for row in s2]) for t in range(len(s2[0]))]
    return torch.stack((torch.tensor(s1_col), torch.tensor(s2_col))).float().mean(dim=0).to(device)


def _save_tiles(tile_dir: Path, index: int, name: str, pred: torch.Tensor, clean: torch.Tensor) -> None:
    """Prediction and target on the target's colour scale, as render_samples.py --tiles saves ours."""
    from PIL import Image
    tile_dir.mkdir(parents=True, exist_ok=True)
    rgb = clean[[2, 1, 0]].float().cpu().numpy()
    stretch = (float(np.percentile(rgb, 1)), float(np.percentile(rgb, 99)))
    Image.fromarray(_to_uint8(pred, stretch=stretch)).save(tile_dir / f"{index:05d}_{name}.png")
    Image.fromarray(_to_uint8(clean, stretch=stretch)).save(tile_dir / f"{index:05d}_target.png")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
                        datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--repo", required=True, type=Path, help="UnCRtainTS repository checkout")
    p.add_argument("--ckpt-dir", required=True, type=Path, help="Folder with conf.json and model.pth.tar")
    p.add_argument("--config", nargs="+", default=[], help="Our YAMLs and dotlist overrides, as train/evaluate.py")
    p.add_argument("--out", required=True, type=Path, help="Per-sample CSV")
    p.add_argument("--dates", choices=["repo", "bt"], default="bt")  # identical per patch (smoke test); bt batches
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="Only the first N samples (0 = all)")
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--indices", type=int, nargs="+", default=None,
                   help="Only these test indices (render_samples.py --indices numbering)")
    p.add_argument("--tiles-dir", type=Path, default=None,
                   help="Also save each prediction as <idx>_<ckpt name>.png and the target as "
                        "<idx>_target.png, on the target's colour scale (B4 B3 B2)")
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    cfg = OmegaConf.load(root / "configs" / "default.yaml")
    if (root / "configs" / "paths.yaml").exists():
        cfg = OmegaConf.merge(cfg, OmegaConf.load(root / "configs" / "paths.yaml"))
    for c in [c for c in args.config if "=" not in c]:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(c))
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist([c for c in args.config if "=" in c] + ["data.optical_bands=null"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    create_parser, unc_utils, get_model, img_metrics = _import_uncrtaints(args.repo.resolve())
    model, config = _load_model(args.ckpt_dir, create_parser, unc_utils, get_model, device)

    ds = build_dataset(cfg, split="test")
    idx = args.indices or list(range(min(args.limit, len(ds)) if args.limit else len(ds)))
    if len(idx) < len(ds):
        ds = torch.utils.data.Subset(ds, idx)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        collate_fn=collate_fn)
    log.info("Test set: %d samples, dates mode %s, device %s", len(ds), args.dates, device)

    records, sums = [], {}
    with torch.no_grad():
        for i, batch in enumerate(loader):
            stack = batch["cloudy_stack"].to(device)                     # (B, T, 13, H, W)
            B, T = stack.shape[:2]
            assert stack.shape[2] == 13, f"expected 13 bands, got {stack.shape[2]}"
            sar = batch["sar"].to(device).view(B, T, 2, *stack.shape[-2:])
            x = torch.cat((sar, stack), dim=2) if config.use_sar else stack
            y = batch["clean"].to(device).unsqueeze(1)                    # (B, 1, 13, H, W)
            masks = batch["input_masks"].to(device)                       # stored by set_input only
            model.set_input({"A": x, "B": y, "dates": _dates(batch["metadata"], args.dates, device),
                             "masks": masks})
            model.forward()
            model.rescale()
            pred = model.fake_B[:, 0, :13].float().clamp(0.0, 1.0)       # (B, 13, H, W)
            clean = batch["clean"].to(device).float().clamp(0.0, 1.0)
            cloud_mask = batch["cloud_mask"].to(device)

            ours = per_sample_metrics(pred[:, OUR_BANDS], clean[:, OUR_BANDS], cloud_mask, use_lpips=args.lpips)
            for b, m in enumerate(ours):
                if args.tiles_dir:
                    _save_tiles(args.tiles_dir, idx[len(records)], args.ckpt_dir.name,
                                pred[b, OUR_BANDS], clean[b, OUR_BANDS])
                full = img_metrics(clean[b:b + 1], pred[b:b + 1])     # their call: (1, 13, H, W) each
                meta = batch["metadata"][b]
                rec = {"patch_id": meta["patch_id"], "nfe": 1, "cloud_coverage": meta["cloud_coverage"],
                       "season": meta["season"], "roi": meta["roi"], **m,
                       **{f"{k}_13": float(v) for k, v in full.items()}}
                records.append(rec)
                for k, v in rec.items():
                    if isinstance(v, float) and np.isfinite(v):
                        sums.setdefault(k, []).append(v)
            if i % 200 == 0:
                log.info("%d/%d  PSNR(4) %.2f  PSNR(13) %.2f", len(records), len(ds),
                         np.mean(sums["psnr"]), np.mean(sums["PSNR_13"]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(records[0].keys())
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)
    log.info("Wrote %d rows → %s", len(records), args.out)
    for k in fields[5:]:
        if k in sums:
            log.info("  %-12s %.4f", k, np.mean(sums[k]))


if __name__ == "__main__":
    main()
