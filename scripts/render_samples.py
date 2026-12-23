"""
Render comparison strips for selected test samples without a full evaluation.

Usage:
    python scripts/render_samples.py --config configs/sen12mscrts.yaml \\
        --ckpt outputs/checkpoints/bridge_ts_v1/best.ckpt --nfe 3 \\
        --count 20 --out-dir outputs/eval/ts_v1/ours/strips_nfe3 [dotlist overrides]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data import build_dataset, collate_fn          # noqa: E402
from train.evaluate import load_model, save_comparison_strip, _to_uint8, _sar_to_uint8  # noqa: E402
from utils.metrics import compute_metrics            # noqa: E402


def _save_tiles(tile_dir: Path, index: int, batch: dict, i: int, pred, clean, sar) -> None:
    import numpy as np
    from PIL import Image
    tile_dir.mkdir(parents=True, exist_ok=True)
    rgb = clean[[2, 1, 0]].float().cpu().numpy()
    stretch = (float(np.percentile(rgb, 1)), float(np.percentile(rgb, 99)))
    panels = {"target": clean, "pred": pred}
    if "cloudy_stack" in batch:
        for t, img in enumerate(batch["cloudy_stack"][i]):
            panels[f"input{t}"] = img
    else:
        panels["input0"] = batch["cloudy"][i]
    for name, img in panels.items():
        Image.fromarray(_to_uint8(img, stretch=stretch)).save(tile_dir / f"{index:05d}_{name}.png")
        if name.startswith("input"):
            # Thick cloud lies far above the target's range and clips to flat
            # white there.  Raising only the top of the scale to the input's own
            # 99th percentile keeps the cloud's texture; keeping the target's
            # floor keeps a narrow cloud-only range from tinting the cloud.
            top = float(np.percentile(img[[2, 1, 0]].float().cpu().numpy(), 99))
            own = (stretch[0], max(stretch[1], top))
            Image.fromarray(_to_uint8(img, stretch=own)).save(tile_dir / f"{index:05d}_{name}_own.png")
    Image.fromarray(_sar_to_uint8(sar[:2])).save(tile_dir / f"{index:05d}_sar.png")
    if "input_masks" in batch:
        cover = batch["input_masks"][i].float().mean(dim=(1, 2, 3)).tolist()
        (tile_dir / f"{index:05d}_cloud_cover.txt").write_text(
            " ".join(f"{c:.3f}" for c in cover) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, nargs="+", help="YAML(s) merged in order on top of default.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--nfe", type=int, default=3)
    ap.add_argument("--count", type=int, default=20, help="Evenly spaced samples across the split")
    ap.add_argument("--indices", type=int, nargs="*", default=None, help="Explicit dataset indices")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tiles", action="store_true",
                    help="also save each panel (input dates, SAR, prediction, target) as its own PNG in "
                         "<out-dir>/tiles, optical panels on the target's colour scale; "
                         "each input date also on its own scale (*_own.png), with its "
                         "cloud cover in <idx>_cloud_cover.txt")
    args, overrides = ap.parse_known_args()

    root = Path(__file__).resolve().parent.parent / "configs"
    cfg = OmegaConf.load(root / "default.yaml")
    if (root / "paths.yaml").exists():
        cfg = OmegaConf.merge(cfg, OmegaConf.load(root / "paths.yaml"))
    # --config is nargs="+", so it swallows dotlist overrides that follow it
    overrides = [c for c in args.config if "=" in c] + overrides
    for extra in (c for c in args.config if "=" not in c):
        cfg = OmegaConf.merge(cfg, OmegaConf.load(extra))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bridge = load_model(Path(args.ckpt), cfg, device)
    ds = build_dataset(cfg, split=args.split)
    idx = args.indices or [round(i * (len(ds) - 1) / max(args.count - 1, 1)) for i in range(args.count)]
    loader = DataLoader(Subset(ds, idx), batch_size=4, num_workers=4, collate_fn=collate_fn)
    composite = cfg.data.get("composite_output", True)
    out_dir = Path(args.out_dir)

    k = 0
    with torch.no_grad():
        for batch in loader:
            x_c, x_0, sar, cm = (batch[n].to(device) for n in ("cloudy", "clean", "sar", "cloud_mask"))
            pred = bridge.sample(x_c, sar, cloud_mask=cm, num_steps=args.nfe, composite=composite,
                                 temporal=bridge.temporal_inputs(batch)).float().clamp(0, 1)
            for i in range(pred.shape[0]):
                m = compute_metrics(pred[i:i + 1], x_0[i:i + 1].float())
                meta = batch["metadata"][i]
                name = f"sample_{idx[k]:05d}.png"
                save_comparison_strip(
                    sar=sar[i], cloudy=x_c[i], pred=pred[i], clean=x_0[i],
                    save_path=out_dir / name, cloud_mask=cm[i:i + 1],
                    psnr_val=m["psnr"], ssim_val=m["ssim"], sam_val=m["sam"],
                    coverage=meta.get("cloud_coverage"),
                )
                if args.tiles:
                    _save_tiles(out_dir / "tiles", idx[k], batch, i, pred[i], x_0[i], sar[i])
                dates = f"inputs {meta.get('input_dates')} -> target {meta.get('target_date')}" if "target_date" in meta else ""
                print(f"{name}  PSNR={m['psnr']:.2f}  SSIM={m['ssim']:.3f}  {meta.get('patch_id', '')}  {dates}", flush=True)
                k += 1


if __name__ == "__main__":
    main()
