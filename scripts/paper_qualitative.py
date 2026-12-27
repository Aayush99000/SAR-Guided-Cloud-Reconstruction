"""Compose the paper's qualitative figure from per-panel tiles.

Tiles come from scripts/render_samples.py --tiles (our model: input dates on
their own colour scale, SAR, prediction, target) and scripts/eval_uncrtaints.py
--tiles-dir (UnCRtainTS prediction on the target's colour scale).  Per-patch
scores are read from the result CSVs, so the figure and the tables agree.

    python scripts/paper_qualitative.py --tiles DIR [DIR ...] --out paper/figures/qualitative.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# test index -> row label; ours is the seed-1 epoch-100 checkpoint that rendered the tiles
# label: ROI (as in Table 2) and the days from the target to the nearest input date
ROWS = [(1364, "Australia 1868/73\nnearest input 15 d"), (3406, "Europe 2017/63\nnearest input 145 d"),
        (393, "Africa 2017/32\nnearest input 10 d\n(failure)")]
COLS = ["Input 1", "Input 2", "Input 3", "SAR, input 1", "UnCRtainTS", "Temporal network", "Target"]
# Times-like TrueType text (not Type 3), to match the paper body
FONTS = {"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
         "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42}


def find(dirs: list[Path], name: str) -> Path:
    for d in dirs:
        for p in (d / name, d / "tiles" / name, d / "tiles_unc_b" / name):
            if p.exists():
                return p
    raise FileNotFoundError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "paper/figures/qualitative.pdf")
    a = ap.parse_args()

    ours = pd.read_csv(ROOT / "results/ts_temporal_a08_official_s1_final/ours/metrics/test_metrics_nfe3.csv")
    unc = pd.read_csv(ROOT / "results/uncrtaints_diagonal_1/ours/test_metrics.csv")
    # cover from the frozen manifest (5 decimals); the tiles' cover files round to 3, which turns 0.99992 into 100%
    man = pd.read_csv(ROOT / "results/protocol/test_manifest.csv")

    plt.rcParams.update({**FONTS, "font.size": 7})
    fig, axes = plt.subplots(len(ROWS), len(COLS), figsize=(6.9, 3.2),
                             gridspec_kw={"wspace": 0.03, "hspace": 0.05})
    for r, (idx, label) in enumerate(ROWS):
        assert man.patch_id[idx] == ours.patch_id[idx]
        cover = [float(c) for c in man.input_coverage[idx].split()]
        files = [f"{idx:05d}_input{i}_own.png" for i in range(3)] + [
            f"{idx:05d}_sar.png", f"{idx:05d}_diagonal_1.png", f"{idx:05d}_pred.png", f"{idx:05d}_target.png"]
        for c, f in enumerate(files):
            ax = axes[r, c]
            ax.imshow(np.asarray(Image.open(find(a.tiles, f)).convert("RGB")), interpolation="none")   # native 256 px
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
            tag = None
            if c < 3:
                v = 100 * cover[c]   # never round a partly clear date up to 100% (or down to 0%)
                tag = f"{round(v) if v in (0, 100) else min(max(round(v), 1), 99)}% cloud"
            elif c == 4:
                tag = f"{unc.psnr[idx]:.1f} dB / {unc.lpips[idx]:.2f}"
            elif c == 5:
                tag = f"{ours.psnr[idx]:.1f} dB / {ours.lpips[idx]:.2f}"
            if tag:
                ax.text(0.03, 0.04, tag, transform=ax.transAxes, color="white", fontsize=6.5,
                        bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.6))
            if r == 0:
                ax.set_title(COLS[c], fontsize=7, pad=2.5)
            if c == 0:
                ax.set_ylabel(label, fontsize=7, labelpad=2)
        assert ours.patch_id[idx] == unc.patch_id[idx]
        print(idx, ours.patch_id[idx], cover, f"ours {ours.psnr[idx]:.2f}/{ours.lpips[idx]:.3f}",
              f"unc {unc.psnr[idx]:.2f}/{unc.lpips[idx]:.3f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight", pad_inches=0.01, dpi=300)


if __name__ == "__main__":
    main()
