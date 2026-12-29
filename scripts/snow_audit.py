"""Visual check of the NDSI snow flag behind property (iii).

Draws random flagged test dates as RGB (B4, B3, B2) next to SWIR false colour (B11, B8, B4),
with the flagged pixels outlined, so a person can count true snow, ice on water and other
surfaces. Two sets, both drawn with seed 0 from results/protocol/snow_per_patch.csv:
  inputs   patches with >= 5% flagged snow on mask-clear pixels of some input (the 448 of the
           paper); the cell shows that input date
  targets  targets with > 5% flagged snow (the 46 of the paper); the cell shows the target

    PYTHONPATH=. python scripts/snow_audit.py --out-dir outputs/eval/snow_audit \
        [--n-inputs 36] [--n-targets 24]

Writes sample_inputs.csv / sample_targets.csv (cell, patch, ROI, date, flagged fraction) and
grid_inputs.png / grid_targets.png.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from scripts.roi_diagnostics import B2, B3, B4, B8, B11, ROOT, dataset, read, snow_map, clear_masks


def pick_rows(n_inputs: int, n_targets: int) -> tuple[list[dict], list[dict]]:
    with open(ROOT / "results" / "protocol" / "snow_per_patch.csv") as f:
        s = list(csv.DictReader(f))
    flagged = [r for r in s if float(r["max_input_clear_snow"]) >= 0.05]
    snowy_t = [r for r in s if float(r["target_snow"]) > 0.05]
    rng = np.random.default_rng(0)
    a = [flagged[i] for i in np.sort(rng.choice(len(flagged), min(n_inputs, len(flagged)), replace=False))]
    b = [snowy_t[i] for i in np.sort(rng.choice(len(snowy_t), min(n_targets, len(snowy_t)), replace=False))]
    return a, b


def cells(ds, rows: list[dict], which: str) -> list[dict]:
    keys = {ds._patch_key(i): i for i in range(len(ds))}
    out = []
    for r in rows:
        idx = keys[r["patch_id"]]
        t_idx, row = ds._index[idx]
        tile = ds._tiles[t_idx]
        patch = int(tile["patch_ids"][row])
        target, inputs, _ = ds.selection(idx)
        if which == "inputs":
            frac = [float(v) for v in r["input_clear_snow"].split()]
            t = list(inputs)[int(np.argmax(frac))]
            clear = clear_masks(ds, t_idx, row, [t])[0]
        else:
            t, clear = target, None
        x = read(ds._s2_path(tile, t, patch))
        flag = snow_map(x) & (clear if clear is not None else True)
        out.append({"patch": r["patch_id"], "roi": r["roi"], "date": tile["s2_dates"][t],
                    "flagged": round(float(flag.mean()), 3), "x": x, "flag": flag})
    return out


def draw(cs: list[dict], title: str, path: Path, ncol: int = 6) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nrow = int(np.ceil(len(cs) / ncol))
    fig, axes = plt.subplots(nrow, 2 * ncol, figsize=(2 * ncol * 1.25, nrow * 1.45))
    for a in axes.ravel():
        a.axis("off")
    for k, c in enumerate(cs):
        r, q = divmod(k, ncol)
        rgb = np.clip(c["x"][[B4, B3, B2]].transpose(1, 2, 0) * 3.5, 0, 1)
        swir = np.clip(c["x"][[B11, B8, B4]].transpose(1, 2, 0) * 2.5, 0, 1)
        for j, img in enumerate((rgb, swir)):
            ax = axes[r, 2 * q + j]
            ax.imshow(img, interpolation="none")
            if j == 1 and c["flag"].any():
                ax.contour(c["flag"].astype(float), levels=[0.5], colors="magenta", linewidths=0.4)
        roi = c["roi"].replace("ROIs", "").replace("europa", "EU").replace("asiaEast", "AE") \
                      .replace("asiaWest", "AW").replace("america", "AM").replace("africa", "AF") \
                      .replace("australia", "AU")
        axes[r, 2 * q].set_title(f"#{k} {roi} {c['date'][5:]} {c['flagged']:.0%}", fontsize=5.5, loc="left")
    fig.suptitle(title, fontsize=8)
    fig.tight_layout(pad=0.2, w_pad=0.1, h_pad=0.4)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "eval" / "snow_audit")
    p.add_argument("--n-inputs", type=int, default=36)
    p.add_argument("--n-targets", type=int, default=24)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds = dataset([])
    a, b = pick_rows(args.n_inputs, args.n_targets)
    for which, rows, title in (("inputs", a, "Flagged input dates (random, seed 0): RGB | B11-B8-B4, flag outlined"),
                               ("targets", b, "Flagged targets (random, seed 0): RGB | B11-B8-B4, flag outlined")):
        cs = cells(ds, rows, which)
        with open(args.out_dir / f"sample_{which}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["cell", "patch", "roi", "date", "flagged"])
            w.writeheader()
            w.writerows({"cell": k, **{n: c[n] for n in ("patch", "roi", "date", "flagged")}} for k, c in enumerate(cs))
        draw(cs, title, args.out_dir / f"grid_{which}.png")
        print("wrote", len(cs), which)


if __name__ == "__main__":
    main()
