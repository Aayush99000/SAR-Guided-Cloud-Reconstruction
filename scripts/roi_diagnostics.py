"""Snow and location diagnostics for the SEN12MS-CR-TS test split (frozen dates).

Snow uses the Sen2Cor-style test NDSI = (B3 - B11) / (B3 + B11) > 0.4 with B8 > 0.11 on reflectance. It is
evaluated on the full patch of the target and of each input date. Location is the latitude and longitude of
each ROI's first patch centre, read from the GeoTIFF transform.

Outputs, all written under --out-dir:
  snow_per_patch.csv   one row per test patch (our protocol): target / input snow fractions, target brightness
  roi_location.csv     one row per test ROI: lat, lon
  strips/<patch>.png   with --render: RGB (B4,B3,B2) and SWIR (B11,B8,B4) of the inputs and the target

Run from the repo root:  PYTHONPATH=. python scripts/roi_diagnostics.py --out-dir results/protocol [--render ID ...]
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from omegaconf import OmegaConf
from rasterio.warp import transform as warp

from data.sen12mscrts_dataset import SEN12MSCRTSDataset

ROOT = Path(__file__).resolve().parents[1]
B2, B3, B4, B8, B11 = 1, 2, 3, 7, 11          # 0-based, 13-band Sentinel-2 L1C order
_DS: SEN12MSCRTSDataset | None = None


def dataset(overrides: list[str]) -> SEN12MSCRTSDataset:
    cfg = OmegaConf.load(ROOT / "configs" / "default.yaml")
    if (ROOT / "configs" / "paths.yaml").exists():
        cfg = OmegaConf.merge(cfg, OmegaConf.load(ROOT / "configs" / "paths.yaml"))
    cfg = OmegaConf.merge(cfg, OmegaConf.load(ROOT / "configs" / "sen12mscrts.yaml"),
                          OmegaConf.from_dotlist(["data.ts.exclude_target_from_inputs=true", *overrides]))
    return SEN12MSCRTSDataset.from_config(cfg, split="test")


def read(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return np.clip(src.read().astype(np.float32), 0, 1e4) / 1e4


def snow_map(x: np.ndarray) -> np.ndarray:
    ndsi = (x[B3] - x[B11]) / (x[B3] + x[B11] + 1e-6)
    return (ndsi > 0.4) & (x[B8] > 0.11)


def snow(x: np.ndarray) -> float:
    return float(snow_map(x).mean())


def clear_masks(ds: SEN12MSCRTSDataset, t_idx: int, row: int, dates: list[int]) -> np.ndarray:
    """s2cloudless clear masks (True = clear) of the given dates, (len(dates), H, W)."""
    h, w = ds._tiles[t_idx]["hw"]
    packed = ds._masks(t_idx)[row, dates]
    return ~np.unpackbits(packed, axis=-1, count=h * w).reshape(len(dates), h, w).astype(bool)


def _init(overrides: list[str]) -> None:
    global _DS
    _DS = dataset(overrides)


def _row(idx: int) -> dict:
    ds = _DS
    t_idx, row = ds._index[idx]
    tile = ds._tiles[t_idx]
    patch = int(tile["patch_ids"][row])
    target, inputs, _ = ds.selection(idx)
    tgt = read(ds._s2_path(tile, target, patch))
    ins = [read(ds._s2_path(tile, t, patch)) for t in inputs]
    clear = clear_masks(ds, t_idx, row, [target, *inputs])
    # snow that the cloud mask calls clear surface, as a fraction of the patch
    clear_snow = [float((snow_map(x) & c).mean()) for x, c in zip([tgt, *ins], clear)]
    return {
        "patch_id": ds._patch_key(idx), "roi": tile["key"],
        "target_date": tile["s2_dates"][target],
        "target_snow": round(snow(tgt), 4),
        "input_snow": " ".join(f"{snow(x):.4f}" for x in ins),
        "max_input_snow": round(max(snow(x) for x in ins), 4),
        "target_clear_snow": round(clear_snow[0], 4),
        "input_clear_snow": " ".join(f"{v:.4f}" for v in clear_snow[1:]),
        "max_input_clear_snow": round(max(clear_snow[1:]), 4),
        "target_rgb_mean": round(float(tgt[[B4, B3, B2]].mean()), 4),
    }


def location(ds: SEN12MSCRTSDataset) -> list[dict]:
    out = []
    for tile in ds._tiles:
        t, patch = 0, int(tile["patch_ids"][0])
        with rasterio.open(ds._s2_path(tile, t, patch)) as src:
            x, y = src.transform * (src.width / 2, src.height / 2)
            lon, lat = warp(src.crs, "EPSG:4326", [x], [y])
        out.append({"roi": tile["key"], "lat": round(lat[0], 3), "lon": round(lon[0], 3)})
    return out


def render(ds: SEN12MSCRTSDataset, pid: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    idx = next(i for i in range(len(ds)) if ds._patch_key(i) == pid)
    t_idx, row = ds._index[idx]
    tile = ds._tiles[t_idx]
    patch = int(tile["patch_ids"][row])
    target, inputs, _ = ds.selection(idx)
    dates = list(inputs) + [target]
    fig, ax = plt.subplots(2, len(dates), figsize=(2.2 * len(dates), 4.6))
    for c, t in enumerate(dates):
        x = read(ds._s2_path(tile, t, patch))
        ax[0, c].imshow(np.clip(x[[B4, B3, B2]].transpose(1, 2, 0) * 3.5, 0, 1))
        ax[1, c].imshow(np.clip(x[[B11, B8, B4]].transpose(1, 2, 0) * 2.5, 0, 1))
        kind = "target" if t == target else "input"
        ax[0, c].set_title(f"{kind} {tile['s2_dates'][t]}\nsnow {snow(x):.0%}", fontsize=8)
        for a in ax[:, c]:
            a.axis("off")
    ax[0, 0].text(-8, 128, "RGB", rotation=90, va="center", ha="right", fontsize=8)
    ax[1, 0].text(-8, 128, "B11-B8-B4", rotation=90, va="center", ha="right", fontsize=8)
    fig.suptitle(pid, fontsize=9)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / (pid.replace("/", "_") + ".png"), dpi=110)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "protocol")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--render", nargs="*", default=[], help="Patch ids to draw as strips")
    p.add_argument("--config", nargs="*", default=[], help="Dotlist overrides")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds = dataset(args.config)

    with open(args.out_dir / "roi_location.csv", "w", newline="") as f:
        rows = location(ds)
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for pid in args.render:
        render(ds, pid, args.out_dir / "strips")

    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.config,)) as ex:
        rows = list(ex.map(_row, range(len(ds)), chunksize=16))
    with open(args.out_dir / "snow_per_patch.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", len(rows), "patches to", args.out_dir)


if __name__ == "__main__":
    main()
