"""
SEN12MS-CR-TS dataset (Ebel et al. 2022) for the OT-ODE diffusion bridge.

On-disk layout (as extracted from the TUM archives):

    <root>/train/<region>/<ROI>/<tile>/S1/<t>/s1_<ROI>_<tile>_ImgNo_<t>_<date>_patch_<p>.tif
    <root>/train/<region>/<ROI>/<tile>/S2/<t>/s2_<ROI>_<tile>_ImgNo_<t>_<date>_patch_<p>.tif
    <root>/test/s2_<region>_test/<ROI>/<tile>/S2/<t>/...
    <root>/test/s1_<region>_test/<ROI>/<tile>/S1/<t>/...

There is no labelled cloud-free image.  Each location has ~30 dates; per-date
s2cloudless masks are precomputed by ``scripts/precompute_ts_clouds.py`` and
this loader picks one target date and ``n_input`` input dates from them.

Selection policies
------------------
target_policy
    "least_cloudy"  argsort(coverage)[0], as in UnCRtainTS ``fixed_sampler``.
    "random_clear"  random date with coverage < clear_thresh, else least cloudy
                    (UnCRtainTS ``random_sampler``).
input_policy
    "first"    first n valid dates in time order (UnCRtainTS ``fixed_sampler``).
    "nearest"  the n valid dates closest in time to the target.
    "random"   n random valid dates, returned in time order.
exclude_target_from_inputs
    UnCRtainTS's fixed sampler does NOT exclude the target, so with
    min_cov=0/max_cov=1 the target can be one of the inputs.  Set False only
    to reproduce that protocol exactly; True avoids the model seeing the answer.
include_target_sar
    Append the target date's S1 (VV, VH) after the input dates' S1, giving
    2 * (n_input + 1) SAR channels.  SAR is cloud-independent, so a radar
    acquisition at the date being reconstructed is a realistic input; the
    optical target itself is never shown.  This changes the task relative to
    UnCRtainTS (which uses SAR from the input dates only) and must be reported.
test_selection_manifest
    CSV from scripts/protocol_manifest.py with each test patch's target and
    input indices (columns protocol, patch_id, target_t, input_t).  When set,
    the test split takes its dates from this file instead of re-selecting them.
    The "least_cloudy" rule is ambiguous on most test patches (several dates
    with zero cloud), and np.argsort breaks those ties differently on
    different CPUs, so a frozen list is the only reproducible protocol.
min_input_cov / max_input_cov
    Inputs are drawn only from dates whose coverage lies in this range
    (UnCRtainTS ``min_cov`` / ``max_cov``).  If a location has fewer than
    ``n_input`` such dates, all valid dates are used instead and
    ``coverage_match`` is set False.

Bridge interface
----------------
The bridge needs a single cloudy endpoint, so ``cloudy`` is a cloud-aware
composite of the inputs: each pixel comes from the least-cloudy input in which
it is clear; pixels cloudy in every input take the input mean.  ``cloud_mask``
marks those never-clear pixels.  The full stacks are returned as well
(``cloudy_stack``, ``input_masks``) for models that consume all dates, with
the acquisition dates as ``input_dt`` (signed offset from the target, years),
``input_doy`` and ``target_doy`` (day-of-year fractions in [0, 1)).

Normalisation follows UnCRtainTS ``rescale_method='default'``:
    S1: clip [-25, 0] dB  -> [0, 1]        S2: clip [0, 10000] -> [0, 1]
"""

from __future__ import annotations

import csv
import json
import logging
import os
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from .sen12mscr_dataset import S2_RGB_NIR_BANDS

log = logging.getLogger(__name__)

# Official splits, as hard-coded in the UnCRtainTS loader ("region/ROI/tile" keys).
# The TUM train archives also contain byte-identical copies of the first three
# test tiles, so training on everything under train/ leaks 716 test patches.
OFFICIAL_TEST_TILES = (
    "africa/ROIs2017/32", "america/ROIs1158/106", "asiaEast/ROIs1868/73",
    "africa/ROIs2017/140", "america/ROIs1970/132", "asiaEast/ROIs1868/119",
    "asiaEast/ROIs1970/139", "asiaWest/ROIs1868/100", "europa/ROIs1868/142",
    "europa/ROIs1970/20", "europa/ROIs2017/103", "europa/ROIs2017/108",
    "europa/ROIs2017/63",
)
OFFICIAL_VAL_TILES = (
    "africa/ROIs2017/22", "america/ROIs1970/65", "asiaEast/ROIs2017/117",
    "asiaWest/ROIs1868/127", "europa/ROIs1868/17",
)

_SEASON_BY_MONTH = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                    6: "summer", 7: "summer", 8: "summer", 9: "fall", 10: "fall", 11: "fall"}


def _day_of_year(d: date) -> float:
    return (d.timetuple().tm_yday - 1) / 365.25


def _preprocess_s1(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=-25.0, posinf=0.0, neginf=-25.0)
    return (np.clip(arr, -25.0, 0.0) + 25.0) / 25.0


def _preprocess_s2(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0)
    return np.clip(arr, 0.0, 10000.0) / 10000.0


class SEN12MSCRTSDataset(Dataset):
    """Multi-temporal SAR-optical cloud removal on SEN12MS-CR-TS.

    Args:
        root:            Dataset root containing ``train/`` and ``test/``.
        split:           "train", "val" or "test".  "train" and "val" are
                         carved from the tiles under ``train/`` by holding out
                         whole tiles; "test" is the official test split.
        pack_dir:        Output of scripts/pack_ts.py.  Tiles packed there are
                         read from the memory-mapped arrays (bit-identical to
                         the GeoTIFFs, ~3x less I/O, no per-sample file opens);
                         other tiles fall back to the GeoTIFFs.
        split_protocol:  "official" drops the official test tiles from
                         train/val and holds out the official val tiles.
                         "legacy" (runs before Nov 2026) trains on every tile
                         under ``train/``, including the three test copies.
        mask_dir:        Output of precompute_ts_clouds.py (default
                         ``<root>/cloud_masks``).
        n_input:         Number of input dates T.
        optical_bands:   S2 band indices to return (None = all 13).
        target_policy, input_policy, exclude_target_from_inputs: see module doc.
        clear_thresh:    Coverage below which a date counts as clear.
        val_tiles:       Explicit "region/roi/tile" keys for the val split.
                         Default: OFFICIAL_VAL_TILES ("official") or the last
                         tile (sorted) of each region ("legacy").
        augment:         Random flips / 90° rotations (default: train only).
        regions:         Restrict to these regions (default: all).
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        mask_dir: Optional[str | Path] = None,
        n_input: int = 3,
        optical_bands: Optional[Sequence[int]] = S2_RGB_NIR_BANDS,
        target_policy: str = "least_cloudy",
        input_policy: str = "first",
        exclude_target_from_inputs: bool = True,
        clear_thresh: float = 1e-3,
        min_input_cov: float = 0.0,
        max_input_cov: float = 1.0,
        include_target_sar: bool = False,
        val_tiles: Optional[Sequence[str]] = None,
        augment: Optional[bool] = None,
        regions: Optional[Sequence[str]] = None,
        split_protocol: str = "official",
        pack_dir: Optional[str | Path] = None,
        test_selection_manifest: Optional[str | Path] = None,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be train/val/test, got {split!r}")
        if split_protocol not in ("official", "legacy"):
            raise ValueError(f"unknown split_protocol {split_protocol!r}")
        if target_policy not in ("least_cloudy", "random_clear"):
            raise ValueError(f"unknown target_policy {target_policy!r}")
        if input_policy not in ("first", "nearest", "random"):
            raise ValueError(f"unknown input_policy {input_policy!r}")

        self.root = Path(root)
        self.split = split
        self.mask_dir = Path(mask_dir) if mask_dir else self.root / "cloud_masks"
        self.n_input = n_input
        self.optical_bands = list(optical_bands) if optical_bands is not None else None
        self.target_policy = target_policy
        self.input_policy = input_policy
        self.exclude_target = exclude_target_from_inputs
        self.clear_thresh = clear_thresh
        self.min_input_cov = min_input_cov
        self.max_input_cov = max_input_cov
        self.include_target_sar = include_target_sar
        self.augment = (split == "train") if augment is None else augment

        src_split = "test" if split == "test" else "train"
        meta_files = sorted((self.mask_dir / src_split).glob("*_meta.npz"))
        if not meta_files:
            raise FileNotFoundError(
                f"No cloud-mask index in {self.mask_dir / src_split}. "
                "Run scripts/precompute_ts_clouds.py first."
            )

        tiles = []
        for mf in meta_files:
            region, roi, tile = mf.name[: -len("_meta.npz")].split("__")
            if regions and region not in regions:
                continue
            tiles.append((f"{region}/{roi}/{tile}", region, roi, tile, mf))

        if src_split == "train":
            if split_protocol == "official":
                tiles = [t for t in tiles if t[0] not in OFFICIAL_TEST_TILES]
            if val_tiles is None and split_protocol == "official":
                val_set = set(OFFICIAL_VAL_TILES)
                missing = val_set - {t[0] for t in tiles}
                if missing and not regions:
                    raise FileNotFoundError(f"Official val tiles missing from the index: {sorted(missing)}")
            elif val_tiles is None:
                last_by_region: Dict[str, str] = {}
                for key, region, *_ in tiles:
                    last_by_region[region] = key
                val_set = set(last_by_region.values())
            else:
                val_set = set(val_tiles)
            keep = (lambda k: k in val_set) if split == "val" else (lambda k: k not in val_set)
            tiles = [t for t in tiles if keep(t[0])]
        self.val_tiles = sorted(val_set) if src_split == "train" else []

        pack_split = None
        if pack_dir is not None and (Path(pack_dir) / "bands.json").exists():
            packed_bands = json.loads((Path(pack_dir) / "bands.json").read_text())["optical_bands"]
            if packed_bands == self.optical_bands:
                pack_split = Path(pack_dir) / src_split
            else:
                log.warning("Pack %s holds bands %s, not %s: reading GeoTIFFs", pack_dir, packed_bands, self.optical_bands)

        self._tiles: List[Dict] = []
        self._index: List[Tuple[int, int]] = []
        n_skipped = n_packed = 0
        for key, region, roi, tile, mf in tiles:
            with np.load(mf, allow_pickle=False) as z:
                meta = {k: z[k] for k in z.files}
            valid = meta["s2_ok"] & meta["s1_ok"]
            if src_split == "test":
                s2_dir = self.root / "test" / f"s2_{region}_test" / roi / tile / "S2"
                s1_dir = self.root / "test" / f"s1_{region}_test" / roi / tile / "S1"
            else:
                s2_dir = self.root / "train" / region / roi / tile / "S2"
                s1_dir = self.root / "train" / region / roi / tile / "S1"
            stem = mf.name[: -len("_meta.npz")]
            s2_pack = pack_split / f"{stem}_s2.npy" if pack_split else None
            s1_pack = pack_split / f"{stem}_s1.npy" if pack_split else None
            if s2_pack is None or not (s2_pack.exists() and s1_pack.exists()):
                s2_pack = s1_pack = None
            n_packed += s2_pack is not None
            t_idx = len(self._tiles)
            self._tiles.append(dict(
                key=key, region=region, roi=roi, tile=tile,
                s2_dir=s2_dir, s1_dir=s1_dir, s2_pack=s2_pack, s1_pack=s1_pack,
                mask_path=mf.with_name(mf.name.replace("_meta.npz", "_masks.npy")),
                patch_ids=meta["patch_ids"], coverage=meta["coverage"], valid=valid,
                s2_dates=[str(d) for d in meta["s2_dates"]],
                s1_dates=[str(d) for d in meta["s1_dates"]],
                hw=(int(meta["height"]), int(meta["width"])),
            ))
            for row in range(len(meta["patch_ids"])):
                if valid[row].sum() >= n_input + (1 if exclude_target_from_inputs else 0):
                    self._index.append((t_idx, row))
                else:
                    n_skipped += 1

        self._frozen: Optional[Dict[str, Tuple[int, List[int]]]] = None
        if test_selection_manifest and split == "test":
            self._frozen = self._load_frozen(Path(test_selection_manifest))

        self._masks_cache: Dict[int, np.ndarray] = {}
        self._pack_cache: Dict[Tuple[int, str], Tuple[int, int, Tuple[int, ...], np.dtype]] = {}
        log.info(
            "SEN12MSCRTSDataset | split=%s | %d tiles | %d locations (%d skipped: too few valid dates) "
            "| T=%d | target=%s inputs=%s exclude_target=%s input_cov=[%.2f, %.2f] target_sar=%s | packed tiles %d/%d",
            split, len(self._tiles), len(self._index), n_skipped, n_input,
            target_policy, input_policy, exclude_target_from_inputs, min_input_cov, max_input_cov,
            include_target_sar, n_packed, len(self._tiles),
        )

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def _select(self, coverage: np.ndarray, valid: np.ndarray) -> Tuple[int, List[int], bool]:
        cov = np.where(valid, coverage, np.inf)
        valid_idx = np.flatnonzero(valid)

        if self.target_policy == "random_clear":
            clear = valid_idx[cov[valid_idx] < self.clear_thresh]
            target = int(clear[torch.randint(len(clear), (1,)).item()]) if len(clear) else int(np.argmin(cov))
        else:
            target = int(np.argsort(cov)[0])

        pool = [int(i) for i in valid_idx if not (self.exclude_target and i == target)]
        in_range = [i for i in pool if self.min_input_cov <= cov[i] <= self.max_input_cov]
        inputs_in_range = len(in_range) >= self.n_input
        if inputs_in_range:
            pool = in_range

        if self.input_policy == "first":
            inputs = pool[: self.n_input]
        elif self.input_policy == "nearest":
            inputs = sorted(sorted(pool, key=lambda i: (abs(i - target), i))[: self.n_input])
        else:
            perm = torch.randperm(len(pool))[: self.n_input].tolist()
            inputs = sorted(pool[i] for i in perm)

        coverage_match = bool(cov[target] <= self.clear_thresh) and inputs_in_range
        return target, inputs, coverage_match

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------

    def _load_frozen(self, path: Path) -> Dict[str, Tuple[int, List[int]]]:
        """Read the frozen test selection for this dataset's protocol and check it covers every patch."""
        if not path.is_absolute():
            path = Path(__file__).resolve().parent.parent / path
        proto = "ours" if self.exclude_target else "uncrtaints"
        with open(path, newline="") as f:
            frozen = {r["patch_id"]: (int(r["target_t"]), [int(t) for t in r["input_t"].split()])
                      for r in csv.DictReader(f) if r["protocol"] == proto}
        missing = [k for k in map(self._patch_key, range(len(self._index))) if k not in frozen]
        if missing:
            raise ValueError(f"{len(missing)} test patches missing from {path} ({proto}), e.g. {missing[:3]}")
        log.info("Test dates frozen from %s (%s protocol, %d patches)", path, proto, len(frozen))
        return frozen

    def _patch_key(self, idx: int) -> str:
        t_idx, row = self._index[idx]
        tile = self._tiles[t_idx]
        return f"{tile['key']}/p{int(tile['patch_ids'][row])}"

    def selection(self, idx: int) -> Tuple[int, List[int], bool]:
        """(target index, input indices, coverage_match) of sample idx."""
        t_idx, row = self._index[idx]
        tile = self._tiles[t_idx]
        if self._frozen is None:
            return self._select(tile["coverage"][row], tile["valid"][row])
        target, inputs = self._frozen[self._patch_key(idx)]
        cov = tile["coverage"][row]
        in_range = all(self.min_input_cov <= cov[t] <= self.max_input_cov for t in inputs)
        return target, inputs, bool(cov[target] <= self.clear_thresh) and in_range

    def _masks(self, t_idx: int) -> np.ndarray:
        m = self._masks_cache.get(t_idx)
        if m is None:
            m = np.load(self._tiles[t_idx]["mask_path"], mmap_mode="r")
            self._masks_cache[t_idx] = m
        return m

    @staticmethod
    def _read(path: Path, bands: Optional[List[int]] = None) -> np.ndarray:
        with rasterio.open(path) as src:
            return src.read([b + 1 for b in bands]) if bands is not None else src.read()

    def _s2_path(self, tile: Dict, t: int, patch: int) -> Path:
        name = f"s2_{tile['roi']}_{tile['tile']}_ImgNo_{t}_{tile['s2_dates'][t]}_patch_{patch}.tif"
        return tile["s2_dir"] / str(t) / name

    def _s1_path(self, tile: Dict, t: int, patch: int) -> Path:
        name = f"s1_{tile['roi']}_{tile['tile']}_ImgNo_{t}_{tile['s1_dates'][t]}_patch_{patch}.tif"
        return tile["s1_dir"] / str(t) / name

    def _pack_read(self, t_idx: int, modality: str, t: int, row: int) -> np.ndarray:
        """One (C, H, W) slice of a packed tile, read with a single pread.

        A memory map faults the slice in page by page, which on the NFS
        /scratch turns one 0.5 MB read into many small ones.
        """
        entry = self._pack_cache.get((t_idx, modality))
        if entry is None:
            path = self._tiles[t_idx][f"{modality}_pack"]
            m = np.load(path, mmap_mode="r")
            entry = (os.open(path, os.O_RDONLY), m.offset, m.shape, m.dtype)
            del m
            self._pack_cache[(t_idx, modality)] = entry
        fd, offset, shape, dtype = entry
        nbytes = int(np.prod(shape[2:])) * dtype.itemsize
        buf = os.pread(fd, nbytes, offset + (row * shape[1] + t) * nbytes)
        return np.frombuffer(buf, dtype=dtype).reshape(shape[2:])

    def _optical(self, t_idx: int, t: int, row: int) -> np.ndarray:
        tile = self._tiles[t_idx]
        if tile["s2_pack"] is not None:
            raw = self._pack_read(t_idx, "s2", t, row)
        else:
            raw = self._read(self._s2_path(tile, t, int(tile["patch_ids"][row])), self.optical_bands)
        return _preprocess_s2(raw)

    def _radar(self, t_idx: int, t: int, row: int) -> np.ndarray:
        tile = self._tiles[t_idx]
        if tile["s1_pack"] is not None:
            raw = self._pack_read(t_idx, "s1", t, row)
        else:
            raw = self._read(self._s1_path(tile, t, int(tile["patch_ids"][row])))
        return _preprocess_s1(raw)

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict:
        t_idx, row = self._index[idx]
        tile = self._tiles[t_idx]
        patch = int(tile["patch_ids"][row])
        coverage = tile["coverage"][row]
        target, inputs, coverage_match = self.selection(idx)
        h, w = tile["hw"]

        clean = self._optical(t_idx, target, row)
        cloudy_stack = np.stack([self._optical(t_idx, t, row) for t in inputs])
        sar_dates = list(inputs) + ([target] if self.include_target_sar else [])
        sar = np.concatenate([self._radar(t_idx, t, row) for t in sar_dates])

        packed = self._masks(t_idx)[row, inputs]                              # (T, H*W/8)
        in_masks = np.unpackbits(packed, axis=-1, count=h * w).reshape(len(inputs), h, w).astype(bool)

        # Cloud-aware composite: least-cloudy clear input first.
        order = np.argsort([coverage[t] for t in inputs], kind="stable")
        composite = cloudy_stack.mean(axis=0)
        filled = np.zeros((h, w), dtype=bool)
        for k in order:
            take = ~in_masks[k] & ~filled
            composite[:, take] = cloudy_stack[k][:, take]
            filled |= take
        cloud_mask = (~filled)[None].astype(np.float32)

        tensors = {
            "sar": sar.astype(np.float32),
            "cloudy": composite.astype(np.float32),
            "cloudy_stack": cloudy_stack.astype(np.float32),
            "clean": clean.astype(np.float32),
            "cloud_mask": cloud_mask,
            "input_masks": in_masks[:, None].astype(np.float32),
        }
        if self.augment:
            k = int(torch.randint(4, (1,)))
            flip = bool(torch.randint(2, (1,)))
            for name, a in tensors.items():
                a = np.rot90(a, k, axes=(-2, -1))
                tensors[name] = np.flip(a, axis=-1) if flip else a
        out = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in tensors.items()}

        # Acquisition dates for multi-temporal models: signed offset of each
        # input from the target (years) and day-of-year fractions
        target_date = tile["s2_dates"][target]
        t_day = date.fromisoformat(target_date)
        in_days = [date.fromisoformat(tile["s2_dates"][t]) for t in inputs]
        out["input_dt"] = torch.tensor([(d - t_day).days / 365.25 for d in in_days], dtype=torch.float32)
        out["input_doy"] = torch.tensor([_day_of_year(d) for d in in_days], dtype=torch.float32)
        out["target_doy"] = torch.tensor(_day_of_year(t_day), dtype=torch.float32)

        out["metadata"] = {
            "patch_id": f"{tile['key']}/p{patch}",
            "cloud_coverage": float(np.mean([coverage[t] for t in inputs])),
            "composite_coverage": float(cloud_mask.mean()),
            "target_coverage": float(coverage[target]),
            "coverage_match": coverage_match,
            "target_t": target,
            "input_t": list(inputs),
            "target_date": target_date,
            "input_dates": [tile["s2_dates"][t] for t in inputs],
            "sar_dates": [tile["s1_dates"][t] for t in sar_dates],
            "season": _SEASON_BY_MONTH[t_day.month],
            "region": tile["region"],
            "roi": tile["roi"],
            "tile": tile["tile"],
            "height": h,
            "width": w,
        }
        return out

    # ------------------------------------------------------------------
    # Config factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, cfg, split: str = "train") -> "SEN12MSCRTSDataset":
        ts = cfg.data.get("ts", {})
        phase = "train" if split == "train" else "eval"
        return cls(
            root=cfg.paths.data_root,
            split=split,
            mask_dir=cfg.paths.get("ts_mask_dir", None),
            n_input=int(ts.get("n_input", 3)),
            optical_bands=list(cfg.data.optical_bands) if cfg.data.get("optical_bands") is not None else None,
            target_policy=ts.get(f"{phase}_target_policy", "least_cloudy"),
            input_policy=ts.get(f"{phase}_input_policy", "first"),
            exclude_target_from_inputs=bool(ts.get("exclude_target_from_inputs", True)),
            clear_thresh=float(ts.get("clear_thresh", 1e-3)),
            min_input_cov=float(ts.get(f"{phase}_min_input_cov", 0.0)),
            max_input_cov=float(ts.get(f"{phase}_max_input_cov", 1.0)),
            include_target_sar=bool(ts.get("include_target_sar", False)),
            val_tiles=list(ts.val_tiles) if ts.get("val_tiles") else None,
            augment=bool(cfg.data.get("augmentation", True)) and split == "train",
            regions=list(ts.regions) if ts.get("regions") else None,
            split_protocol=ts.get("split_protocol", "official"),
            pack_dir=cfg.paths.get("ts_pack_dir", None),
            test_selection_manifest=ts.get("test_selection_manifest") if split == "test" else None,
        )
