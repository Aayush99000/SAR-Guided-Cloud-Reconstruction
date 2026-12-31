"""Build the paper's tables, numbers and figures from the per-patch result CSVs in results/.

Writes paper/tables/*.tex, paper/numbers.json and paper/figures/stratified.pdf.
Every number in the paper comes from here.

    python scripts/paper_tables.py

Our models: mean over two seeds (42, 1).  Checkpoints: seed 1 is epoch 100
for every model; seed 42 is the best-validation checkpoint for the temporal
model (epoch 60) and the single-composite model (epoch 94), whose epoch-100
files were lost; the seed-42 ablation runs are epoch 100.  Baselines are the
authors' released UnCRtainTS / U-TAE weights, scored by
scripts/eval_uncrtaints.py on exactly our test samples.  The trivial baselines
and the per-patch protocol manifest (dates, temporal gap, never-observed
fraction) come from scripts/protocol_manifest.py.

Statistics: patches within a test ROI are strongly correlated, so the unit of
resampling is the ROI.  Interval and test concern the same statistic, the
patch-weighted mean paired difference: exact two-sided sign-flip p-values that
flip the sign of whole ROIs, and 95% intervals obtained by inverting that test
(the shifts it does not reject at 5%), so an interval excludes 0 exactly when
p < 0.05.  ROI win counts include only ROIs with at least MIN_ROI_N
patches in the subset.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
OUT = ROOT / "paper"
METRICS = ["psnr", "ssim", "sam", "lpips"]
GAP_SPLIT = 60          # days: "near" vs "far" targets
MIN_ROI_N = 20          # ROI win counts: ROIs with at least this many patches in the subset
# Parameter counts in millions: floating-point tensors of each checkpoint's model
# state (our EMA weights minus the frozen LPIPS network of the loss; the released
# UnCRtainTS/U-TAE state_dict), counted on 2026-12-26.
PARAMS = {"utae": 1.263, "multitemporalL2": 0.576, "diagonal_1": 0.578, "v1": 128.05, "full": 129.44}


def _load(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    # report the skimage SSIM (Gaussian window, sigma 1.5); the in-house one
    # (column "ssim") zero-pads borders and runs ~0.002 higher on every model
    d["ssim"] = d["ssim_ref"]
    assert np.isfinite(d[METRICS].values).all(), path
    return d


def ours(exp: str, proto: str = "ours", nfe: int = 3) -> pd.DataFrame:
    return _load(R / exp / proto / "metrics" / f"test_metrics_nfe{nfe}.csv")


def base(name: str, proto: str = "ours") -> pd.DataFrame:
    return _load(R / f"uncrtaints_{name}" / proto / "test_metrics.csv")


def trivial(name: str, proto: str = "ours") -> pd.DataFrame:
    d = pd.read_csv(R / f"trivial_{name}" / proto / "test_metrics.csv")
    d["ssim"] = d["ssim_ref"]
    return d


def paste(run: str, variant: str = "D30_r0") -> pd.DataFrame:
    d = _load(R / run / "paste_test_ours.csv")
    return d[d.variant == variant].reset_index(drop=True)


def mean2(a: pd.DataFrame, b: pd.DataFrame, keys=METRICS + ["psnr_cloud"]) -> pd.DataFrame:
    assert (a.patch_id.values == b.patch_id.values).all()
    m = a.copy()
    for k in keys:
        if k in a and k in b:
            m[k] = (a[k].values + b[k].values) / 2
    return m


def tiles(d: pd.DataFrame) -> np.ndarray:
    return d.patch_id.str.split("/").str[:3].str.join("/").values


def paired_ci(diff: np.ndarray, tile: np.ndarray, grid: int = 4001) -> tuple[float, float, float]:
    """Mean paired difference and its 95% interval from inverting the ROI sign-flip test:
    the shifts d for which the test of mean(diff - d) gives p >= 0.05 (NaNs dropped)."""
    ok = np.isfinite(diff)
    diff, tile = diff[ok], tile[ok]
    ut = np.unique(tile)
    sums = np.array([diff[tile == t].sum() for t in ut])
    cnts = np.array([(tile == t).sum() for t in ut])
    signs = SIGNS[len(ut)]
    if 2 / len(signs) >= 0.05:            # too few ROIs for the test ever to reject
        return float(diff.mean()), -np.inf, np.inf

    def p(d):
        s = sums[None, :] - np.atleast_1d(d)[:, None] * cnts[None, :]       # (G, R)
        return (np.abs(s @ signs.T) >= np.abs(s.sum(1))[:, None] - 1e-9).mean(1)

    m = sums / cnts                       # outside [min, max] of the ROI means every sign agrees
    ds = np.linspace(m.min(), m.max(), grid)
    keep = np.flatnonzero(np.concatenate([p(ds[i:i + 200]) for i in range(0, grid, 200)]) >= 0.05)

    def edge(out, inside):                # bisection between a rejected and an accepted shift
        for _ in range(40):
            mid = (out + inside) / 2
            out, inside = (out, mid) if p(mid)[0] >= 0.05 else (mid, inside)
        return inside
    a, b = keep[0], keep[-1]
    lo = edge(ds[a - 1], ds[a]) if a > 0 else ds[a]
    hi = edge(ds[b + 1], ds[b]) if b < grid - 1 else ds[b]
    return float(diff.mean()), float(lo), float(hi)


class _Signs(dict):
    def __missing__(self, r):
        self[r] = np.array(list(itertools.product((1, -1), repeat=r)), dtype=float)
        return self[r]


SIGNS = _Signs()


def signflip(diff: np.ndarray, tile: np.ndarray) -> float:
    """Exact two-sided sign-flip p-value for the patch-weighted mean difference,
    flipping the sign of whole ROIs (the statistic that paired_ci() resamples)."""
    ok = np.isfinite(diff)
    diff, tile = diff[ok], tile[ok]
    ut = np.unique(tile)
    sums = np.array([diff[tile == t].sum() for t in ut])
    signs = np.array(list(itertools.product((1, -1), repeat=len(ut))))
    stat = np.abs(signs @ sums) / len(diff)
    return float((stat >= abs(sums.sum()) / len(diff) - 1e-12).mean())


def eligible(tile: np.ndarray) -> np.ndarray:
    """ROIs with at least MIN_ROI_N patches in this subset."""
    ut, n = np.unique(tile, return_counts=True)
    return ut[n >= MIN_ROI_N]


def roi_wins(a: np.ndarray, b: np.ndarray, tile: np.ndarray, lower_better=False) -> int:
    d = (b - a) if lower_better else (a - b)
    ok = np.isfinite(d)
    return int(sum(d[ok & (tile == t)].mean() > 0 for t in eligible(tile[ok])))


def fmt(v, k):
    return f"{v:.4f}" if k == "rmse" else f"{v:.3f}" if k in ("ssim", "lpips") else f"{v:.2f}"


def ci(m, lo, hi, nd=2):
    return f"${m:+.{nd}f}$ {{\\scriptsize$[{lo:+.{nd}f},\\,{hi:+.{nd}f}]$}}"


def psnr_observed(d: pd.DataFrame, f: np.ndarray) -> np.ndarray:
    """Per-patch PSNR on pixels clear in at least one input, from the full-patch and
    never-observed-pixel MSEs: MSE_obs = (MSE - f MSE_M) / (1 - f)."""
    mse = 10 ** (-d.psnr.values / 10)
    mse_m = np.where(f > 0, 10 ** (-np.nan_to_num(d.psnr_cloud.values, nan=99.0) / 10), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mse_o = np.where(f < 1, (mse - f * mse_m) / (1 - f), np.nan)
        return 10 * np.log10(1 / np.clip(mse_o, 1e-10, None))


# ---------------------------------------------------------------- data
S42 = {"v1": "ts_v1_official", "full": "ts_temporal_a08_official"}
S1 = {"v1": "ts_v1_official_s1_final", "full": "ts_temporal_a08_official_s1_final"}
D = {}
for proto in ("ours", "uncrtaints"):
    D[("v1", proto)] = mean2(ours(S42["v1"], proto), ours(S1["v1"], proto))
    D[("full", proto)] = mean2(ours(S42["full"], proto), ours(S1["full"], proto))
    for n in ("diagonal_1", "multitemporalL2", "utae"):
        D[(n, proto)] = base(n, proto)
TRIVIAL = [n for n in ("least_cloudy", "composite", "nearest_clear") if (R / f"trivial_{n}" / "ours" / "test_metrics.csv").exists()]
for n in TRIVIAL:
    D[(n, "ours")] = trivial(n)
D[("paste", "ours")] = mean2(paste("paste_a08_s42_e60"), paste("paste_a08_s1_e100"))
seeds = {("v1", p): (ours(S42["v1"], p), ours(S1["v1"], p)) for p in ("ours", "uncrtaints")}
S42f = ours(S42["full"])   # the seed-42 temporal model, reference for the test-time probes
seeds.update({("full", p): (ours(S42["full"], p), ours(S1["full"], p)) for p in ("ours", "uncrtaints")})
seeds[("paste", "ours")] = (paste("paste_a08_s42_e60"), paste("paste_a08_s1_e100"))

ref = D[("full", "ours")].patch_id.values
for key, d in D.items():
    assert (d.patch_id.values == ref).all(), key
T = tiles(D[("full", "ours")])
num: dict = {"n_patches": int(len(ref)), "n_tiles": int(len(np.unique(T)))}
# test ROIs that also appear, byte-identical, in the released train/ directory
DUP = ["africa/ROIs2017/32", "america/ROIs1158/106", "asiaEast/ROIs1868/73"]
CLEAN = ~np.isin(T, DUP)
num["n_dup"] = int((~CLEAN).sum())

# per-patch protocol manifest (scripts/protocol_manifest.py)
MAN = pd.read_csv(R / "protocol" / "test_manifest.csv")
MO = MAN[MAN.protocol == "ours"].set_index("patch_id").loc[ref]
MU = MAN[MAN.protocol == "uncrtaints"].set_index("patch_id").loc[D[("full", "uncrtaints")].patch_id.values]
GAP = MO.min_gap_days.values
NEVER = MO.never_clear_frac.values
FAR = GAP > GAP_SPLIT
# snow that the cloud mask calls clear surface (scripts/roi_diagnostics.py): >= 5% of the patch in some input
SNOW_CSV, LOC_CSV = R / "protocol" / "snow_per_patch.csv", R / "protocol" / "roi_location.csv"
SNOWDF = pd.read_csv(SNOW_CSV).set_index("patch_id").loc[ref] if SNOW_CSV.exists() else None
SNOW = (SNOWDF.max_input_clear_snow.values >= 0.05) if SNOWDF is not None else np.zeros(len(T), bool)
LAT = pd.read_csv(LOC_CSV).set_index("roi").lat.to_dict() if LOC_CSV.exists() else {}
for key in [k for k in D if k[1] == "ours"]:
    D[key]["psnr_obs"] = psnr_observed(D[key], NEVER)
    D[key]["rmse"] = 10 ** (-D[key].psnr.values / 20)      # PSNR has peak 1, so RMSE = 10^(-PSNR/20)

# ---------------------------------------------------------------- the protocol itself
tin = MU.target_in_inputs.values.astype(bool)
UU = D[("diagonal_1", "uncrtaints")]
num["protocol"] = {
    "target_in_inputs": float(tin.mean()),
    "unc_psnr_target_in_inputs": float(UU.psnr.values[tin].mean()),
    "unc_psnr_target_not_in_inputs": float(UU.psnr.values[~tin].mean()),
    "full_psnr_target_in_inputs": float(D[("full", "uncrtaints")].psnr.values[tin].mean()),
    "full_psnr_target_not_in_inputs": float(D[("full", "uncrtaints")].psnr.values[~tin].mean()),
    "far_frac": float(FAR.mean()),
    "gap_gt120_frac": float((GAP > 120).mean()),
    "gap_le15_frac": float((GAP <= 15).mean()),
    "gap_median": float(np.median(GAP)),
    "fully_observed_frac": float((NEVER == 0).mean()),
    "mean_never_clear": float(NEVER.mean()),
    "never_gt90_frac": float((NEVER > 0.9).mean()),
    "target_cov_gt1pct": float((MO.target_coverage.values > 0.01).mean()),
    "target_cov_mean": float(MO.target_coverage.values.mean()),
    "inputs_in_jan_feb": float(np.mean([all(s[5:7] in ("01", "02") for s in r.split()) for r in MO.input_dates])),
    "target_month_counts": pd.Series([s[5:7] for s in MO.target_date]).value_counts().sort_index().to_dict(),
}
try:
    lc_u = trivial("least_cloudy", "uncrtaints")
    num["protocol"]["least_cloudy_exact_copy_uprot"] = float(np.isinf(lc_u.psnr.values).mean())
except FileNotFoundError:
    pass
for n in ("diagonal_1", "utae"):
    num[f"psnr13_{n}"] = {p: float(D[(n, p)].PSNR_13.mean()) for p in ("ours", "uncrtaints")}
# finding (ii) under our protocol: UnCRtainTS on the targets that the other node type selects
C3 = R / "uncrtaints_diagonal_1" / "ours" / "test_metrics_other_node.csv"
if C3.exists():
    c3 = pd.read_csv(C3).set_index("patch_id").loc[ref]
    dc3 = c3.psnr.values - D[("diagonal_1", "ours")].psnr.values
    num["protocol"]["unc_ours_other_targets"] = {
        "psnr": float(c3.psnr.mean()), "psnr_frozen": float(D[("diagonal_1", "ours")].psnr.mean()),
        "patches_changed": float((np.abs(dc3) > 1e-6).mean()),
        "max_roi_abs_diff": float(pd.Series(dc3).groupby(T).mean().abs().max())}
    # the temporal network (two-seed mean) on the same targets, and its paired difference from UnCRtainTS there
    F3 = [R / r / "ours" / "metrics" / "test_metrics_nfe3.csv"
          for r in ("ts_temporal_a08_official_othernode", "ts_temporal_a08_official_s1_final_othernode")]
    if all(p.exists() for p in F3):
        f3 = mean2(*[_load(p).set_index("patch_id").loc[ref].reset_index() for p in F3])
        d3 = f3.psnr.values - c3.psnr.values
        num["protocol"]["full_ours_other_targets"] = {
            "psnr": float(f3.psnr.mean()), "psnr_frozen": float(D[("full", "ours")].psnr.mean()),
            "diff_unc": paired_ci(d3, T), "p_unc": signflip(d3, T),
            "rois_full_beats_unc": roi_wins(f3.psnr.values, c3.psnr.values, T)}
        # the other targets change the task mix: gaps, leak rate, and the near/far split there
        MAN3 = pd.read_csv(R / "protocol" / "test_manifest_other_node.csv")
        MO3 = MAN3[MAN3.protocol == "ours"].set_index("patch_id").loc[ref]
        MU3 = MAN3[MAN3.protocol == "uncrtaints"].set_index("patch_id").loc[UU.patch_id.values]
        FAR3 = MO3.min_gap_days.values > GAP_SPLIT
        o3 = num["protocol"]["full_ours_other_targets"]
        o3.update({"far_frac": float(FAR3.mean()), "gap_gt120_frac": float((MO3.min_gap_days.values > 120).mean()),
                   "gap_median": float(np.median(MO3.min_gap_days.values)),
                   "target_in_inputs": float(MU3.target_in_inputs.values.astype(bool).mean()),
                   "same_target": float((MO3.target_date.values == MO.target_date.values).mean())})
        for tag, m in (("near", ~FAR3), ("far", FAR3)):
            o3[f"diff_unc_{tag}"] = paired_ci(d3[m], T[m])
            o3[f"p_unc_{tag}"] = signflip(d3[m], T[m])
            o3[f"rois_{tag}"] = [roi_wins(f3.psnr.values[m], c3.psnr.values[m], T[m]), int(len(eligible(T[m])))]
            o3[f"n_{tag}"] = int(m.sum())
# the same for UnCRtainTS-L2 under the UnCRtainTS protocol (the run first committed in a8dd581)
L3 = R / "uncrtaints_multitemporalL2" / "uncrtaints" / "test_metrics_other_node.csv"
if L3.exists():
    ref_u = D[("multitemporalL2", "uncrtaints")]
    l3 = pd.read_csv(L3).set_index("patch_id").loc[ref_u.patch_id.values]
    dl3 = l3.psnr.values - ref_u.psnr.values
    num["protocol"]["l2_uprot_other_targets"] = {
        "psnr": float(l3.psnr.mean()), "psnr_frozen": float(ref_u.psnr.mean()),
        "patches_changed": float((np.abs(dl3) > 1e-6).mean()),
        "max_roi_abs_diff": float(pd.Series(dl3).groupby(tiles(ref_u)).mean().abs().max())}

# ---------------------------------------------------------------- Table 1: main comparison
rows = [r for r in [("Least cloudy input", "least_cloudy"), ("Composite $x_1$", "composite"),
                    ("Nearest clear pixel", "nearest_clear")] if r[1] in TRIVIAL] + [
        ("U-TAE~\\cite{garnot2021utae}", "utae"),
        ("UnCRtainTS-$L_2$~\\cite{ebel2023uncrtaints}", "multitemporalL2"),
        ("UnCRtainTS~\\cite{ebel2023uncrtaints}", "diagonal_1"),
        ("Composite network (ours)", "v1"),
        ("\\textbf{Temporal network (ours)}", "full")]
# parameters and what each model is given: cloud masks, target date ("--": no learning)
INFO = {"least_cloudy": ("--", "\\cmark", "\\xmark"), "composite": ("--", "\\cmark", "\\xmark"),
        "nearest_clear": ("--", "\\cmark", "\\cmark"),
        "utae": ("1.3\\,M", "\\xmark", "\\xmark"), "multitemporalL2": ("0.6\\,M", "\\xmark", "\\xmark"),
        "diagonal_1": ("0.6\\,M", "\\xmark", "\\xmark"), "v1": ("128\\,M", "\\cmark", "\\xmark"),
        "full": ("129\\,M", "\\cmark", "\\cmark")}
COLS = ["psnr", "psnr_cloud", "psnr_obs", "rmse", "ssim", "sam", "lpips"]   # table column order
hi_better = {"psnr", "ssim", "psnr_cloud", "psnr_obs"}
colval = {k: [np.nanmean(D[(r[1], "ours")][k].values) for r in rows] for k in COLS}
best = {k: (max if k in hi_better else min)(v) for k, v in colval.items()}
best_u = max(D[(r[1], "uncrtaints")]["psnr"].mean() for r in rows if (r[1], "uncrtaints") in D)
lines = []
for label, key in rows:
    d = D[(key, "ours")]
    cells = list(INFO.get(key, ("--", "--", "--")))
    for k in COLS:
        v = np.nanmean(d[k].values)
        s = fmt(v, k)
        if np.isclose(v, best[k]):
            s = f"\\textbf{{{s}}}"
        cells.append(s)
    if (key, "uncrtaints") in D:
        v = D[(key, "uncrtaints")]["psnr"].mean()
        cells.append(f"{v:.2f}")
    elif key in TRIVIAL:
        # under the UnCRtainTS protocol the target is often an input, and copying it is exact (PSNR = inf)
        pu = trivial(key, "uncrtaints").psnr.values
        num[f"exact_copy_uprot_{key}"] = float(np.isinf(pu).mean())
        cells.append("$\\infty$" if np.isinf(pu).any() else f"{pu.mean():.2f}")
    else:
        cells.append("--")
    lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    if key in (TRIVIAL[-1:] + ["diagonal_1"]):
        lines.append("\\midrule")
    num[f"main_{key}"] = {k: float(np.nanmean(d[k].values)) for k in COLS}
    if (key, "uncrtaints") in D:
        num[f"main_{key}"]["psnr_uncrtaints_protocol"] = float(D[(key, "uncrtaints")]["psnr"].mean())
    num[f"main_{key}"]["psnr_near"] = float(d.psnr.values[~FAR].mean())
    num[f"main_{key}"]["psnr_far"] = float(d.psnr.values[FAR].mean())
    num[f"main_{key}"]["psnr_clean"] = float(d.psnr.values[CLEAN].mean())
num["seed_psnr_gap"] = {k: float(abs(seeds[(k, "ours")][0].psnr.mean() - seeds[(k, "ours")][1].psnr.mean()))
                       for k in ("v1", "full")}
num["main_paste"] = {k: float(np.nanmean(D[("paste", "ours")][k].values)) for k in COLS}
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "tables" / "main.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- paired comparisons
F, U, V, P = D[("full", "ours")], D[("diagonal_1", "ours")], D[("v1", "ours")], D[("paste", "ours")]
others = {"unc": U, "utae": D[("utae", "ours")], "v1": V} | {n: D[(n, "ours")] for n in TRIVIAL}
for name, o in others.items():
    for k in COLS:
        dk = F[k].values - o[k].values
        num[f"diff_full_{name}_{k}"] = paired_ci(dk, T)
        num[f"p_full_{name}_{k}"] = signflip(dk, T)
        num[f"rois_full_beats_{name}_{k}"] = roi_wins(F[k].values, o[k].values, T, lower_better=k in ("sam", "lpips", "rmse"))
    num[f"win_full_{name}_psnr"] = float((F.psnr > o.psnr).mean())
num["win_full_unc_lpips"] = float((F.lpips < U.lpips).mean())
num["diff_full_unc_psnr_uprot"] = paired_ci(D[("full", "uncrtaints")].psnr.values - UU.psnr.values, T)
num["p_full_unc_psnr_uprot"] = signflip(D[("full", "uncrtaints")].psnr.values - UU.psnr.values, T)
# the far-target gain over UnCRtainTS for other gap thresholds than GAP_SPLIT
num["gap_split_sweep"] = {str(th): {"n": int((GAP > th).sum()),
                                    "diff": float((F.psnr.values - U.psnr.values)[GAP > th].mean()),
                                    "p": signflip((F.psnr.values - U.psnr.values)[GAP > th], T[GAP > th])}
                          for th in (30, 45, 60, 90, 120)}
num["diff_v1_unc_psnr"] = paired_ci(V.psnr.values - U.psnr.values, T)
num["diff_paste_full_psnr"] = paired_ci(P.psnr.values - F.psnr.values, T)
num["diff_paste_unc_psnr"] = paired_ci(P.psnr.values - U.psnr.values, T)
num["p_paste_unc_psnr"] = signflip(P.psnr.values - U.psnr.values, T)
# near / far targets
for name, o in [("unc", U), ("v1", V), ("utae", D[("utae", "ours")])]:
    for tag, m in (("near", ~FAR), ("far", FAR)):
        num[f"diff_full_{name}_psnr_{tag}"] = paired_ci((F.psnr.values - o.psnr.values)[m], T[m])
        num[f"diff_full_{name}_psnr_cloud_{tag}"] = paired_ci((F.psnr_cloud.values - o.psnr_cloud.values)[m], T[m])
        num[f"diff_full_{name}_psnr_obs_{tag}"] = paired_ci((F.psnr_obs.values - o.psnr_obs.values)[m], T[m])
        for k in ("psnr", "psnr_cloud", "psnr_obs"):   # the sign-flip test and ROI wins for every split
            dd = (F[k].values - o[k].values)[m]
            num[f"p_full_{name}_{k}_{tag}"] = signflip(dd, T[m])
            num[f"rois_full_beats_{name}_{k}_{tag}"] = roi_wins(F[k].values[m], o[k].values[m], T[m])
for tag, m in (("near", ~FAR), ("far", FAR)):
    num[f"diff_paste_unc_psnr_{tag}"] = paired_ci((P.psnr.values - U.psnr.values)[m], T[m])
    num[f"n_{tag}"] = int(m.sum())
    num[f"rois_{tag}"] = int(len(eligible(T[m])))
# sensitivity of the comparison with UnCRtainTS to single ROIs
dfu = F.psnr.values - U.psnr.values
loo = {t: float(dfu[T != t].mean()) for t in np.unique(T)}
num["loo_full_unc_psnr"] = loo
num["loo_full_unc_psnr_range"] = (min(loo.values()), max(loo.values()))
num["median_roi_diff_full_unc_psnr"] = float(np.median([dfu[T == t].mean() for t in np.unique(T)]))
num["diff_full_unc_psnr_clean"] = paired_ci(dfu[CLEAN], T[CLEAN])
loo_far = {t: float(dfu[FAR & (T != t)].mean()) for t in np.unique(T[FAR])}
num["loo_full_unc_psnr_far_range"] = (min(loo_far.values()), max(loo_far.values()))
num["diff_v1_unc_psnr_far"] = paired_ci((V.psnr.values - U.psnr.values)[FAR], T[FAR])
num["p_v1_unc_psnr_far"] = signflip((V.psnr.values - U.psnr.values)[FAR], T[FAR])
num["diff_full_unc_psnr_dup"] = float(dfu[~CLEAN].mean())
# snow on clear input pixels
if SNOWDF is not None:
    dfv, dvu = F.psnr.values - V.psnr.values, V.psnr.values - U.psnr.values
    sn = {"n": int(SNOW.sum()), "frac": float(SNOW.mean()),
          "per_roi": pd.Series(T[SNOW]).value_counts().to_dict(),
          "targets_snowy_gt5pct": int((SNOWDF.target_snow.values > 0.05).sum()),
          "psnr": {k: (float(d.psnr.values[SNOW].mean()), float(d.psnr.values[~SNOW].mean()))
                   for k, d in [("full", F), ("v1", V), ("unc", U), ("utae", D[("utae", "ours")])]
                   + [(n, D[(n, "ours")]) for n in TRIVIAL]}}
    for tag, m in (("snow", SNOW), ("nosnow", ~SNOW), ("nosnow_far", ~SNOW & FAR), ("nosnow_near", ~SNOW & ~FAR)):
        sn[f"full_unc_{tag}"] = paired_ci(dfu[m], T[m])
        sn[f"p_full_unc_{tag}"] = signflip(dfu[m], T[m])
        sn[f"rois_full_unc_{tag}"] = [roi_wins(F.psnr.values[m], U.psnr.values[m], T[m]), int(len(eligible(T[m])))]
    sn["full_v1_nosnow"] = paired_ci(dfv[~SNOW], T[~SNOW])
    sn["rois_full_v1_nosnow"] = roi_wins(F.psnr.values[~SNOW], V.psnr.values[~SNOW], T[~SNOW])
    sn["v1_unc_snow"] = float(dvu[SNOW].mean())
    e20 = (T == "europa/ROIs1970/20")
    sn["europa20"] = {"snow_frac": float(SNOW[e20].mean()),
                      **{k: float(d.psnr.values[e20 & SNOW].mean()) for k, d in
                         [("full", F), ("v1", V), ("unc", U)] + [(n, D[(n, "ours")]) for n in TRIVIAL]}}
    num["snow"] = sn
    # snow on the targets themselves, and NDSI snow inside the cloud mask
    TS = SNOWDF.target_snow.values > 0.05
    num["snowy_targets"] = {
        "n": int(TS.sum()), "n_with_snowy_inputs": int((TS & SNOW).sum()),
        "per_roi": pd.Series(T[TS]).value_counts().to_dict(),
        "psnr": {k: float(d.psnr.values[TS].mean()) for k, d in
                 [("full", F), ("v1", V), ("unc", U)] + [(n, D[(n, "ours")]) for n in TRIVIAL]},
        "n_input_snow_any_pixel": int((SNOWDF.max_input_snow.values >= 0.05).sum()),
    }

# ---------------------------------------------------------------- robustness of the headline comparisons
TCLOUD = MO.target_coverage.values > 0.01           # targets with more than 1% masked cloud
num["target_cloudy"] = {"n": int(TCLOUD.sum())}
for name, o in (("unc", U), ("v1", V)):
    num["target_cloudy"][f"diff_full_{name}_excl"] = paired_ci((F.psnr.values - o.psnr.values)[~TCLOUD], T[~TCLOUD])
    num["target_cloudy"][f"diff_full_{name}_far_excl"] = paired_ci((F.psnr.values - o.psnr.values)[~TCLOUD & FAR],
                                                              T[~TCLOUD & FAR])
# the two Marmara ROIs (about 90 km apart) as one cluster
MARMARA = ("asiaWest/ROIs1868/100", "europa/ROIs2017/108")
TM = np.where(np.isin(T, MARMARA), "marmara", T)
num["marmara_pooled"] = {
    "diff_full_unc_psnr_far": paired_ci(dfu[FAR], TM[FAR]), "p_full_unc_psnr_far": signflip(dfu[FAR], TM[FAR]),
    "diff_full_unc_psnr_cloud_far": paired_ci((F.psnr_cloud.values - U.psnr_cloud.values)[FAR], TM[FAR]),
    "p_full_unc_psnr_cloud_far": signflip((F.psnr_cloud.values - U.psnr_cloud.values)[FAR], TM[FAR]),
}
# the frozen targets against the sampler's documented rule (earliest of the tied least-cloudy dates)
num["protocol"]["target_is_earliest_tie"] = float((MO.target_date.values == MO.target_date_first_tied.values).mean())
num["far_per_roi"] = {t: int((FAR & (T == t)).sum()) for t in np.unique(T)}
num["near_only_rois"] = [t for t in np.unique(T) if FAR[T == t].mean() <= 0.01]
# near/far x never-observed/observed against UnCRtainTS and the single-composite network
num["grid"] = {}
for name, o in (("unc", U), ("v1", V)):
    for tag, m in (("near", ~FAR), ("far", FAR)):
        for k in ("psnr_cloud", "psnr_obs"):
            dd = (F[k].values - o[k].values)[m]
            num["grid"][f"{name}_{k}_{tag}"] = {
                "diff": paired_ci(dd, T[m]), "p": signflip(dd, T[m]),
                "rois": [roi_wins(F[k].values[m], o[k].values[m], T[m]), int(len(eligible(T[m][np.isfinite(dd)])))]}
num["grid"]["v1_unc_psnr_far"] = {"diff": paired_ci((V.psnr.values - U.psnr.values)[FAR], T[FAR]),
                                  "p": signflip((V.psnr.values - U.psnr.values)[FAR], T[FAR]),
                                  "rois": [roi_wins(V.psnr.values[FAR], U.psnr.values[FAR], T[FAR]),
                                           int(len(eligible(T[FAR])))]}

# ---------------------------------------------------------------- the nearest clear pixel against our model
if ("nearest_clear", "ours") in D:
    NCd, Fd, FO = D[("nearest_clear", "ours")], D[("full", "ours")], NEVER == 0
    num["nearest_vs_full"] = {
        "diff": paired_ci(NCd.psnr.values - Fd.psnr.values, T), "p": signflip(NCd.psnr.values - Fd.psnr.values, T),
        "rois_nearest_ahead": roi_wins(NCd.psnr.values, Fd.psnr.values, T), "rois": int(len(eligible(T))),
        "fully_observed_n": int(FO.sum()), "nearest_psnr_fully_observed": float(NCd.psnr.values[FO].mean()),
        "full_psnr_fully_observed": float(Fd.psnr.values[FO].mean())}

# ---------------------------------------------------------------- Table: paired PSNR differences by subset
def pfmt(p):
    half_up = lambda v, nd: f"{np.floor(v * 10 ** nd + 0.5 + 1e-9) / 10 ** nd:.{nd}f}"   # 0.125 -> 0.13
    return "$<$0.001" if p < 0.001 else half_up(p, 3) if p < 0.01 else half_up(p, 2)


ALL = np.ones(len(T), bool)
SUBSETS = [("All patches", "psnr", ALL), ("\\quad observed", "psnr_obs", ALL),
           ("\\quad never observed", "psnr_cloud", ALL),
           ("Fully observed", "psnr", NEVER == 0), ("$>$90\\% never obs.", "psnr", NEVER > 0.9),
           ("Near ($\\le$60\\,d)", "psnr", ~FAR), ("\\quad observed", "psnr_obs", ~FAR),
           ("\\quad never observed", "psnr_cloud", ~FAR),
           ("Far ($>$60\\,d)", "psnr", FAR), ("\\quad observed", "psnr_obs", FAR),
           ("\\quad never observed", "psnr_cloud", FAR), ("Without snow", "psnr", ~SNOW)]
lines, num["table_diffs"] = [], []
for lab, k, m in SUBSETS:
    dd, dv = (F[k].values - U[k].values)[m], (V[k].values - U[k].values)[m]
    ok = np.isfinite(dd)
    r = {"subset": lab, "metric": k, "n": int(ok.sum()), "diff": paired_ci(dd, T[m]), "p": signflip(dd, T[m]),
         "rois": [roi_wins(F[k].values[m], U[k].values[m], T[m]), int(len(eligible(T[m][ok])))],
         "v1_diff": paired_ci(dv, T[m]), "v1_p": signflip(dv, T[m])}
    num["table_diffs"].append(r)
    n = f"{r['n']:,}".replace(",", "{,}")
    lines.append(f"{lab} & {n} & {ci(*r['diff'])} & {r['rois'][0]}/{r['rois'][1]} & {pfmt(r['p'])} & "
                 f"${r['v1_diff'][0]:+.2f}$ \\\\")
(OUT / "tables" / "diffs.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- test-time probes and attention (seed 42, CPU)
PR = R / "probes_a08_s42"
if (PR / "none" / "test_metrics_nfe3.csv").exists():
    p0 = pd.read_csv(PR / "none" / "test_metrics_nfe3.csv")
    assert (p0.patch_id.values == ref).all()
    num["probe"] = {"none_psnr": float(p0.psnr.mean()), "cpu_minus_gpu": float((p0.psnr.values - S42f.psnr.values).mean())}
    for name in ("sar_mean", "no_bias", "no_null", "masked_mean"):
        f = PR / name / "test_metrics_nfe3.csv"
        if not f.exists():
            continue
        q = pd.read_csv(f)
        assert (q.patch_id.values == ref).all()
        d, dc = q.psnr.values - p0.psnr.values, q.psnr_cloud.values - p0.psnr_cloud.values
        r = {"psnr": float(q.psnr.mean()), "diff": paired_ci(d, T), "p": signflip(d, T),
             "rois_worse": roi_wins(p0.psnr.values, q.psnr.values, T), "diff_never_px": paired_ci(dc, T),
             "p_never_px": signflip(dc, T), "rois_worse_never_px": roi_wins(p0.psnr_cloud.values, q.psnr_cloud.values, T),
             "diff_sam": float((q.sam - p0.sam).mean()), "diff_ssim": float((q.ssim_ref - p0.ssim_ref).mean())}
        for tag, m in (("far", FAR), ("near", ~FAR), ("never_gt90", NEVER > 0.9), ("fully_observed", NEVER == 0)):
            r[f"diff_{tag}"] = paired_ci(d[m], T[m])
            r[f"p_{tag}"] = signflip(d[m], T[m])
        num["probe"][name] = r
AT = R / "attention_a08_s42" / "attention_stats.csv"
if AT.exists():
    at = pd.read_csv(AT)
    assert (at.patch_id.values == ref).all()
    def pxmean(v, n, m=slice(None)):
        x, w = at[v].values[m], at[n].values[m]
        ok = np.isfinite(x)
        return float((x[ok] * w[ok]).sum() / w[ok].sum())
    num["attention"] = {"res": int(at.res.iloc[0]), "null_never": pxmean("null_never", "n_never"),
                        "null_seen": pxmean("null_seen", "n_seen"), "cloudy_seen": pxmean("cloudy_seen", "n_seen"),
                        "share_nearest": pxmean("share_nearest", "n_multi"),
                        "share_leastcloudy": pxmean("share_leastcloudy", "n_multi"),
                        "share_chance": pxmean("share_chance", "n_multi"),
                        "patches_multi": int((at.n_multi > 0).sum())}
    for tag, m in (("far", FAR), ("near", ~FAR)):
        num["attention"][f"share_nearest_{tag}"] = pxmean("share_nearest", "n_multi", m)
        num["attention"][f"share_chance_{tag}"] = pxmean("share_chance", "n_multi", m)

# ---------------------------------------------------------------- per-ROI table
REG = {"europa": "Europe", "africa": "Africa", "asiaWest": "W.\\,Asia", "asiaEast": "E.\\,Asia", "america": "America"}
PLACE = {"asiaEast/ROIs1868/73": "Australia"}   # filed under asiaEast in the archive; 18.4 S, 144.4 E
lines, roi_rows = [], []
def roi_label(t):
    reg, roi, tile = t.split("/")
    return f"{PLACE.get(t, REG[reg])} {roi.replace('ROIs', '')}/{tile}"
for t in sorted(np.unique(T), key=lambda t: roi_label(t).replace("\\,", " ")):
    m = T == t
    reg, roi, tile = t.split("/")
    lab = f"{PLACE.get(t, REG[reg])} {roi.replace('ROIs', '')}/{tile}" + ("$^\\dagger$" if t in DUP else "")
    r = {"roi": t, "n": int(m.sum()), "far": float(FAR[m].mean()), "never": float(NEVER[m].mean()),
         "snow": float(SNOW[m].mean()), "lat": LAT.get(t, float("nan")),
         "unc": float(U.psnr.values[m].mean()), "v1": float(V.psnr.values[m].mean()),
         "full": float(F.psnr.values[m].mean())}
    r["diff"] = r["full"] - r["unc"]
    roi_rows.append(r)
    lat = f"{abs(r['lat']):.0f}$^\\circ${'N' if r['lat'] >= 0 else 'S'}"
    lines.append(f"{lab} & {lat} & {100 * r['far']:.0f} & {100 * r['never']:.0f} & {100 * r['snow']:.0f} & "
                 f"{r['unc']:.2f} & {r['full']:.2f} & ${r['diff']:+.2f}$ \\\\")
num["per_roi"] = roi_rows
(OUT / "tables" / "roi.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- Table: ablation ladder (seed 42)
abl = [("Composite network", "ts_v1_official", None),
       ("\\quad + mask input", "ts_mask_official_final", "prev"),
       ("\\quad + stacked dates", "ts_temporal_concat_official_final", "prev"),
       ("\\quad + attention", "ts_temporal_a08_official", "prev"),
       ("\\quad w/o target date", "ts_temporal_nodoy_official_final", "ts_temporal_a08_official")]
A = {e: ours(e) for _, e, _ in abl}
lines, prev = [], None
for label, e, against in abl:
    d = A[e]
    cells = [fmt(d[k].mean(), k) for k in ("psnr", "ssim")] + [fmt(d.psnr.values[~FAR].mean(), "psnr"),
                                                     fmt(d.psnr.values[FAR].mean(), "psnr")]
    if against is None:
        delta = "--"
    else:
        o = prev if against == "prev" else against
        m, lo, hi = paired_ci(d.psnr.values - A[o].psnr.values, T)
        delta = ci(m, lo, hi)
        num[f"abl_delta_{e}"] = (m, lo, hi)
        num[f"abl_p_{e}"] = signflip(d.psnr.values - A[o].psnr.values, T)
        num[f"abl_rois_{e}"] = roi_wins(d.psnr.values, A[o].psnr.values, T)
    lines.append(f"{label} & " + " & ".join(cells) + f" & {delta} \\\\")
    num[f"abl_{e}"] = {k: float(d[k].mean()) for k in METRICS} | {
        "psnr_near": float(d.psnr.values[~FAR].mean()), "psnr_far": float(d.psnr.values[FAR].mean())}
    if against in ("prev", None):
        prev = e
att, cat = A["ts_temporal_a08_official"].psnr.values, A["ts_temporal_concat_official_final"].psnr.values
for tag, m in (("near", ~FAR), ("far", FAR)):
    num[f"abl_attn_vs_concat_{tag}"] = paired_ci((att - cat)[m], T[m])
    num[f"abl_attn_vs_concat_{tag}_p"] = signflip((att - cat)[m], T[m])
    # the same comparison with two attention models taken at epoch 100 (no-DOY row, seed-1 network)
    for rep_name, run in (("nodoy", "ts_temporal_nodoy_official_final"), ("s1", "ts_temporal_a08_official_s1_final")):
        d100 = ours(run).psnr.values - cat
        num[f"abl_e100_{rep_name}_vs_concat_{tag}"] = paired_ci(d100[m], T[m])
        num[f"abl_e100_{rep_name}_vs_concat_{tag}_p"] = signflip(d100[m], T[m])
num["abl_attn_vs_v1"] = paired_ci(att - A["ts_v1_official"].psnr.values, T)
(OUT / "tables" / "ablation.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- checkpoint rule and loss replicate
bvd = {"full": mean2(ours("ts_temporal_a08_official"), ours("ts_temporal_a08_official_s1"), keys=["psnr"]),
       "v1": mean2(ours("ts_v1_official"), ours("ts_v1_official_s1"), keys=["psnr"])}
num["ckpt"] = {
    "full_s1_bestval_psnr": float(ours("ts_temporal_a08_official_s1").psnr.mean()),
    "v1_s1_bestval_psnr": float(ours("ts_v1_official_s1").psnr.mean()),
    "full_s1_ep100_psnr": float(seeds[("full", "ours")][1].psnr.mean()),
    "v1_s1_ep100_psnr": float(seeds[("v1", "ours")][1].psnr.mean()),
    "full_s42_psnr": float(seeds[("full", "ours")][0].psnr.mean()),
    "v1_s42_psnr": float(seeds[("v1", "ours")][0].psnr.mean()),
    "gain_s42": paired_ci(seeds[("full", "ours")][0].psnr.values - seeds[("v1", "ours")][0].psnr.values, T),
    "gain_s1": paired_ci(seeds[("full", "ours")][1].psnr.values - seeds[("v1", "ours")][1].psnr.values, T),
    "bestval_gain": paired_ci(bvd["full"].psnr.values - bvd["v1"].psnr.values, T),
    "bestval_rois": roi_wins(bvd["full"].psnr.values, bvd["v1"].psnr.values, T),
    "s1_bestval_gain": paired_ci(ours("ts_temporal_a08_official_s1").psnr.values - ours("ts_v1_official_s1").psnr.values, T),
    "s1_bestval_p": signflip(ours("ts_temporal_a08_official_s1").psnr.values - ours("ts_v1_official_s1").psnr.values, T),
    "s1_bestval_rois": roi_wins(ours("ts_temporal_a08_official_s1").psnr.values, ours("ts_v1_official_s1").psnr.values, T),
    "bestval_full_psnr": float(bvd["full"].psnr.mean()),
    "bestval_diff_full_unc": paired_ci(bvd["full"].psnr.values - U.psnr.values, T),
    "alpha05_gain": paired_ci(ours("ts_temporal_official").psnr.values - ours("ts_v1_official").psnr.values, T),
    "alpha05_psnr": float(ours("ts_temporal_official").psnr.mean()),
}
# effect of the duplicated tiles on our own first (legacy-split) runs, same configuration otherwise
for leg, off in (("ts_temporal", "ts_temporal_official"), ("ts_v1", "ts_v1_official")):
    try:
        a, b = (pd.read_csv(R / e / "ours" / "metrics" / "test_metrics_nfe3.csv") for e in (leg, off))
        assert (a.patch_id.values == b.patch_id.values).all()
        dl = a.psnr.values - b.psnr.values
        num[f"legacy_minus_official_{leg}"] = {"dup": float(dl[~CLEAN].mean()), "clean": float(dl[CLEAN].mean())}
    except (FileNotFoundError, AssertionError, ValueError, KeyError):
        pass

# ---------------------------------------------------------------- Table: sampling steps
lines = []
for nfe in (1, 3, 5, 10):
    a = ours(S42["full"], nfe=nfe)
    cells = [fmt(a[k].mean(), k) for k in METRICS]
    try:
        b = ours(S1["full"], nfe=nfe)
        cells.append(fmt(b.psnr.mean(), "psnr"))
    except FileNotFoundError:
        cells.append("--")
    lines.append(f"{nfe} & " + " & ".join(cells) + " \\\\")
    num[f"nfe{nfe}_s42"] = {k: float(a[k].mean()) for k in METRICS}
(OUT / "tables" / "steps.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- paste-back gate (validation)
vm = [pd.read_csv(R / r / "variant_means.csv") for r in ("paste_a08_s42_e60", "paste_a08_s1_e100")]
lines = []
for var, lab in [("off", "off"), ("D15_r0", "15"), ("D30_r0", "30"), ("D60_r0", "60"), ("D90_r0", "90"),
                 ("D180_r0", "180"), ("Dinf_r0", "$\\infty$")]:
    v = [m[(m.split == "val") & (m.protocol == "ours") & (m.variant == var)].iloc[0] for m in vm]
    t = [m[(m.split == "test") & (m.protocol == "ours") & (m.variant == var)] for m in vm]
    val = np.mean([x.psnr for x in v])
    frac = np.mean([x.pasted_frac for x in v])
    tst = np.mean([x.iloc[0].psnr for x in t])
    tfrac = np.mean([x.iloc[0].pasted_frac for x in t])
    lines.append(f"{lab} & {100 * frac:.0f}\\% & {val:.2f} & {100 * tfrac:.0f}\\% & {tst:.2f} \\\\")
    num[f"paste_{var}"] = {"val_psnr": float(val), "test_psnr": float(tst), "val_pasted": float(frac),
                           "test_pasted": float(tfrac)}
(OUT / "tables" / "paste.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- stratification: temporal gap, never-observed share
gbins = [(-1, 15, "$\\le$15"), (15, 30, "16--30"), (30, 60, "31--60"), (60, 120, "61--120"), (120, 10**4, "$>$120")]
gplain = ["≤15", "16–30", "31–60", "61–120", ">120"]
SER = [("unc", "UnCRtainTS", U), ("v1", "composite network", V), ("full", "temporal network", F), ("paste", "paste-back", P)]
gap_rows = []
for lo, hi, lab in gbins:
    m = (GAP > lo) & (GAP <= hi)
    r = {"bin": lab, "n": int(m.sum()), "rois": int(len(np.unique(T[m]))), "rois_eligible": int(len(eligible(T[m]))),
         "never": float(NEVER[m].mean())}
    for key, _, d in SER + [(n, "", D[(n, "ours")]) for n in TRIVIAL]:
        r[f"{key}_psnr"] = float(d.psnr.values[m].mean())
    r["diff_full_unc"] = paired_ci((F.psnr.values - U.psnr.values)[m], T[m])
    r["p_full_unc"] = signflip((F.psnr.values - U.psnr.values)[m], T[m])
    r["rois_full_beats_unc"] = roi_wins(F.psnr.values[m], U.psnr.values[m], T[m])
    gap_rows.append(r)
num["by_gap"] = gap_rows
nbins = [(-1, 0, "0"), (0, 0.1, "0--10"), (0.1, 0.5, "10--50"), (0.5, 0.9, "50--90"), (0.9, 1.01, "$>$90")]
nplain = ["0", ">0–10", "10–50", "50–90", ">90"]
never_rows = []
for lo, hi, lab in nbins:
    m = (NEVER > lo) & (NEVER <= hi)
    r = {"bin": lab, "n": int(m.sum()), "rois": int(len(np.unique(T[m]))), "rois_eligible": int(len(eligible(T[m]))),
         "far": float(FAR[m].mean())}
    for key, _, d in SER:
        r[f"{key}_psnr"] = float(d.psnr.values[m].mean())
    r["diff_full_unc"] = paired_ci((F.psnr.values - U.psnr.values)[m], T[m])
    r["diff_paste_unc"] = paired_ci((P.psnr.values - U.psnr.values)[m], T[m])
    r["diff_v1_unc"] = paired_ci((V.psnr.values - U.psnr.values)[m], T[m])
    r["p_full_unc"] = signflip((F.psnr.values - U.psnr.values)[m], T[m])
    r["rois_full_beats_unc"] = roi_wins(F.psnr.values[m], U.psnr.values[m], T[m])
    never_rows.append(r)
num["by_never"] = never_rows

# ---------------------------------------------------------------- LaTeX macros for LPIPS numbers quoted in the text
def _ci3(t):
    return f"${t[0]:+.3f}$ {{\\scriptsize$[{t[1]:+.3f},\\,{t[2]:+.3f}]$}}"


macros = {
    "lpFull": f"{num['main_full']['lpips']:.3f}", "lpUnc": f"{num['main_diagonal_1']['lpips']:.3f}",
    "lpVone": f"{num['main_v1']['lpips']:.3f}", "lpUtae": f"{num['main_utae']['lpips']:.3f}",
    "lpPaste": f"{num['main_paste']['lpips']:.3f}",
    "lpDiffUnc": _ci3(num["diff_full_unc_lpips"]), "lpDiffVone": _ci3(num["diff_full_v1_lpips"]),
    "lpWinUnc": f"{100 * num['win_full_unc_lpips']:.0f}\\%", "lpRoisUnc": str(num["rois_full_beats_unc_lpips"]),
    "lpPUnc": f"{num['p_full_unc_lpips']:.3f}",
    "lpAblMask": f"{num['abl_ts_mask_official_final']['lpips']:.3f}",
    "lpAblConcat": f"{num['abl_ts_temporal_concat_official_final']['lpips']:.3f}",
    "lpAblFull": f"{num['abl_ts_temporal_a08_official']['lpips']:.3f}",
    "lpAblNodoy": f"{num['abl_ts_temporal_nodoy_official_final']['lpips']:.3f}",
}
(OUT / "tables" / "lpips_macros.tex").write_text(
    "% generated by scripts/paper_tables.py\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
COL = {"full": "#257de0", "unc": "#f47230", "v1": "#00b894", "paste": "#f2a600"}   # validated categorical slots
INK = "#222222"
# Figure 1 (page 1): when the inputs and targets of the standard test sampling were acquired
fig, ax = plt.subplots(1, 2, figsize=(3.3, 1.35), gridspec_kw={"width_ratios": [1.25, 1]})
mon = np.arange(1, 13)
in_m = pd.Series([int(d[5:7]) for r in MO.input_dates for d in r.split()]).value_counts()
tg_m = pd.Series([int(d[5:7]) for d in MO.target_date]).value_counts()
in_pct = np.array([in_m.get(i, 0) for i in mon]) / in_m.sum() * 100
tg_pct = np.array([tg_m.get(i, 0) for i in mon]) / tg_m.sum() * 100
ax[0].bar(mon - 0.2, in_pct, 0.4, color=COL["full"], label="inputs", zorder=3)
ax[0].bar(mon + 0.2, tg_pct, 0.4, color=COL["unc"], label="targets", zorder=3)
ax[0].set_xticks(mon, list("JFMAMJJASOND"), fontsize=7)
ax[0].set_ylabel("share (%)", fontsize=7)
ax[0].tick_params(axis="y", labelsize=7)
ax[0].legend(frameon=False, fontsize=7, loc="upper right", handlelength=1)
ax[0].set_title("(a) month of acquisition", fontsize=7.5)
ax[0].grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
g = np.sort(GAP)
ax[1].plot(g, 100 * (1 - np.arange(1, len(g) + 1) / len(g)), color=INK, lw=1.4)
ax[1].axvline(GAP_SPLIT, color=COL["unc"], lw=1, ls="--")
ax[1].text(GAP_SPLIT + 8, 100 * FAR.mean() + 4, f"{100 * FAR.mean():.0f}%", fontsize=7, color=INK)
ax[1].set_xlim(0, 330)
ax[1].set_xticks([0, 60, 120, 180, 240, 300])
ax[1].set_ylim(0, 100)
ax[1].set_xlabel("days to nearest input", fontsize=7, labelpad=1)
ax[1].set_ylabel("targets farther (%)", fontsize=7)
ax[1].tick_params(labelsize=7)
ax[1].set_title("(b) target–input gap", fontsize=7.5)
fig.tight_layout(pad=0.2, w_pad=0.6)
(OUT / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "figures" / "teaser.pdf", bbox_inches="tight", pad_inches=0.01)
num["teaser"] = {"input_month_pct": dict(zip(mon.tolist(), in_pct.round(2).tolist())),
                 "target_month_pct": dict(zip(mon.tolist(), tg_pct.round(2).tolist())), "far_pct": float(100 * FAR.mean())}
plt.close(fig)

fig, ax0 = plt.subplots(figsize=(3.3, 1.4))
x = np.arange(len(gap_rows))
for (key, lab, _), mk in zip(SER[:3], ("s", "^", "o")):   # paste-back equals ours beyond 15 d; it is reported in the text
    y = [r[f"{key}_psnr"] for r in gap_rows]
    ax0.plot(x, y, "-", marker=mk, color=COL[key], lw=1.6, ms=4, label=lab, mec="white", mew=0.7, zorder=3)
ax0.set_xticks(x, [f"{g}\nn={r['n']:,}" for g, r in zip(gplain, gap_rows)], fontsize=6.5)
ax0.set_xlabel("days from the target to the nearest input date", fontsize=7)
ax0.set_ylabel("PSNR (dB)", fontsize=7)
ax0.tick_params(axis="y", labelsize=7)
ax0.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
ax0.legend(frameon=False, fontsize=6.5, loc="lower left")
fig.tight_layout(pad=0.3)
(OUT / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "figures" / "stratified.pdf", bbox_inches="tight")

# ---------------------------------------------------------------- KDD version: both checkpoint rules, land cover, far-target scope
def _cmp(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> dict:
    """Paired PSNR difference a - b on subset m: mean, interval, p, ROI wins / eligible ROIs, n."""
    return {"diff": paired_ci((a - b)[m], T[m]), "p": signflip((a - b)[m], T[m]),
            "rois": [roi_wins(a[m], b[m], T[m]), int(len(eligible(T[m])))], "n": int(m.sum())}


ALL = np.ones(len(T), bool)
SUBSETS = {"all": ALL, "near": ~FAR, "far": FAR}
# best-validation rule for both seeds (seed 42: epochs 60/94; seed 1: the best-validation checkpoints)
BV = {"full": mean2(ours(S42["full"]), ours("ts_temporal_a08_official_s1")),
      "v1": mean2(ours(S42["v1"]), ours("ts_v1_official_s1"))}
for d in BV.values():
    d["psnr_obs"] = psnr_observed(d, NEVER)
    d["rmse"] = 10 ** (-d.psnr.values / 20)
# extra rows of Table 2 in the KDD version (paper_kdd): both networks under the best-validation rule
bv_lines = []
for label, key in (("Composite network, best val.", "v1"), ("Temporal network, best val.", "full")):
    cells = list(INFO[key]) + [fmt(np.nanmean(BV[key][k].values), k) for k in COLS] + ["--"]
    bv_lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
(OUT / "tables" / "main_bestval.tex").write_text("\n".join(bv_lines) + "\n")
Fp, Vp, Up = F.psnr.values, V.psnr.values, U.psnr.values
Fb, Vb = BV["full"].psnr.values, BV["v1"].psnr.values
num["kdd"] = {"bestval": {"main_full": {k: float(np.nanmean(BV["full"][k].values)) for k in COLS},
                          "main_v1": {k: float(np.nanmean(BV["v1"][k].values)) for k in COLS}}}
for tag, m in SUBSETS.items():
    num["kdd"]["bestval"][f"full_unc_{tag}"] = _cmp(Fb, Up, m)
    num["kdd"]["bestval"][f"v1_unc_{tag}"] = _cmp(Vb, Up, m)
    num["kdd"]["bestval"][f"full_v1_{tag}"] = _cmp(Fb, Vb, m)
    num["kdd"][f"full_v1_{tag}"] = _cmp(Fp, Vp, m)            # main (mixed) rule
# who the far targets are: month, region, hemisphere
tmon = np.array([int(s[5:7]) for s in MO.target_date])
reg = np.array([t.split("/")[0] for t in T])
TURKEY = "asiaWest/ROIs1868/100"
num["kdd"]["far_scope"] = {
    "n": int(FAR.sum()), "apr_sep": int(((tmon >= 4) & (tmon <= 9))[FAR].sum()),
    "europe_turkey_frac": float(((reg == "europa") | (T == TURKEY))[FAR].mean()),
    "southern": int(sum(LAT.get(t, 0) < 0 for t in T[FAR])) if LAT else None,
    "month_counts": {int(k): int(v) for k, v in zip(*np.unique(tmon[FAR], return_counts=True))}}
# ESA WorldCover 2020 per patch (scripts/worldcover_per_patch.py)
WC_CSV = R / "protocol" / "worldcover_per_patch.csv"
if WC_CSV.exists():
    WC = pd.read_csv(WC_CSV).set_index("patch_id").loc[ref]
    dom = WC.dominant.values
    lc = {"dominant_counts": pd.Series(dom).value_counts().to_dict()}
    for cls in ("tree_cover", "cropland", "grassland", "built_up"):
        for tag, m in SUBSETS.items():
            mm = m & (dom == cls)
            lc[f"{cls}_{tag}"] = {"main": _cmp(Fp, Up, mm), "bestval": _cmp(Fb, Up, mm),
                                  "v1_unc": float((Vp - Up)[mm].mean()), "full_psnr": float(Fp[mm].mean()),
                                  "unc_psnr": float(Up[mm].mean())}
    SNOWY_ROI = "europa/ROIs1970/20"
    for name, mm in (("tree_far_excl_snowroi", FAR & (dom == "tree_cover") & (T != SNOWY_ROI)),
                     ("nontree_far", FAR & (dom != "tree_cover")),
                     ("nontree_far_excl_snowroi", FAR & (dom != "tree_cover") & (T != SNOWY_ROI))):
        lc[name] = {"main": _cmp(Fp, Up, mm), "bestval": _cmp(Fb, Up, mm)}
    tf = WC.tree_cover.values
    lc["far_by_tree_frac"] = [{"lo": lo, "hi": hi, "n": int((FAR & (tf >= lo) & (tf < hi)).sum()),
                               "diff": float((Fp - Up)[FAR & (tf >= lo) & (tf < hi)].mean()),
                               "diff_bestval": float((Fb - Up)[FAR & (tf >= lo) & (tf < hi)].mean())}
                              for lo, hi in ((0, .25), (.25, .5), (.5, .75), (.75, 1.01))]
    num["kdd"]["landcover"] = lc
# training samplers: share of training samples whose target is far from every input (scripts/train_sampler_gaps.py)
TS_CSV = R / "protocol" / "train_sampler_gaps.csv"
if TS_CSV.exists():
    tsg = pd.read_csv(TS_CSV)
    num["kdd"]["train_sampler"] = {c: {"n": int(len(x)), "median": float(x.median()), "gt30": float((x > 30).mean()),
                                       "gt60": float((x > 60).mean()), "gt120": float((x > 120).mean())}
                                   for c in ("gap_ours", "gap_uncrtaints") for x in [tsg[c].dropna()]}

(OUT / "numbers.json").write_text(json.dumps(num, indent=1))
for k, v in num.items():
    if k not in ("by_gap", "by_never", "per_roi", "loo_full_unc_psnr"):
        print(k, v)
for k in ("by_gap", "by_never", "per_roi"):
    print(k)
    for r in num[k]:
        print("  ", {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()})
