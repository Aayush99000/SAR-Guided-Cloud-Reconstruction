"""Build the paper's tables and numbers from the per-patch result CSVs in results/.

Writes paper/tables/*.tex, paper/numbers.json and paper/figures/stratified.pdf.
Every number in the paper comes from here.

    python scripts/paper_tables.py

Our models: mean over two seeds (42, 1).  Seed 42 is the best-validation
checkpoint (its epoch-100 file was lost), seed 1 is epoch 100.  Baselines are
the authors' pretrained UnCRtainTS / U-TAE models, scored by
scripts/eval_uncrtaints.py on exactly our test samples.  Confidence intervals
are 95% percentile intervals of a bootstrap over the 13 test tiles
(region/ROI/tile), because patches within a tile are strongly correlated.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
OUT = ROOT / "paper"
METRICS = ["psnr", "ssim", "lpips", "sam"]
N_BOOT = 10000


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


def paste(run: str, variant: str = "D30_r0") -> pd.DataFrame:
    d = _load(R / run / "paste_test_ours.csv")
    return d[d.variant == variant].reset_index(drop=True)


def mean2(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    assert (a.patch_id.values == b.patch_id.values).all()
    m = a.copy()
    for k in METRICS:
        m[k] = (a[k].values + b[k].values) / 2
    return m


def tiles(d: pd.DataFrame) -> np.ndarray:
    return d.patch_id.str.split("/").str[:3].str.join("/").values


def boot(diff: np.ndarray, tile: np.ndarray) -> tuple[float, float, float]:
    """Mean paired difference and its 95% tile-bootstrap interval."""
    ut = np.unique(tile)
    sums = np.array([diff[tile == t].sum() for t in ut])
    cnts = np.array([(tile == t).sum() for t in ut])
    # same resampled ROI sets for every comparison, independent of call order
    idx = np.random.default_rng(0).integers(0, len(ut), size=(N_BOOT, len(ut)))
    bs = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fmt(v, k):
    return f"{v:.3f}" if k in ("ssim", "lpips") else f"{v:.2f}"


# ---------------------------------------------------------------- data
S42 = {"v1": "ts_v1_official", "full": "ts_temporal_a08_official"}
S1 = {"v1": "ts_v1_official_s1_final", "full": "ts_temporal_a08_official_s1_final"}
D = {}
for proto in ("ours", "uncrtaints"):
    D[("v1", proto)] = mean2(ours(S42["v1"], proto), ours(S1["v1"], proto))
    D[("full", proto)] = mean2(ours(S42["full"], proto), ours(S1["full"], proto))
    for n in ("diagonal_1", "multitemporalL2", "utae"):
        D[(n, proto)] = base(n, proto)
D[("paste", "ours")] = mean2(paste("paste_a08_s42_e60"), paste("paste_a08_s1_e100"))
seeds = {("v1", p): (ours(S42["v1"], p), ours(S1["v1"], p)) for p in ("ours", "uncrtaints")}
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
num["n_clean"] = int(CLEAN.sum())

# ---------------------------------------------------------------- Table 1: main comparison
rows = [("U-TAE~\\cite{garnot2021utae}", "utae", "pretrained"),
        ("UnCRtainTS, $L_2$~\\cite{ebel2023uncrtaints}", "multitemporalL2", "pretrained"),
        ("UnCRtainTS~\\cite{ebel2023uncrtaints}", "diagonal_1", "pretrained"),
        ("Bridge, single composite", "v1", "2 seeds"),
        ("\\textbf{Ours} (temporal bridge)", "full", "2 seeds"),
        ("\\textbf{Ours} + date-gated paste-back", "paste", "2 seeds")]
best = {k: (max if k in ("psnr", "ssim") else min)(D[(r[1], "ours")][k].mean() for r in rows) for k in METRICS}
best_c = max(D[(r[1], "ours")].psnr.values[CLEAN].mean() for r in rows)
best_u = max(D[(r[1], "uncrtaints")]["psnr"].mean() for r in rows if (r[1], "uncrtaints") in D)
lines = []
for label, key, _ in rows:
    d = D[(key, "ours")]
    cells = []
    for k in METRICS:
        v = d[k].mean()
        s = fmt(v, k)
        if key in ("v1", "full", "paste"):
            a, b = (x[k].mean() for x in seeds[(key, "ours")])
            s += f"\\,{{\\scriptsize$\\pm${abs(a - b) / 2:.{3 if k in ('ssim', 'lpips') else 2}f}}}"
        if np.isclose(v, best[k]):
            s = f"\\textbf{{{s}}}"
        cells.append(s)
    vc = d.psnr.values[CLEAN].mean()
    cells.append(f"\\textbf{{{vc:.2f}}}" if np.isclose(vc, best_c) else f"{vc:.2f}")
    if (key, "uncrtaints") in D:
        v = D[(key, "uncrtaints")]["psnr"].mean()
        u = fmt(v, "psnr")
        if np.isclose(v, best_u):
            u = f"\\textbf{{{u}}}"
    else:
        u = "--"
    lines.append(f"{label} & " + " & ".join(cells) + f" & {u} \\\\")
    if key == "diagonal_1":
        lines.append("\\midrule")
    num[f"main_{key}"] = {k: float(d[k].mean()) for k in METRICS}
    if (key, "uncrtaints") in D:
        num[f"main_{key}"]["psnr_uncrtaints_protocol"] = float(D[(key, "uncrtaints")]["psnr"].mean())
    num[f"main_{key}"]["psnr_clean"] = float(d.psnr.values[CLEAN].mean())
    num[f"main_{key}"]["lpips_clean"] = float(d.lpips.values[CLEAN].mean())
    num[f"main_{key}"]["psnr_dup"] = float(d.psnr.values[~CLEAN].mean())
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "tables" / "main.tex").write_text("\n".join(lines) + "\n")

# paired comparisons
F, U = D[("full", "ours")], D[("diagonal_1", "ours")]
for name, other in [("unc", U), ("utae", D[("utae", "ours")]), ("v1", D[("v1", "ours")])]:
    for k in METRICS:
        num[f"diff_full_{name}_{k}"] = boot(F[k].values - other[k].values, T)
num["diff_full_unc_psnr_uprot"] = boot(D[("full", "uncrtaints")].psnr.values - D[("diagonal_1", "uncrtaints")].psnr.values, T)
num["diff_paste_unc_psnr"] = boot(D[("paste", "ours")].psnr.values - U.psnr.values, T)
num["diff_paste_full_psnr"] = boot(D[("paste", "ours")].psnr.values - F.psnr.values, T)
for k in METRICS:
    num[f"clean_diff_full_unc_{k}"] = boot((F[k].values - U[k].values)[CLEAN], T[CLEAN])
    num[f"dup_diff_full_unc_{k}"] = float((F[k].values - U[k].values)[~CLEAN].mean())
num["clean_diff_full_utae_psnr"] = boot((F.psnr.values - D[("utae", "ours")].psnr.values)[CLEAN], T[CLEAN])
num["clean_diff_paste_unc_psnr"] = boot((D[("paste", "ours")].psnr.values - U.psnr.values)[CLEAN], T[CLEAN])
num["clean_diff_full_unc_psnr_uprot"] = boot((D[("full", "uncrtaints")].psnr.values - D[("diagonal_1", "uncrtaints")].psnr.values)[CLEAN], T[CLEAN])
num["clean_win_full_unc_psnr"] = float((F.psnr > U.psnr)[CLEAN].mean())
num["clean_win_full_unc_lpips"] = float((F.lpips < U.lpips)[CLEAN].mean())
num["clean_tiles_full_beats_unc_psnr"] = int(sum(F.psnr[T == t].mean() > U.psnr[T == t].mean() for t in np.unique(T[CLEAN])))
num["win_full_unc_lpips"] = float((F.lpips < U.lpips).mean())
num["win_full_unc_psnr"] = float((F.psnr > U.psnr).mean())
num["win_full_v1_psnr"] = float((F.psnr > D[("v1", "ours")].psnr).mean())
num["win_full_unc_lpips_per_seed"] = [float((s.lpips < U.lpips).mean()) for s in seeds[("full", "ours")]]
num["tiles_full_beats_unc_psnr"] = int(sum(F.psnr[T == t].mean() > U.psnr[T == t].mean() for t in np.unique(T)))
num["tiles_full_beats_unc_lpips"] = int(sum(F.lpips[T == t].mean() < U.lpips[T == t].mean() for t in np.unique(T)))
num["tiles_full_beats_v1_psnr"] = int(sum(F.psnr[T == t].mean() > D[("v1", "ours")].psnr[T == t].mean() for t in np.unique(T)))

# ---------------------------------------------------------------- Table 2: ablation ladder (seed 42)
abl = [("Single composite (v1)", "ts_v1_official"),
       ("+ cloud-mask input", "ts_mask_official_final"),
       ("All dates, stacked as channels", "ts_temporal_concat_official_final"),
       ("All dates, per-pixel attention", "ts_temporal_nodoy_official_final"),
       ("+ target day of year (full)", "ts_temporal_a08_official")]
A = {e: ours(e) for _, e in abl}
AU = {e: ours(e, "uncrtaints") for _, e in abl}
lines, prev = [], None
for label, e in abl:
    d = A[e]
    cells = [fmt(d[k].mean(), k) for k in METRICS] + [fmt(AU[e].psnr.mean(), "psnr")]
    if prev is None:
        delta = "--"
    else:
        m, lo, hi = boot(d.psnr.values - A[prev].psnr.values, T)
        delta = f"${m:+.2f}$ {{\\scriptsize$[{lo:+.2f},\\,{hi:+.2f}]$}}"
        num[f"abl_delta_{e}"] = (m, lo, hi)
    lines.append(f"{label} & " + " & ".join(cells) + f" & {delta} \\\\")
    num[f"abl_{e}"] = {k: float(d[k].mean()) for k in METRICS} | {"psnr_uncrtaints_protocol": float(AU[e].psnr.mean())}
    prev = e
num["abl_attn_vs_v1"] = boot(A["ts_temporal_nodoy_official_final"].psnr.values - A["ts_v1_official"].psnr.values, T)
num["abl_concat_vs_v1"] = boot(A["ts_temporal_concat_official_final"].psnr.values - A["ts_v1_official"].psnr.values, T)
num["abl_attn_vs_concat"] = boot(A["ts_temporal_nodoy_official_final"].psnr.values - A["ts_temporal_concat_official_final"].psnr.values, T)
(OUT / "tables" / "ablation.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- Table 3: sampling steps
lines = []
for nfe in (1, 3, 5, 10):
    a = ours(S42["full"], nfe=nfe)
    cells = [fmt(a[k].mean(), k) for k in ("psnr", "ssim", "lpips", "sam")]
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

# ---------------------------------------------------------------- stratified by cloud cover
bins = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001]
labels = ["$\\le$10", "10--30", "30--50", "50--70", "70--90", "$>$90"]
cov = F.cloud_coverage.values
strat = []
for i, lab in enumerate(labels):
    m = (cov >= bins[i]) & (cov < bins[i + 1])
    row = {"bin": lab, "n": int(m.sum())}
    for key, d in [("full", F), ("paste", D[("paste", "ours")]), ("unc", U), ("v1", D[("v1", "ours")])]:
        row[f"{key}_psnr"] = float(d.psnr.values[m].mean())
        row[f"{key}_lpips"] = float(d.lpips.values[m].mean())
    strat.append(row)
num["stratified"] = strat
lines = [f"{r['bin']} & {r['n']} & {r['unc_psnr']:.2f} & {r['full_psnr']:.2f} & {r['paste_psnr']:.2f} & "
         f"{r['unc_lpips']:.3f} & {r['full_lpips']:.3f} \\\\" for r in strat]
(OUT / "tables" / "stratified.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- region / season
reg = F.patch_id.str.split("/").str[0].values
names = {"europa": "Europe", "africa": "Africa", "asiaWest": "W. Asia", "asiaEast": "E. Asia", "america": "Americas"}
num["region"] = {names[r]: {"n": int((reg == r).sum()), "full_lpips": float(F.lpips[reg == r].mean()),
                            "unc_lpips": float(U.lpips[reg == r].mean()), "full_psnr": float(F.psnr[reg == r].mean()),
                            "unc_psnr": float(U.psnr[reg == r].mean())} for r in names}
num["season"] = {s: {"n": int((F.season == s).sum()), "full_psnr": float(F.psnr[F.season == s].mean()),
                     "v1_psnr": float(D[("v1", "ours")].psnr[F.season == s].mean()),
                     "unc_psnr": float(U.psnr[F.season == s].mean())} for s in ("winter", "spring", "summer", "fall")}

# ---------------------------------------------------------------- figure: stratified + region
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
TEAL, ORANGE, GREY = "#0E7C86", "#D9822B", "#8A9AA9"
fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.0), gridspec_kw={"width_ratios": [1.25, 1]})
x = np.arange(len(strat))
g1 = [r["full_psnr"] - r["unc_psnr"] for r in strat]
g2 = [r["paste_psnr"] - r["unc_psnr"] for r in strat]
ax[0].bar(x - 0.19, g1, 0.36, color=TEAL, label="ours")
ax[0].bar(x + 0.19, g2, 0.36, color=ORANGE, label="ours + paste-back")
ax[0].axhline(0, color="k", lw=0.8)
plain = ["≤10", "10–30", "30–50", "50–70", "70–90", ">90"]
ax[0].set_xticks(x, [f"{lab}%\nn={r['n']}" for lab, r in zip(plain, strat)], fontsize=6.5)
for xi, (a_, b_) in enumerate(zip(g1, g2)):
    for off, v in ((-0.19, a_), (0.19, b_)):
        ax[0].text(xi + off, v + (0.08 if v >= 0 else -0.08), f"{v:+.1f}", ha="center",
                   va="bottom" if v >= 0 else "top", fontsize=5.5, color="#333333")
ax[0].set_ylim(min(g1 + g2) - 0.6, max(g1 + g2) + 0.6)
ax[0].set_ylabel("PSNR gain over\nUnCRtainTS (dB)")
ax[0].set_xlabel("mean cloud cover of the 3 input dates")
ax[0].legend(frameon=False, loc="lower right", fontsize=6.5)
ax[0].set_title("(a) PSNR difference by cloud cover", fontsize=8)
rk = ["Europe", "Africa", "W. Asia", "E. Asia", "Americas"]
xr = np.arange(len(rk))
ax[1].bar(xr - 0.19, [num["region"][r]["unc_lpips"] for r in rk], 0.36, color=GREY, label="UnCRtainTS")
ax[1].bar(xr + 0.19, [num["region"][r]["full_lpips"] for r in rk], 0.36, color=TEAL, label="ours")
ax[1].set_xticks(xr, [f"{r}\nn={num['region'][r]['n']}" for r in rk], fontsize=6.5)
ax[1].set_ylabel("LPIPS (lower is better)")
ax[1].legend(frameon=False, fontsize=6.5)
ax[1].set_title("(b) Perceptual error by region", fontsize=8)
fig.tight_layout(pad=0.3)
(OUT / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "figures" / "stratified.pdf", bbox_inches="tight")

(OUT / "numbers.json").write_text(json.dumps(num, indent=1))
for k, v in num.items():
    if k not in ("stratified", "region", "season"):
        print(k, v)
print("stratified", json.dumps(strat, indent=None))
print("region", json.dumps(num["region"]))
print("season", json.dumps(num["season"]))
