# Round 3: numbers and claims audit

Scope: every number in `paper/sec/0_abstract.tex` to `paper/sec/7_conclusion.tex`, including figure and table
captions and the statistics in brackets and parentheses. Values were checked against `paper/numbers.json`, the
generated `paper/tables/*.tex`, and the per-patch CSVs in `results/`. The `\lp…` macros in
`paper/tables/lpips_macros.tex` were not checked, as instructed. The wording of the claims around them was checked.

How it was checked:

- `scripts/paper_tables.py` was **not** run. Its loaders, `boot`, `signflip`, `eligible`, `roi_wins` and
  `psnr_observed` were copied into a scratch script. Values missing from `numbers.json` were computed read-only
  with pandas, using the same conventions:
  - 95% ROI-bootstrap intervals with 10,000 resamples and seed 0;
  - exact sign-flip tests that flip whole ROIs;
  - ROI counts over ROIs with at least 20 patches with finite values in the subset.
- Also checked:
  - ROI names and latitudes against `results/protocol/roi_location.csv`;
  - protocol facts against `results/protocol/test_manifest.csv`, `test_manifest_c3003.csv` and `snow_per_patch.csv`;
  - hyperparameters against `configs/*.yaml`, `scripts/slurm/02_train_ts.slurm` and `models/backbone/{temporal,unet}.py`.
- `paper/main.pdf` is in sync with the sources: all 178 decimal numbers in `sec/*.tex` appear in its text, apart
  from two figure widths. Table 1 in the PDF has the same two trivial-baseline rows as `tables/main.tex`.
- Rounding to the printed precision is accepted throughout.

## Errors

| # | file:line | Quoted text | Correct value | Source |
|---|---|---|---|---|
| E1 | sec/6_results.tex:119 | "already leads UnCRtainTS there by $+1.72$\dB \ci{+0.52}{+3.24}" | The lower bound is 0.5148, which rounds to **+0.51**. Correct text: \ci{+0.51}{+3.24}. | `numbers.json` `diff_v1_unc_psnr_far` = [1.7233, **0.5148**, 3.2364]; also `grid.v1_unc_psnr_far.diff` |
| E2 | sec/6_results.tex:52 | "On never-observed pixels our model is ahead by $+1.28$\dB … (8 of 13 ROIs, $p=0.11$)" | **8 of 12**. Never-observed PSNR exists only on patches with some never-observed pixels. Africa 2017/32 has 15 such patches, below the 20-patch threshold. The other comparisons on this pixel set already use the eligible count (results:125 "8 of 8", "2 of 12"). | `numbers.json` `rois_full_beats_unc_psnr_cloud` = 8 (its denominator is not stored). Recomputed with `roi_wins` on finite `psnr_cloud`: (8, 12). Per-ROI finite counts: Africa 2017/32 has 15, America 1970/132 has 22. |
| E3 | sec/6_results.tex:128 | "raises our PSNR on those pixels from 30.60 to 32.13\dB" | 30.60 → 32.13 is the **whole-patch PSNR on the 898 fully observed patches**, not the PSNR on the pasted pixels. On the 1,263 patches that receive pasted pixels, PSNR goes from **31.21 to 31.77**. Suggested: "raises our PSNR on the 898 fully observed patches from 30.60 to 32.13\dB". | `numbers.json` `by_never[0]`: `full_psnr` 30.598, `paste_psnr` 32.131, n 898. Pasted-patch means were computed from `paste_a08_*/paste_test_ours.csv` (D30_r0, `pasted_frac` > 0). |
| E4 | sec/7_conclusion.tex:5 | "our network tends to be worse than passing them through (10 of 12 ROIs)" | "10 of 12" is the count of ROIs where **UnCRtainTS** beats our model on observed pixels for targets within 60 days. Results:125 gives the same comparison as "2 of 12" from our side. Passing pixels through (paste-back, D30) beats our output on only **4 of 10** eligible ROIs among patches with pasted pixels. It also does so on 5 of 12 ROIs with gap ≤ 30 d and 5 of 7 ROIs on fully observed patches. On Europe 1970/20, pasting costs 10.5 dB. Either name UnCRtainTS and "within 60 days", or drop the ROI count. | `numbers.json` `grid.unc_psnr_obs_near.rois` = [2, 12]. Paste counts recomputed from `paste_a08_s42_e60` + `paste_a08_s1_e100` (D30_r0) against the two-seed temporal network. |
| E5 | sec/4_method.tex:9 | "adding it changed PSNR by $-0.01$\dB on the ROIs not duplicated in training" | **−0.04 dB**: `ts_tsar` 27.218 against `ts_v1` 27.259 on the 3,000 non-duplicated patches (our protocol, 3 steps, patch-weighted; ROI-weighted is also −0.041). Only never-observed PSNR gives −0.01 (−0.013). Under the UnCRtainTS protocol the change is +0.12. The conclusion ("no effect") still holds. | `results/ts_tsar/ours/metrics/test_metrics_nfe3.csv` and `results/ts_v1/ours/metrics/test_metrics_nfe3.csv`. The −0.01 in r1_remote_sensing.md / meta_review_round3.md M4 does not reproduce from the committed CSVs at any step count (1, 3, 5 or 10 steps give −0.09, −0.04, −0.03, +0.04). |
| E6 | sec/5_setup.tex:11; sec/2_related.tex:16; sec/6_results.tex:40 | "Three baselines need no learning: … and a nearest-in-time clear-pixel composite"; "we compare it with a nearest-in-time clear-pixel composite (\cref{tab:main})"; "Both trivial baselines trail every network" | Table 1 (`tables/main.tex`, and the PDF) has only **two** trivial rows. `results/trivial_nearest_clear/` does not exist and `numbers.json` has no `nearest_clear` key, so `paper_tables.py` drops the row. The comparison that related:16 cites is not in the paper, and setup:11 ("Three") contradicts results:40 ("Both"). Either run the nearest-clear baseline (`protocol_manifest.py --baselines nearest_clear`) and regenerate, or remove it from related:16 and setup:11. | `paper_tables.py` `TRIVIAL` (keeps only files that exist); `ls results/trivial_*` |

## Imprecisions

| # | file:line | Quoted text | Issue and correct value | Source |
|---|---|---|---|---|
| I1 | sec/6_results.tex:40 | "Both trivial baselines trail every network" | True for overall PSNR, never-observed PSNR, RMSE, SSIM and SAM. Not true in two Table 1 columns. On observed PSNR, the composite (27.27) beats the single-composite network (27.22). On LPIPS, least-cloudy (0.282) beats U-TAE (0.299) and UnCRtainTS-$L_2$ (0.297). Suggested: "trail every network in PSNR". | `tables/main.tex`; `numbers.json` `main_*` |
| I2 | sec/6_results.tex:51 | "SAM favours our model (… 9 of 13 ROIs, $p=0.24$), as does RMSE (0.041 against 0.050)" | The mean is right. However, our RMSE is lower on only **6 of 13** ROIs ($p=0.26$, \ci{-0.024}{+0.002}), which is the same pattern this sentence flags for SSIM. Separately, `paper_tables.py` counts RMSE wins in the wrong direction: `roi_wins(..., lower_better=k in ("sam","lpips"))` leaves out rmse. As a result, `rois_full_beats_unc_rmse` = 7 is really UnCRtainTS's count, and `rois_full_beats_v1_rmse` = 0, although ours is lower on 13/13. The paper does not quote these keys. | `numbers.json` `diff_full_unc_rmse`, `p_full_unc_rmse`; recomputed with `lower_better=True` |
| I3 | sec/7_conclusion.tex:21 | "adds 1.8\dB PSNR on every test ROI" | Reads as 1.8 dB on each ROI. The mean is +1.76, and the per-ROI gain is positive everywhere but ranges from **+0.24** (Australia 1868/73) to **+3.29** (W. Asia 1868/100). Suggested: "adds 1.8\dB PSNR on average and is ahead on every test ROI". The abstract (line 5) has the same construction but is less ambiguous. | per-ROI means of `ts_temporal_a08_official{,_s1_final}` − `ts_v1_official{,_s1_final}` |
| I4 | sec/1_intro.tex:34 | "a lead that the single-composite network largely shares" | The single-composite network's lead is 1.72 of 3.19 dB (54%). Results:119 ("Half of this lead") and conclusion:22 ("half shared") say half. Use "half" here too. | `diff_v1_unc_psnr_far`, `diff_full_unc_psnr_far` |
| I5 | sec/0_abstract.tex:5 | "attention gains 2.2\dB when an input lies within 60 days of the target and loses 1.0\dB beyond" | These are seed-42 ablation numbers (`abl_attn_vs_concat_{near,far}`), but they sit next to the two-seed 1.8 dB. Intro:32 adds "(one seed)" and the abstract does not. | `numbers.json` `abl_attn_vs_concat_near` = +2.19, `_far` = −0.98 |
| I6 | sec/3_protocol.tex:10 | "excluding these changes our headline differences by at most 0.04\dB" | The largest change is **0.033** (far targets vs UnCRtainTS: 3.224 against 3.191). The others are 0.016, 0.015 and 0.013, so at the printed precision the bound is 0.03. 0.04 is a true but loose bound. | `numbers.json` `target_cloudy.*_excl` against `diff_full_{unc,v1}_psnr{,_far}` |
| I7 | sec/3_protocol.tex:34 | "Africa 2017/32, America 1158/106 and E.\,Asia 1868/73" | The same ROI is "Australia 1868/73" in Table 2, Fig. 2 and protocol:5 ("lies in northern Queensland"). Use one label. | `tables/roi.tex`; `roi_location.csv` (−18.41, 144.37) |
| I8 | sec/3_protocol.tex:24 | "the released UnCRtainTS-$L_2$ weights score 28.16 and 28.69\dB under the two target sets (up to 4.1\dB apart on one ROI)" | 28.69 is Table 1's L2 value under the UnCRtainTS protocol on the frozen set. **28.16 and 4.1 have no source in `results/`**: only `uncrtaints_diagonal_1/ours/test_metrics_c3003.csv` exists for the other node's targets. Also, the order of the sets flips between the two sentences: for L2 it is (other, frozen), and at line 25 it is (frozen 28.42, other 27.89). The 60% (60.04%, manifest vs `_c3003` manifest) is correct. | `numbers.json` `main_multitemporalL2.psnr_uncrtaints_protocol` = 28.69; `ls results/uncrtaints_multitemporalL2/*` |
| I9 | sec/6_results.tex:110 | "313 of its 315 targets, taken on 7 January before the snowfall or mostly in April--May after the melt" | Target dates in Europe 1970/20: 53 on 7 Jan, 255 in Apr–May, **6 on 30 Jan and 1 on 23 Aug**. "Mostly" covers it, but the sentence implies that 7 Jan is the only January date. Minor. | `test_manifest.csv` (ours, europa/ROIs1970/20) |

Notes (correct, but worth a look):

- results:129 gives "$p=0.13$" for an exact $p = 0.125$. This is 0.13 with round-half-up and 0.12 with round-half-even.
- results:121 says "trails on the four where almost none are". `numbers.json` `near_only_rois` (≤ 1% far) lists three ROIs. The fourth, America 1970/132, has 1.1% far patches (3 of 270). The claim holds as worded.
- setup:34 says "peaked at epochs 10 (temporal) and 44 (single composite)". No file in the repo records this. It matches the project's training notes (best.ckpt epochs); the test scores 27.94 and 27.72 do match `ckpt.*_s1_bestval_psnr`.
- These numbers are external and cannot be checked from the repo:
  - intro:11, "two thirds" (King et al.);
  - related:10, "three cloudy dates" (CTGAN/PMAA);
  - related:13, "$32{\times}32$ max-pooled map" (UnCRtainTS code, not vendored here);
  - protocol:43, the published 27.84 / 27.05 dB, which match the published tables recorded in the project's reference notes.

## Verified (summary)

- **Abstract.**
  - Gain over the single-composite network: 1.8 [1.2, 2.3] (+1.759 [+1.222, +2.293]), on 13/13 ROIs.
  - Attention against stacking: +2.2 / −1.0.
  - Protocol facts: target is an input on 32%; ties on 85% (84.96%); all inputs in Jan–Feb (100%); a third of targets are far (34.3%); snow in inputs on 12% (448) against targets 1% (46/3716).
  - Against UnCRtainTS: +0.5 [−1.3, +2.4]; far-target leads 3.2 (ours) and 1.7 (single composite).
- **Introduction.**
  - Gains: 1.8 / 13 ROIs, 1.0 under best-validation (`ckpt.bestval_gain` 1.04), 2.2 / 1.0 (one seed).
  - Six findings matches (i)–(vi). Three scales matches method ℓ ≤ 2.
- **Protocol.**
  - ROIs and latitudes: 13 ROIs between 34°S (−34.35) and 49°N (49.12), three southern, one in Queensland. Table 2's latitude column matches `roi_location.csv` on all 13 rows. Marmara ROIs are 90.3 km apart.
  - The sampler and the frozen dates:
    - 30 dates per ROI (`target_t` 0–29); 35/5/13 split;
    - target is an input on 1,196 of 3,716, and copying the least-cloudy input is exact on all 1,196;
    - UnCRtainTS scores 37.4 / 26.2 there;
    - ties on 85% with a median of 8; frozen target is the earliest tie on 73%;
    - target changes between node types on 60%;
    - diagonal_1 scores 28.42 / 27.89 on the two target sets, up to 4.91 apart on one ROI, 0.53 overall (equal to the 0.53 gap to our model).
  - Gaps: median 15 d, 34% > 60 d, 16% > 120 d.
  - Duplicates: 716 patches; legacy runs gained 0.96–1.89 on the duplicated ROIs against 0.44–0.69 elsewhere.
  - Snow:
    - 448 patches; 46 targets, 23 overlapping; 297/448 (66%) in Europe 1970/20, where 94% of patches have snow;
    - 1,389 patches by any-pixel snow; NDSI > 0.4 with B8 > 0.11 (`roi_diagnostics.py`).
  - Target cloud: 10.3% of targets have some masked cloud, 2.0% more than 1%.
  - 13-band scores: 28.98 and 27.54.
- **Method and setup.**
  - Steps: 29.07 / 29.10 / 28.83 dB.
  - Parameters: 129.4 M total, 1.4 M temporal (129.44 − 128.05); 0.6 / 1.3 / 129 M; 224×.
  - Architecture:
    - widths and blocks, 64–512 and 1/1/1/28;
    - 7-channel date input;
    - date sinusoid periods 2 yr → 5.7 d;
    - floor 10⁻⁴ and penalty −9.2;
    - 1/2/4 heads of width 64; 4 harmonics.
  - Loss and training:
    - α 0.8, σ 3, λ 0.1, t ∈ [0.02, 1];
    - 0.1% clear threshold and 10–100% input cover;
    - lr 5e-5, wd 0.01, 1,000 warm-up steps;
    - batch 2×4 in FP32 on V100 (< 60 GB, so AMP is off);
    - EMA 0.9999, validation every 2 epochs at 5 steps.
  - Checkpoints and validation: epochs 60 and 94; 69% / 24% of pixels within 30 d (`paste_D30_r0` pasted fractions); 27.94 / 27.72; α = 0.5 gain +1.71.
- **Results: main comparison and captions.**
  - Table 1 caption: 31–32% exact copies (32.2%, 31.4%).
  - Fig. 2 caption: row 1's least-cloudy input is at −40 d; row 2 has a 25 Jun target with 100% never observed; row 3 has a clear input at +35 d and loses 4.28 dB (seed 1). Percentiles 83.5 / 92.7 / 13.5 round to 84 / 93 / 14.
  - Line 40: composite 13.1 dB on never-observed pixels.
  - Lines 43–46, against the single-composite network:
    - 27.20 → 28.96, +1.76 [+1.22, +2.29], 13/13 ROIs, p = 0.0002, 78% of patches;
    - SSIM / SAM / LPIPS ahead on 13 / 13 / 12 ROIs;
    - observed +1.58, never-observed +1.42, near +1.91, far +1.47, no-snow +1.75 (12/12);
    - per seed +1.86 / +1.66; best-validation +1.04 [+0.65, +1.46].
  - Lines 49–55, against the released models:
    - UnCRtainTS: +0.53 [−1.29, +2.40], 6/13, p = 0.61; leave-one-out −0.15 to +0.93;
    - SAM −1.9°, 9/13, p = 0.24; SSIM +0.013 (−0.006 without Europe 1970/20), 4/13; observed +0.13;
    - U-TAE: +1.51 [+0.32, +2.69], 9/13, p = 0.04; SSIM and LPIPS ahead on 13/13;
    - UnCRtainTS protocol: −0.34 [−2.20, +1.57]; where the target is an input, 33.6 vs 37.4.
- **Results: where the model wins or loses.**
  - Europe 1970/20: UnCRtainTS 18.3, U-TAE 21.1 (L2 20.4); 313/315 targets snow-free.
  - Snow patches there: 18.1 / 16.8 / 26.1 / 23.9.
  - Snowy targets: 24.1 / 22.8 / 23.0, 32 of them in E. Asia 1868/119.
  - Without snow patches: −0.10 [−1.70, +1.36], 6/12, p = 0.91.
  - Far targets:
    - +3.19 [+1.31, +4.87], 6/8, p = 0.02 (0.016); leave-one-out +2.28 to +3.57;
    - Marmara ROIs pooled: p = 0.03; without snow +2.41;
    - single-composite network +1.72 (8/8, p = 0.006); dates add +1.47.
  - Near targets: −0.85 [−2.37, +0.95], p = 0.37.
  - By ROI: leads on three European far ROIs by 2.58–7.92; trails on four near ROIs by 0.75–5.03 (34°S ×2, Mojave 34.7°N −116.8°, Queensland).
  - Gap × pixel set:
    - far never-observed +2.64 [+1.41, +3.63], 8/8, p = 0.002;
    - far observed +3.19, 5/7, p = 0.02;
    - near observed −1.70 [−3.03, −0.03], 2/12, p = 0.09;
    - near never-observed +0.27, p = 0.74.
  - Never-observed share: 898 fully observed patches, −2.88; > 90% never observed: +2.62 [+0.68, +5.48], 3/4.
  - Paste-back: +0.19 [−0.41, +0.95].
  - Ablation:
    - mask −0.08;
    - stacking +0.84 [−0.63, +2.18], n.s. (p = 0.29); SSIM falls 0.830 → 0.800 and LPIPS rises;
    - attention +1.10 [+0.20, +2.27], p = 0.04, 8/13;
    - attention vs stacking: near +2.19 [+0.98, +3.63], far −0.98 [−1.75, −0.13];
    - no DOY in $e$: −0.29 [−0.84, +0.19], n.s.
- **Conclusion.**
  - 224×; "half shared" (54%).
- **Internal consistency.** Every quantity quoted in two places agrees, except E6, I4 and I7. The pairs checked were 1.8 / 1.76, 1.0 / 1.04, 2.2 / 2.19, 1.0 / 0.98, 0.5 / 0.53, 3.2 / 3.19, 1.7 / 1.72, 32%, 85%, a third / 34%, 12% / 448, 129 / 129.4 M and 0.6 M / 224×.

## Count

About **430 numeric items** were checked across the abstract and sections 1–7, including captions. These include ROI identifiers, latitudes, ROI counts ("k of n") and word-numbers such as "half", "a third" and "six".

- About 290 are data-derived values. They were checked against `numbers.json`, the table files or the CSVs (recomputed where needed).
- About 125 are setup, hyperparameter or descriptive values. They were checked against configs and code.
- About 10 are external or have no repo source; they are listed in the notes and in I8.

Result: **6 errors** (E1–E6), **9 imprecisions** (I1–I9) and 4 notes.
