# Round 2: numbers and claims audit

Scope: every numeric and data-summarising claim in `paper/sec/*.tex`, table captions, `paper/tables/*.tex`,
`paper/numbers.json` and the per-patch CSVs under `results/`. LPIPS values and `\lp…` macros, the missing
trivial-baseline rows and the `\TODO` markers are pending and were not audited.

How it was checked:

- `scripts/paper_tables.py` was re-run from a copy that writes to a scratch directory. Its `tables/*.tex` and
  `numbers.json` match the committed `paper/` files exactly, so the generated files are current.
- Extra statistics were computed directly from the result CSVs and from `results/protocol/test_manifest.csv`:
  per-seed and best-validation ROI win counts, per-ROI SSIM and SAM, U-TAE and L2 scores on europa/20,
  tie counts, gap statistics under both protocols, and the qualitative-figure percentiles.
- A scratch copy of `paper/` was built with tectonic. It builds cleanly, with no undefined references or citations.

## Findings

Severity: **error** means the text is wrong. **imprecise** means it is defensible but misleading, inconsistent or rounded wrongly. **note** means it is ok but worth a look.

| # | Location | Quoted text | Correct value and source | Severity |
|---|---|---|---|---|
| 1 | sec/0_abstract.tex:5 | "adds 1.8\dB PSNR (95\% interval 1.2 to 2.3) … on all 13 test regions, under every checkpoint rule we tried" | The 13/13 count and the +1.76 [+1.22, +2.29] hold only for the reported two-seed mean, which mixes s42 best-val and s1 epoch 100. Under the best-validation rule for both seeds the gain is **+1.04 [+0.65, +1.46]** (`numbers.json` `ckpt.bestval_gain`), ahead on **12 of 13** ROIs: asiaEast/ROIs1868/73 is −0.50 dB (computed from `ts_{temporal_a08,v1}_official{,_s1}` CSVs). The gain is positive under every rule, but it is neither 1.8 dB nor on all 13 ROIs under every rule. | error |
| 2 | sec/1_intro.tex:26 | "+1.76\dB … on all 13 test regions, for both seeds and either checkpoint rule" | Seed 42 alone: 13/13. Seed 1 epoch 100 alone: **12/13**, with asiaEast/ROIs1868/73 at −0.01 dB (`ts_temporal_a08_official_s1_final` − `ts_v1_official_s1_final`). Best-val for both seeds: **12/13** (asiaEast/73 at −0.50). Seed-1 best-val alone: 8/13 (+0.22 dB). "All 13" holds only for the two-seed mean (results:42 is correct). | error |
| 3 | sec/3_protocol.tex:19 | "UnCRtainTS scores 37.4\dB on these patches and 26.3\dB on the rest" | `protocol.unc_psnr_target_not_in_inputs` = 26.248, which is **26.2 dB**. "26.3" comes from rounding twice (26.248 → 26.25 → 26.3). The 37.4 is correct (37.43). | error |
| 4 | sec/6_results.tex:18 (Table 1 caption) | "they read 13 bands, are not told the target date, and were not trained with a perceptual loss, while our networks are" | The **single-composite network is not told the target date**: in `configs/default.yaml` it has `date_conditioning: false` and `temporal_mode: none`, and `configs/sen12mscrts.yaml` does not override them. Only the temporal network gets the target DOY and offsets. Both get LPIPS. Suggested: "…while our temporal network is told the target date and both our networks use LPIPS". | error |
| 5 | sec/0_abstract.tex:6 | "breaks ties … differently on different CPUs (85\% of patches are affected)" | 85% (84.96%, manifest `n_tied_least_cloudy ≥ 2`) is the share of patches with **tied candidates**. The share whose target actually **changed** between node types is 60% (sec/3_protocol.tex:24). "Affected" mixes up the two. | imprecise |
| 6 | sec/6_results.tex:49 | "SSIM ($+0.013$) and SAM ($-1.9^\circ$) favour our model, but not significantly" | SSIM: ours is ahead on only **4 of 13 ROIs** (`rois_full_beats_unc_ssim` = 4, p = 0.86). The median per-ROI difference is **−0.012**. Without europa/20 (+0.219) the mean is **−0.006**. So SSIM favours UnCRtainTS on most ROIs, and the positive mean is entirely europa/20. SAM: 9/13, p = 0.30, median per-ROI −0.02°, so "favours, not significantly" is fair for SAM. | imprecise |
| 7 | sec/1_intro.tex:28 | "it is better for targets in another season and on never-observed pixels" | Never-observed: +1.28 [+0.02, +2.52], but the paper's own sign-flip test gives **p = 0.33**, with 8/13 ROIs (`p_full_unc_psnr_cloud`). Only the bootstrap barely excludes 0, so "better" overstates it. Results:50 words this neutrally ("ahead by"). The far-target part is fine: +3.19 [+1.31, +4.87]. | imprecise |
| 8 | sec/6_results.tex:83 | "UnCRtainTS is ahead by 0.85\dB \ci{-2.37}{+0.95}" | (a) The interval is for ours − UnCRtainTS. Stated as a UnCRtainTS lead it would be [−0.95, +2.37]. (b) The CI spans 0, like the overall +0.53 that the paper calls a **tie**, so "ahead" breaks the paper's own convention. Source: `diff_full_unc_psnr_near` = −0.853 [−2.370, +0.946]. | imprecise |
| 9 | sec/7_conclusion.tex:6 | "a 0.6\,M-parameter regressor wins near in time" | Near-target PSNR: −0.85 [−2.37, +0.95] (n.s.). The ≤15-day bin: −1.04 [−2.82, +1.33] (n.s.; `by_gap[0]`). Significant deficits appear only on **observed pixels** within 60 d (−1.70 [−3.03, −0.03]) and on **fully observed** patches (−2.88 [−4.25, −0.07]). Narrow the claim to those. | imprecise |
| 10 | sec/6_results.tex:120, :121 | "worse by 0.98\dB \ci{-1.75}{-0.13}"; "costs $0.29$\dB \ci{-0.84}{+0.19}" | The values are right (`abl_attn_vs_concat_far`, `abl_delta_ts_temporal_nodoy_official_final`), but each gives a positive magnitude next to the signed interval of the opposite difference. Same convention problem as #8. | imprecise |
| 11 | sec/6_results.tex:121 | "this is not significant and equals the gap between our two seeds" | The full model's seed gap is **0.28 dB** (29.097 − 28.817; `ckpt.full_s42_psnr`, `ckpt.full_s1_ep100_psnr`), against 0.29 here. That gap also compares different checkpoint rules (s42 ep 60 best-val against s1 ep 100). "Is about the size of" would be accurate. | imprecise |
| 12 | sec/6_results.tex:20 (Table 1 caption) | "Bold: best in the column." | The last column (UnCRtainTS protocol) is deliberately left unbolded (`paper_tables.py` bolds only our-protocol columns; meta-review: "target-in-pool column, unbolded"). The best value there is UnCRtainTS at 29.85. Suggested: "best in each our-protocol column". | imprecise |
| 13 | sec/6_results.tex:28 (Fig. qual caption); :143 | "per-patch PSNR gain over UnCRtainTS lies between the 84th and 93rd percentile"; "loses 4.3\dB to UnCRtainTS" | Both figures are for the **seed-1 epoch-100** model (`scripts/paper_qualitative.py`), but Table 1 reports two-seed means and the caption does not say which checkpoint. Seed-1 percentiles: 83.5, 92.7, 84.7, so the stated range holds once rounded. Two-seed percentiles: 84.9, 92.1, 82.2. Failure row: −4.28 dB for seed 1, −2.84 dB for the two-seed mean. Name the checkpoint in the caption. | imprecise |
| 14 | sec/6_results.tex:28, :140–141 | "chosen … to show heavy cloud (rows 1–3)"; "three heavily clouded examples"; "Under near-total cloud" | Row 1 (asiaEast/ROIs1868/73/p48, index 1364) has input covers 22% / 99.5% / 100% and only **22%** of the patch never observed (manifest `never_clear_frac` 0.216). Rows 2 and 3 are 100% and 82% never observed. Row 1 is not near-total cloud. | imprecise |
| 15 | sec/5_setup.tex:6; sec/6_results.tex:91 | "so training never shows the network a nearly clear input"; "training inputs always have at least 10\% cloud" | `data/sen12mscrts_dataset.py::_select` falls back to **all valid dates** when fewer than 3 dates lie in [0.1, 1.0] (`configs/sen12mscrts.yaml:29`: "falls back if too few"). "Never" and "always" hold only if the fallback never fired, which the repo cannot show. | imprecise |
| 16 | sec/3_protocol.tex:5 | "53 regions of interest (ROIs) on all continents" | The archive's regions are africa, america, asiaEast, asiaWest and europa (`data/sen12mscrts_dataset.py` tile keys and layout). There is no Oceania or Antarctica. "Globally distributed" would be accurate. | imprecise |
| 17 | sec/6_results.tex:118 | "Stacking all dates as extra input channels gains $+0.84$\dB \ci{-0.63}{+2.18}" | The CI spans 0 and p = 0.37 (`abl_p_ts_temporal_concat_official_final`). By the paper's convention (+0.53 [−1.29, +2.40] is "a tie") this is not a gain. Suggested: "…$+0.84$\dB (not significant)". | imprecise |
| 18 | tables/ablation.tex:5 (row label); sec/6_results.tex:120 | "without target DOY in $\psi$"; "which sees the target day of year in every input channel" | In the paper's notation ψ(t) is the bridge-time embedding, and the DOY embedding is added to it to form *e* (sec/4_method.tex:58, :93), so the label should say "in $e$". The captions at :109 and :121 correctly say "conditioning embedding". The stacked model gets the target DOY as **two constant input channels** (sin, cos; `models/backbone/temporal.py::concat_features`), not "in every input channel". | imprecise |
| 19 | sec/6_results.tex:75 (Table 2 caption) | "Duplicated in the released training archive (not used by either model)" | The table has three models (UnCRtainTS, single, ours), and none was trained on these ROIs (UnCRtainTS's official lists exclude them too). Suggested: "by any model". | imprecise |
| 20 | sec/6_results.tex:86 | "trails on all four where almost none is (by 0.8 to 5.0\dB)" | The claim holds (see verified list), but only if "almost none" means ≤ ~1% far: the four ROIs are 0, 0, 0 and 1%. The next ROI, africa/ROIs2017/140, has 7% far and **ours leads** there (+0.50). | note |
| 21 | sec/3_protocol.tex:24 | "On two node types … picks a different target for 60\% of test patches" | Not verifiable from the repo: the node manifests (c0586, c3003) are not under `results/`. meta_review_round1.md #8 words it as "on one node type … 60% of targets changed". Related fact: the frozen targets differ from the **earliest** tied date, which is the sampler's commented intent (line 23), on **26.8%** of patches (31.5% of tied ones). Source: manifest `target_date` vs `target_date_first_tied`. | note |
| 22 | sec/3_protocol.tex:27; sec/1_intro.tex:21; sec/7_conclusion.tex:26 | "The inputs are always winter dates"; "midwinter acquisitions"; "draws all inputs from midwinter" | January–February is verified (`inputs_in_jan_feb` = 1.0), but it is winter only in the northern hemisphere. ROI latitudes are not in the repo. If any test ROI is southern or tropical, write "January–February". The round-1 meta-review already notes that northern-hemisphere season labels mean little. | note |
| 23 | sec/0_abstract.tex:4–5; sec/1_intro.tex:26; sec/6_results.tex:41 | "this adds 1.8\dB … to the same network fed a composite"; "Giving the network the individual dates raises PSNR" | The temporal model also adds the composite mask input and target-DOY conditioning (`configs/sen12mscrts_temporal.yaml`: `mask_input`, `date_conditioning` true). The ablation puts the mask at −0.08 and the DOY at +0.29 (both n.s.), so attributing the gain to the dates is reasonable, but "the same network" is not literal. | note |
| 24 | sec/0_abstract.tex:8; sec/1_intro.tex:28 | "trails where a nearly simultaneous input already shows the surface" | The significant evidence is for observed pixels with targets **within 60 days** (−1.70 [−3.03, −0.03]) and for fully observed patches. 60 days is not "nearly simultaneous". | note |
| 25 | sec/4_method.tex:50 vs figures/method.tex:84 | "one step is indeed as accurate as three" vs figure "1 is nearly as good" | Data: 29.07 vs 29.10 (s42), 28.81 vs 28.82 (s1) (`tables/steps.tex`). The text and the figure say different things; pick one wording. | note |
| 26 | sec/4_method.tex:89 | "so training starts from the single-composite model" | The zero-initialisation makes a fresh model *behave like* one without temporal fusion (`models/backbone/temporal.py` docstring). The weights are not taken from the trained single-composite run, and the temporal model also has the extra mask input channel. Readers could take this for a warm start. | note |
| 27 | sec/6_results.tex:93 | "When more than 90\% of the patch is never observed, our model leads by 2.62\dB \ci{+0.68}{+5.48}" | Correct (`by_never[4]`), but it rests on 544 patches from only **6 ROIs**, so a bootstrap over 6 ROIs is fragile. | note |
| 28 | Cross-refs | — | Every `\cref` resolves, and no `\cref{tab:steps}` or `\cref{tab:paste}` remains. `\label{sec:paste}` (sec/4_method.tex:110) is never referenced. `tables/steps.tex` and `tables/paste.tex` are orphaned but still regenerated. `tables/stratified.tex` is orphaned **and no longer generated** by `paper_tables.py`, so it is stale. | note |

## Claims verified as correct

Abstract, introduction and conclusion:

- The two-seed gain over the single-composite network, +1.76 [+1.22, +2.29], rounds to the abstract's 1.8 (1.2 to 2.3). It is ahead on 13/13 ROIs (p = 0.0002) and on 78% of patches. The conclusion's "1.8 dB on every test ROI" holds for the two-seed mean.
- The tie with UnCRtainTS: +0.53 [−1.29, +2.40], quoted as +0.5 (−1.3 to +2.4).
- The far-target lead: 3.19 [+1.31, +4.87], quoted as 3.2.
- The target is among the inputs on 32% of patches (1,196 of 3,716).
- All inputs fall in January or February. A third of targets (34.3%) lie more than 60 days from every input.
- The 0.6 M and 129 M parameter counts, and the ratio 224× (129.44 / 0.578).
- The protocol audit has five findings.

Protocol section:

- The split: 35 train, 5 val and 13 test ROIs. The test set has 3,716 patches.
- With the target an input, pasting reproduces the target exactly on 31% of patches (1,165 with the target an input and target cover 0). UnCRtainTS scores 37.4 dB on the target-in-input patches.
- 85% of patches have tied zero-cover dates, with a median of eight.
- Gaps: median 15 days, 34.3% above 60 days, 15.9% above 120 days. The same values hold under both protocols.
- The duplicated ROIs hold 716 patches. Legacy-run inflation was +0.96 and +1.89 on the duplicates, against +0.44 and +0.69 on the clean ROIs, quoted as 1.0 / 1.9 and 0.4 / 0.7.
- 13-band re-scores: 28.98 for UnCRtainTS and 27.54 for U-TAE, under the UnCRtainTS protocol. The published 27.84 and 27.05 match the memory note on published results.
- s2cloudless settings: threshold 0.4, averaging window 4, dilation 2. The normalisation matches `data/sen12mscrts_dataset.py`.

Method and setup:

- Model totals: 129.4 M parameters, with 1.4 M for the temporal branch.
- U-Net shape: widths 64 to 512, blocks 1, 1, 1, 28. Attention heads 1, 2, 4 of width 64.
- Attention details: logit floor 10⁻⁴ (giving −9.2), date-embedding periods from 2 years down to about 6 days, 4 DOY harmonics.
- Loss and training range: α = 0.8, σ = 3, λ = 0.1, t ~ U[0.02, 1].
- Optimisation: learning rate 5e-5, weight decay 0.01, 1,000 warm-up steps, cosine decay over 100 epochs.
- Hardware and regularisation: batch 2 × 4 on a V100 in FP32 (autocast needs compute capability ≥ 8), gradient clip 1, dropout 0.1, EMA 0.9999 with warm-up, validation every 2 epochs with 5 steps.
- Statistics: 10,000 bootstrap resamples and the exact sign-flip test.
- Checkpoint epochs: s42 best-val at ep 60 (temporal) and ep 94 (single); s1 best-val at ep 10 and ep 44, scoring 27.94 and 27.72. These agree across setup:38–40, the ablation caption, the generator docstring and the project notes.

Results, main comparison:

- Table 1 cells match `numbers.json`, including ±0.04 and ±0.14.
- Temporal fusion: 27.20 → 28.96. Gains of +1.58 (observed), +1.42 (never observed), +1.91 (near) and +1.47 (far). Per seed: +1.86 (s42) and +1.66 (s1). Best-val: +1.04 [+0.65, +1.46]. SSIM and SAM improve on 13/13 ROIs (LPIPS on 12/13, pending).
- Against UnCRtainTS: 6 of 13 ROIs, p = 0.78, median per-ROI −0.16. On europa/20, UnCRtainTS scores 18.3, U-TAE 21.1 and L2 20.4. Leave-one-out range −0.15 to +0.93.
- Never-observed pixels: +1.28 [+0.02, +2.52], 8/13. Observed pixels: +0.13.
- Against U-TAE: +1.51 [+0.32, +2.69], 9/13, p = 0.045.
- UnCRtainTS protocol: 29.85 vs 29.51, −0.34 [−2.20, +1.57]. On the 32% where the target is an input: 37.4 vs 33.6.

Results, stratification:

- Near/far split: 66% / 34%. Near: −0.85 [−2.37, +0.95]. Far: +3.19 [+1.31, +4.87].
- Per-ROI: leads on the 3 far-majority ROIs by 2.58 to 7.92, and trails on the 4 ROIs with ≤1% far by 0.75 to 5.03. These include all 3 duplicated ROIs.
- Within 60 days, observed pixels: −1.70 [−3.03, −0.03]; never-observed: +0.27.
- 898 fully observed patches: −2.88. Paste-back reduces this to −1.34 ("halves").
- More than 90% never observed: +2.62 [+0.68, +5.48].

Results, ablation, steps and paste-back:

- Ablation table cells and deltas: −0.08, +0.84 [−0.63, +2.18], +1.10 [+0.20, +2.27] (p = 0.03, 8/13), and −0.29 [−0.84, +0.19].
- Attention against stacking: +2.19 [+0.98, +3.63] for near targets and −0.98 [−1.75, −0.13] for far.
- The ablation caption: Δ convention, epochs, seed and step count.
- Sampling steps: 29.07, 29.10, 29.02 and 28.83 (s42); 28.81, 28.82 and 28.78 (s1).
- Paste-back on validation: D = 30 selected, raising PSNR from 27.58 to 31.04 with 69% of pixels replaced.
- Paste-back on test: 24% replaced, +0.19 [−0.41, +0.95]. A 15-day gate is best (29.30) and no gate gives 27.91.
- Paste-back by stratum: fully observed patches 30.60 → 32.13; the 0–10% stratum 27.69 → 27.26. Against UnCRtainTS: +0.72 [−0.74, +2.16].

Results, qualitative figure:

- The failure row: the clear input is 35 days from the target, so the 30-day gate excludes it. It loses 4.28 dB (seed 1).

Captions and labels:

- The Table 1 caption: 4 bands, T = 3, 3,716 patches, two-seed mean, ± is half the seed difference.
- The Fig. 3 caption: our protocol, two-seed means, ROI-bootstrap intervals.
- The Table 2 caption definitions of far, never and Δ.
- All `\cref` labels resolve.
