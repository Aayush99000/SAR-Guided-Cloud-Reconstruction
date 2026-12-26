# Round 2: author response and decisions

Inputs:
- `round2_senior_reviewer.md`: senior EarthVision reviewer. Score 3/5 (borderline, leaning accept), confidence 4/5.
- `round2_numbers_audit.md`: every number in the text checked against `numbers.json`, the tables and the per-patch CSVs. Found 4 errors and 15 imprecisions.

Both reviewers read the draft from before this round's edits.

## What the study solves (unchanged, sharpened)

The paper answers two questions:
1. How should a SAR–optical cloud-removal network use several cloudy dates?
2. What does SEN12MS-CR-TS actually measure?

The second answer is the paper's most useful contribution to the community. Results from different papers on this benchmark are comparable only if they share their test samples. The paper releases those samples.

## New evidence added this round

| Finding | Numbers | Source |
|---|---|---|
| **Snow (new protocol finding v).** Inputs show snow that targets do not. | On 448 test patches (12%), some input has ≥5% of the patch as snow (NDSI > 0.4, B8 > 0.11) on pixels s2cloudless calls clear. Only 46 targets have >5% snow. 297 of the 448 patches are in Europe 1970/20 (94% of that ROI). | `scripts/roi_diagnostics.py` → `results/protocol/snow_per_patch.csv` |
| **europa/20 diagnosed (M5).** | Inputs are snow-covered; 313 of 315 targets are snow-free: 7 January (before the snowfall) or mostly April–May (after the melt). On the snow patches: UnCRtainTS 18.1 dB, least-cloudy input 16.8, ours 26.1, single composite (no date) 23.9. | same, plus RGB/SWIR strips (scratchpad) |
| **Tie without snow.** | Ours − UnCRtainTS without the 448 snow patches: −0.10 dB [−1.70, +1.36], 7/13 ROIs, p = 0.87. | `numbers.json: snow` |
| **The far-target lead is robust.** | +3.19 dB [+1.31, +4.87], 7/11 ROIs, p = 0.043, leave-one-ROI-out +2.28 to +3.57. Without snow: +2.41 [+1.06, +3.24], 8/10, p = 0.014. | `numbers.json` |
| **The far-target lead is not the target date (M4).** | The single-composite network, told no date, also leads by +1.72 [+0.51, +3.24]. Removing DOY from e raises far-target PSNR (26.35 vs 25.74). | same |
| **The fusion gain is robust to snow.** | Without snow patches: +1.75 dB [+1.17, +2.34], 13/13 ROIs. | same |
| **The CPU tie-break is quantified (M8).** | The committed UnCRtainTS-L2 run under the UnCRtainTS protocol had been run on the other node type. It differs from the frozen-target run on exactly 2,231 patches (60%): 28.16 vs 28.69 dB, up to 4.1 dB on one ROI. | ingest of the re-score |
| **Trivial baselines (round-1 request).** | Least-cloudy input 24.58 dB, composite x₁ 21.55 dB (13.1 on never-observed pixels). Under the UnCRtainTS protocol both reproduce the target exactly on 31–32% of patches (∞). | `results/trivial_*` |
| **Latitude (M7).** | Test ROIs span 18°S–49°N, three in the southern hemisphere. A latitude column is added to Table 2. | `results/protocol/roi_location.csv` |
| **UnCRtainTS architecture verified.** | L-TAE attention is computed on a 32×32 max-pooled map and upsampled. Neither baseline receives cloud masks; ours does. | `external/UnCRtainTS/model/src/backbones/uncrtaints.py` |

## Decisions on the major points

| Point | Decision | Change |
|---|---|---|
| M1 checkpoint robustness | Accepted | The abstract and intro no longer claim robustness under every checkpoint rule. The intro gives 1.0 dB under best-validation. The seed-1 best-val pair is stated in Setup (27.94 / 27.72 dB). |
| M2 gain not information-matched | Accepted | Sec. 6.1 now says the temporal network also gets the mask and the target date. It names the ablation (attention vs. stacking, +1.10 dB) as the information-matched comparison. |
| M3 stratified claims vs. sign-flip | Accepted | Every stratified claim now carries ROI wins and a p-value. "Rankings flip" and "UnCRtainTS wins near in time" are removed; the text says "near in time neither model is reliably better". `paper_tables.py` computes p and wins for all splits and bins. |
| M4 mechanisms credited without evidence | Accepted | The far-target lead is no longer credited to the target date (the evidence above contradicts it). SAR is no longer credited for never-observed structure. "Recovers" becomes "produces plausible". |
| M5 europa/20 undiagnosed | Accepted, done | Diagnosed as snow (above). New protocol finding (v), a Snow paragraph in Sec. 6.2, and a snow column in Table 2. Implications for users: the network erases snow. |
| M6 fusion components untested | Partly | Test-time probes added to the code (`--probe no_bias | no_null | sar_mean`). The full-test-set GPU job is waiting for a queue slot. On an 8-patch smoke test, removing the bias or the null token collapses PSNR to ~9 dB, and replacing SAR by its patch mean costs 0.6 dB. The probes show reliance, not that the design beats alternatives (that needs retraining). The title keeps "Cloud-Aware" only if the full probe confirms reliance on the bias. |
| M7 hemisphere and season wording | Accepted | "winter" / "midwinter" become "January–February" everywhere. Southern ROIs are noted. The text says the DOY embedding carries no latitude. |
| M8 finding (v) tone; (ii) unquantified | Accepted | Now finding (vi) "Re-scoring does not reproduce the published numbers", with causes stated as possibilities. Finding (ii) is quantified (above). |

## Numbers audit: all 19 items fixed

- The 4 errors: the abstract and intro checkpoint claims, 26.3 → 26.2 dB, and the Table 1 caption saying both networks get the date.
- The imprecisions: 85% vs. 60%, SSIM 4/13 ROIs, never-observed p = 0.33, interval signs, conclusion wording, the 0.28 dB seed gap, bold rule, seed-1 figure, "heavy cloud" rows, the training-input fallback, continents, stacking "gain", ψ → e, and "any model".

## Also done

- The related-work diffusion paragraph is halved.
- Best-available-pixel compositing references added (Griffiths 2013, White 2014; marked UNCHECKED).
- L1C, GRD, the s2cloudless dilation caveat and target-cloud numbers added to Sec. 3.
- "denoiser" renamed to "network".
- Fig. 1 label fixed.
- Fig. 2 rows labelled with ROI and gap.
- Paste-back folded into one sentence in Sec. 6.2.
- The sampling-steps result moved into Sec. 4.2.
- LPIPS re-scored (RGB order) for the main table.
- The ablation table moved so that it floats onto page 8.

## Deferred (with reasons)

- **Nearest-in-time clear-pixel baseline (BAP-style).** Worth adding; needs one more CPU pass, planned with the probe ingest.
- **Sequence-length sweep T = 2, 4, 5.** Needs GPU time; the queue is saturated by the re-score.
- **RMSE/MAE column.** The Table 1 width is at its limit; `mae` stays in the CSVs.
- **Retraining UnCRtainTS with the same information, the t ≡ 1 control, and timing/FLOPs.** Unchanged TODOs.
- **Garioud 2021 and SADER positioning.** Not yet; page budget.

## Verdict after round 2

The paper's claims now match its evidence. The audit is stronger (six findings, two of them quantified with new data), and the comparison with UnCRtainTS is honest: a tie decided by one snowy ROI, with a robust lead on distant targets.

Remaining risk for acceptance:
- The comparison with UnCRtainTS is not information-controlled (no retrain).
- The fusion components are probed but not ablated by retraining.

Ready for a round-3 read once the probe and ablation LPIPS numbers are in.
