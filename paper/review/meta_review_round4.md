# Meta-review, round 4

Reviewer: `round4_senior_reviewer.md` (fresh agent, senior remote-sensing scientist). Score 3/5, borderline leaning accept, confidence 4/5. The reviewer re-computed 29 numbers from the CSVs and found none wrong in the text. It did find two code/text mismatches and one figure inconsistency.

I checked every factual claim in the review against the code and CSVs before acting:
- **Nearest-clear fill rule.** Confirmed. `nearest_clear` skipped the median fill on the 421 patches with no clear input pixel, which then kept the cloudy mean (6.92 dB).
- **Matched-checkpoint ablation.** Confirmed with `paper_tables.py`'s own `boot`/`signflip`.
- **Nearest clear pixel beats our model** on 4 of 13 ROIs and on the 898 fully observed patches (32.30 vs 30.60 dB). Confirmed.
- **Fig. 2 row 1, t₃ labelled 100%.** Confirmed: manifest cover 1.00000. The image shows terrain under haze, so s2cloudless masks thin cloud through which the ground is visible. The separate 99% vs 100% label for t₂ came from rounding 0.995 up.

## Decisions

| Point | Decision |
|---|---|
| M1 audit-first framing | Accepted. The abstract, the intro questions and the contributions now lead with the audit; the temporal network is "a case study". "Six findings" became three that change what is measured (i, iii, v) and three that hinder reproduction (ii, iv, vi). |
| M2 attention vs stacking depends on checkpoint | Accepted (text). Far p = 0.08 is reported. The matched epoch-100 pairings are added: no-DOY row and seed 1 give near +1.43 / +1.82 (p ≤ 0.03) and far −0.37 / −1.08 (p ≥ 0.13). The abstract now says attention beats stacking "only when an input lies within 60 days". The seed-42 epoch-100 retrain stays a GPU decision for the user. |
| M3 attention ≈ masked mean | Accepted. The abstract and contributions now say the attention averages the clear dates. A new test-time probe, `masked_mean`, keeps the learned null weight and spreads the date weight in proportion to clear fraction. |
| M4 mask validation | Accepted as a CPU audit: `scripts/mask_audit.py` records cover and blue reflectance of every input date and renders a random grid of fully masked dates. Its result goes into Limitations. |
| M5 nearest-clear fallback | Fixed in code: a patch with no clear pixel copies its least cloudy input. Re-run submitted; the expected row is 25.21 / 22.28 dB. The text now says the baseline beats our model on 4 of 13 ROIs and on fully observed patches, and Implications names it. |
| Statistics | Accepted: Setup now says significance rests on the sign-flip test. |
| Probe reference | Accepted: the CPU reference (29.13 dB) is stated. |
| Attention weighting | Accepted: "averaged over pixels" is stated. |
| Table 3 LPIPS prose | Accepted: the BGR-vs-RGB LPIPS comparison is removed until the ablation re-score lands; SSIM statements kept, since they hold. |
| Fig. 1 vs Fig. 2 label | Fixed: labels never round a partly clear date up to 100% (or down to 0%). |
| AllClear | Accepted: one clause says why we audit SEN12MS-CR-TS (the released models were trained on it). |
| Compute | Added "100 epochs take about nine days". This is an estimate from checkpoint timestamps (seed 1: epoch 10 on 27 Nov, epoch 100 on 6 Dec) and should be confirmed from W&B. |
| Related "Evaluation" paragraph | Removed for space; the metrics paragraph in Setup carries the same citations. |
| Uncontrolled UnCRtainTS comparison | Still deferred (GPU); the reviewer accepts the deferral given the reframing. |

## Pending

The following results are not in the text yet:
- the PROBEA/PROBEB/PROBEC numbers (no_bias, no_null, masked_mean);
- the nearest-clear re-run (Table 1 row);
- the mask audit sentence;
- the ablation LPIPS re-score (GPU queue).
