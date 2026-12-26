# Round 3: author response and decisions

Inputs:
- `round3_senior_reviewer.md`: a fresh senior EarthVision reviewer (Sentinel-1/2, cloud masking, compositing, DL for EO). Score 3/5 (borderline), confidence 4/5.
- A separate check of all 40 bibliography entries against publisher records. Result: 39 confirmed, no fabricated or misattributed work; missing volumes and pages added. Only `zupanc2017s2cloudless` lacks a confirmed year (2017, as commonly cited).

## What the study solves (after round 3)

Analysts need a cloud-free Sentinel-2 image at a given date from a few cloudy acquisitions plus Sentinel-1. The paper answers two questions.

1. **How should a SAR–optical network use the individual cloudy dates?**
   - Per-date attention adds 1.8 dB over a composite on all 13 test ROIs.
   - Against stacking the same dates, attention gains 2.2 dB near in time and loses 1.0 dB far in time (one seed).
2. **What does SEN12MS-CR-TS measure?**
   - The standard sampler hands models their target and depends on the CPU.
   - It mixes cloud filling with prediction months ahead and with snow removal.
   - Its overall mean hides all of this.
   - The frozen manifest and per-patch scores make results comparable.

The audit is the most durable output, for anyone who benchmarks on this dataset.

## New evidence this round

| Finding | Numbers | Source |
|---|---|---|
| **The CPU tie-break matters under our protocol too.** | Released UnCRtainTS on the other node type's targets: 27.89 vs 28.42 dB. 80% of patches change, up to 4.9 dB on one ROI. This is as large as its whole difference from our model (+0.53). | `results/uncrtaints_diagonal_1/ours/test_metrics_c3003.csv`, `results/protocol/test_manifest_c3003.csv` |
| **The far-target lead is half the backbone's.** | The single-composite network, which sees no dates, leads UnCRtainTS on far targets by +1.72 [+0.52, +3.24], 8/8 ROIs, p = 0.006 under the new test. The dates add +1.47. Stacking beats attention far (−0.98). | `numbers.json: grid`, `abl_attn_vs_concat_far` |
| **Snowy targets (M4.3).** | On the 46 targets with >5% snow: copying the least-cloudy input 24.06 dB, composite 23.56, UnCRtainTS 23.02, ours 22.76, single composite 21.81. 32 of the 46 are from E. Asia 1868/119. | `numbers.json: snowy_targets` |
| **Snow inside the mask.** | Counting masked pixels, 1,389 patches show input snow; counting mask-clear pixels only, 448. | same |
| **Target cloud does not drive the headline.** | Excluding the 76 targets with >1% cloud moves ours − UnCRtainTS to +0.55, ours − single composite to +1.77, and the far-target lead to +3.22. Every change is ≤ 0.04 dB. | `numbers.json: target_cloudy` |
| **Marmara pair as one cluster.** | Far-target lead +3.19 [+1.15, +4.97], p = 0.031. | `numbers.json: marmara_pooled` |
| **The frozen targets vs. the documented rule.** | The frozen target is the earliest tied date on 73.2% of patches. | `numbers.json: protocol.target_is_earliest_tie` |
| **Geography corrected.** | Test ROIs span 34°S to 49°N. "E. Asia 1868/73" is in northern Queensland (18.4°S, 144.4°E) and is now labelled Australia. | `roi_location.csv` |
| **Nearest-in-time clear-pixel composite.** | On observed pixels it scores 27.15 dB, slightly *below* the least-cloudy-first composite (27.27), so ranking clear pixels by date does not help. A full row, with never-observed pixels filled by the patch median (per m1), is running. | `scripts/protocol_manifest.py --baselines nearest_clear` |

## Decisions on the major points

| Point | Decision | Change |
|---|---|---|
| **M1** claims vs. evidence | Accepted | Abstract, intro and conclusion credit attention only with the +2.2 / −1.0 dB near/far result against stacking. The far-target lead is stated as half shared with the no-date network. The no-DOY argument is removed: φ still carries doy\*, now said explicitly in 6.3. The grid result (far × never-observed +2.64, 8/8, p = 0.002) is added to the prose. U-TAE SSIM/LPIPS 13/13 is added. |
| **M2** uncontrolled baseline | Accepted in text; retrain **needs a GPU decision** | The limitations say the comparison is not controlled, and that only a retrained UnCRtainTS can separate architecture from information. The retrain (about 2 GPU-days) is listed for the user. The GPU queue is currently held by other jobs. |
| **M3** checkpoints and validation | Accepted (text); seed-42 epoch-100 retrain and third seed **need a GPU decision** | Setup now explains why validation fails: in the composite, 69% of validation pixels but 24% of test pixels come from a date within 30 days. It states honestly that the last-epoch rule was adopted after seeing this. It also says why α = 0.8 (same loss as the single-composite network) and gives the α = 0.5 replicate (+1.71). |
| **M4** RS soundness | Mostly accepted | Done:<br>- latitude and region fixed;<br>- snow/mask interaction stated;<br>- snowy-target numbers replace the speculation;<br>- target-cloud exclusion added (≤ 0.04 dB);<br>- climate structure of the near/far split stated;<br>- L1C illumination and shadow limitation added;<br>- target-date SAR justified with the earlier-split result (−0.01 dB on non-duplicated ROIs).<br>Not done: visual audit of 100 targets, second cloud detector, co-registration estimate. Page budget, and each adds a paragraph. |
| **M5** inconsistent statistics | Accepted | Interval and test now use one statistic: a patch-weighted mean with a ROI sign-flip, flipping whole ROIs. ROI win counts include only ROIs with ≥ 20 patches in the subset. Stratified analyses are labelled exploratory. All p-values and counts were regenerated and the text updated. The change moves p-values both ways: e.g. far-target 0.043 → 0.016, but 61–120 d bin 0.023 → 0.13 and attention vs. stacking 0.031 → 0.038. |
| **M6** design claims probed, not ablated | Partly | Probes run on CPU, sharded (`--shard`): SAR mean, no bias, no null, plus a no-probe CPU reference. Attention statistics (`scripts/attention_stats.py`) record: null weight on never-observed vs. seen pixels; weight on cloudy dates; share on the nearest and least-cloudy clear date vs. chance. The probe paragraph will be worded as reliance. The title is decided after these land. The t ≡ 1 retrain needs a GPU decision. |
| **M7** format and page limit | Accepted | Fixes:<br>- RMSE column replaces Params (page-neutral);<br>- Fig. 2 caption states stretch and SAR mapping;<br>- Fig. 2 cut to 3 rows, with honest percentiles (84th, 93rd, 14th);<br>- Fig. 1 caption shortened;<br>- "What SEN12MS-CR-TS measures" merged into the Conclusion;<br>- grid result in prose instead of a table;<br>- reproducibility sentence added;<br>- metric note (TOA reflectance; never-observed/observed averaged over non-empty patches).<br>Result: without TODO boxes, the main text ends at the bottom of page 8. |

## Minor points

| Point | Decision |
|---|---|
| m1 BAP fills cloud with cloud | Accepted: never-observed pixels take the patch median of filled pixels |
| m2 stable sort | Accepted: one clause in finding (ii), with the 73% figure |
| m3 "observed" naming | Kept "observed"; it is defined, and crossed with gap in 6.2 |
| m4 `train_min_input_cov: 0` run | Deferred (GPU); wording stays "plausibly" |
| m5 NDVI / LPIPS on dark TOA | Deferred (journal version) |
| m6 Fig. 3a intervals | Deferred; the text gives ROI-level tests for every split |
| m7 Fig. 3b colours | Accepted: the paste-back series is replaced by the single-composite network, which also shows M1 |
| m8 Fig. 2 selection | Accepted: percentiles stated, failure row kept |
| m9 initialisation wording | Accepted |
| m10 validation 5 steps | Kept; stated in Setup |
| m11 patch-weighted means | Accepted: Table 1 caption |
| m12 capacity | Kept in Implications (224×); a reduced backbone run is deferred |
| m13 extra related work | Deferred (page budget) |
| m14 bibliography | Done (see above) |
| m15 repeated sentence | Accepted |
| m16 training sampler ties | Accepted: "drawn uniformly" |
| m17 targets are clearest dates | Covered by the snow and Implications text |

## Needs the user's decision (GPU time; the queue is currently held by other jobs)

1. Retrain UnCRtainTS (0.6 M parameters) under our sampler on four bands, with and without the date. About 2 V100-days. This is the reviewer's top request; it decides whether the far-target sentence survives as a method claim.
2. Retrain seed 42 of the temporal and single-composite models to epoch 100, so every row uses one checkpoint rule. About 8–10 V100-days.
3. The t ≡ 1 direct-regression control. About 4–5 V100-days.
4. A third seed for the main pair and/or the stacked model. About 8–10 V100-days.
5. Whether to release code and checkpoints. The paper currently promises the frozen dates, per-patch scores and the scripts behind every number.

## Verdict after round 3

The claims now follow the evidence, with these changes:
- **Attention** is credited only where Table 3 shows it helps.
- **The far-target lead** is presented as half the backbone's.
- **The statistics** use one estimand.
- **The audit** gains a seventh quantified fact: the tie-break moves a baseline as much as the gap between models.

Remaining risks:
- the uncontrolled baseline (M2);
- the mixed checkpoint rule (M3);
- probes rather than retrained ablations (M6).

The first two need GPU time. Round 4 should read the paper once the probe, attention and BAP numbers are in.
