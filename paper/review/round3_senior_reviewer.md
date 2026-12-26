# Round-3 review: senior EarthVision reviewer (Sentinel-1/2, cloud masking, compositing, DL for EO)

**Paper:** "Which Date to Trust? Cloud-Aware Temporal Attention for SAR–Optical Cloud Removal, and What SEN12MS-CR-TS Measures" (CVPR 2027 kit, EarthVision 2027).

**What I read:**
- `paper/main.pdf`, all 10 pages, as images;
- every file in `paper/sec/` and `paper/tables/`, plus `paper/numbers.json`;
- `results/protocol/test_manifest.csv`, `snow_per_patch.csv` and `roi_location.csv`;
- the per-patch CSVs behind Tables 1–3;
- the figure scripts `scripts/paper_qualitative.py`, `scripts/render_samples.py` and `train/evaluate.py::_sar_to_uint8`;
- `configs/sen12mscrts.yaml`, and the uncommitted `nearest_clear` baseline in `scripts/protocol_manifest.py`.

I formed my view first and only then read the earlier reviews in `paper/review/`.

**How to read the numbers.**
- Every number quoted in this review gives its source.
- Numbers marked *(reviewer computation)* are new. I computed them read-only from the files named; the script is outside the repository.
- Line numbers are **source lines** (`file:line`) unless prefixed "PDF".

**Not judged beyond the adequacy of the plan, as instructed:**
- the three test-time probes;
- the LPIPS re-score of three ablation rows;
- the nearest-clear (BAP-style) baseline.

My comments on those plans are in M4 and M6.

---

## Summary of the paper (in my words)

The paper has two parts.

**Part 1: a method.** A 129 M-parameter SAR–optical U-Net, after DB-CR, normally restores the four 10 m Sentinel-2 bands from a single cloud-aware composite of three cloudy dates. The authors add a 1.4 M-parameter temporal branch:
- a shared encoder reads each date's image, cloud mask, SAR and offset from the target date;
- at the three finest scales, each pixel attends over the dates;
- the attention logits are biased by the log of each date's local clear fraction, and a learned null token is always available.

The network is trained as a noise-free "bridge" from the composite to the target, but it is shown to act as a one-pass regressor.

**Part 2: an audit of the SEN12MS-CR-TS test protocol.** The standard UnCRtainTS sampler has six problems:
- it can put the target among the inputs (32% of patches);
- it breaks ties among equally clear candidate targets with a non-stable, CPU-dependent `argsort` (ties on 85% of patches);
- it always draws the inputs from January–February, so a third of the targets lie more than 60 days from every input;
- three test ROIs exist byte-identically in the training archive;
- the January–February inputs often show snow that the targets do not;
- re-scoring the released weights does not reproduce the published numbers.

The authors define a corrected protocol: the target is excluded from the inputs, the test dates are frozen and released, and the released UnCRtainTS and U-TAE weights are re-run on identical samples. Results are then stratified by temporal gap, never-observed share and snow, with ROI-level bootstrap intervals and sign-flip tests.

**Main results:**
- the temporal branch adds +1.76 dB PSNR over the single-composite network (13/13 ROIs);
- against stacking the same dates as channels, attention adds +1.10 dB (one seed);
- against UnCRtainTS the model ties overall (+0.53 dB, interval [−1.29, +2.40]);
- it leads by +3.19 dB on targets more than 60 days from every input;
- the overall mean is decided by one snowy Balkan ROI, where the model erases snow.

---

## What problem it solves

**The problem.** Analysts need a cloud-free Sentinel-2 image at a given date, but they hold only a few cloudy acquisitions and co-temporal Sentinel-1 backscatter. The study asks two things:
1. Should a strong single-image SAR–optical restorer be fed the individual cloudy dates, rather than a pre-merged composite, and how should it weigh them pixel by pixel?
2. Does the community benchmark for this task, SEN12MS-CR-TS with the UnCRtainTS sampler, measure cloud removal?

**What it actually solves** is mostly the second question. It shows that published SEN12MS-CR-TS numbers are not comparable across papers, or even across CPUs. It gives a frozen, target-excluding protocol that makes them comparable. Its answer to the first question is a controlled internal result: per-date attention beats a composite, and beats stacking for near targets. Its comparison with the state of the art is a tie.

**Who would use the result:**
1. Developers of cloud-removal and gap-filling methods who benchmark on SEN12MS-CR-TS. They get the audit, the frozen manifest and the stratified-reporting recommendations (`7_conclusion.tex:7`). This is the most durable output.
2. Producers of gap-filled Sentinel-2 time series, for example for crop or forest monitoring. They get the practical guidance in "Implications for use" (`7_conclusion.tex:10–12`): keep observed pixels, and do not trust the model for snow or without uncertainty.

**Is this stated?**
- The abstract states the two questions clearly (`0_abstract.tex:3`).
- Neither the abstract nor the introduction says *who* should use the results, or that the audit is the main deliverable for benchmark users.
- The introduction's motivation names "crops, forests and floods" (`1_intro.tex:18`). Floods are a poor example: a model that infers the target surface from January–February inputs without target-date SAR (`4_method.tex:9`) cannot see a flood that happened after the inputs.
- I recommend one sentence at the end of the first intro paragraph. It should name the two audiences and say the frozen protocol is the deliverable for the first.

---

## Strengths

1. **A benchmark audit with real, verifiable findings.** I re-checked against `results/protocol/test_manifest.csv`:
   - target-in-inputs on 1,196 / 3,716 patches;
   - ties on 84.96% of patches, with a median of 8 tied dates;
   - 100% January–February inputs;
   - median gap 15 days, with 34.3% above 60 days.

   The CPU-dependent `argsort` finding (ii) is a reproducibility lesson that applies far beyond this dataset.
2. **Baselines are re-run on identical frozen samples, and the dates are released.** Few cloud-removal papers do this.
3. **Statistics at the right unit.**
   - The paper uses a ROI-level paired bootstrap, exact sign-flip tests, ROI win counts, a per-ROI table and a leave-one-ROI-out range.
   - This is well above the EarthVision norm (UnCRtainTS and DSen2-CR report patch means only).
4. **Honest reporting.** The paper states plainly:
   - the bridge reduces to one regression step (`4_method.tex:32–37`);
   - the target-date ablation is not significant;
   - paste-back helps little;
   - LPIPS is in the training loss;
   - the model erases snow;
   - it trails pass-through on near-simultaneous observed pixels.

   The "Implications for use" paragraph is what EO practitioners want.
5. **A stratified analysis that changes the interpretation.** The temporal-gap split (Fig. 3a), the never-observed split (Fig. 3b) and the snow diagnosis turn a meaningless overall tie into an interpretable map of where each model works.
6. **A clean internal result.** The temporal-vs-composite gain is +1.76 dB [+1.22, +2.29], 13/13 ROIs, p = 0.0002 (`numbers.json: diff_full_v1_psnr`). It is similar without snow: +1.75, 13/13 (`snow.full_v1_nosnow`).

---

## Major concerns

### M1. The headline claims are attached to the wrong evidence (contribution vs. evidence)

**The finding.** The abstract and introduction place the method contribution (attention) next to the far-target lead over UnCRtainTS. A reader will infer that the attention produces that lead. The paper's own evidence says otherwise:
- **The attention *loses* to stacking on far targets.** Attention vs. stacked channels: +2.19 dB [+0.98, +3.63] for targets ≤ 60 d, but **−0.98 dB [−1.75, −0.13]** for targets > 60 d (`numbers.json: abl_attn_vs_concat_near/far`; Table 3: 25.74 vs. 26.72 dB).
- **A network with no attention and no date information already leads UnCRtainTS on far targets.** The single-composite network leads by +1.72 dB [+0.51, +3.24] (`diff_v1_unc_psnr_far`). Its sign-flip test is **p = 0.37** (`p_v1_unc_psnr_far`). The paper quotes the interval but omits that p-value (`6_results.tex:118`), although it gives p for every other comparison.
- **The no-DOY ablation does not remove the target date.**
  - `6_results.tex:118` argues "removing the target day of year from the embedding does not lower far-target PSNR", as evidence that the target date does not explain the lead.
  - But `4_method.tex:73` says doy\* "also enters the date encoder through φ", and Δd_k is still there. The Table 3 row removes doy\* only from *e*.
  - So that row says nothing about the value of target-date information. The argument must rest on the single-composite network alone, which has p = 0.37.
- **The information-matched fusion result is one seed, compared under two checkpoint rules.**
  - The "+1.1 dB over stacking" (`1_intro.tex:39`) compares the full model at its best-validation epoch 60 against the stacked model at epoch 100 (Table 3 caption, `6_results.tex:100`).
  - That is a single seed, with two different checkpoint rules.

**Quoted overclaims:**
1. `0_abstract.tex:8`: "It leads by 3.2\dB on targets more than 60 days away (7 of 11 regions), also without snow". This is true, but it is placed as a property of the proposed design. Two of the 11 ROIs contribute **1 and 3** far patches (Africa 2017/32, America 1970/132; manifest, *reviewer computation*). "7 of 11" therefore weights a 1-patch ROI equally with Europe 2017/103's 325 far patches.
2. `1_intro.tex:39`: "beats stacking the same dates as channels by 1.1\dB, most for targets with a nearby input". "Most for" hides "and trails stacking by 1.0 dB for far targets". The result is also one seed, under mixed checkpoint rules.
3. `7_conclusion.tex:26`: "Per-pixel attention over the individual cloudy dates adds 1.8\dB PSNR to a SAR--optical network on every test ROI". The 1.8 dB bundles:
   - access to the dates;
   - the date offsets and doy\*;
   - the mask input;
   - the fusion operator.

   Only 1.1 dB is attributable to the operator, on one seed.
4. Title, "Which Date to Trust?". Nothing in the paper shows which date the model trusts: there are no attention weights and no null-token statistics. "Cloud-Aware" rests on probe (b), which is pending. "SAR–Optical" rests on probe (a), also pending.
5. `6_results.tex:111`: "and it would erase real snow as readily". This is untestable as stated, yet a direct test exists (M4, item 3).
6. `7_conclusion.tex:27`: "under a protocol that fixes what can be fixed". The protocol fixes (i) and (ii). It does not fix (iii) the January–February inputs, (v) snow, or the targets' own cloud and shadow.
7. `2_related.tex:16`: "our attention is a learned, SAR-informed version of this choice". "SAR-informed" is not shown, and the BAP baseline that would test "version of this choice" is still pending.

**Underclaims** (evidence in `numbers.json` that the paper does not use):
- **Far targets × never-observed pixels: +2.64 dB [+1.41, +3.63], 10 of 11 ROIs, p = 0.003** (`diff_full_unc_psnr_cloud_far`, `p_…`, `rois_…`). This is the strongest and most robust advantage over UnCRtainTS anywhere in the paper.
  - Near targets × never-observed: +0.27 [−0.99, +1.78], p = 0.65.
  - Near × observed: −1.70.
  - Far × observed: +3.19.

  A 2×2 table (near/far × observed/never-observed) replaces three paragraphs of `6_results.tex:114–126` and is clearer.
- **Against U-TAE:**
  - SSIM higher on 13/13 ROIs (p = 0.0002);
  - LPIPS lower on 13/13;
  - never-observed PSNR higher on 12/13 (p = 0.016) (`diff_full_utae_*`).

  The paper gives only the PSNR line (`6_results.tex:53`).
- **Finding (ii) is broader than this benchmark.** Any NumPy pipeline that selects by `argsort(...)[0]` over tied keys is CPU-dependent. One sentence recommending `kind="stable"` would make it a general lesson.

**Why it matters.** EarthVision reviewers read the abstract and Fig. 3 first. If the abstract's best number is not caused by the contribution, a careful reviewer will say the contribution is +1.1 dB on one seed and the rest is the backbone, training sampler and information.

**What would resolve it:**
- Rewrite the abstract's last three sentences and the conclusion so the attention is credited only with what Table 3 shows: +1.1 dB over stacking on one seed, all of it on near targets.
- Present the far-target lead as a property of the backbone, recipe and information, shared with the single-composite network.
- Report p = 0.37 next to +1.72.
- Delete the no-DOY argument at `6_results.tex:118`, or reword it to "removing doy\* from *e* alone, while φ still receives it".
- State a minimum per-ROI patch count for stratified sign-flip tests (M5).
- Add the 2×2 table.

**Cost:**
- Page: about +4 lines for the 2×2 table, about −8 lines from shortening `6_results.tex:114–126` around it, so net negative.
- Compute: none for the text; all numbers exist. A second seed for the stacked model costs 4–5 V100-days and would make "+1.1 dB" credible. Strongly recommended.

---

### M2. The comparison with UnCRtainTS is not controlled, and every uncontrolled factor favours the proposed model except the bands

**Why it matters.** The released UnCRtainTS and U-TAE weights differ from the proposed model in six ways (`5_setup.tex:14–19`):
- the training sampler;
- target-date information;
- cloud masks;
- the perceptual loss;
- 224× capacity;
- 13 vs. 4 bands.

Five of these favour the proposed model. The most damaging is the **training sampler**:
- The baselines were trained where the target can be an input, so they learned to copy the clearest input.
- Under the paper's protocol they are evaluated off their training distribution.
- That is precisely where they fail most: far targets, where copying a January input is wrong. Compare `by_gap[3]` (61–120 d): UnCRtainTS reaches 21.20 dB, only 1.4 dB above copying the least-cloudy input (19.83 dB), while ours reaches 24.81 dB.

The paper lists "training pairs drawn at any gap" as a candidate cause (`6_results.tex:119`) but runs no test. A "tie" against a mis-trained, information-poor baseline is weak evidence that the backbone is competitive. The far-target "lead" could vanish with a retrained baseline.

**What would resolve it.** Retrain UnCRtainTS (0.6 M parameters) under the paper's training sampler, on the four 10 m bands:
- (a) without date information;
- (b) with Δd_k and doy\* injected into its date encoding, ideally with masks.

This is already a `\TODO` (`7_conclusion.tex:22`). I consider it **required**, not "should":
- it is the cheapest experiment in the TODO list per unit of decision value;
- it decides whether the far-target paragraph and the abstract's sentence on it survive.

If the retrain cannot be done, demote the UnCRtainTS comparison to a "re-scoring of released weights under the corrected protocol". Present it as part of the audit, not as a method comparison, and drop the far-target sentence from the abstract.

**Cost:**
- Page: two Table 1 rows plus about 4 lines of text (≈ 6 lines). Offset by cut C3 or C4 in the ledger below.
- Compute: about 1 V100-day per variant (meta-review round 1 estimate), so about 2 days.

---

### M3. Checkpoint selection, seeds and test-set reuse

**Why it matters.** The headline fusion gain depends on the checkpoint rule, and the paper does not say why the validation set fails:
- **Rule sensitivity.**
  - Main rule (seed 42 best-val, seed 1 epoch 100): +1.76 dB.
  - Best-val for both seeds: +1.04 [+0.65, +1.46] (`ckpt.bestval_gain`).
  - Seed 1 best-val alone: **+0.22 dB** (27.94 − 27.72; `ckpt.full_s1_bestval_psnr`, `ckpt.v1_s1_bestval_psnr`).

  The ± in Table 1 is half the seed difference (n = 2). The "0.28 dB that separates our two seeds" (`6_results.tex:136`) compares epoch 60 with epoch 100, so seed and checkpoint effects are confounded.
- **The validation set is not representative of test.**
  - `tables/paste.tex` (generated, not included in the paper): at D = 30 days, **69%** is pasted on validation against **24%** on test (`numbers.json: paste_D30_r0.val_pasted = 0.692`, `test_pasted = 0.242`). Validation is dominated by near-in-time clear observations, the regime where the model is weakest relative to copying.
  - This explains why validation PSNR peaks at epoch 10: copying-like behaviour is learned early.
  - It also explains why paste-back helps more on validation (+3.5 dB) than on test.
  - The authors' own experiment notes also flag one validation ROI (europa/ROIs1868/17) whose targets have a mean reflectance of about 0.43 (snow or missed cloud).

  None of this is in the paper.
- **Test-informed choices.**
  - α = 0.8: a uniform loss was reverted after it scored lower on *test* despite higher validation (comment at `configs/sen12mscrts.yaml:13–15`).
  - N = 3 steps: 29.10 vs. 29.07 dB, chosen on test (`tables/steps.tex`).
  - The "epoch 100" rule is justified by test scores (`5_setup.tex:33`).

  Each is small, but together they make "we report epoch 100" look post hoc.

**What would resolve it:**
1. Finish the seed-42 epoch-100 retrain (pending), so every row has one rule.
2. Add a **third seed** for the single-composite and full models. With n = 2 there is no uncertainty to report; three seeds give a minimal spread.
3. In Sec. 5, add two sentences:
   - "The five validation ROIs are dominated by near-in-time clear observations (69% of pixels pasted at D = 30 d vs. 24% on test), so validation PSNR rewards copying and is a poor selector; we therefore fix the last epoch for all runs, a rule set before the final runs."
   - The α and N choices: "inherited from the single-date model / chosen on test; differences ≤ 0.03 dB."
4. Report the α = 0.5 replicate (`ckpt.alpha05_gain` = +1.71 dB) in one clause. It shows the gain does not depend on α.

**Cost:**
- Page: about +3 lines in Sec. 5. The red TODO there (3 lines) disappears.
- Compute: seed 42 is already running; a third seed for two models is 8–10 V100-days. If the third seed is infeasible, say so in the limitations and drop the ± notation, which suggests an uncertainty it does not carry.

---

### M4. Remote-sensing soundness: cloud masks, shadows, snow and the targets themselves

The audit is careful about *sampling*, but much less careful about the *reference images* themselves.

1. **The s2cloudless settings are tuned for coarse resolution but applied at 10 m.**
   - Averaging window 4 and dilation 2 (`3_protocol.tex:9`) are 40 m and 20 m footprints at 10 m.
   - As far as I recall, the s2cloudless README recommends much larger values at 10 m (on the order of 22 and 11 pixels). Please verify.
   - The paper notes thin edges are unmasked (`3_protocol.tex:10`), but the consequences reach every part of the method:
     - "never observed" (M) is under-estimated;
     - "observed" pixels include haze and cloud edges;
     - the attention bias log c (`4_method.tex:64`) treats hazy pixels as clear;
     - the "least cloudy" target can carry undetected thin cloud.
2. **Cloud shadows are not masked anywhere** (`3_protocol.tex:10`, `7_conclusion.tex:21`):
   - in the inputs, they enter as "clear" evidence with a strong attention weight;
   - in the targets, they enter the metrics.

   Shadows are as large as the clouds that cast them. For a paper whose title is about trusting dates by cloud mask, an unknown shadow rate is a significant gap.
3. **Snow vs. cloud.**
   - `results/protocol/snow_per_patch.csv` shows ≥ 5% NDSI-snow in some input on **1,389** patches when *all* pixels are counted. Only **448** remain when restricted to pixels s2cloudless calls clear (*reviewer computation*; columns `max_input_snow` vs. `max_input_clear_snow`).
   - So in about 940 patches, NDSI-snow pixels fall inside the cloud mask. Either s2cloudless flags snow as cloud, or NDSI flags ice cloud as snow.
   - Either way, the mask that drives the attention bias and the composite confuses snow and cloud on a quarter of the test set. This is a plausible *mechanism* for "our network erases snow": snowy pixels flagged cloudy get down-weighted by the bias, and the composite skips them.
   - The paper attributes erasure to the benchmark's snow-free targets (`6_results.tex:111`) without testing this alternative.
   - **The claim "it would erase real snow as readily" can be tested now.** On the 46 test targets with > 5% snow (*reviewer computation* from the per-patch CSVs of Table 1 and `snow_per_patch.csv: target_snow`):

     | Method | PSNR on the 46 snowy targets |
     |---|---|
     | Ours (two-seed mean) | 22.76 dB |
     | Single composite | 21.81 dB |
     | UnCRtainTS | 23.02 dB |
     | Copying the least-cloudy input | 24.06 dB |

     Where the inputs also show snow (n = 23), the least-cloudy input reaches 25.94, UnCRtainTS 25.18 and ours 24.43. This is consistent with snow erasure, but 32 of the 46 targets come from one ROI (E. Asia 1868/119), so it is suggestive at best.

     PSNR is not a snow metric. The outputs have no SWIR band, so NDSI cannot be computed on predictions; a visible-band proxy (for example B3 > 0.3 and NDVI < 0.1) would give snow recall.
   - Also, the abstract's "on 12% of patches the inputs show snow that the targets do not" (`0_abstract.tex:6`) is inexact: **23 of the 448** patches have a snowy target (*reviewer computation*).
4. **The radiometric level is L1C top-of-atmosphere.** This is the dataset's choice, and correctly stated (`3_protocol.tex:6`). Its implications are not discussed:
   - L1C reflectance normalises by the cosine of the solar zenith angle, but not for atmospheric path radiance (larger at January's high zenith angles, especially in B2), BRDF, or **topographic illumination**.
   - Between January–February inputs and April–July targets at 40–49°N, terrain shading changes strongly. Europe 1970/20 is a mountainous Serbian ROI (43.9°N, 20.0°E; `roi_location.csv`).
   - Part of the "far-target" task is therefore radiometric re-illumination, not surface prediction. The day-of-year conditioning can learn this without learning any phenology.
   - **Fix:** one limitation sentence. Optionally, a brightness-normalised score for far targets (per-patch gain/offset-matched PSNR) to separate level from structure. SAM is already scale-invariant; your SAM lead (−1.9°) is therefore informative and worth one sentence.
5. **Multi-temporal co-registration.**
   - The 2018 L1C products predate the GRI-based geometric refinement, so inter-date misregistration on the order of a pixel at 10 m is plausible. Pixel-level copying (paste-back, observed pixels) is penalised by any shift, and blur is rewarded.
   - This may explain part of why paste-back gains only +0.19 dB on test, and why UnCRtainTS's smooth outputs score well on observed pixels.
   - A phase-correlation estimate of inter-date shifts on clear pairs is cheap (CPU, about 1 h). One sentence would settle it.
6. **The targets' own cloud.**
   - 10.3% of targets contain masked cloud and 2.0% have > 1% (manifest `target_coverage`). These pixels are scored.
   - **Fix:** report the headline differences after excluding the 2% of patches with > 1% target cloud. This is CSV-only, so it costs one clause.
7. **Phenology and the temporal gap are confounded with climate and ROI.**
   - The four ROIs with ≤ 1% far targets, where UnCRtainTS wins by 0.8–5.0 dB, are (`roi_location.csv`):
     - Africa 2017/32: Eastern Cape, 34°S, semi-arid;
     - America 1158/106: the Mojave Desert, 35°N;
     - America 1970/132: the Argentine Pampas, 34°S;
     - "E. Asia" 1868/73: **northern Queensland, Australia**, 18°S.
   - The three far-dominated ROIs where the model wins are all European, with cloudy winters.
   - The near/far split is therefore largely a split between climates where January–February has clear dates (dry season, southern summer, desert) and climates where it does not. The tie-break amplifies this: with many tied clear dates, the sampler's "earliest" pick lands in January.
   - "The far-target lead holds across ROIs" (`7_conclusion.tex:6`) means, concretely, "across European and Marmara winter-cloud ROIs".
   - The 61–120-day bin is the hardest for every method (Fig. 3a; `by_gap[3]`: UnCRtainTS 21.2, ours 24.8 dB). That is the March–May green-up and snow-melt window at these latitudes, and it is phenology. Name it.
8. **The geography is stated incorrectly.**
   - `3_protocol.tex:5` says the test ROIs "lie between 18°S and 49°N". **The southernmost lie at 34°S**: Africa 2017/32 at −33.6° and America 1970/132 at −34.3° (`roi_location.csv`; Table 2 itself prints "34S").
   - The same sentence says the 53 ROIs are "in Africa, the Americas, Asia and Europe", but at least one test ROI is in Australia. The archive's folder name `asiaEast` is not a location.
   - `3_protocol.tex:28` says "summer for the southern ROIs": at 18°S, January–February is the tropical wet season.
   - The round-2 numbers audit (item 16) stated "there is no Oceania"; the GeoTIFF transforms say otherwise.
9. **SAR.**
   - The SAR is GRD at 10 m, without speckle filtering, clipped to [−25, 0] dB for both polarisations (`3_protocol.tex:8`).
   - VH over calm water, smooth bare soil and wet snow often falls below −25 dB, so clipping saturates exactly the surfaces relevant to snow and floods. If I recall correctly, DSen2-CR used a lower VH bound; please check and state the choice.
   - Not stated:
     - the orbit direction and incidence-angle mix;
     - the S1–S2 acquisition offset within each pair;
     - terrain correction.
   - **Target-date SAR is not used** (`4_method.tex:9`), with no reason given. This is the first question an RS reviewer will ask about a model that must predict a June surface from January inputs: C-band backscatter at the target date carries crop-growth and soil-moisture state, and Sentinel-1 acquired it.
   - `results/ts_tsar/` suggests a target-date-SAR run exists (legacy split). One sentence reporting it, with its caveat, or a reason for excluding target SAR, pre-empts the question.
   - **The planned probe (a), SAR replaced by its spatial mean, is adequate to show *reliance* on SAR spatial structure, but not *benefit*:** a model trained without SAR might do as well. Word the result as "the trained network relies on SAR structure (−x dB when removed)", not "SAR contributes x dB".

**What would resolve M4:**
- Correct the latitude range and region naming. In Table 2, label the ROI "Australia 1868/73 (archive: asiaEast)".
- Add one paragraph of "reference-image quality" to Sec. 3:
  - (a) a visual audit of about 100 random targets for missed cloud, haze and shadow, reported as rates; or a second cloud/shadow detector, for example a CloudSEN12-trained model, on the targets;
  - (b) the snow-inside-mask count (1,389 vs. 448);
  - (c) the headline after excluding target-cloudy patches.
- Replace the snow speculation with the snowy-target numbers and their caveat.
- Add one sentence on L1C radiometry and illumination.
- Add one sentence on the climate structure of the near/far split.
- Add one sentence on target-date SAR.

**Cost:**
- Page: about +10 lines. Offset by cuts C1 and C5.
- Compute: the visual audit is about 2 person-hours, or about 1 GPU-hour for a second detector. Everything else is CSV-only or about 1 CPU-hour.

---

### M5. The two inferential procedures disagree, and the stratified tests include near-empty strata

**Why it matters.** The paper pairs a **patch-weighted** ROI bootstrap interval with an **unweighted** ROI-mean sign-flip test (`5_setup.tex:25`). These test different estimands, and in this paper they often disagree in sign of significance:

| Comparison (source: `numbers.json`) | Bootstrap 95% interval | Sign-flip p | ROIs ahead |
|---|---|---|---|
| Never-observed vs. UnCRtainTS (`diff_full_unc_psnr_cloud`) | [+0.02, +2.52] | 0.33 | 8/13 |
| Observed, near, vs. UnCRtainTS (`diff_full_unc_psnr_obs_near`) | [−3.03, −0.03] | 0.69 | 3/13 |
| Fully observed patches (`by_never[0]`) | [−4.25, −0.07] | 0.60 | 3/8 |
| Single composite vs. UnCRtainTS, far (`diff_v1_unc_psnr_far`) | [+0.51, +3.24] | 0.37 | n/a |

In the stratified analyses, ROIs with a handful of patches get full weight in the sign-flip test. The far stratum includes ROIs with 1 and 3 patches; the near stratum includes Europe 2017/103 with 20.

There are other problems:
- Stratified tests are many (gap bins × pixel sets × snow × metrics), with no multiplicity control or "exploratory" label.
- The far-target p = 0.04 behind the abstract's "7 of 11 regions" (`6_results.tex:116`) would not survive a Holm correction across even the two gap strata, let alone all the strata the paper reports.
- ROI-level resampling assumes ROIs are independent. W. Asia 1868/100 and Europe 2017/108 are **about 90 km apart** in the Marmara region (`roi_location.csv`), share a weather regime, and both show large gains (+3.86, +2.58 dB).

**What would resolve it:**
1. Declare one **primary** analysis: the overall comparisons in Table 1 plus the fusion ablation. Label the stratified analyses *exploratory*.
2. Make the test and the interval estimate **the same statistic**. Two options:
   - a sign-flip permutation test on the patch-weighted mean, flipping whole ROIs;
   - or both interval and test on the ROI-unweighted mean.

   Report the other one only in the supplement.
3. In stratified tests, include only ROIs with ≥ 20 patches in the stratum, and state the rule.
4. Add one sentence acknowledging the Marmara pair, and give the far-target result with the two pooled as one cluster.

The meaning of "tie" and "lead" in the text should follow the primary statistic only.

**Cost:**
- Page: about +3 lines in Sec. 5, offset by removing duplicated p-values from the prose.
- Compute: CSV-only, minutes.

---

### M6. The design claims (cloud-aware bias, null token, per-pixel scale, bridge) are probed, not ablated, and the title rests on them

**Why it matters.**
- `2_related.tex:15` claims three differences from prior temporal attention: per-pixel at three scales, a clear-fraction bias, and a null token. None is ablated by retraining.
- The pending probes (b: bias removed; c: null token removed) are test-time interventions on a network trained *with* them. If removing the bias collapses PSNR (round-2 smoke test: to about 9 dB on 8 patches), that shows dependence, not that the bias helps.
- The same holds for the bridge: ~93% of training draws have α_t ≤ 0.9 (from Eq. 1 with t ~ U[0.02, 1]; α_t > 0.9 needs t > 0.936). The paper's own argument says the target is algebraically recoverable from the input at every t < 1 (`4_method.tex:34`). Most training signal is therefore spent on an easier inversion problem. The t ≡ 1 run (TODO) is the right control.

**Is the plan adequate?**
- For a workshop paper, test-time probes plus **attention statistics** are an acceptable minimum, *if* worded as reliance.
- The attention statistics cost under an hour and directly support the title:
  - mean null-token weight as a function of never-observed share;
  - the share of attention on the clearest date and on the nearest date;
  - a 2-row panel of attention maps for one Fig. 2 example.

  They are missing from the plan.
- Probe (b) should also include "feed all-clear masks to the bias *and* the date encoder". Otherwise the network can still read the mask from the date encoder's input channel.

**What would resolve it:**
- The probes, worded as reliance.
- Attention statistics in 3–4 lines.
- The t ≡ 1 row in Table 3.
- If any of these fail, adjust the title (see the title suggestion under the questions to the authors).

**Cost:**
- Page: about 6 lines for the probe paragraph (already planned) plus about 3 lines of attention statistics. The Table 3 row is about 1 line.
- Compute: probes about 1 h each; attention statistics under 1 h; t ≡ 1 run 4–5 V100-days.

---

### M7. Format, page limit and reporting conventions against comparable papers

**Page limit (required).** The main text **runs onto page 9**: the conclusion ends on PDF p. 9, lines 550–553, above the references. CVPR-family rules count everything before the references, and over-length papers can be rejected without review. Today the draft is about 4 lines over, before any planned addition (probe paragraph, BAP row). The `\TODO` boxes now occupy about 11 lines that will be replaced by results, not freed.

**Conventions compared with UnCRtainTS (CVPRW 2023), SEN12MS-CR-TS (TGRS 2022) and DSen2-CR (ISPRS 2020).** These are conventions I expect from papers of this type; I have not re-checked every cell against each paper.

| Convention | Typical in these papers | This draft | Request |
|---|---|---|---|
| Study area / data description | Dataset section with ROI distribution (SEN12MS-CR-TS has a world map), sensor levels, preprocessing | Good data paragraph (`3_protocol.tex:4–10`); latitude in Table 2; **latitude range wrong; one ROI mislabelled by continent** | Fix (M4.8); add longitude and climate class to Table 2 (replace "lat." with "lat/lon", or a Köppen letter); map in supplement |
| Per-region results | Rare; usually per cloud-cover bin | Per-ROI table with far/never/snow columns | **Better than the norm**; keep |
| Error metric | MAE and/or RMSE alongside PSNR/SSIM/SAM (UnCRtainTS and DSen2-CR report RMSE/MAE) | No MAE/RMSE, although `mae` is in the CSVs | Swap Table 1's "Params" column for RMSE or MAE. Params are already in `5_setup.tex:19` and `4_method.tex:48`, so this is page-neutral |
| Metric definitions | Formulas or exact settings | PSNR range 1, SSIM σ = 1.5, SAM in degrees, LPIPS mapping: good | Add that PSNR is the mean of per-patch PSNR on clipped [0, 1] TOA reflectance (most values < 0.4), and that never-observed/observed PSNR is averaged only over patches where the set is non-empty, with the n for each |
| Qualitative figure | RGB with stated stretch; often a false-colour or NIR panel; failure cases | Failure case present (good). **Stretch not stated**: from `render_samples.py`, each patch is stretched 1st–99th percentile of the target's RGB. **SAR panel shows only input t₁** as R = VV, G = mean, B = VH (`train/evaluate.py:173–178`), but is labelled "SAR (VV, VH)". No NIR/false colour, although B8 is predicted. No cloud masks shown, in a paper about trusting dates by mask | Add stretch, SAR date and mapping to the caption (one line); overlay mask contours on the inputs; false-colour (B8-B4-B3) panels in the supplement |
| Sequence length | UnCRtainTS and SEN12MS-CR-TS vary T | T = 3 only | Test-time T = 2, 4, 5 needs no retraining with attention over dates; one sentence |
| Complexity | Params, often time | Params only; time/FLOPs TODO | As planned |
| Reproducibility statement | Code link (UnCRtainTS, DSen2-CR) | Only "We release the frozen test dates" | Three lines: code, checkpoints, manifest, per-patch CSVs, the generating script, compute budget (V100-days per run) |
| Venue header | Workshop kit | "CVPR 2027 Submission"; `main.tex:36` author block is overridden by the review style | Use the EarthVision workshop header if the 2027 kit provides one |

**Cost:**
- Page: the caption line, the reproducibility statement (3 lines) and the metric note (2 lines) total about 6 lines, plus at least 4 lines to get back within 8 pages.
- Compute: none.

---

### Page-budget ledger (every addition paired with a cut)

The main text must lose at least 4 lines just to fit. One column holds about 58 lines.

| Addition requested | Lines | Paired cut | Lines saved |
|---|---|---|---|
| Fix the overflow | — | C1: merge "Sampling" and "What the bridge does and does not do" (`4_method.tex:28–37`) into 4 lines; keep the 1/3/10-step numbers in a clause | ≈ 9 |
| 2×2 near/far × observed/never table (M1) | +4 | C2: replace `6_results.tex:114–126` prose with the table and two sentences | ≈ 8 |
| UnCRtainTS retrain rows and text (M2) | +6 | C3: merge "What SEN12MS-CR-TS measures" (`7_conclusion.tex:4–7`) with the Conclusion; both restate Sec. 3 | ≈ 8 |
| Val-composition and rule sentences (M3) | +3 | Delete the Sec. 5 TODO (3 lines) when seed 42 lands | 3 |
| Reference-image quality paragraph, L1C, climate and target-SAR sentences (M4) | +10 | C4: Limitations (`7_conclusion.tex:15–21`) repeats the five baseline differences of `5_setup.tex:14–19`; replace them with "(Sec. 5)"; C5: shorten the Fig. 1 caption (6 → 3 lines; it repeats Secs. 4.3–4.4) and reduce the figure height by about 15% | ≈ 6 + ≈ 6 |
| Statistics definition (M5) | +3 | C6: drop the LPIPS BGR-training sentence (`4_method.tex:85`) to the supplement; keep "LPIPS is evaluated in RGB order" | ≈ 2 |
| Attention statistics (M6) | +3 | C7: halve the "Diffusion and bridges" related-work paragraph (`2_related.tex:18–20`) | ≈ 3 |
| Probe paragraph (planned) | +6 | Delete the two TODOs in Sec. 6.3 and Sec. 7 (6 lines) | 6 |
| Reproducibility and metric notes (M7) | +5 | C8: shorten contribution bullet 3 (`1_intro.tex:41`), which repeats the abstract; C9: shorten finding (iv)'s legacy-run sentence (`3_protocol.tex:34`) | ≈ 3 + ≈ 2 |
| RMSE column | 0 | Replace the Params column (stated in text) | 0 |
| **Total** | **≈ +40** | | **≈ +56** |

This leaves about 12 lines of slack for the BAP row and its sentence.

---

## Minor concerns

- **m1. The planned nearest-clear (BAP) baseline is a straw man on never-observed pixels.**
  - The uncommitted `nearest_clear()` in `scripts/protocol_manifest.py` fills pixels cloudy on every date with the *mean of the cloudy inputs*, i.e. cloud reflectance. That is why the composite scores 13.1 dB there.
  - Either fill them with a cheap spatial estimate (the per-band median of the patch's clear pixels, or nearest-neighbour inpainting), or report the BAP baseline on observed pixels only.
  - As planned, it answers "does the network beat an analyst's composite?" only on observed pixels.
- **m2. The frozen targets are a CPU accident, not a rule.**
  - The frozen target equals the earliest tied date (the sampler's documented intent) on only **73.2%** of patches (manifest `target_date == target_date_first_tied`; *reviewer computation*; also noted in round-2 audit item 21).
  - Releasing the manifest is right. Also define the rule in code (`np.argsort(..., kind="stable")`) and report the headline under that rule in the supplement, so the protocol does not depend on a CSV.
- **m3. "Observed" is misleading for far targets.**
  - A pixel seen clear 150 days before the target is not "observed" in any useful sense.
  - Rename it to "seen clear in some input" (Table 1: "seen"), or always cross it with the gap (the 2×2 of M1).
- **m4. Training/test input distribution.**
  - Training inputs have ≥ 10% cloud whenever possible, and 20.4% of test patches have an input within 10 days of the target (manifest).
  - A `train_min_input_cov: 0` run (round-1 "should") would test the explanation in `6_results.tex:124`. If it is not run, keep "plausibly".
- **m5. LPIPS on dark TOA reflectance.**
  - Mapping [0, 1] linearly to [−1, 1] feeds AlexNet images that are mostly in [−1, −0.4]. That is far from its training distribution.
  - Add one clause, and preferably a perceptual or structural score not used in training (DISTS, or gradient-magnitude similarity).
  - **NDVI MAE** (B4 and B8 are predicted) is the EO-relevant check that EarthVision readers ask for, and it needs only one evaluation pass that saves predictions (about 2 h).
- **m6. Fig. 3a has no intervals.** Add ROI-bootstrap bands, or at least error bars for "ours" and UnCRtainTS. The 16–30 d bin rests on 5 ROIs (`by_gap[1]`).
- **m7. Fig. 3b colours.** Orange (UnCRtainTS in 3a) and yellow-orange (paste-back) are hard to tell apart in print and for colour-blind readers. The paste-back series adds little outside the 0% bin; consider dropping it.
- **m8. Fig. 2 selection.**
  - Rows 1–3 are at the 83rd–93rd percentile of gain: honest, but three favourable examples to one failure.
  - Add one median example, or state the selection rule as a percentile choice made before looking.
  - Row 1's ROI is the Queensland one; its label "E. Asia 73" will confuse readers.
- **m9. Initialisation wording.** `4_method.tex:68`, "so training starts from the single-composite model", reads as a warm start. The weights are not copied (round-2 audit item 26, still open).
- **m10. Validation sampling steps.** Validation uses 5 sampling steps and test uses 3 (`5_setup.tex:29`); say why, or align them.
- **m11. ROI-weighted vs. patch-weighted means.** State in the Table 1 caption that means are patch-weighted. ROIs range from 238 to 345 patches (`numbers.json: per_roi[*].n`), so Europe ROIs weigh more.
- **m12. Capacity confound.** A 129 M backbone against 0.6 M baselines (`7_conclusion.tex:12`). One reduced-backbone run (for example 4 bottleneck blocks instead of 28) would show whether the temporal gain survives at lower capacity. It is optional for a workshop, but expect the question.
- **m13. Related work, missing pieces:**
  - cloud and shadow mask validation (CMIX, Skakun et al., RSE 2022; Baetens et al., Remote Sens. 2019; CloudSEN12, Aybar et al., Sci. Data 2022), which supports M4;
  - classical spatio-temporal gap filling (e.g. Gerber et al., TGRS 2018), the natural baseline family for the far-target task;
  - spatial cross-validation in EO (e.g. Roberts et al., Ecography 2017; Ploton et al., Nat. Commun. 2020), which supports the ROI-level statistics.
- **m14. Bibliography.** It still carries `% UNCHECKED` markers (`refs.bib:242`, `:319`, `:330`). My spot check found no wrong venue or year among them, but verify pages and volumes.
- **m15. Repeated sentence.** "Results from different papers on this benchmark are comparable only if they share their test samples" appears at `1_intro.tex:34` and `3_protocol.tex:43`. Keep one.
- **m16. The training sampler is unspecified** about whether training targets also tie and how they are broken (`5_setup.tex:5`: "a random date with less than 0.1% cloud"). One clause.
- **m17. The targets are by construction the clearest dates.** The dates users most need reconstructed are cloudy-season dates, for which no reference exists. This is a limitation of every benchmark of this kind; one sentence in "Implications for use".

---

## "Why this / why not that" questions to the authors

For each question: is the answer in the paper now?

1. **Why SEN12MS-CR-TS only, and not AllClear or Sen2_MTC?** Not answered. One sentence: the audit is specific to this benchmark, and AllClear's sampling differs.
2. **Why T = 3 only?** Attention over dates handles any T at test time without retraining. Not answered.
3. **Why four bands?** Partly answered: "four 10 m bands" in the abstract, and the limitations mention SWIR. Snow and haze need SWIR and cirrus (B10); say why the 20 m bands were not used as *inputs* even if only the 10 m bands are predicted.
4. **Why not target-date SAR,** which is operationally available and is the information a far-target prediction most needs? Not answered (`4_method.tex:9` only states it).
5. **Why keep the first-T (January–February) sampler at all,** once it is known to be unrepresentative? The answer, comparability, is implicit; target exclusion already breaks comparability. State it, and consider a "nearest-T dates around the target" protocol as a secondary, operational evaluation (inference only, a few GPU-hours).
6. **Why freeze a CPU-dependent selection** rather than a code-defined stable rule? Not answered (m2).
7. **Why s2cloudless at UnCRtainTS settings, no shadow mask, and target-cloudy pixels in the metrics?** Settings: "as in UnCRtainTS". Shadows and target cloud: acknowledged but not quantified (M4).
8. **Why PSNR on range 1, with no RMSE/MAE?** Not answered (M7).
9. **Why LPIPS, trained on ImageNet RGB, as both a training loss and a headline metric on TOA reflectance?** Partly answered: the "by construction" caveat. No independent perceptual or EO metric.
10. **Why a 129 M backbone with a Vision Mamba bottleneck?** Not answered. "Inherited from the single-date model (DB-CR-style)" would do.
11. **How were α = 0.8, λ = 0.1, σ = 3 and N = 3 chosen: on validation or test?** Not answered (M3).
12. **Why keep the bridge formulation?** Answered honestly ("how all our networks were trained", `4_method.tex:37`). The t ≡ 1 row is needed to show it is harmless.
13. **Why "never observed" from input masks only, and "observed" regardless of gap?** Not answered (m3).
14. **Why 60 days?** Not answered. Fig. 3a shows the bins; one clause saying the conclusions hold at 30 and 90 days would suffice.
15. **Why do the interval and the p-value use different estimands?** Not answered (M5).
16. **Why select checkpoints on the official five validation ROIs** when their composition differs from test (69% vs. 24% pasted at D = 30)? Not answered (M3).
17. **Why the released single-model UnCRtainTS (diagonal_1)** rather than its ensemble, whose checkpoints are also released? Not answered.
18. **Why no downstream or EO-relevant evaluation (NDVI error, land-cover agreement)?** The repository already has a frozen land-cover judge. Not answered.
19. **What does the null token learn,** given it receives W_e e (date and bridge conditioning)? Not answered (M6).
20. **Is the title right?** If the probes and attention statistics support it, keep "Cloud-Aware Temporal Attention". "Which Date to Trust?" needs the attention statistics. If the UnCRtainTS retrain is not done, consider leading with the audit: "What Does SEN12MS-CR-TS Measure? A Protocol Audit and Cloud-Aware Temporal Attention for SAR–Optical Cloud Removal".

---

## Line-level edits

Each edit gives the file and line, the quoted text, and the suggested text.

1. **`sec/0_abstract.tex:4`** (garden-path sentence: "give X Y").
   - Quoted: "We give a SAR--optical restoration network for the four 10\,m bands a shared per-date encoder and per-pixel attention over dates, biased by where each date is cloudy."
   - Suggested: "We add a shared per-date encoder and per-pixel attention over the dates, biased by where each date is cloudy, to a SAR--optical restoration network for the four 10\,m bands that otherwise sees one composite of the dates."

2. **`sec/0_abstract.tex:5`**
   - Quoted: "On SEN12MS-CR-TS this adds 1.8\dB PSNR (95\% interval 1.2 to 2.3) to the same backbone fed a composite of the dates, on all 13 test regions."
   - Suggested: "On SEN12MS-CR-TS this adds 1.8\dB PSNR (95\% interval 1.2 to 2.3; 1.0\dB if both seeds use best-validation checkpoints) on all 13 test ROIs; against stacking the same dates as channels, the attention adds 1.1\dB, all of it on targets with an input within 60 days."

3. **`sec/0_abstract.tex:6`**
   - Quoted: "and on 12\% of patches the inputs show snow that the targets do not."
   - Suggested: "and on 12\% of patches the inputs show snow, while 1\% of targets do."

4. **`sec/0_abstract.tex:8`**
   - Quoted: "It leads by 3.2\dB on targets more than 60 days away (7 of 11 regions), also without snow, and its overall mean rests on one snowy region where it erases snow that UnCRtainTS keeps."
   - Suggested: "On targets more than 60 days from every input it leads by 3.2\dB, but so does, by 1.7\dB, the same backbone without temporal attention or date information; the overall mean rests on one snowy ROI where our networks erase snow that UnCRtainTS keeps."
   - If the UnCRtainTS retrain lands, replace this sentence with its result.

5. **`sec/1_intro.tex:18`**
   - Quoted: "Monitoring crops, forests and floods needs the surface at particular dates, so the gaps must be filled."
   - Suggested: "Monitoring crops and forests needs the surface at particular dates, so the gaps must be filled." (Floods are the change that earlier dates cannot show.)

6. **`sec/1_intro.tex:30`** (broken syntax).
   - Quoted: "we give a SAR--optical restoration network that sees a composite a temporal branch:"
   - Suggested: "we add a temporal branch to a SAR--optical restoration network that sees a composite:"

7. **`sec/1_intro.tex:34–35`** (duplicate "therefore").
   - Quoted: "Results from different papers on this benchmark are therefore comparable only if they share their test samples. We therefore evaluate under a protocol…"
   - Suggested: "Results from different papers on this benchmark are comparable only if they share their test samples, so we evaluate under a protocol…" Also delete the repeat at `3_protocol.tex:43`.

8. **`sec/1_intro.tex:39`**
   - Quoted: "and beats stacking the same dates as channels by 1.1\dB, most for targets with a nearby input."
   - Suggested: "and beats stacking the same dates as channels by 1.1\dB (one seed): by 2.2\dB for targets with an input within 60 days, while trailing it by 1.0\dB for farther targets."

9. **`sec/1_intro.tex:41`** (repeats the abstract).
   - Quoted: "Our model ties UnCRtainTS overall. It leads on targets more than 60 days from every input, also without snow, while near in time neither model is reliably better; one snowy ROI, where our networks erase snow that UnCRtainTS keeps, decides the overall mean."
   - Suggested: "Our model ties UnCRtainTS overall; the stratification shows where each wins and that one snowy ROI decides the mean."

10. **`sec/2_related.tex:16`**
    - Quoted: "our attention is a learned, SAR-informed version of this choice."
    - Suggested: "our attention learns a similar per-pixel choice, and we compare with a nearest-in-time clear-pixel composite (Tab. 1)."

11. **`sec/3_protocol.tex:5`** (factual error).
    - Quoted: "contains 53 regions of interest (ROIs) in Africa, the Americas, Asia and Europe; the 13 test ROIs lie between 18$^\circ$S and 49$^\circ$N, three of them in the southern hemisphere."
    - Suggested: "contains 53 regions of interest (ROIs), filed under Africa, America, East Asia, West Asia and Europe; the 13 test ROIs lie between 34$^\circ$S and 49$^\circ$N, three in the southern hemisphere, one of which (filed as E.\,Asia 1868/73) is in northern Queensland, Australia."

12. **`sec/3_protocol.tex:10`**
    - Quoted: "and shadows are not masked; 10\% of test targets contain some masked cloud and 2\% more than 1\%."
    - Suggested: add "excluding these 2\% changes the headline differences by at most X\dB; a visual check of 100 random targets finds Y\% with visible shadow or haze."

13. **`sec/3_protocol.tex:23`**
    - Quoted: "commented as the earliest such date, but NumPy's default sort is not stable"
    - Suggested: add after the sentence: "(our frozen targets are the earliest tied date on 73\% of patches; \texttt{kind="stable"} makes the rule CPU-independent)."

14. **`sec/3_protocol.tex:28`**
    - Quoted: "(summer for the southern ROIs)"
    - Suggested: "(summer at the two ROIs at 34$^\circ$S, the wet season at 18$^\circ$S)"

15. **`sec/3_protocol.tex:37`**
    - Quoted: "while only 46 targets have more than 5\% snow"
    - Suggested: "while only 46 targets have more than 5\% snow (23 of them within these 448); s2cloudless also masks NDSI-snow pixels as cloud: counting masked pixels, 1{,}389 patches show input snow."

16. **`sec/4_method.tex:9`**
    - Quoted: "The target's own SAR is not used."
    - Suggested: "The target's own SAR is not used, as in UnCRtainTS; [one clause with the reason or the result of the target-SAR run]."

17. **`sec/4_method.tex:28–37`** (cut C1). Replace the two paragraphs with:
    - "We sample with $N{=}3$ steps (Appendix). Because no noise is added and $x_1$ is an input, $x_0=(x_t-\alpha_t x_1)/(1-\alpha_t)$ for any $t<1$: only the first step infers anything, and one, three and ten steps score 29.07, 29.10 and 28.83\dB (seed 42). At inference the model is a single forward pass regressing $x_0$; we keep the bridge only because all our networks were trained with it."

18. **`sec/4_method.tex:68`**
    - Quoted: "so training starts from the single-composite model."
    - Suggested: "so at initialisation the temporal branch outputs zero and the network computes what the single-composite architecture computes (weights are not copied from it)."

19. **`sec/4_method.tex:85`** (cut C6).
    - Quoted: "These enter the network in blue--green--red order, the reverse of the RGB order LPIPS was trained on; we keep this order in training so that all runs share one loss, and evaluate LPIPS in RGB order (\cref{sec:setup})."
    - Suggested: "(Training feeds them in B2--B3--B4 order; evaluation uses RGB order, \cref{sec:setup}.)"

20. **`sec/5_setup.tex:25`**
    - Quoted: "intervals for differences are 95\% percentile intervals of a paired bootstrap over the 13 test ROIs … and an exact two-sided sign-flip $p$-value on the per-ROI mean differences."
    - Suggested: "We test and estimate the same statistic, the patch-weighted mean difference: 95\% intervals from a paired bootstrap over ROIs, and $p$ from an exact sign-flip test that flips whole ROIs. Stratified analyses include only ROIs with $\ge$20 patches in the stratum and are exploratory."

21. **`sec/5_setup.tex:33`**
    - Quoted: "Validation PSNR proved a poor selector: for seed 1 it peaked at epochs 10 (temporal) and 44 (single composite), which score 27.94 and 27.72\dB on test."
    - Suggested: "Validation PSNR is a poor selector because the five validation ROIs are dominated by near-in-time clear observations (69\% of pixels within 30 days, against 24\% on test), which rewards copying; we therefore use the last epoch for every run."

22. **`sec/6_results.tex:28–30`** (Fig. 2 caption). Add:
    - "RGB = B4, B3, B2, stretched linearly between the 1st and 99th percentiles of the target's RGB (inputs up to their own 99th percentile); SAR shows input $t_1$ as R\,=\,VV, G\,=\,mean, B\,=\,VH. Row 1's ROI is in northern Queensland."

23. **`sec/6_results.tex:57`**
    - Quoted: "this structure is a guess, not an observation"
    - Suggested: "this structure is not observed in any optical input (it may come from the January SAR, which we probe in \cref{sec:ablation})"

24. **`sec/6_results.tex:111`**
    - Quoted: "so this is plausibly learned from the benchmark's choice of clearest dates as targets, and it would erase real snow as readily."
    - Suggested: "On the 46 test targets that do show snow, copying the least cloudy input (24.1\dB) beats both our model (22.8\dB) and UnCRtainTS (23.0\dB), but 32 of them come from one ROI. The masks may contribute: s2cloudless flags many NDSI-snow pixels as cloud (Sec.~3), which our attention down-weights."

25. **`sec/6_results.tex:118`**
    - Quoted: "the single-composite network, told no date, also leads UnCRtainTS there by $+1.72$\dB \ci{+0.51}{+3.24}, and removing the target day of year from the embedding does not lower far-target PSNR (\cref{tab:ablation})."
    - Suggested: "the single-composite network, told no date, also leads UnCRtainTS there by $+1.72$\dB \ci{+0.51}{+3.24} (9 of 11 ROIs, $p=0.37$)."
    - The ROI count is from round-2's recomputation; regenerate it with `paper_tables.py`. Drop the no-DOY clause: φ still carries doy\*.

26. **`sec/6_results.tex:120`**. After "which include the three duplicated ROIs", add:
    - "The four near-target ROIs are the two at 34$^\circ$S, the Mojave Desert and northern Queensland, where January--February has clear dates; the three far-target ROIs are European winter-cloud sites."

27. **`sec/6_results.tex:136`**
    - Quoted: "this is not significant and about the 0.28\dB that separates our two seeds, so we claim no effect."
    - Suggested: "this is not significant, so we claim no effect; the date encoder still receives the target day of year through $\phi$, so this row does not test the value of the target date."

28. **`sec/7_conclusion.tex:6`**
    - Quoted: "the far-target lead holds across ROIs"
    - Suggested: "the far-target lead holds across the European and Marmara ROIs where it is measurable"

29. **`sec/7_conclusion.tex:26`**
    - Quoted: "Per-pixel attention over the individual cloudy dates adds 1.8\dB PSNR to a SAR--optical network on every test ROI of SEN12MS-CR-TS."
    - Suggested: "Giving a SAR--optical network the individual cloudy dates, fused by per-pixel attention, adds 1.8\dB PSNR on every test ROI of SEN12MS-CR-TS; 1.1\dB of it is the fusion operator itself (one seed)."

30. **`sec/7_conclusion.tex:27`**
    - Quoted: "under a protocol that fixes what can be fixed"
    - Suggested: "under a protocol that removes the target from the inputs and freezes the test dates"

31. **`sec/7_conclusion.tex:28`** (reproducibility).
    - Quoted: "We release the frozen test dates so that future results can be compared."
    - Suggested: "We release the frozen test dates, per-patch scores, code and checkpoints so that future results can be compared."

32. **Tables 1–3** (terminology): use one name per object everywhere:
    - "temporal network" for ours (not "full model", "our model" or "All dates, per-pixel attention (ours)");
    - "single-composite network";
    - "ROI" (not "region" or "test regions" in the abstract);
    - "never-observed / seen" pixels;
    - "UnCRtainTS protocol" (not "UnCRtainTS prot.", "standard sampling" or "the benchmark's sampler" interchangeably);
    - "least-cloudy";
    - "target day of year (doy\*)".

33. **Jargon for RS readers.** Gloss once in plain words:
    - "null token" (a learned "use no date" option);
    - "pixel shuffle";
    - "NAFBlock";
    - "channel cross-attention ($C{\times}C$ map)";
    - "EMA with warm-up";
    - "sign-flip test".

    Dense passages to split are `6_results.tex:48–54` (seven sentences, about 20 numbers; move secondary metrics into Table 1) and `6_results.tex:116–120`.

---

## Status of earlier-round concerns

**Resolved:**

| Concern (origin) | Note |
|---|---|
| Insinuation that UnCRtainTS trained on test tiles (R1 W2, R2, R3; meta-r1 #1) | Finding (iv) states it correctly |
| "Diffusion" in the title; generative framing (R1 W5, R2 M1) | Removed. The bridge is described honestly, but it still costs about 25 lines (see C1) |
| Perception–distortion explanation (R2 M5) | Removed |
| Protocol section; finding (ii) quantified; (vi) tone (R2 M8) | Done: 28.16 vs. 28.69 dB, 60% of targets |
| Trivial baselines (R3) | Two rows. BAP is pending; see m1 on its fill rule |
| Never/observed split; gap stratification (R1, R2) | Done. Terminology is a new issue (m3) |
| Per-ROI table and leave-one-ROI-out range (R1, R2) | Done; latitude added. Its range statement is a new error (M4.8) |
| Sign-flip tests on stratified claims (R2-r2 M3) | Done. Consistency is a new issue (M5) |
| europa/20 diagnosed as snow (R2-r2 M5) | Done. The mask mechanism and the snowy-target test are new (M4.3) |
| "Winter" → "January–February" (R2-r2 M7) | Done |
| ψ vs. e, Table 1 bold rule, 31% vs. 32%, "any model", README page limit | Done |
| Fusion gain not information-matched (R2-r2 M2) | Done in Sec. 6.1 ("the comparison matched in information is the ablation") |

**Partly resolved:**

| Concern (origin) | Note |
|---|---|
| Checkpoint robustness (R2-r2 M1) | Intro done; the **abstract** still gives only 1.8 dB; α = 0.5 replicate not reported; seed and checkpoint still confounded (M3) |
| Far-target lead attributed to the target date (R2-r2 M4) | Retracted for the UnCRtainTS comparison. The replacement argument uses the no-DOY row, which leaves doy\* in φ (new, M1); p = 0.37 omitted |
| Fig. 2 information (R2-r2 D5) | ROI and gap added; stretch, SAR date and mapping still missing (M7) |
| ROI map (R3) | Declined; latitude column added. Longitude and climate still missing (M7) |

**Open:**

| Concern (origin) | Note |
|---|---|
| SAR contribution (R1 W4, R2 M7) | Probe pending. The plan is adequate for *reliance* only (M4.9) |
| Ablation of bias, null token and scales (R1, R2, R3; R2-r2 M6) | Probes pending; attention statistics not planned (M6) |
| t ≡ 1 control (R2 M1) | TODO |
| Seed-42 epoch-100 retrain (all) | TODO |
| Complexity: time and FLOPs (R2 M8, R3) | TODO |
| UnCRtainTS retrain under the same protocol and information (R2 M4, meta) | TODO; I raise it to **required** (M2) |
| RMSE/MAE (R1 m18, R2-r2 B1) | Can be made page-neutral (M7) |
| Test-time T sweep (R3 #6) | Not done |
| Code / reproducibility statement (R3 #12, #21) | Not done (M7) |
| Target-date SAR sentence (R1 #11, R3 #10) | Not done (M4.9) |
| Downstream or EO metric: NDVI error, land-cover judge (R3 #9) | Not done (m5) |
| LPIPS on unstretched reflectance (R1 m5) | Not done (m5) |
| Fig. 3a intervals (R2-r2) | Not done (m6) |
| Classical gap-filling references; SADER and EMRDM-MT positioning (R2-r2, R3) | Not done (m13) |
| `train_min_input_cov: 0` run (R2 M6) | Not done; wording is fine (m4) |
| "Training starts from the single-composite model" (audit #26) | Not done (m9) |

**New this round:**

| # | Issue |
|---|---|
| N1 | Main text overflows onto page 9 (M7) |
| N2 | Wrong latitude range (34°S, not 18°S); one test ROI is in Australia (M4.8) |
| N3 | Near/far split = climate split; Marmara ROI pair not independent (M4.7, M5) |
| N4 | Bootstrap and sign-flip test disagree; strata with 1–3 patches per ROI (M5) |
| N5 | The no-DOY row leaves doy\* in φ, so it cannot support the far-target argument (M1) |
| N6 | The abstract credits the attention with a lead that stacking and the no-date network share (M1) |
| N7 | Validation set unrepresentative (69% vs. 24% pasted); test-informed choices (M3) |
| N8 | Snow–cloud mask confusion (1,389 vs. 448); snowy-target test (M4.3) |
| N9 | BAP baseline fills never-observed pixels with cloud (m1) |
| N10 | L1C illumination and pre-GRI co-registration (M4.4, M4.5) |
| N11 | Underclaims: far × never-observed +2.64 dB, 10/11, p = 0.003; U-TAE 13/13 SSIM/LPIPS (M1) |
| N12 | Floods motivation; frozen targets = earliest tie on only 73% of patches (m2) |

---

## Scores

**Overall: 3 / 5 (borderline).** EarthVision scale: 5 strong accept, 4 weak accept, 3 borderline, 2 weak reject, 1 strong reject.

**What earns it:**
- an audit with real community value;
- re-evaluation on frozen samples;
- ROI-level statistics;
- an honest discussion of negatives.

**What holds it back:**
- the method's demonstrated contribution is +1.1 dB over stacking, on one seed, under mixed checkpoints;
- the headline comparison is a tie against an uncontrolled baseline;
- the abstract credits the attention with a far-target lead it does not cause;
- the title promises an interpretability result ("which date") that is not shown;
- the reference images (masks, shadows, snow) get less scrutiny than the sampler;
- the paper is over the page limit, with five red TODOs.

**Confidence: 4 / 5.**
- I verified every number I quote against `numbers.json`, the manifest or the per-patch CSVs.
- I am less certain about the exact s2cloudless parameter guidance at 10 m, DSen2-CR's VH clipping bound, and the pre-GRI co-registration magnitude for 2018 L1C. Each is flagged as needing verification.

**What would raise the score by one point (to 4, weak accept):**
1. **Align the claims with Table 3.** The abstract, intro and conclusion credit the attention only with +1.1 dB on near targets; the far-target lead is presented as shared with the no-date network (p = 0.37); the no-DOY argument is removed (M1).
2. **Run the UnCRtainTS retrain** under the paper's sampler on four bands, with and without the date. Otherwise reframe the comparison as part of the audit (M2).
3. **One checkpoint rule for every row** (seed 42 epoch 100), and a stated reason for not using validation selection (M3).
4. **Probes and attention statistics** worded as reliance, with the title adjusted to what they show (M6).
5. **Fit in 8 pages, with the RS fixes:** the latitude and region fix, a reference-image quality paragraph, the snowy-target numbers, the figure stretch and SAR caption, and a reproducibility statement (M4, M7).

Items 1, 3 (text part), 4 (statistics) and 5 are about two days of work. Item 2 is about two GPU-days.
