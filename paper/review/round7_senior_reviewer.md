# Round 7: senior reviewer report

Paper: "What Does SEN12MS-CR-TS Measure? A Protocol Audit and Cloud-Aware Temporal Attention for SAR–Optical Cloud Removal" (CVPR 2027 EarthVision, review build without TODO notes).

Reviewer profile: senior remote-sensing scientist (Sentinel-1/2, cloud removal, SAR–optical fusion). I have reviewed for EarthVision, IGARSS, TGRS and ISPRS.

How I worked:
- I read the review PDF and the page renders cold, then the sources.
- I checked about 45 numbers against `paper/numbers.json` and the per-patch CSVs, and the data, bridge and statistics code. My scripts are in `/private/tmp/claude-501/s/982523937841/scratchpad/r7/senior/` (`check1.py` to `check6.py`).
- I wrote sections 1–7 and the ranked list before I opened `paper/review/`. Section 9 compares them with the round-4 and round-6 meta-reviews. I read no other review files.

---

## 0. Score and verdict

| Criterion | Score |
|---|---|
| **Overall** | **3/5 as it stands (borderline, leaning accept). 4/5 (weak accept) once M1 and M2 are fixed.** Both fixes are text-only and cost about 5 lines. |
| Confidence | 4/5 |
| Novelty | 3/5. The audit is new and useful. The temporal fusion is a small step, and the paper's own probe shows it acts as a mask-weighted mean. |
| Technical soundness | 3/5. The statistics are careful and honest. Three things hold it back: the headline gain depends on the checkpoint rule, the comparison with UnCRtainTS is not controlled, and some audit claims about third-party code lack provenance. |
| Clarity | 4/5. The prose is plain and the tables are dense but readable. The rewrite after rounds 5 and 6 worked. |
| Significance | 4/5 for people who benchmark on SEN12MS-CR-TS. 3/5 for EarthVision as a whole. |

Verdict: a solid, honest workshop paper. It reports a real benchmark problem that the community can act on. Its two weak points are the abstract's 1.8 dB headline and how precisely it attributes the audit findings to the UnCRtainTS code. UnCRtainTS appeared at EarthVision 2023, so its authors are likely reviewers.

---

## 1. Cold read: what the paper claims

The paper has two parts.

**The audit.** The UnCRtainTS test sampler, as released, has six properties:
- (i) the target is one of the inputs for 32% of patches;
- (ii) the inputs are always January–February acquisitions, so 34% of targets lie more than 60 days from every input;
- (iii) snow in the inputs, rarely in the targets;
- (iv) a tie-break that depends on the processor;
- (v) three test ROIs copied into the training archive;
- (vi) the published scores cannot be reproduced.

The paper freezes the test dates, excludes the target from the inputs, re-runs the released baselines, and reports results by temporal gap, by unobserved area and by snow, with ROI-level uncertainty.

**The case study.** A 129 M-parameter, 4-band SAR–optical U-Net that sees only a composite gains per-date encoding and cloud-aware per-pixel temporal attention.
- It beats its composite-only twin by 1.76 dB at the reported checkpoints.
- It does not differ significantly from UnCRtainTS overall: +0.53 dB, p=0.61.
- It leads by about 3 dB on far targets and on one snowy ROI.
- It trails where a clear input is close in time.

The narrative is coherent, and the limitations section is unusually frank.

## 2. The problem

**What it solves.** The paper asks whether the standard SEN12MS-CR-TS test protocol measures what multi-temporal SAR–optical cloud-removal papers say it measures. It shows that the protocol mixes near-simultaneous gap filling, cross-season prediction and snow removal into one score. It also shows that the protocol leaks targets at default settings and is not reproducible across processors, so model rankings depend on which regime dominates.

**Is it worth solving?** Yes. SEN12MS-CR-TS is the main public benchmark for multi-temporal SAR–optical cloud removal. Results that depend on the processor, test ROIs duplicated in the training archive, and a target that can be an input each make cross-paper comparisons unreliable. None of these is visible from the published tables.

**Who would use it:**
- method developers who report on SEN12MS-CR-TS: frozen dates, the target-excluded protocol, gap and snow strata, ROI-level statistics;
- the benchmark maintainers: a stable sort, removing the duplicates, documenting the sampler;
- reviewers, who get a checklist;
- operational teams choosing a gap-filling method. The near/far split tells them when learned models help: long gaps and never-observed areas. It also tells them when simple compositing with pass-through is better: a clear date within a few weeks.

## 3. Questioning the choices

### 3.1 Audit properties

- **(i) Target as input.** This is a real effect of `fixed_sampler` with an input-cover range of [0,1]. Two things are missing:
  - The paper does not say that the leak comes from that default (`min_cov=0`). A positive `min_cov` would keep the clear target out of the inputs.
  - The paper does not say whether the published numbers were affected. Its own data suggest they might not have been. On 13 bands, the released UnCRtainTS scores 28.98 dB with the original sampling and 27.49 dB with the target excluded. The published value is 27.84 dB. For U-TAE the figures are 27.54, 26.72 and 27.05 dB. The published values fall between the two protocols, closer to the target-excluded one. The text reports only 28.98 (see M2).
- **(ii) Seasonal gap.** Correct and well shown (Fig. 1). One related property is missing: **the official validation ROIs do not share the test mix.** In validation, 69% of composite pixels come from a date within 30 days of the target, against 24% in test. This is a benchmark property that misleads anyone who selects checkpoints on validation, the authors included (Sec. 5). It belongs in the audit, not only in the setup.
- **(iii) Snow.** The finding on Europe 1970/20 is credible: western Serbia at 43.9°N, inputs in January–February, targets in April–May. However, the NDSI flag on L1C TOA data has false positives (Sec. 5.2):
  - Africa 2017/32 is flagged in January, which is high summer at 33.6°S.
  - E. Asia 1868/119, on the Tianjin coast, supplies 32 of the 46 "snowy targets", including one in June. These pixels are more likely ice on aquaculture ponds and salt pans, or bright roofs, than snow.
  - The NDSI count inside masked pixels (1,389 patches) will include some ice cloud.
- **(iv) Tie-break.** This is the most striking finding: UnCRtainTS scores 28.42 or 27.89 dB depending on the target set. Three things are missing:
  - The NumPy version and the CPU SIMD level are not stated. NumPy ≥1.25 uses AVX-512 sort kernels where the CPU has them.
  - The paired comparison on the other node's targets is not shown. Only UnCRtainTS was re-scored, so we do not know whether the temporal-network − UnCRtainTS difference survives the change.
  - The frozen targets follow the sampler's documented rule (earliest tie) on only 73% of patches, and the paper does not say why it froze one processor's output rather than the documented rule.
- **(v) Duplicates.** Correct and important. One link is not made: **the three duplicated ROIs are exactly the three near-only ROIs** (`numbers.json: near_only_rois`). Three of the four ROIs where the temporal network trails are duplicated. The comparison on the 10 clean ROIs is +1.25 dB [−0.70, 3.34], p=0.30. UnCRtainTS also leads on the non-duplicated America 1970/132 (−4.57 dB), so the duplicates do not explain the near-ROI pattern. One sentence would close this off.
- **(vi) Published scores.** See (i). Report both protocols.
- **Missing properties I would add, or at least mention:**
  - the validation mismatch above;
  - half of all test input dates are fully masked (49.6%), so T=3 often gives one or two usable dates;
  - the test ROIs cover 34°S–49°N, with one tropical ROI in its wet season and none boreal.

### 3.2 Baselines

- The trivial baselines (least cloudy input, composite, nearest clear pixel) are well chosen. The nearest-clear-pixel baseline is the most informative row in Table 2: it beats the temporal network by 1.7 dB on fully observed patches.
- The released UnCRtainTS, UnCRtainTS-L2 and U-TAE are the right public comparators. UnCRtainTS-L2 adds little and could go if space is needed.
- **Missing:**
  - **A baseline retrained under the protocol with the same inputs.** This is the only way to separate architecture from information: 4 bands, masks, target date, sampler. It is in the fixed scope; cost is under S1.
  - **A copying upper bound under a "nearest dates" sampling.** Score the nearest-clear baseline with the T dates closest to the target, target excluded. This needs CPU only and shows how much of the benchmark's difficulty comes from the January–February restriction rather than from cloud.
- The claim at `sec/5_setup.tex:37` that the released models "were trained with a sampler in which the target can be an input" needs checking against the UnCRtainTS training sampler (`random_sampler`). If that sampler draws inputs from dates other than the target, the clause is wrong. The phrase "which was never trained to copy" at `sec/6_results.tex:57` then implies a contrast that does not exist.

### 3.3 Temporal network

- **Why it is included:** as a case study that shows how a composite-only network should use the dates. That framing is right.
- **What the evidence says it is:**
  - Replacing the learned date weights with clear-fraction weights at test time costs only 0.14 dB.
  - The null token takes 95% of the weight on never-observed pixels.
  - So the module is in effect "per-date encoding + mask-weighted mean + learned fallback at three scales".
  - The paper says this in the abstract, but the title still sells "attention".
- **Missing:**
  - inference time and FLOPs at 129 M parameters (a known TODO);
  - a trained (not test-time) mask-weighted-mean variant. That is GPU work, and the probe is a reasonable stand-in for a workshop.
- 129 M parameters against 0.6 M for UnCRtainTS will draw comment. The composite network has the same capacity and already leads UnCRtainTS on far targets, which the paper uses well.

### 3.4 Bridge formulation

- The paper admits the bridge reduces to a one-step regressor at inference, and keeps it "because all our networks were trained with it". That is honest but invites the question of why 20 lines describe it.
- **A further point the paper does not make.** During training, x_t = (1−α_t)x_0 + α_t x_1, and x_1 is also an input. So for every t < 1 the target can be recovered exactly as (x_t − α_t x_1)/(1 − α_t).
  - The draw t = 1, the only condition used at test time, has probability zero.
  - Only 3.2% of draws from U[0.02, 1] have less than 5% of x_0 in x_t, and 0.65% have less than 1%.
  - So most updates train a task the network can solve by algebra, and the real task is learned from the tail near t = 1.
  - The 1/3/10-step spread (29.07/29.10/28.83 dB) shows the algebra is learned imperfectly.
  - This is not test leakage, and the composite–temporal comparison is fair because both networks share it. It should still be stated, and the section shortened (S2).
  - The t≡1 control is the clean experiment (known TODO, GPU).

### 3.5 Stratified analyses

- **Strata:** gap, observed vs never-observed pixels, fully observed patches, more than 90% never observed, snow. Good choices, clearly reported.
- **Missing or weak:**
  - **Gap is measured to the nearest input date, whether or not that date is clear.** For half the input dates, which are fully masked, this overstates how close the information is. A per-pixel "days to nearest clear observation" stratifier would be more meaningful (CPU only).
  - **Fig. 4's 61–120 d bin mostly shows the snowy ROI.** UnCRtainTS is at 21.2 dB in that bin and 22.4 dB without snow patches. The temporal-network lead in the bin drops from 3.6 to 1.9 dB without snow. The figure invites a reading that the stratification does not support. Add a no-snow line or ROI-bootstrap bands.
  - Gap, latitude, season and duplication are confounded, and the paper says so for geography. Stratifying by target month or season would make that explicit. The data are in the manifest.

### 3.6 Probes

- **The SAR-mean probe is useful.** It costs 0.79 dB, comes from never-observed pixels, and the drop is larger on far targets (−1.40 dB) than near (−0.47 dB).
- **The attention statistics and the masked-mean probe are the strongest mechanistic evidence in the paper.**
- **The no-bias and no-null probes are out of distribution.** Zeroing a logit bias that was −9.2 during training, or deleting a token the network always had, shows that the network relies on these parts, not that it needs them. The paper applies this logic to SAR in Limitations (`sec/7_conclusion.tex:14`) but not here. Cut these two probes to one clause with that caveat. This also frees space.

### 3.7 Ablation

- **Ladder:** composite → +mask → +stacked dates → +attention → −target date. Sensible; the stacked-dates row is the key control.
- **Weaknesses:**
  - One seed.
  - Mixed checkpoints: rows 1 and 4 are at best validation, rows 2, 3 and 5 at epoch 100.
  - The "epoch-100 attention" repeat uses the no-DOY model, which is a different model, and the seed-1 model, which compares across seeds.
  - The near/far split (attention vs stacking: near +2.19, p=0.001; far −0.98, p=0.08) is the most interesting result, but the abstract's "only when" is stronger than one seed supports.
  - The "w/o target date" row does not test the date, as the paper says. Removing φ's doy terms too would.

### 3.8 Statistics

- **The basics are right.** Resampling whole ROIs, the exact sign-flip test, ROI win counts and the Marmara pooling are better than most EarthVision papers. Patch weights are close to equal (238–345 patches per ROI).
- **Problems:**
  - **The intervals contradict the p-values in four rows of Table 3:** never-observed +1.28 [+0.02, +2.52] with p=0.11, fully observed, more than 90% never observed, and near-observed. The text explains that percentile intervals with 13 clusters can be too narrow, but readers will read the brackets as significance.
    - Fix: invert the sign-flip test to get intervals. I computed them (`check6.py`). They agree with p by construction and are only modestly wider. All patches: [−1.64, +2.61]. Never observed: [−0.39, +2.68]. Near observed: [−3.21, +0.37]. Far: [+0.62, +5.28]. Far never observed: [+1.01, +3.82].
  - **Uncertainty is conditional on the trained networks.** Seed variation (0.08–0.28 dB overall, more per ROI) is not in any interval. This matters most for the single-seed ablation, where a 1.1 dB effect has p=0.04.
  - **The median ROI difference is missing.** It is −0.16 dB (`numbers.json: median_roi_diff_full_unc_psnr`) and is the cleanest one-number support for "one snowy region drives the mean".
  - The "exploratory, not corrected" statement is appropriate.

## 4. Claims against evidence

### 4.1 Abstract, contributions and conclusion

| Claim (location) | Evidence | Verdict |
|---|---|---|
| "For 32% of test patches the target is one of the inputs" (abs:4) | 0.3219 × 3,716 = 1,196 | Correct, but only at the default cover range; say so (M2) |
| "ties … broken in a processor-dependent way" (abs:4) | 60% of targets differ between node types; UnCRtainTS 28.42 vs 27.89 dB | Correct; give the NumPy version and SIMD level (M2) |
| "All inputs are January–February … a third of the targets lie more than 60 days from every input" (abs:5) | `inputs_in_jan_feb`=1.0, `far_frac`=0.343 | Correct |
| "many inputs show snow that the targets lack" (abs:5) | 448 patches (12%); 46 snowy targets | Correct for Europe 1970/20; the NDSI flag has false positives elsewhere (S5) |
| "This raises PSNR by 1.8 dB, with a gain in every test region" (abs:7) | 1.76 dB on 13/13 ROIs at the mixed checkpoints. Two-seed best validation: 1.04 dB on 12/13. **Seed 1 at best validation: +0.22 dB [−0.52, 0.89], p=0.55, 8/13 ROIs.** The last-epoch rule was chosen after seeing test (`sec/5_setup.tex:62`) | **Overstated. Must qualify (M1)** |
| "Attention beats stacking … only when an input lies within 60 days" (abs:8) | One seed. Near +2.19 (p=0.001); far −0.98 (p=0.08). Epoch-100 repeats: near p=0.008/0.03, far p=0.15/0.13 | Direction supported; "only" is too strong for one seed (S7) |
| "it averages the clear dates rather than selecting one" (abs:8) | Share 43%/44% vs 43% equal weights; masked-mean probe −0.14 dB | Supported |
| "does not differ significantly from UnCRtainTS overall" (abs:9) | +0.53, p=0.61; 6/13 ROIs | Supported |
| "About half of its lead on distant targets is present without the dates" (abs:10) | Composite − UnCRtainTS far +1.72 vs temporal +3.19 (54%) | Supported; the wording is hard to parse (S7) |
| "one snowy region drives most of the overall difference" (abs:10) | Leaving out Europe 1970/20 gives −0.15; without snow −0.10; median ROI −0.16 | Supported |
| Contribution 1: six properties, frozen dates | Sec. 3, Table 1 | Supported; add provenance (M2) |
| Contribution 2: identical samples, strata, ROI uncertainty | Tables 2–4 | Supported |
| Contribution 3: attention + ablation + probes | Table 5, Sec. 6.3 | Supported; single seed |
| "helps on every test ROI" (concl:22) | As abs:7 | **Qualify (M1)** |
| "weaker results where a clear input is close in time" (concl:23) | Near: −0.85, p=0.37. Near observed: −1.70, p=0.09. Fully observed: −2.88, p=0.15 | Direction only; hedge (S7) |
| Recommendations (concl:24) | Follow from Sec. 3 | Supported; add target-date SAR and validation (S9, S3) |

### 4.2 Spot-checked numbers (all match unless noted)

| # | Location | Paper | Source | OK |
|---|---|---|---|---|
| 1 | Tab. 1 (i), §3 l.43 | 32% (1,196); UnCRtainTS 37.4 / 26.2 dB | `protocol.target_in_inputs`, `unc_psnr_target_*` = 37.43 / 26.25 | ✓ |
| 2 | §3 l.48 | median gap 15 d; 34% > 60 d; 16% > 120 d | 15.0; 0.343; 0.159 | ✓ |
| 3 | §3 l.52–56 | 448 snow patches, 12%; 46 snowy targets, 23 overlap; 2/3 from Europe 1970/20 (94%); 1,389 | 448; 0.121; 46; 23; 297/448; 0.943; 1,389 | ✓ |
| 4 | §3 l.59 | 85% tied, median 8 | manifest: 0.850, median 8 (my `check2.py`) | ✓ |
| 5 | §3 l.62–63 | 60%; 28.42 / 27.89; up to 4.9 dB per ROI | `l2_uprot_other_targets.patches_changed`=0.600; 28.42/27.89; 4.91 | ✓ |
| 6 | fn. 1 | earliest tie on 73% | 0.732 | ✓ |
| 7 | §3 l.68 | 1.0–1.9 vs 0.4–0.7 dB | legacy − official: 0.96/1.89 (dup), 0.44/0.69 (clean) | ✓ |
| 8 | §3 l.71 | 28.98 vs 27.84; U-TAE 27.54 vs 27.05 | `psnr13_*.uncrtaints` = 28.98 / 27.54 | ✓ (27.84 and 27.05 are from the papers) |
| 9 | §3 l.33–34 | residual cloud in 10% of targets; 76 > 1%; ≤ 0.03 dB effect | 10.3%; 76; max shift 0.033 | ✓ |
| 10 | §4 l.31 | 29.07 / 29.10 / 28.83 dB | `nfe1/3/10_s42` | ✓ |
| 11 | §4 l.44 | 129.4 M, 1.4 M temporal | 129.44 − 128.05 | ✓ |
| 12 | Tab. 2 (temporal row) | 28.96 / 27.94 / 28.80 / 0.0410 / 0.846 / 9.92 / 0.175 / 29.51 | `main_full` | ✓ |
| 13 | Tab. 2 (UnCRtainTS row) | 28.42 / 26.66 / 28.67 / 0.833 / 11.83 / 0.269 / 29.85 | `main_diagonal_1` | ✓ |
| 14 | Tab. 2 caption | seeds differ by 0.08 and 0.28 dB | `seed_psnr_gap` | ✓ |
| 15 | §5 l.60 | 69% vs 24% within 30 d | `paste_D30_r0.val_pasted`/`test_pasted` | ✓ |
| 16 | §5 l.61 | seed-1 best validation 27.94 / 27.72 | `ckpt.*_s1_bestval_psnr` | ✓ |
| 17 | §5 l.64 | β=0.5: +1.71 [1.12, 2.30] | `ckpt.alpha05_gain` | ✓ |
| 18 | §6.1 l.44–46 | 1.76 [1.22, 2.29], p<0.001, 13 ROIs, 78%, SSIM/SAM/LPIPS ≥12 ROIs, best validation 1.04 | `diff_full_v1_*`, `win_full_v1_psnr`, `ckpt.bestval_gain` | ✓ |
| 19 | §6.1 l.52–55 | LOO −0.15 to +0.93; SAM 9 ROIs, SSIM 4, LPIPS 11; U-TAE p=0.04, SSIM/LPIPS 13/13 | `loo_*`, `rois_full_beats_unc_*`, `p_full_utae_psnr`=0.042 | ✓ |
| 20 | Tab. 3 (all 12 rows) | Δ, intervals, ROI counts, p, composite column | `table_diffs` | ✓ |
| 21 | Tab. 4 (13 rows) | latitude, far, never, snow, PSNRs, Δ | `per_roi`, `roi_location.csv` | ✓ |
| 22 | §6.2 l.115–119 | 313/315 snow-free targets, mostly April–May; 18.1 / 16.8 / 26.1 / 23.9 dB; 46 targets, copying wins by > 1 dB; 32 from one ROI | manifest: Jan 59, Apr 94, May 161, Aug 1; `snow.europa20`; `snowy_targets` | ✓ |
| 23 | §6.2 l.125–126 | far ≈ 3 dB; robust to LOO and no snow; composite leads on 8/8 | 3.19; LOO [2.28, 3.57]; no snow far 2.41 (p=0.012); `grid.v1_unc_psnr_far` 8/8 | ✓ |
| 24 | §6.2 l.133–139 | 10 of 12, p=0.09; 898 fully observed; baseline +1.7 dB; 4/13 ROIs; paste 32.13 dB; +0.19 n.s. | `grid.unc_psnr_obs_near`; `nearest_vs_full`; `by_never[0]`; `diff_paste_full_psnr` | ✓ |
| 25 | Tab. 5 + §6.3 | all cells; p=0.04 with 8/13; far p=0.08; epoch-100 repeats p=0.008 / 0.03 | `abl_*`; my `check2.py`: 0.077, 0.0081, 0.0305 | ✓ |
| 26 | §6.3 probes | CPU 29.13; SAR −0.79 (p=0.009, 10/13); 18.2; 22.1; −12.8 never-observed; 95% / 7%; 43% / 44% / 43%; masked mean −0.14 (p=0.005, 10/13) | `probe.*`, `attention.*` | ✓ |
| 27 | Fig. 3 caption | 84th / 93rd / 14th percentiles | seed 1: 83.5 / 92.7 / 13.5 (`check3.py`) | ✓ |
| 28 | §7 l.10 | half of the input dates fully masked | 49.6% with cover ≥ 0.999 | ✓ |
| 29 | §5 l.37 | "100 to 220 times fewer parameters" | 128.05/1.263 = 101; 129.44/0.576 = 225 | ≈ (225, not 220) |

The numbers are in good shape after earlier audits. My concerns are about which numbers are given weight, not whether they are right.

### 4.3 Extra computations not in the paper

- Seed 1 at best validation: temporal − composite = +0.22 dB [−0.52, +0.89], p=0.55, gain on 8/13 ROIs.
- Two-seed best-validation gain: on 12/13 ROIs, p<0.001.
- Seed 1 at epoch 100: gain on 12/13 ROIs (minimum −0.01).
- Temporal − UnCRtainTS per checkpoint:
  - seed 42: +0.67 (p=0.53);
  - seed 1 at epoch 100: +0.40 (p=0.70);
  - seed 1 at best validation: −0.48 (p=0.45).
  - None is significant, so the abstract's comparison claim is robust.
- 10 non-duplicated ROIs: temporal − UnCRtainTS +1.25 dB [−0.70, 3.34], p=0.30. The three duplicated ROIs: −2.47.
- Fig. 4, 61–120 d bin without snow patches: UnCRtainTS 22.42, temporal 24.27, composite 23.17 (with snow: 21.20 / 24.81 / 23.55).
- Sign-flip-inverted 95% intervals for Table 3: see 3.8.

## 5. Remote-sensing correctness

### 5.1 Reflectance and cloud masks
- L1C TOA reflectance clipped to [0, 1], with PSNR at data range 1, is the convention of this benchmark. Comparisons are valid, and the paper correctly notes that predicting another season on TOA data includes illumination.
- Northern inputs are mid-winter scenes: solar zenith above 65° at 45–49°N, long topographic shadows, low signal. This adds to the radiometric gap with April–June targets and to the observed-pixel errors. One clause in (ii) would help.
- s2cloudless with the UnCRtainTS settings (0.4, 4, 2) at 10 m: the paper notes thin edges and unmasked shadows. Say explicitly that these settings follow UnCRtainTS for comparability and are not tuned for 10 m. The s2cloudless documentation suggests larger averaging and dilation windows at 10 m (check the current README before citing values).
- The visual mask audit (59 of 64 fully masked dates hide the ground) is the right kind of check. Record the counts in a file (round 6 already asked for this).

### 5.2 Snow
- The NDSI > 0.4 with B8 > 0.11 test is the standard MODIS/Sen2Cor-style test. Cite it: Hall et al., 1995, RSE 54:127–140, MODIS snow-cover methods.
- On TOA data the flag also catches frozen water and some bright surfaces. Two concrete cases:
  - Africa 2017/32 is flagged on a 0.07%-cloud January 10 input. That is summer at 33.6°S, 25.0°E, where low-elevation snow is implausible.
  - E. Asia 1868/119 (39.3°N, 117.2°E, Tianjin coast) gives 32 of the 46 snowy targets (30 in February, one in June). Winter 2017/18 was very dry in the Beijing–Tianjin area. Ice on aquaculture ponds and salt-evaporation pans is the likely signal.
- Call the class "snow or ice". Render 50 random flagged patches in SWIR false colour (B11-B8-B4; `scripts/roi_diagnostics.py --render` already exists) and report the count, as was done for the masks.
- The mechanism sentence at `sec/6_results.tex:118` can be sharper. s2cloudless often flags snow as cloud, so snowy dates rarely qualify as "clear" targets in training or test, and the networks learn to remove snow.

### 5.3 SAR
- VV and VH clipped to [−25, 0] dB follows UnCRtainTS. VH over water, smooth bare soil and some crops often lies below −25 dB, so VH saturates there. DSen2-CR used [−32.5, 0] for VH. A one-clause note is enough.
- Mixed orbit directions and incidence angles across dates are not discussed. Minor.
- The SAR band order (VV, VH) is still an open README item. Confirm it from the GeoTIFF band descriptions.
- **Target-date SAR is not used.** This follows UnCRtainTS, but it is the main operational reason to use SAR for cloud removal: a Sentinel-1 pass within 6–12 days of any target date. Under this protocol, a June target gets only January–February SAR. The far-target regime is then phenology prediction from priors, not cloud removal. The loader already supports `include_target_sar`. Say this in Limitations and in the recommendations (S9).

### 5.4 Seasonality and latitude
- The day-of-year conditioning ignores hemisphere. Three test ROIs are southern (two at 34°S, one at 18°S). The paper says this.
- The four ROIs where the temporal network trails are all places where January–February is the clear or dry season: southern summer, the Mojave winter, the Queensland wet season with a near target. So "near target" partly stands for "southern or arid ROI".

### 5.5 Spatial autocorrelation
- Resampling whole ROIs and pooling the Marmara pair as one cluster are the right treatment.
- Thirteen clusters is few, hence the interval fix in S4.
- Train–test proximity beyond the duplicates is not checked. A quick distance check between training and test ROI centres would close this.

### 5.6 Would the conclusions hold for operational users?
- **The benchmark conclusions hold:** leakage, irreproducibility, regime mixing.
- **The model conclusions mostly would not transfer as they are.** An operational system would use L2A or BOA data, 13 bands (SWIR for snow and cirrus), target-date SAR, and pass-through of clear pixels. The paper's Discussion (`sec/7_conclusion.tex:4–5`) draws the right operational lesson: pass observed pixels through and use learned fill for long gaps and never-observed areas.

## 6. Rejection risks and how to defuse them

| # | Risk a reviewer would use | Defuse |
|---|---|---|
| R1 | "The comparison with UnCRtainTS is not controlled: 13 vs 4 bands, 0.6 vs 129 M parameters, masks, target date, sampler." | Text: keep the framing as a protocol demonstration in which rankings flip by regime, not a model claim (mostly done). GPU: a 4-band UnCRtainTS retrain under the protocol, with and without the target date (S1). This is the single most valuable GPU item. |
| R2 | "The headline gain uses a checkpoint rule picked on the test set, and seeds use different rules." | M1 text fix now. GPU: seed-42 retrain to epoch 100, plus a validation criterion that matches the test gap distribution. |
| R3 | "The audit misstates the UnCRtainTS protocol or its training." Likely from the UnCRtainTS authors, who publish at EarthVision. | M2: exact function and defaults, commit hash, a check that the re-implementation matches their dates, both 13-band numbers, and a verified or removed training-sampler claim. |
| R4 | "The method is incremental, and the attention is a mask-weighted mean by the paper's own probe." | Lead with the audit in the title (C1), and cut method text (S2, S8). The paper already calls it a case study. |
| R5 | "The statistics contradict themselves: intervals exclude zero while p > 0.05." | S4: invert the sign-flip test. Zero page cost. |
| R6 | "The snow finding rests on an unvalidated NDSI flag on L1C data." | S5: rename it and add a visual audit. CPU only. |
| R7 | "The tie-break result is anecdotal: which CPUs, which NumPy?" | M2 and S6: name the NumPy version and SIMD level; report the paired difference on both target sets. |

## 7. Rubric

See section 0. In short: 3/5 now, 4/5 after M1 and M2. Confidence 4. Novelty 3, soundness 3, clarity 4, significance 4.

---

## 8. Requested changes, ranked

Line costs are in body-text lines of one column. "+" adds lines, "−" saves lines. The budget balance is at the end.

### MUST

**M1. Qualify the headline gain by checkpoint rule.**
- Where:
  - `sec/0_abstract.tex:7`
  - `sec/6_results.tex:44–46`
  - `sec/7_conclusion.tex:22`
  - related: `sec/5_setup.tex:57–62`
- Why: 1.8 dB "with a gain in every test region" holds only at the mixed checkpoints, and the last-epoch rule was adopted after seeing test. Two-seed best validation gives 1.04 dB on 12/13 ROIs. Seed 1 at best validation gives +0.22 dB, p=0.55, on 8/13 ROIs. That last number is derivable from §5 (27.94 − 27.72), so a reviewer will compute it.
- Fix:
  ```latex
  % abstract l.7 (zero cost)
  This raises PSNR by 1.0 to 1.8\dB, depending on the checkpoint rule.
  % or (+1 line)
  This raises PSNR by 1.8\dB at the last epoch, with a gain in every test region, and by 1.0\dB with best-validation checkpoints.

  % sec/6_results.tex:46
  With best-validation checkpoints it shrinks to 1.04\dB (12 of 13 ROIs), and for seed~1 alone, whose validation PSNR peaked at epoch~10, to 0.22\dB ($p{=}0.55$).

  % sec/7_conclusion.tex:22
  Giving a SAR--optical network the individual dates helps on 12 or 13 of the 13 test ROIs, depending on the checkpoint rule.
  ```
- GPU option (author's decision): retrain seed 42 to epoch 100 for both networks. About 9 V100-days per network, so 18 V100-days, or 9 days of wall-clock time on two GPUs. With a gap-matched validation criterion fixed in advance (for example, validation PSNR averaged over gap bins), the rule is then no longer chosen on test.
- Cost: +1 to +1.5 lines.

**M2. Make the audit's attributions to the UnCRtainTS code exact and fair.**
- Where:
  - `sec/3_protocol.tex:37`, `41–43`, `62`, `70–72`
  - Table 1 row (vi): `sec/3_protocol.tex:17`
  - `sec/5_setup.tex:37`
  - `sec/6_results.tex:57`
- Why: an audit is only as strong as its provenance, and the audited authors are likely reviewers at this venue.
- Fix:
  1. Footnote at line 37, after "the first $T$ acquisitions of the year as the inputs":
     ```latex
     \footnote{\texttt{fixed\_sampler} of the UnCRtainTS loader (commit \texttt{<hash>}) with its default input-cover range $[0,1]$ (\texttt{min\_cov}, \texttt{max\_cov}). A positive \texttt{min\_cov} keeps the clear target out of the inputs. On the same processor, our re-implementation selects the same dates as their code.}
     ```
     Check every sentence of this footnote against their code before using it. I could not, because the UnCRtainTS repository is only on the cluster. The last sentence needs a CPU check: run their loader and `protocol_manifest.py` on a few hundred patches on one node and compare the dates.
  2. Lines 70–72:
     ```latex
     The released UnCRtainTS weights score 28.98\dB on all 13 bands under our re-implementation of its sampler and 27.49\dB with the target excluded, against the published 27.84\dB (U-TAE: 27.54 and 26.72 vs.\ 27.05\dB). The published values lie between the two protocols, so we cannot tell whether the published evaluation contained property~(i).
     ```
     Table 1 (vi) cell: `28.98 (orig.), 27.49 (target excl.) vs.\ 27.84\dB published`.
  3. Line 62: replace "On two CPU types available to us" with "On two node types (NumPy~<x.y>, <AVX-512 and AVX2> sort kernels)". Get these from `python -c "import numpy; numpy.show_config()"` and `lscpu` on each node type. Round 6 said the second node type is not recorded. Re-running the selection on two documented node types costs minutes of CPU.
  4. `sec/5_setup.tex:37`: check "they were trained with a sampler in which the target can be an input" against UnCRtainTS's training sampler. If its `random_sampler` keeps the target out of the inputs, write "they were trained with another sampler", and change "which was never trained to copy" at `sec/6_results.tex:57` to "which re-predicts every pixel".
- Cost: +2.5 to +3 lines.

### SHOULD

**S1. Controlled baseline (fixed scope, GPU).**
- Retrain UnCRtainTS on 4 bands under the protocol, with and without the target date. This is already a known TODO at `sec/7_conclusion.tex:16`.
- Cost: UnCRtainTS has 0.6 M parameters and data loading dominates, so I estimate 1–3 V100-days per run. Two variants give 2–6 V100-days, double with a second seed.
- This turns the case study's comparison into a statement about architecture versus information. If not done, keep the current framing.
- Cost: +2 lines (one table row and one sentence) if done.

**S2. Shorten the bridge and state the training-time property.**
- Where: `sec/4_method.tex:17–32`, `sec/2_related.tex:9`; adjust the reference at `sec/7_conclusion.tex:15`.
- Replace the Bridge and Sampling paragraphs with:
  ```latex
  \paragraph{Bridge.} We train $f_\theta$ on the noise-free interpolation $x_t=(1-\alpha_t)x_0+\alpha_t x_1$ with $\alpha_t=1-\cos(\pi t/2)$ and $t\sim\mathcal U[0.02,1]$, a noise-free variant of the DB-CR bridge~\cite{hu2025dbcr}. The network predicts $\hat x_0=f_\theta(x_t,t,c)$ from the conditioning $c$: the composite, SAR, $M$, the input series and $\mathrm{doy}^\ast$. Because $x_1$ is also an input, $x_0=(x_t-\alpha_t x_1)/(1-\alpha_t)$ can be recovered for every $t<1$, so only draws near $t{=}1$ train the task solved at test time. At test time we start from $x_1$ and take $N{=}3$ steps of $x\leftarrow(1-r_n)\hat x_0+r_n x$, $r_n=\alpha_{t_{n+1}}/\alpha_{t_n}$. One, three and ten steps give 29.07, 29.10 and 28.83\dB (seed 42), so the network is in effect a single-pass regressor.
  ```
- GPU option: the t≡1 control (known TODO at `sec/6_results.tex:167`), about 9 V100-days.
- Cost: −7 lines.

**S3. Move the validation mismatch into the audit.**
- Where: `sec/3_protocol.tex` after l.49; `sec/5_setup.tex:60`.
  ```latex
  % Sec. 3, end of (ii)
  The official validation ROIs do not share this mix: 69\% of their composite pixels come from a date within 30 days of the target, against 24\% on the test set, so checkpoints chosen on validation favour copying.
  % Sec. 5, l.60
  Validation PSNR is a poor model-selection criterion here (\cref{sec:protocol}).
  ```
- Cost: 0 lines net.

**S4. Make intervals agree with the test, and add the median.**
- Where: `scripts/paper_tables.py::boot`, the Table 3 caption (`sec/6_results.tex:14–17`), `sec/5_setup.tex:47–49`, `sec/6_results.tex:52`.
- Replace percentile intervals with the set of shifts δ for which the sign-flip p ≥ 0.05. I computed these in `check6.py`; they are listed in 3.8.
  ```latex
  % Table 3 caption, add
  Intervals invert the sign-flip test, so an interval excludes 0 exactly when $p{<}0.05$. Both treat the trained networks as fixed and ignore seed variation.
  % sec/6_results.tex:52
  Leaving out any one ROI keeps the difference between $-0.15$ and $+0.93$\dB, and the median ROI difference is $-0.16$\dB.
  ```
- Cost: +1.5 lines (the "too narrow" sentence at `sec/5_setup.tex:49` can be dropped, −1). Net +0.5.

**S5. Validate the snow flag and call it "snow or ice".**
- Where: `sec/3_protocol.tex:51–56`, Table 1 row (iii), Table 4 caption, `sec/6_results.tex:118–119`.
- Render 50 random flagged patches in B11-B8-B4 and count true snow, ice on water, and other surfaces. Africa 2017/32 (January, 33.6°S) and the Tianjin ROI (32 of 46 snowy targets, one in June) are the cases to check first. Cite Hall et al. (1995) for the test.
  ```latex
  ... at least one input has snow or ice that the cloud mask calls clear on at least 5\% of the patch (NDSI from B3 and B11 above 0.4 and B8 above 0.11~\cite{hall1995modis}). In a visual check of 50 flagged patches, $k$ show snow and $j$ show ice on ponds or salt pans.
  ```
  Also apply C9 at `sec/6_results.tex:118`.
- Cost: +1 line. CPU only.

**S6. Show that the comparison survives the tie-break, and justify the frozen rule.**
- Where: `sec/3_protocol.tex:63–64` and footnote 1.
- Run the temporal network (both seeds) on `results/protocol/test_manifest_other_node.csv` ("ours" rows) and report the paired difference. This is inference only: about 2–4 GPU-hours per seed, or CPU shards.
  ```latex
  On the other node's targets the difference between our temporal network and UnCRtainTS becomes $X$\dB.
  ```
- Also add to footnote 1: "We froze the dates our first runs used; the stable rule would require re-running every model." Alternatively, switch to the stable rule, which means re-running inference for all models (several GPU-hours).
- Cost: +1 to +1.5 lines.

**S7. Hedge three sentences.**
- `sec/0_abstract.tex:8`: "only when" → "mainly when", and say it is one seed:
  ```latex
  In one seed, attention beats stacking the dates as channels mainly when an input lies within 60 days of the target, and it averages the clear dates rather than selecting one.
  ```
- `sec/0_abstract.tex:10`:
  ```latex
  The composite network, which sees no dates, already has about half of the lead on distant targets, and one snowy region drives most of the overall difference.
  ```
- `sec/7_conclusion.tex:23`: "and weaker results where a clear input is close in time" → "and a tendency to trail where a clear input is close in time".
- Cost: 0 lines.

**S8. Cut the two out-of-distribution probes to one clause.**
- Where: `sec/6_results.tex:159–160`.
  ```latex
  Removing the clear-fraction bias or the null token, which the network never saw during training, lowers PSNR to 18.2 and 22.1\dB; like the SAR probe, this shows reliance, not need.
  ```
- Cost: −1 line.

**S9. Target-date SAR.**
- Where: `sec/7_conclusion.tex` Limitations (after l.12) and the recommendations (l.24).
  ```latex
  Like UnCRtainTS, we use no SAR from the target date, although an operational system would have a Sentinel-1 pass within days of it. For far targets the task then becomes seasonal prediction from January--February data.
  % l.24, append
  ... and report a setting with target-date SAR.
  ```
- Cost: +1.5 lines.

### COULD

| # | Change | Where | Cost |
|---|---|---|---|
| C1 | Title that leads with the audit, for example round 6's alternative: "What Does SEN12MS-CR-TS Measure? Auditing a SAR–Optical Cloud-Removal Benchmark". | `main.tex:38` | 0 |
| C2 | Fig. 4: add dashed no-snow lines or ROI-bootstrap bands. UnCRtainTS in the 61–120 d bin goes from 21.2 to 22.4 dB without snow. | `scripts/paper_tables.py` (figure block), `sec/6_results.tex:67` | 0 to +0.5 |
| C3 | Duplicates: "These four include all three duplicated ROIs, but UnCRtainTS also leads on the non-duplicated America 1970/132, so the duplicates do not explain the pattern." Optionally give the clean-ROI result (+1.25 dB, p=0.30). | `sec/6_results.tex:129` | +1 |
| C4 | Copying upper bound with the T dates closest to the target (CPU): quantifies what the January–February restriction costs. | `sec/3_protocol.tex` (ii) | +1 |
| C5 | State the number of training patches; add inference time and FLOPs (known TODO). | `sec/5_setup.tex:53–55` | +1 |
| C6 | Table 2 caption: "$\infty$: the mean is infinite because copying is exact on 32\% of patches." | `sec/5_setup.tex:19` | 0 |
| C7 | "100 to 220" → "100 to 225" (true range 101–225). | `sec/5_setup.tex:37` | 0 |
| C8 | Table 5 caption: "One seed; the two seeds of the temporal network differ by 0.28 dB." | `sec/6_results.tex:104–107` | +0.5 |
| C9 | Snow mechanism: "Because s2cloudless often flags snow as cloud, snowy dates rarely qualify as clear targets in training or test, so both networks learned to remove snow." | `sec/6_results.tex:118` | 0 |
| C10 | SAR note: VH clipped at −25 dB saturates over water and smooth soil; no speckle filtering. | `sec/3_protocol.tex:30` | +0.5 |
| C11 | Stratify by days to the nearest *clear* observation per pixel instead of the nearest input date (CPU). | §6.2 | 0 (replace) |
| C12 | Add one clause on the test ROIs' climate coverage (34°S–49°N, one tropical ROI, none boreal) next to Table 4. | `sec/6_results.tex:128` | +0.5 |
| C13 | Reduce the vertical spacing of Fig. 2 by about 0.4 cm. It is a full-width figure for a case-study method. | `figures/method.tex` | about −2 per column |

### Page budget (must + should, text-only parts)

| | Lines |
|---|---|
| Additions: M1 +1.5, M2 +3, S3 0, S4 +0.5, S5 +1, S6 +1.5, S7 0, S9 +1.5 | **+9** |
| Cuts: S2 −7, S8 −1, C13 −2 (page 2 only, shifts the following text) | **−10** |
| Net | **about −1** |

This fits page 8's slack. Add S1 only if the retrain is done; it would need about two more lines from the related-work paragraph on U-TILISE and U-TAE (`sec/2_related.tex:14–16`), which can lose two lines without loss.

---

## 9. Prior reviews (round 4 and round 6 meta-reviews)

I read these only after writing sections 1–8. I read no other review files, so "new" below means "not in these two meta-reviews".

| My point | Raised before? | Decision then | Do I agree? |
|---|---|---|---|
| Attention vs stacking depends on checkpoint; "only when" (S7, 3.7) | R4 M2 | Text accepted. Far p=0.08 and the epoch-100 repeats added. The abstract adopted "only when". Seed-42 retrain left to the user. | I agree with the deferral. I would soften "only when" to "mainly when" and say "one seed". "Only" claims more than one seed shows. |
| Attention ≈ mask-weighted mean (3.3) | R4 M3 | Accepted; masked-mean probe added; abstract says it averages. | Agree. The remaining step is the title (C1); round 6 left it to the author. I would take round 6's alternative title. |
| Mask validation (5.1) | R4 M4 | Accepted as a CPU visual audit. | Agree. S5 applies the same method to the snow flag, which is new. Round 6 also asked for the 59/64 count to be recorded in a file; I agree. |
| Significance rests on the sign-flip test (3.8, S4) | R4 "Statistics" | Accepted: Setup says so. Percentile intervals kept. | Partly. The principle is right, but Table 3 still prints four intervals that contradict their p-values. Inverting the sign-flip test fixes this at zero page cost. The values are in 3.8. |
| Uncontrolled UnCRtainTS comparison (S1, R1) | R4 | Deferred (GPU); the reviewer accepted given the reframing. | Agree it is acceptable for a workshop with the current framing. It remains the top rejection risk; S1 gives the cost. |
| Audit-first framing (C1, R4) | R4 M1; R6 title | Accepted; title left to the author. | Agree. |
| CPU models behind (iv) (M2.3) | R6 item 14 | Not named because the second node type is not recorded. | Disagree that this closes it. Re-running the selection on two documented node types, with `numpy.show_config()` and `lscpu`, costs minutes of CPU. At least the NumPy version and SIMD level should be stated. |
| Published 27.84 / 27.05 dB not in the repository (M2.2) | R6 "must confirm" | Open. | Agree. My addition is new: report the target-excluded 13-band numbers (27.49 / 26.72) next to 28.98 / 27.54, and say the published values lie between the two. |
| Seed-1 best-validation epochs 10 and 44 (M1) | R6 "must confirm" | Open. | Related but different. My point is new: the abstract's 1.8 dB and "every ROI" need a checkpoint qualifier, because seed 1 at best validation gains 0.22 dB (p=0.55). |
| Parameter ratio (C7) | R6 A1 | Changed to "100 to 220". | Minor disagreement: the true range is 101–225, so "100 to 225". |
| Style: sentence length, number density, repetition | R5/R6 | Accepted and fixed. | Agree. The prose now reads as normal EarthVision prose. I have no further style requests beyond S7. |
| Bridge recovers x₀ for t<1 during training (S2) | No (the t≡1 TODO is a known open item) | — | New. |
| Validation mismatch as an audit property (S3) | No | — | New. |
| Snow flag false positives (S5) | No | — | New. |
| Tie-break robustness of the paired comparison; frozen rule follows the documented tie-break on only 73% (S6) | No | — | New. |
| Out-of-distribution probes show reliance only (S8) | No | — | New. |
| Target-date SAR (S9) | No | — | New. |
| Duplicated ROIs are the near-only ROIs; clean-ROI comparison (C3) | No | — | New. |
| Fig. 4's 61–120 d dip is partly snow (C2) | No | — | New. |
| Training-time claim about UnCRtainTS's sampler (M2.4) | No | — | New. |
