# Round-4 review: senior EarthVision reviewer (Sentinel-1/2, compositing, cloud removal, DL for EO)

**Paper:** "What Does SEN12MS-CR-TS Measure? A Protocol Audit and Cloud-Aware Temporal Attention for SAR–Optical Cloud Removal" (CVPR 2027 kit, EarthVision 2027, review mode).

**What I read, in this order:**
1. `paper/main.pdf` (10 pages; pages 2 and 6–7 rendered as images) and every file in `paper/sec/`, `paper/tables/` and `paper/figures/`.
2. `paper/numbers.json` and `scripts/paper_tables.py`.
3. The per-patch CSVs behind every table. These include the newest:
   - `results/trivial_nearest_clear/`;
   - `results/probes_a08_s42/{none,sar_mean}/`;
   - `results/attention_a08_s42/attention_stats.csv`.
4. Also `results/protocol/test_manifest*.csv` and `snow_per_patch.csv`.
5. The code behind the newest numbers: `scripts/protocol_manifest.py::nearest_clear`, `models/backbone/temporal.py` (probes) and `scripts/attention_stats.py`.

I formed my view from the paper and the data first. Only then did I read `review/round3_senior_reviewer.md` and `review/meta_review_round3.md` (Section 6 below).

**Conventions:**
- Line numbers are LaTeX source lines (`file:line`), not PDF line numbers.
- Numbers marked *(R4)* are new. I computed them read-only from the CSVs named, with my own script. My bootstrap uses a different RNG seed, so my intervals differ from the paper's by ≤ 0.1 dB.
- Placeholders PROBEA/PROBEB and the `\TODO` boxes are treated as acknowledged gaps, as instructed.

---

## 1. What the study solves, and is the framing right?

**What it solves.** The paper shows that the standard SEN12MS-CR-TS test protocol does not measure what papers assume. The sampler:
- hands the model its own target on 32% of patches;
- picks the target with a CPU-dependent sort, which moves a released baseline by as much as the gap between models;
- pairs January–February inputs with targets from any season;
- mixes in snow-to-snow-free cases that decide the overall ranking.

It then releases a frozen per-patch manifest and per-patch scores, so results can be compared.

**For whom.** Anyone who develops or reviews multi-temporal SAR–optical cloud-removal methods on this benchmark. The fixed-tie-break lesson also applies to any NumPy pipeline that uses `argsort(...)[0]`.

**Worth EarthVision?** Yes. Benchmark audits with a released artefact are exactly the kind of community contribution EarthVision values. Every audit number I checked reproduces from the released files. The method half is weaker:
- It is a +1.8 dB internal gain over the authors' own single-composite backbone.
- It is a tie with a 224× smaller released model, in an uncontrolled comparison.
- The paper's own attention statistics show that, at the finest scale, the "temporal" attention does not select dates by time at all. Cloudy dates get 0.13% of the weight, clear dates are averaged uniformly, and never-observed pixels go to the null token.

**Framing.** The new title is right: it leads with the audit. The abstract and the contributions list still lead with the method:
- `0_abstract.tex:4–5` gives the architecture and its +1.8 dB before any audit finding.
- `1_intro.tex:32` puts attention first.

The evidence supports a paper that is **an audit, with the temporal network as a case study** of how protocol choices change a method comparison. It does not support a paper with a new fusion operator. Reorder the abstract and contributions (audit first), and describe the fusion for what the statistics show it does (Major M3).

---

## 2. Section-by-section content review

### Abstract (`sec/0_abstract.tex`)

**Included that should not be:**
- **Density.** About 15 numbers in 9 sentences. An EarthVision abstract is read in 30 s. The near/far numbers against stacking (line 5) are one-seed, mixed-checkpoint numbers (M2) and are the least robust in the paper. They should not be among the six numbers a reader remembers.
- **Ordering.** Method before audit (line 4) contradicts the title.

**Missing:**
- One clause on what the attention actually learns ("masks cloudy dates and averages the clear ones").
- Any statement that the UnCRtainTS numbers are a re-scoring of released weights, not a controlled comparison. The abstract says "re-runs the released baselines" (line 7), but not that they were trained under the leaky sampler and without masks or the target date.

### 1 Introduction

**Included that should not be:**
- `1_intro.tex:18`: "Single-date SAR–optical networks such as DSen2-CR and DB-CR use more capacity and stronger losses". This generalisation is unsupported; DSen2-CR is a plain ResNet with an L1-type loss. Drop "more capacity and stronger losses" or cite.
- `1_intro.tex:33`: "six findings that change what results mean". Finding (vi) (re-scoring does not reproduce the published numbers) does not change what results mean; it is a reproduction note. Finding (iv) (duplicates in the archive) affects only pipelines that ignore the official split lists. Say "four properties of the sampler and two reproducibility notes".

**Missing:**
- **The motivation is not what the model exploits.** `1_intro.tex:19` motivates the method because the composite "discards which date each pixel came from and how far that date is from the target". At the finest scale, the trained attention gives the nearest clear date 43% of the date weight, exactly the 43% equal weighting would give. For far targets it is 45% against 44% (`attention_stats.csv`; *(R4)* split). Either the model uses date distance elsewhere (coarser levels, the date encoder), or it does not use it. The introduction should not promise it.
- A sentence on **AllClear** (cited only in passing in `2_related.tex:11`). It is a newer, larger benchmark with fixed test samples, and it is the obvious answer to "why not just switch benchmarks?".

### 2 Related work

**Included that should not be:**
- "Diffusion and bridges" (`2_related.tex:18`) frames the model next to DDPM/I2SB/DDBM, although `4_method.tex:29–30` establishes that inference is a single regression pass. One sentence would do: "trained as a noise-free bridge, which at inference reduces to one regression step (Sec. 4.2)".

**Missing (all are one-line additions):**
- **AllClear positioning.** What it fixes (sample definition, scale) and what it does not.
- **Cloud and shadow mask validation:** CloudSEN12 (Aybar et al., Sci. Data 2022), and Fmask/s2cloudless comparisons such as CMIX (Skakun et al., RSE 2022). The method's bias, the composite and the "never observed" strata all inherit mask errors (M4).
- **Classical temporal gap filling:** NSPI-type neighbourhood interpolation; harmonic/HANTS-type time-series fitting. This is the natural baseline family for the far-target regime, and the paper should say why it is not applicable with T = 3 January–February inputs.
- **Leakage and spatial validation in EO:** Ploton et al., Nat. Commun. 2020; Roberts et al., Ecography 2017. Duplicate-in-train literature: Barz & Denzler, J. Imaging 2020. These support findings (i) and (iv) and the ROI-level resampling, and would place the audit in a recognised genre.

### 3 SEN12MS-CR-TS and its test protocol

**Included that should not be:**
- **Finding (vi)** (`3_protocol.tex:42–44`) is not a property of the protocol. Move it to Sec. 5 ("Baselines") as a reproduction note.
- It should then also report the number the authors already have. On all 13 bands **under the corrected protocol**, the released UnCRtainTS scores **27.49 dB** (`numbers.json: psnr13_diagonal_1.ours`), within 0.35 dB of the published 27.84 dB. Under the re-implemented original protocol it scores 28.98 dB. This hints that the published evaluation did not include target-in-input patches, or used different masks. It is worth one clause, worded as a hint.

**Missing:**
- **Mask quality, demonstrated by the paper's own figure.**
  - Fig. 2 row 1 (Australia 1868/73, patch p48) labels input t₃ "100% cloud". The manifest agrees: `input_coverage` = 1.00000 for 2018-01-27, 15 days before the target. Yet the rendered image shows mostly clear ground with scattered cumulus. Fig. 1 shows the same patch.
  - Across the test set, **48% of all input dates are 100% masked** and 11.3% of patches have no clear input pixel at all *(R4, manifest)*.
  - With the clear-fraction bias floored at 10⁻⁴ (logit −9.2), a falsely masked date is effectively deleted: cloudy dates receive 0.13% of the attention weight (`numbers.json: attention.cloudy_seen`).
  - So mask false positives (a) remove usable observations from the model, and (b) inflate the "never observed" stratum that half of Sec. 6.2 is built on.
  - The s2cloudless settings (`3_protocol.tex:9`) are the coarse-resolution recommendations applied at 10 m.
  - A visual audit of about 100 random input dates and targets, reported as false-positive and false-negative rates, costs about two person-hours and two lines of text. **Needed (M4).**
- **Cloud shadows** are acknowledged as unmasked (`3_protocol.tex:10`) but not quantified. The SEN12MS-CR-TS loader ships the DSen2-CR cloud/shadow heuristic. Reporting the share of target pixels it flags as shadow, and the headline difference without those patches, is CPU-only.
- **A target-month histogram.** `numbers.json: protocol.target_month_counts` shows 57% of targets in January–February, 498 in May and 232 in June. A 4-line inset makes finding (iii) visible at a glance and could replace about 3 lines of prose.
- **Sentinel-1 details** that an RS reviewer expects: orbit direction / incidence-angle mix, S1–S2 time offset within each pair, terrain flattening. Also justify clipping VH to [−25, 0] dB: calm water and wet snow fall below −25 dB in VH, so they saturate.

### 4 Method

**Included that should not be:**
- The bridge exposition (`4_method.tex:16–30`, about 15 lines) explains a training device that the paper itself shows to be inert at inference. The honesty is good, but compress it to about 6 lines.

**Missing:**
- **The training-side consequence of the bridge.** `4_method.tex:29` notes that x₀ = (x_t − α_t x₁)/(1 − α_t) for any t < 1 at sampling. The same identity holds in training: x₁ is a conditioning input, so for every training draw with t < 1 the target is recoverable from the inputs by algebra.
  - With t ~ U[0.02, 1], α_t > 0.9 requires t > 0.936, so about 93% of draws carry a well-conditioned copy of the target in x_t.
  - The network learns the actual restoration task essentially only near t = 1.
  - This affects both arms of the main comparison equally, so it does not confound the +1.8 dB. It does bear on "the same backbone ties UnCRtainTS".
  - Text-only: one sentence. The t ≡ 1 control stays as the TODO.
- **Why output only four bands** while the masks (and the baselines) use 13 bands as input. `7_conclusion.tex:9` gives the SWIR consequence, not the reason.

### 5 Experimental setup

**Included that should not be:** nothing substantive. The five-way list of differences from the baselines (`5_setup.tex:14–19`) is exactly right.

**Missing:**
- **The nearest-clear baseline description is incomplete** (`5_setup.tex:11`). The text says pixels clear in no input are filled "with the median of the patch's filled pixels". In `scripts/protocol_manifest.py:57–60` that fill runs only `if filled.any()`. On the **421 patches (11.3%) with no clear input pixel at all**, the output is left as the mean of the three cloudy inputs: **6.92 dB, identical to the composite** *(R4)*. Fix the text, or use a defensible fallback. With a least-cloudy-input fallback the row would read 25.21 dB overall and 22.28 dB on never-observed pixels *(R4)*, instead of 24.60 / 21.47. That makes it the strongest trivial baseline. (M5)
- **Training scale:** patches or samples per epoch, total iterations, wall-clock V100-days per run. `5_setup.tex:29` gives the optimiser but not how much data or compute a run sees.
- **Seeds and checkpoints.** The paragraph is candid. It is silent, however, on the fact that **Table 3 compares a best-validation epoch-60 model against epoch-100 variants** on exactly the near/far axis that best-validation selection is said to bias. `5_setup.tex:33` says validation "rewards copying", i.e. near targets. See M2.
- `5_setup.tex:34`: "with α = 0.5 the temporal network gains +1.71 dB". Gains over what? Presumably over the α = 0.8 single-composite network. Say so.

### 6 Results

**Included that should not be:**
- `6_results.tex:114` and `:121` have overlapping paragraph headers ("Temporal gap and observed pixels", then "Observed pixels"). Rename the first "Temporal gap".
- `6_results.tex:133–134`: "lowers SSIM and raises LPIPS (0.203 to 0.219) … restores SSIM and LPIPS". The 0.203 and 0.219 are still in BGR order; the 0.174 they are compared with is RGB (Table 3 TODO). Until the re-score lands, the LPIPS half of these two clauses compares numbers on different scales. Drop it or wait.

**Missing:**
- **The nearest-clear baseline per ROI.**
  - `6_results.tex:40` says "The trivial baselines trail every network in PSNR". That is true of the means, but the no-learning nearest-clear composite **beats the temporal network on 4 of 13 ROIs** *(R4)*:

    | ROI | Nearest clear | Ours |
    |---|---|---|
    | America 1970/132 | 34.73 | 30.40 |
    | Africa 2017/32 | 32.29 | 30.91 |
    | America 1158/106 | 34.20 | 33.07 |
    | Europe 1868/142 | 26.71 | 26.24 |

  - It also beats it on the 898 fully observed patches: **32.30 vs 30.60 dB** *(R4)*.
  - This is the single most useful fact for an operational reader. A column in Table 2 costs no lines, because Table 2 has spare width.
- **Matched-checkpoint ablation numbers** (M2). They exist in the CSVs.
- **Where the temporal gain comes from.** Given the attention statistics, add a test-time "uniform weights over clear dates" probe (CPU, no training) and the attention statistics at the two coarser levels. If uniform weights lose < 0.2 dB, the fusion is a masked mean of per-date features plus a learned fill token, and the paper should say so. (M3)
- **The SAR probe by gap:** −1.40 dB on far targets (p = 0.006) vs −0.47 on near ones (`numbers.json: probe.sar_mean.diff_far/near`). This directly supports the paper's interpretation that far targets are a prediction task, and costs one clause.
- **The probe reference value.** The probes compare against a **CPU** no-probe run, which scores 29.13 dB, not the 29.10 dB GPU number in Table 3 (`numbers.json: probe.none_psnr`). On a per-patch basis, CPU and GPU inference of the same model differ by a median 0.12 dB, by > 0.1 dB on 59% of patches, and by up to 1.76 dB (W. Asia 1868/100 p20) *(R4)*. The mean shift is only +0.04 dB. Given finding (ii), the paper should report its own model's hardware sensitivity in one clause.
- **An EO-relevant metric.** NDVI MAE, computable from the predicted B4 and B8, or agreement with a land-cover classifier. The intro motivates "monitoring crops and forests" (`1_intro.tex:12`) but no result speaks to it.

**On the probe placeholders (`6_results.tex:140`).**
- The provisional PROBEA ≈ 18 dB is below copying the least-cloudy input (24.58 dB) and below the composite (21.55 dB). That is out-of-distribution collapse; it does not measure the bias's contribution.
- The `no_bias` probe also leaves the cloud mask in the date encoder's input (`models/backbone/temporal.py:180–181` zeroes only the bias).
- "The network depends on both" is correct. Add "removing either at test time is out of distribution, so the drop does not measure what the component adds", or omit the magnitudes.

### 7 Discussion, limitations and conclusion

**Included that should not be:** nothing. "Implications for use" (`7_conclusion.tex:5–6`) is the best paragraph in the paper.

**Missing:**
- `7_conclusion.tex:18`: "attention beats stacking the dates when an input lies near the target". It needs "(one seed)", and in fairness "and stacking is at least as good for distant targets".
- `7_conclusion.tex:21`: "We release the frozen test dates, per-patch scores and the scripts behind every number". It needs a URL (anonymous at review), a licence, and a statement on code and checkpoints. Without the checkpoints, the per-patch CSVs can be re-aggregated but not re-generated.
- **A benchmark limitation:** the benchmark withholds target-date SAR (`4_method.tex:8`), although Sentinel-1 acquired it. The far-target "prediction of another season" is therefore partly an artefact of the benchmark's information set, not of the physics. Operationally, an S1 acquisition within 6–12 days of the target almost always exists.
  - The preliminary −0.04 dB is from a single-composite run on the legacy split. It is correctly restricted to non-duplicated ROIs: on the duplicated ROIs the same comparison gives +0.89 dB *(R4, `results/ts_tsar` vs `results/ts_v1`)*, which looks like memorisation.
  - It says little about far targets specifically.
  - Worth one sentence in Limitations.

---

## 3. Claims against evidence

### 3.1 Abstract, introduction and conclusion claims

| # | Claim (location) | Evidence | Verdict |
|---|---|---|---|
| 1 | +1.8 dB [1.2, 2.3] on all 13 test regions (`0_abstract.tex:5`; `1_intro.tex:32`; `7_conclusion.tex:18`) | `diff_full_v1_psnr` = 1.76 [1.22, 2.29], 13/13, p = 0.0002. My recomputation: 1.76 [1.23, 2.30] | **Supported.** Intro gives the 1.0 dB best-val figure, the abstract does not. Add "(1.0 dB with best-validation checkpoints)" to the abstract for symmetry. |
| 2 | Against stacking: +2.2 dB near, −1.0 dB far, one seed (`0_abstract.tex:5`; `1_intro.tex:32`) | Table 3: full model at best-val epoch 60, stacked at epoch 100. Far: −0.98 [−1.75, −0.13], but the **sign-flip p is 0.077** *(R4)*, which the paper does not report. Matched epoch-100 checkpoints *(R4)*: no-DOY attention vs stacked gives near +1.43 [+0.43, +2.66], far **−0.37** [−0.75, +0.11] (p = 0.15); seed-1 full (ep 100) vs stacked (ep 100) gives near +1.82 [+0.43, +3.33], far −1.08 [−1.78, +0.03] (p = 0.13) | **Over-precise.** The direction (attention helps near targets) holds under every pairing. The magnitudes, and the far-target loss, depend on the checkpoint. See M2. |
| 3 | "per-pixel attention … biased by where each date is cloudy" fuses the dates (`0_abstract.tex:4`; `1_intro.tex:24`); composite "discards … how far that date is from the target" (`1_intro.tex:19`) | Finest scale: cloudy dates 0.13%; null token 95% on never-observed pixels; nearest clear date 43.3%, least cloudy 44.2%, equal weighting 42.6%; far targets 45.0% vs 43.7% (`numbers.json: attention`) | **Over-claimed in framing.** The mechanism is a masked average plus a fill token. "Temporal" selection is not shown (M3). |
| 4 | Benchmark hands the target as an input (32%), CPU tie-break (85%), January–February inputs, a third > 60 d, 12% snowy inputs vs 1% snowy targets (`0_abstract.tex:6`) | All reproduce (Table 3.2, rows 1–9) | **Supported.** |
| 5 | Ties UnCRtainTS overall, +0.5 [−1.3, +2.4] (`0_abstract.tex:7`) | `diff_full_unc_psnr` = 0.53 [−1.29, 2.40], p = 0.61 | **Supported.** "Tie" is the correct word. |
| 6 | Leads by 3.2 dB on far targets; the no-date backbone leads by 1.7 dB; the overall mean rests on one snowy ROI (`0_abstract.tex:8`) | 3.19 [1.31, 4.87], p = 0.016; 1.72 [0.51, 3.24], p = 0.006; leave-one-out −0.15 to +0.93 | **Supported.** The comparison is uncontrolled (M6), and the abstract should say "released weights". |
| 7 | "six findings that change what results mean" (`1_intro.tex:33`) | (vi) is a reproduction gap; (iv) affects only off-list pipelines | **Over-claim.** Text-only. |
| 8 | "a frozen list of test dates that makes results comparable across papers" (`1_intro.tex:33`) | The list exists in the repository. Comparability depends on adoption, and the frozen targets are the earliest tie on only 73% of patches (`protocol.target_is_earliest_tie`) | **Mild over-claim:** "enables". Also give the code rule (`kind="stable"`) as the reference definition. |
| 9 | "The trivial baselines trail every network in PSNR" (`6_results.tex:40`) | True of means. Nearest-clear beats ours on 4/13 ROIs and on fully observed patches (32.30 vs 30.60) *(R4)* | **Under-reports a negative.** |
| 10 | "the network depends on both" (`6_results.tex:140`) | Probe pending; provisional ≈ 18 dB is out-of-distribution collapse | **Wording risk.** See Sec. 2. |
| 11 | "attention averages the clear dates rather than selecting one" (`6_results.tex:141`; `2_related.tex:15`) | 43/44 vs 43 | **Supported, but under-exploited.** It undercuts claim 3 and should travel to the intro. |
| 12 | "Our probes show that the network relies on SAR, not that SAR is needed" (`7_conclusion.tex:12`) | −0.79 [−1.22, −0.33], p = 0.009; far −1.40 | **Supported and correctly worded.** The far/near split is an under-claim. |
| 13 | "it has 224 times the parameters of UnCRtainTS" (`7_conclusion.tex:6`) | 129.44 / 0.578 = 224 (`PARAMS` in `paper_tables.py`) | **Supported.** |

**Under-claims worth adding (no new compute):**
- SAR probe far vs near (−1.40 vs −0.47 dB).
- UnCRtainTS 13-band score under the corrected protocol (27.49 vs published 27.84).
- On the Fig. 2 "failure" row, our LPIPS is 0.08 against UnCRtainTS 0.28 (patch africa/ROIs2017/32/p123, *(R4)*). The PSNR loss is a colour shift with better structure, which the caption could say.

### 3.2 Spot-checks of numbers in the text (29 items; all recomputed by me from the CSVs unless noted)

| # | Text (location) | Paper | Source checked | Value | OK? |
|---|---|---|---|---|---|
| 1 | Target among inputs (`3_protocol.tex:18`) | 32%, 1,196 / 3,716 | `test_manifest.csv` (UnCRtainTS protocol, `target_in_inputs`) | 1,196; 0.3219 | ✓ |
| 2 | UnCRtainTS on those / the rest (`:19`) | 37.4 / 26.2 | `numbers.json: protocol.unc_psnr_target_*` | 37.43 / 26.25 | ✓ |
| 3 | Ties, median (`:22`) | 85%, eight | manifest `n_tied_least_cloudy > 1` (not in `numbers.json`) | 84.96%, median 8 | ✓ |
| 4 | Earliest tie (`:23`) | 73% | `protocol.target_is_earliest_tie` | 0.732 | ✓ |
| 5 | Targets differ across node types (`:24`) | 60% | `test_manifest.csv` vs `test_manifest_c3003.csv` | 60.04% | ✓ |
| 6 | L2 weights; ours (`:24–25`) | 28.69 / 28.16; 28.42 / 27.89 | `uncrtaints_*/…/test_metrics(_c3003).csv` | 28.69 / 28.16; 28.42 / 27.89 | ✓ |
| 7 | Gap stats (`:30`) | median 15 d; 34% > 60 d; 16% > 120 d | manifest `min_gap_days` | 15; 34.3%; 15.9% | ✓ |
| 8 | Snow (`:38`) | 448 (12%); 46 targets; 23 overlap; 2/3 from E1970/20; 94% | `snow_per_patch.csv` | 448; 46; 23; 297/448 = 66%; 94.3% | ✓ |
| 9 | Target cloud (`:10`) | 10%; 2%; ≤ 0.03 dB | manifest `target_coverage`; `numbers.json: target_cloudy` | 10.3%; 2.0% (76); max change 0.033 | ✓ |
| 10 | **Nearest clear pixel row** (Table 1) | 24.60 / 21.47 / 27.12 / 0.1054 / 0.739 / 15.60 / 0.299 / ∞ | `trivial_nearest_clear/ours` and `/uncrtaints` | 24.60 / 21.47 / 27.12 / 0.1054 / 0.739 / 15.60 / 0.299; exact copies on 31.35% | ✓ values; **✗ description** (Sec. 5 fill rule does not apply on 421 patches) |
| 11 | Proximity vs cover on observed pixels (`6_results.tex:40`) | 27.12 vs 27.27 | as above | 27.12 vs 27.27 | ✓ |
| 12 | Temporal fusion (`6_results.tex:43`) | +1.76 [1.22, 2.29], 13/13, p = 0.0002, 78% of patches | four seed CSVs | 1.759 [1.23, 2.30], 13/13, p = 0.00024, 78.0% | ✓ |
| 13 | Split gains (`:44–45`) | +1.58 / +1.42; +1.91 / +1.47; +1.75 (12/12); seeds +1.86 / +1.66; best-val +1.04 | `numbers.json` | identical | ✓ |
| 14 | vs UnCRtainTS (`:48–49`) | +0.53 [−1.29, 2.40], 6/13, p = 0.61; leave-one-out −0.15 … +0.93 | recomputed | 0.535 [−1.25, 2.40], 6/13, p = 0.612 | ✓ |
| 15 | vs U-TAE (`:53`) | +1.51 [0.32, 2.69], 9/13, p = 0.04 | recomputed | 1.513, 9/13, p = 0.042 | ✓ |
| 16 | Europe 1970/20 (`:108–109`) | UnCRtainTS 18.3, U-TAE 21.1; on snow patches 26.1 / 23.9 / 18.1 / 16.8 | recomputed | 18.28, 21.05; 26.13 / 23.85 / 18.09 / 16.81 | ✓ |
| 17 | No-snow (`:112`) | −0.10 [−1.70, 1.36], 6/12, p = 0.91 | recomputed | −0.096, 6/12, p = 0.911 | ✓ |
| 18 | Far / near (`:116`) | +3.19 [1.31, 4.87], 6/8, p = 0.02; −0.85, p = 0.37 | recomputed | 3.19 [1.31, 4.76], 6/8, p = 0.0156; −0.85, p = 0.367 | ✓ |
| 19 | No-date backbone far (`:117`) | +1.72 [0.51, 3.24], 8/8, p = 0.006 | recomputed | 1.72 [0.51, 3.18], 8/8, p = 0.0059 | ✓ |
| 20 | Fully observed and paste-back (`:123–125`) | 898; 2.88; 30.60 → 32.13; +0.19 | recomputed / `numbers.json` | 898; 2.877; 30.60 → 32.13; 0.19 | ✓ |
| 21 | Ablation (`:132–136`, Table 3) | −0.08; +0.84; +1.10 (p = 0.04, 8/13); +2.19 / −0.98; −0.29 | `numbers.json: abl_*` | identical | ✓ (but see M2) |
| 22 | **SAR probe** (`:139`) | −0.79 [−1.22, −0.33], 10/13, p = 0.009; −1.12 never-observed; +0.04 fully observed | `probes_a08_s42/{none,sar_mean}` | −0.789 [−1.22, −0.35], 10/13, p = 0.0088; −1.12; +0.04 | ✓ (reference is the CPU run, 29.13 dB) |
| 23 | **Attention** (`:141`) | 95% / 7%; 43% / 44% vs 43% | `attention_stats.csv`, pixel-weighted | 95.3% / 7.1%; 43.3% / 44.2% vs 42.6% | ✓ pixel-weighted (patch-weighted: 87% / 8%; 46% / 49% vs 45%). State the weighting. |
| 24 | Sampling steps (`4_method.tex:29`) | 29.07 / 29.10 / 28.83 | `ts_temporal_a08_official/…/nfe{1,3,10}` | 29.07 / 29.10 / 28.83 | ✓ |
| 25 | Parameters (`4_method.tex:41`; `5_setup.tex:19`) | 129.4 M; 1.4 M; 0.6 / 1.3 M | `PARAMS` | 129.44; 1.39; 0.578 / 1.263 | ✓ |
| 26 | Fig. 2 caption | 84th / 93rd / 14th percentile; −4.3 dB | seed-1 vs UnCRtainTS per patch (p48, p5, p123) | 83.5 / 92.7 / 13.5; −4.27 | ✓ |
| 27 | 13-band rescore (`3_protocol.tex:43`) | 28.98 vs 27.84; U-TAE 27.54 vs 27.05 | `PSNR_13` column | 28.98; 27.54 | ✓ |
| 28 | Target-date SAR (`4_method.tex:8`) | −0.04 dB on non-duplicated ROIs | `ts_tsar` vs `ts_v1` | −0.041 (duplicated ROIs: +0.89) | ✓ (the meta-review's "−0.01" is stale) |
| 29 | Seeds / validation (`5_setup.tex:33–34`, Table 1 ±) | 69% / 24%; 27.94 / 27.72; +1.71; ±0.04 / ±0.14 | `numbers.json: paste_*`, `ckpt.*`; seed CSVs | identical; ±0.038 / ±0.140 | ✓ |

**Numbers found wrong:**
- No number in the text disagrees with `numbers.json` or the CSVs.

**Inconsistencies found:**
1. **Nearest-clear fill rule.** `5_setup.tex:11` describes a fill that the code (`scripts/protocol_manifest.py:57–60`) does not apply on 421 patches (11.3%). On those patches the row scores 6.92 dB, as the composite does.
2. **Fig. 2 row 1 mask label.** Input t₃ is labelled "100% cloud", in agreement with the manifest (coverage 1.00000), but the image shows mostly clear ground. This is a mask problem, not a typo (M4).
3. **Fig. 1 vs Fig. 2.** Fig. 1 labels the same patch's t₂ "99%" (hand-entered in `figures/method.tex:20`); Fig. 2 labels it "100%" (manifest 0.99512, rounded). Trivial.
4. **Table 3 LPIPS.** It mixes BGR (mask, stacked, no-DOY rows) and RGB (single composite, full) values. Acknowledged as a TODO, but the prose at `6_results.tex:133–134` already compares across the two.

### 3.3 Statistics: interval and test still disagree in five places

Round 3 aligned the estimands, which was the right fix. The 95% **percentile** bootstrap over 8–13 clusters is still known to under-cover, and it now disagrees with the exact sign-flip test in five places:

| Comparison (location) | Interval | p |
|---|---|---|
| Never-observed pixels vs UnCRtainTS (`6_results.tex:51`) | [+0.02, +2.52] | 0.11 |
| Near × observed (`:122`) | [−3.03, −0.03] | 0.09 |
| > 90% never observed (`:126`) | [+0.68, +5.48] | 0.13 |
| Fully observed patches (Fig. 3b) | [−4.25, −0.07] | 0.15 |
| **Attention vs stacking, far** (`:135`, abstract) | [−1.75, −0.13] | **0.08** *(R4; not reported)* |

**Fix (text-only):** treat the sign-flip p as primary, and either invert it for intervals or state once in Sec. 5 that "with 8–13 ROIs the percentile interval is anti-conservative; we judge significance by the sign-flip test". Then the abstract's "loses 1.0 dB beyond" must carry its p.

---

## 4. Format against published satellite-imagery conference papers

Comparators: UnCRtainTS (CVPRW/EarthVision 2023), SEN12MS-CR-TS (TGRS 2022), DSen2-CR (ISPRS 2020), AllClear (NeurIPS D&B 2024), and typical IGARSS cloud-removal papers.

| Convention | Typical practice | This paper | Request |
|---|---|---|---|
| Length | 8 pages + references | Ends exactly at the bottom of p. 8 without the TODO boxes (I rebuilt a copy with `\TODO` disabled); spills about 10 lines onto p. 9 with them. **Zero slack.** | Every addition needs a matching cut. Candidates: compress the bridge (about 9 lines), the "Diffusion and bridges" paragraph (about 3), contribution bullet 3 (about 3). |
| Structure | Intro / Related / Data / Method / Experiments / Conclusion | Same, with the protocol section before the method | Good: the audit-first order is justified. |
| Study-area figure | World map of ROIs (SEN12MS-CR-TS has one); climate or land-cover context | Latitude column only | A small inset map, or a Köppen letter per ROI in Table 2. The climate argument (`6_results.tex:119`) needs it. |
| Dataset statistics | Table of samples, cloud-cover distribution, dates | In prose | A target-month / gap histogram (Sec. 2 above). |
| Main table | Methods × metrics, Params (often FLOPs / time) | Methods × metrics, RMSE; params in text; time/FLOPs TODO | Fine once timing lands. The "±" (half seed difference) is unusual; the caption explains it. |
| Per-region results | Rare | Table 2 per ROI | **Better than the norm.** Add a nearest-clear column. |
| Qualitative figure | RGB with stated stretch, error or difference maps, sometimes NIR false colour, failure case | Stretch stated, failure case: good. No mask overlays on inputs, no error maps, no NIR, though B8 is predicted | Overlay mask contours on the inputs. In a paper whose fusion is driven by the mask, the row-1 "100% cloud" label over a visibly clear image is exactly what a reader needs to see. One median example instead of three favourable ones. |
| Line plots | Points with intervals | Fig. 3a has no intervals, and its 61–120 d dip is 37% Europe 1970/20 snow patches (37.9% of the bin is snow) *(R4)* | Mark the no-snow curve, or footnote the dip. Without snow that bin reads UnCRtainTS 22.42 / ours 24.27 dB *(R4)*. Add the nearest-clear curve as the floor. |
| Metrics | PSNR, SSIM, SAM, RMSE/MAE; definitions | All defined precisely (`5_setup.tex:22–24`) | Good. Add NDVI MAE when possible. |
| Statistics | Usually none | ROI bootstrap and sign-flip | **Far better than the norm.** See 3.3 for the residual issue. |
| Reproducibility | Code link (UnCRtainTS, DSen2-CR, AllClear release code and weights); compute budget | One sentence (`7_conclusion.tex:21`), no URL, no code/checkpoint statement, no compute budget | Three lines: anonymous URL, what is released (manifest, CSVs, scripts, code, checkpoints), licence, V100-days per run. |
| Related work | 30–50 references, including dataset/benchmark lineage | 37 cited | AllClear positioning; mask validation; gap filling; EO leakage/spatial CV (Sec. 2). |
| Venue header | Workshop kit | "CVPR 2027 Submission" header | Use the EarthVision header if the 2027 kit provides one. |

---

## 5. Score and ranked changes

**Score: 3 / 5 (borderline, leaning accept). Confidence 4 / 5.**

**Justification.** The audit is a genuine, verified contribution:
- Every audit number I recomputed (29 spot-checks, including all the newest) matches.
- The finding that a CPU-dependent tie-break moves a released baseline by as much as the inter-model gap is the kind of result EarthVision should publish.
- The released manifest makes the benchmark usable again.
- The statistics (ROI resampling, exact sign-flip tests, leave-one-ROI-out, Marmara pooling) and the candour of "Implications for use" are well above the workshop norm.

What keeps the paper at borderline is the method half:
- Its headline claim against stacking compares a best-validation epoch-60 model with epoch-100 variants, on exactly the near/far axis that validation selection biases. Under matched checkpoints the far-target loss is −0.37 or −1.08 dB depending on the pairing, and the reported −0.98 has an unreported sign-flip p of 0.08.
- The attention statistics show the fusion masks cloudy dates and averages clear ones, so "temporal" selection, the stated motivation, is not demonstrated.
- The cloud mask that drives the fusion visibly fails on the paper's own showcase patch.
- The new nearest-clear baseline is described inaccurately for 11% of patches, and the paper hides that it beats the 129 M network on 4 of 13 ROIs.

None of these needs a GPU to fix in text. With the text-only Major items below (M1–M3, M5, M7, plus the mask audit M4, which is person-hours), I would move to **4 (weak accept)**.

### Major (ranked)

1. **M1. Reframe around the audit** (text-only).
   - Abstract: audit findings first, then the protocol re-scoring of released baselines, then the temporal network as a case study.
   - Contributions: audit first.
   - Recast "six findings" as four sampler properties plus two reproducibility notes.
   - Present the UnCRtainTS/U-TAE numbers as "released weights re-scored on frozen samples".
2. **M2. Fix the attention-vs-stacking claim** (text-only now; the seed-42 epoch-100 retrain needs experiments).
   - Report the sign-flip p for the far result (0.08).
   - Add the matched epoch-100 comparisons: no-DOY attention vs stacked, near +1.43 / far −0.37 (p = 0.15); seed-1 full vs stacked, near +1.82 / far −1.08 (p = 0.13).
   - In the abstract, keep only the robust statement: "attention beats stacking for targets with a nearby input; for distant targets stacking is at least as good (one seed)".
3. **M3. Describe the fusion as what the statistics show** (text-only, plus a cheap CPU probe).
   - At the finest scale it masks cloudy dates (0.13%), averages clear ones (43% vs 43% chance, also for far targets) and routes never-observed pixels to a target-date-conditioned null token (95%).
   - Remove or soften the "how far that date is from the target" motivation (`1_intro.tex:19`).
   - Run a test-time "uniform weights over clear dates" probe and report coarse-level attention statistics, to locate the +1.8 dB.
4. **M4. Validate the cloud mask** (needs a small new experiment: about two person-hours or one detector pass; CPU).
   - Fig. 2 row 1's t₃ is "100% cloud" (manifest 1.00000) but visibly mostly clear, and 48% of all input dates are fully masked.
   - The fusion deletes masked dates, and the "never observed" strata depend on the mask.
   - Report false-positive and false-negative rates on about 100 random input dates and targets, or agreement with a second detector.
   - Overlay mask contours in Fig. 2.
5. **M5. Correct and use the nearest-clear baseline** (text-only, plus an optional CPU rerun).
   - Fix `5_setup.tex:11`: on 421 patches the output is the cloudy-input mean (6.92 dB). Better, re-run with a least-cloudy fallback (row ≈ 25.21 / 22.28 dB).
   - Add a nearest-clear column to Table 2.
   - Qualify `6_results.tex:40`: the baseline beats our model on 4/13 ROIs and on fully observed patches (32.30 vs 30.60 dB).
6. **M6. Uncontrolled baseline comparison** (needs experiments: UnCRtainTS retrain, about 2 GPU-days).
   - I accept the deferral for a workshop, provided M1's framing is adopted and the abstract says "released weights".
   - If the retrain lands, it becomes the most valuable row in the paper.
7. **M7. Make the sign-flip test primary** (text-only).
   - Five intervals exclude zero while p ≥ 0.08 (Sec. 3.3).
   - One sentence in Sec. 5, and re-word claims that rest on the interval alone.

### Minor (ranked)

1. **AllClear positioning** and the missing related-work lines: mask validation, gap filling, EO leakage/spatial CV (text-only).
2. **Probe wording and reference** (text-only):
   - the probe reference is the CPU run (29.13 dB);
   - CPU/GPU per-patch spread: median 0.12 dB, max 1.76 dB;
   - `no_bias` leaves the mask in the date encoder;
   - ≈ 18 dB is out-of-distribution collapse, not contribution.
3. **Attention weighting** (text-only): say "pixel-weighted" (patch-weighted: 87% / 8%; 46 / 49 vs 45).
4. **Table 3 LPIPS** (needs the queued re-score, inference only): mixed BGR/RGB. Hold the LPIPS clauses at `6_results.tex:133–134` until then.
5. **Fig. 3a** (figure-only): note or remove the snow-driven 61–120 d dip (37% Europe 1970/20); add the nearest-clear floor; add intervals.
6. **Fig. 2** (figure-only): mask contours; one median example; NIR false colour optional.
7. **Bridge training leak** (text-only): one sentence that for t < 1 the target is algebraically recoverable in training too. The t ≡ 1 control (needs experiments) remains deferred; I agree with that deferral, because both arms share it.
8. **Finding (vi)** (text-only): move it to Sec. 5 and add the 27.49 dB 13-band score under the corrected protocol.
9. **SAR probe by gap** (text-only): far −1.40 vs near −0.47 dB.
10. **Target-date SAR as a benchmark limitation** (text-only): one sentence; note that the −0.04 dB is preliminary, single-composite and legacy-split.
11. **Reproducibility statement** (text-only): URL, licence, what is released, V100-days, training samples per epoch.
12. **Timing and FLOPs** (needs a measurement, already a TODO).
13. **NDVI MAE or a land-cover judge** (needs an inference pass). Recommended for the camera-ready; it is the EO-relevant metric the introduction promises.
14. **Sentinel-1 details** (text-only): orbit/incidence mix, S1–S2 offset, VH clip bound.
15. **Conclusion qualifiers** (text-only): "(one seed)" at `7_conclusion.tex:18`; "enables comparability" at `1_intro.tex:33`.
16. **Editorial** (text-only):
    - overlapping paragraph headers in 6.2;
    - "gains +1.71 dB" over what (`5_setup.tex:34`);
    - `1_intro.tex:18` "more capacity and stronger losses";
    - Fig. 1 "99%" vs Fig. 2 "100%";
    - why the protocol-tie illustration under the UnCRtainTS protocol uses the L₂ weights rather than the main UnCRtainTS model (`3_protocol.tex:24`).

---

## 6. Round-3 points: addressed or not

I read `round3_senior_reviewer.md` and `meta_review_round3.md` after writing Sections 1–5.

### Addressed in the current text

| Point | Status |
|---|---|
| **M1** (claims attached to the wrong evidence) | Largely addressed. The attention is credited with the near/far result against stacking, the far lead is stated as half the backbone's, and the no-DOY argument is reworded (φ still carries doy\*; `6_results.tex:136`). The "far × never-observed" result is in prose (`:122`) and U-TAE SSIM/LPIPS 13/13 is in (`:53`). Title changed to the audit-first version. *Residual:* the fix moved the method claim onto Table 3's mixed-checkpoint comparison (my M2), and the conclusion lacks "(one seed)". |
| **M5** (statistics) | Addressed in substance: one estimand, ROI sign-flip, ≥ 20-patch rule, exploratory label (`5_setup.tex:25–26`), Marmara pooling (`6_results.tex:116`). *Residual:* percentile intervals vs p (my M7). |
| **M7** (format) | Mostly addressed: RMSE column; Fig. 2 stretch/SAR caption; three rows with percentiles; failure row; Fig. 1 caption shortened. Fits 8 pages without TODOs (verified by rebuild), with zero slack. *Residual:* the reproducibility statement still lacks URL, code/checkpoints and compute. |
| **M4** (RS soundness), partly | Done: latitude range (34°S–49°N) and Australia label; snow–mask interaction (1,389 vs 448); snowy-target numbers; target-cloud exclusion (≤ 0.03 dB); climate structure of the split; L1C illumination and shadow limitations; target-date SAR sentence (−0.04 dB, which matches the CSVs; the meta-review's "−0.01" is stale). |
| **M6** (probes and attention statistics), partly | SAR probe done and correctly worded as reliance; attention statistics done; bias/null probes pending (placeholders). |
| **Minors** | m2 (stable-sort clause and 73%), m8 (percentiles, failure row), m9 (initialisation: "no weights are copied"), m10 (five validation steps stated), m11 (patch means in the Table 1 caption), m15 (repeated sentence removed), m16 ("drawn uniformly"). |

### Not addressed, or only partly

- **m1 (BAP fills cloud with cloud): only partly fixed.** The patch-median fill was added, but it is skipped when a patch has no clear input pixel. On those 421 patches (11.3%) the baseline still outputs the cloudy mean (6.92 dB), and the text does not say so. My M5.
- **M4, mask audit / second detector / co-registration: deferred for page budget.** **I disagree with deferring the mask audit.** It needs no GPU, costs about two person-hours and two lines, and the paper's own Fig. 2 row 1 shows a likely false positive on the patch used to illustrate the method. Co-registration can stay deferred.
- **M6, probe (b) variant that also blanks the mask fed to the date encoder: not adopted.** `no_bias` zeroes only the bias. That is acceptable if the wording says so (my Minor 2).
- **M3, one checkpoint rule (seed-42 epoch-100 retrain) and a third seed: deferred for GPU.** **I think this deferral is now costlier than the meta-review judged.** Because the M1 fix moved the method claim onto Table 3's near/far comparison, the abstract's method claim now rests on the mixed checkpoints. If the retrain cannot be scheduled, the text must use the matched epoch-100 comparisons that already exist (my M2). If it can, it should take priority over the third seed.
- **M2 (UnCRtainTS retrain): deferred for GPU.** I agree the deferral is acceptable for a workshop, *provided* the comparison is framed as a re-scoring of released weights (my M1/M6). The abstract is close but should say "released weights" explicitly.
- **t ≡ 1 control: deferred.** I agree, because both arms share the bridge. Add the training-leak sentence (my Minor 7).
- **m13 (related work): deferred for page budget.** I disagree for AllClear only. One sentence is needed, because AllClear is the obvious "why not another benchmark" answer (round-3 question 1 is still unanswered). The rest can wait.
- **m5 (NDVI): deferred to the journal version.** Acceptable for a workshop, but it is one inference pass and the introduction promises crop and forest monitoring.
- **m6 (Fig. 3a intervals): deferred.** Acceptable, but the snow-driven 61–120 d dip now deserves a note (my Minor 5).
- **Also still open:**
  - round-3 questions 2 (test-time T sweep), 5 (nearest-T operational protocol) and 17 (why the single model rather than the released ensemble);
  - M4.9 Sentinel-1 acquisition details;
  - m12 capacity.

  All are fine to leave for a workshop, but expect them.
- **New this round (not raised in round 3):**
  - the matched-checkpoint sensitivity of the near/far attention result (M2);
  - the attention statistics contradicting the temporal motivation (M3);
  - the Fig. 2 mask false positive (M4);
  - the nearest-clear fallback and its 4/13 ROI wins (M5);
  - the five interval/p disagreements, including the unreported p = 0.08 (M7);
  - the CPU/GPU per-patch spread of the probe reference (Minor 2);
  - the snow-driven Fig. 3a dip (Minor 5);
  - the 27.49 dB 13-band corrected-protocol score (Minor 8).
