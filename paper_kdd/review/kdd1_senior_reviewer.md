# KDD 2027 AI for Sciences track (Cycle 2): review

**Paper:** "What Does SEN12MS-CR-TS Measure? A Protocol Audit and Cloud-Aware Temporal Attention for SAR–Optical Cloud Removal"
**Version reviewed:** `paper_kdd/main.pdf` built from commit 58aa169 (10 pages; the main text ends in the right column of page 8, references follow on the same page, Appendices A–B on pages 9–10).
**Reviewer profile:** remote sensing (Sentinel-1/2, image time series, cloud removal), deep learning for EO, past KDD ADS/AI4Science reviewer and AC.

---

## 0. What I checked against the repository

I did not take the numbers on trust. I re-derived them in scratch scripts (`python3 -I`, pandas) from `results/protocol/test_manifest.csv`, `test_manifest_other_node.csv`, `snow_per_patch.csv`, `roi_location.csv`, the audit CSVs, and the per-patch metric CSVs of every model in Tables 2–5. I also re-implemented the ROI sign-flip test and its inversion.

- **These match the paper:**
  - Target among the inputs: 32.2% (1,196 patches).
  - Far (>60 d) targets: 34.3%; >120 d: 15.9%; median gap 15 d.
  - Ties: 85% of patches, median 8 tied dates.
  - 76 targets with >1% of the patch masked; 48.7% of input dates fully masked ("half").
  - 898 fully observed patches.
  - Snow counts: 448, 46, 23 and 1,389. Two thirds of the snowy-input patches are in Europe 1970/20, and 32 of the 46 snowy targets are near Tianjin.
  - Cross-processor: 60% of targets differ, 72% far on the second set, 22% target-in-input. The frozen targets are the earliest tied date on 73% of patches.
  - Every cell of Table 4. Every interval and p-value in Table 3 that I recomputed (for example +0.53 [−1.65, +2.62], p = 0.61; far +3.19 [+0.62, +5.29], p = 0.016).
  - The ablation, probe and attention numbers, checked against `paper/numbers.json`.
  - ROI coordinates: Tianjin, Mojave Desert, northern Queensland and western Serbia are all correct.
- **The code matches the text:**
  - Training sampler: a random date with <0.1% cloud as target, three random inputs with 10–100% cloud.
  - Evaluation: first-T inputs, with an exclusion flag.
  - Attention: bias `log(clamp(1−cloudy, 1e−4))`, a null token whose value is shifted by `e`, and a zero-initialised output projection.
  - Parameter counts: 129.44 M and 128.05 M, so the temporal branch has 1.4 M.
- **Problems found.** They are detailed in W1, W2 and W9, and listed in §7.
  - One contribution statement is contradicted by the paper's own numbers.
  - Several headline numbers hold only under the checkpoint rule that was partly chosen on test data.
  - A few smaller statements go beyond the evidence.

---

## 1. Summary

Sentinel-2 time series feed crop, forest and land-cover monitoring. Clouds leave gaps in them, and the gaps are filled with models that combine several cloudy optical acquisitions with cloud-penetrating Sentinel-1 SAR. In practice these models are ranked by one PSNR on the SEN12MS-CR-TS test split. The paper asks what that number measures. It re-implements the reference test sampler and reports six properties (Table 1):

- (i) With default settings the target is one of the inputs on 32% of patches.
- (ii) Inputs are always the first three acquisitions of 2018 (January–February), while the target is the clearest date of the year. One third of targets are therefore more than 60 days from every input, and the benchmark mixes near-simultaneous gap filling with seasonal prediction.
- (iii) Snow or ice in the inputs is rarely present in the targets and is concentrated in one Balkan ROI.
- (iv) The "least cloudy" rule is a tie on 85% of patches, and NumPy's unstable, processor-dependent sort picks different targets on different CPUs (60% of patches differ).
- (v) Three test ROIs are duplicated in the training archive.
- (vi) Published UnCRtainTS/U-TAE scores lie between the authors' re-runs with and without the target.

The authors then freeze the test dates, exclude the target, re-run the released UnCRtainTS and U-TAE on the same samples, and analyse results by temporal gap, never-observed area and snow, with ROI-level inference.

As a "case study" they add a 1.4 M-parameter per-date encoder with cloud-biased per-pixel attention to a 128 M-parameter SAR–optical restoration network that otherwise sees only a cloud-aware composite.

- The per-date branch raises PSNR by 1.0–1.8 dB, depending on the checkpoint rule.
- Against UnCRtainTS there is no significant overall difference, and the nominal lead comes from the snowy ROI.
- On far targets the network is about 3 dB better, but the composite-only network already has half of that margin.
- On fully observed patches it is worse than both UnCRtainTS and a nearest-clear-pixel baseline.
- Learned attention weights are close to equal weighting of the clear dates.

**What it offers EO science:** a corrected, reproducible protocol and the evidence that one benchmark score hides at least three different tasks (copying, near-date gap filling, seasonal prediction/snow removal). That matters for anyone who chooses a reconstruction model to feed phenology or change-detection products.

---

## 2. Fit to the AI for Sciences track

**(1) Unique data and analysis.** The data are an existing benchmark, which the call names as "less preferred … without special considerations". The special considerations here are real and substantial:

- target exclusion;
- frozen, processor-independent dates;
- stratification by acquisition calendar and by snow, with a visual snow audit and a visual mask audit;
- removal of duplicated tiles;
- ROI-level inference to respect spatial autocorrelation.

However, the paper presents them as an ML-benchmark audit ("properties of the test protocol"), not as EO properties that drive methodology. A reviewer from outside EO will not immediately see why the acquisition calendar, s2cloudless snow confusion or spatial autocorrelation are domain-specific considerations. **Partially met**; fixable by framing (see M10).

**(2) Focus of studies.** The science question (which gaps can be filled, and does the benchmark tell us) fits the track well. The method part works against this criterion.

- The base network is a 129 M-parameter U-Net with 28 NAFBlocks at the lowest level, a separate SAR encoder, channel cross-attention, a Vision Mamba bottleneck, a cosine-schedule bridge with a 3-step sampler, EMA and an LPIPS loss. That is the "unnecessarily complicated framework" the call warns about.
- The paper's own evidence says most of it is not needed for the scientific claims. The bridge acts as a one-step regressor (1 vs 3 steps: 29.07 vs 29.10 dB). The learned attention weights can be replaced at test time by clear-fraction weights for −0.14 dB. Target-date conditioning removal costs −0.29 dB (n.s.). The Vim/SAR blocks are not ablated.
- Since the 1.4 M temporal branch is the only intervention studied, the presentation should make that explicit and push the base network into one paragraph and the appendix.
- **Partially met.**

**(3) Interdisciplinary collaboration.** The current author block is one author with a computer-science affiliation (a placeholder, I understand). As it stands it falls into the call's "AI-only author lists are less preferred". The paper would benefit from at least one co-author with an EO/geography/agronomy affiliation who visibly contributed: the snow and mask audits (§3 iii, §8), interpretation of the seasonal results, and the downstream relevance. The author list is frozen at abstract registration on **18 Jan 2027**, a week before the paper deadline, so this must be settled first. **Not met as submitted.**

**(4) Ethics, fairness, limitations.** A separate section with the required title sits inside the 8 pages and covers data openness, absence of personal data, geographic bias, misuse (reconstructions taken as evidence) and a concrete mitigation (per-pixel never-observed flag and gap map). It meets the requirement. It lacks:

- a licence statement;
- an explicit "no consent needed" line;
- the point that persistently cloudy humid tropics, where gap filling matters most, are absent from the test set;
- total compute across all runs, not per network.

**Met, could be stronger.**

**Better placed elsewhere?** Not the Research track: the method is incremental and does not beat the released baseline overall. The Datasets & Benchmarks track is a plausible alternative, because the strongest contribution is a benchmark audit and a corrected protocol. An AC could redirect the paper if it reads as benchmark-only. To stay in AI for Sciences, the paper has to show that the audit changes conclusions an EO user cares about. In its current form it says so in one abstract sentence and does not demonstrate it with a domain quantity (NDVI, land cover, phenology). Should-items S1–S3 do this cheaply.

---

## 3. Strengths

- **S-a. A useful, concrete audit (§3, Table 1, Fig. 1).**
  - The target-in-input leak (32%; UnCRtainTS 37.4 dB on those patches vs 26.2 dB elsewhere) is a clear and checkable problem.
  - The processor-dependent tie-break (60% of targets change between an AVX2 and a non-AVX2 Xeon under the same NumPy) is a striking reproducibility finding with immediate consequences. UnCRtainTS moves from 28.42 to 27.89 dB, by up to 4.9 dB on one ROI.
  - Both are documented with manifests that let others reproduce them.
- **S-b. Honest statistics (§5 Statistics, Table 3, App. A).**
  - ROIs are treated as the unit and tested with an exact sign-flip test with inverted intervals. This is the right answer to spatial autocorrelation, and it is rare in this literature.
  - Leave-one-ROI-out, a pooled Marmara cluster, a threshold sweep (30–120 d) and a second target set all support the far-target result.
  - Subset analyses are labelled exploratory, and seed variation is acknowledged.
- **S-c. Transparency about decisions made on test data.**
  - §5 discloses that the seed-1 epoch rule and β were chosen after seeing test scores, and the abstract gives the best-validation gain (1.0 dB) next to the other one (1.8 dB).
  - This candour is unusual and to the authors' credit, although it creates W2.
- **S-d. Strong, sensible baselines.** The nearest-clear-pixel baseline (best-available-pixel compositing, §5) and the least-cloudy-input baseline expose that the learned network loses to simple copying on fully observed patches (30.60 vs 32.30 dB). Most papers in this area omit such baselines.
- **S-e. The composite network as an internal control.** Comparing composite and temporal networks that are identical apart from the 1.4 M branch is a clean intervention. The ablation separates mask input, stacking and attention (Table 5), and the attention probes (95% null weight on never-observed pixels; near-equal date weights) are informative about what the model actually does.
- **S-f. Self-critical discussion.** The paper says the network is worse on visible pixels, gives no uncertainty and removes snow, and it recommends per-pixel provenance flags. These are good scientific practice for products that enter downstream analyses.
- **S-g. Reproducibility.** Frozen test dates for two processors, per-patch scores for every row and evaluation code are promised. The repository already contains them, so the claims are auditable.

---

## 4. Weaknesses

**W1. A contribution statement is contradicted by the data (§1, contribution 2).**
- The bullet says the comparison finds "that the individual dates pay off mainly for targets in another season".
- In the paper's own numbers, the individual dates (temporal − composite network) help **more** for near targets:
  - main rule: +1.91 dB near vs +1.47 dB far (Table 3: Δ minus the last column);
  - best-validation rule: +1.26 [+0.53, +2.03] near vs +0.63 [+0.07, +1.08] far.
- The ablation agrees: attention beats stacking only on near targets (§6.3).
- What is concentrated in far targets is the lead over UnCRtainTS, and the composite-only network already has much of it. The bullet needs rewording (M1).

**W2. Headline numbers depend on the checkpoint rule that was partly chosen on test data (abstract, Table 2, §6.1–6.2).**
- Two-seed means mix seed 42 at best-validation (epoch 60/94) with seed 1 at epoch 100. The epoch-100 rule was adopted after seeing that seed 1's best-validation checkpoints scored low on test (§5).
- The abstract gives both rules only for the temporal-vs-composite gain. I recomputed the other headline numbers under the best-validation rule for both seeds, which is the only fully pre-specified rule available:

| Claim (temporal network) | Paper (mixed rule) | Best-validation, both seeds |
|---|---|---|
| vs UnCRtainTS, all patches | +0.53 [−1.65, +2.62] | +0.10 [−1.62, +1.76], p = 0.91 |
| vs UnCRtainTS, far (>60 d) | +3.19 [+0.62, +5.29] | **+2.37 [+0.75, +3.81], p = 0.008** |
| composite vs UnCRtainTS, far | +1.72 ("half") | +1.74 (**three quarters** of 2.37) |
| vs UnCRtainTS, near | −0.85 | −1.09 [−2.50, +0.62] |
| SSIM (UnCRtainTS 0.835) | 0.846 (bold) | 0.833 (below UnCRtainTS) |

- The qualitative conclusions survive: no overall difference, a significant far-target lead, worse on near and visible pixels.
- Three statements do not survive unchanged:
  - "3 dB better", which is 2.4–3.2 dB depending on the rule;
  - "half of this margin", which is half to three quarters;
  - the bold SSIM in Table 2.
- The far-target margin of the seed-1 best-validation checkpoint (epoch 10) alone is +1.51 dB.
- β = 0.8 was also restored after a test-set comparison (§5), although β barely matters for the temporal network (β = 0.5: 28.94 dB).

**W3. The method reads as a complicated framework whose parts are not justified (§4, Fig. 2).**
- Fig. 2 takes the top of page 2 and shows a bridge state, NAFBlock levels ×28, Vim, a SAR encoder and S/T blocks. An AI4Science reader will conclude this is a methods paper.
- The paper itself shows:
  - the bridge reduces to a regressor (§4.2, App. B);
  - learned date weights add 0.14 dB over clear-fraction weights (§6.3);
  - target-DOY conditioning is not significant;
  - SAR-fusion and Vim blocks are never ablated.
- The test-time probes that remove the bias or the null token (18.2 and 22.1 dB) say little, because the network was trained with them. §6.3 concedes this ("might compensate"), and the probes cost space.

**W4. The scientific payoff is asserted, not shown (§1, §7, §8).**
- The introduction motivates the work by phenology curves, crop maps and change detection, but every result is PSNR/SSIM/SAM/LPIPS on top-of-atmosphere reflectance.
- No domain quantity is evaluated, although B4 and B8 are both predicted. NDVI error, land-cover agreement and phenological distance are all within reach.
- The repository already contains ESA WorldCover labels for every patch (`scripts/fetch_worldcover.py`) and a frozen land-cover "judge" (`train/evaluate_judge.py`, results for earlier runs in `results/judge_ts_*`). A downstream agreement metric is therefore a test-time job.
- The geographic meaning of "far" is not stated. Of the 1,275 far targets, 1,247 fall in April–September (184 Apr, 498 May, 232 Jun, 196 Jul, 56 Aug, 81 Sep), 83% are in Europe/Turkey ROIs, and only 4 are in the southern hemisphere. So "3 dB better on gaps in another season" is, in practice, "better at predicting the northern growing season from winter inputs". §6.2 mentions the confounding with geography but not this scope.

**W5. The comparison with UnCRtainTS cannot attribute the far-target margin (§5 Baselines, §6.2).**
- The two models differ in capacity (×225), bands (4 vs 13 in, 4 vs 13 out), loss (LPIPS), and above all training sampler (random dates vs adjacent dates).
- The paper acknowledges this, but then the central comparative finding ("better on far targets") has no mechanism.
- The best-validation numbers (W2) make the sampler/capacity explanation more likely: the composite network has 73% of the margin.
- The paper could at least quantify how often each training sampler produces >60 d gaps. That is a CPU job on the training metadata, and it would turn the claim in §3 (ii), "rarely see the second task during training", from assertion into evidence.

**W6. The proposed protocol keeps the design it criticises (§3 "Our protocol", Conclusion).**
- *Seasonal design kept.* The protocol still uses the first three acquisitions of the year as inputs. It thereby keeps the seasonal mixing it identifies and handles it by stratification. Stratifying is reasonable for comparability, but an EO user wants to know how models fill a cloudy date from its neighbours, before and after. The loader already implements `input_policy="nearest"`, so a neighbour-date evaluation is inference only.
- *Tie-break inconsistency.* The Conclusion recommends a stable sort, but the frozen targets are the stable-sort (earliest-tie) targets on only 73% of patches (§3 footnote). Readers will ask which target set is the recommended reference. If it is the released manifest, say "use the manifest"; if it is the stable sort, report the main comparison on that set (inference only).

**W7. The first 8 pages are hard for a non-EO audience (whole paper).**
- Undefined or lightly defined for an AI4Science reader: L1C/top-of-atmosphere, GRD, VV/VH, s2cloudless, NDSI, band names (B2 = blue, B3 = green, B4 = red, B8 = NIR), and what an ROI or patch is spatially. ROIs are named by archive folder IDs ("Europe 1970/20", "E. Asia 1868/119") instead of places.
- The prose is accurate but very compressed. Many sentences carry two or three numbers with inline p-values and ROI counts. §3 (iv) has about 15 numbers in 9 sentences. §6.1 "Comparison with released models" is a list of metrics and ROI counts with little interpretation.
- The abstract is about 280 words and lists 14 numbers before saying why an EO user should care.
- The text does not read as machine-generated in the usual sense. It reads as a results log, and KDD AI4Science reviewers expect a narrative.

**W8. Data collection is not described (§3 "Data", App. A).**
- The call requires a detailed description of how data were collected, preprocessed, managed and analysed.
- Preprocessing and management are covered (normalisation, s2cloudless settings, stored masks, manifest).
- How SEN12MS-CR-TS itself was assembled is missing: platform, ROI selection, the 30 acquisitions per ROI through 2018, how S1 dates are paired with S2 dates, S1 GRD processing level, and that L1C is not atmospherically corrected.
- No licence is stated.
- The appendix is never referenced from the main text.

**W9. Several statements go beyond their evidence.**
- (a) §7: the network "removes snow even when the target date is snowy, which rules it out for snow monitoring".
  - The evidence is a PSNR comparison on 46 snowy targets. Copying the least cloudy input outscores both models by >1 dB; for UnCRtainTS the margin is 1.04 dB.
  - 32 of the 46 lie in one ROI, where the paper's own audit found mostly frozen ponds.
  - Lower PSNR does not show snow removal, and the networks output no SWIR band, so snow in the output cannot be measured with the paper's own index.
  - Fix by direct evidence (output brightness on target-snow pixels) or soften.
- (b) §3 (v): "the copies add 0.5 to 1.2 dB". This is a difference-in-differences between runs that "differ in validation ROIs and training details". Say "suggest roughly".
- (c) Abstract and §3 (iv): ties "are broken differently by different NumPy versions and processors". Only processors were tested, at one NumPy version (2.4.3); the version effect is inferred from the kernel history. Say "processors (and, given how NumPy selects sort kernels, versions)" or test NumPy 1.18 directly, a cheap CPU check.
- (d) §1 contribution 3 and the Conclusion: "weighting the dates by their clear fraction does almost as well as the learned attention". This is a test-time substitution inside a network trained with learned weights, so the encoder and value path remain learned. Say "replacing the learned date weights at test time by clear-fraction weights costs 0.14 dB".
- (e) Table 3 caption: Europe 2017/108 (41.24°N, 28.89°E) lies north of Istanbul near the Black Sea coast, not "on the Sea of Marmara"; W. Asia 1868/100 is on its southern shore. Say "90 km apart, either side of the Sea of Marmara".
- (f) W1 and W2 above.

**W10. LPIPS is both a training loss and an evaluation metric (§4.5, Table 2, §6.1).**
- The temporal network's best LPIPS (0.175 vs 0.269) is bolded as a win. "As expected from the LPIPS term" is said once in §6.1, but the table should mark the column as optimised in training.
- LPIPS with an ImageNet AlexNet on stretched TOA RGB is also of doubtful meaning for EO users.

**W11. The ablation mixes checkpoint rules (Table 5).**
- Rows 1 and 4 are best-validation; rows 2, 3 and 5 are epoch 100 (`scripts/paper_tables.py` docstring).
- The last row's Δ (−0.29 dB for removing target-DOY) compares an epoch-100 model with a best-validation model, and its near/far pattern (near −0.77, far +0.61) is what the validation bias (§3 ii) alone would produce.
- The caption mentions only rows 1 and 4.

**W12. Related work misses the EO time-series gap-filling literature (§2).**
- For an AI4Science audience, the natural comparison class is SAR–optical fusion for continuous vegetation monitoring. Examples: multi-output Gaussian processes for LAI gap filling, Pipia et al., RSE 2019; recurrent S1→S2 regression, Garioud et al., RSE 2021; deep S1/S2 synergy for crop dynamics, Zhao et al., RSE 2020.
- Also missing are temporal smoothing/harmonic reconstruction (for example HANTS, Whittaker smoothing, CCDC) and cloud-mask benchmarks (CloudSEN12; Cloud Score+), which matter for the never-observed set.
- On "results may not hold elsewhere", the area-of-applicability literature (Meyer & Pebesma 2021) is directly relevant.
- The authors should verify these references.

**W13. The title does not suit the track.** It opens with a dataset acronym most AI4Science reviewers will not know, promises two contributions, and names "Cloud-Aware Temporal Attention" as a contribution, although the paper shows the learned part of that attention adds 0.14 dB. It also spans three lines.

---

## 5. Questions to the authors

1. Which checkpoint rule would you have pre-registered? Please report Tables 2 and 3 under best-validation for both seeds, or at epoch 100 for both if you retrain seed 42. Under best-validation, are the far-target margin (+2.37 dB) and the composite share (≈73%) what you would state in the abstract?
2. Why does "our protocol" keep the first-three-acquisitions inputs rather than also report a neighbour-date protocol (`input_policy="nearest"` in your loader), which matches how gap filling is used operationally?
3. Is the released manifest or the stable sort the recommended reference? On what fraction of patches does a stable-sort target set differ from yours, and do the conclusions hold on it?
4. How often do UnCRtainTS's adjacent-date sampler and your random sampler produce training targets more than 60 days from every input? Does this explain the composite network's far-target lead?
5. Does the far-target advantage show up in NDVI (B8/B4) error or in agreement of a land-cover classifier between reconstruction and target? Your repository contains WorldCover labels and a land-cover judge; what do they show for the final checkpoints?
6. Do the results differ by land cover (cropland vs tree cover vs built-up)? Is the far-target gain a seasonal-colour prior (per-band mean shift) or genuine spatial structure? A per-patch bias/residual decomposition of the MSE would tell.
7. What is the direct evidence that the network "removes snow when the target is snowy"? How bright is the output on target-snow pixels compared with the target?
8. Who are the domain co-authors, and which parts (snow and mask audits, interpretation) did they carry out?
9. Is a 129 M-parameter base necessary? Would a trained masked-mean pooling (no learned q·k) or a smaller base give the same composite-to-temporal gain?
10. Did you try target-date SAR, which your loader supports (`include_target_sar`)? It is the operationally available signal for far targets.
11. Was the NumPy-version part of the tie-break claim tested directly (for example NumPy 1.18 vs 2.x on one CPU)?
12. Will you release model weights and the labels of the visual snow audit? `results/protocol/snow_audit/sample_*.csv` lists the sampled cells but not the 26/6/3/1 labels.
13. How sensitive are the never-observed analyses to the 2-pixel dilation and to the missing shadow mask?
14. Is the 35/5 train/validation division part of the dataset release (§3 says "officially") or of the UnCRtainTS code (App. A)?

---

## 6. Scores

Scale 1–5 for sub-scores (5 = excellent).

| Criterion | Score | Comment |
|---|---|---|
| Novelty | 3 | Audit findings (leak, processor-dependent targets, seasonal mixing, snow, duplicates) are new and useful; the temporal branch is incremental. |
| Technical quality | 3 | Exemplary ROI-level inference and disclosure; held back by test-informed checkpoint/β choices, two seeds, uncontrolled baseline, mixed-rule ablation. |
| Significance to the science domain | 2 | Important for the EO-ML community's evaluation practice; no domain quantity or downstream use shown yet (3 with S1–S3). |
| Clarity | 2 | Accurate but dense and jargon-heavy for a non-EO reader; title and method figure point the reader to the wrong contribution. |
| Reproducibility | 4 | Frozen manifests for two processors, per-patch scores, code promised; weights and visual-audit labels not yet promised; URL pending. |
| Ethics | 3 | Required section present and substantive; add licence, tropics coverage, total compute. |

**Overall recommendation: 3 / 6 (weak reject) in the current form.** The audit is solid and useful. But the track criteria (existing benchmark, AI-only authorship, complex framework, no demonstrated science payoff) and the checkpoint-rule dependence of the headline numbers would make me argue for rejection in an AC discussion. If the Must items below are done and a domain co-author is added, I would expect to score this **4 (weak accept)**. With S1–S3 as well, it could reach a clear accept for this track.

**Confidence: 4 / 5.** I know this benchmark, the baselines and the EO context well, and I verified the numbers against the released per-patch data.

---

## 7. Prioritised changes (achievable by 25 Jan 2027 without new training)

Space budget: the main text currently ends about one third of a page before the end of page 8. Removing the six TODO boxes frees about 15 more lines; the URL and acknowledgment text will take back about 4. A longer author block may cost 3–6 lines. In total there are roughly 40–45 column lines to spend. Estimates below are in column lines (about 60 per column).

### Must

| # | Change | Where | Space |
|---|---|---|---|
| M1 | **Fix contribution 2** (W1). Suggested: "…and find that the temporal network's lead over UnCRtainTS is confined to targets in another season, where a network given only the composite already has one half to three quarters of it, while the individual dates help most for near targets." Check that §1 ¶4 and the Conclusion say the same. | §1, §9 | 0 to +1 |
| M2 | **Report every headline claim under both checkpoint rules** (W2). Add one row to Table 2 ("Temporal network, best-val") and either a column in Table 3 or a sentence after it with the best-validation numbers (overall +0.10, p = 0.91; far +2.37 [+0.75, +3.81], p = 0.008; composite far +1.74). In the abstract write "2.4 to 3.2 dB" and "half to three quarters", and keep the bold SSIM only if it holds under both rules. Keep the §5 disclosure, but drop "a rule partly chosen on test data" from the abstract once both rules are reported. If seed 42 is retrained (R1), switch to epoch 100 for all rows. | Abstract, Tables 2–3, §6.1–6.2, §9 | +3 |
| M3 | **Present the method as a controlled probe, not a framework** (W3, criterion 2). Merge §4.2–4.3 into one "Base network" paragraph: DB-CR-style SAR–optical U-Net with 128 M parameters, trained with a noise-free bridge that at test time acts as a one-step regressor; NAFBlock widths, Vim, SAR encoder and sampler go to the appendix. Keep §4.4 (temporal branch) and §4.5. Redraw Fig. 2 at single-column width, with the base network as one box and the temporal branch in detail. State early that the composite and temporal networks are identical apart from the 1.4 M branch, and recommend the simple clear-fraction weighting as an equally good practical choice. | §4, Fig. 2 | **saves ≈ 25–30** |
| M4 | **Retitle for the track** (W13). For example "Which Cloud Gaps Can SAR–Optical Networks Fill? Seasonal Gaps, Snow and Leakage in a Sentinel-1/2 Cloud-Removal Benchmark", or "Filling Cloud Gaps in Sentinel-2 Time Series: What a SAR–Optical Benchmark Measures and What Per-Date Fusion Adds". Keep "SEN12MS-CR-TS" in the abstract and keywords. | Title | saves 1 |
| M5 | **Settle the author list by 18 Jan** (criterion 3). Add EO-domain co-author(s) with domain affiliations and make their role visible: for example, state in §3 that the snow, ice and mask audits were done by a remote-sensing analyst. If none is possible, recognise that the track says this is less preferred. | Title block | 0 to +6 |
| M6 | **Describe data collection in the main text** (W8). In §3 "Data", add 4–5 lines on how SEN12MS-CR-TS was assembled: global ROI sampling, 30 acquisitions through 2018, S1 acquisitions paired in time with each S2 date, GRD processing level, L1C top-of-atmosphere with no atmospheric correction. Add the licence, your own data management (masks computed once and stored, frozen manifests, duplicate tiles removed, per-patch CSVs) and one pointer to App. A. | §3 | +5 |
| M7 | **Code and data link in the PDF**, with an explicit release list: both manifests, per-patch CSVs for every table row, evaluation and statistics code, the visual-audit labels (snow and mask), and model weights. A clean repository is worth it: the current one also carries VQGAN, judge and SEN12MS-CR code that is unrelated to the paper, so map each table to a script in the README. | §9 Availability | 0 |
| M8 | **Calibrate the statements in W9 (a)–(e).** Soften or support the snow-monitoring claim; say "suggest roughly 0.5–1.2 dB" for the duplicates; limit the tie-break claim to what was tested; describe the attention substitution as test-time; correct the Marmara wording. | §3, §6.3, §7, Table 3 caption, abstract | 0 |
| M9 | **Strengthen Limitations and Ethical Considerations** and merge the 3-sentence Discussion (§7) into it. Add the licence and "no human subjects or consent required"; note that persistently cloudy humid tropics and monsoon regions (where gap filling matters most) are absent from the test set; give total GPU time across all reported runs; note that LPIPS is optimised in training (or mark it in Table 2). Remove the TODO. | §7–8 | +2 net |
| M10 | **Make the "special considerations" explicit** (criterion 1). One short paragraph, at the end of §1 or the start of §3, naming the EO properties that drive the protocol and analysis: acquisition calendar → gap strata; snow/cloud confusion of s2cloudless → snow audit and snow-free results; spatial autocorrelation → ROI-level inference; processor-dependent selection → frozen dates; duplicated tiles → split hygiene. Also name those that drive the method: per-pixel cloud masks and acquisition dates enter the attention. This can replace part of the contribution list. | §1 or §3 | +2 |
| M11 | **State the scope of the far-target result** (W4). Far targets are almost all April–September targets in northern ROIs (1,247 of 1,275 in April–September, 83% in Europe/Turkey, 4 in the southern hemisphere), so the finding concerns predicting the northern growing season from winter inputs. Put this in §6.2 and the abstract's "another season" sentence. | §6.2, abstract | +2 |

Net for the Must list: roughly −10 to −15 lines, which frees space for the Should list.

### Should

| # | Change | Cost | Space |
|---|---|---|---|
| S1 | **NDVI error** (from predicted B8/B4 vs target) by gap and never-observed area, for both networks, UnCRtainTS and the nearest-clear-pixel baseline. This is the domain quantity behind the phenology motivation. | Test-time inference | +3 (or one column in Table 3) |
| S2 | **Results by land cover**: dominant WorldCover class per patch, with the labels you already fetched, joined to the existing per-patch CSVs. Report cropland, tree cover and grass/shrub separately. | CPU only | +3 |
| S3 | **Downstream land-cover agreement** with your existing judge (`train/evaluate_judge.py`): judge(reconstruction) vs judge(target), by gap, for the final checkpoints and UnCRtainTS. If S1 and S2 are done, this can be Could. | Test-time inference | +3 |
| S4 | **Resolve the stable-sort inconsistency** (W6). Either recommend the released manifest, or add the main comparison on a stable-sort target set. | Inference (or a sentence) | +1–2 |
| S5 | **Neighbour-date evaluation** (`input_policy="nearest"`, target excluded) for all learned models: one line in Table 2 or a sentence. It answers the operational question directly. | Test-time inference | +3 |
| S6 | **Cut space-heavy detail that says little**: the no-bias/no-null probe numbers (keep one sentence), the processor names and NumPy specifics in §3 (iv), and the 13-band re-run numbers in (vi). Move them to App. B. Keep the consequences. | — | saves 8–10 |
| S7 | **Accessibility for non-EO readers.** Add a 3–4-line primer in §3: bands as blue/green/red/NIR, L1C = top-of-atmosphere, GRD/VV/VH, what s2cloudless is, the spatial size of a patch and an ROI. Consider redrawing Fig. 1a as a per-ROI acquisition timeline (dates × ROIs, input and target dates marked, cloud cover shaded), which shows the protocol problem at a glance. | — | 0 to +3 |
| S8 | **Name ROIs by place** in the text and add a location column to Table 4 (for example "W Serbia (Europe 1970/20)", "Tianjin, China", "Mojave, USA"). | — | 0 |
| S9 | **Mark LPIPS as optimised by the loss** (dagger in Table 2); do not count it as a win in §6.1. | — | 0 |
| S10 | **Table 5**: mark which rows are epoch 100 and which are best-validation in the table body, and note that the last row's Δ mixes rules (W11). | — | 0 |
| S11 | **Rewrite the abstract** to ≤200 words: EO problem → benchmark used to rank models → four audit findings → controlled probe → results by gap → what users should do. Fewer numbers. | — | saves ≈4 on p. 1 |
| S12 | **Add EO related work** (W12): SAR–optical vegetation gap filling, temporal reconstruction methods, cloud-mask benchmarks, area of applicability. | — | +3–4 |
| S13 | **Quantify the training-sampler claim** in §3 (ii) (W5): share of training samples with a >60 d gap under the adjacent sampler and under yours, from the training metadata. | CPU only | +1 |
| S14 | **Small presentation fixes**: in Table 1, (iv) sits in its own unlabelled block, while the text counts it as "changes what is measured"; in Fig. 4, add ROI-level 95% intervals, or use markers without lines across categorical bins; cite App. A/B once from the main text; in §3 change "officially split" to "split by UnCRtainTS" if that is the source. | — | 0 |

### Could

| # | Change | Cost | Space |
|---|---|---|---|
| C1 | **Naive seasonal baseline**: the nearest clear pixel plus a per-band, per-target-month offset estimated on training ROIs. This tests whether the far-target gains are mostly a seasonal colour prior. | CPU | +2 |
| C2 | **MSE decomposition into per-band mean bias and residual** for far targets (does the network get the colour of the season or the structure?). | Inference | +2 |
| C3 | **Test the NumPy-version effect directly** (NumPy 1.18 vs 2.x argsort on the stored cover vectors, one CPU). | CPU, minutes | 0 |
| C4 | **A small "provenance flag" panel** showing the per-pixel never-observed and gap maps you recommend in §8. | Plotting | +space (appendix is fine) |
| C5 | **Energy/CO₂ estimate** for all runs. | — | +1 |

---

## 8. Optional GPU runs (only if the authors choose)

| # | Run | What it settles |
|---|---|---|
| R1 | **Retrain seed 42 (temporal and composite) to epoch 100** (about 9 days each on one V100; the TODO in §5). | Removes the mixed, partly test-chosen checkpoint rule from every headline number (W2). The single most valuable run for credibility. |
| R2 | **UnCRtainTS retrained on 4 bands with (a) its adjacent sampler and (b) your random sampler**, target excluded (the TODO in §8). | Attributes the far-target margin to sampler vs capacity/loss/bands (W5). Without it the comparative claim has no mechanism. The most valuable run for the science claim. |
| R3 | **Temporal network with a fixed clear-fraction pooling (no learned q·k)**, and/or the t ≡ 1 direct-regression variant (the TODO in §6). | Whether learned attention and the bridge are needed at all (criterion 2). If not, the paper can present a simpler method. |
| R4 | **Target-date SAR** (`include_target_sar`, official split). | Whether an operationally available S1 pass changes the far-target picture. An earlier run in `results/ts_tsar` (legacy split that read the duplicated tiles, so it cannot be reported as is) changed far-target PSNR on the ten non-duplicated ROIs by only +0.30 dB (p ≈ 0.06) relative to its legacy composite counterpart, which suggests a small effect. |
| R5 | **Smaller temporal network (~5–10 M parameters).** | Separates the temporal-branch effect from the ×200 capacity gap with UnCRtainTS. |
| R6 | **Third seed** for both networks. | Seed variability of the 1.0–1.8 dB gain and of the far-target margin. |

---

## 9. Line-level notes on presentation and format

- **Format.** `sigconf,review` with line numbers; captions sit above tables and below figures; CCS concepts and keywords are present. The required section title is exact and inside the 8 pages, and the main text ends on page 8. Compliant.
- **Abstract.** "All inputs are January–February acquisitions: 34% of our targets, and 72% of those another processor selects, lie more than 60 days from every input, and many inputs show snow that the targets lack." This packs three findings into one sentence; split it.
- **§1, paragraph 3.** "Single-date SAR–optical networks such as DSen2-CR and DB-CR are larger and use more elaborate losses." Larger than what? Say "than the multi-temporal models".
- **§3 (iv).** The finding is in the first three sentences. The processor models, NumPy versions and the per-ROI 4.9 dB can go to the appendix.
- **§4.2.** "Only draws near t = 1 pose the task solved at test time." This is the key point about the bridge; lead with it and drop the derivation.
- **§6.1, "Comparison with released models".** Interpret before listing: say what the ROI counts mean for a user. Move the counts to Table 3.
- **§6.2, Snow.** Four PSNR values (18.1, 16.8, 26.1, 23.9 dB) and no image of the snow. The snow ROI drives the overall ranking, so Fig. 3 should show one Europe 1970/20 snow example, for instance in place of row 1.
- **§7, Discussion.** Three sentences; merge into §8.
- **Table 2.** The "Never obs." heading under "PSNR" is clear. Add the dagger for LPIPS and the best-validation row (M2).
- **Table 4.** Add place names; consider sorting by "far".
- **Fig. 2.** Too much architecture for this track; see M3.
- **Terminology.** "Temporal network" and "composite network" are clear and consistently used. Keep them.
