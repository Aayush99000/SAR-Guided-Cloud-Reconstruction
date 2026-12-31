# Round 8: senior reviewer (EarthVision 2027)

Paper: "What Does SEN12MS-CR-TS Measure? A Protocol Audit and Cloud-Aware Temporal Attention for SAR–Optical Cloud Removal".
Read cold from `/private/tmp/claude-501/s/982523937841/scratchpad/r8rev/main.pdf` (TODO notes hidden), then the sources.
PDF locations are given as p<page>/<ruler line>, sources as file:line (relative to `paper/`).
Scratch scripts and outputs are in `/private/tmp/claude-501/s/982523937841/scratchpad/r8/senior/`
(`spot.py`, `tiebreak.py`, `othernode.py`, `thresh.py`, `abl.py`, `obs.py`).

I also read the public UnCRtainTS code (github.com/PatrickTUM/UnCRtainTS: `data/dataLoader.py`,
`model/test_reconstruct.py`, `model/parse_args.py`, `util/pre_compute_data_samples.py`, `requirements.txt`,
`environment.yaml`) and the SEN12MS-CR-TS reference loader (github.com/PatrickTUM/SEN12MS-CR-TS,
`data/dataLoader.py`). Several findings in Sec. 4 below rest on them.

---

## 0. Scores and verdict

| Criterion | Score |
|---|---|
| Overall (1–5) | **3** (weak accept, borderline) |
| Confidence | 4 |
| Novelty | 3 |
| Soundness | 3 |
| Clarity | 3 |
| Significance | 3 |

**Verdict.** The audit is careful, reproducible and useful to the community. The frozen test dates, the ROI-level tests, the snow and mask visual audits and the re-run released baselines are better practice than most EarthVision submissions. More than 70 numbers I recomputed from the per-patch CSVs all match. The method half is weaker than the title suggests: the temporal network does not beat UnCRtainTS overall, its far-target advantage is half present without any dates, and the paper's own probes show that the learned attention is nearly a clear-fraction-weighted mean (−0.14 dB). Three problems would cost the paper with the UnCRtainTS/U-TILISE authors as reviewers. First, the tie-break claim (iv) ignores that UnCRtainTS pins NumPy 1.18. Second, the audit does not say that the same rule is in the dataset's own reference loader, or that U-TILISE already criticised the single-frame evaluation. Third, the paper misses its own strongest evidence: the tie-break doubles the share of distant targets (34% → 72%), and the far-target advantage replicates on that second target set (+3.1 dB, p=0.001, 11/12 ROIs). All of the Must items are text changes, and the space can be found by compressing the degenerate bridge description.

---

## 1. What problem the study solves

**In my words.** The paper shows that the single PSNR the SEN12MS-CR-TS reference sampler produces (T=3) is a mixture of four tasks:
(a) copying, when the target is one of the inputs (32% of patches);
(b) filling gaps from nearly simultaneous dates;
(c) predicting another season's surface from January–February inputs;
(d) removing snow that the inputs show and the targets lack.
The proportions are set by an unstable `argsort` tie-break, and models trained with different input samplers rank differently in each task. So "model A beats model B on SEN12MS-CR-TS" is not interpretable without stratification. The method part is an instrument for that argument: one network family evaluated with and without per-date information, against released baselines, on identical samples.

**Does the paper state it that way?** Partly. The intro asks "what the standard benchmark measures, and how such a network should use the individual dates" (sec/1_intro.tex:26, p1/042–044). The first question is answered well. The second question gets a clear answer in the results that the paper never states as a conclusion:
- the per-date information matters (+1.0 to 1.8 dB over the composite);
- most of the attention's value is the cloud mask and the null token (clear-fraction weights lose 0.14 dB, p8/492–496);
- stacking the dates predicts distant targets better than attention (Tab. 5, +0.98 dB far, p=0.08).

The Conclusion (sec/7_conclusion.tex:22–25, p8/530–543) reports only the 1.0–1.8 dB gain. The contributions list still frames the method as a proposed architecture ("We propose cloud-aware per-pixel temporal attention", sec/1_intro.tex:42). The evidence supports the instrument framing much better than the architecture framing. I would also make the title's question carry the paper. The protocol finding that the overall score's sign changes with the sampler while the stratified result is stable (see M2) is the most publishable result here, and it is currently buried.

---

## 2. Why this / why not that, section by section

**Abstract and Intro.**
- *Why* "1.0 to 1.8 dB, depending on how checkpoints are selected" (sec/0_abstract.tex:7)? The upper end uses a rule adopted after looking at the test set (sec/5_setup.tex:42). The abstract does not say so; the body does (see S3).
- *Why not* mention in the abstract where the network loses? It gives the far-target win (+3 dB, exploratory) but not the fully-observed deficit (−2.9 dB vs UnCRtainTS, −1.7 dB vs nearest-clear pixel). The UnCRtainTS authors will read the abstract as one-sided (S3).
- "Uncertainty is estimated by resampling whole regions of interest" (sec/1_intro.tex:32, p1/054). The method is an exact sign-flip test with test inversion, not a bootstrap. Say "ROI-level sign-flip tests" (C8).

**Related work (Sec. 2).**
- *Why* five lines on diffusion models, diffusion bridges, InDI and cold diffusion (sec/2_related.tex:8–9, p2/081–087)? The paper then shows its bridge is a one-pass regressor (p4/237–239). These citations cost space without informing anything the paper tests (cut X2).
- *Why not* cite U-TILISE's critique of the SEN12MS-CR-TS evaluation? U-TILISE (TGRS 2023, `refpapers/tgrs23_utilise.txt` ~l.415–425 and appendix ~l.1086–1105) says the SEN12MS-CR-TS sequence evaluation "restricts the evaluation to a single time step, namely, the one with the lowest cloud cover", calls such protocols "problematic" and "likely too optimistic", and trims SEN12MS-CR-TS sequences to gaps of at most four weeks "to limit potential land cover and seasonal changes". It also reports that SAR brings negligible gains there. U-TILISE is cited only as "maps a cloudy sequence to a clear one" (sec/2_related.tex:15). V. Sainte Fare Garnot is an author of both U-TILISE and UnCRtainTS, so this omission will be noticed (M3).
- *Why not* relate the null token to the "visual sentinel" of adaptive attention (Lu et al., CVPR 2017)? It is the same idea: a learned "attend to nothing" slot (C2).

**Sec. 3 (audit).**
- *Why* attribute the sampler to "the loader of UnCRtainTS" (sec/3_protocol.tex:37, p3/137)? The dataset's own reference loader (PatrickTUM/SEN12MS-CR-TS, `data/dataLoader.py`) contains the same rule: `coverage_idx = np.argsort(coverage)`, the comment "take the (earliest, in case of draw) least cloudy time point as target", and first-n inputs within `[min_cov, max_cov]=[0,1]`. For a paper titled "What does SEN12MS-CR-TS measure?", that is the right attribution, and it is fairer to UnCRtainTS, which inherited the rule (M5).
- *Why not* use the released precomputed cloud-coverage files (`--precomputed`, pCloud link in the UnCRtainTS README)? (vi) blames "different cloud masks" as a possible cause, and the paper could test that on CPU (S1).
- *Why* freeze "the targets of our first runs" (footnote 1, p3)? They follow the documented earliest-date rule on only 73% of patches. The documented rule is a one-word fix (`kind="stable"`) that anyone can regenerate from code. Frozen, processor-specific dates are reproducible only by downloading the manifest (S1).

**Sec. 4 (method).**
- *Why* keep 17 lines and a display equation (sec/4_method.tex:17–31, p4/223–239) for a bridge that the paper itself shows is degenerate? "x0 follows by algebra for every t<1"; 1/3/10 steps give the same PSNR. With t∼U[0.02,1] and α_t = 1−cos(πt/2), only 6.5% of training draws have α_t ≥ 0.9 and 0.65% have α_t ≥ 0.99. In other words, almost all training draws are not the test-time task. Compress to a short paragraph (X1). The deferred t≡1 control matters more than the text suggests (Sec. 5 below).
- *Why* 129 M parameters (28 bottleneck NAFBlocks plus Vim) for 13 test ROIs? The design is inherited from DB-CR, which is fine, but the paper never says the size is inherited and not tuned. Inference cost is not reported even though it needs no training (S8).

**Sec. 5 (setup).**
- *Why* random input dates with 10–100% cloud for training (sec/5_setup.tex:5–6), not the adjacent-date sampler the baselines used? This choice is probably the main cause of the far-target and snow results for both of our networks, and it is never motivated (S5, C10).
- *Why not* disclose that β=0.8 was restored after a uniform loss scored lower on the test set? Commit 15459da: "The uniform loss (alpha 0.5) scored 0.93 dB below v1 on the test set, so the TS default goes back to alpha 0.8". The same is in configs/sen12mscrts.yaml:13–16. The paper is candid about the checkpoint rule (sec/5_setup.tex:42), so leaving this one out makes that candour look selective (M4).

**Sec. 6 (results).**
- *Why* the "Examples" paragraph (sec/6_results.tex:59–61, p6/400–405)? It largely repeats the Fig. 3 caption (cut X4).
- *Why not* show the snowy ROI in Fig. 3? Europe 1970/20 drives the overall difference (+7.92 dB) but has no image in the paper (C7).
- *Why* the no-bias and no-null probes? Removing a component the network was trained with is an out-of-distribution perturbation. A collapse to 18.2 / 22.1 dB says little about design value, and the paper itself concedes "reliance, not necessity" (p8/486–487). The SAR probe and the attention statistics are informative. Compress the first two to one clause (X3).
- *Why* 60 days? The near/far threshold sits exactly at the crossover in Fig. 4, so a reviewer will suspect it was chosen after the fact. It is robust (my check, `thresh.py`): temporal − UnCRtainTS = +2.56, +2.71, +3.19, +2.97, +2.70 dB for thresholds 30/45/60/90/120 d, with p = 0.010, 0.006, 0.016, 0.016, 0.015. Say so in one clause (S9).

**Sec. 7.** The limitations are honest and complete. *Why not* turn "still lacks inference times" (p8/527) into a measurement? It needs no training.

---

## 3. Claims vs. evidence

| # | Claim (location) | Evidence | Wording vs strength |
|---|---|---|---|
| 1 | Target is an input for 32% of test patches (abstract l.4; Tab. 1 (i)) | manifest: 0.3219 (1,196) | Correct for the frozen set. **On the second processor it is 22%**, and 35% under the documented earliest-date rule (`tiebreak.py`). Qualify (M2). |
| 2 | Ties are broken in a processor-dependent way (abstract l.4; p3/175–183) | two CPUs, NumPy 2.4.3, target differs on 60.04% (verified from the two manifests) | True for current NumPy. UnCRtainTS's `requirements.txt` pins `numpy~=1.18.5`, which predates processor-dispatched sort kernels; `environment.yaml` leaves NumPy unpinned. Say "NumPy-version- and processor-dependent" (M1). |
| 3 | A third of targets lie >60 d from every input (abstract l.5; Tab. 1 (ii); Fig. 1) | 34.3% frozen | Correct for the frozen set and close to the documented rule (33.5%). **On the second processor it is 71.6% (median gap 145 d vs 15 d)**. Presented as a fixed benchmark property, it isn't one (M2). |
| 4 | Dates raise PSNR by 1.0–1.8 dB (abstract l.7) | 1.76 [1.14, 2.38] two-seed (seed 1 at epoch 100, a test-informed rule); 1.04 with best-val; seed 1 best-val alone 0.22 (p=0.55) | Body is honest; abstract is slightly generous (S3). |
| 5 | Attention beats stacking within 60 d but not beyond (abstract l.8; p8/464–475) | near: +2.19 (p=0.001), with two epoch-100 attention models +1.43 (p=0.008) and +1.82 (p=0.03); far −0.98 (p=0.08) | Matches. Overall attention − stacking: +1.10 (p=0.04, e60), +0.81 (p=0.008, nodoy e100), +0.82 (p=0.17, seed 1 e100), so "significantly" (p8/464) holds in 2 of 3 replicates. Fine as stated. |
| 6 | No significant overall difference from UnCRtainTS (abstract l.9) | +0.53 [−1.65, 2.62], p=0.61 | Correct; the interval is too wide for equivalence, and the paper doesn't claim it. |
| 7 | 3 dB better on targets >60 d (abstract l.10) | +3.19 [0.62, 5.29], p=0.016, 6/8 ROIs; p=0.03 with Marmara pooled; LOO 2.28–3.57; without snow +2.41 (p=0.012) | Exploratory and rests on 8 eligible ROIs, 73% of the far patches from Europe; non-European far +1.43 (p=0.25). **It replicates on the second target set: +3.12, p=0.001, 11/12 ROIs on 2,660 far patches** (`othernode.py`), which is much stronger evidence that the paper does not use (M2). |
| 8 | Composite network already has half of the margin (abstract l.10) | +1.72 far (p=0.006), 8/8 ROIs | Correct. Stacking dates gives +4.22 far (p=0.004) (`abl.py`), so the far gain is about information and training sampler, not attention. |
| 9 | One snowy region drives most of the overall difference (abstract l.11) | without Europe 1970/20: −0.15; median ROI diff −0.16 | Correct. |
| 10 | "our networks have probably learned to remove snow" because s2cloudless flags snow as cloud (p7/415–418) | applies to UnCRtainTS's targets too | The stated mechanism doesn't explain the difference between models. The candidate is the *input* sampler: random dates vs adjacent dates (S5). |
| 11 | Duplicates: networks trained on all of `train/` scored 1.0–1.9 dB higher on the copied ROIs and 0.4–0.7 elsewhere (p3/193–196) | legacy − official: temporal 0.96/0.44, composite 1.89/0.69 | Numbers correct. "The same networks" is imprecise: legacy runs also used a different validation split (configs/sen12mscrts.yaml:37–41) and predate the EMA warm-up (commit 15459da). The excess on the copied ROIs (0.5–1.2 dB) is the cleaner leak estimate (S7). |
| 12 | Attention "spreads its weight over the clear dates" (abstract l.8; p8/488–496) | nearest 43%, least cloudy 44%, chance 43%; clear-fraction weights −0.14 dB (p=0.005) | Correct, and it undercuts "cloud-aware temporal *attention*" as the contribution (S6). |
| 13 | "Under the original sampling, UnCRtainTS is ahead" (p6/396–397) | −0.34 [−2.52, 1.78] | Not significant; say so. Together with +0.53 (frozen) and +1.57 (second CPU), the overall sign changes with the sampling while the far-target lead holds at 3.1–3.2. That is the paper's thesis in one sentence (M2). |
| 14 | Pixels a nearly simultaneous input shows clear are better copied (p8/498–500; p8/538 "where a clear input is close in time") | fully observed patches: UnCRtainTS +2.9 (p=0.15), nearest-clear +1.7; near-observed 2/12 ROIs (p=0.09) | "Near" is defined by the nearest input, clear or not. Reword to "on fully observed patches" (C9). |

### Spot-checks (number → numbers.json / CSV recomputation, `spot.py`, `othernode.py`)
All of the following match to the printed precision. Temporal PSNR 28.96, never-obs 27.94, SSIM 0.846, SAM 9.92, LPIPS 0.175; composite 27.20/26.52; UnCRtainTS 28.42/26.66/0.833/11.83/0.269; U-TAE 27.44/0.811; L2 28.19; least cloudy 24.58; nearest clear 25.21, RMSE 0.0908; temporal−UnCRtainTS +0.53, p=0.61; temporal−composite +1.76, 78% of patches; far +3.19, p=0.02; near −0.85; far share 34%; composite−UnCRtainTS far +1.72, 8/8; median ROI −0.16; without Europe 1970/20 −0.15; Europe 1970/20 n=315, 26.19/18.28; Africa 2017/32 35.94/30.91; W. Asia 31.19; fully observed n=898, 33.47/30.60/32.30; >90% never n=544; LPIPS 11 ROIs, SSIM 4, SAM 9; seed gaps 0.28/0.08; 1,196; 16% >120 d; 448 (12%); 46 snowy targets, 23 overlap, 32 Tianjin, 297/448 Balkan; 1,389; 85% tied, median 8; 73% earliest; 60.0% target changed; 28.42→27.89, 28.96→29.46, 0.53/p=0.61→1.57/p=0.15, 9/13; 4.9 dB max ROI; 716 duplicated patches; 28.98/27.49 and 27.54/26.72 (13 bands); 29.07/29.10/28.83 steps; 129.4 M / 1.4 M; 100–225× fewer parameters; seed-1 best-val 27.94/27.72; β=0.5 gain 1.71 [1.01, 2.39]; best-val gain 1.04, 12/13; seed-1 best-val 0.22, p=0.55; ablation rows (all five rows, all cells); attention vs stacking p=0.04, 8/13; near p=0.008/0.03; far p=0.08; probes 29.13/18.2/22.1/−12.8/0.79 (p=0.009, 10/13); attention 95%/7%, 43/44/43%; masked mean −0.14 (p=0.005, 10/13); paste-back 32.13, +0.19; snow audit 26/6/3/1 of 36; Tianjin 16/17; mask audit 59/5 of 64; half of input dates fully masked (48%); targets with cloud 10.3%, >1% 76 (2.0%); exclusion changes ≤0.03 dB (far 3.224 vs 3.191); val 69% vs test 24% within 30 d; Fig. 3 rows: dates, PSNR/LPIPS, 84th/93rd percentiles (row 3: 13.5th, printed 14th, a rounding choice).

No number-level errors found. (A separate reviewer covers numbers; I checked these because my findings depend on them.)

---

## 4. The audit (Sec. 3): fairness and precision toward UnCRtainTS and the benchmark

I checked every claim about their code against the public repositories.

| Claim | Verified against | Verdict |
|---|---|---|
| `fixed_sampler`, default input-cover range [0,1], least cloudy target, first T inputs (p3/136–139) | UnCRtainTS `data/dataLoader.py` (`coverage_idx = np.argsort(coverage)`; `inputs_idx = [... if perc >= self.min_cov and perc <= self.max_cov][:self.n_input_t]`; defaults `min_cov=0.0, max_cov=1.0`, `sampler='fixed'`) | Correct. Stronger: `model/test_reconstruct.py` lists `min_cov`, `max_cov` in `no_overwrite` and hard-codes `sampler='fixed'`, so the released *test script* always uses [0,1] (C5). |
| Same rule is the benchmark's own | SEN12MS-CR-TS `data/dataLoader.py`: identical argsort and first-n rule, same [0,1] defaults, comment "(earliest, in case of draw)" | **Not stated in the paper.** Attribute to the reference loader, reused by UnCRtainTS (M5). |
| Training: T dates adjacent to a clear target, target excluded (p3/140–141) | `random_sampler`: random clear target, window "centered such that input samples are temporally adjacent", `if input_t!=cloudless_idx` | Correct. |
| Code comment calls it the earliest such date (p3/177–178) | "take the (earliest) least cloudy sample" | Correct. |
| NumPy's sort is unstable and its vectorised kernels differ between processors (p3/178–179) | `requirements.txt`: `numpy~=1.18.5`; `environment.yaml`: `numpy` unpinned, `pytorch=2.0.0` | **Imprecise toward the authors.** In their pinned environment the tie-break should be the same on every x86 processor; it is still not the documented earliest date. Locally (NumPy 2.4.4, arm64) `argsort[0]` is the earliest of tied zeros in only ~39% of random 30-date trials, a third behaviour. The authors should check in the NumPy release notes the first version with processor-dispatched argsort (I believe 1.25 for AVX-512 and 2.x for AVX2) and state it (M1). |
| Released precomputed statistics | `util/pre_compute_data_samples.py` stores only `coverage` and `paths` (the index-saving branch is unreachable); `test_reconstruct.py` imports them when `min_cov==0 and max_cov==1` | So (iv) **also applies to users of the official precomputed files**, because the sampler still runs `argsort` on the stored coverage. Saying this pre-empts the obvious rebuttal ("use our precomputed files") (part of M1). |
| s2cloudless threshold 0.4, window 4, dilation 2; cover = mask mean (p3/129–131) | `S2PixelCloudDetector(threshold=0.4, all_bands=True, average_over=4, dilation_size=2)`; `coverage = [np.mean(mask) ...]` | Correct. |
| Split lists exclude the duplicated ROIs (p3/191–193) | hard-coded `self.splits['test']` lists | Correct and fairly put ("a loader that reads every tile under train"). |
| L-TAE on a 32×32 max-pooled map, upsampled (p2/099–101) | UnCRtainTS paper Sec. 3 | Correct. |
| Published 27.84 / U-TAE 27.05 (p3/200) | UnCRtainTS Table 1 | Correct. |

**How the UnCRtainTS authors are likely to react, property by property.**
- **(i) Target as input.** Hard to dispute; the attribution to defaults is exact. They may say leakage inflates every method equally. The paper already has the counter-evidence: the leak rewards copying, with UnCRtainTS at 37.4 dB vs the temporal network at 33.6 dB on leaked patches (p6/397–399). Keep that sentence close to (i). Their own Table 1 gives *no PSNR* for "least cloudy" and RMSE 0.079. On four bands, our least-cloudy baseline has RMSE 0.082 with the target among the inputs (where its mean PSNR is infinite) and 0.100 without. This is consistent with the published evaluation including (i). The paper currently says "we cannot tell" (p3/202–203); it can say more, carefully (S2).
- **(ii) Seasonal gap.** Neutral framing ("mixes two tasks"); they may argue that seasonal prediction is a legitimate part of the task, which the paper does not deny. The 34% figure needs the tie-break qualification (M2).
- **(iii) Snow.** Fair, with a visual audit. They may note the cause is target selection by s2cloudless (snowy dates flagged as cloud), which the paper says.
- **(iv) Tie-break.** This is where they will push back: "our requirements pin NumPy 1.18". Fix with M1. More importantly, the tie-break does not just "hinder reproduction". It **changes what is measured**: on the second CPU, 72% of targets are far (median gap 145 d) and 22% of targets are inputs. Row (iv) belongs in both groups of Tab. 1 (M2).
- **(v) Duplicates.** Fairly stated. The caption "Properties of the standard test sampling" does not fit (v), which is an archive property. Use "test protocol and archive" (C-level, folded into M2's table edit).
- **(vi) Published scores.** The row label "Published scores not reproduced" (Tab. 1) reads as an accusation. The re-run of their weights under their sampler gives *more* than published (28.98 vs 27.84). "Published scores lie between our two re-runs" is accurate and neutral (S2). Running the sampler with NumPy 1.18.5 on their precomputed coverage is the closest reconstruction of their test set, and it might explain the remaining 1.1 dB (S1).
- **Overall tone.** Precise and non-accusatory, except the (vi) label and the NumPy omission. Missing the U-TILISE critique (M3) would irritate the shared author.

---

## 5. Method and experiments: technical issues

1. **The bridge trains mostly on a solved problem.** Correctly noted (p4/231–233). Quantified: with t∼U[0.02,1], 6.5% of draws have α_t ≥ 0.9 and 0.65% have α_t ≥ 0.99. The test-time task (t=1, x_t=x_1) is therefore barely sampled. Both networks share this, so composite vs temporal is fair, but the absolute level against UnCRtainTS may be depressed. On the deferred t≡1 control: medium–high importance for absolute claims and for whether Sec. 4.2 can be dropped; low for the audit.
2. **Test-informed choices.** The checkpoint rule is disclosed (sec/5_setup.tex:42). The β=0.8 revert is not (M4). The paste-back gate was chosen on validation (paste.tex, val column), which is good. On the deferred seed-42 epoch-100 retrain: medium–high, because every "two-seed" row in Tab. 2 mixes a best-val (seed 42, epoch 60/94) and a last-epoch (seed 1) checkpoint.
3. **Causal explanations favour architecture over sampler.** Both of our networks are trained on random dates spread across the year (sec/5_setup.tex:5–6), so they see seasonal prediction and snowy→snow-free pairs in training, while UnCRtainTS does not. The stacked-dates model gains +4.22 dB on far targets over UnCRtainTS (p=0.004), more than attention. The paper lists "model capacity and the loss" (p7/431–432) but not its own input sampler, which is the most likely factor (S5). On the deferred 4-band UnCRtainTS retrain: high importance, since it is the only way to make Sec. 6.1–6.2 a controlled comparison. As written the paper calls the comparison uncontrolled, which is acceptable for a workshop.
4. **The method is mostly masking.** Replacing learned weights with clear-fraction weights costs 0.14 dB (p=0.005). Dropping the clear-fraction bias collapses the network. So "cloud-aware" is the active ingredient and query–key attention is marginal (S6). A trained no-bias / no-null variant would be the real test (GPU; not requested here).
5. **Statistics.** Sound and well documented: exact sign-flip test, test-inverted intervals, ROI-level units, Marmara pooling, LOO, and an explicit "exploratory" caveat. Minor points: patch-weighted ROI sums let large ROIs dominate; the far test has only 8 eligible ROIs. The observed-pixel PSNR (patch-mean of MSE-derived values) is robust to dropping patches with <10% observed area (+0.14 dB either way, `obs.py`).
6. **Under-specified.** Which CPU produced the frozen manifest (C6). Whether the eval pipeline for the released models was checked against their own loader on a few patches: normalisation, band order, S1 date averaging (C-level; a 13-band score *above* the published one makes a broken pipeline unlikely). LPIPS on unstretched TOA reflectance mapped to [−1,1] is far from AlexNet's training distribution; say that LPIPS is reported for relative comparison only (C-level).
7. **Third seed; no-SAR network.** A third seed is low importance: seed spread is 0.08–0.28 dB against ROI spread of several dB. A no-SAR network is medium importance: U-TILISE found SAR negligible on SEN12MS-CR-TS, while the paper's SAR-mean probe finds 0.79 dB of reliance. Citing U-TILISE's SAR result next to the probe would be informative at no cost.

---

## 6. Presentation (brief)

- **Fig. 1** is a good teaser for the audit. Consider a third curve or annotation for the second-processor gap distribution (72% far). It would make (iv) visible at a glance, at zero line cost (same panel).
- **Fig. 2** (full width, about a third of page 2) is detailed for what the paper calls a case study. It could lose ~15% of its height if space runs short.
- **Tab. 2.** The RMSE column is a deterministic transform of per-patch PSNR (paper_tables.py:212). It ranks the composite network (0.0485) above UnCRtainTS (0.0498) despite 1.2 dB lower PSNR, and the text never discusses this. Drop it or explain it (C1).
- **Tab. 3.** Dense but earns its space. The "Δ minus the last column" instruction in the caption is clever but asks a lot of the reader.
- **Fig. 3** has no snow example, although snow is the biggest per-ROI effect (C7).
- **Balance.** The method (Sec. 4) gets more space than the audit (Sec. 3) in a paper whose title leads with the audit. The cuts below move about 10 lines from Sec. 4 to Sec. 3.

---

## 7. Ranked list of requested changes

Line costs are PDF lines in the two-column layout. References start at the bottom of p8 with no spare lines, so every addition is paid for by the cuts X1–X5 at the end. The net balance is given there.

### Must

**M1. State the tie-break dependence on the NumPy version, and that it survives the official precomputed files.**
*Where:* sec/3_protocol.tex:64–66 (p3/177–183); abstract sec/0_abstract.tex:4 (p1/006–007); Tab. 1 row (iv).
*Problem:* The text implies the published sampler is processor-dependent. UnCRtainTS's `requirements.txt` pins `numpy~=1.18.5`, which predates NumPy's processor-dispatched sort kernels, and `environment.yaml` leaves NumPy unpinned. The released precomputed files store per-date coverage only (`util/pre_compute_data_samples.py`), so `argsort` still breaks the ties.
*Fix (replacement for the sentence "However, NumPy's default sort … processors."):*
> "NumPy's default sort is not stable. The repository pins NumPy 1.18, but newer releases dispatch vectorised kernels by processor, and the released precomputed cloud statistics store cover values, not dates, so the ties are broken afresh in every environment."

Abstract: "…and ties between equally clear dates are broken in a way that depends on the NumPy version and processor."
*Check before writing:* the first NumPy release with processor-specific argsort (release notes).
*Cost:* +1 line in Sec. 3, +0–1 in the abstract.

**M2. Report that the tie-break changes the task mix, and that the far-target result replicates on the second target set.**
*Where:* sec/3_protocol.tex:66–68 (p3/183–189), Tab. 1 rows (i), (ii), (iv), sec/6_results.tex:124 (p7/424–427).
*Problem:* Tab. 1 and the abstract present 32% (target in inputs) and 34% (>60 d) as fixed properties. From `results/protocol/test_manifest_other_node.csv`:

| target set | >60 d | >120 d | median gap | target among inputs |
|---|---|---|---|---|
| second processor | 71.6% | 59.8% | 145 d | 21.7% |
| frozen | 34.3% | 15.9% | 15 d | 32.2% |
| documented earliest-date rule* | 33.5% | 9.6% | 15 d | 35.3% |

\*Reconstructed exactly from the two manifests on 3,671/3,716 patches; my reconstruction reproduces every frozen gap and target-in-input flag, 3,716/3,716.

The paper explains the lead rising from 0.53 to 1.57 dB only implicitly. On the second set the temporal network leads on far targets by **+3.12 dB (p=0.001, 11/12 ROIs, n=2,660)** against +3.19 on the frozen set, and trails on near targets by −2.34 (p=0.23). That is the strongest evidence in the paper for its stratified claim, and it is unused.
*Fix (replacement for "Under our protocol, … (9 of 13, p=0.15)."):*
> "This changes the task mix: on the second set, 72% of targets lie more than 60 days from every input (34% on ours, 33% under the documented earliest-date rule), and the target is an input on 22% of patches (32%). UnCRtainTS scores 28.42 and 27.89 dB on the two sets and the temporal network 28.96 and 29.46 dB, but on far targets the temporal network leads by 3.2 and 3.1 dB on both (second set: p=0.001, 11 of 12 ROIs)."

Tab. 1: (i) "32% of patches (22–35% by tie-break)"; (ii) "34% of targets >60 d (72% on another CPU)"; mark (iv) as also changing what is measured; caption "…test protocol and archive…". In 6.2 add "and on the second processor's targets (+3.1 dB, p=0.001)". In 6.1 (p6/396–397) add "(−0.34 dB, not significant)".
*Cost:* +2 lines in Sec. 3, +0.5 in 6.2, possibly +1 in Tab. 1.

**M3. Acknowledge U-TILISE's earlier critique of the SEN12MS-CR-TS evaluation.**
*Where:* sec/2_related.tex:22–25 (p2/109–116).
*Fix (replacement for "We find that … spatial correlation."):*
> "Stucker et al. [29] argued that scoring SEN12MS-CR-TS models only on the least cloudy date is optimistic, and trimmed its sequences to gaps of at most four weeks to limit seasonal change. We find that its standard test sampling can also leak the target into the inputs and mixes gap filling with seasonal prediction (Sec. 3), and we resample whole ROIs to account for spatial correlation."

*Cost:* +2 lines.

**M4. Disclose that β=0.8 was restored after a test-set comparison.**
*Where:* sec/5_setup.tex:43 (p6/363–365).
*Evidence:* commit 15459da; configs/sen12mscrts.yaml:13–16.
*Fix (replacement for "Both networks use β=0.8, and with β=0.5 …"):*
> "Both networks use β=0.8, which we restored after a uniform loss (β=0.5) scored lower on the test set in an early composite-network run; with β=0.5 (seed 42) the temporal network still gains 1.71 dB [1.01, 2.39] over the composite network."

*Cost:* +1 line.

**M5. Attribute the sampling rule to the benchmark's reference loader.**
*Where:* sec/3_protocol.tex:37 (p3/136–139).
*Problem:* The PatrickTUM/SEN12MS-CR-TS loader has the same argsort rule, the same [0,1] defaults and the "(earliest, in case of draw)" comment. The audit is of the benchmark, not of UnCRtainTS.
*Fix:*
> "For evaluation, the reference loader of SEN12MS-CR-TS [6], which UnCRtainTS [7] reuses (`fixed_sampler`, default input-cover range [0,1]), takes …"

*Cost:* +0.5 line.

### Should

**S1. Evaluate on reproducible target sets.** Two sets: (a) the documented earliest-date rule (`kind="stable"`), the only set anyone can regenerate from code; (b) NumPy 1.18.5 with the released precomputed coverage, the closest reconstruction of the published test set. Report at least the far share and target-in-input share for both. If possible, report the UnCRtainTS 13-band PSNR on (b), which could settle (vi). Add "and fix the tie-break to the earliest date (a stable sort)" to the Conclusion's recommendations (sec/7_conclusion.tex:25).
*Compute:* CPU for selection; inference only for scores (UnCRtainTS ran on CPU before; the temporal network needs about the same GPU time as the other-node run). No training.
*Cost:* +1 line in Sec. 3 (iv) or (vi), +0.5 in the Conclusion.

**S2. Make (vi) fairer and sharper.** Tab. 1 row label "Published scores not reproduced" → "Published scores between our two re-runs". Replace sec/3_protocol.tex:77 with:
> "The published values lie between the two. Their Table 1 also gives no PSNR for the least cloudy input and an RMSE of 0.079; on our four bands that baseline has RMSE 0.082 when the target can be an input, where its mean PSNR is infinite, and 0.100 when it cannot. The published evaluation therefore probably included property (i), although different cloud masks, the NumPy version (iv) or the sample count may also contribute."

*Evidence:* `results/trivial_least_cloudy/{uncrtaints,ours}/test_metrics.csv` (RMSE = 10^(−PSNR/20), patch mean); `refpapers/ev23_uncrtaints.txt` l.270.
*Cost:* +2 lines.

**S3. Make the abstract balanced and disclose the checkpoint rule there.** Proposed replacement for sec/0_abstract.tex:6–11, about the same length:
> "As a case study, we give a four-band SAR–optical composite network the individual dates through cloud-aware temporal attention, which raises PSNR by 1.0 dB with best-validation checkpoints and 1.8 dB at the last epoch. Most of the gain comes from masking cloudy dates: weighting dates by their clear fraction instead of the learned attention costs only 0.14 dB. With the target excluded and all baselines re-run on frozen samples, the network does not differ significantly from UnCRtainTS overall. On targets more than 60 days from every input it is 3 dB better on both processors' targets, and the composite network already has half of this margin; it tends to be worse where the inputs observe the whole patch. One snowy region drives most of the overall difference."

The one-seed ablation sentence can go to the body. If the author prefers to keep it, drop the masked-mean sentence instead.
*Cost:* 0 lines net. Check the rendered length.

**S4. Answer the second question in the Conclusion.** Add after sec/7_conclusion.tex:23:
> "Most of this gain comes from masking cloudy dates and from the null token; the learned weights add 0.14 dB, and stacking the dates as channels predicts distant targets better than attention."

Change contribution 3 (sec/1_intro.tex:42) from "We propose cloud-aware per-pixel temporal attention…" to "We give a composite-based SAR–optical network per-date inputs through cloud-masked per-pixel attention and analyse which parts matter…".
*Cost:* +2 lines.

**S5. Name the training input sampler as the likely cause of the snow and far-target differences.** Replace sec/6_results.tex:117 (p7/415–418) with:
> "Because s2cloudless flags much snow as cloud, snowy dates rarely become training targets for any of the models, but our training inputs are random dates of the year, which often pair snowy inputs with snow-free targets, whereas the adjacent-date sampler of UnCRtainTS rarely does."

In sec/6_results.tex:127 add "and our random-date training sampler" to the list of factors.
*Cost:* +0.5 line.

**S6. Frame the method contribution by what the evidence shows.** The masked-mean probe (−0.14 dB) and the collapse without the clear-fraction bias say that "cloud-aware" is the active part. Covered by the S3 and S4 wording. Also consider the title: "…and Cloud-Aware Temporal Fusion…" is closer to what the network does.
*Cost:* 0.

**S7. Make the duplicate comparison precise.** Replace sec/3_protocol.tex:73 with:
> "Networks we trained this way, which also used a different validation split, scored 1.0 to 1.9 dB higher on these ROIs than the same networks trained on the official split, and 0.4 to 0.7 dB higher elsewhere, so the copies themselves are worth about 0.5 to 1.2 dB."

*Evidence:* numbers.json `legacy_minus_official_*` (0.96−0.44 = 0.51; 1.89−0.69 = 1.20); configs/sen12mscrts.yaml:37–41.
*Cost:* +0.5 line.

**S8. Report inference time and FLOPs.** One and three steps, V100, per 256×256 patch, against UnCRtainTS. This needs no training. Put it in sec/5_setup.tex:35 and delete "still lacks inference times" from sec/7_conclusion.tex:17.
*Cost:* +0.5 line net.

**S9. Show that the 60-day split is not tuned.** In sec/6_results.tex:124 add:
> "(2.6 to 3.2 dB for thresholds from 30 to 120 days, all p≤0.02)"

*Evidence:* `thresh.py`.
*Cost:* +0.5 line.

### Could

- **C1.** Drop the RMSE column of Tab. 2, or note that it is a transform of per-patch PSNR that weights bad patches more. 0 lines.
- **C2.** Cite the visual sentinel (Lu et al., CVPR 2017) for the null token. +0.5 line.
- **C3.** Test whether UnCRtainTS's predicted variance flags far targets and snow patches (inference only). It would interest the UnCRtainTS authors and is fair to their main contribution. Only if space allows.
- **C4.** Per-band errors (B8 vs RGB) on far targets, since NIR carries phenology.
- **C5.** Strengthen (i): "the released test script keeps `min_cov=0`, `max_cov=1` and the fixed sampler (`test_reconstruct.py`)". +0.5 line.
- **C6.** Say which CPU produced the frozen manifest (footnote 1). 0 lines.
- **C7.** Replace Fig. 3 row 1 or 3 with a Europe 1970/20 snow patch, the paper's largest effect. 0 lines.
- **C8.** Change "Uncertainty is estimated by resampling whole ROIs" (sec/1_intro.tex:32) to "…by ROI-level sign-flip tests". 0 lines.
- **C9.** Change "where a clear input is close in time" (sec/7_conclusion.tex:24; also sec/7_conclusion.tex:4) to "on fully observed patches". 0 lines.
- **C10.** One clause on why training inputs are random dates with 10–100% cloud. +0.5 line.
- **C11.** One sentence on alternative protocols, e.g. separate gap-filling (inputs within ±30 d) and seasonal tasks, and why the paper keeps the reference sampler (comparability). +1 line.

### Cuts that pay for the above

- **X1.** Compress Sec. 4.2 Bridge + Sampling (sec/4_method.tex:17–31, p4/223–239, ~17 lines with the display) to:
  > "**Bridge.** Following DB-CR [12], f_θ predicts x̂₀ = f_θ(x_t, t, c) from points x_t = (1−α_t)x₀ + α_t x₁ on the noise-free path from the target to the composite, with α_t = 1−cos(πt/2) and t∼U[0.02,1], as in flow matching [17,19]; c is the composite, SAR, M, the input series and doy*. Because x₁ is also an input, x₀ follows from x_t by algebra for every t<1, so only draws near t=1 train the test-time task. We sample from x₁ in N=3 steps; one, three and ten steps give 29.07, 29.10 and 28.83 dB (seed 42), so the network acts as a one-pass regressor."

  Keep Eq. (1) inline or drop its display; Sec. 7's reference to "the bridge of Eq. (1)" can point to Sec. 4.2. **Saves ≈8 lines.**
- **X2.** Compress sec/2_related.tex:8–9 (p2/081–087) to:
  > "Diffusion models [11,20,35,40] and diffusion bridges [18,37] have also been applied; like InDI [3] and cold diffusion [1], our bridge adds no noise (Sec. 4.2)."

  **Saves ≈3 lines.**
- **X3.** Compress the no-bias / no-null probe sentences (sec/6_results.tex:157, p8/480–483) to:
  > "Removing the clear-fraction bias or the null token at test time lowers PSNR to 18.2 and 22.1 dB, the latter entirely on never-observed pixels."

  **Saves ≈1.5 lines.**
- **X4.** Cut the "Examples" paragraph to one sentence (sec/6_results.tex:59–61, p6/400–405); the Fig. 3 caption carries the rest. **Saves ≈3 lines.**
- **X5.** Trim sec/1_intro.tex:28–32 (p1/045–055), which previews Sec. 3 nearly sentence for sentence. **Saves ≈2 lines.**

**Balance.** Musts ≈ +7.5 lines; Shoulds ≈ +7.5 lines (S1, S2, S4, S5, S7–S9); total ≈ +15. Cuts X1–X5 ≈ −17.5. The Musts alone fit with X1 only. Take the Coulds only from what is left, about 2 lines.

---

## 8. Comparison with the round-7 meta-review

I wrote sections 1–7 before opening `review/`, and then read only `meta_review_round7.md`.

### New in this round (not in the round-7 meta-review)

| Item | Why it is new |
|---|---|
| **M1** NumPy pin and precomputed files | Round 7 (M2, evidence 2) recorded the processors and NumPy 2.4.3. Nobody checked the UnCRtainTS environment files: `requirements.txt` pins `numpy~=1.18.5`, and the released precomputed statistics store cover, not dates. |
| **M2** tie-break changes the task mix; far result replicates | Round 7 S6 added the second-processor *overall* scores. Nobody looked at that manifest's gap distribution (72% far, median 145 d, 22% target-in-input) or ran the far/near split on it (+3.12 dB, p=0.001, 11/12). |
| **M3** U-TILISE's prior critique | Not in the round-7 meta-review. (Earlier rounds may have raised it; I was asked not to read them.) The style reviewer used U-TILISE only as a prose reference. |
| **M4** β=0.8 restored after a test comparison | Not raised before; comes from commit 15459da and configs/sen12mscrts.yaml:13–16. |
| **M5** the rule is in the SEN12MS-CR-TS reference loader | Round 7 M2 attributed the sampler to UnCRtainTS only. |
| **S1** stable-rule and NumPy-1.18.5 target sets | New (CPU plus inference, no training). |
| **S2** (vi) label; least-cloudy RMSE clue in their Table 1 | New. |
| **S7** duplicate comparison confounded by the validation split | Round 7 C3 dealt with a different aspect (which ROIs trail). |
| **S9** threshold robustness (30–120 d) | New; round 7 C11 (per-pixel clear-gap stratifier) is a different analysis. |
| **C1–C3, C7** RMSE column, visual sentinel, UnCRtainTS variance, snow example in Fig. 3 | New. |

### Repeats of items already decided

- **Inference time (S8).** Round 7 C5 put it in the Sec. 5 TODO. I still list it as Should, because it needs no training and is not on the author's list of deferred GPU items. If the author has decided to defer it anyway, the Limitations sentence already covers it.
- **Bridge (X1).** Round 7 S2: "partly, shortened, not replaced". I am asking again, now as the main source of space for the Musts. My count agrees with round 7's: 3.3% of draws have α_t ≥ 0.95, 6.5% have α_t ≥ 0.9.
- **Title (S6).** Round 7 C1 left it to the author. I add only that the masked-mean probe argues for "fusion" over "attention".
- **Checkpoint wording in the abstract (part of S3).** Round 7 M1 is done in the body. I ask only that the abstract say which end of 1.0–1.8 dB uses the test-informed rule.
- **Deferred GPU items** (4-band UnCRtainTS, seed-42 epoch 100, t≡1, third seed, no-SAR/direct regression). Not re-argued. My importance ranking: 4-band UnCRtainTS high; seed-42 epoch 100 medium–high; t≡1 medium–high for absolute claims and for dropping Sec. 4.2; no-SAR medium; third seed low.

### Do the round-7 fixes hold up?

| Round-7 item | Status now |
|---|---|
| M1 checkpoint qualifier | **Holds** in the body (1.04 dB, 12/13; 0.22 dB, p=0.55, all verified). The abstract is still slightly generous (S3). |
| M2 exact attribution | **Holds** for what it says. I re-verified `fixed_sampler`, the [0,1] defaults, the "(earliest)" comment, the adjacent-date `random_sampler`, the 32×32 L-TAE and the s2cloudless settings against the public repository. It is **incomplete** in two ways that the UnCRtainTS authors will notice: the NumPy pin (M1) and the reference loader (M5). |
| S3 validation mismatch | **Holds** (69% vs 24%, numbers.json `paste_D30_r0`). |
| S4 test-inverted intervals | **Holds.** I read `paired_ci`/`signflip` (scripts/paper_tables.py:88–137) and recomputed p for all, far and near subsets independently. The interval excludes 0 exactly when p<0.05 in every row of Tab. 3. |
| S5 snow audit | **Holds** (26/6/2+1/1 of 36; 16/17 Tianjin; verified from `visual_count_*.csv`). |
| S6 other-node targets | **Numbers hold** (28.42→27.89, 28.96→29.46, +1.57, p=0.15, 9/13, recomputed). **Interpretation missing:** the sentence reads as if the ranking moved by chance. It moved because the second target set has twice as many far targets, and the stratified result is stable across the two sets. That is M2, the most valuable change in this round. |
| S7 hedges | **Partly holds.** "Tends to be worse where a clear input is close in time" (sec/7_conclusion.tex:24) is imprecise, because "near" is defined by the nearest input, clear or not (C9). |
| S8 probes | **Holds.** I would compress further (X3). |
| C9 snow mechanism | **Does not fully hold.** The added mechanism (s2cloudless flags snow, so snowy dates rarely become targets) applies equally to UnCRtainTS, so it cannot explain why our networks remove snow and UnCRtainTS does not. The input sampler can (S5). |
| Open item 3 (untraceable numbers) | Still untraceable in the repository. The seed-1 best-validation epochs 10 and 44 agree with the project's experiment notes, but they should go into `numbers.json` or a results file. |
| Layout | Round 7 recorded about 2 spare lines. After commit 44a160b there are none, so every addition in Sec. 7 is costed against X1–X5. |

### Score difference from round 7

Round 7 gave clarity 4 and significance 4, and 4/5 overall after its M1/M2. I give clarity 3 and significance 3 for two reasons. The second research question is never answered in the Conclusion. And the paper's most significant finding, that the overall score's sign changes with the sampling while the stratified far-target result replicates, is in the data but not in the text. With M1–M5 and S1–S4 applied, I would move to 4/5.
