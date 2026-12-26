# Review R1: remote-sensing reviewer (EarthVision 2027)

**Paper:** "Attending Across Dates: Temporal Diffusion Bridges for SAR-Guided Cloud Removal in Satellite Time Series"
**Reviewer profile:** Sentinel-1/2, SAR–optical fusion, cloud removal, satellite image time series (SITS)
**Recommendation:** Weak reject (borderline). Confidence 4/5.

I checked every claim marked "verified" against the per-patch CSVs in `results/`, the code, or `paper/numbers.json`. Analyses I ran myself are marked [computed]. Anything I could not check is marked [unverified].

---

## 1. Problem and significance

**What the study actually solves.** The input is three Sentinel-2 dates (B2, B3, B4, B8), each partly or fully cloudy, plus the Sentinel-1 VV/VH acquired on those three dates. The model produces a cloud-free 10 m image for a *specified, different* target date. Under the evaluation protocol the inputs are always the **first three valid dates of 2018, i.e. January** (`data/sen12mscrts_dataset.py:285`, `input_policy="first"`). The target is the least-cloudy date anywhere in the year. So 43% of test patches (1,592 / 3,716, non-winter targets) ask the model to predict a spring, summer or autumn surface from January observations. That is partly cloud removal and partly **seasonal extrapolation**. No operational user reconstructs July from January.

**Two contributions are robust:**
- (i) Giving the network the individual dates, through cloud-aware per-pixel attention, beats feeding it a single composite: +1.75 dB, 13/13 tiles, exact sign-flip test p = 0.0002 [computed].
- (ii) The audit of SEN12MS-CR-TS. The common protocol puts the target among the inputs on 31% of patches, three test tiles are duplicated in the training archive, and baselines are re-scored on identical samples.

**What is not established is the implied state-of-the-art claim against UnCRtainTS.**

**Is it stated clearly?** Partly. The abstract and introduction present the method, but never say what an end user gains. An RS reader cares about four things:
1. Spectral fidelity of reflectance and indices (NDVI from B4/B8).
2. Not hallucinating surface change (harvest, flooding, snow melt).
3. Knowing when to trust the output.
4. Cost at scale (a 10,980 x 10,980 px S2 tile).

The paper argues mainly through LPIPS "realism". To a remote-sensing audience, sharp-but-wrong is *worse* than blurry-but-honest. The framing should move from "more realistic" to "where and when per-date fusion is more accurate, and where it fails."

**Does the community need it?** Yes. Gap-free optical SITS fused with SAR is a real need, and an honest audit of SEN12MS-CR-TS is useful to everyone working on this benchmark. The audit and the controlled ablation are the paper's real value. The "diffusion" and "SOTA" framing is what will get it rejected.

---

## 2. Strengths

1. **Controlled comparison.** Baselines are re-run from released weights on exactly the same samples instead of copying table numbers. This is rare and good practice.
2. **Protocol audit.**
   - Excluding the target from the inputs is well motivated.
   - The size of the effect is real. Under the UnCRtainTS protocol, on the 1,165 patches where the target is an input, UnCRtainTS scores **37.57 dB versus 26.32 dB elsewhere** (+4.5 dB from copying). Ours gains +1.7 dB on the same patches [computed from `uncrtaints_diagonal_1/uncrtaints/test_metrics.csv` and `paste_a08_s1_e100/paste_test_uncrtaints.csv`, inf-PSNR rows].
   - This is a strong, quotable result that the paper currently understates.
3. **Statistics at the right level.** Resampling over tiles, not patches, is the right instinct.
4. **Honest reporting of negatives.** One step matches three, the paste-back gain on test is small, the day-of-year effect is not significant, and LPIPS is acknowledged as part of the loss.
5. **Ablation ladder.** Single composite, then mask, then stacked channels, then attention, then day of year. The stacked-channels row is the right kind of control (but see W6).
6. **Reproducibility.** All tables are generated from CSVs by one script (`scripts/paper_tables.py`).

---

## 3. Major weaknesses (most decision-relevant first)

### W1. The headline claim against UnCRtainTS rests on an anti-conservative interval and one outlier tile
*Where:* `0_abstract.tex:12`, `1_intro.tex:33`, `5_results.tex:52`, `6_conclusion.tex:18`

- **The interval method.** The only significant win over UnCRtainTS is "+1.53 dB [+0.23, +2.96] on the 10 clean ROIs with paste-back". It uses a percentile bootstrap over **10 clusters**, which is known to under-cover. Tile-level tests on the same numbers [computed]:
  - t-interval over 10 tile means: **[−0.23, +3.10]**.
  - Exact sign-flip permutation test: **p = 0.088**.
  - Sign test: 7/10 tiles positive, p = 0.34.
- **Without paste-back.** Clean +1.25: t-CI [−1.35, +3.58], 6/10 tiles. Full test set +0.53: 6/13 tiles, median per-tile difference **−0.16 dB**.
- **One tile carries the result.** On europa/ROIs1970/20 (315 patches) UnCRtainTS collapses to **18.28 dB**; ours scores 26.4 and U-TAE 21.0.
  - That single tile adds **+0.67 dB** to the overall mean difference.
  - Without it the overall difference is **−0.15 dB**, and the clean-subset difference falls from +1.25 to **+0.47 dB** [computed].
- **The subset is post hoc.** The "clean" subset was defined after seeing that the duplicated tiles favour the baseline.
- **Why it matters.** A reviewer will read the abstract's "+1.53 [+0.23, +2.96]" as SOTA, and it does not survive a standard tile-level test.

### W2. Unverified, probably wrong, insinuation that the baseline was trained on test data
*Where:* `4_setup.tex:33`, `5_results.tex:54–55`, `6_conclusion.tex:18`

- The paper says the released UnCRtainTS weights were "presumably trained on the released train directory, including the three duplicated test ROIs". It adds that "the pattern is what training on the duplicated ROIs would produce", and the conclusion speaks of "test regions that do not leak into the training data".
- The repository says otherwise: `data/sen12mscrts_dataset.py:73` reads "*Official splits, as hard-coded in the UnCRtainTS loader*". The project's own run notes concluded the leak came from *our* loader globbing `train/`, and that UnCRtainTS's hard-coded split lists mean the published models never trained on these tiles.
- The per-patch data also has a non-leakage explanation [computed]:
  - All 716 duplicated-tile patches have **winter targets** (same season as the January inputs).
  - Winter is exactly where UnCRtainTS wins (−0.92 dB for us overall in winter).
  - Clean winter tiles show the same "UnCRtainTS at about 35 dB, ours 2.6–4.7 dB behind" pattern: america/ROIs1970/132 −4.69, asiaEast/ROIs1970/139 −2.99, europa/ROIs1868/142 −2.64.
  - A label-permutation test that the three duplicated tiles' mean is this low gives p ≈ 0.04. That is weak evidence, confounded with season.
- **Why it matters.** Implying that a named competitor's results are contaminated, without checking their loader, is the kind of error that sinks a paper. The UnCRtainTS authors are active EarthVision reviewers.
- **Fix.** Read the UnCRtainTS `dataLoader.py`. Then either state the fact with a code reference, or delete the insinuation and justify the clean subset only by your own legacy runs.

### W3. Information asymmetry: only the proposed model is told the target date
*Where:* `3_method.tex:73, 92–95`; `scripts/eval_uncrtaints.py:99–107`

- Ours receives each input's offset to the target (Δd_k) and the target day of year.
- UnCRtainTS receives only the input acquisition dates (days since the S1 launch). It cannot know whether to output a January or a July surface.
- The comparison splits cleanly along this line [computed, two-seed mean, our protocol]:

| Target season | Patches | Ours − UnCRtainTS |
|---|---|---|
| Same season as inputs (winter) | 2,124 | **−0.92 dB** |
| Different season | 1,592 | **+2.47 dB** (+1.64 without europa/ROIs1970/20) |

- A large part of the advantage over UnCRtainTS is plausibly "knowing the target date" rather than "attending across dates". This is legitimate operationally, since you always know which date you want, but the paper never mentions the asymmetry.
- The day-of-year ablation (+0.29, n.s.) does not settle it, because Δd still carries target-date information in the "no day of year" model.
- **Fix.** At minimum, discuss the asymmetry and report the same-season / different-season split. Better, retrain UnCRtainTS with Δd as an extra input (see §6c).

### W4. "SAR-guided", but there is no evidence SAR contributes anything
*Where:* title, `0_abstract.tex:4–5`, `3_method.tex:57–62`

- There is no SAR-free ablation on SEN12MS-CR-TS.
- The authors' own unreported experiment points the wrong way. Adding the **target-date** SAR, the most informative SAR for an unobserved date, gave +0.14 dB overall and **−0.01 dB on the clean tiles** (`results/ts_tsar` vs `results/ts_v1`, legacy split, one seed).
- If the model ignores even target-date SAR, a reader will suspect it largely ignores input-date SAR too.
- An EarthVision RS reviewer will ask this first. A paper with "SAR-Guided" in the title must show what SAR buys, and on which pixels (never-observed ones in particular).

### W5. The "diffusion bridge" does nothing measurable; the model is a one-pass regressor
*Where:* title, `1_intro.tex:11–14`, `2_related.tex:24–26`, `3_method.tex:33–51`, `5_results.tex:82–85, 159–164`

- The bridge is noise-free, trained with x̂₀-prediction, and one step equals three (29.07 vs 29.10 dB).
- The paper concedes "the first step at t = 1 is a direct regression of x₀" and "the model can run as a one-pass network". The output is a single deterministic image trained with L1 + LPIPS.
- The perception–distortion argument (`5_results.tex:82–85`: "a generator commits to a plausible surface") therefore does not apply.
- Beating the baseline on *both* PSNR and LPIPS under heavy cloud means the model is better informed (per-date attention, SAR at every scale, the target date). It does not mean it is "generative". Sharpness more plausibly comes from the LPIPS term and the median-seeking L1.
- **Fix.** Either add the regression control (same network, t ≡ 1), or drop "Diffusion" from the title and the generative narrative.

### W6. Ablation and checkpoint protocol are inconsistent, and the headline gain depends on the rule
*Where:* `4_setup.tex:49–53`, `5_results.tex:105–110, 116–123`

- **Ablation ladder.** The caption says "each row changes one thing". The *stacked-as-channels* run has `date_conditioning: true` (`configs/sen12mscrts_temporal_concat.yaml`), but the *per-pixel attention* row is the no-day-of-year run. That step removes day-of-year conditioning *and* changes the fusion.
  - The like-for-like comparison (both with day of year) is full − stacked = **+1.20 dB** (tile mean; permutation p = 0.03).
  - That comparison is itself confounded: full is the epoch-60 best-validation checkpoint, stacked is epoch 100.
- **Checkpoint rule.** The text says "keep the checkpoint with the best validation PSNR", yet seed 1 is reported at epoch 100. The undisclosed seed-1 best-validation checkpoints are in `results/`:
  - Temporal seed 1, best-val (epoch 10): **27.94 dB**, versus 28.82 at epoch 100 (`ts_temporal_a08_official_s1`).
  - Single composite seed 1, best-val (epoch 44): **27.72 dB**, versus 27.16 at epoch 100 (`ts_v1_official_s1`).
- Depending on the rule, the headline "temporal fusion adds +1.76 dB" ranges from **+1.04** (best-val for both seeds) to +1.76.
- The project notes also record that the seed-42 single-composite run (`ts_v1_official`) is best.ckpt at **epoch 94**, not epoch 100 as `4_setup.tex:53` states [from notes; not checkable from repo files].
- Switching rules after seeing the numbers is what a skeptical reviewer will assume. Disclose it and fix it with the planned retrain under a fixed final-epoch rule.

### W7. The cloud-cover and region stories are tile effects, not cloud effects
*Where:* `5_results.tex:77–92`, Fig. 3

The cloud-cover bins are confounded with tiles [computed, tile-bootstrap within bin]:

| Bin | Patches / tiles | Ours − UnCRtainTS | Problem |
|---|---|---|---|
| ≤10% | 440 / 3 | −2.81 dB | 55% of patches from america/ROIs1970/132; −0.76 dB without it |
| 50–70% | 1,345 / 12 | +1.62 dB, CI [−1.30, +4.35] | **+0.26 dB without europa/ROIs1970/20** |
| 70–90% | 625 / 11 | +0.04 dB | Not mentioned in the text |
| >90% | 657 / 9 | +2.09 dB, CI [+0.16, +4.55] | The only bin that holds up |

- "Gains are largest under the heaviest cloud" (`0_abstract.tex:14`) is supported by one bin. Fig. 3a has no error bars and no tile counts.
- Fig. 3b "by continent" rests on 1 (W. Asia), 2 (Americas), 2 (Africa), 3 (E. Asia) and 5 (Europe) tiles. These are not regional findings.
- **Fix.** Show a per-tile figure or table, and stratify by the never-observed fraction (`composite_coverage`) with tile-level CIs.

### W8. Unfair baseline conditions in both directions, undiscussed
*Where:* `4_setup.tex:26–34`, `6_conclusion.tex:3–4`

The baselines:
- were trained on 13 bands, with capacity spread across SWIR and red-edge, but are scored on 4;
- were trained on their own sampler, so the "ours" protocol is a distribution shift for them but not for us;
- do not get the target date (W3).

Model sizes also differ: ours is 129.4 M parameters [unverified count], while UnCRtainTS and U-TAE are lightweight. Their parameter counts are not reported; please verify and add them.

The only clean way to resolve all four issues at once is to **retrain UnCRtainTS on your pipeline**: 4 bands, the official split without the duplicates, your sampler, optionally with Δd. It is a small model.

### W9. The low-cloud deficit has a simpler explanation than "perception–distortion"
*Where:* `4_setup.tex:15–16`, `5_results.tex:82–85`

- Training inputs are drawn with **≥10% cloud per date** (`train_min_input_cov: 0.1`). So the ≤10% test bin (11.8% of test patches) is essentially out of distribution.
- The loss also weights pixels visible in some input at 0.2 versus 0.8 for never-observed ones.
- The data match this explanation [computed from `psnr_cloud` and `composite_coverage`]:
  - On pixels visible in at least one input with winter targets, UnCRtainTS reaches 32.8 dB and ours 30.8 dB: **2 dB worse at passing through pixels it can see**.
  - On never-observed pixels, ours leads by about **+1.1 dB** overall.
- The unreported frozen-judge analysis (legacy models, `results/judge_ts_v1`) reached the same conclusion: on clear pixels the reconstruction agrees with the target land cover *less* than the raw composite does.
- This clear-pixel degradation is the model's main weakness for RS use. The paper calls it "re-synthesis" rather than diagnosing it.

---

## 3b. Minor weaknesses

1. `1_intro.tex:24`, `4_setup.tex:22`: "32%" should be **31%**. 1,165 / 3,716 = 31.4% of patches have infinite PSNR after pasting (`paste_*/paste_test_uncrtaints.csv`).
2. Terminology: the abstract says "13 test regions", the text "ROIs", Fig. 3b uses "region" for continent, and the code says tile. Pick one ("test sites" or "ROIs"). Never use "region" for both continents and ROIs.
3. `5_results.tex:16`: "± is half the difference between two seeds" is not an uncertainty. Show both seeds or the range.
4. `tables/main.tex:7`: the paste-back row is bolded as best PSNR although its difference from no-paste is +0.19 [−0.41, +0.95]. Bolding non-significant differences is misleading.
5. LPIPS methodology (`utils/metrics.py:224`): reflectance in [0, 1] is mapped linearly to [−1, 1] with no stretch. S2 surface reflectance is mostly 0.02–0.3, so AlexNet sees very dark, low-contrast images, well outside the data LPIPS was calibrated on. The training backbone is also the evaluation backbone. Report a stretched LPIPS and a backbone not used in training (LPIPS-VGG or DISTS).
6. `4_setup.tex:12`: s2cloudless is not cited, and there is **no cloud-shadow mask**. Shadows count as "clear" in the composite and in paste-back.
7. `4_setup.tex:18`: the evaluation target is the least-cloudy date, not a verified clear one. UnCRtainTS also does not filter. Report the distribution of target cloud cover and the metrics on strictly clear targets.
8. `4_setup.tex:11`: VH is clipped at −25 dB. Over water and smooth bare soil VH is often below −25 dB, so the clip saturates exactly the surfaces that flood users care about. It is consistent with UnCRtainTS, so just say so.
9. `5_results.tex:89`: "West Asia" is a single tile (asiaWest/ROIs1868/100).
10. `6_conclusion.tex:22`: "per-pixel attention beats channel stacking by 0.8 dB". The like-for-like number is +1.20 (W6), with a checkpoint caveat.
11. `2_related.tex:15`: the novelty is stated against U-TAE only. UnCRtainTS, I believe, aggregates at full resolution without U-TAE's downsampling [unverified]. If so, "attends at every pixel" is not a difference from the strongest baseline. Differentiate from UnCRtainTS explicitly.
12. `2_related.tex:20`: DiffCR is, to my knowledge, evaluated on the multi-temporal Sen2_MTC sets with three cloudy inputs [unverified]. "Conditions on the cloudy image" understates it. Also position against **SeqDMs**, a SAR + time-series diffusion model on the same dataset (28.07 dB published). The intro's "generative models use only one optical date" ignores it.
13. Fig. 2:
    - The examples are hand-picked (`scripts/paper_qualitative.py:26`). The three wins sit at the 84th–93rd percentile of the per-patch gain.
    - Two of the four rows (asiaEast/ROIs1868/73, africa/ROIs2017/32) come from the duplicated tiles that the text argues are compromised.
    - There is no NIR false-colour view, no error map, and no input dates. The single SAR panel does not say which date it shows.
14. `3_method.tex:65`: 129.4 M parameters [unverified]. The 28-block bottleneck plus Vision Mamba is unexplained and not ablated, and no FLOPs or runtime are given (acknowledged in `6_conclusion.tex:11`).
15. The compiled `main.pdf` is stale: it still shows the LPIPS TODO and "Anonymous CVPR submission". Rebuild it.
16. Page budget: `paper/README.md` says "8 pages including references". CVPR-format workshops, EarthVision included, normally allow 8 pages *excluding* references; verify against the 2027 call. If so, you have about one page for the missing analyses.
17. The abstract is 16 short sentences, nearly all numbers, with no sentence on why it matters. EarthVision abstracts typically state problem, gap, method, key result and implication in about 150–200 words.
18. SSIM uses the scikit-image Gaussian-window version (`ssim_ref`), while UnCRtainTS reports pytorch_ssim (zero-padded). Say so, since it shifts numbers by about 0.002. RMSE, the leaderboard metric, is missing although `mae` is already in the CSVs.

---

## 4. "Why is this included?"

1. **Why "Diffusion Bridge" in the title**, when one step is as good as three and the output is deterministic?
   *Would satisfy me:* the same network trained as a direct regressor (t ≡ 1) loses at least about 0.5 dB or measurably blurs; otherwise rename.
2. **Why is the cloud-weighted loss (α = 0.8) a method component?**
   - Your own official-split runs show the temporal model with a uniform loss at 28.94 dB versus 29.10 with α = 0.8 (`results/ts_temporal_official` vs `ts_temporal_a08_official`).
   - The legacy single-composite run with a uniform loss was −0.93 dB, but most of that came from one tile, and validation PSNR disagreed with test.
   - *Would satisfy me:* a stated rationale plus the official-split number, or demote the loss to an implementation detail.
3. **Why is "target-date conditioning" a named contribution** (`1_intro.tex:32`) when its ablation is +0.29 dB, not significant, and equal to the seed gap?
   *Would satisfy me:* drop it from the contributions, or show it matters on different-season targets specifically.
4. **Why is paste-back a row of "Ours" in Table 1 and bolded?** Its test gain is +0.19 dB, not significant, and it raises LPIPS. Keeping observed pixels is standard practice in operational compositing.
   *Would satisfy me:* present it as a diagnostic showing that the clear-pixel deficit is the model's weakness, not as a method row.
5. **Why train with LPIPS and then lead with LPIPS?** The caveat paragraph is honest, but the abstract still headlines 0.262 → 0.169.
   *Would satisfy me:* the headline perceptual claim uses a metric not optimised in training.
6. **Why keep the "UnCRtainTS protocol" column in the main table**, given that your reproduction of their protocol is 1.1 dB easier than their published number (28.98 vs 27.84)?
   *Would satisfy me:* rename it "target-in-pool sampling", explain or bound the 1.1 dB discrepancy, and move it to a secondary table with the 13-band baseline numbers.
7. **Why a 129 M-parameter backbone** (28 NAFBlocks at the lowest level plus 2 Vim blocks) against roughly 1 M-parameter baselines?
   *Would satisfy me:* a parameter, FLOP and runtime table, and either a justification or a smaller variant.
8. **Why continents in Fig. 3b?**
   *Would satisfy me:* per-tile results; continents are not a sampling unit here.
9. **Why these four qualitative examples?**
   *Would satisfy me:* a stated selection rule (random, or the 10th/50th/90th percentile of the per-patch difference), from non-duplicated tiles.
10. **Why the perception–distortion paragraph** (`2_related.tex:24–26`, `5_results.tex:82–85`), when the model is not sampling from a posterior?
    *Would satisfy me:* remove it, or support it with a stochastic variant.

---

## 5. "Why is this not included?"

| # | Missing item | How essential |
|---|---|---|
| 1 | **No-SAR ablation** (train without SAR, or at least zero/shuffle SAR at test time), split into never-observed and observed pixels | **Essential** for a "SAR-guided" paper |
| 2 | **Same-season vs different-season split and temporal-gap distribution.** Inputs are always January. The data exist (season column; the paste-back gate fractions give the cumulative distribution of source-date gaps: 17% of pixels within 15 days, 24% within 30, 45% within 60, 72% within 180) | **Essential**: it changes the interpretation of every number |
| 3 | **Per-tile results table or figure** with tile-level tests | **Essential** given heterogeneity (per-tile Δ ranges from −5.0 to +7.9 dB) |
| 4 | **Trivial RS baselines**: least-cloudy input, the composite x₁ itself, mosaicking, temporally nearest clear pixel. The SEN12MS-CR-TS and UnCRtainTS papers report least-cloudy and mosaicking. | **Essential**: RS reviewers always ask what simple compositing achieves |
| 5 | **Fair baseline**: UnCRtainTS retrained on 4 bands, official clean split, your sampler, ± Δd | High |
| 6 | **Regression control** (t ≡ 1) | High, or rename |
| 7 | **Params / FLOPs / runtime per patch and per S2 tile** | High: EarthVision cares about scalability; already a TODO |
| 8 | **Spectral fidelity**: per-band errors, especially B8, and **NDVI MAE**. NIR is what crop monitoring uses, and the figures show RGB only. | High for an RS audience |
| 9 | **Observed vs never-observed pixel metrics** (computable now, see §6b) | High: it is the clearest picture of what the model does |
| 10 | **Hallucination / uncertainty discussion.** In Fig. 2 row 2 all inputs are 100% cloudy, so the field states are invented from January SAR. Show how wrong such confident structure is (e.g. NDVI error on fully-cloudy pixels) and discuss the risk. | High |
| 11 | **Target-date SAR result** (already run; legacy) | Medium: pre-empts the obvious "why not use the target's SAR?" |
| 12 | **Downstream evaluation** (frozen land-cover judge; code and legacy results exist) | Medium, a strong differentiator at EarthVision |
| 13 | **Attention-weight maps** (w_k and null token) on a few patches | Medium: cheap, interpretable, makes the "which date to trust" story visible |
| 14 | **Ablation of the claimed novelties**: log-clear bias, null token, 1 vs 3 scales | Medium: these are the stated differences from U-TAE, and none is tested |
| 15 | **Related work**: AllClear (NeurIPS 2024 D&B), U-TILISE (TGRS 2023), SADER, CTGAN/Sen2-MTC, EMRDM (CVPR 2025), SAR–optical time-series regression of NDVI (e.g. Garioud et al. 2021; Zhao et al. 2020), classical temporal gap-filling (harmonic / Whittaker), s2cloudless | Essential for the related-work section |
| 16 | **Shadow masking and target-cloud filtering** | Medium |
| 17 | **Protocol / timeline figure**: 30 acquisitions, which are inputs, which is the target, Δd | Medium; it makes the season issue obvious at a glance |
| 18 | **13-band reconstruction, a second dataset or year** | Low for a workshop (acknowledged); journal extension |

**Experiments in `results/` and whether their omission was right:**
- **`ts_v1`, `ts_temporal`, `ts_tsar`, `ts_loss`, `*_composite` (legacy split, trained on the duplicated tiles).** Rightly kept out of the tables. Two findings deserve one sentence or a supplement line, flagged as legacy and single-seed:
  - target-date SAR adds nothing on clean tiles;
  - a uniform loss loses −0.93 dB for the single-composite model, with validation disagreeing with test.
- **`ts_temporal_official` (uniform loss, official split, 28.94 dB, +1.71 over the single composite).** Wrongly omitted. It is a free third replicate showing the temporal gain is robust to the loss choice. It also undercuts the cloud-weighted loss as a component (§4.2).
- **`ts_temporal_a08_official_s1` (best-val epoch 10, 27.94) and `ts_v1_official_s1` (best-val epoch 44, 27.72).** Must be disclosed, at least as a sentence on checkpoint sensitivity. Hiding them while the text claims best-validation selection is the single most damaging thing a reviewer could find.
- **`judge_*` (legacy only).** Rightly kept out as-is. Re-run on the official models; it is the most RS-relevant analysis you have.
- **`v2`, `v3_lpips` (single-date SEN12MS-CR, about 25 dB).** Rightly kept out. Consequently, do not lean on "our single-date model follows DB-CR's design" as if it were validated.

---

## 6. Concrete changes

### (a) Text and structure edits doable now

**Title options**, dropping "Diffusion" unless the regression control is run:
- "Which Date to Trust? Cloud-Aware Per-Pixel Temporal Attention for SAR–Optical Cloud Removal"
- "Per-Date Attention for Multi-Temporal SAR–Optical Cloud Removal: A Controlled Study on SEN12MS-CR-TS"

**Proposed abstract** (about 180 words; fill in LPIPS after re-scoring):
> Clouds interrupt Sentinel-2 time series, and cloud-removal models increasingly combine several cloudy dates with cloud-penetrating Sentinel-1 SAR. We study how such a model should use the individual dates. Starting from a SAR-guided image-to-image network that sees one cloud-aware composite, we add a shared per-date encoder and per-pixel attention over dates, biased by each date's local clear fraction, with a null option for pixels never observed. On SEN12MS-CR-TS (RGB+NIR, three input dates), per-date fusion improves the same network by 1.8 dB PSNR, on all 13 test sites. We also audit the benchmark: in the standard sampling the target date is itself an input in 31% of test samples, and three test sites are duplicated in the released training archive. Re-running released UnCRtainTS and U-TAE weights on identical samples, our model is on par with UnCRtainTS in PSNR overall. It is better for targets in a different season from the inputs (+2.5 dB) and on pixels cloudy in every input, and worse at reproducing pixels visible in a same-season input. [LPIPS/perceptual sentence after re-scoring, with a metric not used in training.]

**Intro contribution 2** (`1_intro.tex:33`), replace with:
> A controlled comparison with the released UnCRtainTS and U-TAE weights on identical samples. PSNR is on par overall (+0.5 dB, 6 of 13 sites ahead). The advantage is concentrated in targets from a different season than the inputs and in never-observed pixels. UnCRtainTS is better where a same-season clear input exists.

**`4_setup.tex:33–34`**, replace "presumably trained … duplicated test ROIs" with the verified fact. If their loader excludes the duplicates:
> UnCRtainTS selects training tiles from hard-coded lists that exclude these tiles, so the duplicates affect only pipelines that read every tile under `train/`, as our first experiments did. We drop them from our training and also report the 10 non-duplicated test sites separately.

Delete `5_results.tex:54–55` and change `6_conclusion.tex:18`.

**`4_setup.tex:49–53`, checkpointing** (after the seed-42 retrain):
> Validation PSNR proved an unreliable checkpoint selector. For one seed it peaked at epoch 10, whose test PSNR is 0.9 dB below that of epoch 100, largely because one of the five validation sites has bright, snow-like "clear" targets. We therefore report the final epoch-100 weights for every model and seed.

Until the retrain, state the actual rule for every row, and the range the headline takes under the alternatives.

**Ablation caption** (`5_results.tex:105–110`): either reorder the ladder as single composite → +mask → stacked (+day of year) → attention (+day of year) = full, then full without day of year as a separate row, or state explicitly that the stacked row also has day-of-year conditioning.

**`5_results.tex:82–85`**, replace the perception–distortion paragraph with:
> Where an input already shows the surface in the same season, UnCRtainTS passes it through more faithfully: on such pixels it is about 2 dB better. Three factors plausibly contribute. Our training inputs always have at least 10% cloud, so nearly clear inputs are out of distribution. Our loss down-weights pixels visible in some input. And the network re-predicts every pixel. Date-gated paste-back removes most of this gap.

**`5_results.tex:87–92`**: replace continents with a per-tile table, and the target-season paragraph with the same-season / different-season split.

**Limitations**: add
- that the inputs are always January dates, so many targets are cross-season;
- that the baselines are not told the target date;
- hallucination risk under full cloud, with no uncertainty estimate;
- no shadow mask, and targets not guaranteed clear;
- model size.

**Related work**: add the references in §5 row 15; fix the DiffCR description (verify); add a sentence positioning against SeqDMs and UnCRtainTS's full-resolution aggregation (verify).

**Structure**: make "Evaluation protocol" its own short section (§4) with a timeline figure, and add a short "Discussion: implications for operational use" before Limitations.

**Fixes**: 32% → 31%; settle on one site term ("site" or "ROI"); rebuild the PDF; report both seeds instead of the half-difference "±".

### (b) Analyses computable now from the per-patch CSVs (no GPU)

1. **Per-tile table** (13 rows): n, mean cover, % winter targets, UnCRtainTS / single composite / full / paste PSNR, Δ. Add tile-level t-interval and exact sign-flip p-values next to the bootstrap for every headline comparison. I computed the key ones above.
2. **Same-season vs different-season split** for every method and both protocols. Headline: −0.92 vs +2.47 dB against UnCRtainTS; versus the single composite, gains in all seasons (winter +2.1).
3. **Observed vs never-observed pixel PSNR**, from `psnr_cloud` (computed on the composite never-clear mask for all methods; see `scripts/eval_uncrtaints.py:177`) and `composite_coverage` (in `paste_*/paste_test_ours.csv`). Use MSE_obs = (MSE − f·MSE_M)/(1 − f). Overall: never-observed, ours 28.90 vs UnCRtainTS 27.76; observed, 28.73 vs 28.69.
4. **Stratify by never-observed fraction** (`composite_coverage`) instead of mean input cover, with tile-bootstrap CIs and tile counts per bin. Redraw Fig. 3a with error bars.
5. **Sensitivity rows**: excluding europa/ROIs1970/20; the median of per-tile differences; unweighted tile means.
6. **Target-in-pool quantification**: 37.57 vs 26.32 dB for UnCRtainTS, 33.2 vs 27.6 for ours (seed 1). On the 69% of patches where the two protocols coincide, ours leads by about 1.25 dB (seed 1). Caveat: all 1,165 overlap patches have winter targets, so the coinciding set is enriched in different-season targets, where ours is favoured.
7. **Checkpoint-sensitivity table**: best-val vs epoch 100 for each seed, already in `results/`.
8. **Temporal-gap descriptor**: cumulative pasted fraction versus D on test (17 / 24 / 45 / 51 / 72 / 76%) as the distribution of the source-date gap for observed pixels.
9. **Leaderboard metrics**: RMSE and MAE for all methods (`mae` is in the CSVs), and the baselines' 13-band numbers (`*_13` columns) in a secondary table.
10. Optional, flagged as legacy: the target-SAR and uniform-loss deltas, and the legacy-vs-official leakage effect on your own model (on duplicated tiles: +1.9 dB single composite, +1.0 dB temporal, versus +0.7 / +0.4 on clean tiles). This calibrates how large a leakage effect looks.

### (c) New experiments (rough cost on one V100; priority)

| Experiment | Cost | Priority |
|---|---|---|
| Seed-42 retrain to epoch 100 (planned); then report every row at epoch 100 (the seed-42 single composite too, if only its epoch-94 best.ckpt survives) | about 3–5 days training + 1 eval | **Must** |
| **SAR ablation.** Cheapest: test-time zero/shuffle of SAR on the trained full model, overall and on never-observed pixels. Proper: retrain without SAR. | Probe: 1 eval job, about 1 h at 1 step. Retrain: 3–5 days | **Must** (probe at minimum) |
| **Regression control**: same network, t ≡ 1 | 3–5 days | **Must, or rename** |
| **Check the UnCRtainTS loader's split lists** (read code; no compute) | 30 min | **Must** |
| **Runtime / params / FLOPs** for all methods | minutes | **Must** |
| One re-evaluation pass saving predictions, adding NDVI MAE, per-band error, stretched LPIPS and LPIPS-VGG/DISTS, so future analyses run on CPU | about 1 h GPU at 1 step (shard for the 2 h limit) | **Should** |
| **Retrain UnCRtainTS** on 4 bands, official clean split, your sampler (and a variant given Δd) | small model; likely 1–2 days [unverified] | **Should**: resolves W3 and W8 at once |
| **Nearest-dates protocol** (`input_policy="nearest"` already exists) for ours and the baselines | about 1 h GPU (ours, 1 step) + about 4 h CPU per baseline | **Should**: the operationally meaningful protocol |
| Trivial baselines (least-cloudy, composite, mosaicking, nearest clear pixel) | CPU, about 1 h | **Should** |
| Attention-weight visualisation for 4–6 patches | under 1 h | **Should** (cheap and persuasive) |
| Frozen land-cover judge on the official models and UnCRtainTS | about 1–2 h eval | Nice |
| Ablate the log-clear bias, null token, 1 vs 3 scales (start with a test-time bias-removal probe) | probe under 1 h; retrains 3–5 days each | Nice |
| Target-date SAR on the official split, in the temporal model (config `sen12mscrts_tsar.yaml` + temporal) | 3–5 days | Nice |
| Second benchmark (AllClear or Sen2-MTC), 13 bands | weeks | Journal |

---

## 7. Rating

**Weak reject (borderline) for EarthVision 2027. Confidence 4/5.**

The controlled temporal-fusion finding and the protocol audit are solid and of real interest. As written, though, the paper:
- leads with a comparison to UnCRtainTS that does not survive tile-level testing (W1);
- implies baseline contamination that its own codebase contradicts (W2);
- hides an information asymmetry that explains much of the gap (W3);
- calls itself "SAR-guided" and "diffusion" without evidence for either (W4, W5);
- changes the checkpoint rule between seeds without saying so (W6).

**To raise it one level (to borderline / weak accept), all of the following, doable in about a week:**
1. Rewrite the abstract, introduction and conclusion so every claim matches tile-level statistics. Lead with the robust single-composite → temporal result and the audit, and drop the SOTA framing.
2. Verify the UnCRtainTS split, and remove or substantiate the leakage insinuation.
3. Add the same-season / different-season analysis, the observed / never-observed pixel analysis, the per-tile table, and a paragraph on the target-date information asymmetry.
4. Run the test-time SAR ablation probe, and either the regression control or a rename away from "diffusion".
5. Disclose and fix the checkpoint rule (the seed-42 retrain) and correct the ablation-ladder caption.

**To reach a clear accept**, additionally: retrain UnCRtainTS on 4 bands with your split and sampler (± Δd), report the nearest-dates protocol, and add NDVI / spectral fidelity plus runtime.
