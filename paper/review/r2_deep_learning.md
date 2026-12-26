# Review R2: deep-learning and generative-modelling perspective

**Paper:** "Attending Across Dates: Temporal Diffusion Bridges for SAR-Guided Cloud Removal in Satellite Time Series" (EarthVision 2027 draft)
**Reviewer profile:** builds diffusion, bridge and flow-matching restoration models for EO imagery; reviews for CVPR/ICCV/NeurIPS and EarthVision.
**What I checked:** all of `paper/sec/*.tex`, `paper/tables/*.tex`, `paper/numbers.json` and the compiled PDF. The model, data, loss, sampler, training and evaluation code. Every per-patch CSV under `results/`, including the runs the paper leaves out. I re-derived every number in the paper that I could; they all match `numbers.json`. LPIPS values were not critiqued, as asked. My scratch scripts are `a2_stats.py` through `a7_ci.py` in this folder.

---

## 0. The five findings that would most change a reviewer's decision

1. **The "diffusion bridge" is a one-step regressor, and the training objective is degenerate for t < 1.** The network receives both x_t = (1−α_t)x_0 + α_t x_1 and x_1 (`models/backbone/unet.py:535`, `models/bridge/diffusion_bridge.py:260,265`). No noise is added, so for any t < 1 the target can be read off as x_0 = (x_t − α_t x_1)/(1 − α_t).
   - With t ~ U[0.02, 1] and α_t = 1 − cos(πt/2), about 94% of training samples carry at least 10% of x_0 linearly in the input.
   - Only samples near t = 1 teach the real task. At inference, steps after the first can only recover the network's own first estimate.
   - Table 3 shows exactly this: 1 step = 3 steps, and more steps hurt.
   - The title, the "generator re-synthesises every pixel" story (`5_results.tex:82-85`) and "Later steps refine it" (`3_method.tex:51`) are therefore not supported.
   - The sharpness comes from the L1+LPIPS loss, not from a generative process.
2. **The headline comparison with UnCRtainTS hinges on the temporal gap between inputs and target and on one ROI.**
   - Under the protocol, all inputs are the first three acquisitions of 2018 (January–February: 9,067 + 2,081 input dates). The target is the clearest date of the year.
   - I joined the per-patch CSVs with the dates stored in `results/judge_ts_v1/judge_per_sample_nfe3.csv` (same deterministic test sampling; seasons match on all 3,716 patches). When the target is within 60 days of an input (2,380 patches, 64%), **UnCRtainTS beats the model by 0.91 dB [−2.46, +0.93]**. When it is ≥ 60 days away (1,336 patches), the model wins by **+3.11 dB [+1.33, +4.76]**.
   - UnCRtainTS is never told the target date; this model is (Δd_k, doy*).
   - A single ROI, `europa/ROIs1970/20`, has January inputs and April–May targets. There all three released baselines collapse (UnCRtainTS 18.3 dB, U-TAE 21.1 dB). That ROI alone contributes +0.67 dB of the overall +0.53 dB lead.
   - **Without it, the full-set difference is −0.15 dB. The clean-ROI lead falls from +1.25 to +0.47 dB [−1.17, +1.98], and the paste-back clean lead (the abstract's only significant claim) falls from +1.53 to +1.01 dB [−0.06, +2.15].**
3. **Checkpoint selection is mixed, and the unfavourable checkpoint is unreported.**
   - The paper says checkpoints are chosen by best validation PSNR (`4_setup.tex:49`). In fact every reported run is epoch 100 except seed-42 full (best-val, epoch 60).
   - Seed 1's best-val checkpoint of the full model is **epoch 10 and scores 27.94 dB on test** (`results/ts_temporal_a08_official_s1/`, commit 420198d). That is 0.88 dB below its epoch-100 checkpoint and 0.48 dB *below* UnCRtainTS.
   - Under a uniform best-val rule the full model averages 28.52 dB, a tie with UnCRtainTS's 28.42.
   - Validation PSNR clearly does not track test PSNR here. The seed-42 epoch-60 number was picked by that same unreliable rule.
4. **The baselines are evaluated off their training distribution and with less information.** Every confounder points the same way:
   - Released UnCRtainTS/U-TAE weights were trained under their own sampler (target possibly among inputs, and possibly on the three duplicated test ROIs). They are scored under a protocol they were not trained for.
   - They are not given the target date.
   - They are not trained with LPIPS.
   - They have about 230× fewer parameters (UnCRtainTS: 0.57 M parameters, 38.7 GFLOPs, its Table 2; this model: 129.4 M).
   - UnCRtainTS trains for 20 epochs with 0.5 M parameters, so retraining it under the new protocol on the clean split is cheap. Without that retrain the "controlled comparison" contribution is not controlled.
5. **Training/test mismatch explains the "nearly clear inputs" failure better than the perception–distortion story does.**
   - Training draws inputs only from dates with ≥ 10% cloud (`configs/sen12mscrts.yaml:29`). Test uses 0–100% (`:33`).
   - The loss weights pixels visible in some input by 0.2 versus 0.8 (`models/cloud_aware_loss.py:198-201`). So on fully visible patches the effective LPIPS:L1 ratio is 4× higher.
   - The model has therefore never been trained to copy clean evidence. It loses 2.8 dB on ≤ 10%-cover patches, and 4.6 dB on the clean ROI `america/ROIs1970/132`, whose inputs are only 2% cloudy.
   - Paste-back is a post-hoc patch for a problem the training recipe creates.

The paper's one robust finding is **temporal fusion versus the single-composite model of the same family**: +1.75 dB, ROI-level t-interval [+1.13, +2.37], better on 13/13 ROIs, leave-one-ROI-out range +1.62 to +1.87. It holds under either checkpoint rule (+1.04 [+0.65, +1.46] with seed-1 best-val checkpoints). The protocol audit is also valuable:
- byte-identical test ROIs in `train/`;
- the target can appear among the inputs, so a paste reproduces it exactly on 31.4% of patches. UnCRtainTS's own Table 1 lists "least cloudy" PSNR as "—", which corroborates this.

---

## 1. Problem and contribution

**What problem does the study actually solve?** Given three cloudy Sentinel-2 acquisitions of a location (4 × 10 m bands), their s2cloudless masks and their co-acquired Sentinel-1 VV/VH, predict the clear Sentinel-2 image on a different, known target date. Nothing from the target date is available, neither optical nor SAR.

Under the evaluation protocol this is two different tasks mixed together:
- **Temporal compositing / cloud filling.** The target is within about 2 months of the January–February inputs: 64% of test patches, almost all winter targets. In 46% of all test patches every pixel is clear in at least one input (composite never-clear fraction < 1%), so most of these cases involve no inpainting at all. The difficulty is choosing which date to trust and correcting radiometry for a ~2-week offset.
- **Temporal extrapolation / phenology prediction.** The target is 2–11 months away: 36% of patches, spring, summer and autumn targets. Here the inputs show the wrong season, and the answer has to come from priors keyed on the target date.

The paper frames everything as "cloud removal under heavy cloud". The data say the large wins are in the second regime, which is not what most readers mean by cloud removal.

**Actual technical contribution:**
- A DB-CR-style SAR–optical NAFNet U-Net (two 28-block towers at 512 channels, channel-attention SAR fusion, Vim bottleneck);
- trained as a noise-free interpolant from a cloud-aware composite;
- plus a lightweight (1.4 M-parameter) per-date encoder and per-pixel cross-attention over the three dates at three encoder scales;
- with a log-clear-fraction attention bias, a null token, and target-day-of-year conditioning;
- plus a date-gated paste-back at inference;
- plus an evaluation audit and an ROI-level bootstrap.

**Novelty relative to prior work:**
- **Per-pixel temporal attention over dates with date encodings** is established: L-TAE / U-TAE, UnCRtainTS, U-TILISE (Stucker et al., TGRS 2023, evaluated on SEN12MS-CR-TS; uncited), CTGAN and PMAA on Sen2_MTC (uncited).
- **UnCRtainTS:** I checked its paper (Sec. 3.1, Fig. 2). It computes L-TAE attention masks pixel-wise on 32×32 max-pooled features, then upsamples them bilinearly and applies them at full resolution. The real difference from this draft is "queries from the denoiser's own features, computed at 256/128/64 px" versus "masks computed at 32 px, then upsampled". That is narrower than `2_related.tex:15` suggests.
- **Bridge models with temporal fusion exist.** EMRDM (Liu et al., CVPR 2025) is a mean-reverting diffusion model, a bridge-type process from cloudy to clear, with a temporal-fusion self-attention for multi-temporal cloud removal on Sen2_MTC_New (I verified it does *not* use SEN12MS-CR-TS). DiffCR, cited here as conditioning "on the cloudy image" (`2_related.tex:20`), is evaluated on the multi-temporal Sen2_MTC with three dates. So "None of these bridge models fuses a time series" (`2_related.tex:22`) survives only through the "with per-date cloud masks" qualifier, and EMRDM must be cited.
- **Noise-free interpolation with x_0 prediction** is InDI (Delbracio & Milanfar, TMLR 2023) and Cold Diffusion (Bansal et al., NeurIPS 2023). Neither is cited. Both discuss exactly the degeneracy in finding 1.
- **The cloud-bias and null-token ideas** are small, sensible engineering. They are not ablated, so even their value is unknown.

**Title and framing:**
- "Temporal Diffusion Bridges" is inaccurate. The process has no noise and no stochasticity. It is insensitive to the number of function evaluations (NFE), and the paper itself concedes "the model can run as a one-pass network" (`5_results.tex:164`).
- "SAR-guided" is untested: there is no no-SAR ablation. The only related run (`results/ts_tsar`, target-date SAR, legacy split) adds +0.14 dB.
- The intro motivates the method as a generative model that avoids regression blur (`1_intro.tex:11-12`), but the method is itself an L1-trained regressor.
- An accurate title would be along the lines of "Cloud-Aware Temporal Attention for SAR–Optical Reconstruction of Sentinel-2 Time Series" — unless the t≡1 ablation (below) shows the bridge matters.

---

## 2. Strengths

1. **Protocol audit with real community value.**
   - Byte-identical copies of three official test ROIs in the released `train/` directory (`4_setup.tex:8`; `data/sen12mscrts_dataset.py` OFFICIAL_TEST_TILES).
   - In the UnCRtainTS fixed sampler the target can also be an input; I verified 31.4% exact reproduction (inf PSNR) in `results/paste_*/paste_test_uncrtaints.csv`.
   - Both deserve to be widely known.
2. **Baselines are re-run on identical samples, not copied.** The 13-band reproduction is reported (UnCRtainTS 27.49 dB on 13 bands under the paper's protocol versus a published 27.84), which builds trust in the baseline pipeline.
3. **Statistical hygiene above the EarthVision norm:** a paired bootstrap over ROIs instead of patches, per-ROI and per-patch win rates, and negative results stated plainly (doy not significant, steps do not help, paste-back n.s. on test).
4. **The temporal-fusion versus single-composite gain is clean and robust:** 13/13 ROIs, and it survives every sensitivity check I ran.
5. **Reproducibility infrastructure:** all numbers are scripted from per-patch CSVs (`scripts/paper_tables.py`), and git history ties each result to a checkpoint.
6. **Honest Limitations section:** band count, LPIPS in the loss, seeds, inference time.

---

## 3. Weaknesses

### Major (ordered by impact on the decision)

**M1. The "bridge" reduces to regression, and the objective wastes most of training** (`3_method.tex:33-51`; `diffusion_bridge.py:257-265`; `unet.py:535`).
- The argument is in finding 1; Table 3 (`tables/steps.tex`) is the empirical confirmation.
- The draft half-acknowledges it ("the first step at t = 1 is a direct regression", `3_method.tex:50`) but then claims "Later steps refine it" (`:51`), which Table 3 contradicts.
- **Does the evidence support the claim?** No. Nothing in the paper shows that the bridge formulation contributes anything over a regressor with the same architecture and loss.

**M2. The gain over UnCRtainTS is the target-date/temporal-gap effect, and it rests on one ROI** (`0_abstract.tex:10-12`, `1_intro.tex:33`, `5_results.tex:44-55`).

Numbers I computed, two-seed mean, our protocol:

| min input–target gap | n | UnCRtainTS | Ours | Ours − UnC | Single composite | Full (s42) | Attn, no doy (s42) | Concat (s42) |
|---|---|---|---|---|---|---|---|---|
| < 15 d | 1308 | 32.89 | 32.14 | −0.75 | 29.23 | 32.39 | 31.18 | 29.71 |
| 15–30 d | 804 | 30.31 | 29.12 | −1.19 | 28.18 | 29.29 | 28.91 | 27.10 |
| 30–60 d | 268 | 29.68 | 28.81 | −0.87 | 28.54 | 28.87 | 28.77 | 28.41 |
| 60–120 d | 279 | 23.76 | 27.43 | +3.67 | 26.33 | 27.16 | 27.91 | 28.18 |
| ≥ 120 d | 1057 | 22.37 | 25.34 | +2.96 | 23.82 | 25.44 | 26.02 | 26.39 |

- **PSNR on never-clear pixels** (`psnr_cloud`, 2,818 patches): +0.27 dB within 60 days, +2.54 dB beyond.
- **Per-ROI breakdown:** the model loses by more than 1 dB on 5/13 ROIs. Three of those are clean: `america/ROIs1970/132` (−4.6), `asiaEast/ROIs1970/139` (−1.6) and `europa/ROIs1868/142` (−1.1).
- **`europa/ROIs1970/20`** (inputs 7, 20 and 30 Jan; targets 27 Apr / 30 May): UnCRtainTS 18.28 dB (5th percentile 12.4 dB, SAM 24.5°), UnCRtainTS-L2 20.4, U-TAE 21.1, single composite 23.8, ours 26.2.
- **Sensitivity of the headline:** leave-one-ROI-out on the full set gives −0.15 to +0.93 dB. Using an ROI-level t-interval instead of the percentile bootstrap, the paste-back clean claim becomes +1.44 [−0.23, +3.10], so even the one significant result does not survive a standard small-cluster interval.
- **Does the evidence support "leads on clean ROIs"?** Only conditionally: on the paste-back variant, on the percentile bootstrap, and only with europa/20 included.
- **The season paragraph** (`5_results.tex:91-92`) attributes the winter deficit to "nearly clear inputs" (13.5% versus 9–10%). The real driver is that winter targets are the near-in-time ones: "same_season" n = 2,124 = winter n.

**M3. Mixed and partly undisclosed checkpoint selection** (`4_setup.tex:49-53`; `tables/main.tex`).

| Model | best-val checkpoint | epoch 100 | reported |
|---|---|---|---|
| Full, seed 42 | 29.10 (epoch 60) | lost | 29.10 |
| Full, seed 1 | **27.94 (epoch 10)** | 28.82 | 28.82 |
| Single composite, seed 1 | 27.72 (epoch 44) | 27.16 | 27.16 |

- The rule is defensible (use epoch 100 wherever it exists), but the text says best-val.
- Seed 1's best-val checkpoints were evaluated and not reported.
- The within-seed checkpoint spread (0.88 dB) is three times the "seed gap" of 0.28 dB quoted in `5_results.tex:123` and `6_conclusion.tex:6`.
- The two-seed CIs ignore seed and checkpoint variance entirely: `paper_tables.py:53-58` averages the seeds and then bootstraps only over ROIs.

**M4. The comparison with released baselines is not controlled** (`1_intro.tex:33`, `4_setup.tex:26-34`). Information and training asymmetries, all favouring the proposed model:
- the target date: Δd and doy* reach the model; UnCRtainTS gets only absolute input dates (`scripts/eval_uncrtaints.py:99-101`);
- the training sampler: theirs versus the new protocol;
- possible training on the test ROIs;
- the LPIPS loss;
- 230× the parameters.

The 13-band versus 4-band asymmetry runs the other way, but it is minor by comparison. The paper acknowledges the LPIPS asymmetry and the train-ROI possibility but not the other three. **"Controlled comparison" (`1_intro.tex:33`) overstates what was done.**

**M5. The perception–distortion explanation is wrong for this model** (`5_results.tex:82-85`, `0_abstract.tex:14`, `1_intro.tex:11-12`).
- The model is a deterministic regressor trained with weighted L1 + 0.1·LPIPS. It does not "commit to a plausible surface" by sampling.
- Its losses on clear inputs are explained by M6, and its wins on distant targets by M2.
- **Evidence:** the land-cover "judge" run in `results/judge_ts_v1` (legacy single-composite model) shows the reconstruction agreeing with the target's land cover less than the raw composite does over all pixels (0.547 versus 0.605 pixel accuracy). Hard-pasting the clear pixels raises it to 0.694. That is direct evidence the network degrades visible content, the opposite of "re-synthesis is harmless except for small colour shifts".

**M6. Recipe-induced failure on near-clear inputs** (`configs/sen12mscrts.yaml:29,33`; `models/cloud_aware_loss.py:198-201,259`; `4_setup.tex:16`).
- The mechanisms are in finding 5.
- They also explain why paste-back gains 4.08 dB on `america/ROIs1970/132` yet loses 1.97 dB on `europa/ROIs1970/20` and 0.52 dB in the largest cloud bin (50–70%, 1,345 patches: 28.56 → 28.04). The caption's "recovers most of that loss" (`5_results.tex:71`) and the text's "helps where it should" (`:174`) omit the bins where it hurts.

**M7. "SAR-guided" is asserted, not shown** (title, `0_abstract.tex:4`, `3_method.tex:60-62`).
- There is no ablation without SAR (`fusion_mode: none` exists, `configs/default.yaml:75`).
- With three optical dates, SAR from *other* dates can only supply structure. The target-date SAR run (`results/ts_tsar`, legacy split) adds +0.14 dB to the single-composite model.
- The single-date backbone is never validated against DB-CR on SEN12MS-CR. `results/v2` and `results/v3_lpips` exist but are not comparable as stored. "Our single-date model follows its design" (`2_related.tex:21`) is therefore an unverified fidelity claim.

**M8. Efficiency is missing** (`4_setup.tex:54` TODO, `6_conclusion.tex:11`). 129.4 M parameters versus 0.57 M for UnCRtainTS; FLOPs and latency are not reported. For a model that overall ties a 0.5 M-parameter baseline, a CVPR-workshop reviewer will treat this as mandatory.

### Minor

- **m1.** `5_results.tex:29`: "In the first three rows almost no input pixel is clear" — row 1 has a 22%-cloud input, i.e. 78% of that date is clear. The caption also does not state how the examples were selected.
- **m2.** `tables/main.tex` + `5_results.tex:18`: the given reason for "--" under the UnCRtainTS protocol for paste-back is wrong. The result exists (34.83 dB, `variant_means.csv`); it is meaningless because the paste copies the target on 31% of patches. Say that.
- **m3.** `1_intro.tex:24` says "reproduces the target exactly on 32%". Exact reproduction is 31.4%; 32% is the share above 45 dB. `4_setup.tex:22` says "at least 32%". Use one number with its definition.
- **m4.** `1_intro.tex:26` and `4_setup.tex:31-32`: the 28.98 dB 13-band re-score is under the **UnCRtainTS protocol**, not "our samples". Under the paper's protocol it is 27.49 dB, 0.35 dB *below* the published 27.84. "Our test samples are therefore easier" holds only for the re-implemented sampler; possible causes include cloud-coverage source and min/max-cover settings. State this precisely, or say "differs".
- **m5.** `5_results.tex:105-110`: "Each row changes one thing" is false. The stacked-channel run has `date_conditioning: true` (`configs/sen12mscrts_temporal_concat.yaml:12`), and its input also carries target-doy sin/cos (`models/backbone/temporal.py:66-69`). The next row, "per-pixel attention", is `temporal_nodoy` with `model.date_conditioning=false` (`scripts/slurm/02_train_ts.slurm:65`). Rows 3→4 therefore change the fusion *and* remove the time-embedding doy.
- **m6.** Fig. 3b shows LPIPS by region, where the model wins everywhere, while PSNR by region, where it loses in 3/5 regions, appears only in text. Show both, or show PSNR.
- **m7.** "Season" is month-based with Northern-hemisphere labels for all ROIs (`data/sen12mscrts_dataset.py:88-89,423`). Africa and Americas test ROIs may lie in the Southern Hemisphere (I could not verify the coordinates). Replace with temporal gap or target month.
- **m8.** Undisclosed training details:
  - EMA warmup (`configs/default.yaml:23`);
  - early stopping with patience 15 (`:20`), which never fired because `train/train_bridge.py:607` resets `best_epoch` on every resume. A single-session rerun would early-stop, a reproducibility trap.
- **m9.** `3_method.tex:82` writes W_ψ ψ(t). The code feeds the full conditioning vector (time + target-doy embedding; `unet.py:354,517,556`).
- **m10.** The "±" (half the difference of two seeds) is non-standard. Report both seed values or min/max.
- **m11.** Internal run names ("v1") appear in Table 2.
- **m12.** The abstract is a chain of 17 short sentences dense with numbers. It reads like a results log and leads with the most fragile claim.
- **m13.** `2_related.tex:12` says U-TAE "collapses the time axis at the lowest resolution". U-TAE computes attention there but applies upsampled masks at every resolution. Be precise; the distinction is the paper's novelty claim.
- **m14.** s2cloudless has no shadow detection, and the "least cloudy" target is not guaranteed clear. The share of test targets above the 0.1% threshold is not reported (`coverage_match` exists in the dataset metadata but is not saved to the CSVs).
- **m15.** `paper/README.md` says "8 pages including references". The CVPR/EarthVision limit is 8 pages *excluding* references, which leaves about 1 page of room for the missing analyses.

---

## 4. "Why is this included?"

1. **Why a diffusion-bridge formulation at all?** NFE does not matter, there is no noise, and the network sees x_1 alongside x_t, which makes x_0 recoverable for t < 1. *What would satisfy me:* a same-architecture, same-loss model trained only at t = 1 (pure regression), compared at matched compute. If the bridge wins, show why, e.g. a better-conditioned target near t = 1. If it ties, drop "diffusion bridge" from the title and method name.
2. **Why feed x_1 as conditioning *and* as the bridge endpoint *and* the full stack via the date encoder?** That is three routes for the same information. *Satisfying answer:* an ablation removing x_1 conditioning (InDI-style), or a statement that the bridge is kept only for compatibility with DB-CR.
3. **Why two 28-block NAFNet towers at 512 channels (~110 M of 129 M parameters) plus a Vim bottleneck at 32×32,** where global self-attention would be cheap? *Satisfying answer:* a capacity ablation (e.g. 4 bottleneck blocks) showing that the temporal gain does not come from capacity, or that capacity is needed to beat UnCRtainTS.
4. **Why α = 0.8 (clear pixels weighted 0.2)?** The git history shows a uniform loss was tried, scored −0.93 dB on test (higher on val), and was reverted on that basis (commit 15459da; comment at `configs/sen12mscrts.yaml:13-15`). *Satisfying answer:* state that α = 0.8 was the inherited default, report `ts_temporal_official` (α = 0.5: 28.94 versus 29.10 dB) as an ablation, and acknowledge that test results informed the revert.
5. **Why train only on inputs with ≥ 10% cloud while testing on 0–100%?** *Satisfying answer:* a run trained with `train_min_input_cov: 0`, or with input cover matched to test. I expect it to remove most of the ≤ 10% deficit and make paste-back unnecessary.
6. **Why LPIPS in the training loss, in BGR order, on three of four bands (NIR excluded)?** *Satisfying answer:* a λ = 0 run, plus a perceptual metric the model was not trained on (DISTS, or KID/FID on RGB crops).
7. **Why the null token and the fixed log-clear-fraction bias (floor 1e-4)?** There is no ablation and no attention statistics. *Satisfying answer:* average null-token weight as a function of the never-clear fraction M, and a run without the bias or with a learned scale.
8. **Why date-gated paste-back as a headline variant** (Table 1 bold, abstract)? Its test effect is +0.19 dB [−0.41, +0.95], it hurts in the largest bin and on europa/20, and it is the only reason a CI excludes zero. *Satisfying answer:* move it to an analysis subsection, or fix the training recipe (Q5) instead.
9. **Why stratify by mean input cloud cover** rather than by the never-clear fraction M (which is what the loss and the "heavy cloud" claims concern) or by the temporal gap (which drives the results)? *Satisfying answer:* both stratifications, computable now.
10. **Why keep the UnCRtainTS-protocol column if the protocol is flawed?** It is acceptable for comparability with published numbers. Keep it but say explicitly that it rewards copying, and do not bold anything in it.
11. **Why show LPIPS by region rather than PSNR by region?** See m6.

## 5. "Why is this not included?" (with essentiality)

| Missing item | Essential? | Notes |
|---|---|---|
| t ≡ 1 direct-regression ablation (same arch/loss/epochs) | **Must** | Decides whether the title is honest. |
| UnCRtainTS (and U-TAE) retrained under the paper's protocol on the clean split; ideally a variant given target-date offsets | **Must** | 0.5 M parameters and 20 epochs make it cheap. Without it the comparison is confounded (M4). |
| Temporal-gap stratification + europa/20 sensitivity + per-ROI table | **Must** | Computable now (§7b). |
| Consistent checkpoint rule; report all evaluated checkpoints | **Must** | Seed-42 retrain is pending; also report seed-1 best-val. |
| Params / FLOPs / latency for all methods (NFE 1) | **Must** | UnCRtainTS 0.57 M / 38.7 GFLOPs (their Table 2). |
| No-SAR ablation | **Must** for "SAR-guided" in the title; otherwise should | `fusion_mode: none`. |
| No-date-information ablation (attention without Δd/doy*) | **Should** (must if M2 is not addressed by the baseline retrain) | Separates fusion from knowing the target date. |
| Related work: U-TILISE, EMRDM, InDI, Cold Diffusion, DiffusionSat (date/metadata-conditioned EO diffusion), CTGAN/PMAA (Sen2_MTC), GOUB/IR-SDE, classical gap filling (harmonic/Whittaker) | **Must** (citations) | |
| Trivial baselines: composite x_1 as output, nearest-in-time clear pixel, per-pixel temporal median, per-ROI seasonal climatology | **Should** | CPU-only, but needs data access. |
| λ_LPIPS = 0 run, or an untrained-on perceptual metric | **Should** | |
| Frozen land-cover judge for the final models and the baselines (pipeline already exists: `train/evaluate_judge.py`) | **Should** | EarthVision reviewers value downstream utility. It also gives a metric not optimised by the loss. |
| Attention-weight maps / null-token usage | **Should** | A cheap figure that makes the method interpretable. |
| PSNR on never-clear pixels (`psnr_cloud`) | **Should** | Already in the CSVs. |
| Share of test targets that are not actually clear; masking target-cloudy pixels | **Should** | |
| Small-cluster-robust CIs (ROI-level t / Wilcoxon, or wild cluster bootstrap) alongside the percentile bootstrap | **Should** | Percentile bootstrap with 10–13 clusters under-covers. |
| Single-date sanity check on SEN12MS-CR versus DB-CR | Nice | Supports "follows its design". |
| Target-date SAR (`tsar_temporal`) on the official split | Nice | Realistic deployment input. The legacy result (+0.14 dB) is informative. |
| 13-band model; T > 3 | Nice | |

## 6. Method/code consistency

Verified as consistent:
- the composite;
- the bridge and sampler equations;
- α_t;
- t ~ U[0.02, 1];
- the denoiser widths and blocks, the SAR encoder and fusion, the Vim bottleneck and pixel-shuffle decoder;
- the date encoder (periods 2 years → 5.7 days);
- the attention equation (heads 1/2/4, bias floor, zero initialisations);
- the loss (W formula, σ = 3, λ = 0.1);
- the s2cloudless parameters, normalisation, optimiser, schedule, batch 2×4 in FP32 on V100 (AMP is disabled for compute capability < 8);
- the metrics (scikit-image SSIM is what the tables use; `paper_tables.py:35`).

The temporal-branch size of ~1.4 M agrees with my hand count; I could not run torch to check 129.4 M.

Inconsistencies:
1. **Checkpoint rule:** text says best-val (`4_setup.tex:49`); reported runs are epoch 100 except one, and seed-1 best-val checkpoints are omitted (M3).
2. **Ablation ladder:** the concat row has time-embedding doy, the attention row does not (`configs/sen12mscrts_temporal_concat.yaml:12` versus `scripts/slurm/02_train_ts.slurm:65`); the caption at `5_results.tex:105-110` is wrong (m5).
3. **"Later steps refine it"** (`3_method.tex:51`) versus Table 3 and the identifiability argument (M1).
4. **Null-token conditioning:** W_ψ ψ(t) in the paper versus the full conditioning embedding in code (`unet.py:354,517,556`) (m9).
5. **Undisclosed:** EMA warmup and early stopping, with the resume reset (`configs/default.yaml:20,23`; `train/train_bridge.py:607`) (m8).
6. **Training/test input-cover mismatch:** stated in the paper (`4_setup.tex:16,18`) but never connected to the results (M6).
7. **Season labels** ignore hemisphere (`data/sen12mscrts_dataset.py:88-89`) (m7).
8. **13-band re-score** is attributed to "our samples" but is under the UnCRtainTS protocol (m4).
9. **Code comments only:** the docstring at `models/backbone/temporal.py:12` says cloudy pixels are "excluded" (they are down-weighted); `models/backbone/sfblock.py:26` attributes DB-CR to Ebel et al. (2022). Fix these before releasing code.

## 7. Concrete changes

### (a) Text and structure edits, doable now

- **Title.** Unless the t ≡ 1 ablation favours the bridge: *"Attending Across Dates: Cloud-Aware Temporal Attention for SAR–Optical Reconstruction of Sentinel-2 Time Series"*. If SAR is not ablated, drop "SAR-guided" too.
- **Abstract.** Lead with the robust result and the audit, and scope the UnCRtainTS claim. Proposed wording:
  > *"…We add a per-date encoder and cloud-aware per-pixel attention over input dates to a SAR–optical restoration network. On SEN12MS-CR-TS, keeping the target out of the inputs, temporal fusion improves the same network fed a single composite by +1.76 dB PSNR (95% CI [+1.22, +2.29]) and on all 13 test regions. Against released UnCRtainTS weights re-run on identical samples, PSNR is tied overall. Our model is better when the target lies months from the inputs, which UnCRtainTS does not know, and worse when it lies within two months. We also report two benchmark issues: three test regions are duplicated in the released training data, and the standard sampler can include the target among the inputs. We find that the network's deterministic bridge reduces to a single forward pass."*
  Drop the paste-back CI from the abstract.
- **Intro, lines 11-12.** Replace "Generative models avoid this" with a statement that does not set up a contrast the method cannot deliver. For example: *"Perceptual losses and generative models trade a little distortion for sharper output; we use the former."*
- **Method, line 51.** Replace "Later steps refine it." with:
  > *"Because x_1 is given to the network and no noise is added, x_0 is recoverable from (x_t, x_1) for any t < 1, so subsequent steps can at most re-estimate x̂_0; we confirm empirically that one step suffices (Sec. 5.4)."*
- **Results 5.2.**
  - Replace the perception–distortion paragraph (`:82-85`) and the season paragraph (`:91-92`) with the temporal-gap table from M2 and one paragraph. Suggested core sentence:
    > *"The model wins where the target is more than 60 days from every input (+3.1 dB), where UnCRtainTS, which is not given the target date, predicts the inputs' season; within 60 days UnCRtainTS is 0.9 dB ahead."*
  - Name europa/ROIs1970/20 and give the leave-one-ROI-out range.
- **Setup, lines 49-53.** State the actual rule. Report seed-1 best-val (27.94 dB) in a footnote or the supplement, or switch everything to epoch 100 once seed 42 is retrained.
- **Fixes to items flagged above:**
  - Fig. 2 caption: "In rows 2–3 no input pixel… row 1 has one 22%-cloud input" (m1); add how the examples were selected.
  - Table 1 caption: give the real reason for "--" (m2).
  - Table 2 caption and ladder description (m5).
  - Fig. 3 caption: say where paste-back hurts (M6).
  - 31.4% versus 32% (m3).
  - 13-band re-score protocol (m4).
  - U-TAE/UnCRtainTS descriptions (m13; 1-2 above).
- **Related work.** Add U-TILISE, EMRDM, InDI/Cold Diffusion and DiffusionSat. Rewrite `2_related.tex:22` to "To our knowledge no bridge-type model applies per-date cloud-mask-aware attention…".
- **Limitations.** Add:
  - the protocol mixes cloud filling with seasonal extrapolation (inputs are always January–February);
  - training never sees inputs below 10% cloud;
  - the bridge is equivalent to a one-step regressor;
  - 230× the parameters of UnCRtainTS.
- **Structure for EarthVision.** Typical layout is Intro → Related → Data & Protocol → Method → Experiments → Discussion → Limitations. Move the protocol audit into its own short "Benchmark and protocol" section before the method, because it is a standalone contribution. Use the freed ~1 page for the gap table, a per-ROI table, and an efficiency table.

### (b) Analyses computable now from the per-patch CSVs (no GPU)

1. **Temporal-gap stratification**, joining dates from `results/judge_ts_v1/judge_per_sample_nfe3.csv` (target_date, input_dates, composite_coverage); the table is in M2.
2. **Never-clear-fraction (M) stratification** from the same file's `composite_coverage`.
   - M < 1% (1,705 patches): UnCRtainTS +0.74 dB ahead.
   - M ≥ 90% (544): ours +2.62.
   - M 1–10% (680): ours +2.68, driven by europa/20.
3. **Per-ROI table**, leave-one-ROI-out, and ROI-level t / Wilcoxon intervals (§3 M2 numbers). scipy is not installed locally; the t-quantiles are hard-coded in `a7_ci.py`.
4. **Leakage quantified with the authors' own legacy runs.** Training on the legacy split (which includes the 3 duplicated ROIs and the 5 val ROIs) raises PSNR on the duplicated ROIs by +1.89 dB (single composite) / +0.96 dB (temporal, α = 0.5), versus +0.69 / +0.44 on clean ROIs (`ts_v1` vs `ts_v1_official`, `ts_temporal` vs `ts_temporal_official`). Also UnCRtainTS − U-TAE is +3.00 dB on duplicated ROIs versus +0.50 on clean ones. This turns "we cannot verify" (`5_results.tex:54`) into supporting evidence. Caveat: the legacy split also changes the validation tiles.
5. **PSNR on never-clear pixels:** +1.28 dB overall, +1.49 dB on clean ROIs, +0.27 dB within 60 days.
6. **Report all checkpoints** (M3 table) and the α = 0.5 temporal run (28.94 dB).
7. **Paste-back per bin and per ROI** (+4.08 dB on america/132, −1.97 on europa/20, −0.52 in the 50–70% bin).
8. **Stacked versus attention by gap:** attention's advantage is entirely in the near-in-time regime (+1.5 dB below 15 days, no-doy versus concat). Concat is better beyond 60 days. This is a nice mechanistic result: attention selects clear evidence; it does not help extrapolation.

### (c) New experiments (V100-days; eval jobs ≤ 2 h each)

| # | Experiment | Cost | Priority |
|---|---|---|---|
| 1 | Seed-42 retrain to epoch 100 (pending); evaluate final checkpoints only | ~4–5 days | **Must** |
| 2 | t ≡ 1 regression ablation (set t_low = t_high = 1, NFE 1), same arch/loss | ~4–5 days (one seed; could share the job queue with #1) | **Must** |
| 3 | Retrain UnCRtainTS (diagonal NLL) under the paper's protocol on the clean split; optional variant with target-date offset in the L-TAE positional encoding | < 1 day each (0.5 M params, 20 epochs) | **Must** |
| 4 | Efficiency: params/FLOPs (fvcore is already stubbed in `eval_uncrtaints.py`) and latency at NFE 1/3 | < 1 h | **Must** |
| 5 | No-SAR ablation (`model.fusion_mode=none`) of the full model | ~4–5 days | **Must** if "SAR-guided" stays in the title |
| 6 | Train with `train_min_input_cov: 0` (and/or α = 0.5) | ~4–5 days | **Should**; likely fixes the ≤ 10% failure and removes the need for paste-back |
| 7 | No-date-info ablation (drop Δd/doy from the date encoder and time embedding) | ~4–5 days | **Should** |
| 8 | λ_LPIPS = 0 run, or DISTS/KID evaluation of the existing outputs | 4–5 days / < 2 h | **Should** (the evaluation-only option is cheap) |
| 9 | Frozen land-cover judge on the final models plus UnCRtainTS outputs | 2 × 2-h eval jobs | **Should** |
| 10 | Attention and null-token weight maps for the Fig. 2 tiles | < 1 h | **Should** |
| 11 | Trivial baselines (composite, nearest clear pixel, temporal median, climatology) | CPU job | **Should** |
| 12 | Capacity ablation (bottleneck 28 → 4 blocks) | ~3 days | Nice |
| 13 | `tsar_temporal` (target-date SAR) on the official split | ~4–5 days | Nice |

If compute allows only three runs: #1, #2 and #3 (with #4 free alongside).

---

## 8. Rating

**Weak reject** for EarthVision 2027. Confidence 4/5.

The engineering, scripting and statistical care are above the workshop norm, and the protocol audit alone is worth publishing. But as written:
- the method's name and central narrative ("temporal diffusion bridge", "generator versus regressor") are contradicted by the paper's own Table 3 and by the code;
- the comparison with the main baseline is confounded by target-date information, training-protocol mismatch, LPIPS training and a 230× capacity difference;
- the only significant headline against UnCRtainTS depends on a post-hoc variant, a subset, the choice of interval method, and one ROI where every baseline collapses;
- checkpoint selection is inconsistent with the text.

**What raises it one level, to borderline.** All three can be done with text edits, existing CSVs, and the already-pending seed-42 retrain:
1. Reframe honestly. Drop "diffusion bridge" and "generator" claims (or add the t ≡ 1 ablation if you want to keep them), and drop "SAR-guided" unless it is ablated.
2. Put the temporal-gap and europa/20 analyses in the main text, and scope the abstract to the robust fusion-versus-composite gain and the audit.
3. Apply one checkpoint rule, and report every checkpoint that was evaluated.

**What raises it a further level, to weak accept:**
- UnCRtainTS retrained under the same protocol and clean split, so the comparison is genuinely controlled. Ideally also a variant given the target date.
- An efficiency table.
- Either the no-SAR ablation or a title without "SAR-guided".

If a retrained UnCRtainTS still trails by about 1 dB on near-in-time targets, the paper becomes a solid EarthVision contribution: "cloud-aware temporal attention helps when the target is near the inputs; target-date knowledge dominates when it is far; and here is a cleaner protocol."

---
*Not verified by me:*
- the ROI coordinates (hemisphere for the season labels);
- the exact sampler and coverage files behind UnCRtainTS's published 27.84 dB;
- DB-CR's exact noise schedule;
- the 129.4 M parameter count (no torch locally);
- whether the network actually learns the t < 1 shortcut internally. This is inferred from the maths plus Table 3. A direct test is to evaluate f(x_t, t, x_1) on training-distribution x_t at t = 0.5 and check that it returns x_0 almost exactly.
