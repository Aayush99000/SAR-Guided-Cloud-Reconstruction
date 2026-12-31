# Meta-review, round 8

## Setup

Three fresh reviewers read the draft at commit 44a160b, the round-7 text plus the other-processor sentence in Sec. 3 (iv). They read it independently, from a review build with the TODO notes hidden:
- **Senior scientist** (`round8_senior_reviewer.md`): remote sensing and deep learning. It questioned every choice, recomputed more than 70 numbers, and checked the audit claims against the UnCRtainTS and SEN12MS-CR-TS code.
- **Objective mistakes** (`round8_mistakes.md`): a proceedings-chair and copy-edit pass. It traced about 530 values to `numbers.json` and the CSVs, and re-ran `paper_tables.py` on an isolated copy.
- **Style and venue format** (`round8_style_format.md`): measured the prose against five EarthVision papers and U-TILISE, and checked the CVPR kit.

Each reviewer formed its view before reading the round-7 reports.

## Verdicts

| Reviewer | Verdict |
|---|---|
| Senior | 3/5 (weak accept, borderline). It would be 4/5 after M1–M5 and S1–S4. Confidence 4. Novelty 3, soundness 3, clarity 3, significance 3. No number errors. |
| Mistakes | 0 errors, 2 inconsistencies, 10 nits. Both inconsistencies came from round-7 edits. The new Sec. 3 (iv) sentence is correct. All 143 interval/p pairs agree. |
| Style | Moderate risk, at the low end. Main tells: ", so" clauses (3.5 per 1,000 words, against 0–0.2 in the references), too few colons, uniform sentence length, a long abstract (224 words, against 125–183). Format: table captions must go above the tables (CVPR kit). |

## Evidence checked or produced for this round

1. **The tie-break changes the task mix.** I re-ran the senior reviewer's `othernode.py` and `tiebreak.py` (in `scratchpad/r8/senior/`).
   - On the second processor's targets:
     - 71.6% lie more than 60 days from every input, against 34.3% on the frozen targets;
     - the median gap is 145 days, against 15;
     - the target is an input on 21.7% of patches, against 32.2%.
   - Frozen targets fall mostly in January and February; the second set's fall mostly in June to September.
   - The far-target lead over UnCRtainTS replicates there: +3.12 dB [1.67, 4.58], p = 0.001, 11 of 12 ROIs, n = 2,660. On the frozen set it is +3.19 dB.
   - These values are now in `numbers.json` under `protocol.full_ours_other_targets` (`far_frac`, `target_in_inputs`, `diff_unc_far`, `p_unc_far`, `rois_far`, and the near-target values).
2. **NumPy pin.** The UnCRtainTS `requirements.txt` on the cluster pins `numpy~=1.18.5`, and its `environment.yaml` leaves NumPy unpinned. Version 1.18 has no processor-dispatched argsort: AVX-512 kernels arrived in NumPy 1.25, and AVX2 kernels via x86-simd-sort in 2.0.
3. **Precomputed statistics.** `util/pre_compute_data_samples.py` exports only coverage and paths. The branch that would save indices is unreachable, because it sits inside `if sample_type == 'generic'`. `data/dataLoader.py:311` then runs `np.argsort(coverage)` again on the imported coverage.
4. **Reference loader** (fetched from `PatrickTUM/SEN12MS-CR-TS`, `data/dataLoader.py`):
   - same defaults `min_cov=0.0, max_cov=1.0`;
   - same `coverage_idx = np.argsort(coverage)`, commented "(earliest, in case of draw)";
   - same first-n input rule, with no exclusion of the target.
   - Its Dockerfile uses `pytorch/pytorch:latest` and does not pin NumPy.
5. **U-TILISE critique** (Stucker et al. 2023, TGRS): it calls single-frame scoring on the least cloudy image "too optimistic", and trims sequences so that adjacent valid frames are at most four weeks apart.
6. **β = 0.8 was chosen with test data.**
   - Commit 15459da, and the comment in `configs/sen12mscrts.yaml:13–16`, record it: the uniform loss scored 0.93 dB below the composite network on the test set, so α (β in the paper) went back to 0.8.
7. **Threshold sweep** (`numbers.json` key `gap_split_sweep`): far-target gain over UnCRtainTS for thresholds 30/45/60/90/120 d.
   - Gain: +2.56/+2.71/+3.19/+2.97/+2.70 dB.
   - p: 0.010/0.006/0.016/0.016/0.015.
8. **Original sampling, temporal − UnCRtainTS:** −0.34 dB [−2.52, 1.78], p = 0.74 (new key `p_full_unc_psnr_uprot`).

## Decisions: senior reviewer

| Item | Decision |
|---|---|
| M1 NumPy version | **Done.** Sec. 3 (iv) gives three facts. First, recent NumPy versions choose sort kernels by processor. Second, the UnCRtainTS code pins 1.18, but the benchmark's Docker image does not pin it. Third, the precomputed statistics store cover, not dates, so the tie is broken again at every load. The abstract says ties are broken "differently by different NumPy versions and processors". |
| M2 task mix | **Done.** Sec. 3 (iv) reports 72% far targets and a 22% target-in-input rate on the second set, and the far-target lead of 3.2 and 3.1 dB (second set: p = 0.001, 11/12 ROIs). Table 1 row (iv) moves to "changes what is measured" and shows the 72%. The caption says "our frozen targets", and Sec. 3 (ii) says "a third of our frozen targets". Sec. 6.2 says the far margin holds on the second target set. The abstract gives 34% and 72% and "also on another processor's targets". |
| M3 U-TILISE | **Done.** One sentence in Sec. 2 (Benchmark audits) precedes our findings. |
| M4 β disclosure | **Done.** Sec. 5: "Both networks use β=0.8, restored after a uniform loss (β=0.5) scored lower on the test set in an early composite-network run." |
| M5 attribution | **Done.** Sec. 3: "the reference loader of SEN12MS-CR-TS and its UnCRtainTS version (`fixed_sampler`, …) take …". The training sampler is attributed to UnCRtainTS. |
| S1 reproducible target sets | **Partly.** The Conclusion now recommends breaking ties with a stable sort, and the footnote says `kind="stable"` selects the earliest tied date. Scoring the stable-sort set and a NumPy-1.18 set is **deferred to the author**: it needs CPU manifests and about six inference jobs. |
| S2 (vi) | **Done, narrower.** Table 1's label "Published scores not reproduced" becomes "Published scores between our re-runs". Sec. 3 (vi) notes that the published table omits the least-cloudy PSNR, which is infinite when the target is an input. The RMSE comparison (0.079 vs our 0.082/0.100) was **not used**: their RMSE is over 13 bands and ours over 4, so the numbers are not comparable. |
| S3 abstract | **Done.** It says "1.0 dB with best-validation checkpoints and 1.8 dB with a rule partly chosen on test data". It adds the replication and "On fully observed patches it tends to be worse". It puts the comparison before the ablation. The masked-mean result is folded into the ablation sentence ("weights the clear dates almost equally"). |
| S4 second question | **Partly.** The Conclusion adds "a clear-fraction weighting of the dates does almost as well as the learned attention". Contribution 3 now reads "…and analyse which parts matter". Stacking for distant targets was not added to the Conclusion (no space). |
| S5 training sampler | **Done.** Sec. 6.2 (Snow) names our random training inputs, which pair snowy dates with snow-free targets, against adjacent dates. Sec. 6.2 (Temporal gap) lists the training samplers among the possible causes. |
| S6 framing / title | Framing is covered by S3 and S4. **The title stays the author's call** (C1 in round 7). |
| S7 duplicates | **Done.** "Our earlier runs, which read every tile and differ in validation ROIs and training details, … so the copies add 0.5 to 1.2 dB." |
| S8 inference time | **Deferred to the author.** It needs an inference job. The TODO in Sec. 5 and the Sec. 7 limitation remain. |
| S9 threshold | **Done.** One clause in Sec. 6.2: "2.6 to 3.2 dB for thresholds from 30 to 120 days, all p ≤ 0.016". |
| C6 frozen CPU | **Done.** The footnote says the frozen targets come from the E5-2680 v4. |
| C9 "clear input close in time" | **Done.** The Conclusion says "worse on observed pixels of near targets". |
| C1–C5, C7, C8, C10, C11 | Not done, for lack of space. C8: "resample" is defensible for a sign-flip test. |
| Cuts | X1: Bridge and Sampling merged into one paragraph, with the sampler kept inline. X3, X4 and X5 done. X2 not needed. |

## Decisions: mistakes

| Item | Decision |
|---|---|
| I1 "every NAFBlock" | **Fixed:** "every U-Net NAFBlock". |
| I2 stale cross-reference | **Fixed:** `\cref{sec:protocol}`. |
| N1 Table 2 caption | **Fixed:** "PSNR tests in Tab. 3". |
| N2 "Excluding them" | **Fixed:** "Excluding these 76". |
| N3 s2cloudless bands | **Fixed:** "s2cloudless masks computed from ten bands". |
| N4 1.0–1.8 dB range | Covered by S3. The abstract and Sec. 6.1 now state the rule for each end. |
| N5 "14th percentile" | Kept. The value is 13.5%, and 14th is a rounding choice. |
| N6 stacked model's day of year | **Fixed:** "which also receives the target day of year as input channels". |
| N7, N8 underfull lines and widows | Re-checked after the edits. No overfull boxes. The remaining short last lines are listed under Layout. |
| N9 Fig. 4 caption | **Fixed:** "two-seed means for our networks". |
| N10 `\paperID`/`\author` | Left (template). |
| Warning about `patches_changed` | Noted. The key counts numerical noise and is not printed. |

## Decisions: style

- **Applied as written (23):** c1, c2, c3, d1, d2, e1, f1, h1, k1, m2, o1, q1, q2, s1, t1, u1, v1 ("Ablation and probes"), y6, y8, y10, y11, z1, h6 ("Effect of the dates").
- **Merged by hand into round-8 text:**
  - a1 (abstract);
  - b1 (with the training samplers);
  - g1/g2 (bridge paragraph, without ", so");
  - i1 (seeds and checkpoints, with M4);
  - l1 (snow, with S5);
  - n1 ("four change what is measured and two hinder reproduction");
  - w1 (Fig. 4 caption);
  - fn1 (footnote, with C6).
- **x1, table captions above tables:** done for all five tables, as the CVPR kit requires ("Table captions should be above tables"). Rendering checked.
- **Skipped:**
  - j1, because it adds a ", so";
  - k2, which another rewrite superseded (the reviewer's note);
  - opt1, because it costs a line;
  - r1, a semicolon join ("these 76" was done separately);
  - m1 and p1, whose sentences were rewritten.

**Style statistics.** Measured on the float-free camera-ready build with `sentmarks.py`, comparing the round-7 final text with the text after round 8.

| Measure | After round 7 | After round 8 | References |
|---|---|---|---|
| Contrast/concession, % of sentences | 14.1 | 15.5 | 5.9–11.6 |
| Negation, % | 18.8 | 18.9 | 2.8–13.7 |
| every/each/all/any, % | 20.7 | 22.3 | 2.6–13.5 |
| ≥2 marker types, % | 9.4 | 9.2 | 1.6–7.6 |
| ", so" per 1,000 words | 3.5 | 1.9 | 0–0.2 |
| Colons per 1,000 words | 2.4 | 3.5 | 4.9–9.8 |

The ", so" and colon rates moved as the style reviewer intended. The contrast and quantifier rates rose slightly because the new audit content needs "but", "while" and "on both". For example: "the UnCRtainTS code pins NumPy 1.18 …, but the benchmark's Docker image does not".

## Layout

The round-8 additions first pushed the main text a full column onto page 9. Two things moved Table 4 to page 7 and Table 5 to page 8: the extra text, and Table 4 being defined after the Examples paragraph.

Fixes:
- Table 4 is now defined next to Table 3 at the top of `sec/6_results.tex`, so both go to page 6.
- The cuts X1, X3, X4 and X5 were applied.
- Short last lines were trimmed in the intro, Sec. 3 (v) and (vi), Sec. 5 and Sec. 6.1.
- Two sentences were shortened in the limitations, and "Targets may also contain residual cloud or shadow" was dropped (Sec. 3 states it).

Result:
- The main text ends at p.8 l.545, and References start at l.546, so about 2 lines are spare.
- There are no overfull boxes.
- Two one-word last lines remain on page 6 ("composite.", "target.").

## Open items for the author

1. GPU or inference runs. Training runs:
   - UnCRtainTS retrained on 4 bands;
   - seed-42 retrain to epoch 100;
   - the t ≡ 1 control;
   - a third seed.

   Inference only (new this round):
   - S1: score the stable-sort and NumPy-1.18 target sets;
   - S8: inference time and FLOPs.
2. Title (C1 in round 7). The senior reviewer suggests "…Cloud-Aware Temporal Fusion…".
3. Untraceable numbers: "about nine days" per 100 epochs, and the seed-1 best-validation epochs 10 and 44.
4. Before submission:
   - turn off the TODO notes;
   - decide on code release;
   - add the paper ID if EarthVision wants it.
