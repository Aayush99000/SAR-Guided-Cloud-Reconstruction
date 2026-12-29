# Meta-review, round 7

## Setup

Three fresh reviewers read the round-6 draft (commit d6b3c91) independently:
- **Senior scientist** (`round7_senior_reviewer.md`): remote sensing and deep learning, questions every choice.
- **Style and venue format** (`round7_style_format.md`): measures the prose against five EarthVision papers and U-TILISE, and checks the CVPR template.
- **Objective mistakes** (`round7_mistakes.md`): proceedings chair and copy editor; traces numbers to `numbers.json` and the CSVs.

## Verdicts

| Reviewer | Verdict |
|---|---|
| Senior | 3/5 (weak accept), 4/5 after M1 and M2. Confidence 4. Novelty 3, soundness 3, clarity 4, significance 4. |
| Mistakes | 0 errors, 2 inconsistencies, 14 nits. Every traced number matched. |
| Style | Low to moderate risk of reading as machine-written. Remaining tells: concession in 21.6% of sentences (references 6–12%), negation 23.1% (3–14%), every/each/all/any 27.4% (3–13.5%). |

## New evidence produced for this round

1. **UnCRtainTS code** (`external/UnCRtainTS/data/dataLoader.py` on the cluster; the copy has no `.git`, so no commit hash).
   - `fixed_sampler`, used at test time:
     - takes the least cloudy date as target (`np.argsort(coverage)[0]`, commented "earliest");
     - takes the first T dates whose cover lies in `[min_cov, max_cov]`;
     - defaults are `[0, 1]`, so the target can be an input.
   - `random_sampler`, the training default (`--vary_samples` is `store_false`):
     - takes the T dates adjacent to a clear target;
     - excludes the target.
   - So the draft's statement that UnCRtainTS was *trained* with target leakage was wrong. It was trained on adjacent dates, which is a second train/test mismatch, now in Sec. 3 (ii) and Sec. 6.2.
   - Also confirmed:
     - temporal attention runs on a 32×32 max-pooled map;
     - SAR is clipped to [−25, 0] dB in both code bases.
2. **Processors behind the tie-break (iv)**:
   - frozen manifest: Intel Xeon E5-2680 v4 (AVX2);
   - other manifest: E5-2680 v2 (no AVX2);
   - both run NumPy 2.4.3.
3. **Intervals now agree with the test.**
   - `paired_ci` in `scripts/paper_tables.py` replaces the ROI-bootstrap percentile interval. The new interval holds every shift that the exact ROI sign-flip test does not reject at 0.05 (Ernst 2004), so an interval excludes 0 exactly when p < 0.05.
   - Intervals are wider, and two Table 3 rows no longer exclude zero: fully observed (p = 0.15) and > 90% never observed (p = 0.13). Neither was called significant in the text.
   - The one Sec. 6.2 sentence that called UnCRtainTS "better" on fully observed patches now gives the size and p.
4. **Snow flag, visual audit** (`results/protocol/snow_audit/`, `scripts/snow_audit.py`, seed 0, B11-B8-B4 false colour).
   - 36 random flagged inputs: 26 snow on land, 6 ice on water, 2 surf (Africa 2017/32, January, 33.6°S), 1 unmasked cloud, 1 unclear.
   - 24 random snowy targets: 16 frozen ponds or lakes near Tianjin (East Asia 1868/119, 39.3°N 117.2°E), 7 snow on land, 1 unclear.
   - 32 of the 46 snowy targets come from that one ROI.
   - The text now says "snow or ice (hereafter snow)" and cites Hall et al. 1995 for the NDSI.
5. **Mask audit counts recorded**: `results/protocol/mask_audit/visual_count.csv`, 59 of 64 fully masked dates hide the ground.
6. **S1 band order**: band 1 averages −9.8 dB and band 2 −17.4 dB in a test tile, i.e. VV then VH.
7. **New `numbers.json` keys**:
   - seed-1 best-validation gain: +0.22 dB, p = 0.55, 8 of 13 ROIs;
   - two-seed best-validation ROI count: 12;
   - attention vs stacking, near and far: p = 0.001 / 0.077;
   - the epoch-100 repeats: p = 0.008 / 0.03.

## Decisions: senior reviewer

| Item | Decision |
|---|---|
| M1 checkpoint qualifier | **Done.** Abstract: "1.0 to 1.8 dB, depending on how checkpoints are selected". Sec. 6.1 gives 1.04 dB (12/13 ROIs) with best-validation checkpoints and 0.22 dB (p = 0.55) for seed 1 alone. The conclusion drops "every test ROI". |
| M2 exact attribution | **Done.** Sec. 3 names `fixed_sampler`, its default cover range and the training sampler. Table 1 (vi) and Sec. 3 give 28.98 / 27.49 against 27.84 dB (U-TAE 27.54 / 26.72 against 27.05). Sec. 3 (iv) names the processors and NumPy version. Sec. 5's training claim is corrected. |
| S1 retrain UnCRtainTS on 4 bands | **Deferred to the author** (GPU, 2–6 V100-days). TODO kept in Sec. 7. |
| S2 bridge | **Partly.** Sec. 4.2 states that x0 is algebraically recoverable for every t < 1, so only draws near t = 1 train the test task (by our count, 3.2% of draws leave less than 5% of x0 in x_t; this number is not in the paper), and calls the bridge a noise-free variant of DB-CR's. The paragraph was shortened, not replaced. |
| S3 validation mismatch into the audit | **Done.** Sec. 3 (ii): 69% vs 24% of composite pixels within 30 days. |
| S4 intervals and median | **Done.** Intervals by test inversion. The median ROI difference (−0.16 dB) is in Sec. 6.1. |
| S5 snow flag | **Done** (see evidence 4). |
| S6 other-node targets | **Done.** Job 13083299 (seed 42) finished; job 13083300 (seed 1) was killed externally (SIGKILL at batch 237/465, 7.3 GB of 64 GB used) and rerun as 13104466, which finished. On the targets chosen by the E5-2680 v2, the temporal network (two-seed mean) scores 29.46 dB against 28.96 dB on the frozen targets, while UnCRtainTS drops from 28.42 to 27.89 dB. The lead grows from 0.53 dB (6 of 13 ROIs, p = 0.61) to 1.57 dB [−0.60, 3.69] (9 of 13, p = 0.15). One sentence added to Sec. 3 (iv), replacing "This 0.53 dB shift equals…". Stored in `numbers.json` under `protocol.full_ours_other_targets`. |
| S7 hedges | **Done.** "One-seed ablation"; "tends to be worse where a clear input is close in time". |
| S8 OOD probes | **Done.** One sentence for both, and the caveat is reworded ("the probes show reliance, not necessity"). |
| S9 target-date SAR | **Done** (Limitations). |
| C1 title | **Author's decision.** Current: "What Does SEN12MS-CR-TS Measure? A Protocol Audit and Cloud-Aware Temporal Attention for SAR–Optical Cloud Removal". |
| C2 no-snow lines in Fig. 4 | Not done (figure change; the text already gives the no-snow results). |
| C3 duplicates | Partly. Sec. 6.2 says three of the four trailing ROIs are the duplicates, on which no compared model was trained. |
| C4 copy upper bound with nearest dates | Not done (CPU, +1 line; no space). |
| C5 training patches, inference time | Inference time is in the Sec. 5 TODO. |
| C6 ∞ in Table 2 | Done. |
| C7 100 to 225 | Done. |
| C8 seed spread in Table 5 | Not done; Table 2's caption gives the spread. |
| C9 snow mechanism | Done. |
| C10 VH saturation | Not done (no space). |
| C11 per-pixel clear-gap stratifier | Not done (CPU analysis; would replace Fig. 4's x-axis). |
| C12 climate coverage | Not done. |
| C13 Fig. 2 spacing | Not done. The formula labels are now `\footnotesize` (see B13). |

## Decisions: mistakes reviewer

| Item | Decision |
|---|---|
| B1 "outperform on average" | Done: "in overall PSNR". |
| B2 "Both released models" | Done: "All three released models score worst on Europe 1970/20" (verified 18.28 / 20.39 / 21.05 dB). |
| B3 "matched inputs" | Done: "Sec. 6.3 separates the extra inputs from the attention". |
| B4 "64 such dates" | Done. |
| B5 48.3% vs 49.6% | No change ("half"). |
| B6 README claim | Partly. The ablation p-values now come from `numbers.json`. Sec. 3's 10%, 85%, median eight, 60%, "April and May" and the Marmara distance remain hand-typed, and the README no longer claims otherwise for the intervals. |
| B7 CT-GAN | Done: `\hyphenation{UnCRtainTS NAFBlock NAFBlocks CTGAN}`. |
| B8 bullet widow | Moved with the text; currently none. |
| B9 TODO boxes | Pre-submission (README checklist). |
| B10 underfull lines, reference [41] URL | URL spacing fixed (`\Urlmuskip=0mu`). Bibliography underfulls of badness 2000–3000 remain. |
| B11 baselines receive no target date | Done (Sec. 5 points to Table 2's Mask and Date columns). |
| B12 notation | The loss weight W is now Γ. N, T and p are unchanged. |
| B13 5 pt subscripts in Fig. 2 | Done: both formula labels in `\footnotesize`. |
| B14 Kruse initials | No change (matches the RSE record). |
| B15 dead `\paperID` | Kept until EarthVision assigns an ID. |
| B16 VV/VH | Done. |

## Decisions: style reviewer

- **Rewrites:**
  - Applied in substance: #1–#6, #8–#20 (#9 with "for each seed alone").
  - #7 (negations): applied partly.
- **Quantifiers:** seven filler quantifiers were removed ("all inference", "All metrics", "every baseline", "compares all methods", "Over all patches", "half of all").
- **Format:**
  - Done: hyphenation, the URL, Marmara naming and the W/Γ clash.
  - Not done:
    - Table 5 header spacing. At 2 pt the table is 7 pt too wide, so it stays at 1.2 pt.
    - Fig. 1 orange reuse.
    - Fig. 2's bridge-state box. It still shows the interpolation, now split over two lines; the caption defines x0 as the target.
- **Measured on the float-free camera-ready build, before → after:**

| Sentences with | Round-6 draft | Now | References |
|---|---|---|---|
| contrast or concession marker | 21.6% | 14.1% | 6–12% |
| negation | 23.1% | 18.8% | 3–14% |
| every/each/all/any | 27.4% | 20.7% | 3–13.5% |
| two or more of these | 14.4% | 9.4% | – |

The quantifier share stays high because the method is per date and per pixel ("each date", "every input"). Those uses are technical, not filler.

## Layout

- The paper fills 8 pages. References start on page 8 (line 542), with about 2 lines spare, with the TODO notes hidden. With them shown, References move to page 9.
- Table 2 had slipped to page 6. Its source now sits in `sec/4_method.tex`, so it is read on page 4 and floats to the top of page 5.
- Eighteen paragraph-final short lines were trimmed to pay for the additions (M1, M2, S3, S5, S9).
- No overfull boxes at `\hfuzz=0.5pt`.

## Open for the author

1. GPU runs:
   - seed-42 retrain to epoch 100 (both networks);
   - the t ≡ 1 control;
   - UnCRtainTS retrained on 4 bands;
   - a third seed.
2. Title (C1).
3. Numbers we cannot trace in the repository: "about nine days" per 100 epochs, and the seed-1 best-validation epochs 10 and 44.
4. ~~The other-node result (S6).~~ Done: added to Sec. 3 (iv).
5. Before submission:
   - turn off the TODO notes;
   - decide on code release;
   - add the paper ID if EarthVision wants it on the PDF.
