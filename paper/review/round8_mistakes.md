# Round 8: objective mistakes (proceedings-chair and copy-edit pass)

Scope: what is wrong as printed. Science and prose style are out of scope. The only repo file written is this report.

Draft reviewed: commit 44a160b, the review build `scratchpad/r8rev/main.pdf` (TODO notes hidden). "p.X l.Y" is the ruler line in that build.

## How it was checked

- **Scratch build.** `scratchpad/r8/mistakes/build/`: the sources with the same `\renewcommand{\TODO}[1]{}\hfuzz=0.5pt\hbadness=2000` line, compiled with `tectonic --keep-logs`. Its sources are byte-identical to the review build's.
- **Numbers.**
  - `scripts/paper_tables.py` was re-run on an isolated copy (`scratchpad/r8/mistakes/rerun/`, with `results/` linked read-only). All seven `tables/*.tex` files are identical to the committed ones, and every key of `numbers.json` matches to 1e-9. So `numbers.json` is current with the CSVs.
  - Every number in the text, tables, captions and figure labels was compared with `numbers.json`.
  - Numbers without a key were recomputed from the manifests, the per-patch CSVs, the audit CSVs and `roi_location.csv`.
  - `scratchpad/r8/mistakes/indep_stats.py` is my own sign-flip test and interval, written without the script's code. It reproduces the Sec. 3 (iv) statistics.
  - All 143 interval/p pairs in `numbers.json` agree: the interval excludes 0 exactly when p < 0.05.
- **Code.** Checked against:
  - `configs/default.yaml`, `configs/sen12mscrts*.yaml`;
  - `scripts/slurm/02_train_ts.slurm`;
  - `train/train_bridge.py`;
  - `models/backbone/{unet,temporal,nafblock,sfblock,vim_ssm}.py`, `models/bridge/*.py`, `models/cloud_aware_loss.py`, `utils/metrics.py`;
  - `data/sen12mscrts_dataset.py`;
  - `scripts/{precompute_ts_clouds,protocol_manifest,roi_diagnostics,paper_qualitative}.py`.
- **Order of work.** My findings were formed before I read `round7_mistakes.md` and `meta_review_round7.md`. The comparison with round 7 is in the last section.

---

## Sec. 3 (iv), the newly edited sentence

**Printed** (sec/3_protocol.tex:67–68, p.3 l.183–189): UnCRtainTS 28.42 and 27.89 dB; up to 4.9 dB on one ROI; temporal network 28.96 → 29.46 dB; lead 0.53 dB (6/13 ROIs, p=0.61) → 1.57 dB (9/13, p=0.15).

**Against `numbers.json`:**

| Printed | Key | Value | Status |
|---|---|---|---|
| UnCRtainTS 28.42 / 27.89 | `protocol.unc_ours_other_targets.psnr_frozen` / `.psnr` | 28.422 / 27.892 | ✓ |
| Up to 4.9 dB on one ROI | `.max_roi_abs_diff` | 4.914 | ✓ |
| Temporal 28.96 / 29.46 | `protocol.full_ours_other_targets.psnr_frozen` / `.psnr` | 28.957 / 29.461 | ✓ |
| Lead 0.53 dB, 6/13 ROIs, p=0.61 | `diff_full_unc_psnr`, `rois_full_beats_unc_psnr`, `p_full_unc_psnr` | 0.5347, 6, 0.6123 | ✓ |
| Lead 1.57 dB, 9/13 ROIs, p=0.15 | `.diff_unc`, `.rois_full_beats_unc`, `.p_unc` | 1.5693 [−0.601, 3.686], 9, 0.1501 | ✓ |

- **Interval and p agree.** The interval contains 0 and p > 0.05.
- **Independent check.**
  - `indep_stats.py` gives 1.5693, p = 0.1501 and 9 wins on the other targets.
  - On the frozen targets it gives 0.5347, p = 0.6123 and 6 wins.
  - The two-seed means are 28.957 and 29.461.
- **The networks are the same on both target sets.**
  - On the 1,485 patches whose target and inputs are identical on both processors, both seeds of the temporal network give bit-identical PSNR. So the same checkpoints were run.
  - UnCRtainTS differs there only by numerical noise (at most 2.7e-5 dB).
- **Table 1 row (iv), "target differs on 60%".**
  - `test_manifest.csv` and `test_manifest_other_node.csv` disagree on the target date for 60.04% of patches, under both protocols.
  - Under our protocol the inputs also differ on 10.9%, always together with a changed target. This matches "a different target can also change the inputs".
  - Caution: `unc_ours_other_targets.patches_changed` = 0.802 is not the target-change rate. It counts |ΔPSNR| > 1e-6 dB, so it includes the noise above. It is not printed and should not be quoted.
- **Abstract, intro and conclusion.**
  - No number conflicts.
  - "Processor-dependent" (abstract), "picks different targets on different processors" (intro) and "selects different targets on different processors" (conclusion) all agree with (iv).
  - "Does not differ significantly from … UnCRtainTS" (abstract) holds on both target sets (p = 0.61 and p = 0.15).
  - See note O1 for statements that hold only on the frozen targets.

**Verdict:** the sentence is correct and consistent.

---

## Findings

Classes: **Error** = wrong as printed. **Inconsistency** = two places in the paper disagree, or a pointer leads to the wrong place. **Nit** = minor.

### Errors

None found.

### Inconsistencies

**I1. sec/4_method.tex:37 (p.4 l.245–247): "shifts the features in every NAFBlock"**
- Problem:
  - The next sentence (l.248–249) says the SAR encoder, which is built from NAFBlocks, has no time input.
  - The date encoder's NAFBlocks are not conditioned on e either. `unet.py:323` builds `NAFBlock(channels[i])` with no time input, and `temporal.py:143` builds `NAFBlock(c)`.
- History: this is a regression. Round 6 (C7) fixed the sentence to "…inside every NAFBlock of the U-Net". The round-7 rewrite (105583c) dropped "of the U-Net".
- Fix: "…shifts the features in every U-Net NAFBlock". Fig. 2's "added to every N block" is already correct, because only U-Net blocks are drawn.

**I2. sec/6_results.tex:150 (p.8 l.469–470): "validation data, which favour near targets (Sec. 5)"**
- Problem: the cross-reference is stale.
  - In round 7 the 69% vs 24% evidence moved from Sec. 5 to Sec. 3 (ii) (3_protocol.tex:52, p.3 l.158–160).
  - Sec. 5 (5_setup.tex:40) now says only "validation rewards copying (Sec. 3)". It no longer says anything about near targets.
- Fix: `\cref{sec:protocol}`. The length does not change.

### Nits

**N1. Table 2 caption (sec/4_method.tex:65, p.5): "Bold: best mean under our protocol (significance in Tab. 3)"**
- Problem: Table 3 tests PSNR only, but bold also marks the RMSE, SSIM, SAM and LPIPS columns. Their tests are not in Table 3.
- Fix: "(PSNR significance in Tab. 3)".
- New in round 7.

**N2. sec/3_protocol.tex:33–34 (p.3 l.133–135): "…in 10% of the test targets, and over 1% of the patch in 76 (2%). Excluding them…"**
- Problem: "them" can mean the 10% (383 targets) or the 76.
  - The check excluded the 76 (`TCLOUD = target_coverage > 0.01`, `target_cloudy.n` = 76).
  - The largest change is 0.0334 dB (far targets), which prints as 0.03.
- History: round 7 rewrote "Excluding these 76" as "Excluding them".
- Fix: "Excluding the 76".

**N3. sec/7_conclusion.tex:10 (p.8 l.508–509): "masks computed from all 13 bands"**
- Problem: s2cloudless takes the 13-band stack (`all_bands=True`, scripts/precompute_ts_clouds.py:104), but its classifier uses 10 bands: B1, B2, B4, B5, B8, B8A, B9, B10, B11, B12.
- The point being made (the masks see SWIR) is correct.
- Fix: "masks that use short-wave infrared bands". Alternatively, "masks computed from 10 of the 13 bands".
- Pre-existing; not raised before.

**N4. Abstract l.013–014 and conclusion l.534–536: "raises PSNR by 1.0 to 1.8 dB, depending on how checkpoints are selected"**
- Problem: the range covers the two-seed means only (1.04 with best-validation checkpoints, 1.76 with the reported checkpoints). Sec. 6.1 also reports other values for single seeds:
  - seed 1 at its best-validation epoch: 0.22 dB (p = 0.55), and the paper reports it;
  - seed 42 alone: 1.86 dB (`ckpt.gain_s42`).
- Round-7 M1 chose this wording deliberately.
- Fix: "…by 1.0 to 1.8 dB (two-seed means), depending on…". This adds two words.

**N5. Fig. 3 caption (sec/6_results.tex:28, p.7): "14th percentile" for row 3**
- Row 3 is test index 393, with a seed-1 gain of −4.28 dB.
  - 501 of the 3,716 gains are lower than it (13.48%);
  - 502 are lower or equal (13.51%);
  - the mean rank gives 13.50%.
- So the label is 13th or 14th depending on the definition. Rows 1 and 2 are 84th and 93rd under every definition.
- Fix: optional. "14th" is right under the ≤ definition.
- Pre-existing.

**N6. Table 5 caption (sec/6_results.tex:104) and sec/6_results.tex:149: the stacked row "adds … the target day of year to row 2 as input channels"**
- Problem: row 3 also adds the target day of year to e (`configs/sen12mscrts_temporal_concat.yaml`: `date_conditioning: true`). So the step from row 2 to row 3 changes two things, and "the stacked model, which receives the target day of year as input channels" leaves out the e pathway.
- Fix: "…as input channels and in e".
- Pre-existing.

**N7. Underfull lines**
- New in round 7: p.4 l.241, "The network is a four-level U-Net [25] built from" (sec/4_method.tex:35–38, badness 3713; it follows the round-7 shortening of line 37).
- Carried over:
  - p.3 l.197, "(vi) Published scores. On all 13 bands, the re-" (3_protocol.tex:75–78, badness 2221);
  - bibliography [5], [23], [24], [36] (badness 2158–2922);
  - [41] (p.10 l.741–744, badness 10000): a wide gap after "Anže Zupanc.", and the URL breaks after "https:".
- Status of round-7 B10: the URL separator gaps are fixed.

**N8. Page-crossing hyphenation**
- p.1 l.066 → p.2 l.067: "repro-" / "duction, and provide frozen test dates (Sec. 3)." This is a one-line widow at the top of p.2. The meta-review said it had gone; it is back.
- p.5 l.356 → p.6 l.357: "avail-" / "able".

**N9. Fig. 4 caption (sec/6_results.tex:66): "(two-seed means)"**
- Problem: the UnCRtainTS curve is the single released model. The phrase applies only to our two networks.
- Fix: "(our networks: two-seed means)", or leave as is.

**N10. main.tex:24, :41–42: dead `\paperID` and `\author` text**
- The 2027 `cvpr.sty` prints neither in review mode.
- This is round-7 B15, kept until EarthVision assigns an ID. It must be replaced before camera-ready.

### O1. Note outside scope (not counted): statements that hold only on the frozen targets

My scratch computation repeats the round-7 analyses on the other processor's targets:

| Statistic | Frozen targets (printed) | Other targets |
|---|---|---|
| Temporal minus UnCRtainTS, without Europe 1970/20 | −0.15 dB | +0.86 dB |
| Median ROI difference | −0.16 dB | +1.71 dB |
| America 1158/106 | −1.63 dB | +2.81 dB |
| Australia 1868/73 | −0.75 dB | +1.28 dB |

On the other targets, Europe 1970/20 accounts for about 45% of the 1.57 dB, not "most". The following statements are true as printed, because they describe the frozen targets, but they do not carry over:
- abstract, "One snowy region drives most of the overall difference";
- Sec. 6.1, the median and leave-out statement;
- Sec. 6.2, "worse on the four where almost none are".

Whether to say "on the frozen targets" is a decision for the senior reviewer or the author. These numbers are not in `numbers.json`.

---

## What is clean

- **Number trace (about 530 values).**
  - Every cell of Tables 1–5:
    - Table 2: 90 cells; Table 3: 96; Table 4: 91; Table 5: 32; Table 1: 16.
    - The bold in Table 2 marks the true best in each column.
    - Table 3 prints p = 0.125 as 0.13, which is the script's documented half-up rule. No other printed p lies on a rounding boundary.
  - About 170 data values in the text, all matching after rounding.
  - The figure labels:
    - Fig. 1: 34%, and the monthly shares 81/19 (inputs) and 28/29/8/5/13/6/5/2/2 (targets).
    - Fig. 3: cloud cover, PSNR/LPIPS labels, 15 / 145 / 10 d, 40 d, 35 d after the target, and the June target, all from test indices 1364, 3406 and 393.
    - Fig. 4: the 15 plotted means and the counts 1,947 / 226 / 268 / 686 / 589, which sum to 3,716.
    - Fig. 2: 22 / 99 / 100%, the same patch as Fig. 3 row 1.
- **Values without a key, recomputed and correct:**

| Claim | Recomputed |
|---|---|
| 10% of targets flagged | 10.3% |
| 85% tied, median eight | 84.8%, median 8 |
| Different target for 60% | 60.04% |
| April and May | 255 of 315 |
| "Half" of input dates fully masked | 48.3% |
| Snow audit: 26 / 6 / 3 / 1 of 36 | 2 surf + 1 cloud make the 3 |
| 16 of 17 Tianjin targets frozen | ✓ |
| Mask audit: 59 / 5 of 64 | ✓ |
| All three released models worst on Europe 1970/20 | 18.28 / 20.39 / 21.05 dB |
| Higher SSIM "comes from Europe 1970/20" | +0.0127 → −0.0064 without it |
| 1.4 M temporal-branch parameters | Counted analytically from the code: 1.389 M = 129.44 − 128.05 |
| 100 to 225 times fewer parameters | 101 to 225 |

- **Locations.** Mojave 34.67°N 116.80°W; Tianjin 39.32°N 117.23°E; Balkan 43.86°N 19.97°E; Queensland 18.41°S 144.37°E; Marmara 90 km.
- **Hyperparameters (Secs. 4–5).** All match the code:
  - AdamW: learning rate 5e-5, weight decay 0.01, 1,000 warm-up optimizer steps, cosine decay over 100 epochs.
  - Batch 2 × 4 accumulation, giving an effective 8. AMP is off below compute capability 8, so the V100 trains in FP32.
  - Gradient clipping 1, dropout 0.1, EMA 0.9999, validation every 2 epochs with 5 steps.
  - t ~ U[0.02, 1]; α = 1 − cos(πt/2); the r_n update; clipping to [0, 1].
  - Widths 64–512; blocks 1/1/1/28; one decoder NAFBlock per level; 2 bidirectional Vim blocks plus 1 NAFBlock; pixel-shuffle upsampling.
  - SAR fusion: Q from the optical features, K and V from the SAR features.
  - Date encoder: 7 channels; periods from 2 years to 5.7 days; 4 harmonics.
  - Attention: heads = channels/64; clear-fraction floor 1e-4 (a −9.21 penalty); zero-initialised W_O, κ∅, ν∅ and W_e.
  - Loss: β = 0.8, σ = 3, λ = 0.1; LPIPS on B2, B3, B4 fed as RGB in training and on B4, B3, B2 in evaluation.
  - Training sampling: targets with cloud < 0.1%; inputs with 10–100% cloud.
  - s2cloudless: threshold 0.4, averaging window 4, dilation 2.
  - SSIM: scikit-image with a Gaussian σ = 1.5.
  - Minimum ROI size for win counts: 20 patches.
- **Cross-references.** All `\cref` targets resolve and, apart from I2, point to the right place.
  - Figures are numbered in order of first citation (1, 2, 3, 4), and so are tables (1–5). Every float appears on or after its first citation, except Table 2: it is cited on p.3 and printed at the top of p.5, which is acceptable.
  - No undefined or multiply defined labels or citations.
- **Bibliography.**
  - 41 entries, all cited and all printed.
  - Authors, years, venues, volumes and pages were spot-checked against known records, with no discrepancy.
  - Not confirmable here: the DB-CR pages (1–12), the UnCRtainTS pages (2086–2096) and the AllClear pages. All three are taken on trust from the `refs.bib` header.
- **Compile.**
  - No overfull boxes at `\hfuzz=0.5pt`. The only underfull lines are those in N7.
  - Fonts: all embedded (Type 1C, and CID TrueType in the Matplotlib figures). No Type 3.
  - Figures: nothing clipped, checked at 200 dpi.
- **Page limit.**
  - The Conclusion ends at p.8 l.543 (right column). The References heading is at p.8 l.544, and entry [1] fills l.545–548 before continuing at p.9 l.549.
  - The column ends at l.548, so the main text can grow by at most about 5 ruler lines and still end on p.8.
  - The (iv) sentence moved the References from l.542 (meta-review 7) to l.544.
- **Template and anonymity.**
  - `[review]{cvpr}`, line numbers, the "CVPR 2027 Submission. CONFIDENTIAL REVIEW COPY" header and "Anonymous CVPR submission" all match the 2027 kit, which prints no paper ID.
  - `cvpr.sty` and `preamble.tex` are byte-identical to the author kit.
  - `pdfinfo` shows no Author or Title. No user name, path, cluster or repository name appears in the PDF streams or the sources. The figure PDFs carry Matplotlib metadata only, and the JPEG tiles carry no EXIF.
  - The paper promises a code release without giving a URL.

---

## Comparison with round 7

- **New this round:**
  - I1, I2;
  - N1, N2, N3, N4, N6, N9;
  - the p.4 l.241 part of N7;
  - the reappearance of the widow in N8.
- **Already raised in round 7:**
  - N5 (round 7 recorded 13.5 without flagging it);
  - the rest of N7 (B10);
  - N8's widow (B8);
  - N10 (B15).
- **Round-7 fixes that introduced new problems (no Errors among them):**
  - I1: the round-7 rewrite of Sec. 4.3 undid the round-6 C7 fix.
  - I2: moving the 69%/24% evidence to Sec. 3 left Sec. 6.3 citing Sec. 5.
  - N1: the new "significance in Tab. 3" in the Table 2 caption.
  - N2: "these 76" became "them".
  - N7, in part: the shortened line 37 makes p.4 l.241 underfull.
- **Round-7 inconsistencies:** B1 and B2 are fixed correctly. "In overall PSNR" and "All three released models score worst on Europe 1970/20" were both verified.
- **The new intervals:** consistent with the p-values everywhere (143 pairs).
- **The (iv) sentence (44a160b):** correct (see above). Its only side effect is two ruler lines on p.8.

## Counts

| Class | Count |
|---|---|
| Error | 0 |
| Inconsistency | 2 (I1, I2) |
| Nit | 10 (N1–N10) |
| **Total** | **12** |

O1 is a note outside scope and is not counted.
