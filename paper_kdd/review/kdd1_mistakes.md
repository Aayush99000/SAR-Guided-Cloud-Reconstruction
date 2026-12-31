# KDD round 1: objective mistakes audit

Scope: what is wrong as printed in the KDD 2027 AI for Sciences version (`paper_kdd/`, commit 58aa169). Out of scope: the science and the prose style. This report is the only repository file written.

## How it was checked

- **Builds**, both in `scratchpad/kdd1_mistakes/`, from copies of `paper/` and `paper_kdd/`:
  - `build/`: as committed, TODO notes visible. `tectonic --keep-logs main.tex`.
  - `build2/`: the same with `\renewcommand{\TODO}[1]{}` enabled, which is the submission state.
  - "p.X l.Y" below is the acmart review line number in `build/main.pdf`.
- **Numbers.**
  - Every number in `paper_kdd/sec/*.tex` (text, captions, appendix) was compared with `paper/numbers.json` and the table files.
  - Values without a key were recomputed from `results/protocol/*.csv`, the per-patch CSVs and the audit CSVs. The scripts are `scratchpad/kdd1_mistakes/check1.py`, `check2.py` and `check3.py`.
  - `scripts/paper_tables.py` was read, not run.
- **Code.** The new factual statements were checked against:
  - `configs/{default,sen12mscrts,sen12mscrts_temporal,sen12mscrts_temporal_concat}.yaml`;
  - `scripts/slurm/02_train_ts.slurm` and `train/train_bridge.py`;
  - `data/sen12mscrts_dataset.py`;
  - `models/backbone/{unet,temporal}.py`, `models/bridge/diffusion_bridge.py`, `models/cloud_aware_loss.py` and `utils/metrics.py`;
  - `scripts/{precompute_ts_clouds,protocol_manifest,roi_diagnostics,eval_clear_paste,mask_audit,paper_qualitative,render_samples}.py`.
- **Consistency of the runs.** All 14 per-patch result files that the paper pairs have the same patch order as `test_manifest.csv`. Their `season` column (from the target date) matches the manifest on 100% of patches, and their mean input cover matches to 5e-6. This includes the ablation and paste-back runs made before the dates were frozen. So no comparison mixes target sets.

## Summary

| Class | Count |
|---|---|
| Error | 1 |
| Inconsistency | 3 |
| Nit | 13 |

**Stale TODO notes: none.** All five TODO notes are still open: the authors in `main.tex:75`, the seed-42 retrain and FLOPs in `5_setup:44`, t≡1 in `6_results:163`, the UnCRtainTS retrain in `7_conclusion:21`, and the URL and acknowledgments in `7_conclusion:43, 46`.

---

## Errors

### E1. sec/1_intro.tex:41 (p.2 l.146–149): contribution 2, "find that the individual dates pay off mainly for targets in another season"

- **What is wrong.** This contradicts the paper's own measure of what the individual dates add. The gain from the individual dates, temporal minus composite, is larger for near targets than for far ones. The attention also helps on near targets only.
- **Evidence.**

| Quantity | Near (≤60 d) | Far (>60 d) | Source |
|---|---|---|---|
| Temporal − composite, two-seed mean | **+1.91 dB** [1.10, 2.90], p<0.001, 13/13 ROIs | **+1.47 dB** [0.25, 2.13], p=0.025, 6/8 ROIs | `diff_full_v1_psnr_near` / `_far`; also Table 3, Δ minus last column: −0.85+2.76 and 3.19−1.72 |
| Attention − stacking, seed 42 | +2.19 dB, p=0.001 | −0.98 dB, p=0.08 | `abl_attn_vs_concat_near` / `_far`; Sec. 6.3 l.146 |

- **Why the far-target result does not rescue the claim.** The far-target lead over UnCRtainTS (+3.19 dB) is half present in the composite network, which sees no individual dates (+1.72 dB, `diff_v1_unc_psnr_far`). The abstract (l.10) and Sec. 6.2 (l.126) say exactly this.
- **One reading that would hold.** Against the mask-input network, Table 5 row 2, attention gains more on far targets: near +1.73 dB, far +2.33 dB. But row 2 is not the paper's reference for "the effect of the dates". The bullet also points to Sec. 6, the comparison with the released models.
- **Fix** (same length): "…with ROI-level tests, and find that our networks lead UnCRtainTS only on targets in another season, where the composite network already has half of the lead (\cref{sec:results})."

---

## Inconsistencies

### I1. sec/7_conclusion.tex:4 (p.8, Discussion): the claim about nearly simultaneous pixels is stated as fact, but Sec. 6.2 is hedged and its evidence is narrower

- **Printed:** "pixels that a nearly simultaneous input shows clear are better copied from that input: on such pixels, the temporal network scores lower than UnCRtainTS and the nearest-clear-pixel baseline (Section 6.2)."
- **What Sec. 6.2 shows:**
  - For UnCRtainTS, only a non-significant tendency: observed pixels of near targets −1.70 dB, p=0.09; fully observed patches −2.88 dB, p=0.15 (6_results:134–135).
  - For the nearest-clear-pixel baseline, only fully observed patches: 32.30 against 30.60 dB.
- **Recomputed** (`check2.py`, `check3.py`). Observed-pixel PSNR, by the formula of Appendix A:

| Subset | Temporal | UnCRtainTS | Nearest clear |
|---|---|---|---|
| Near (≤60 d), observed pixels | 30.65 | 32.35 | **30.48** |
| Gap ≤15 d, observed pixels | 30.96 | 32.93 | 31.06 |
| Fully observed patches | 30.60 | 33.47 | 32.30 |

  - On observed pixels of near targets, the nearest-clear baseline is *below* the temporal network.
  - With "nearly simultaneous" read as ≤15 d, it is ahead by only 0.1 dB.
- **The same weakness has three descriptions.**
  - Abstract l.10: "On fully observed patches it tends to be worse".
  - Conclusion l.38: "tends to be worse on observed pixels of near targets".
  - Discussion l.4: "pixels that a nearly simultaneous input shows clear … scores lower".
- **Fix:** "On fully observed patches, the temporal network scores lower than UnCRtainTS and the nearest-clear-pixel baseline (\cref{sec:when}), so in operational use, pixels that a nearly simultaneous input shows clear may be better copied from that input."

### I2. sec/7_conclusion.tex:6 and :29: snow removal on snowy targets is asserted, but Sec. 6.2 only says "probably"

- **Printed.**
  - Discussion l.6: "It also removes snow even when the target date is snowy, which rules it out for snow monitoring."
  - Ethics l.29: "our networks remove real snow".
- **What the evidence supports.**
  - 6_results:117 says "Our networks have **probably** learned to remove snow".
  - The only evidence on snowy targets is indirect. On the 46 targets with >5% snow, copying the least cloudy input scores 24.06 dB, the temporal network 22.76 dB and UnCRtainTS 23.02 dB (`snowy_targets.psnr`).
  - No prediction-side snow measure exists in `results/`, and the visual audit (`results/protocol/snow_audit/`) inspected inputs and targets only.
- **Fix.**
  - Discussion: "It probably also removes snow when the target date is snowy (on the 46 snowy targets, copying the least cloudy input scores 1.3 dB higher), which argues against using it for snow monitoring."
  - Ethics: "our networks probably remove real snow".

### I3. sec/0_abstract.tex:9 vs sec/8_appendix.tex:8: "region" names two different things

- **The clash.**
  - Abstract: "its overall lead comes from one snowy **region**". This means the ROI Europe 1970/20.
  - Appendix A defines "53 ROIs in five **regions** (Africa, America, Asia East, Asia West and Europe)". These are the archive's continental folders.
  - Everywhere else the paper calls Europe 1970/20 an ROI: Sec. 3 l.58 "a single Balkan ROI", Conclusion l.38 "one snowy ROI".
- **Fix:** "…comes from one snowy test site" in the abstract, where "ROI" is not yet defined. Alternatively, "one snowy ROI".

---

## Nits

### N1. sec/0_abstract.tex:2: "Clouds hide most Sentinel-2 acquisitions"
- No number in the paper supports "most acquisitions".
- The intro cites a cloud *fraction*: two thirds of the globe on a typical day, from King et al. That is not a share of acquisitions that are hidden.
- In the data, 48% of the test input dates are fully masked (manifest `input_coverage`). That is "half", as Sec. 8 says, and those dates are January–February.
- Fix: "Clouds cover about two thirds of the globe on a typical day, and the gaps they leave…", or "Clouds hide many Sentinel-2 acquisitions".

### N2. sec/0_abstract.tex:5: "broken differently by different NumPy versions and processors"
- Sec. 3 (iv) demonstrates different processors running the *same* NumPy version (2.4.3).
- A NumPy-version effect is inferred, not shown. NumPy 1.18 lacks the dispatched kernels, but the 1.18 target set was never scored (deferred in round 8, S1).
- The wording was a deliberate round-8 decision (M1). It is listed here only because the data do not show it.
- Fix, if wanted: "…broken differently on different processors and, by NumPy's design, different versions".

### N3. sec/8_appendix.tex:20: the list of manifest fields is incomplete
- `results/protocol/test_manifest.csv` also stores:
  - `target_t` and `input_t`, the date indices that the loader actually reads (`data/sen12mscrts_dataset.py:319`);
  - `target_date_first_tied`, the basis of the 73% in the Sec. 3 footnote;
  - `mean_input_coverage` and `roi`.
- `test_manifest_other_node.csv` lacks the two tie columns.
- Fix: add "…the earliest of the tied dates, and the date indices that the loader reads".

### N4. sec/8_appendix.tex:9: "13 test ROIs with 3,716 test patches (Table 4)"
- Table 4 lists the 13 ROIs but no patch counts, so the pointer does not support the number.
- The counts are in `numbers.json` `per_roi[*].n`: 270, 238, 238, 270, 240, 300, 270, 315, 315, 345, 300, 315, 300. They sum to 3,716.
- Fix: add an *n* column to Table 4, or give the counts in the appendix text.

### N5. The appendix is never referenced
- `app:data` and `app:results` are defined (8_appendix:4, :39) but never cited.
- Candidates for a pointer:
  - 4_method:29, the steps result (Table 6);
  - 6_results:138, the paste-back result (Table 7);
  - 3_protocol:28 or 5_setup:24, where Appendix A holds the data description and statistics that the track asks for.
- The first 8 pages stay self-contained.
- Fix, for example: "…acts as a one-pass regressor (\cref{tab:steps})", and "(details in \cref{app:data})" in Sec. 5, Statistics.

### N6. Observed-pixel PSNR of the two-seed rows is computed from seed-averaged PSNRs
- `scripts/paper_tables.py:75–81` averages `psnr` and `psnr_cloud` over the seeds. Lines 210–211 then apply the formula of Appendix A (8_appendix:28) to those averages.
- So the temporal row's "observed" PSNR in Table 2 is 28.7987, printed 28.80. The mean of the two per-seed values is 28.8080, which would print 28.81. The Table 3 "observed" rows move by about 0.01 dB in the same way.
- Fix: either compute `psnr_obs` per seed and then average, or say so in the Table 2 caption ("observed PSNR from the seed-averaged PSNRs").

### N7. Table 5 caption (sec/6_results.tex:93): row 3 also adds the target day of year to *e*
- `configs/sen12mscrts_temporal_concat.yaml` sets `date_conditioning: true`.
- So the step from row 2 to row 3 adds the target day of year both as input channels and in *e*. The caption says only "as input channels".
- Round 8 (N6) fixed this in the text (6_results:147, "also receives … as input channels") but not in the caption.
- Fix: "…and the target day of year to row 2 as input channels (and the day of year to *e*)".

### N8. Overfull \hbox, 3.79 pt: sec/4_method.tex:70 (p.4 l.399)
- "Date encoder. A shared encoder processes each date's $[x^k, m^k, s^k]$". The math cannot break.
- This is the only overfull hbox, in both builds.
- Fix: "A shared encoder processes the image, mask and SAR $[x^k,m^k,s^k]$ of each date", or move the bracket to the next clause.

### N9. Overfull \vbox, 1.89 pt, on p.10 (Appendix, Tables 6 and 7 with `[h]`)
- Fix: use `[t]` or `[htb]` for the two appendix tables. Tables 6 and 7 also print beside Appendix A, before the "B Additional Results" heading.

### N10. Figures lack `\Description`
- acmart warns four times (`main.log`: "A possible image without description", lines 16, 23, 52, 86 of the inputs).
- ACM requires alt-text for the camera-ready.
- Fix: add `\Description{…}` to Figs. 1–4 (1_intro:13, :20; 6_results:43, :83).

### N11. Bibliography as rendered by ACM-Reference-Format
- [41] Zupanc is a `@misc` with the URL inside `howpublished` (refs.bib:329–334). ACM format expects `@online` with `url` and an access date.
- DOIs are printed for only 4 of 41 entries ([7], [12], [29], [40]). The ACM format asks for DOIs where available.
- BibTeX gives 44 warnings: "empty publisher/address" on 19 proceedings entries, and "no pages" for the four ICLR entries and the TMLR entry. These are cosmetic. No entry renders with a missing title, venue or year, and all 41 citations resolve.
- Fix: `@online{zupanc2017s2cloudless, …, url = {…}, urldate = {2026-12-…}}`. DOIs are optional.

### N12. Numbers that cannot be traced to the repository
- "about nine days" (5_setup:35, repeated in 7_conclusion:32 as "Each network we report took about nine days…").
- "temporal: epoch 10, composite: 44" (5_setup:40). These appear in the session notes but in no committed file.
- Both are known open items from round 8.
- Caution: "Each network we report" also covers the earlier runs of Sec. 3 (v). Those were trained before the TS jobs were pinned to SXM2 V100 nodes (810a005, 31 Oct 2026), and no training log is in the repository. Consider "Each of our final networks".

### N13. Submission build (TODOs hidden) prints an empty heading and a dangling sentence
- In `build2/`:
  - 7_conclusion:43 prints "…evaluation code are at" with nothing after it;
  - 7_conclusion:45–47 prints an empty "ACKNOWLEDGMENTS" heading.
- This is expected while they are placeholders, but `\renewcommand{\TODO}[1]{}` alone does not give a submittable PDF.
- Fix: fill both before turning the TODOs off. If there are no acknowledgments, remove the `acks` environment.
- Minor, related: Sec. 3 l.29 says the 35/5/13 split is "official", but Appendix A l.9 attributes it to "the UnCRtainTS split lists". The SEN12MS-CR-TS release defines train/test only. The 5 validation ROIs come from the UnCRtainTS loader (`data/sen12mscrts_dataset.py:81–95`). Fix: "split by UnCRtainTS into 35…".

---

## Venue compliance (all pass)

- `\documentclass[sigconf,review]{acmart}`: yes (main.tex:9). Line numbers are printed.
- Single-blind: the author name and affiliation are in the PDF (Aayush Katoch, Northeastern University, Boston, MA, USA). There is no e-mail, which is not required. The TODO to confirm the author list remains.
- Section titled exactly "Limitations and Ethical Considerations": Sec. 8 (7_conclusion:8), inside the main text.
- Page limit:
  - TODOs visible: the main text ends on p.8, and REFERENCES starts in column 2 of p.8 (l.888).
  - TODOs hidden: column 1 of p.8 is full, and the acknowledgments heading and REFERENCES start column 2. The URL will push about two lines into column 2, which is still p.8.
- Captions: all seven table captions are above their tables, and all four figure captions are below.
- Cross-references: all 22 distinct `\cref` targets exist and point to the intended object. "Section 4.2", "Sections 4 and 6.3", "Eq. (1)" and "Section 3, property v" render correctly. The PDF contains no "??", and there are no undefined references or citations.
- Floats are numbered in order of first appearance: Tables 1–7, Figs. 1–4.
- The acmart warning "ACM reference format is mandatory" comes from `printacmref=false`, which is normal for a submission.

## Values verified (new or changed text)

- **Abstract.**

| Claim | Value |
|---|---|
| 32% | `target_in_inputs` 0.3219 |
| 34% / 72% | `far_frac` 0.343 / 0.716 |
| 1.0 / 1.8 dB | `bestval_gain` 1.041 / `diff_full_v1_psnr` 1.759 |
| p=0.61 | ✓ |
| One ROI drives the lead | leave-one-out on Europe 1970/20 gives −0.149 |
| 3 dB on far targets, both target sets | 3.19 / 3.12 |
| "Half" | 1.72 of 3.19 |
| "Tends to be worse" on fully observed patches | −2.88, p=0.15 |
| Attention vs stacking, near / far | +2.19 (p=0.001) / −0.98 (p=0.08) |
| Almost equal weights | 43 / 44 / 43% |

- **Introduction.** "Six properties" matches Table 1. Contribution 3 matches the masked-mean probe: −0.14 dB, p=0.005.
- **Sec. 8, Limitations.**
  - 48.3% of input dates fully masked ("half");
  - mask audit 59/64 `cloud_or_haze`;
  - s2cloudless uses 10 bands (`all_bands=True` input; the classifier uses 10).
- **Sec. 8, Ethics.**
  - Latitudes −34.35 to 49.12;
  - all input months are January or February (9,067 January, 2,081 February);
  - snowy inputs: 297/448 from Europe 1970/20;
  - snowy targets: 32/46 from E. Asia 1868/119.
- **Conclusion.** Consistent with the abstract and Secs. 3 and 6.
- **Appendix A.**
  - 30 dates per patch (`target_t` ≤ 29);
  - normalisation (`_preprocess_s1`, `_preprocess_s2`);
  - s2cloudless settings, stored mask and its mean (`precompute_ts_clouds.py:103–133`);
  - the gap definition (`min(abs(dt))`);
  - the never-observed definition (`masks.all(0)`);
  - the snow rule (`roi_diagnostics.py:47–49`, B3/B11/B8 indices correct for L1C; ≥0.05 of the patch, clear pixels only);
  - the observed-PSNR formula (`psnr_observed`; MSE is over 4 bands and all pixels, `psnr_cloud` is normalised by cloud pixels × bands);
  - the statistics: exact 2^R flips, inversion, grid plus bisection, and an infinite interval for R ≤ 5 because 2/2^5 = 0.0625.
- **Appendix B.**
  - Steps: 29.07 / 29.10 / 29.02 / 28.83 for seed 42 and 28.81 / 28.82 / 28.78 for seed 1, so 1 and 3 steps differ by less than 0.05 dB.
  - Paste-back:
    - the rule matches `eval_clear_paste.py:paste_masks`;
    - +3.47 dB on validation with 69% copied;
    - +0.19 dB on test with 24% copied;
    - D=∞ costs −1.05 dB, printed as 1.1.
- **Re-checked in the unchanged sections.** All numbers in Secs. 3–6 and in the Table 1–5 captions match `numbers.json` or a recomputation, as in round 8. This includes:

| Claim | Value |
|---|---|
| Targets flagged | 10.3% |
| Tied targets, median | 84.8%, 8 |
| Europe 1970/20 targets in April–May | 255/315 |
| Snow audit, inputs | 26 / 6 / 2+1 / 1 of 36 |
| Snow audit, targets | 16/17 |
| Fig. 3 rows | indices 1364, 3406, 393: gaps 15/145/10 d; least cloudy input 40 d; clear input +35 d; seed-1 gain percentiles 83.5 / 92.7 / 13.5 |
| SSIM lead without Europe 1970/20 | −0.0064 |
| All three released models worst on Europe 1970/20 | ✓ |
