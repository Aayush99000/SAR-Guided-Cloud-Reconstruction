# KDD round 1: fact-check of the uncommitted edits (git diff HEAD -- paper_kdd/sec paper_kdd/main.tex)

Line numbers refer to the working tree as of 22:10, 30 Dec 2026. The sources were last modified at 21:19.
Sources: paper/numbers.json, paper/tables/*.tex, results/protocol/*.csv, per-patch scores in results/*/ours/metrics, scripts/paper_tables.py, paper/refs.bib, a fresh tectonic build (into the scratchpad), and arXiv 2201.09613 for the SEN12MS-CR-TS facts.

## Errors

1. **sec/6_results.tex:133**: "a lead of 5.8 dB [3.6, 7.0] (4.2 dB with best-validation checkpoints; p=0.008, positive on all 8 ROIs)".
   Source: numbers.json `kdd.landcover.tree_cover_far.{main,bestval}.rois` = [5, 5]. The 539 patches do span 8 ROIs, and p = 0.0078 = 2/2^8, so all 8 are positive. But 3 of those 8 hold only 1, 2 and 6 patches (America 1970/132, Africa 2017/140, Europe 1868/142). The paper's convention (MIN_ROI_N = 20) gives 5/5. The set is also not the "8 ROIs with enough far targets" of line 123: neither East Asian far ROI has a tree-dominated far patch. A reader will take them for the same 8.
   Fix: "(4.2 dB with best-validation checkpoints; p=0.008 under both rules, ahead on all 5 ROIs with at least 20 such patches)".

2. **sec/4_method.tex:43** (Table 2 caption): "Our rows average two seeds, whose PSNRs differ by 0.08 dB (composite) and 0.28 dB (temporal), … in the last two rows, seed 1 is also at its best-validation epoch".
   Source: `seed_psnr_gap` = 0.077 and 0.279, but these hold only for the main rows. In the new best-validation rows the seeds differ by 0.48 dB for the composite (27.24 vs 27.72; `ckpt.v1_s42_psnr`, `ckpt.v1_s1_bestval_psnr`) and by 1.16 dB for the temporal network (29.10 vs 27.94; `ckpt.full_s42_psnr`, `ckpt.full_s1_bestval_psnr`).
   Fix: "…whose PSNRs differ by 0.08 and 0.28 dB in the main rows and by 0.48 and 1.16 dB in the best-validation rows".

## Inconsistencies and claims stronger than the evidence

3. **sec/1_intro.tex:36**: "the lead over UnCRtainTS is confined to targets in another season".
   Source: the conclusion (7_conclusion.tex:35) says the network is better on far targets "and on one snowy ROI". On the 59 near-target patches of Europe 1970/20, the temporal network leads by 12.6 dB (main rule, from the per-patch scores). Only the far-target lead is significant (`diff_full_unc_psnr_far` p = 0.016; near p = 0.37).
   Fix: "…and find that the lead over UnCRtainTS is significant only for targets in another season, mostly over forests, …".

4. **sec/0_abstract.tex:5**: "when several dates are equally clear, the choice of target depends on the processor".
   Source: 3_protocol.tex:66–68 says the choice depends on the processor only under recent NumPy (vectorised sort kernels). The NumPy 1.18 that UnCRtainTS pins predates those kernels. The committed abstract said "different NumPy versions and processors", which was the round-8 fix, so this edit undoes it.
   Fix: "…the choice of target can depend on the NumPy version and the processor."

5. **sec/6_results.tex:124**: "A likely cause is the training sampler: that of UnCRtainTS never poses this task, whereas a third of our training samples do".
   Source: the statistics are correct (`kdd.train_sampler`: gt60 = 0.344 ours, gt30 = 0 for UnCRtainTS; 10,167 training patches × 4 draws; the largest UnCRtainTS gap is 15 d). The upgrade from "possible causes" to "a likely cause" is not supported. The composite network, which "already has half the margin", differs from UnCRtainTS in sampler, capacity and loss alike, so it does not single out the sampler. 7_conclusion.tex:13 calls the comparison uncontrolled.
   Fix: "One candidate cause is the training sampler: …; model capacity and the loss are others, and only a retrained UnCRtainTS could separate the three."

6. **sec/5_setup.tex:30**: "The analyses by temporal gap, never-observed area and snow are exploratory and not corrected for multiplicity."
   Source: this list leaves out the new land-cover analysis (6_results.tex:130–137), which is also uncorrected.
   Fix: "…by temporal gap, never-observed area, snow and land cover…".

7. **sec/4_method.tex:35** vs **sec/8_appendix.tex:86**: "1.4 M parameters in all" vs "129.4 M … and the composite network 128.1 M". The two appendix numbers differ by 1.3 M.
   Source: `PARAMS` in scripts/paper_tables.py gives full = 129.44 and v1 = 128.05, so the difference is 1.39 M and "1.4 M" is right.
   Fix: in the appendix, write "129.44 M … 128.05 M".

8. **sec/4_method.tex:8** (Fig. 2 \Description): "Three cloudy Sentinel-2 dates with their cloud masks and Sentinel-1 SAR images feed a cloud-aware composite and a shared date encoder."
   Source: in the rendered figure, the SAR ("VV, VH of each date") feeds a separate SAR encoder (4 scales) that drives the S blocks. It does not feed the composite. No cloud-mask images are drawn. The bridge state x_t, which the U-Net actually receives, is missing from the text.
   Fix: "Three cloudy Sentinel-2 dates feed a shared date encoder and a cloud-aware composite with mask M, from which the bridge state x_t is formed. The SAR of each date feeds a separate SAR encoder. A U-Net with NAFBlocks, SAR cross-attention blocks, per-pixel temporal attention blocks at three scales and a Vision Mamba bottleneck maps x_t to the clear target."

9. **sec/4_method.tex:7** (Fig. 2 caption): "The composite network lacks the date encoder and the T blocks."
   Source: line 35 of the same file, and the figure itself ("composite x1 … mask M"; "t + target day of year added to every N block"), show that the temporal network also adds the mask input and target-date conditioning.
   Fix: "The composite network lacks the date encoder, the T blocks, the mask input and the target day of year."

## Nits

10. **sec/7_conclusion.tex:20–21**: "none lies within 18° of the equator, where clouds persist longest … may not hold in the humid tropics".
    Source: this is literally true, since Australia 1868/73 lies at 18.41°S (results/protocol/roi_location.csv). But that ROI is tropical northern Queensland, sampled in its wet season (3_protocol.tex:48), so "not in the tropics" is the natural reading and it is wrong.
    Fix: "only one, Australia 1868/73 at 18°S, lies in the tropics, and none in the equatorial belt where clouds persist longest".

11. **sec/6_results.tex:137**: "not corrected for the 12 tests (four most common classes; all, near and far targets)".
    Source: the count of 12 is right (tree, cropland, grassland and built-up are the four largest classes in `kdd.landcover.dominant_counts`). The same paragraph, however, reports two more tests: the other 736 far patches (p = 0.03) and the tree-dominated far patches without Europe 1970/20.
    Fix: "…for the 14 tests in this paragraph".

12. **sec/1_intro.tex:15** (Fig. 1 \Description): "falling from near one at zero days" and "targets spread over the year".
    Source: panel (b) is in percent; it starts at 100% and is labelled 34% at the dashed line. 57% of targets fall in January–February (`teaser.target_month_pct`: 27.85 + 29.14).
    Fix: "…targets mostly in January and February but present in every month. Right: a step curve of the share of targets farther than a given number of days from every input, falling from 100% at zero days to 34% at the dashed 60-day line."

13. **sec/6_results.tex:45** (Fig. 3 \Description): "the three cloudy inputs".
    Source: in row 3, the third input is labelled 0% cloud.
    Fix: "the three inputs".

14. **sec/3_protocol.tex:80**: "which would be infinite if targets were among the inputs".
    Source: the subjunctive now suggests that the targets were not among the inputs. The point of the sentence, that the omission is consistent with target leakage, is lost.
    Fix: "…which is infinite whenever the target is among the inputs, as under the default sampler; other cloud masks or the tie-break (iv) could also explain the gap."

15. **sec/7_conclusion.tex:36**: the recommendations cite properties (i)–(iv) and (vi) but leave out (v).
    Fix: add "exclude the three duplicated test ROIs from training (v)".

16. **sec/6_results.tex:121–122** and **sec/0_abstract.tex:10**: "growing-season dates".
    Source: the count is right (1,247 of 1,275 targets fall in April–September; `kdd.far_scope`). For the Mediterranean and desert far ROIs (Africa 2017/140 in Morocco, the Mojave), summer is the dry season. 83% of these targets are in Europe or Turkey, so the description mostly holds.
    Fix (optional): in the body, write "April–September dates, mostly the growing season".

17. **sec/2_related.tex:21**: NDVI is not defined, and KDD readers may not know it.
    Fix: "normalised difference vegetation index (NDVI)".

18. **sec/5_setup.tex:21**: the backbone of the evaluation LPIPS is no longer stated. The old text said AlexNet; 4_method.tex:100 now names AlexNet only for the loss.
    Fix: "LPIPS (AlexNet) takes B4, B3 and B2…".

19. **sec/7_conclusion.tex:19**: "involves no personal data, human subjects or consent". A study cannot "involve no consent".
    Fix: "…no personal data or human subjects, so no consent was needed."

20. **paper_kdd/main.pdf is stale**: it was built at 21:18, and the abstract was edited at 21:19. The PDF still shows the older, ungrammatical abstract sentence ("we give a four-band SAR–optical network that otherwise sees only a composite of the inputs the individual dates…"). Rebuild before sharing. This is the only difference from a fresh build.

## Checked and correct (no action needed)

- **Abstract and conclusion numbers:** 32% (1,196/3,716); "a third" (34.3%); 1.0–1.8 dB (1.04 / 1.76); 2.4–3.2 dB (2.37 / 3.19); "half or more" (1.72/3.19 = 54%, 1.74/2.37 = 74%); third vs none (34.4% / 0%); targets in every month.
- **Far-target scope:** 1,247 of 1,275 in April–September; 83% in Europe or Turkey; 4 southern patches (Africa 2017/32: 1, America 1970/132: 3).
- **Best-validation and composite-share numbers:** best-validation far 2.4 [0.7, 3.8], p = 0.008; "three quarters" (0.735).
- **Land cover:** 539 + 736 = 1,275 patches; 21.0 / 26.8 dB; 5.8 [3.6, 7.0]; 4.2 dB best-validation; 4.7 dB without Europe 1970/20; 1.0 → 6.6 dB across the tree-cover bins; non-tree 1.3 dB, p = 0.03; near grassland −2.7 dB, p = 0.02, the only significant near class. The forest effect holds within every ROI that has both tree-dominated and other far patches, so it is not a regional artefact.
- **Table 2 best-validation rows:** all seven metrics match `kdd.bestval`. Also correct: +0.10 dB, p = 0.91; SSIM 0.830 vs 0.833; 6/13 ROIs ahead and a median of −0.16 (Table 4); LPIPS better on 11 ROIs, SAM on 9.
- **Marmara pooling and ROI locations:** p = 0.03 (`marmara_pooled`). Coordinates 41.24°N 28.89°E and 40.44°N 28.70°E are on either side of the Sea of Marmara, about 90 km apart.
- **Ablation footnote:** the stacked model has `date_conditioning: true` and target-day channels (`concat_features`), and the non-starred rows are epoch-100 runs (`*_official_final`). The probe numbers (29.13, 18.2, 22.1, 0.79 dB with p = 0.009 on 10/13 ROIs, −12.8 dB, 0.14 dB) and the step counts (29.07 / 29.10 / 28.83) are also correct.
- **Appendix:** 238–345 patches per ROI, 3,716 in all; the manifest columns match the description.
- **Dataset facts in Sec. 3:** 53 ROIs sampled at random, about 40×40 km each; 30 pairs evenly spaced over 2018, no more than two weeks apart; every image inspected manually; 40/13 train/test split, with no official validation split. All match arXiv 2201.09613.
- **Citations:** the new references (Pipia 2019, Zhao 2020, Garioud 2021, Meyer & Pebesma 2021, CloudSEN12, WorldCover v100) exist and support the sentences they are attached to.
- **Build:** no undefined references or citations in the final pass; 11 pages, with References starting on p. 8, inside the 8-page limit.

Verdict: two factual errors need fixing (the tree-dominated far-patch ROI count and the seed gaps in the Table 2 caption), along with one regressed abstract qualifier, two overstated claims and small caption and Description mismatches; every other number in the edited text matches its source.
