# Round 7: objective mistakes (proceedings-chair and copy-edit pass)

Scope: what is wrong as printed. This pass covers numbers, internal consistency, references, compile and layout, the bibliography, the template and anonymity, and grammar that changes meaning. Science and prose style are out of scope. No repo file was edited; this report is the only new file.

## How it was checked

- **PDF.** The review build at `scratchpad/r7rev/main.pdf` and its page renders. "p.X l.Y" below is the ruler number in that build.
- **Scratch build.** `scratchpad/r7/mistakes/build/` is the sources with `\renewcommand{\TODO}[1]{}\hfuzz=0.5pt\hbadness=2000\vbadness=2000\vfuzz=0.5pt` inserted before `\begin{document}`, compiled with `tectonic`. Its `pdftotext` output is identical to the review build's.
  - A second copy, `build_default/`, is the sources exactly as committed (TODO boxes visible).
- **Numbers.** Every number in the text, tables, captions and figure labels was compared with `paper/numbers.json`. Numbers that have no key there were recomputed by my own scripts in `scratchpad/r7/mistakes/`:
  - `protocol_check.py`: from the manifests, `roi_location.csv` and the per-patch CSVs;
  - `fig3_check.py`: the Fig. 3 patch facts;
  - `abl_check.py`: the ablation p-values, using the same `boot`/`signflip` code as `scripts/paper_tables.py`;
  - `misc_check.py`: the per-ROI scores of all three released models, and SSIM with one ROI left out.
- **Code and configs.** Hyperparameters were checked against `configs/default.yaml`, `configs/sen12mscrts*.yaml`, `scripts/slurm/02_train_ts.slurm`, `train/train_bridge.py`, `models/bridge/*.py`, `models/backbone/temporal.py`, `models/backbone/unet.py`, `data/sen12mscrts_dataset.py`, `scripts/precompute_ts_clouds.py`, `scripts/roi_diagnostics.py` and `scripts/protocol_manifest.py`.

## What is clean

- **Compile.**
  - No overfull boxes, even at `\hfuzz=0.5pt`.
  - No underfull `\vbox` at `\vbadness=2000`.
  - No undefined references or citations, no multiply defined labels, and no hyperref warnings.
  - The only other warning comes from `lineno.sty:296` (an invalid UTF-8 byte in the package source). It is harmless.
- **Fonts.** `pdffonts` shows every font embedded and no Type 3 font. The figures use TrueType Times (TimesNewRomanPSMT).
- **Page limit.** The main text ends at p.8 l.547 (right column), and References start at p.8 l.548. That is within the 8-page limit with roughly 8 to 9 lines of slack in that column. This is much more than in round 6, when References started on p.9.
- **Floats.**
  - Every float appears on or after the page that first cites it, except Table 2 and Table 5:
    - Table 2 is cited on p.3 and printed at the top of p.5.
    - Table 5 is printed on p.7 and first cited on p.8.
  - Both placements are acceptable.
- **Cross-references.** Every `\cref` points to the right section, table, figure or equation:
  - Eq. (2) is cited for the clear-fraction bias and Eq. (3) for the loss weights.
  - "Secs. 4 and 6.3", "Sec. 6.2", "Sec. 5" and "Sec. 4.2" all match.
- **Tables.**
  - Every cell of Tables 1 to 5 matches `numbers.json` after rounding.
  - In Table 3, $p{=}0.125$ prints as 0.13, which is the script's documented half-up rule.
  - The bold in Table 2 marks the true best in every column.
  - Table 4 latitudes, Far, Never and Snow agree with `per_roi`.
- **Template.** Review mode is on, with line numbers, the "CVPR 2027 Submission. CONFIDENTIAL REVIEW COPY" header and "Anonymous CVPR submission".
- **Anonymity.**
  - `pdfinfo` shows no Author, Title or Subject.
  - A scan of all decompressed PDF streams finds no user name, path, cluster or node name. The only Creator strings are "LaTeX with hyperref" and Matplotlib.
  - The `paper/` sources also contain no identifying string.
- **Bibliography.**
  - All 40 entries are cited, and all 40 are printed.
  - Capitalisation of proper nouns and acronyms survives the bst's sentence-casing in every title (Sentinel-2, MODIS, Terra, Aqua, Landsat, SAR, U-Net, Mamba, Schrödinger, and so on).
  - The EMRDM pages (17851–17861, CVPR 2025) were confirmed on the CVF listing.
  - I could not confirm the UnCRtainTS pages (2086–2096) or the AllClear pages (53571–53597): CVF and dblp refused automated access. Both entries are taken on trust from the `refs.bib` header ("verified 2026-12-26").

---

## A. Number trace

### A1. In `numbers.json` and correct (spot list of the less obvious ones)

- **Rounding.**
  - 32% / 1,196 is 0.3219 × 3716 = 1196.0.
  - 34% / 16% / median 15 d.
  - 448 (12%), 46, 23, 297/448 = 66%, 94%, 1,389.
  - 37.4 / 26.2.
  - 28.42 / 27.89, a 0.53 dB shift, equal to the overall difference of 0.5347.
  - Max ROI difference 4.9 dB.
  - 1.0 to 1.9 dB against 0.4 to 0.7 dB (`legacy_minus_official`).
  - 28.98 / 27.54.
  - 73% (`target_is_earliest_tie`).
  - At most 0.03 dB: the largest change is 0.033, on far targets.
- **Steps.** 29.07 / 29.10 / 28.83 for 1 / 3 / 10 steps.
- **Seeds and checkpoints.**
  - The seed PSNR gaps are 0.08 and 0.28.
  - The two-seed means (29.097 + 28.817)/2 = 28.96 and (27.236 + 27.160)/2 = 27.20 match Table 2.
  - 69% / 24% (`paste_D30_r0` pasted fractions).
  - 27.94 / 27.72 for the seed-1 best-validation checkpoints.
  - 1.71 [1.12, 2.30] (`ckpt.alpha05_gain`).
- **Main and released-model comparisons.**
  - 1.76 [1.22, 2.29], $p{<}0.001$, 13 ROIs, 78%.
  - SSIM / SAM / LPIPS win on 13 / 13 / 12 ROIs.
  - 1.04 with best-validation checkpoints.
  - Leave-one-out range −0.15 to +0.93.
  - SAM 9, SSIM 4 and LPIPS 11 ROIs; U-TAE $p{=}0.04$, SSIM and LPIPS on 13 / 13.
  - 37.4 against 33.6.
- **Stratified results.**
  - 18.1 / 16.8 / 26.1 / 23.9 dB.
  - 313 of 315 targets.
  - On snowy targets the least cloudy input beats UnCRtainTS by 1.04 and the temporal network by 1.30.
  - 32 snowy targets in one ROI.
  - About 3 dB on far targets; the far leave-one-out range is 2.28 to 3.57; without snow 2.41, $p{=}0.012$.
  - The composite network leads UnCRtainTS by 1.72 on 8 of 8 far ROIs (54% of 3.19).
  - 10 of 12 ROIs, $p{=}0.09$.
  - 898 fully observed patches; nearest clear pixel 32.30 against 30.60 (1.7); ahead on 4 of 13 ROIs.
  - 32.13; +0.19.
- **Probes and attention.**
  - 29.13 / 29.10.
  - SAR mean: −0.79, $p{=}0.009$, 10 ROIs.
  - 18.2 / 22.1 / 12.8.
  - Attention shares 95% / 7%; 43% / 44% / 43%.
  - Masked mean: −0.14, $p{=}0.005$, 10 ROIs, mostly on near targets (−0.185 near against −0.048 far).
- **Marmara pooling.** $p{=}0.03$.

### A2. Not in `numbers.json`, recomputed here and correct

| Claim (file:line) | Recomputed |
|---|---|
| 10% of targets have some masked cloud (sec/3_protocol.tex:33) | 10.3%, manifest |
| 85% of patches tied, median eight (3_protocol:59) | 84.96%, median 8 |
| "different target for 60%" (3_protocol:62, Table 1 iv) | 60.04% under both protocols, `test_manifest*.csv` |
| Europe 1970/20 targets "mostly from April and May" (6_results:115) | 255 of 315 (Jan 59, Apr 94, May 161, Aug 1) |
| Marmara ROIs "90 km apart" (Table 3 caption) | 90.3 km (haversine, `roi_location.csv`) |
| Balkan / Mojave / northern Queensland / two at 34°S | 43.86N 19.97E; 34.67N 116.80W; 18.41S 144.37E; Africa 2017/32 and America 1970/132 |
| $p{=}0.08$, attention against stacking on far targets (6_results:147) | 0.077 |
| $p{=}0.008$ and $0.03$, near-target gain at epoch 100 (6_results:150) | 0.0081 (no-doy row), 0.0305 (seed-1 epoch 100) |
| "neither far-target difference is significant" | $p{=}0.154$ and $0.131$ |
| Higher mean SSIM "also comes from Europe 1970/20" (6_results:53) | +0.0127 overall, −0.0064 without that ROI |
| Fig. 3: 40 d, June target, 35 d, 15 / 145 / 10 d, 84th / 93rd / 14th percentiles, PSNR and LPIPS labels | Test indices 1364 / 3406 / 393. Percentiles are 83.5 / 92.7 / 13.5 from the seed-1 gain |
| Fig. 2: 22% / 99% / 100% | Same patch as Fig. 3 row 1 |
| 129.4 / 1.4 / 128 / 1.3 / 0.6 M; "100 to 220 times" | `PARAMS`: ratios run from 101 (128.05 / 1.263) to 225 (129.44 / 0.576) |
| Hyperparameters (Secs. 4 and 5) | All match the code. Notes: AMP is off below compute capability 8, so training is FP32 on a V100. Batch size is 2 × 4 accumulation, giving an effective 8. Date periods run from 2 years to 5.7 d. Heads are channels / 64 = 1 / 2 / 4. Floor $10^{-4}$ gives −9.21. |
| Snow index (3_protocol:52) | `roi_diagnostics.py:48-49` |
| "half of all test input dates are masked completely" (7_conclusion:10) | 48.3% (manifest `input_coverage` ≥ 1). See B5. |

### A3. Untraceable in the repository (taken on trust)

- Already known:
  - "about nine days" of training;
  - seed-1 best-validation epochs 10 and 44;
  - "59 of 64" in the visual mask audit;
  - the published 27.84 / 27.05 dB.
- Also untraceable:
  - "35 for training" of the 53 ROIs. The 5 validation and 13 test tiles are in `data/sen12mscrts_dataset.py:84-93`.
  - External facts: the "32×32 max-pooled map" in UnCRtainTS (sec/2_related.tex:16), "every five days", "two thirds of the globe", and "30 … acquisitions".
  - The UnCRtainTS sampler comment quoted in (iv). There is no UnCRtainTS code in the repo.

---

## B. Findings

Severity: **error** = wrong as printed; **inconsistency** = two places disagree, or a claim disagrees with the data; **nit** = minor.

**B1. sec/6_results.tex:39** (p.6 l.376–377)
- Quote: "All learned models outperform the three trivial baselines on average."
- Problem: this is true for overall PSNR, never-observed PSNR, RMSE, SSIM and SAM, but Table 2 contradicts it in two columns:
  - **LPIPS:** U-TAE (0.299) and UnCRtainTS-$L_2$ (0.297) are worse than the least cloudy input (0.282) and the nearest-clear-pixel baseline (0.287).
  - **Observed PSNR:** the composite network (27.22) is below the composite $x_1$ (27.27).
- Fix: "All learned models outperform the three trivial baselines in overall PSNR." Alternatively, "…on average, except in LPIPS (U-TAE, UnCRtainTS-$L_2$)". The first is length-neutral.
- Severity: inconsistency

**B2. sec/6_results.tex:114** (p.6 l.413–414)
- Quote: "Both released models perform poorly on Europe 1970/20 (Tab. 4)"
- Problems:
  - The paper evaluates three released models (UnCRtainTS, UnCRtainTS-$L_2$, U-TAE; Table 2, sec/5_setup.tex:35), so "both" has no clear referent.
  - Table 4 lists only UnCRtainTS, so it cannot support a claim about a second model.
  - The claim does hold for all three. Europe 1970/20 is the worst ROI for each: UnCRtainTS 18.28, UnCRtainTS-$L_2$ 20.39 and U-TAE 21.05 dB, against 26.19 dB for the temporal network (`misc_check.py`). The latter two numbers are not in `numbers.json`.
  - An earlier draft quoted U-TAE's 21.1 dB (round 6, B1). The sentence lost its second referent when that number was cut.
- Fix: "All three released models score worst on Europe 1970/20 (UnCRtainTS: Tab. 4)". Alternatively, "UnCRtainTS performs poorly on Europe 1970/20 (Tab. 4)". Add the $L_2$ / U-TAE per-ROI means to `paper_tables.py` if they are quoted.
- Severity: inconsistency

**B3. sec/6_results.tex:47** (p.6 l.386–387)
- Quote: "Sec. 6.3 compares the two networks with matched inputs."
- Problem: "the two networks" are the composite and temporal networks of the preceding sentences, and they never have matched inputs. The matched-input comparison in Sec. 6.3 is stacking against attention (Table 5, rows 3 and 4). The sentence can be read as claiming a temporal-against-composite comparison that does not exist.
- Fix: "Sec. 6.3 separates the extra inputs from the attention." This is the same length.
- Severity: nit

**B4. sec/7_conclusion.tex:10** (p.8 l.516–518)
- Quote: "half of all test input dates are masked completely, and of 64 sampled at random, 59 show cloud or haze…"
- Problem: "of 64 sampled at random" can be read as 64 random input dates of any kind. The audit (`scripts/mask_audit.py`) sampled 64 of the **fully masked** dates.
- Fix: "and of 64 such dates sampled at random, …". This adds one word.
- Severity: nit

**B5. sec/7_conclusion.tex:10** (p.8 l.516), "half of all test input dates are masked completely"
- Problem: the two counts in the repo disagree slightly, although both round to "half":
  - the manifest gives 48.3% (`input_coverage` ≥ 1.0, 11,148 dates, our protocol);
  - the mask audit gives 49.6% (dataloader masks, per the project notes).
- Fix: none needed for the wording. If an exact figure is ever quoted, state which mask it is computed from.
- Severity: nit

**B6. paper/README.md:13** ("All numbers in the text come from `numbers.json`")
- Problem: the README claim is false for the numbers in A2. These have no key in `numbers.json`:
  - the ablation $p$-values 0.08 / 0.008 / 0.03 and the "not significant" far-target tests (sec/6_results.tex:147, :150);
  - 10%, 85%, median eight and 60% (sec/3_protocol.tex);
  - "April and May";
  - "half";
  - the Marmara distance.

  All of these are correct as printed. They are simply not regenerated, so a rerun of `paper_tables.py` would not catch them going stale.
- Fix: add keys for them to `scripts/paper_tables.py`. The ablation comparisons need only two more `boot`/`signflip` calls, against `ts_temporal_nodoy_official_final` and `ts_temporal_a08_official_s1_final`.
- Severity: nit

**B7. sec/2_related.tex:12** (p.2 l.091–092)
- Quote: printed as "and CT- / GAN and PMAA"
- Problems:
  - TeX hyphenates CTGAN at the line end, and it reads as "CT-GAN", which is not the model's name.
  - Other model names are also split at line ends: "UnCR-/tainTS" (p.3 l.130–131, p.7 l.434–435) and "Un-/CRtainTS" (p.8 l.507–508). Those do not create a different-looking name.
- Fix: `\mbox{CTGAN}`. Optionally add `\hyphenation{UnCRtainTS}` (no break points) in the preamble.
- Severity: nit

**B8. sec/1_intro.tex:40** (p.1 l.066 → p.2 l.067)
- Problem: the first contribution bullet breaks across the page with a hyphen ("repro-" / "duction, and provide frozen test dates (Sec. 3)."). This leaves a one-line widow at the top of p.2's left column.
- Fix: none needed for review. If the text above moves, recheck it; a `\linebreak` or a one-word rewording in the bullet fixes it.
- Severity: nit

**B9. preamble.tex:32 and sec/5_setup.tex:65, sec/6_results.tex:167, sec/7_conclusion.tex:16**
- Problem: `\renewcommand{\TODO}[1]{}` is still commented out. A plain `tectonic main.tex` of the sources as committed therefore prints three red "[TODO: …]" boxes, on p.6, p.8 and p.8. It also pushes the References to the top of p.9. The main text still fits in 8 pages.
- Fix: uncomment the line, or delete the three `\TODO`s, before submission. This is tracked in the README checklist.
- Severity: nit (pre-submission)

### Carried over from round 6, still open

**B10. Underfull `\hbox`** (round 6, F1)
- Where:
  - sec/1_intro.tex:23 (p.1 l.034, "Multi-temporal models such as U-TAE [26], U-", badness 5832; the line is visibly loose);
  - sec/3_protocol.tex:70–73 (p.3 l.189–190, "(vi) Published scores. The released UnCRtainTS", badness 2310 and 2781);
  - bibliography [5] (p.9 l.570), [22] (l.647), [23] (l.653) and [35] (p.10 l.714), badness 2158 to 2922.
- In [40] (refs.bib:316-321, p.10 l.740–743) the URL line has badness 10000. It prints as "https : / / medium . com / sentinel - hub / improving - …" with gaps around every separator, because of `\Urlmuskip=0mu plus 1mu` in `cvpr.sty`.
- Fix: reword the two body lines. For [40], add `\Urlmuskip=0mu` locally, or let the URL start on its own line.
- Severity: nit

**B11. sec/5_setup.tex:37** (p.5 l.321–322; round 6, C10)
- Quote: "They differ from our networks in ways …: they … receive neither cloud masks nor the target date"
- Problem: the composite network receives no target date either (Table 2, Date ✗).
- Fix: "…receive no cloud masks (and, unlike the temporal network, no target date)", or rely on Table 2.
- Severity: nit

**B12. Notation** (sec/4_method.tex, Fig. 2; round 6, C14)
- Problem: several letters are reused:
  - $N$ is the number of steps (:29) and "N: NAFBlock" in Fig. 2;
  - $T$ is the number of dates and "T: attention" in Fig. 2;
  - $W$ is the loss weight map (:82) and $W_Q, W_K, W_V, W_O, W_e$ are matrices (:57–60);
  - $p$ is a pixel (:55–63) and a $p$-value (Secs. 5 and 6);
  - also $d$, in $d_h$ (head width) and $\Delta d^k$ (date offset).
- Fix: optional.
- Severity: nit

**B13. figures/method.tex:37, :86** (Fig. 2; round 6, E2)
- Problems:
  - The `\scriptsize` formulas ($x_t=(1-\alpha_t)x_0+\alpha_t x_1$ and $f_\theta(x_t,t,c)\to\hat x_0$) print their subscripts at 5 pt (CMR5 / CMMI5 in `pdffonts`).
  - The figure still draws no SAR or mask arrow into the date encoder, and no $x_1$ / $M$ arrow into the U-Net, although both are listed as inputs.
- Fix: optional; set the two formula labels in `\footnotesize`.
- Severity: nit

**B14. refs.bib:324** (`kruse1993sam`; round 6, H2)
- Problem: given names are initials only, whereas every other entry spells them out. The RSE record itself uses initials, so this is a consistency nit only.
- Severity: nit

**B15. main.tex:24, :40–41** (round 6, I1)
- Quote: `\def\paperID{*****}`, `\author{Anonymous EarthVision submission\\ Paper ID \paperID}`
- Problem: the 2027 `cvpr.sty` prints neither in review mode. The PDF shows "Anonymous CVPR submission" and no paper ID anywhere.
- Fix: if EarthVision requires the ID on the PDF, add it to the header. Otherwise drop the dead text.
- Severity: nit

**B16. paper/README.md:38** (round 6, I2)
- Problem: "Confirm the S1 band order (VV, VH)" is still unchecked. It affects sec/4_method.tex:6 and the Fig. 3 caption ("SAR: VV, mean, VH").
- Severity: nit

---

## C. Status of round-6 items

| Item | Status |
|---|---|
| A1 parameter ratio | Fixed: "100 to 220" (ratios 101 to 225) |
| A2 snow definition | Fixed: "clear on at least 5% of the patch". The Table 4 caption now gives the threshold |
| A3 "also changes the inputs" | Fixed: "can also change" |
| A4 Fig. 3 "100% cloud" | Fixed: row 3, Input 2 now reads 99% |
| A5 $p{\le}0.03$ | Fixed: "$p{=}0.008$ and $0.03$" |
| C1 Table 2 Mask/Date | Fixed: caption defines Mask as "used, to build the composite or as input"; trivial rows have ✓/✗ |
| C2 conclusion "attention … 1.8 dB" | Fixed: "Giving a SAR–optical network the individual dates helps on every test ROI" |
| C3 "our model" | Fixed in the abstract and Sec. 6.1. "our per-patch gain" remains in the Fig. 3 caption, where the caption fixes the network |
| C4 names before definition | Fixed: both are defined in the intro (sec/1_intro.tex:34) |
| C5 Table 1 (vi) bands | Fixed: "(13 bands)" |
| C6 Fig. 1(b) protocol | Fixed |
| C7 "every NAFBlock" | Fixed: "of the U-Net" |
| C8 "C×C attention map" | Fixed: "channel cross-attention" |
| C9 "all metrics … four bands" | Fixed |
| C10 "neither cloud masks nor the target date" | **Open** (B11) |
| C11 β=0.5 run | Fixed: "(seed 42)" and "(β=0.8)" |
| C12 "every subset of Tab. 3" | Fixed: Table 3 caption explains Δ minus the last column |
| C13 "no optical input shows" | Fixed: "show only partly or not at all" |
| C14 notation | **Open** (B12) |
| C15 sign conventions | Fixed (the probe paragraph was rewritten; no mixed-sign interval is left in the text) |
| C16 unreferenced equation labels | Fixed: Eq. (2) and Eq. (3) are now cited |
| C17 Fig. 2 percentages | Fixed: "Percentages: cloud cover of each input." |
| D1 table abbreviations | Fixed: UnCRt., Comp., lat., temp. and the direction of Δ are all defined |
| E1 Fig. 2 bottleneck arrow | Fixed: box moved to x=9.2, so the arrow now meets B.west from outside |
| E2 5 pt maths, missing arrows | **Open** (B13) |
| F1 underfull lines, URL | **Open** (B10). The sec/6_results:49 line is gone, and the other two body lines and five bib lines remain |
| F2 underfull `\vbox` | Not reproduced: no warning at `\vbadness=2000` |
| F3 early "(Tab. 4)" citation | Fixed: removed from the Data paragraph |
| F4 page budget | Resolved: References now start at p.8 l.548, leaving about 8 to 9 lines of slack |
| G1 "Neither model" | Fixed: "Neither UnCRtainTS nor U-TAE" |
| G2 "results … share" | Fixed: "evaluations … and that papers share" |
| H1 "and others" | Fixed: full author lists in [4] and [29] |
| H2 Kruse initials | **Open** (B14) |
| H3 L-TAE venue pattern | Fixed: "Proceedings of the ECML PKDD Workshop …" |
| I1 dead `\author` / `\paperID` | **Open** (B15) |
| I2 VV/VH order | **Open** (B16) |

In summary, 29 of the 36 round-6 items are fixed or resolved and 7 remain open, all of them nits. No round-6 error is still open.

## Counts (this round)

- **error:** 0
- **inconsistency:** 2 (B1, B2)
- **nit:** 14:
  - new: B3 to B9;
  - carried over from round 6: B10 to B16.
- **Total:** 16
