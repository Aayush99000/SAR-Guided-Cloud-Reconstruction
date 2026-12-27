# Round 6: objective mistakes (proceedings-chair and copy-edit pass on the rewrite)

Scope: what is wrong as printed. Covers numbers, internal consistency, tables, figures, the compile log, grammar that changes meaning, the bibliography and anonymity. Science and prose style are out of scope. PROBEC and the `\TODO` boxes are ignored. No file under `paper/` or `scripts/` was edited; this report is the only new file.

## How it was checked

- **Builds.** All in `/private/tmp/claude-501/s/982523937841/scratchpad/`:
  - `r6m/` is the paper as it is, with the TODO boxes visible.
  - `r6diag2/` adds `\renewcommand{\TODO}[1]{}\hfuzz=0.1pt\hbadness=2000\vbadness=2000\vfuzz=0.1pt\DeactivateWarningFilters`.
  - `r6slack1..4/` add 1 to 4 filler lines to the end of Sec. 8, to measure how much room is left.
- **Line numbers.** "p.X l.Y" is the ruler number in the as-is build. Pages 1 to 6 (up to l.369) are identical in both builds. After that, the TODO-free build runs a few lines lower.
- **Numbers.** Every number in the prose, captions, figure labels and Tables 1 to 5 was compared with `numbers.json`. Numbers that have no key there were recomputed from `results/protocol/test_manifest*.csv`, `snow_per_patch.csv`, `roi_location.csv` and the per-patch metric CSVs, using the `boot`/`signflip` code in `scripts/paper_tables.py`. Hyperparameters were checked against `configs/default.yaml`, `train/train_bridge.py` and `models/backbone/*.py`.
- **Figures.** Checked with `pdffonts`, `pdfimages` and `pdftotext`, and by rendering pages at 110 to 600 dpi.
- **What is clean.**
  - No overfull boxes, even at `\hfuzz=0.1pt`.
  - No undefined references or citations.
  - All fonts are embedded, and there is no Type 3 font anywhere (the figures now use TrueType Times).
  - Printed text in the raster figures is at least 6.3 pt:
    - Fig. 1: 7.0 pt.
    - Fig. 3: 6.3 pt overlays, 6.8 pt headers.
    - Fig. 4: 6.4 pt ticks and legend.
  - All 40 cited entries are printed, and no uncited entry is left in `refs.bib`.
  - Finding numbers (i) to (vi) match Table 1, and every cross-reference to them is right ("finding (iii)" = snow, "tie-break (iv)").
  - Every `\cref` points at a section, table or figure that supports the sentence citing it. Two exceptions are listed below (C12, F3).
  - Every cell of Tables 1 to 5 matches `numbers.json` after rounding, and the bold in Table 2 marks the true best in every column.
- **Page budget.** With the TODOs hidden, the text ends at p.8 l.557, and References start on p.9. One extra line still fits; a second goes onto p.9 (tested with filler lines). Fixes below that would add a line are marked **[+1 line]**.

Severity: **error** = wrong as printed; **inconsistency** = two places disagree, or a claim disagrees with the data; **nit** = minor.

---

## A. Numbers that are wrong

**A1. sec/5_setup.tex:37** (p.5 l.322)
- Quote: "and have 100 to 200 times fewer parameters"
- Problem: the actual ratios run from 101 to 225 (from `PARAMS` in `scripts/paper_tables.py:44`):
  - composite network / U-TAE: 128.05 / 1.263 = 101;
  - temporal network / UnCRtainTS: 129.44 / 0.578 = 224;
  - temporal network / UnCRtainTS-$L_2$: 129.44 / 0.576 = 225.

  Even from the rounded Table 2 values, 129 / 0.6 = 215. The main comparator, UnCRtainTS, has 224 times fewer parameters, which is well outside "200".
- Fix: "and have 100 to 220 times fewer parameters". This costs no line.
- Severity: **error**

**A2. sec/3_protocol.tex:52** (p.3 l.161–162)
- Quote: "at least one input shows snow on at least 5% of the pixels that the cloud mask calls clear"
- Problem: as written, the denominator is the mask-clear pixels. The 448 patches were counted with a different definition: snow pixels that are also mask-clear, as a fraction of the **whole patch**. See `scripts/roi_diagnostics.py:77-78` ("as a fraction of the patch") and `scripts/paper_tables.py:181` (`max_input_clear_snow >= 0.05`).
- Fix: "at least one input has snow that the cloud mask calls clear on at least 5% of the patch". This is about the same length.
- Also: the Table 4 caption, "Snow: % of patches with snow on clear input pixels" (sec/6_results.tex:82), omits the 5% threshold (nit).
- Severity: **error**

**A3. sec/3_protocol.tex:63** (p.3 l.178)
- Quote: "Under our protocol, where a different target also changes the inputs"
- Problem: this reads as if every change of target also changes the inputs. In the manifests, the target differs on 60.0% of patches but the inputs differ on only 10.9% (405 patches) under our protocol.
- Fix: "where a different target can also change the inputs". This is the same length.
- Severity: inconsistency

**A4. figures/qualitative.pdf**, Fig. 3 row 3, "Input 2" (p.7)
- Quote: "100% cloud"
- Problem: the manifest gives this date (africa/ROIs2017/32/p123, test index 393) a cover of 0.99992. The script's own rule (`scripts/paper_qualitative.py:66-67`, "never round a partly clear date up to 100%") would print "99% cloud". The tile visibly shows ground through haze. Either the tile's `00393_cloud_cover.txt` differs from the manifest, or the PDF predates the rule.
- Fix: regenerate the figure, or check the tile's cover file.
- Severity: nit

**A5. sec/6_results.tex:147** (p.8 l.489)
- Quote: "(1.43 and 1.82 dB, $p{\le}0.03$)"
- Problem: the seed-1 p-value is 0.0305 (recomputed), which is not ≤ 0.03. It only rounds to 0.03.
- Fix: "($p{=}0.008$ and $0.03$)" or "$p{\le}0.031$".
- Severity: nit

## B. Numbers not in numbers.json

**B1. Traced to repository files and correct** (none of these has a `numbers.json` key):
- 10% of targets with masked cloud (10.3%, manifest).
- 85% of patches tied, "median: eight" (84.96%, median 8, manifest).
- "different target for 60%" (60.04%, manifest; it equals `l2_uprot_other_targets.patches_changed`).
- Europe 1970/20 targets "mostly from April and May" (255 of 315).
- "half of all test input dates are masked completely" (48.3% of 11,148 input dates, manifest).
- U-TAE 21.1 dB on Europe 1970/20 (21.05, CSV).
- $p{=}0.08$ for attention against stacking on far targets (0.077).
- Re-run of the ablation:
  - 1.43 / 1.82 dB (1.427 / 1.817);
  - −0.37 / −1.08 dB;
  - $p{\ge}0.13$ (0.154 / 0.131).
- "its higher mean [SSIM] depends on Europe 1970/20": leaving out that ROI turns the SSIM lead into −0.0064.
- Fig. 3 details:
  - 84th / 93rd / 14th percentiles (83.5 / 92.7 / 13.5, from the seed-1 gain);
  - 40 d, June target, 35 d;
  - row labels 15 / 145 / 10 d;
  - PSNR and LPIPS overlays.
- Fig. 2 labels 22% / 99% / 100% (the same patch as Fig. 3 row 1).
- Parameter counts 129.4 / 1.4 / 128 / 1.3 / 0.6 M (from the `PARAMS` constant).
- Geography (`roi_location.csv`): Balkan, Mojave, Queensland, two ROIs at 34°S, Marmara pair 89 km apart.
- Implementation details (`configs/default.yaml`, `train/train_bridge.py:569-570`, `models/backbone/unet.py:354`):
  - learning rate, weight decay, warm-up, batch size 8, clipping, dropout;
  - EMA 0.9999, validation every 2 epochs with 5 steps, $t\sim\mathcal U[0.02,1]$, $\sigma{=}3$, $\lambda{=}0.1$;
  - FP32 on a V100 (AMP is disabled below compute capability 8);
  - 1/2/4 heads, date periods of 2 years to 5.7 days.
- Exclusion check: excluding the 76 cloudy targets moves the headline differences by at most 0.033 dB (`target_cloudy`), so "at most 0.03 dB" holds.

**B2. Not traceable in the repository** (taken on trust):
- Published 27.84 dB (UnCRtainTS) and 27.05 dB (U-TAE). These match the verified notes from the papers, but nothing in the repo records them.
- Seed-1 best-validation epochs 10 and 44.
- "about nine days" of training.
- The visual mask audit, "of 64 sampled at random, 59 … and five …". No results file is in `results/`.
- "35 for training" of the 53 ROIs. The 13 test and 5 validation tiles are confirmed in `data/sen12mscrts_dataset.py:84-93`.
- External facts: "30 … acquisitions", the s2cloudless settings, "two thirds of the globe".

## C. Internal consistency

**C1. sec/5_setup.tex:17** (Table 2 caption) **and tables/main.tex:1-3, 9** (from `scripts/paper_tables.py:244-246`)
- Quote: "*Mask*, *Date*: use of cloud masks and of the target date." The composite network row shows Mask = ✓.
- Problems:
  - Sec. 4.3 (sec/4_method.tex:45) defines the composite network as "without the mask input". Table 5 row 2 adds a "+ cloud-mask input" to it, and Sec. 6.3 says "Adding the composite's cloud mask as an input". A reader therefore sees ✓ in Table 2 and "no mask input" everywhere else.
  - The trivial rows print "–", which the caption never defines. The nearest-clear-pixel baseline does use the cloud masks and the target date (it picks the clear input nearest in time to the target).
- Fix, either:
  - (a) keep ✓ and write "*Mask*, *Date*: use of cloud masks (composite network: only through $x_1$) and of the target date; –: no learning" **[+1 line, full-width caption]**; or
  - (b) redefine the column as "cloud-mask input". Then set the composite network to ✗ in `INFO`, and replace "–" for the trivial rows with ✓/✗ values.
- Severity: inconsistency

**C2. sec/7_conclusion.tex:21** (p.8 l.553–554)
- Quote: "per-pixel temporal attention improves a SAR–optical network by 1.8 dB"
- Problem: the 1.8 dB is the gap between the temporal and composite networks. Sec. 4.3 says these differ by the mask input, the temporal branch and the date conditioning. Table 5 attributes only 1.10 dB to attention over stacking. The abstract (sec/0_abstract.tex:6-7) attributes the gain correctly.
- Fix: "adding the individual dates improves a SAR–optical network by 1.8 dB". This is the same length, which matters because this line is at the foot of p.8.
- Severity: inconsistency

**C3. sec/0_abstract.tex:9** (p.1 l.019)
- Quote: "our model does not differ significantly from UnCRtainTS overall"
- Problem: this is a third name for the temporal network, against the rule of using only "temporal network" and "composite network". Related possessives that leave open which of the two networks is meant:
  - sec/6_results.tex:51 "Our spectral angle … our SSIM", :53 "Our LPIPS";
  - :59 "our output";
  - the Fig. 3 caption, "our per-patch gain".
- Fix: "the resulting network does not differ …" in the abstract. In Sec. 6.1 use "the temporal network's …" where space allows.
- Severity: inconsistency

**C4. Model names used before they are defined**
- Where: "Our composite network follows the design of DB-CR" (sec/2_related.tex:7, p.2 l.084), the Fig. 2 caption "Overview of the temporal network" (p.2), and "our temporal network" (sec/3_protocol.tex:64, p.3 l.182).
- Problem: both terms are defined only in Sec. 4.3.
- Fix: name both networks at sec/1_intro.tex:33 ("… the *temporal network* …, built on a *composite network* that sees only a composite").
- Severity: nit

**C5. sec/3_protocol.tex:17** (Table 1, row vi)
- Quote: "UnCRtainTS 28.98 vs. 27.84 dB"
- Problem: this is the 13-band score, but the cell does not say so. Table 2 prints 29.85 dB for UnCRtainTS under the original sampling (4 bands).
- Fix: "UnCRtainTS 28.98 vs. 27.84 dB (13 bands)". This may cost a line on p.3.
- Severity: nit

**C6. sec/1_intro.tex:12** (Fig. 1 caption)
- Quote: "Test sampling of SEN12MS-CR-TS (3,716 patches) … (b) Share of patches whose target lies more than a given number of days from every input."
- Problem: panel (b) is computed under our protocol (`MO` in `paper_tables.py:658`), so it starts at 100%. Under the standard sampling, 32% of patches have a gap of 0. The 34% and the median of 15 d are the same under both, so only the curve below 15 d differs.
- Fix: add "(target excluded from the inputs)" to (b).
- Severity: nit

**C7. sec/4_method.tex:38** (p.4 l.243)
- Quote: "shifts the features inside every NAFBlock"
- Problem: the next sentence gives a SAR encoder "without time input". The date-encoder NAFBlocks receive $\phi$, not $e$.
- Fix: "inside every NAFBlock of the U-Net".
- Severity: nit

**C8. sec/4_method.tex:41** (p.4 l.248)
- Quote: "(a $C{\times}C$ attention map)"
- Problems:
  - The SAR fusion is multi-head, with 1, 1, 2 and 4 heads per level (`models/backbone/unet.py:261`), so each head's map is $(C/h){\times}(C/h)$.
  - $C$ is never defined.
- Fix: "(attention between channels)".
- Severity: nit

**C9. sec/5_setup.tex:40 vs :42**
- Quote: "All metrics are computed per patch on the four bands …" vs "LPIPS uses AlexNet on B4, B3 and B2"
- Fix: "All metrics except LPIPS …".
- Severity: nit

**C10. sec/5_setup.tex:37**
- Quote: "They differ from our networks in ways …: they … receive neither cloud masks nor the target date"
- Problem: the composite network does not receive the target date either (Table 2, Date ✗).
- Fix: "… receive no cloud masks (and, unlike the temporal network, no target date)", or leave the sentence and rely on Table 2.
- Severity: nit

**C11. sec/5_setup.tex:64** (p.6 l.368–369)
- Quote: "With $\beta{=}0.5$, the temporal network still gains 1.71 dB [1.12, 2.30] over the composite network."
- Problem: two facts are unstated:
  - this is a single seed-42 run (`ckpt.alpha05_gain`), against the two-seed 1.76 elsewhere;
  - the composite network it is compared with was trained with $\beta{=}0.8$, although the previous sentence stresses that the pair differs only in architecture.
- Fix: "With $\beta{=}0.5$ (seed 42, against the $\beta{=}0.8$ composite network), …".
- Severity: nit

**C12. sec/6_results.tex:45** (p.6 l.386)
- Quote: "It is positive in every subset of Tab. 3"
- Problem: Table 3 prints temporal − UnCRtainTS and composite − UnCRtainTS, not the temporal − composite gain. The claim is true (every row's difference of the two columns is between +0.78 and +2.56 dB), but the reader has to subtract.
- Fix: "(the difference of the two $\Delta$ columns of Tab. 3)".
- Severity: nit

**C13. sec/6_results.tex:58** (p.6 l.409–410)
- Quote: "In rows 1 and 2 of Fig. 3, the temporal network draws field boundaries and terrain that no optical input shows"
- Problem: in row 1, Input 1 is labelled 22% cloud, so most of that patch is visible in an input. The claim holds as stated only for row 2 (100 / 100 / 100%), or for the part of row 1 that is cloudy in every input.
- Fix: "… in areas that no optical input shows".
- Severity: nit

**C14. Notation (Sec. 4 and Fig. 2)**
- Problem: several letters are reused:
  - $N$ is the number of steps (sec/4_method.tex:29) and "N: NAFBlock" in Fig. 2;
  - $T$ is the number of dates and "T: per-pixel attention" in Fig. 2;
  - $W$ is the loss weight map (Eq. 3) and $W_Q, W_K, W_V, W_O, W_e$ are matrices (Eq. 2);
  - $p$ is a pixel (Sec. 4.4) and a $p$-value (Secs. 5 and 6).

  The pixel index is also a subscript in $h_p$ and $F^k_{\ell,p}$ but an argument in $\rho^k_\ell(p)$. The date index is now always a superscript, which is fixed since round 5.
- Fix: optional. Call the loss weight map $\Lambda$ or $w_{\text{px}}$, and write $\rho^k_{\ell,p}$.
- Severity: nit

**C15. Sign conventions**
- Quote, sec/6_results.tex:152–155: "lowers PSNR by 0.79 dB [0.33, 1.22] … The loss falls on never-observed pixels (1.12 dB) and is absent on fully observed patches (+0.04 dB) … unaffected (−0.03 dB)"
- Quote, intervals: sec/6_results.tex:136 "\ci{-0.41}{0.95}" vs :142 "\ci{-0.42}{+0.29}", :143, :148
- Problems:
  - In the same paragraph, losses are unsigned while the small changes are signed. Read as a "loss", "+0.04" means the opposite of what it is (a PSNR gain).
  - Mixed-sign intervals are printed with "+" in three places but without it at :136.
- Fix: "(PSNR change +0.04 dB)"; and `\ci{-0.41}{+0.95}`.
- Severity: nit

**C16. sec/4_method.tex:59, :79**
- Problem: the labels `eq:attn` and `eq:loss` are never referenced. Only Eq. (1) is cited.
- Fix: none needed, or drop the labels.
- Severity: nit

**C17. sec/1_intro.tex:19** (Fig. 2 caption)
- Problem: the "22% / 99% / 100%" under "date 1–3" are not explained, although the Fig. 3 caption does say "Labels give cloud cover".
- Fix: add "Percentages: cloud cover." **[+1 line in a full-width caption]**, or label them "22% cloud" in `figures/method.tex:20`.
- Severity: nit

## D. Tables

**D1. sec/6_results.tex:7-9, :74, :79-84** (Tables 3 and 4)
- Problems:
  - "UnCRt." is used in both table headers and defined in neither caption (open since round 5, item 31).
  - "lat." in Table 4 is not defined.
  - The Table 4 caption says "$\Delta$ is computed before rounding" but not its direction (temp. − UnCRt.).
  - The Snow threshold is missing (see A2).
- Fix: in the Table 4 caption, "*UnCRt.*: UnCRtainTS. $\Delta$ = temp. − UnCRt., computed before rounding." In Table 3, "*Comp.*, *UnCRt.*: composite network, UnCRtainTS."
- Severity: nit

(Table 2's Mask/Date columns are covered in C1.)

## E. Figures

**E1. figures/method.tex:53-54** (Fig. 2, p.2, bottleneck)
- Quote: `\node[sq=violet, minimum width=1.3cm, …] (B) at (9.0,-1.25) …;` and `\draw[arr] (S3.east) -- ++(0.14,0) |- (B.west);`
- Problem: the arrow's vertical segment is at x ≈ 8.43 cm, inside the box (B.west = 8.35 cm). The arrow therefore enters the "2×Vim + N" box from inside, and its arrowhead sits on the "2". This is visible at print size.
- Fix: move the box right, e.g. `(B) at (9.2,-1.25)`. Then B.west = 8.55 cm is right of the arrow, and the box still clears D3 vertically. Alternatively, route the arrow as `(S3.south) |- (B.west)` after moving B to the right of S3.
- Severity: **error**

**E2. figures/method.tex:37, :86** (Fig. 2)
- Problem: the maths in the `\scriptsize` labels ($x_t=(1-\alpha_t)x_0+\alpha_t x_1$, $f_\theta(x_t,t,c)\to\hat x_0$) prints its subscripts at 5 pt (CMMI5 and CMR5 in `pdffonts`). Everything else in the figure is at least 7 pt.
- Also carried from round 5 (item 63): the figure draws no SAR or mask arrow into the date encoder, although its label lists them, and no $x_1$/$M$ into the U-Net input (Sec. 4.3).
- Fix: optional. Set the two formula labels in `\footnotesize`.
- Severity: nit

(A4 covers the Fig. 3 cloud label.)

## F. Compile log and layout

**F1. Underfull `\hbox`** (badness > 2000; visibly loose lines)
- Where:
  - sec/1_intro.tex:23 (p.1 l.036, "Multi-temporal models such as U-TAE [26], U-", badness 5832);
  - sec/3_protocol.tex:70–72 (p.3 l.189–191, the "(vi) Published scores" paragraph, badness 2310 and 2781);
  - sec/6_results.tex:49 (p.6 l.392, "Comparison with released models. Against UnCR-", badness 3623);
  - bibliography entries [5], [22], [23], [35] and [40].
- In [40] (refs.bib:319) the URL line has badness 10000: it prints as "https : / / medium . com / sentinel - hub / …" with gaps around every separator.
- Fix: reword the three body lines. For [40], put the URL on its own line or shorten it, e.g. `\url{https://medium.com/sentinel-hub/c09dc5d7cf13}` if that form resolves.
- Severity: nit

**F2. Underfull `\vbox` while `\output` is active** (p.7 badness 4132, p.8 badness 5022)
- Problem: the columns are stretched. This shows as gaps on p.6 (after l.388 and l.405) and on p.8 (before "Limitations." and before "8. Conclusion").
- Fix: none needed for review. This stretch is the paper's only slack (see F4).
- Severity: nit

**F3. sec/3_protocol.tex:28** (p.3 l.125)
- Quote: "The test ROIs span 34°S to 49°N (Tab. 4)"
- Problem: Table 4 is the first table cited (before Tab. 1 at l.146 and Tab. 2 at l.150), but it is numbered 4 and printed on p.6, three pages after this citation. Table 2 is also cited on p.3 and printed on p.5.
- Fix: drop "(Tab. 4)" here, since Table 4 is cited properly in Sec. 6.2. Otherwise, IEEE-style numbering by first citation would require renumbering.
- Severity: nit

**F4. Page budget** (no-TODO build)
- Problem: the text ends at p.8 l.557, and only about one line of slack is left (the filler test fits one extra line; a second goes onto p.9). With the TODO boxes the text runs to p.9 l.564.
- Fix: keep fixes length-neutral. If C1, C5 or C17 are applied, cut a line elsewhere.
- Severity: nit

## G. Grammar that changes meaning

**G1. sec/2_related.tex:17** (p.2 l.106)
- Quote: "Neither model receives cloud masks."
- Problem: three models were just named (U-TAE, U-TILISE, UnCRtainTS), so "neither" does not say which two are meant.
- Fix: "Neither U-TAE nor UnCRtainTS receives cloud masks."
- Severity: nit

**G2. sec/7_conclusion.tex:23** (p.8 l.559–560)
- Quote: "We recommend that results on this benchmark exclude the target from the inputs, share the exact test dates, state the bands used, …"
- Problem: results cannot share dates or state bands.
- Fix: "We recommend that studies on this benchmark …". This is the same length.
- Severity: nit

(A2 and A3 are also wording errors that change the meaning.)

## H. Bibliography

**H1. refs.bib:39, :48** (`drusch2012sentinel2`, `torres2012sentinel1`)
- Quote: "… Carlier, S{\'e}bastien and others"; "… Geudtner, Dirk and others"
- Problem: only [4] and [29] print "et al.". Every other entry lists all authors, including 13 for [22] and 14 for [23]. This is open since round 5, item 72.
- Fix: give the full author lists from the RSE records, or adopt one truncation rule for all entries.
- Severity: inconsistency

**H2. refs.bib:324** (`kruse1993sam`)
- Problem: initials only ("F. A. Kruse, A. B. Lefkoff, …"), while every other entry gives full given names (round 5, item 73).
- Severity: nit

**H3. refs.bib:309** (`garnot2020ltae`)
- Quote: "Advanced Analytics and Learning on Temporal Data (AALTD), ECML-PKDD Workshop"
- Problem: this is the only conference entry without the "Proceedings of the …" pattern used everywhere else.
- Severity: nit

## I. Anonymity and template

What is clean:
- No author, institution, cluster or node names appear; the text says only "two node types of our cluster".
- The only URL is the s2cloudless blog post.
- There are no self-citations and no acknowledgements.
- The PDF info dictionary has no Author, Title or Subject entry.
- Embedded figure PDFs carry only "Matplotlib" as Creator, and the JPEG thumbnails have no EXIF data.
- Compressed streams contain no user name or path; the only hit for "scratch" is the word in "trained from scratch".
- The manifest file was renamed `*_other_node.csv`.

**I1. main.tex:24, :40-41**
- Quote: `\def\paperID{*****}`, `\author{Anonymous EarthVision submission\\ Paper ID \paperID}`
- Problem: the 2027 `cvpr.sty` prints neither in review mode. The PDF reads "Anonymous CVPR submission" and shows no paper ID (open since round 5, item 8).
- Fix: if EarthVision wants the ID on the PDF, add it to the header. Otherwise delete the dead text.
- Severity: nit

**I2. paper/README.md:38** (affects sec/4_method.tex:6 and the Fig. 3 caption, "SAR: VV, mean, VH")
- Problem: "Confirm the S1 band order (VV, VH)" is still unchecked (round 5, item 70).
- Severity: nit

---

## Status of round-5 items

- **Fixed (62 items):** 1, 3, 9, 11, 12, 14 to 30, 32 to 44, 46 to 62, 64 to 69, 71, 74, 76 and 77. Notes on some of these:
  - Eq. 2 fits in the column.
  - The figures use no Type 3 fonts.
  - Notation: $\beta$, $\rho$, $d_h$, $\kappa$/$\nu$, superscript date index.
  - Figure labels: "date 1–3", full ROI names, and a definition of "nearest input".
  - Bibliography: STGAN title, diacritics, the s2cloudless URL, and the stale entries removed.
- **Changed but still wrong:** 13 (parameter ratio). It is now "100 to 200 times", which is A1.
- **Still open:**
  - 4 and 5 (loose lines and columns; F1, F2);
  - 7 (page slack is now about one line; F4);
  - 8 (dead `\author`; I1);
  - 10 (now Table 4; F3);
  - 31 ("UnCRt."; D1);
  - 45 (two unreferenced equation labels; C16);
  - 63 (partly; E2);
  - 70 (I2);
  - 72 (H1);
  - 73 (H2);
  - 75 (partly; H3);
  - 2 and 6 (tooling notes, nothing to fix).

## Counts

- **error:** 3 (A1, A2, E1)
- **inconsistency:** 5 (A3, C1, C2, C3, H1)
- **nit:** 28:
  - A4, A5;
  - C4 to C17;
  - D1;
  - E2;
  - F1 to F4;
  - G1, G2;
  - H2, H3;
  - I1, I2.
- **Total:** 36
