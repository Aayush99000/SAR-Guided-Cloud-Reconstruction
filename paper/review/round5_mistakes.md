# Round 5: objective mistakes (proceedings-chair and copy-edit pass)

Scope: compile log, page limit, CVPR 2027 template and anonymity, internal consistency (numbers, terms, notation, cross-references), language, figures and bibliography. Science and prose style are out of scope. PROBEA/B/C and `\TODO` boxes are ignored.

## How it was checked

- **Builds.** All three used tectonic, in `/private/tmp/claude-501/s/982523937841/scratchpad/`.
  - `mistakes_build/` is the paper as it is.
  - `notodo_build/` adds `\renewcommand{\TODO}[1]{}`.
  - `diag_build/` adds `\hbadness=1000 \vbadness=1000 \hfuzz=0.1pt \vfuzz=0.1pt` and `\DeactivateWarningFilters`. This was needed because `cvpr.sty:40-43` loads `silence` and sets `\hbadness=10000 \vbadness=10000 \hfuzz=30pt \vfuzz=30pt`, which hides every underfull box and every overfull box under 30 pt.
- **Clean results.** There are no undefined references or citations, no missing files, no BibTeX warnings and no font-shape or substitution warnings, even with the filters off. All fonts are embedded. Every table entry (Tables 1-3) and every number quoted in the text that has a `numbers.json` key matches it after rounding.
- **Numbers checked elsewhere.** 85% ties, median 8, 10.3% / 2.0% cloudy targets, 73% earliest tie and Jan-Feb inputs were re-derived from `results/protocol/test_manifest.csv`. Geography (Marmara 90 km apart, Mojave, Balkans, Queensland) was checked against `results/protocol/roi_location.csv`.
- **Numbers that could not be checked** (no key in `numbers.json`):
  - U-TAE 21.1 dB on Europe 1970/20;
  - published U-TAE 27.05 dB;
  - -0.04 dB from the target's own SAR;
  - seed-1 epoch-100 ablation numbers (+1.43 / +1.82, -0.37 / -1.08);
  - parameter counts (0.6 / 1.3 / 129.4 / 1.4 M).

Severity: **error** = wrong or broken as printed; **inconsistency** = two places disagree, or one thing has two names; **nit** = minor.

---

## A. Compile

1. **sec/4_method.tex:52** (Eq. 2, first line; PDF p. 4, l. 285)
   - Quote: `q=W_q\,\mathrm{LN}(h_p),\quad k_k=W_k\,\mathrm{LN}(F^k_{\ell,p}),\quad v_k=W_v\,\mathrm{LN}(F^k_{\ell,p}),\nonumber\\`
   - Problem: overfull `\hbox` of 15.19 pt. The line runs into the column gap, where the right-hand ruler numbers sit. `cvpr.sty`'s `\hfuzz=30pt` hides the warning, but it is visible in the PDF.
   - Fix: split the gather into four lines, for example:
     - `q=W_q\,\mathrm{LN}(h_p),\quad k_k=W_k\,\mathrm{LN}(F^k_{\ell,p}),\nonumber\\`
     - `v_k=W_v\,\mathrm{LN}(F^k_{\ell,p}),\qquad a_\varnothing=\tfrac{1}{\sqrt d}\,q^\top k_\varnothing,\nonumber\\`
     - `a_k=\tfrac{1}{\sqrt d}\,q^\top k_k+\log c^k_\ell(p),\\`
     - the `h_p` line unchanged.

     Then re-check with `\hfuzz=0.1pt`.
   - Severity: **error**

2. **cvpr.sty:41**
   - Quote: `\hbadness=10000 \vbadness=10000 \vfuzz=30pt \hfuzz=30pt`
   - Problem: the kit silences all box warnings, so the normal tectonic log shows only item 3 and misses item 1.
   - Fix: do not edit `cvpr.sty`. Before submission, build once with `\hfuzz=0.1pt \hbadness=1000` placed just before `\begin{document}`, then remove it.
   - Severity: nit

3. **figures/method.tex:35**
   - Quote: `\node[blk=blue, text width=2.75cm] (xt) ... {bridge state\\\mbox{$x_t=(1{-}\alpha_t)\,x_0+\alpha_t\,x_1$}};`
   - Problem: overfull `\hbox` of 2.53 pt. The equation in the "bridge state" box touches the box border.
   - Fix: `text width=2.95cm`, or drop the `\mbox` and set the formula in `\scriptsize`.
   - Severity: nit

4. **Underfull lines** (badness > 1000; loose interword spacing, visible on p. 1, l. 038, and p. 7, ll. 472-477)
   - Where:
     - sec/1_intro.tex:17-23 (5832);
     - sec/3_protocol.tex:21-27 (2376, 1708);
     - sec/3_protocol.tex:33-36 (1137);
     - sec/6_results.tex:48-55 (3623);
     - sec/6_results.tex:115-120 (1009);
     - sec/6_results.tex:122-127 (5460, 6995, 2547, 4048);
     - main.bbl:41, :137, :241 (ebel2021sen12mscr, liu2025emrdm, zhou2024allclear).
   - Problem: loose lines. The worst are in the "Observed pixels" paragraph, where long math tokens such as `$+2.64$\dB \ci{...}` cannot break.
   - Fix: reword these sentences, or add `\setlength{\emergencystretch}{1em}` to main.tex.
   - Severity: nit

5. **Underfull `\vbox` while `\output` is active** on p. 4 (sec/4_method:55, badness 2717), p. 6 (sec/6_results:113, badness 10000) and p. 8 (sec/7_conclusion:7, badness 4072)
   - Problem: the columns are stretched vertically. In the TODO-free build this shows as a visible gap above the "8. Conclusion" heading.
   - Fix: none needed for review. When the final text is in, fill or trim so the columns balance.
   - Severity: nit

6. **lineno.sty:296**
   - Quote: `Invalid UTF-8 byte or sequence at line 296 replaced by U+FFFD.`
   - Problem: comes from the lineno package in tectonic's bundle, not from the paper. It is harmless.
   - Fix: none. Ignore it, or build on Overleaf/TeX Live for the final check.
   - Severity: nit

## B. Page limit

7. **Whole paper**
   - With the TODO boxes visible, the main text runs onto p. 9 (ll. 570-575, six lines of the Conclusion). With `\renewcommand{\TODO}[1]{}`, the Conclusion ends on p. 8. References take pp. 9-10.
   - Problem: the paper meets the 8-page limit only with the TODOs hidden, and the slack is about 2-3 lines (the stretched gap above Sec. 8). The pending items need space: the t ≡ 1 ablation row and its text, the seed-42 retrain, and the UnCRtainTS 4-band retrain.
   - Fix: cut about 6-10 lines now, for example the repeated LPIPS-by-construction caveat in Sec. 7, or the Sec. 6.1 sentence on the nearest clear pixel, which repeats Sec. 6.2.
   - Severity: nit

## C. Template compliance and anonymity

8. **main.tex:23, 36-37**
   - Quote: `\def\paperID{*****}` and `\author{Anonymous EarthVision submission\\ Paper ID \paperID}`
   - Problem: the 2027 `cvpr.sty` (lines 295-300, 435-443) prints neither in review mode. The PDF reads "Anonymous CVPR submission", and no paper ID appears anywhere.
   - Fix: if the EarthVision CFP asks for the ID on the PDF, put it in the header text. Otherwise delete the dead `\author` text and `\paperID` so it is clear what is printed.
   - Severity: nit

9. **figures/qualitative.pdf, figures/stratified.pdf** (`scripts/paper_qualitative.py:47`, `scripts/paper_tables.py:605`)
   - Problem: both figures embed DejaVu Serif as Type 3 fonts (`pdffonts`), which differs from the Times body. IEEE PDF eXpress at camera-ready often flags Type 3 fonts.
   - Fix: in both rcParams blocks add `"pdf.fonttype": 42, "ps.fonttype": 42, "font.serif": ["Nimbus Roman", "Times New Roman", "Times"], "mathtext.fontset": "stix"`.
   - Severity: nit

10. **sec/6_results.tex:1-23** (Table 1)
    - Problem: Table 1 is first cited on p. 2 (sec/2_related.tex:15), and cited again on p. 3 (sec/3_protocol.tex:18) for finding (i). It floats to p. 6, four pages after the first citation.
    - Fix: move the `table*` block to the start of sec/5_setup.tex (or end of Sec. 3), so it lands on p. 4-5.
    - Severity: nit

11. **sec/0_abstract.tex:9; sec/7_conclusion.tex:21**
    - Quote: "We release the frozen test dates and per-patch scores." / "We release the frozen test dates, per-patch scores and the scripts behind every number."
    - Problems:
      - The review copy gives no anonymous link, so reviewers cannot verify the claim.
      - The two sentences list different deliverables (scripts appear only in the Conclusion).
    - Fix: write "We will release ..." in both places with the same list, or add an anonymised link (e.g. anonymous.4open.science).
    - Severity: nit

12. **results/protocol/test_manifest_c3003.csv** (part of the release promised above)
    - Problem: the filename contains a compute-node name (`c3003`) that could identify the cluster if the protocol folder is shared during review. The paper text is clean: it says only "two node types of our cluster", with no names, URLs, acknowledgements or first-person self-citations, and the PDF metadata has no author fields.
    - Fix: rename to `test_manifest_other_node.csv` (and update any scripts) before sharing anything during review.
    - Severity: nit

## D. Internal consistency: numbers

13. **sec/7_conclusion.tex:6 vs sec/5_setup.tex:18**
    - Quote: "it has 224 times the parameters of UnCRtainTS" vs "about 0.6\,M (UnCRtainTS) ... against 129\,M for our model"
    - Problem: 129 / 0.6 = 215, not 224. The 224 comes from 129.44 / 0.578 (round2 numbers audit), but 0.578 M is printed nowhere.
    - Fix: in Sec. 5 write "0.58\,M (UnCRtainTS)", or in Sec. 7 write "about 220 times".
    - Severity: inconsistency

14. **sec/6_results.tex:140**
    - Quote: "replacing each SAR channel by its patch mean costs $0.79$\dB \ci{-1.22}{-0.33} ... $1.12$\dB on never-observed pixels"
    - Problem: the point estimate is a positive cost but the interval is negative.
    - Fix: "changes PSNR by $-0.79$\dB \ci{-1.22}{-0.33} ... $-1.12$\dB on never-observed pixels" (or keep "costs" and print the interval as \ci{0.33}{1.22}).
    - Severity: inconsistency

15. **figures/stratified.pdf panel (b) vs sec/6_results.tex:126** (`scripts/paper_tables.py:628`)
    - Quote: the figure bin ">90% / n=544 / 6 ROIs" vs the text "our model leads by 2.62\dB ... (3 of 4 ROIs, $p=0.13$)"
    - Problem: the figure counts every ROI with a patch in the bin (`rois`), while the text counts ROIs with at least 20 patches (`rois_eligible`, Sec. 5). The 0% bin shows "8 ROIs" where 7 qualify.
    - Fix: label the bins with `r['rois_eligible']`, which gives 7, 11, 6, 5 and 4. Alternatively, add to the caption: "ROIs: those with any patch in the bin; win counts in the text use ROIs with at least 20 patches."
    - Severity: inconsistency

16. **figures/qualitative.pdf row labels vs sec/6_results.tex:28, 58** (`scripts/paper_qualitative.py:26`)
    - Quote: labels "gap 15 d", "gap 145 d", "gap 10 d" vs the caption "whose least cloudy input is 40 days from the target (row 1)" and the text "a clear input taken 35 days after the target" (row 3)
    - Problem: the row-label "gap" (target to the nearest input) is never defined, and it disagrees on its face with the 40 d and 35 d in the caption and text. The manifest confirms all four values, so only the definition is missing.
    - Fix: add to the caption: "Row labels give the ROI and the days from the target to the nearest input."
    - Severity: inconsistency

17. **tables/roi.tex** (Δ column) and **tables/ablation.tex** (Δ column)
    - Quote: "Africa 2017/140 ... 26.72 & 27.23 & $+0.50$"
    - Problem: Δ is computed from unrounded means, so it differs by 0.01 from the printed columns in six Table 2 rows:
      - Africa 2017/140: +0.51 vs +0.50;
      - E. Asia 1868/119: -0.15 vs -0.16;
      - America 1970/132: -4.58 vs -4.57;
      - W. Asia 1868/100: +3.87 vs +3.86;
      - Europe 2017/103: +3.07 vs +3.08;
      - Europe 2017/63: +0.65 vs +0.66.

      The same happens in three Table 3 rows: +0.83 vs +0.84, +1.11 vs +1.10, -0.30 vs -0.29.
    - Fix: add "Δ computed before rounding" to both captions.
    - Severity: nit

18. **sec/6_results.tex:19** (Table 1 caption)
    - Quote: "Our rows average two seeds, and $\pm$ is half the difference between their PSNRs"
    - Problem: the caption does not say that the seed-42 rows are best-validation checkpoints (epochs 60 and 94) while the seed-1 rows are epoch 100. Sec. 5 and the Table 3 caption do say it.
    - Fix: "Our rows average two seeds (seed 42 at its best-validation epoch, seed 1 at epoch 100; Sec. 5), and ..."
    - Severity: nit

19. **figures/stratified.pdf** tick labels (`scripts/paper_tables.py:613, 628`)
    - Quote: "n=1947", "n=1487"
    - Problem: the text uses thousands separators ("1{,}196", "3{,}716").
    - Fix: format as `f"n={r['n']:,}"`.
    - Severity: nit

20. **sec/6_results.tex:116, 117, 123, 126**
    - Quote: "leads by $+3.19$\dB" and "leads ... by $+1.72$\dB" vs "leads by 2.88\dB" and "leads by 2.62\dB \ci{+0.68}{+5.48}"
    - Problem: signed and unsigned magnitudes after the same verb. Item 14 has the same mix.
    - Fix: after "leads by" or "costs", print unsigned values with unsigned intervals. Use signs only for "difference of" / "changes by".
    - Severity: nit

## E. Internal consistency: terminology and notation

21. **sec/1_intro.tex:33, 34** (also sec/0_abstract.tex:6, 8)
    - Quote: "one snowy ROI decides the overall mean"; "on all 13 test ROIs"
    - Problems:
      - "ROI" is used in the Introduction but defined only at sec/3_protocol.tex:5.
      - The abstract says "test regions" / "snowy region" while the rest of the paper says "ROIs".
    - Fix: at the first use in sec/1_intro.tex:33 write "one snowy region of interest (ROI)". Keep "region" in the abstract.
    - Severity: inconsistency

22. **sec/4_method.tex:19 vs :72** (and sec/5_setup.tex:34, sec/6_results.tex:124)
    - Quote: `\alpha_t=1-\cos(\pi t/2)` vs `W=\alpha\tilde M+(1-\alpha)(1-\tilde M)$, $\alpha=0.8`
    - Problem: α is both the bridge schedule and the loss weight.
    - Fix: rename the loss weight to β (or ω) at sec/4_method.tex:72, sec/5_setup.tex:34 ("$\beta{=}0.8$", "$\beta{=}0.5$") and sec/6_results.tex:124 ("$1-\beta=0.2$").
    - Severity: inconsistency

23. **sec/4_method.tex:24 vs :53, :57**
    - Quote: "given the conditioning $c$" vs `\log c^k_\ell(p)`
    - Problem: c is both the conditioning and the clear fraction.
    - Fix: write the clear fraction as $\rho^k_\ell(p)$ at :53 and :57.
    - Severity: inconsistency

24. **sec/4_method.tex:6-7 vs :53, :59**
    - Quote: "a signed offset $\Delta d_k$", "date $d^\ast$" vs `\tfrac{1}{\sqrt d}`, "heads of width $d{=}64$"
    - Problem: d is both a date and the attention head width.
    - Fix: use $d_h$ for the head width at :53 (both terms) and :59.
    - Severity: inconsistency

25. **sec/4_method.tex:52-54**
    - Quote: `k_k=W_k\,\mathrm{LN}(F^k_{\ell,p})`, `k_\varnothing`
    - Problem: k is both the date index and the key vector, and $W_k$ reads as a date-specific matrix.
    - Fix: write keys and values as $\kappa_k=W_K\,\mathrm{LN}(\cdot)$ and $\nu_k=W_V\,\mathrm{LN}(\cdot)$, with $\kappa_\varnothing,\nu_\varnothing$; also change :57 and :60.
    - Severity: inconsistency

26. **figures/method.tex:20; scripts/paper_qualitative.py:27; sec/6_results.tex:30 vs sec/4_method.tex:28**
    - Quote: `$t_\t$` (Fig. 1 labels t1, t2, t3), "Input $t_1$", "SAR of $t_1$", "SAR shows input $t_1$" vs "the grid $t_i=1-i/N$"
    - Problem: $t_i$ is the sampling-time grid in the text but the i-th input date in Figs. 1-2. Elsewhere dates are indexed by k ($x^k$).
    - Fix: label the inputs "date 1/2/3" (or $x^1,x^2,x^3$) in both figures and in the Fig. 2 caption.
    - Severity: inconsistency

27. **sec/4_method.tex:6, 46-57**
    - Quote: $x^k, m^k, s^k, F^k_\ell, c^k_\ell$ vs $\Delta d_k, \mathrm{doy}_k, a_k, w_k$
    - Problems:
      - The date index is sometimes a superscript and sometimes a subscript.
      - The composite $x_1$ is easy to confuse with the first date's image $x^1$.
    - Fix: use one position (superscript) for the date index, for example $\Delta d^k, \mathrm{doy}^k, a^k, w^k$. Optionally rename the composite $\bar x$ or $x_{\mathrm c}$.
    - Severity: nit

28. **sec/4_method.tex:7, :47**
    - Quote: "observed on a different date $d^\ast$" and `\phi(\Delta d_k,\mathrm{doy}_k,\mathrm{doy}^\ast)`
    - Problems:
      - $d^\ast$ is never used again.
      - $\mathrm{doy}_k$ is never defined.
    - Fix: drop "$d^\ast$ with", and define "$\mathrm{doy}_k$, the day of year of date $k$" at :6.
    - Severity: nit

29. **tables/ablation.tex:5; sec/6_results.tex:136** (and the TODO at :101)
    - Quote: "without target DOY in $e$"; "(no-DOY row; seed 1)"
    - Problem: "DOY" is never defined. The text says "day of year" and the math uses $\mathrm{doy}$.
    - Fix: change the row label to "without target day of year in $e$" and the text to "(last row of \cref{tab:ablation}; seed 1)".
    - Severity: inconsistency

30. **figures/qualitative.pdf row labels** (`scripts/paper_qualitative.py:26`) vs **sec/6_results.tex:28** and tables/roi.tex
    - Quote: "Australia 73", "Europe 63", "Africa 32" vs "Australia 1868/73", "Europe 2017/63", "Africa 2017/32"
    - Problem: the same ROIs have different names in the figure and in the caption and Table 2.
    - Fix: use the full IDs in `ROWS` ("Australia 1868/73", "Europe 2017/63", "Africa 2017/32").
    - Severity: inconsistency

31. **sec/3_protocol.tex:24; tables/main.tex:6; sec/5_setup.tex:11; sec/6_results.tex:75**
    - Quote: "UnCRtainTS-$L_2$" / "UnCRtainTS, $L_2$" / "UnCRtainTS trained with an $L_2$ loss" / table header "UnCRt."
    - Problems:
      - The $L_2$ variant has three names.
      - "UnCRt." is an undefined abbreviation.
    - Fix: say "UnCRtainTS-$L_2$" everywhere after the Sec. 5 definition. In Table 2 write "UnCRtainTS", or define "UnCRt." in the caption.
    - Severity: nit

32. **tables/main.tex:10; tables/ablation.tex:4; sec/5_setup.tex:34; sec/6_results.tex:98, 136; Fig. 3 legend**
    - Quote: "Temporal network (ours)" / "All dates, per-pixel attention (ours)" / "the temporal network" / "the full model" / "ours"
    - Problem: one model has five names across the tables, text and figures.
    - Fix: pick one ("temporal network") and use it in the tables, the Table 3 caption ("full model") and the Fig. 3 legend.
    - Severity: nit

33. **tables/main.tex:9 vs tables/ablation.tex:1, sec/5_setup.tex:33, Fig. 3 legends** (`scripts/paper_tables.py`)
    - Quote: "Single-composite network" vs "Single composite" / "(single composite)" / "single composite"
    - Fix: use "Single-composite network" in Table 3 and in both Fig. 3 legends.
    - Severity: nit

34. **tables/main.tex:1; sec/4_method.tex:13; figures/method.tex:33** vs 9 occurrences of "least cloudy" (e.g. sec/3_protocol.tex:13, sec/5_setup.tex:5)
    - Quote: "Least-cloudy input", "the least-cloudy date"
    - Problem: inconsistent hyphenation. "least + adjective" takes no hyphen.
    - Fix: "Least cloudy input" and "least cloudy date".
    - Severity: nit

35. **tables/main.tex:3; sec/6_results.tex:40, 123 vs sec/2_related.tex:15, sec/5_setup.tex:10, sec/7_conclusion.tex:5**
    - Quote: "Nearest clear pixel" / "this nearest clear pixel" vs "nearest-in-time clear-pixel composite"
    - Fix: define the short name once in Sec. 5 ("the nearest-clear-pixel baseline") and use it in the text. Keep "Nearest clear pixel" as the table label.
    - Severity: nit

36. **sec/6_results.tex:80 vs :108**
    - Quote: "(finding v)" vs "finding (v)"
    - Fix: "finding (v)" in both places.
    - Severity: nit

37. **sec/0_abstract.tex:6; sec/5_setup.tex:24; sec/6_results.tex:65, 92**
    - Quote: "95\% interval" / "95\% percentile interval" / "95\% ROI-bootstrap intervals" / "95\% CI"
    - Fix: define "95\% ROI-bootstrap interval" in Sec. 5 and use "95\% interval" elsewhere (Table 3 header "[95\% int.]").
    - Severity: nit

38. **tables/roi.tex (lat. column) vs sec/3_protocol.tex:5, 29; sec/6_results.tex:119**
    - Quote: "34N", "34S" vs "34$^\circ$S"
    - Fix: print the column as "34$^\circ$N" etc., or state "degrees" in the caption.
    - Severity: nit

39. **sec/4_method.tex:72-73 vs sec/5_setup.tex:34; sec/4_method.tex:5, 59**
    - Quote: `$\alpha=0.8$`, `$\lambda=0.1$` vs `$\alpha{=}0.8$`, `$T{=}3$`, `$d{=}64$`, `$\sigma{=}3$`
    - Problem: inline assignments mix tight and spaced "=".
    - Fix: use `{=}` (or plain `=`) throughout.
    - Severity: nit

40. **Undefined abbreviations**
    - Where: "NDSI" (sec/3_protocol.tex:38), "SWIR" (sec/7_conclusion.tex:9), "LN" (sec/4_method.tex:52), "GRD" (sec/3_protocol.tex:6), "Vim" (Fig. 1 block "2×Vim+N").
    - Fix:
      - "normalised difference snow index (NDSI, from B3 and B11)";
      - "short-wave infrared (SWIR)";
      - "layer normalisation LN";
      - "Ground Range Detected (GRD)";
      - write "2×Mamba+N" in Fig. 1, or add "Vim" to the legend.
    - Severity: nit

41. **tables/roi.tex:6**
    - Quote: "Australia 1868/73$^\dagger$" placed between "E.\,Asia 1868/119" and "E.\,Asia 1970/139"
    - Problem: the rows are sorted by dataset folder (asiaEast), so to the reader the row looks out of order.
    - Fix: either sort by the printed name, or print "E.\,Asia (Australia) 1868/73" to match "filed under East Asia" in Sec. 3.
    - Severity: nit

## F. Cross-references

42. **sec/6_results.tex:69-82** (Table 2, `tab:roi`)
    - Problem: Table 2 is never referenced in the body text. Its only reference is from the Fig. 2 caption (sec/6_results.tex:28).
    - Fix: at sec/6_results.tex:119 end the sentence with "... (by 0.8 to 5.0\dB; \cref{tab:roi})."
    - Severity: inconsistency

43. **sec/6_results.tex:40**
    - Quote: "yet this nearest clear pixel beats our model on 4 of 13 ROIs (\cref{sec:when})"
    - Problem: Sec. 6.2 never mentions the 4-of-13 result. It discusses only the 898 fully observed patches.
    - Fix: either move the 4-of-13 statement into the Sec. 6.2 "Observed pixels" paragraph, or drop the `\cref`.
    - Severity: nit

44. **sec/6_results.tex:114 and :121**
    - Quote: `\paragraph{Temporal gap and observed pixels.}` ... `\paragraph{Observed pixels.}`
    - Problem: two consecutive headings both name "observed pixels". The first paragraph covers only the temporal gap.
    - Fix: rename line 114 to `\paragraph{Temporal gap.}`
    - Severity: inconsistency

45. **sec/4_method.tex:20, 51-55, 69-71**
    - Problem: `eq:bridge` is never referenced, and Eqs. (2) and (3) have no labels, although Eq. (1) is the bridge that Sec. 2 and Sec. 7 point to via `sec:bridge`.
    - Fix: reference "\cref{eq:bridge}" at sec/2_related.tex:18 / sec/7_conclusion.tex:13, or drop the label.
    - Severity: nit

46. **sec/2_related.tex:5**
    - Quote: "DSen2-CR~\cite{meraner2020dsen2cr} showed that ... and introduced the global SEN12MS-CR benchmark~\cite{ebel2021sen12mscr}."
    - Problem: the grammatical subject (DSen2-CR, Meraner et al. 2020) is credited with a benchmark whose citation is a different paper (Ebel et al. 2021).
    - Fix: "DSen2-CR~\cite{meraner2020dsen2cr} showed that ... removes thick cloud, and SEN12MS-CR~\cite{ebel2021sen12mscr} provides a global benchmark for it."
    - Severity: inconsistency

## G. Language

47. **sec/0_abstract.tex:2**
    - Quote: "Recent models fill clouds in Sentinel-2 time series by combining ... radar, and compare on SEN12MS-CR-TS."
    - Problem: "compare" has no object, so the clause does not parse.
    - Fix: "... radar, and are compared on SEN12MS-CR-TS."
    - Severity: **error**

48. **sec/0_abstract.tex:5**
    - Quote: "As a case study, we give a SAR--optical restoration network for the four 10\,m bands, which otherwise sees one composite of the dates, a per-date encoder and per-pixel attention over the dates, biased by where each date is cloudy."
    - Problem: the ditransitive "give X Y" is split by a relative clause, so the sentence reads as if the network sees "a per-date encoder and per-pixel attention".
    - Fix: "As a case study, we add a per-date encoder and per-pixel attention over the dates, biased by where each date is cloudy, to a SAR--optical restoration network for the four 10\,m bands that otherwise sees a single composite of the dates."
    - Severity: **error**

49. **sec/0_abstract.tex:4**
    - Quote: "breaks ties among equally clear targets (85\% of patches)"
    - Problem: the tie is among candidate dates, not targets (there is one target per patch).
    - Fix: "breaks ties among equally clear candidate dates (85\% of patches)".
    - Severity: nit

50. **sec/6_results.tex:52**
    - Quote: "since our loss contains an LPIPS term and the baselines' does not"
    - Problem: a plural possessive with no head noun and a singular verb.
    - Fix: "since our loss contains an LPIPS term and the baselines' losses do not".
    - Severity: **error**

51. **sec/6_results.tex:28**
    - Quote: "is at the 84th and 93rd percentile on rows 1--2"
    - Fix: "is at the 84th and 93rd percentiles on rows 1 and 2".
    - Severity: nit

52. **sec/3_protocol.tex:10**
    - Quote: "10\% of test targets contain some masked cloud and 2\% more than 1\% (excluding these changes our headline differences by at most 0.03\dB)"
    - Problem: the antecedent of "these" is ambiguous (the 10% or the 2%). The code excluded the 2% (76 patches).
    - Fix: "... and 2\% (76) more than 1\%; excluding those 76 changes our headline differences by at most 0.03\dB."
    - Severity: nit

53. **sec/3_protocol.tex:25**
    - Quote: "... scores 28.42 and 27.89\dB on the same two sets (up to 4.9\dB apart on one ROI), as much as its overall difference from our model."
    - Problem: "as much as" has nothing to attach to.
    - Fix: "... on the same two sets (up to 4.9\dB apart on one ROI), a 0.53\dB gap as large as its overall difference from our model."
    - Severity: nit

54. **sec/6_results.tex:40**
    - Quote: "The trivial baselines trail every network on average; the composite ... and choosing ... (27.12 against 27.27\dB), yet this nearest clear pixel beats our model on 4 of 13 ROIs"
    - Problem: a 3-clause run-on joined by ";", "and" and "yet". "This nearest clear pixel" is a pixel, not a method.
    - Fix: split after "27.27\dB)." and write "Yet the nearest-clear-pixel baseline beats our model on 4 of 13 ROIs."
    - Severity: nit

55. **sec/7_conclusion.tex:18**
    - Quote: "... depends on the CPU, and mixes cloud filling with prediction months ahead and with snow removal, and its overall mean hides these regimes."
    - Problem: a run-on with two coordinating "and"s.
    - Fix: "... and mixes cloud filling with prediction months ahead and with snow removal; its overall mean hides these regimes."
    - Severity: nit

56. **sec/7_conclusion.tex:6**
    - Quote: "... which rules it out for snow monitoring as trained; and it has 224 times the parameters of UnCRtainTS."
    - Fix: end the sentence after "as trained." and start a new one: "It also has ... times the parameters of UnCRtainTS." (Use the number fixed in item 13.)
    - Severity: nit

57. **sec/5_setup.tex:24**
    - Quote: "we resample ROIs: a 95\% percentile interval ..., an exact two-sided sign-flip $p$-value ..., and the number of ROIs on which a method is ahead"
    - Problem: the list after the colon is not all resampling (the ROI count is not).
    - Fix: "we report three ROI-level statistics: a 95\% percentile interval ..., an exact ..., and the number of ROIs ...".
    - Severity: nit

58. **sec/4_method.tex:73-74**
    - Quote: "on the bands (B2, B3, B4) ... (Training feeds them in B2--B3--B4 order"
    - Problem: the en-dashes read as band ranges.
    - Fix: "on bands B2, B3 and B4 ... (Training feeds them in B2, B3, B4 (BGR) order".
    - Severity: nit

59. **main.tex:31** (`\ci` macro), used at sec/6_results.tex:43-140
    - Quote: `\newcommand{\ci}[2]{{\scriptsize$[#1,\,#2]$}}`
    - Problem: after `\dB`, xspace inserts no space before the brace group, so the PDF prints "+1.04 dB[+0.65, +1.46]" (p. 5, l. 407) with no space. The 7 pt interval is also small in running text.
    - Fix: `\newcommand{\ci}[2]{~{\footnotesize$[#1,\,#2]$}}`.
    - Severity: nit

60. **sec/2_related.tex:10**
    - Quote: "fuse three cloudy dates with attention on the Sen2\_MTC data"
    - Fix: "... on the Sen2\_MTC dataset~\cite{huang2022ctgan}".
    - Severity: nit

## H. Figures

Printed sizes: body text is 10 pt and captions are 9 pt (the CVPR kit). Fig. 1 natural width is 515.4 pt, scaled to 0.9\textwidth = 447.2 pt (x 0.868). Fig. 2 is 411.0 pt, scaled to 467.0 pt (x 1.132). Fig. 3 is 506.6 pt, scaled to 496.9 pt (x 0.977).

61. **sec/1_intro.tex:3; figures/method.tex:4, 8, 12, 28, 33, 78, 84**
    - Quote: `\resizebox{0.9\textwidth}{!}{\input{figures/method}}`, `lab/.style={font=\tiny,...}`, `{\tiny per date: image, cloud mask, SAR, offset to target date}`
    - Problem: `\tiny` (5 pt) scaled by 0.868 prints at 4.3 pt, and `\scriptsize` prints at 6.1 pt. The 4.3 pt text includes:
      - the cloud-cover labels "22%/99%/100%";
      - "VV, VH of the 3 dates";
      - "date features, 3 scales";
      - "×28";
      - "network f_θ ... 129 M parameters";
      - "1 or 3 steps (same accuracy)";
      - "added to every N block";
      - the N/S/T letters;
      - the two box subtitles.

      This is unreadable in print: less than half the body size.
    - Fix: remove the `\resizebox`. Rescale the TikZ x-coordinates so the natural width is at most 497 pt. Replace `\tiny` with `\scriptsize` and `\scriptsize` with `\footnotesize`, so the smallest printed text is at least 6.5-7 pt. Shorten the long box subtitles and the legend text so they fit.
    - Severity: **error**

62. **figures/method.tex:2**
    - Quote: "% Natural width is about \textwidth, so it is not rescaled."
    - Problem: the comment is stale. The figure is 515 pt wide (wider than \textwidth = 497 pt) and is rescaled at sec/1_intro.tex:3.
    - Fix: update or delete the comment after item 61.
    - Severity: nit

63. **figures/method.tex:34, 29**
    - Quote: `\draw[arr] (in2.south east) -- (comp.north west);` and the date-encoder arrows from the images only
    - Problems:
      - The composite is drawn as coming from date 3 alone, although Sec. 4.2 builds it from all three dates.
      - The figure omits two inputs the text names: the SAR and cloud mask into the date encoder ("per date: image, cloud mask, SAR"), and x_1, SAR and M into the U-Net input (Sec. 4.3).
    - Fix: draw the composite arrow from a brace spanning t1-t3. Add a thin SAR arrow into the date encoder, or a note "(+ x_1, SAR, M)" at the U-Net input.
    - Severity: nit

64. **figures/stratified.pdf panel (a)** (`scripts/paper_tables.py:612`)
    - Quote: legend entries "ours" and "ours + paste-back"
    - Problem: from 31-60 d onward the two series are identical (28.26 / 24.81 / 26.72 dB), and at 16-30 d they differ by 0.04 dB. The blue "ours" line is drawn first and fully covered by the amber paste-back line, so the main model is visible only in the ≤15 d bin.
    - Fix: draw "ours + paste-back" as a thin dashed line with hollow square markers, under "ours" (lower zorder), and add to the caption "paste-back equals ours beyond 15 d".
    - Severity: **error**

65. **figures/stratified.pdf panel (a) colours** (`scripts/paper_tables.py:606, 612`)
    - Quote: `COL = {"full": "#257de0", "unc": "#f47230", "v1": "#00b894", "paste": "#f2a600"}`, all `"-o"`
    - Problem: UnCRtainTS orange and paste-back amber differ by ΔE ≈ 36 in normal vision but ≈ 18 under simulated deuteranopia (Machado). All four series use the same solid line and circle marker, so they can be told apart only by colour.
    - Fix: give each series its own marker and line style (o, s, ^, D; solid/dashed). Replace amber with a hue far from orange, for example Okabe-Ito sky blue #56B4E9 for paste-back, or dash it per item 64.
    - Severity: nit

66. **figures/stratified.pdf** (`scripts/paper_tables.py:605, 613, 628`)
    - Problem: the bin labels in (b) ("0%", "n=898", "8 ROIs") print at 5.9 pt, and the legends and (a) tick labels at 6.35 pt. Axis labels and titles print at 7.8 pt.
    - Fix: raise `fontsize` to 7.5 for the ticks and legend and 7 for the bin labels. Use `figsize=(6.9, 2.2)` if the three-line bin labels then need room.
    - Severity: nit

67. **figures/stratified.pdf panel (b)** (`scripts/paper_tables.py:628`)
    - Quote: bins "0%" and "0–10%"
    - Problem: the bins appear to overlap, since 0% is also in 0-10%.
    - Fix: label the second bin "(0, 10]%" or ">0–10%".
    - Severity: nit

68. **figures/qualitative.pdf** (`scripts/paper_qualitative.py:47`)
    - Problem: the cloud-cover and PSNR/LPIPS overlays print at 6.3 pt and the "t1" subscripts at 5.5 pt. Headers and row labels print at 7.9 pt.
    - Fix: overlay font 6.5 pt in the script, so about 7.4 pt in print.
    - Severity: nit

69. **figures/qualitative.pdf; sec/6_results.tex:28-31**
    - Problem: the embedded tiles are 224×224 px (`pdfimages`), while patches are 256×256 (Sec. 3). The caption gives no crop or resample note and no ground scale.
    - Fix: add to the caption "Tiles show the central 224×224 px (2.24 km)", or whatever was done, or render all 256 px.
    - Severity: nit

70. **sec/4_method.tex:6; sec/6_results.tex:30**
    - Quote: "(VV, VH)"; "R\,=\,VV, G\,=\,mean, B\,=\,VH"
    - Problem: paper/README.md:38 lists "Confirm the S1 band order (VV, VH) in the dataset files" as still open, and both statements depend on it.
    - Fix: check the order in the SEN12MS-CR-TS S1 GeoTIFF band descriptions and correct both places if the order is swapped.
    - Severity: nit

## I. Bibliography (refs.bib)

There are no duplicate entries, and none of the entries is an arXiv preprint. All capitals that need protection (SAR, Sentinel-1/2, GMES, MODIS, Landsat, U-Net, Mamba, SIPS and the model acronyms) are braced and survive in the .bbl.

71. **refs.bib:75-81** (`sarukkai2020stgan`)
    - Quote: `title = {Cloud Removal in Satellite Images Using Spatiotemporal Generative Networks}`
    - Problem: this is the arXiv title (1912.06838). The WACV 2020 paper is titled "Cloud Removal from Satellite Images Using Spatiotemporal Generator Networks". The page numbers differ by source: CVF open access gives 1796-1805, and IEEE Xplore/DBLP give 1785-1794. The file header (lines 1-4) claims every entry was checked against the publisher.
    - Fix: `title = {Cloud Removal from Satellite Images Using Spatiotemporal Generator Networks}`. Keep `pages = {1785--1794}` only if citing the IEEE Xplore version; otherwise use `{1796--1805}` (CVF).
    - Severity: **error**

72. **refs.bib:39, 48**
    - Quote: `Drusch, Matthias and Del Bello, Umberto and Carlier, S{\'e}bastien and others`; `Torres, Ram{\'o}n and Snoeij, Paul and Geudtner, Dirk and others`
    - Problem: only these two entries print "et al.". Every other entry lists all authors, including 11 for white2014bap.
    - Fix: list the full author lists from the RSE records, or adopt one rule (e.g. "and others" after 10 authors) and apply it everywhere.
    - Severity: inconsistency

73. **refs.bib:357** (`kruse1993sam`)
    - Quote: `Kruse, F. A. and Lefkoff, A. B. and Boardman, J. W. and ...`
    - Problem: initials only, while every other entry gives full given names (the bst is `ieeenat_fullname`).
    - Fix: expand the names that are known (Fred A. Kruse, Joseph W. Boardman, Kathleen B. Heidebrecht, Alexander F. H. Goetz) and take the rest from the RSE record.
    - Severity: nit

74. **refs.bib:128, 136, 335, 349**
    - Quote: `Landrieu, Loic`; `Zupanc, Anze`; `Giordano, Sebastien`
    - Problem: diacritics are missing (Loïc, Anže, Sébastien), although `Carlier, S{\'e}bastien` and `Ram{\'o}n` do have them.
    - Fix: `Landrieu, Lo{\"\i}c`, `Zupanc, An{\v{z}}e`, `Giordano, S{\'e}bastien`.
    - Severity: nit

75. **refs.bib:61, 78, 130, 138, 157, 188, 198, 211, 241, 313 vs 167, 174, 181, 266 (ICLR), 294 (ICIP), 302 (ECAI), 219 (MICCAI), 148, 230, 328 (NeurIPS), 285 (AllClear)**
    - Quote: "Proceedings of the IEEE/CVF Conference ..." / "Proceedings of the International Conference on Machine Learning (ICML)" vs "International Conference on Learning Representations (ICLR)", "IEEE International Conference on Image Processing (ICIP)", "Advances in Neural Information Processing Systems (Datasets and Benchmarks Track)"
    - Problems:
      - "Proceedings of the" is used for some conferences and not others.
      - AllClear's venue lacks the "(NeurIPS)" tag that the other NeurIPS entries carry.
      - `publisher` is given only for the Springer and IOS entries (ECCV, MICCAI, AALTD, ECAI).
    - Fix: one pattern for all, for example "Proceedings of the ... (ACRONYM)" for every conference including ICLR, ICIP, ECAI and MICCAI. Use `booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track}`. Either drop `publisher` everywhere or add it everywhere.
    - Severity: inconsistency

76. **refs.bib:345-354** (`zupanc2017s2cloudless`)
    - Quote: `url = {https://medium.com/sentinel-hub/...}` and `% UNCHECKED: ... the year may be 2017 or 2018`
    - Problems:
      - `ieeenat_fullname.bst:288-293` disables `format.url`, so the printed reference [37] has no URL and cannot be found.
      - The UNCHECKED note can be closed: the post is dated 19 Dec 2017.
    - Fix: `howpublished = {Sentinel Hub blog (Medium), \url{https://medium.com/sentinel-hub/improving-cloud-detection-with-machine-learning-c09dc5d7cf13}}`, then delete the `url` field and the UNCHECKED comment.
    - Severity: nit

77. **refs.bib:135-141, 185-191, 227-234**
    - Quote: `garnot2020psetae`, `blau2018perception`, `vaswani2017attention`
    - Problem: never cited, so not printed. They are leftovers from earlier drafts.
    - Fix: delete them, to keep the bib in line with the "verified" header.
    - Severity: nit

---

## Counts

- **error:** 7 (items 1, 47, 48, 50, 61, 64, 71)
- **inconsistency:** 17 (items 13, 14, 15, 16, 21, 22, 23, 24, 25, 26, 29, 30, 42, 44, 46, 72, 75)
- **nit:** 53
- **Total:** 77
