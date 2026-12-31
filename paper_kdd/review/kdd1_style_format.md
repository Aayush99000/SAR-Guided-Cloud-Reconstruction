# KDD 2027 AI for Sciences: style and format review (round kdd1)

Scope: `paper_kdd/main.tex`, `paper_kdd/sec/0_abstract.tex` to `8_appendix.tex`, the tables in `paper/tables/` and the PDF built at commit 58aa169 (10 pages, main text ends on page 8 with the REFERENCES heading at y = 272 pt in the right column). I changed no technical content or numbers. Line numbers refer to the files as they are at 58aa169.

## 1. Verdict: low risk (moderate in two places)

Overall risk that the paper reads as AI-written: **low**. It rises to **moderate** in the abstract and in the *Ethical considerations* paragraph, which are the newest text and the first and last things a reviewer reads.

Why it is mostly low:
- The obvious markers are gone. None of the stock words appear (delve, crucial, notably, furthermore, moreover, robust, leverage, novel, comprehensive, pave the way), there are no em dashes, and there is no reflexive "not X but Y". The roughly 22 contrastive connectors all carry a real contrast.
- Hedging is light and never stacked: about 11 genuine hedges (*probably* 2, *may* 3, *might* 1, *possible* 1, *tends to* 3), never more than one per sentence.
- The claims are specific, numerical and self-critical (checkpoint rule chosen on test data, uncontrolled comparison, multiplicity), which a language model rarely volunteers.

What still reads as machine-like:
1. **Chains of ", and".** 82 clause- or item-joining ", and" in 284 sentences (29%). They cluster in the abstract (7 in 13 sentences), the introduction (10 in 19) and Sections 7 to 9 (12 in 28). The typical shape is a finding followed by an appended second finding ("..., and the composite-only network already has half of this margin"). Most of the abstract reads like a list of results joined by commas.
2. **Colon as a connector** ("X: Y") 26 times: Sec. 3 (5), Sec. 5 (5), Sec. 6 (5), Sec. 4 (4). ", so" 10 times, ", which" 24 times (8 in Sec. 6).
3. **Repeated sentence frames.** "On [subset], ..." opens 17 sentences (6 in Sec. 3, 5 in Sec. 6). "Its ... Its ... its" opens three consecutive sentences in Sec. 6.1. "This is ..." opens three sentences in Sec. 4. The same phrase ends two consecutive sentences in *Probes*.
4. **Template structure in the new text.** The intro poses three questions but answers "the first" and "the second" (P10). Section 7 "Discussion" is three sentences long (P38). The ethics paragraph has two tricolons in one sentence (P33) and ends on an orphan compute fact (P35). The abstract closes with a "therefore" moral that does not follow from the sentence before it (P5).
5. **Long, packed sentences.** 17 sentences have 36 words or more. The worst are intro l. 31 (45 words, a list nested in a list), Sec. 3 l. 66 (38 words, five connectors), Sec. 6 l. 125 (55 words) and Conclusion l. 38 to 39.

Mean sentence length is 20.6 words (SD 10.0), so the rhythm is not uniform. The intro has the longest sentences (mean 25.1).

## 2. Pattern counts

Counted on the running text of `sec/*.tex`, excluding tables, figures, captions, equations and TODO boxes (5,865 words, 284 sentences).

| Pattern | Count | Where it clusters |
|---|---|---|
| ", and" joining clauses or list items | 82 | abstract 7/13 sentences, intro 10/19, Sec. 3 14/48, Sec. 6 13/57, Secs. 7–9 12/28 |
| Colon as a connector in running text | 26 | Secs. 3, 5, 6 (5 each), Sec. 4 (4), Secs. 7–9 (3) |
| ", which" | 24 | Sec. 6 (8), Sec. 3 (5) |
| ", so" | 10 | Sec. 3 (3), Secs. 4, 5, 8 (2 each) |
| therefore / thus | 8 | spread out; 2 in the abstract and intro |
| Contrastive connectors (but, while, whereas, instead, rather than, however, although) | about 22 | Secs. 3 and 6 (8–9 each); reflexive "not X but Y": 0 |
| Hedges | 11 | Sec. 6 (5); no stacks |
| Sentence openers "The" / "We" / "On" / "For" / "Our" / "This" / "Its" | 47 / 26 / 17 / 14 / 10 / 7 / 6 | "On" in Secs. 3 and 6; "This" in Sec. 4; "Its" in Sec. 6.1 |
| Sentences of 36 words or more | 17 | Sec. 6 (5), Sec. 3 (3), Secs. 7–9 (3), intro (2), appendix (2) |
| Rhetorical tricolons (not data lists) | 7 | abstract l. 2, intro l. 8, 28 and 32, ethics l. 27 and 30 (two in one sentence) |
| Stock AI words, em dashes | 0, 0 | |

## 3. Space budget (measured, not estimated)

I applied the rewrites to a copy (`/private/tmp/claude-501/s/982523937841/scratchpad/kdd1_style/b_all`) and built it with tectonic. The line effect given for each item is the change in its own paragraph's line count, measured by typesetting the old and new paragraphs at `\columnwidth` inside the real document, with references resolved.

- All prose and clarity items together (P38/P39 instead of P30): the main text grows by about 4 to 5 column lines (REFERENCES moves from y = 272 to y = 320 pt on page 8). The abstract grows by 2 lines.
- All format items alone (F10–F15): saves about 5 lines (REFERENCES at y = 217).
- Everything together: REFERENCES at **y = 241 pt**, slightly *higher* than now. No overfull lines remain (the current 3.8 pt overfull line is fixed by F1), and the build stays at 10 pages.
- Small edits before page 7 mostly do not move the end of the text, because page 7 has a stretched column (`Underfull \vbox (badness 5578)`) that absorbs them. Do not use the REFERENCES position to judge single edits.

The biggest savers are C5 (−2), P38+P39 (about −2 to −3, a section heading), F10–F12 (about −5), C7, C13, P24, P28, P29 and F4 (−1 each). The biggest adders are the abstract (+2 in total) and C8+C9+P20 (+2 together).

## 4. Prose and clarity rewrites

Each item gives ID, `file:line`, whether it adds, saves or keeps lines, old → new (LaTeX source, ⏎ = line break), and the reason. The line effect is for the item alone; effects inside one paragraph do not add up exactly. Measured paragraph totals: abstract +2; intro ¶2 (P8–P10) +1; intro ¶3 (P11, P12) +1; Sec. 3 *Data* (C3–C6) 0; Sec. 3 (iv) (P17, P18) +1; Sec. 4.1 (C8, C9, P20) +2; *Metrics* (C12, C13) 0; *Probes* (P28, P29) −1; *Limitations* (F4, P31) −1; *Ethical considerations* (P32–P35) 0; Conclusion (P36, P37) 0. ★ marks the ten most important items. C items are clarity fixes for an AI-for-science reader; P items are prose fixes.

#### Abstract

Each abstract item alone keeps the line count; P1–P6 together add 2 lines to the abstract.

1. **P1** — `sec/0_abstract.tex:3` — keeps lines
   - Old: `Models that reconstruct cloud-free images from several cloudy acquisitions and Sentinel-1 SAR are usually compared on SEN12MS-CR-TS.`
   - New: `Models that reconstruct cloud-free images from several cloudy acquisitions and cloud-penetrating Sentinel-1 radar (SAR) are usually compared on the SEN12MS-CR-TS benchmark.`
   - Why: SAR and SEN12MS-CR-TS are used with no gloss; a KDD reader needs to know that SAR sees through cloud and that SEN12MS-CR-TS is a benchmark.
2. **P2** — `sec/0_abstract.tex:5` — keeps lines
   - Old: `With the released loader's defaults, the target is one of the inputs for 32\% of test patches, and ties between equally clear dates are broken differently by different NumPy versions and processors.`
   - New: `With the released loader's defaults, the target (the least cloudy date of the year) is also an input for 32\% of test patches, and when several dates are equally clear, the choice of target depends on the NumPy version and the processor.`
   - Why: The reader has not been told that the target is the clearest date, so 'ties between equally clear dates' is opaque; 'differently by different' is a repetition.
3. **P3** — `sec/0_abstract.tex:6` — keeps lines
   - Old: `All inputs are January--February acquisitions: 34\% of our targets, and 72\% of those another processor selects, lie more than 60 days from every input, and many inputs show snow that the targets lack.`
   - New: `All inputs are acquired in January or February, but targets come from any month: 34\% of our targets lie more than 60 days from every input (72\% of those selected on another processor), and many inputs show snow that the targets lack.`
   - Why: The subject '34% of our targets, and 72% of those another processor selects,' is a garden path, and the colon hides the cause (targets from any month).
4. **P6** — `sec/0_abstract.tex:8` — keeps lines
   - Old: `and by 1.8\dB with a rule partly chosen on test data.`
   - New: `and by 1.8\dB with a checkpoint rule partly chosen on test data.`
   - Why: 'a rule' is ambiguous in the abstract.
5. **P4** — `sec/0_abstract.tex:10` — keeps lines
   - Old: `On targets more than 60 days from every input it is 3\dB better, also on another processor's targets, and the composite-only network already has half of this margin. On fully observed patches it tends to be worse.`
   - New: `On targets more than 60 days from every input, selected on either processor, it is 3\dB better, but the composite-only network already has half of this margin. Where every pixel is clear in some input, it tends to be worse.`
   - Why: 'also on another processor's targets' is a tacked-on afterthought; 'fully observed patches' is defined only in Table 3.
6. ★ **P5** — `sec/0_abstract.tex:12` — keeps lines
   - Old: `For users of reconstructed images, a single benchmark score therefore says little about how well a gap in another season is filled.`
   - New: `For users of reconstructed images, a single score on this benchmark says little about how well a model fills a gap in another season.`
   - Why: 'therefore' does not follow from the ablation sentence before it (a moral-of-the-story close, a common machine tell); passive -> active.

#### Introduction

7. **C1** — `sec/1_intro.tex:4` — keeps lines
   - Old: `so Sentinel-2~\cite{drusch2012sentinel2}, which revisits`
   - New: `so the optical Sentinel-2 mission~\cite{drusch2012sentinel2}, which revisits`
   - Why: Tells a non-remote-sensing reader what Sentinel-2 is, before SAR is contrasted with it.
8. **P7** — `sec/1_intro.tex:8` — keeps lines
   - Old: `Reconstructed images then enter phenology curves, crop maps and change detection as if they were observations, and an error on one date becomes an error in the derived product.`
   - New: `Reconstructed images then enter phenology curves, crop maps and change detection as if they were observations. An error on one date becomes an error in the derived product.`
   - Why: Breaks one of four ', and' compound sentences in the first paragraph; the second clause is the point and deserves its own sentence.
9. **P8** — `sec/1_intro.tex:25` — adds 1 line
   - Old: `and are benchmarked on SEN12MS-CR-TS~\cite{ebel2022sen12mscrts}.`
   - New: `and are benchmarked on SEN12MS-CR-TS~\cite{ebel2022sen12mscrts}, a global set of year-long Sentinel-1 and Sentinel-2 time series.`
   - Why: First mention of the dataset in the body; one appositive is enough for KDD readers.
10. **P9** — `sec/1_intro.tex:27` — keeps lines
   - Old: `They can take several dates merged into one cloud-aware composite, losing each pixel's date and its distance from the target.`
   - New: `They can be fed several dates merged into one composite of clear pixels, which discards each pixel's date and its distance from the target.`
   - Why: 'losing' is a dangling participle (the network does not lose anything, the composite does); 'cloud-aware composite' is unexplained here.
11. ★ **P10** — `sec/1_intro.tex:28` — keeps lines
   - Old: `This paper asks what the benchmark measures, which gaps the individual dates help to fill, and how a network should use them.`
   - New: `This paper asks what the benchmark measures, and how a network should use the individual dates and which gaps they help to fill.`
   - Why: Three questions are posed but only 'the first' and 'the second' are answered; the second paragraph actually answers the second and third together. Two questions also avoid the rhetorical tricolon.
12. **P11** — `sec/1_intro.tex:31` — adds 1 line
   - Old: `The inputs are always the first acquisitions of the year, the target can come from any month (\cref{fig:teaser}), and at default settings the sampler can give the model its own target, picks different targets on different processors, and often pairs snowy inputs with snow-free targets.`
   - New: `The inputs are always the first acquisitions of the year, while the target can come from any month (\cref{fig:teaser}). At default settings, the sampler can also give the model its own target, picks different targets on different processors and often pairs snowy inputs with snow-free targets.`
   - Why: A 45-word list nested inside a list ('A, B, and C can D, E, and F'); split into the two facts it states.
13. **P12** — `sec/1_intro.tex:32` — adds 1 line
   - Old: `We therefore evaluate on frozen test dates without the target, re-run the baselines, and report results by gap and snow, with tests over whole regions of interest (ROIs).`
   - New: `We therefore fix the test dates, exclude the target from the inputs, re-run the baselines and report results by temporal gap and snow, with significance tests that treat each test region of interest (ROI) as one unit.`
   - Why: 'frozen test dates without the target' is ambiguous; 'tests over whole ROIs' does not say what is tested; serial comma made consistent.
14. **P13** — `sec/1_intro.tex:34` — keeps lines
   - Old: `For the second question, we add a temporal branch`
   - New: `For the second, we add a temporal branch`
   - Why: Follows P10.
15. ★ **P14** — `sec/1_intro.tex:41` — keeps lines
   - Old: `and find that the individual dates pay off mainly for targets in another season (\cref{sec:results}).`
   - New: `and find that our networks lead mainly on targets in another season (\cref{sec:results}).`
   - Why: CHECK: as written this contradicts Table 3. Temporal minus composite (Delta minus the last column) is +1.91 dB on near and +1.47 dB on far targets, and the ablation finds attention helps near targets. What the results support is that the lead over UnCRtainTS is confined to far targets.

#### Related work

16. **C2** — `sec/2_related.tex:12` — keeps lines
   - Old: `and CTGAN~\cite{huang2022ctgan} and PMAA~\cite{zou2023pmaa} fuse three cloudy dates with attention on Sen2\_MTC.`
   - New: `and CTGAN~\cite{huang2022ctgan} and PMAA~\cite{zou2023pmaa}, both evaluated on the Sen2\_MTC dataset, fuse three cloudy dates with attention.`
   - Why: Sen2_MTC is otherwise an unexplained token.
17. **P15** — `sec/2_related.tex:25` — keeps lines
   - Old: `We find that its test sampling can also leak the target into the inputs and mixes gap filling with seasonal prediction (\cref{sec:protocol}), and we resample whole ROIs to account for spatial correlation.`
   - New: `We show that its test sampling can also leak the target into the inputs and that it mixes gap filling with seasonal prediction (\cref{sec:protocol}). We also resample whole ROIs to account for spatial correlation.`
   - Why: 'can leak ... and mixes' breaks the parallel; one more ', and' chain removed.

#### Section 3

18. ★ **C3** — `sec/3_protocol.tex:29` — adds 1 line
   - Old: `lies in northern Queensland; we call it Australia 1868/73.`
   - New: `lies in northern Queensland; we call it Australia 1868/73 (ROI names give the region and two dataset identifiers, not years).`
   - Why: Names such as 'Africa 2017/32' read as years to anyone who does not know the SEN12MS folder scheme, and all data are from 2018.
19. ★ **C4** — `sec/3_protocol.tex:30` — keeps lines
   - Old: `Each ROI has 30 co-registered Sentinel-1 Ground Range Detected (GRD) and Sentinel-2 Level-1C (top-of-atmosphere) acquisitions from 2018, cut into $256{\times}256$ patches at 10\,m resolution.`
   - New: `Each ROI has 30 co-registered Sentinel-1 SAR and Sentinel-2 optical acquisitions from 2018 (Level-1C, i.e.\ top-of-atmosphere reflectance without atmospheric correction), cut into $256{\times}256$ patches at 10\,m resolution.`
   - Why: GRD is never used again in the main text (keep it in Appendix A); 'top-of-atmosphere' needs the gloss because Section 8 argues from it (illumination).
20. ★ **C5** — `sec/3_protocol.tex:31–33` — saves 2 lines
   - Old: `Optical reflectances are clipped to $[0,10^4]$ and divided by $10^4$, and SAR backscatter is clipped to $[-25,0]$\,dB and mapped to $[0,1]$, as in UnCRtainTS. ⏎ Cloud masks come from s2cloudless~\cite{zupanc2017s2cloudless} with UnCRtainTS settings (threshold 0.4, averaging window 4, dilation 2), and a date's cloud cover is the mean of its mask. ⏎ At 10\,m, the 2-pixel dilation`
   - New: `Images are scaled, and cloud masks computed with the s2cloudless detector~\cite{zupanc2017s2cloudless}, as in UnCRtainTS (\cref{app:data}); a date's cloud cover is the mean of its binary mask. ⏎ At 10\,m, the mask's 2-pixel dilation`
   - Why: These constants are repeated almost word for word in Appendix A; moving them saves space, points the reader to the appendix (never referenced so far) and glosses s2cloudless.
21. ★ **C6** — `sec/3_protocol.tex:35` — adds 1 line
   - Old: `Excluding these 76 changes our main paired differences by at most 0.03\dB.`
   - New: `Excluding these 76 changes our main paired differences in peak signal-to-noise ratio (PSNR) by at most 0.03\dB.`
   - Why: First dB value in the body; PSNR is never expanded anywhere in the paper.
22. **P16** — `sec/3_protocol.tex:51` — keeps lines
   - Old: `Models trained with the adjacent-date sampler rarely see the second task during training.`
   - New: `Models trained with the adjacent-date sampler rarely see the second task.`
   - Why: 'during training' repeats 'trained'.
23. **C7** — `sec/3_protocol.tex:55` — saves 1 line
   - Old: `(normalised difference snow index~\cite{hall1995modis} from B3 and B11 above 0.4, and B8 above 0.11)`
   - New: `(by a normalised difference snow index test~\cite{hall1995modis}, \cref{app:data})`
   - Why: Band numbers B3/B11/B8 appear here before any band is named; the exact thresholds are already in Appendix A ('Derived quantities').
24. **P17** — `sec/3_protocol.tex:66` — keeps lines
   - Old: `The UnCRtainTS code pins NumPy 1.18, which predates them, but the benchmark's Docker image does not, and the released precomputed statistics store cloud cover, not dates, so the tie is broken again at every load.`
   - New: `The UnCRtainTS code pins NumPy 1.18, which predates them, but the benchmark's Docker image does not. Because the released precomputed statistics store cloud cover rather than dates, the tie is broken again at every load.`
   - Why: A 38-word chain ', which ..., but ..., and ..., not ..., so ...' is the densest connector chain in the paper.
25. **P18** — `sec/3_protocol.tex:70` — keeps lines
   - Old: `Its lead over UnCRtainTS thus rises from 0.53\dB ($p{=}0.61$)`
   - New: `The temporal network's lead over UnCRtainTS thus rises from 0.53\dB ($p{=}0.61$; ROI-level test of \cref{sec:setup})`
   - Why: 'Its' can refer to UnCRtainTS; first p-value in the paper appears before the test is described.
26. **P19** — `sec/3_protocol.tex:79` — adds 1 line
   - Old: `Their table omits the PSNR of the least cloudy input, which is infinite when the target is an input, but other cloud masks or the tie-break (iv) may explain the gap.`
   - New: `Their table omits the PSNR of the least cloudy input, which would be infinite if targets were among the inputs; other cloud masks or the tie-break (iv) could also explain the gap.`
   - Why: The 'but' leaves the inference implicit; a reviewer has to reconstruct why the omission matters.

#### Section 4

27. **C8** — `sec/4_method.tex:6` — adds 1 line (C8, C9 and P20 together: +2)
   - Old: `(10\,m bands B2, B3, B4, B8)`
   - New: `(the 10\,m blue, green, red and near-infrared bands B2, B3, B4, B8)`
   - Why: Band numbers are Sentinel-2 conventions; Section 8 also relies on the reader knowing that B11/B12 are short-wave infrared.
28. **C9** — `sec/4_method.tex:6` — adds 1 line (see C8)
   - Old: `$s^k\in[0,1]^{2\times H\times W}$ (VV, VH)`
   - New: `$s^k\in[0,1]^{2\times H\times W}$ (VV and VH polarisations)`
   - Why: VV/VH unexplained.
29. **P20** — `sec/4_method.tex:7` — adds 1 line (see C8)
   - Old: `The goal is the target image $x_0$,`
   - New: `The goal is to predict the target image $x_0$,`
   - Why: A goal is an action, not an image.
30. **P21** — `sec/4_method.tex:72` — keeps lines
   - Old: `This is an MLP over sinusoids`
   - New: `The embedding $\phi$ is an MLP over sinusoids`
   - Why: Third 'This is ...' opener in Section 4; name the referent.
31. **C11** — `sec/4_method.tex:104` — keeps lines
   - Old: `LPIPS~\cite{zhang2018lpips} uses the AlexNet backbone on bands B2, B3 and B4 fed as red, green and blue (the reverse of the evaluation order), scaled to $[-1,1]$, with $\lambda{=}0.1$.`
   - New: `LPIPS~\cite{zhang2018lpips}, a learned perceptual distance, uses an AlexNet backbone fed with B2, B3 and B4 as red, green and blue (the reverse of the evaluation order in \cref{sec:setup}), scaled to $[-1,1]$; $\lambda{=}0.1$.`
   - Why: First use of LPIPS: expand it. Pairs with C13, which removes the near-duplicate sentence in Metrics.

#### Section 5

32. **P22** — `sec/5_setup.tex:5` — keeps lines
   - Old: `For training, the target is drawn uniformly`
   - New: `The training target is drawn uniformly`
   - Why: Repeats the paragraph title 'Training data.'
33. **C12** — `sec/5_setup.tex:20` — adds 1 line
   - Old: `PSNR (data range 1), RMSE, SSIM~\cite{wang2004ssim} (scikit-image, Gaussian window with $\sigma{=}1.5$) and spectral angle (SAM, in degrees)~\cite{kruse1993sam} use the four bands.`
   - New: `PSNR (data range 1), RMSE, structural similarity (SSIM)~\cite{wang2004ssim} (scikit-image, Gaussian window with $\sigma{=}1.5$) and the spectral angle between predicted and true spectra (SAM, in degrees)~\cite{kruse1993sam} use the four bands.`
   - Why: SSIM and SAM are never expanded; SAM is the one an ML reader is least likely to know.
34. **C13** — `sec/5_setup.tex:21` — saves 1 line
   - Old: `LPIPS~\cite{zhang2018lpips} uses AlexNet on B4, B3 and B2 as red, green and blue, with reflectance mapped linearly from $[0,1]$ to $[-1,1]$.`
   - New: `LPIPS takes B4, B3 and B2 as red, green and blue, mapped linearly to $[-1,1]$.`
   - Why: Near-duplicate of the LPIPS sentence in Section 4.5 (same citation twice in one page).
35. **C14** — `sec/5_setup.tex:26` — adds 1 line
   - Old: `we report the $p$-value of an exact two-sided sign-flip test over ROIs, and the 95\% interval`
   - New: `we report the $p$-value of an exact two-sided sign-flip test that flips the signs of whole ROIs (\cref{app:data}), and the 95\% interval`
   - Why: 'sign-flip test over ROIs' is opaque to most KDD readers; points to the Appendix A derivation, which is otherwise orphaned.
36. **C15** — `sec/5_setup.tex:34` — keeps lines
   - Old: `validate every two epochs with five steps.`
   - New: `validate every two epochs with five sampling steps.`
   - Why: 'five steps' is ambiguous next to optimiser steps.
37. **P23** — `sec/5_setup.tex:42` — keeps lines
   - Old: `Both networks use $\beta{=}0.8$, restored after a uniform loss`
   - New: `Both networks use $\beta{=}0.8$, to which we returned after a uniform loss`
   - Why: 'restored after' is hard to parse.

#### Section 6

38. **P24** — `sec/6_results.tex:58–59` — saves 1 line
   - Old: `\Cref{tab:main} compares the methods, and \cref{tab:diffs} gives the paired differences between the temporal network and UnCRtainTS. ⏎ All learned models outperform the three trivial baselines in overall PSNR.`
   - New: `All learned models outperform the three trivial baselines in overall PSNR (\cref{tab:main}); \cref{tab:diffs} gives the paired differences between the temporal network and UnCRtainTS.`
   - Why: Throat-clearing opener ('Table 2 compares the methods'); the table captions already say this.
39. **P25** — `sec/6_results.tex:72–73` — keeps lines
   - Old: `Its higher mean SSIM also comes from that ROI, since its SSIM is higher on only 4 ROIs. ⏎ Its LPIPS is lower on \lpRoisUnc{} ROIs, as expected from the LPIPS term in our loss, and its spectral angle on 9.`
   - New: `The higher mean SSIM also comes from that ROI: SSIM is higher on only 4 ROIs. ⏎ LPIPS, which our loss includes, is lower on \lpRoisUnc{} ROIs and the spectral angle on 9.`
   - Why: Three consecutive 'Its' frames ('Its higher ... its SSIM ... Its LPIPS ... its spectral angle').
40. **P26** — `sec/6_results.tex:117–118` — keeps lines
   - Old: `Our networks have probably learned to remove snow. ⏎ Snowy dates, which s2cloudless often flags as cloud, rarely become training targets for any model, and our random training inputs often pair them with snow-free targets, whereas adjacent dates share the target's season.`
   - New: `Our networks have probably learned to remove snow: snowy dates, which s2cloudless often flags as cloud, rarely become training targets for any model, and our random training inputs often pair them with snow-free targets. ⏎ UnCRtainTS was trained on adjacent dates, which share the target's season.`
   - Why: The 'whereas' clause has no clear subject (whose adjacent dates?); the contrast with UnCRtainTS is the point.
41. **P27** — `sec/6_results.tex:125` — keeps lines
   - Old: `all $p{\le}0.016$), and the margin survives leaving out any one ROI or the snow patches and holds on the second target set of (iv).`
   - New: `all $p{\le}0.016$). The margin survives leaving out any one ROI or the snow patches and holds on the second target set of (iv).`
   - Why: 55-word sentence; the robustness check is a separate finding.
42. **P28** — `sec/6_results.tex:153–154` — saves 1 line
   - Old: `Probes alter the trained seed-42 temporal network at test time. ⏎ We run them on CPU, where the unaltered network scores 29.13\dB.`
   - New: `We alter the trained seed-42 temporal network at test time, on CPU, where the unaltered network scores 29.13\dB.`
   - Why: 'Probes. Probes alter ...' echoes the run-in head.
43. **P29** — `sec/6_results.tex:155–156` — saves 1 line
   - Old: `Dropping the clear-fraction bias of \cref{eq:attn} or the null token lowers PSNR to 18.2 and 22.1\dB, the latter by 12.8\dB on never-observed pixels and not on fully observed patches. ⏎ Replacing each SAR channel by its patch mean costs 0.79\dB ($p{=}0.009$, 10 of 13 ROIs), on never-observed pixels and not on fully observed patches.`
   - New: `Dropping the clear-fraction bias of \cref{eq:attn} or the null token lowers PSNR to 18.2 and 22.1\dB, and replacing each SAR channel by its patch mean costs 0.79\dB ($p{=}0.009$, 10 of 13 ROIs). ⏎ The null-token and SAR losses fall on never-observed pixels (12.8\dB for the null token), not on fully observed patches.`
   - Why: The same phrase 'on never-observed pixels and not on fully observed patches' ends two consecutive sentences.

#### Sections 7–9 (Discussion, Limitations and Ethical Considerations, Conclusion)

44. ★ **P38** — `sec/7_conclusion.tex:1–8` — saves 6 lines plus the section heading (about 2.5 lines); with P39 the net saving is about 2–3 lines
   - Old: `\section{Discussion} ⏎ \label{sec:discussion} ⏎  ⏎ In operational use, pixels that a nearly simultaneous input shows clear are better copied from that input: on such pixels, the temporal network scores lower than UnCRtainTS and the nearest-clear-pixel baseline (\cref{sec:when}). ⏎ Unlike UnCRtainTS, the network gives no confidence measure. ⏎ It also removes snow even when the target date is snowy, which rules it out for snow monitoring. ⏎  ⏎ `
   - New: ``
   - Why: A three-sentence 'Discussion' section reads as a stub left over from the conversion. Its content is advice to users; move it into the Conclusion (see P39).
45. **P30** — `sec/7_conclusion.tex:4` — adds 1 line
   - Old: `In operational use, pixels that a nearly simultaneous input shows clear are better copied from that input:`
   - New: `In operational use, a pixel that is clear in an input acquired close to the target date is better copied from that input:`
   - Why: 'pixels that a nearly simultaneous input shows clear' is hard to parse.
   - Note: use this only if Section 7 stays; otherwise apply P38 and P39.
46. **P31** — `sec/7_conclusion.tex:20` — keeps lines
   - Old: `Our evidence rests on two seeds, mixed checkpoint rules, one benchmark and $T{=}3$, and lacks inference times and networks trained without SAR or with direct regression instead of the bridge of \cref{eq:bridge}.`
   - New: `Our evidence rests on two seeds, mixed checkpoint rules, one benchmark and $T{=}3$. We have not measured inference times or trained networks without SAR or with direct regression instead of the bridge of \cref{eq:bridge}.`
   - Why: 'evidence ... lacks networks' is a category error; two sentences are also easier to update when the TODO experiments land.
47. **P32** — `sec/7_conclusion.tex:26` — keeps lines
   - Old: `The 13 test ROIs lie between 34$^\circ$S and 49$^\circ$N,`
   - New: `The 13 test ROIs cover only 34$^\circ$S to 49$^\circ$N,`
   - Why: 'only' flags the coverage bias that KDD's ethics checklist asks about, without adding a sentence.
48. ★ **P33** — `sec/7_conclusion.tex:30` — keeps lines
   - Old: `Used as evidence of the state of a field, a flood or a forest clearing on that date, such pixels could mislead decisions in agriculture, insurance or law enforcement.`
   - New: `Used as evidence of what a field or forest looked like on that date, for example in an insurance claim or a deforestation case, such pixels could mislead.`
   - Why: Two tricolons in one sentence ('a field, a flood or a forest clearing'; 'agriculture, insurance or law enforcement') is the most template-like sentence in the paper.
49. **P34** — `sec/7_conclusion.tex:31` — keeps lines
   - Old: `We therefore recommend distributing reconstructions with a per-pixel flag for pixels that no input observed and the gap to the nearest clear input.`
   - New: `We therefore recommend distributing reconstructions with two per-pixel layers: a flag for pixels that no input observed, and the gap in days to the nearest clear input.`
   - Why: Mis-parses as 'a flag for [pixels that no input observed and the gap]'.
50. **P35** — `sec/7_conclusion.tex:32` — keeps lines
   - Old: `Each network we report took about nine days to train on one V100 GPU (\cref{sec:setup}).`
   - New: `As for compute, each network we report took about nine days to train on one V100 GPU (\cref{sec:setup}).`
   - Why: Reads as an orphan fact at the end of the ethics paragraph; say why it is there.
51. **P36** — `sec/7_conclusion.tex:38` — keeps lines
   - Old: `Compared with UnCRtainTS, the temporal network is better on far targets, on both target sets, and on one snowy ROI and tends to be worse on observed pixels of near targets, and the overall score averages these differences away.`
   - New: `Compared with UnCRtainTS, the temporal network is better on far targets (on both target sets) and on one snowy ROI, but tends to be worse on observed pixels of near targets. The overall score averages these differences away.`
   - Why: 'on both target sets' reads as a third list item, and the sentence has three 'and's.
52. **P37** — `sec/7_conclusion.tex:39` — keeps lines
   - Old: `We recommend that evaluations on this benchmark exclude the target from the inputs, break ties with a stable sort, report results by temporal gap and snow, and resample ROIs rather than patches, and that papers share their exact test dates and state the bands used.`
   - New: `We recommend that evaluations on this benchmark exclude the target from the inputs (i), report results by temporal gap and snow (ii, iii), break ties with a stable sort (iv) and resample ROIs rather than patches, and that papers share their exact test dates and state the bands used (vi).`
   - Why: Ties each recommendation to the audited property in Table 1, which is what an AI-for-science reviewer will want to check.
53. **P39** — `sec/7_conclusion.tex:39 (after P37)` — adds about 6 lines (counted in P38)
   - Old: `and that papers share their exact test dates and state the bands used (vi). ⏎ `
   - New: `and that papers share their exact test dates and state the bands used (vi). ⏎  ⏎ For users of reconstructed images, a pixel that is clear in an input acquired close to the target date is better copied from that input, because on such pixels the temporal network scores lower than UnCRtainTS and the nearest-clear-pixel baseline (\cref{sec:when}). Unlike UnCRtainTS, the network gives no confidence measure, and it removes snow even when the target date is snowy, which rules it out for snow monitoring. ⏎ `
   - Why: Pairs the evaluator recommendations with user advice, which is the AI-for-science angle; saves a section heading.

#### Appendix

54. **C16** — `sec/8_appendix.tex:27` — keeps lines
   - Old: `An input counts as snowy if pixels that the cloud mask labels clear and whose normalised difference snow index from B3 and B11 exceeds 0.4, with B8 above 0.11, cover at least 5\% of the patch.`
   - New: `An input counts as snowy if at least 5\% of the patch is labelled clear by the cloud mask and has $\mathrm{NDSI}=(\mathrm{B3}-\mathrm{B11})/(\mathrm{B3}+\mathrm{B11})>0.4$~\cite{hall1995modis} and $\mathrm{B8}>0.11$ (green, short-wave infrared and near-infrared reflectance).`
   - Why: Garden-path sentence; give the index formula, since C7 now points here.
55. **C17** — `sec/8_appendix.tex:31–32` — adds 1 line
   - Old: `let $S_r$ be the sum of $d_i$ over the patches of ROI $r$ and $N$ the number of patches. ⏎ The test statistic is $|\sum_r S_r|/N$, the patch-weighted mean difference.`
   - New: `let $S_r$ be the sum of $d_i$ over the patches of ROI $r$, $R$ the number of ROIs and $N$ the number of patches. ⏎ The test statistic is $|\sum_r S_r|/N$, the absolute patch-weighted mean difference.`
   - Why: $R$ is used ($2^R$) but never defined; the statistic is the absolute value.

## 5. Format fixes

Tested in the build (same notation as Section 4).

1. **F15** — `main.tex:50` — keeps lines (title stays three lines, now balanced)
   - Old: `\title{What Does SEN12MS-CR-TS Measure? A Protocol Audit and Cloud-Aware Temporal Attention for SAR--Optical Cloud Removal}`
   - New: `\title[What Does SEN12MS-CR-TS Measure?]{What Does SEN12MS-CR-TS Measure?\\ A Protocol Audit and Cloud-Aware Temporal Attention\\ for SAR--Optical Cloud Removal}`
   - Why: Running head repeats the full 115-character title; the last title line is one word.
2. **F13** — `sec/3_protocol.tex:14–16` — keeps lines
   - Old: `    (iii) & Snow in inputs, rarely in targets & 448 patches (12\%) against 46 snowy targets & results without snow \\ ⏎     \midrule ⏎     (iv)`
   - New: `    (iii) & Snow in inputs, rarely in targets & 448 patches (12\%) against 46 snowy targets & results without snow \\ ⏎     (iv)`
   - Why: Row (iv) floats between the two groups; the text counts it among the four that change what is measured.
3. **F14** — `sec/4_method.tex:4, sec/4_method.tex:10, sec/4_method.tex:67, sec/4_method.tex:96, sec/6_results.tex:57, sec/6_results.tex:110, sec/6_results.tex:141` — keeps lines
   - Old: `\subsection{Problem setup}`
   - New: `\subsection{Problem Setup}`
   - Old: `\subsection{Composite and bridge}`
   - New: `\subsection{Composite and Bridge}`
   - Old: `\subsection{Temporal fusion}`
   - New: `\subsection{Temporal Fusion}`
   - Old: `\subsection{Training objective}`
   - New: `\subsection{Training Objective}`
   - Old: `\subsection{Main comparison}`
   - New: `\subsection{Main Comparison}`
   - Old: `\subsection{Stratified analysis}`
   - New: `\subsection{Stratified Analysis}`
   - Old: `\subsection{Ablation and probes}`
   - New: `\subsection{Ablation and Probes}`
   - Why: ACM headings are in title case (sections are upper-cased by acmart, subsections are not).
4. **F9** — `sec/4_method.tex:29` — adds 1 line
   - Old: `One, three and ten steps give 29.07, 29.10 and 28.83\dB (seed 42): at test time, the network trained on this bridge acts as a one-pass regressor.`
   - New: `One, three and ten steps give 29.07, 29.10 and 28.83\dB (seed 42, \cref{tab:steps}): at test time, the network trained on this bridge acts as a one-pass regressor.`
   - Why: Table 6 is never referenced from the main text.
5. **F1** — `sec/4_method.tex:70` — keeps lines
   - Old: `A shared encoder processes each date's $[x^k, m^k, s^k]$ (7 channels) with one NAFBlock at each of the three finest resolutions, and returns features`
   - New: `A shared encoder processes the 7-channel stack $[x^k, m^k, s^k]$ of each date with one NAFBlock at each of the three finest resolutions and returns features`
   - Why: Removes the only overfull line in the paper (3.8 pt, Section 4.4 'Date encoder').
6. ★ **F10** — `sec/6_results.tex:3–6, sec/6_results.tex:16–18` — saves lines (F10–F12 together: about 5 lines, measured in the build)
   - Old: `\caption{\textbf{Paired PSNR differences} (dB, our protocol) with 95\% intervals and $p$-values from the ROI sign-flip test, and ROIs ahead (of those with ${\ge}20$ patches). ⏎   \emph{Fully observed}: no never-observed pixels. \emph{Comp.}: composite network. \emph{UnCRt.}: UnCRtainTS. ⏎   $\Delta$ minus the last column gives temporal $-$ composite. ⏎   Far targets: $p{=}0.03$ if Europe 2017/108 and W.\,Asia 1868/100, 90\,km apart on the Sea of Marmara, count as one cluster.}`
   - New: `\caption{Paired PSNR differences (dB, our protocol) with 95\% intervals, ROIs ahead and $p$-values from the ROI sign-flip test.}`
   - Old: `    \tableinput{../paper/tables/diffs.tex} ⏎     \bottomrule ⏎   \end{tabular}`
   - New: `    \tableinput{../paper/tables/diffs.tex} ⏎     \bottomrule ⏎   \end{tabular} ⏎   \par\smallskip\parbox{\linewidth}{\footnotesize\raggedright ROIs ahead: of those with ${\ge}20$ patches. \emph{Fully observed}: no never-observed pixels. Comp.: composite network; UnCRt.: UnCRtainTS. $\Delta$ minus the last column gives temporal $-$ composite. Far targets: $p{=}0.03$ if Europe 2017/108 and W.\,Asia 1868/100, 90\,km apart on the Sea of Marmara, count as one cluster.}`
   - Why: Caption is 7 bold lines. Keep the title in the caption and move the key to a normal-weight note under the table.
7. **F11** — `sec/6_results.tex:23–28, sec/6_results.tex:34, sec/6_results.tex:36–38` — saves lines (see F10)
   - Old: `\caption{\textbf{Per-ROI PSNR} (dB, our protocol). ⏎   \emph{Lat.}: latitude. \emph{Far}: \% of patches with the target over 60 days from every input. ⏎   \emph{Never}: mean \% of the patch cloudy in all inputs. ⏎   \emph{Snow}: \% of patches where an input shows snow that the mask labels clear on at least 5\% of the patch. ⏎   $\Delta$: temporal network (\emph{temp.}) $-$ UnCRtainTS (\emph{UnCRt.}), computed before rounding. ⏎   $^\dagger$\,Copied into the training archive.}`
   - New: `\caption{Per-ROI PSNR (dB, our protocol) and properties of each test ROI.}`
   - Old: `ROI & lat. & far & never & snow & UnCRt. & temp. & $\Delta$ \\`
   - New: `ROI & Lat. & Far & Never & Snow & UnCRt. & Temp. & $\Delta$ \\`
   - Old: `    \tableinput{../paper/tables/roi.tex} ⏎     \bottomrule ⏎   \end{tabular}`
   - New: `    \tableinput{../paper/tables/roi.tex} ⏎     \bottomrule ⏎   \end{tabular} ⏎   \par\smallskip\parbox{\linewidth}{\footnotesize\raggedright Far: share (\%) of patches whose target is over 60 days from every input. Never: mean share (\%) of the patch cloudy in all inputs. Snow: share (\%) of patches with a snowy input, property (iii). $\Delta$: temporal (Temp.) $-$ UnCRtainTS (UnCRt.), before rounding. $^\dagger$\,Copied into the training archive.}`
   - Why: Caption is 6 bold lines and starts two glosses with a bare '%'.
8. **F2** — `sec/6_results.tex:71` — adds 1 line
   - Old: `The temporal network is ahead on 6 of 13 ROIs with a median ROI difference`
   - New: `The temporal network is ahead on 6 of 13 ROIs (\cref{tab:roi}) with a median ROI difference`
   - Why: Table 4 is first discussed here but first referenced only in Section 6.2.
9. **F12** — `sec/6_results.tex:92–95, sec/6_results.tex:105–107, sec/6_results.tex:98–99` — saves lines (see F10)
   - Old: `\caption{\textbf{Ablation} (seed 42, 3 steps). ⏎   Row 3 adds all dates, masks, offsets and the target day of year to row 2 as input channels, and row 4, the temporal network, fuses them by attention instead. Row 5 removes the target day of year from $e$. ⏎   $\Delta$: PSNR change (dB) from the row above (last row: from row 4). ⏎   Rows 1 and 4: best-validation checkpoints (epochs 94, 60).}`
   - New: `\caption{Ablation from the composite to the temporal network (seed 42, 3 sampling steps).}`
   - Old: `    \tableinput{../paper/tables/ablation.tex} ⏎     \bottomrule ⏎   \end{tabular}`
   - New: `    \tableinput{../paper/tables/ablation.tex} ⏎     \bottomrule ⏎   \end{tabular} ⏎   \par\smallskip\parbox{\linewidth}{\footnotesize\raggedright +\,stacked dates: all dates, masks, offsets and the target day of year as input channels. +\,attention (the temporal network): the same inputs fused by attention instead. W/o target date: $\mathrm{doy}^\ast$ removed from $e$. $\Delta$: PSNR change (dB) from the row above (last row: from +\,attention). Composite network and +\,attention: best-validation checkpoints (epochs 94, 60).}`
   - Old: `  \setlength{\tabcolsep}{1.2pt} ⏎   \begin{tabular}{@{}lccccc@{}}`
   - New: `  \setlength{\tabcolsep}{3.5pt} ⏎   \begin{tabular}{@{}lccccc@{}}`
   - Why: Caption is 7 bold lines and refers to unnumbered rows by number.
10. **F3** — `sec/6_results.tex:138` — keeps lines
   - Old: `Pasting back the clear composite pixels from dates within 30 days of the target raises`
   - New: `Pasting back the clear composite pixels from dates within 30 days of the target (\cref{tab:paste}) raises`
   - Why: Table 7 / Appendix B is never referenced from the main text.
11. **F4** — `sec/7_conclusion.tex:12` — saves 1 line
   - Old: `Our networks read and reconstruct the four 10\,m bands, and the baselines read all thirteen.`
   - New: `Our networks read and reconstruct the four 10\,m bands, and the baselines read all 13.`
   - Why: '13 bands' everywhere else.
12. **F5** — `sec/8_appendix.tex:8` — keeps lines
   - Old: `(Africa, America, Asia East, Asia West and Europe), each with 30 co-registered Sentinel-1 GRD and Sentinel-2 Level-1C acquisitions`
   - New: `(Africa, America, East Asia, West Asia and Europe), each with 30 co-registered Sentinel-1 Ground Range Detected (GRD) and Sentinel-2 Level-1C acquisitions`
   - Why: 'East Asia' and 'E. Asia' elsewhere; GRD now expanded here (see C4).
13. **F6** — `sec/8_appendix.tex:10` — keeps lines
   - Old: `(\cref{sec:protocol}, property v)`
   - New: `(property (v), \cref{sec:protocol})`
   - Why: Main text writes '(v)'/'property (iii)'.
14. **F7** — `sec/8_appendix.tex:22` — keeps lines
   - Old: `(property iv)`
   - New: `(property (iv))`
   - Why: Same.
15. **F8** — `sec/8_appendix.tex:47` — keeps lines
   - Old: `This is the validation--test difference of \cref{sec:protocol} (property ii), and it is why`
   - New: `This reflects the validation--test difference of property (ii) (\cref{sec:protocol}) and is why`
   - Why: Same; one fewer ', and it is'.

### Format items not tested in the build (no effect on length unless noted)

- **F16 Figure descriptions.** acmart warns "A possible image without description" for Figures 1–4. ACM requires `\Description{...}` for accessibility in the final version, so add one sentence per figure now (`main.tex`/`sec/*.tex` after each `\includegraphics` or `\input{...method}`). Keeps lines.
- **F17 Caption weight.** acmart sets the whole caption in bold, so the `\textbf{...}` lead-ins in every caption have no visible effect. Drop them, or keep them harmlessly. The real problem is caption length (F10–F12). If more space is needed, the same short-caption-plus-note treatment applies to Table 2 (4 full-width bold lines, about 3 column lines saved) and the Figure 1 caption, whose last line is the single word "days." (end it with "(target excluded from the inputs; dashed: 60 days)").
- **F18 CCS concepts and keywords.** Both concepts are fine. For a benchmark audit at KDD, add *General and reference → Evaluation* at 300 (generate the XML with the ACM CCS tool at dl.acm.org/ccs rather than typing the ID). Add the keywords *data leakage*, *reproducibility* and *remote sensing*, which KDD reviewers search for.
- **F19 References.** Only 4 of 41 entries carry a DOI (refs 7, 12, 29, 40). ACM-Reference-Format expects DOIs where they exist, so add them to the journal articles (TGRS, RSE, ISPRS, Patterns, Ecography, Nature Communications) or remove them all. Ref. 8 has an abbreviated journal name ("Statist. Sci.") while all others are spelled out. s2cloudless is cited as a Medium post; that is acceptable, but a reviewer may prefer the Sentinel Hub repository or a peer-reviewed cloud-mask comparison alongside it.
- **F20 Copernicus attribution.** Figures 2 and 3 show modified Sentinel imagery. The Copernicus data policy asks for "Contains modified Copernicus Sentinel data [2018]". Put it in the acknowledgments (1 line) or at the end of the Figure 3 caption.
- **F21 Dataset license.** *Ethical considerations* says the data are open but gives no license or terms for SEN12MS-CR-TS. State them (check the dataset's landing page) in Appendix A or in the ethics paragraph. KDD's checklist asks about consent and licensing.
- **F22 Code link placement.** The track allows no links in the rebuttal, so the repository URL must be in the PDF. Besides *Availability*, put it at the end of the abstract ("... evaluation code at <URL>.") or in a first-page footnote, where reviewers look for it. Adds about 1 line to the abstract column.
- **F23 Dataset name line breaks.** "SEN12MS-CR-TS" breaks at a hyphen in the abstract (page 1, lines 15–16) and in the Table 1 caption. A macro such as `\newcommand{\sen}{SEN12MS\nobreakdash-CR\nobreakdash-TS}` prevents this (`\nobreakdash` needs amsmath, which acmart loads); `\emergencystretch` already guards against the resulting overfull lines.
- **F24 Math relation spacing.** Inline relations are written tight (`$T{=}3$`, `$p{<}0.05$`, 37 instances), a CVPR-template habit. A few are not (`$t<1$` and `$\ell\le2$` in Sec. 4, `$p\ge0.05$` in Appendix A). ACM papers normally use standard spacing. Either way, make it consistent. Switching everything to standard spacing may cost 1–2 lines.
- **F25 Serial comma.** The paper mostly omits the serial comma ("crop, forest and land-cover") but uses it at intro l. 28, 31 and 32. P10, P11 and P12 fix the intro. Conclusion l. 39 used one because its items contain "and"; with the property markers that P37 adds, it is no longer needed.
- **F26 "frozen".** "Frozen test dates/targets/dates" appears 11 times, and Sec. 3 (iii) also has "frozen ponds". Either gloss it at first use in the abstract ("fixed, released test dates") or replace it with "fixed" throughout. Optional.
- **F27 Section titles in the source.** acmart upper-cases `\section` titles in print, but the PDF bookmarks show the source text. Use title case there too: "Related Work", "SEN12MS-CR-TS and Its Test Protocol", "Experimental Setup". Keeps lines.
- **F28 acmart version.** Tectonic's bundle uses acmart v1.83 (2022). The current ACM template is v2.x. Before submitting, compile once with a current TeX Live or Overleaf acmart and re-check that REFERENCES still starts on page 8. Most layout is the same, but the page limit leaves no margin for surprises.
- **F29 Figure fonts.** Figures 1 and 4 use a Times-like font, while the body is Linux Libertine. Optional: set matplotlib to Libertine (or Biolinum) for a uniform look.
- **F30 Appendix floats.** Tables 6 and 7 use `[h]`, and the last page has a 1.9 pt overfull vbox ("while \output is active", main.tex:90). This is harmless; `[t]` or `[!h]` removes it.

Checked and fine: section and table/figure references print as "Section 4", "Table 2", "Figure 3", "Eq. (1)" and (after the C items) "Appendix A". Table captions sit above tables and figure captions below figures. Floats sit on the page of, or the page after, their first mention; Table 2 is mentioned first on p. 3 and placed on p. 5, which is acceptable for a table\*. Run-in `\paragraph` heads are acmart's italic style, with the period supplied in the source. British spelling is consistent (normalise, initialise, favour, colour). There are no widowed section heads. Footnote use is minimal and correct. The single-blind author block and the `review` line numbers are as the call requires.

## 6. Jargon a KDD AI-for-science reader may not know

| Term | First use | Status | Fix |
|---|---|---|---|
| SEN12MS-CR-TS | abstract l. 3; intro l. 25 | never described | P1, P8 |
| SAR | abstract l. 3 | expanded only in intro | P1 |
| s2cloudless | Sec. 3 l. 32 | bare name | C5 ("the s2cloudless detector") |
| GRD | Sec. 3 l. 30 | expanded, never used again in the main text | C4 (move to App. A, F5) |
| Level-1C / top-of-atmosphere | Sec. 3 l. 30 | "(top-of-atmosphere)" with no meaning; Sec. 8 argues from it | C4 |
| ROI names ("Africa 2017/32") | Sec. 3 l. 29 | read as years | C3 |
| ROI-level tests, sign-flip test | intro l. 32; Sec. 5 l. 26 | opaque | P12, C14 |
| PSNR, SSIM, SAM | abstract; Sec. 5 l. 20 | never expanded | C6, C12 |
| LPIPS | Sec. 4.5 l. 104 | never expanded | C11 |
| B2/B3/B4/B8/B11 | Sec. 3 l. 55 | band numbers with no colours | C7, C8, C16 |
| VV, VH | Sec. 4.1 l. 6 | unexplained | C9 |
| NDSI | Sec. 3 l. 55 | named, formula missing | C16 |
| fully observed, never observed | abstract l. 10; intro l. 41 | defined only in captions and Sec. 5 | P4; optional: "never-observed (always cloudy) area" in intro l. 41 |
| Sen2_MTC | Sec. 2 l. 12 | bare name | C2 |
| frozen test dates | abstract l. 9 | undefined | F26 |

## 7. Notes on the newly written parts

- **Abstract.** The first sentence is concrete and domain-grounded; keep it. The last sentence (the release) is fine. The penultimate one is the weak point (P5). In between, P2 to P4 fix the three hardest sentences to parse. At 287 words the abstract is long for KDD but has no hard limit; check the OpenReview field limit when registering on 18 Jan. If it must shrink, cut l. 11 (the ablation sentence) first, since it is the least important to a domain reader.
- **Intro, paragraph 2 and contributions.** Paragraph 2 repeats Related Work almost word for word (U-TAE, UnCRtainTS, DSen2-CR, DB-CR) and leans on terms it has not explained (P8, P9). "are larger and use more elaborate losses" leaves the comparison implicit ("larger than these"). The question frame does not match the answers (P10, P13). Contribution 2's conclusion contradicts Table 3 (P14). This is the single item a careful reviewer is most likely to catch.
- **Section 7 (Discussion).** At three sentences it looks vestigial. Either merge it into the Conclusion (P38+P39, saves a heading), or, if you want to use the free third of a page, turn it into a real discussion for domain users: which gaps a model should be trusted to fill, what gap-stratified scores mean for phenology or crop-mapping pipelines, and why validation on near targets misleads model selection. All of that is already argued in Secs. 3 and 6 and needs no new results.
- **Section 8.** *Limitations* is a clean list of nine short declaratives. Only P31 (a category error) and F4 need changing. *Ethical considerations* covers privacy, consent, bias and misuse as the call asks, but reads as the most templated paragraph in the paper (P33). The recommendation sentence mis-parses (P34), and the compute sentence is unmotivated (P35). Add the license (F21) and the Copernicus attribution (F20). *Availability* belongs with the URL in the abstract or in a footnote (F22).
- **Appendix A.** It is useful and meets the track's data-description requirement, but it is never referenced from the main text (fixed by C5, C7 and C14). It repeats Sec. 3 nearly verbatim, which C5 resolves by keeping the constants only here. For the call's "how the data were managed", add one sentence naming the manifest file format, its columns and where it is archived (author to supply). A small table of manifest columns would read better than the 58-word list in *Frozen test dates*. C16 and C17 fix the two definitions a statistician would query.
- **Appendix B.** It reads well. Its two tables are now referenced from Secs. 4.2 and 6.2 (F9, F3).

## 8. How this was checked

- Pattern counts: regex over the de-TeXed running text (`/private/tmp/claude-501/s/982523937841/scratchpad/kdd1_style/count.py`, `openers.py`).
- Rewrites: every old string is verbatim from the repository and matches exactly once (P39 matches after P37 is applied). All rewrites were applied together and built without errors or overfull lines (`.../kdd1_style/b_all/paper_kdd/main.pdf`). The edit lists are in `.../kdd1_style/edits.py` and `edits_fmt.py` and can be applied with `apply.py`.
- Line effects: per-paragraph line counts at `\columnwidth` in the real document (`measure.py`, `measure2.py`).
- Layout: pages rendered at 70 and 150 dpi and inspected; the box warnings were read from the tectonic log.
