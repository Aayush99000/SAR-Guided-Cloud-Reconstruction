# Round 5: style and format review

Reviewer role: EarthVision area chair and copy-editor for remote-sensing journals (IEEE TGRS, ISPRS).
Question: why does the paper read as machine-written, and why does it not look like a published EarthVision paper?
Scope: wording, structure and formatting only. No paper files were edited. Numbers in the rewrites below are copied from the current sources. PROBEA/B/C and the \TODO boxes are ignored, as instructed.

## Verdict in one paragraph

The science is careful, but the prose looks like reviewer-response notes compressed into sentences. Three things give it away:

- **Density.** The paper puts 4 to 10 times as many decimal numbers per 100 words into its prose as published EarthVision papers. It uses about 20 times as many semicolons, and two to three times the share of sentences over 35 words.
- **No interpretation.** Results paragraphs list numbers but rarely say what a table shows or what a number means.
- **Unusual voice.** It uses a set of compressed or figurative phrases ("hands models their target", "the tie is broken by the CPU", "a lead half shared by the network that sees no dates", "erase snow") and leaves lab-notebook asides in the text ("whose epoch-100 files were lost", "we adopted the last epoch after seeing this").

The format also departs from the venue. There is no page-1 figure, though all five EarthVision papers checked have one. The audit, which is contribution 1, has no figure or table of its own. Captions run 2 to 4 times the venue's length. The bootstrap intervals and sign-flip p-values are a genuine strength (none of the reference papers report any uncertainty), but they sit in the running text instead of a table.

All of this can be fixed without new experiments, and the priority list below saves space overall.

---

## How this review was done

**Reference papers** (Step 1). These are stored, with pdftotext output, in `/private/tmp/claude-501/s/982523937841/scratchpad/refpapers/`.

| File | Paper | Venue | Source |
|---|---|---|---|
| `ev23_uncrtaints.pdf` | Ebel et al., UnCRtainTS (main baseline) | CVPR Workshops 2023, EarthVision | arXiv 2304.05464 |
| `ev23_l1bsr.pdf` | Nguyen et al., L1BSR: self-supervised SISR of Sentinel-2 L1B | EarthVision 2023 | arXiv 2304.06871 |
| `ev24_crosssensor_sr.pdf` | Okabayashi et al., Cross-sensor super-resolution of irregularly sampled Sentinel-2 time series | EarthVision 2024 | arXiv 2404.16409 |
| `ev24_ood_diffusion.pdf` | Detecting out-of-distribution EO images with diffusion models (ODEED) | EarthVision 2024 | arXiv 2404.12667 |
| `ev25_codex.pdf` | CoDEx: combining domain expertise for spatial generalization | EarthVision 2025 | arXiv 2504.19737 |
| `tgrs23_utilise.pdf` | Stucker et al., U-TILISE (cloud removal, remote-sensing venue) | IEEE TGRS 61, 2023 | arXiv 2305.13277 |

**Why arXiv and not CVF.** openaccess.thecvf.com answered HTTP 403 to every request, including the direct UnCRtainTS PDF URL. A retry with browser headers was blocked by the session's permission classifier, so I did not pursue CVF further. Instead I took the arXiv versions of papers whose arXiv metadata names EarthVision 2023, 2024 or 2025 as the venue; UnCRtainTS is the known CVPRW 2023 EarthVision paper. Camera-ready and arXiv versions differ only in header and footer, so the conventions measured below are unaffected.

**Our paper.**
- `paper/main.pdf` (16:37) predates the latest source edits (16:58 to 17:01), so I rebuilt the current sources in the scratchpad with tectonic.
- Review build: the main text runs about 6 lines onto page 9 because of the four \TODO boxes.
- With `\TODO` disabled, the main text ends exactly at the foot of page 8, so **the page budget has zero slack** and every change below is costed in lines.
- For the text statistics I also built a camera-ready variant (no line numbers).

**Statistics.** These are heuristics on pdftotext output: paragraphs rebuilt, captions and table lines dropped, references cut. The method is the same for all papers. The script is `/private/tmp/claude-501/s/982523937841/scratchpad/r5/style_stats.py`, plus an inline variant. One limitation: the filter drops number-heavy lines, so it *undercounts* numbers in our Results. A second count without that filter gave 3.4 decimals per 100 words instead of 1.9.

---

## Step 2: Conventions compared

| Convention | Published EarthVision papers (5) and U-TILISE (TGRS) | Ours | Gap |
|---|---|---|---|
| **Page 1** | Figure 1 on page 1 in all 5 EarthVision papers: task teaser (UnCRtainTS, Okabayashi), result teaser (L1BSR, ODEED) or concept (CoDEx) | Text only. The first figure (an architecture diagram) is at the top of page 2 | Missing |
| **Abstract** | 125 to 183 words (TGRS 202). 0 to 2 result numbers (UnCRtainTS 0, ODEED 0, U-TILISE 2). Arc: context, gap, "we propose/introduce", evidence, takeaway | 256 words. About 16 result numbers, including two intervals. Four findings in one sentence | 1.5 times longer, 8 or more times the numbers |
| **Contributions** | 3 bullets (Okabayashi, CoDEx, UnCRtainTS) or one paragraph (L1BSR). 12 to 30 words each, verb-first ("We introduce", "We propose", "We show"), no numbers | 3 bullets of 35 to 60 words with bold labels, 6 numbers, and caveats ("half of that lead shared by…", "(1.0 dB under a best-validation checkpoint rule)") | 2 to 3 times longer, results-laden |
| **Sections** (words) | Intro 440 to 1,150 (median about 560). Related 450 to 1,060. Method 1 to 2 pages with figure. Experiments 1.5 to 2.5 pages. Conclusion 120 to 400 | Intro about 740. **Related about 320.** Protocol about 630 (own section). Method about 850. Setup about 570. **Results about 1,450 plus captions.** Discussion and Conclusion about 540 | Related work thin. Results crowded |
| **Related work** | 2 or 3 subsections or run-in paragraphs, grouped by approach, each ending with how the paper differs | 3 short paragraphs. **No paragraph on benchmark or evaluation audits**, although the audit is contribution 1 (a removed "Evaluation" paragraph is noted in meta_review_round4) | Missing the literature for the main contribution |
| **Numbers in prose** | Prose says what a table shows and interprets it ("We report … in Tab. 2. Our method consistently outperforms…", "This shows that…"). 0.18 to 0.45 decimals per 100 words | 1.9 to 3.4 decimals per 100 words. Up to 12 numbers in one sentence (`6_results.tex:116`). **20 confidence intervals and 20 p-values in the Results prose** | 5 to 10 times as dense |
| **Statistics and uncertainty** | None of the 5 EarthVision papers reports seeds, intervals or tests. Differences are given as points or dB. Ensembles appear in tables (UnCRtainTS Tab. 5) | ROI bootstrap intervals, exact sign-flip p-values, ROI win counts, leave-one-ROI-out ranges | Stronger science than the venue. It belongs in a table, with the format stated once |
| **Captions** | Bold title phrase plus 1 to 3 sentences. Table captions 10 to 57 words (median about 25). Figure captions typically 15 to 50 words. Qualitative grids up to about 80 to 130 | Tab. 1: 112 words. Fig. 2: 123 words. Tab. 3: 96 words plus TODO. Fig. 1: one 59-word sentence | 2 to 4 times as long, and they carry method detail |
| **Figures** | Teaser. Method diagram. **Data or protocol illustration** (L1BSR sensor-overlap layout, Okabayashi study-area map, ODEED scenario figure, CoDEx dataset table). Qualitative grid. Analysis plot (Okabayashi MAE boxplots by time gap) | Method diagram, qualitative grid, stratified plot. **No teaser, no protocol or data figure, no ROI map** | The audit is never shown visually |
| **Sentence length** | Mean 20 to 22 words (TGRS 24). 90th percentile 32 to 36. 6 to 10% of sentences over 35 words | Mean 25. 90th percentile 46. 20% over 35 words. Maximum 71 words (`6_results.tex:116`). Our source has 17 sentences over 45 words | Long tail of very long sentences |
| **Punctuation** | Semicolons: 0 to 0.6 per 1,000 words (TGRS 1.5). Parentheses: 0.7 to 1.2 per 100 words | Semicolons: 11.5 per 1,000 words (78 in total, 37 in Results). Parentheses: 2.1 per 100 words (75 in Results) | About 20 times the semicolons, twice the asides |
| **Phrasing** | Conventional verbs and signposts: "we propose", "we observe", "outperforms", "Tab. 2 reports", "However", "This indicates" | Compressed or figurative phrases ("hands models their target", "is a tie", "collapse", "needs no dates", "one of climate"). Few transitions. Caveats inside nearly every sentence | Reads as notes rather than argument |
| **Naming** | Every paper names its method (UnCRtainTS, L1BSR, ODEED, CoDEx, U-TILISE) and uses that one name | Two models with more than a dozen names, for example "our model/network", "temporal network", "the full model", "single-composite network/architecture/version", "the network that sees no dates", "the same backbone without the dates" | Inconsistent |
| **References** | 34 to 66 (TGRS 84) | About 37 | Low end but acceptable |

---

## Step 3: Sentence-level read

Format of each item: **location**, the quoted text, why it reads as machine-written or non-expert, and a rewrite. Rewrites deliberately avoid semicolons and keep at most about three numbers per sentence. Where a number leaves the prose, the item says where it goes (usually the proposed Table B or Table A, specified in the "Proposed tables" section).

### Abstract (`sec/0_abstract.tex`)

**A1. `0_abstract.tex:2`** "Recent models fill clouds in Sentinel-2 time series by combining several cloudy dates with cloud-penetrating Sentinel-1 radar, and compare on SEN12MS-CR-TS."
- Why: You fill gaps, not clouds. "compare on" has no object: the models are compared, they do not compare. A native expert would not write either.
- Rewrite: "Multi-temporal cloud-removal models reconstruct cloud-free Sentinel-2 images from several cloudy acquisitions and Sentinel-1 SAR, and are usually compared on SEN12MS-CR-TS."

**A2. `0_abstract.tex:4`** "Its standard sampling makes the target one of the inputs for 32% of test patches, breaks ties among equally clear targets (85% of patches) with a CPU-dependent sort, and takes all inputs from January and February: a third of the targets lie more than 60 days from every input, and on 12% of patches the inputs show snow, which only 1% of targets do."
- Why: Four findings and five numbers in one 60-word sentence, with a colon-hinged second half and a trailing "which only 1% of targets do". It reads like a list collapsed into a sentence. EarthVision abstracts carry 0 to 2 numbers.
- Rewrite: "We audit its test protocol. For 32% of test patches the target is itself one of the inputs, and ties between equally clear targets are broken in a processor-dependent way. All inputs are January–February acquisitions, so a third of the targets lie more than 60 days from every input, and many inputs show snow that the targets do not."

**A3. `0_abstract.tex:5`** "As a case study, we give a SAR–optical restoration network for the four 10 m bands, which otherwise sees one composite of the dates, a per-date encoder and per-pixel attention over the dates, biased by where each date is cloudy."
- Why: This is the worst sentence in the paper. It is a garden path: "we give a network" reads as "we present a network", and only at "a per-date encoder" does the reader learn that "give" takes two objects. The "which otherwise…" clause sits between them. It is unparseable on first reading.
- Rewrite: "As a case study, we add a per-date encoder and per-pixel temporal attention, biased by each date's cloud mask, to a SAR–optical restoration network that otherwise sees a single composite of the input dates."

**A4. `0_abstract.tex:6`** "This adds 1.8 dB PSNR (95% interval 1.2 to 2.3) on all 13 test regions; attention beats stacking the same dates as input channels only when an input lies within 60 days of the target, and it averages the clear dates rather than choosing one."
- Why: Three results are chained by a semicolon. "On all 13 test regions" is ambiguous (the mean over all of them, or a gain on each?). An interval in an abstract is unusual for the venue.
- Rewrite: "This raises PSNR by 1.8 dB and improves each of the 13 test regions. Attention outperforms stacking the dates as input channels only when an input lies within 60 days of the target, and it learns to average the clear dates rather than select one."

**A5. `0_abstract.tex:7–8`** "…our model ties UnCRtainTS overall (+0.5 dB, interval −1.3 to +2.4). It leads by 3.2 dB on targets more than 60 days from every input, but the same backbone without the dates already leads there by 1.7 dB, and the overall mean rests on one snowy region where our networks erase snow that UnCRtainTS keeps."
- Why: The phrases "ties", "rests on" and "erase snow that UnCRtainTS keeps" are informal. The second sentence stacks a lead, a "but", an "and" and a "where" clause. "The same backbone without the dates" is yet another name for the single-composite network.
- Rewrite: "Under a protocol that excludes the target and re-runs the released baselines on identical, frozen samples, our model is statistically tied with UnCRtainTS. It leads by 3.2 dB on targets far from every input, but about half of this lead is present without the dates, and one snowy region decides the overall mean: there our networks remove snow that UnCRtainTS reproduces." (1.72 of 3.19 dB is 54%.)

**A6. Full abstract rewrite.** About 185 words, 4 headline numbers, and it keeps the two hedges that round 4 required (attention beats stacking only within 60 days, and it averages the clear dates).

> Multi-temporal cloud-removal models reconstruct cloud-free Sentinel-2 images from several cloudy acquisitions and Sentinel-1 SAR, and are usually compared on SEN12MS-CR-TS. We audit this benchmark's test protocol. For 32% of test patches the target is itself one of the inputs, and ties between equally clear targets are broken in a processor-dependent way. All inputs are January–February acquisitions, so a third of the targets lie more than 60 days from every input, and many inputs show snow that the targets do not. As a case study, we add a per-date encoder and cloud-aware per-pixel temporal attention to a SAR–optical network that otherwise sees a single composite. This raises PSNR by 1.8 dB and improves each of the 13 test regions, but attention beats stacking the dates as channels only for targets within 60 days of an input, and it averages the clear dates rather than selecting one. Under a protocol that excludes the target and re-runs the released baselines on identical, frozen samples, our model is tied with UnCRtainTS overall. It leads on targets far from every input, but about half of that lead is present without the dates, and one snowy region decides the overall mean. We release the frozen test dates and per-patch scores.

Effect: 26 lines become about 19 (**saves about 7 lines**).

### Introduction (`sec/1_intro.tex`)

**I1. `1_intro.tex:4` (Fig. 1 caption)** "A U-Net restores the clear target $x_0$ from the cloud-aware composite $x_1$, fusing SAR by channel cross-attention (S) at every encoder level and, at the three finest, attending at every pixel over the features of each input date (T), which a shared date encoder computes from the date's image, cloud mask, SAR and offset to the target."
- Why: One 59-word sentence with two participles, an elliptical "at the three finest" and a trailing "which" clause.
- Rewrite: "**Overview.** A U-Net restores the clear target $x_0$ from the cloud-aware composite $x_1$. At every encoder level, a block S fuses SAR features by channel cross-attention. At the three finest levels, a block T lets each pixel attend over the input dates, which a shared encoder computes from each date's image, cloud mask, SAR and offset to the target." This is space-neutral, and it can absorb the legend text from the figure (see F1).

**I2. `1_intro.tex:12`** "Monitoring crops and forests needs the surface at particular dates, so the gaps must be filled."
- Why: "needs the surface" is unidiomatic.
- Rewrite: "Applications such as crop and forest monitoring need observations on specific dates, so these gaps must be filled."

**I3. `1_intro.tex:13–15`** "Two sources of evidence help. Synthetic aperture radar (SAR) … sees through cloud, but measures surface structure and moisture rather than reflectance, and is speckled. Other optical dates show the true reflectance, but…"
- Why: A three-word topic sentence followed by two parallel "X does A, but B" sentences is a recognisable template.
- Rewrite: "Two sources of information can fill them. Sentinel-1 synthetic aperture radar (SAR) [26] penetrates cloud, but it measures surface structure and moisture rather than reflectance and is affected by speckle. Optical acquisitions from other dates do measure reflectance, but the surface may have changed in between."

**I4. `1_intro.tex:18`** "…use more capacity and stronger losses, but see one optical image."
- Why: "Use more capacity" is lab jargon, and "more" has no referent.
- Rewrite: "…are larger and use more elaborate losses, but see only one optical image."

**I5. `1_intro.tex:19`** "A simple way to give them a series is to merge the dates into one cloud-aware composite first; this discards which date each pixel came from and how far that date is from the target."
- Rewrite: "They can be given a time series by first merging the dates into one cloud-aware composite, but this discards which date each pixel came from and how far that date lies from the target."

**I6. `1_intro.tex:20–22`** "We ask two questions. *What does the standard benchmark actually measure?* And *how should such a network use the individual dates?*"
- Why: This is a stock device. Together with the question title and the question heading of Sec. 6.2 ("Where does our model win or lose?"), the paper leans on rhetorical questions three times in eight pages.
- Rewrite: "This paper asks what the standard benchmark actually measures, and how such a network should use the individual dates." (**Saves about 1.5 lines.**)

**I7. `1_intro.tex:24`** "…found that it can hand the model its target as an input, that its choice of target depends on the CPU, that all its inputs are January–February acquisitions while many targets are not, and that inputs often show snow that targets do not (Sec. 3)."
- Why: 62 words with four parallel "that" clauses. "Hand the model its target" is colloquial.
- Rewrite: "For the first question, we re-implemented the benchmark's test sampling (Sec. 3). It can give the model its own target as an input, and its choice of target depends on the processor. All inputs are January–February acquisitions while many targets are not, and the inputs often show snow that the targets do not."

**I8. `1_intro.tex:25`** "…so we evaluate under a protocol that excludes the target, freezes the test dates and re-runs every baseline on our samples, and we stratify results and resample regions."
- Why: The final clause is tacked on, and its purpose is not stated.
- Rewrite: "Because results from different papers are comparable only on shared test samples, we evaluate under a protocol that excludes the target and freezes the test dates. We re-run every baseline on these samples, report results by temporal gap and snow, and estimate uncertainty by resampling ROIs."

**I9. `1_intro.tex:27`** One 55-word sentence describing the whole temporal branch.
- Rewrite: "For the second question, we add a temporal branch to a SAR–optical restoration network that otherwise sees only a composite (Fig. 1). A shared encoder reads each date with its cloud mask, SAR and offset from the target date, and per-pixel attention fuses the dates at three scales. The attention is biased by each date's local clear fraction and includes a null token for pixels that are cloudy on every date."

**I10. `1_intro.tex:28`** "An ablation and test-time probes separate having the dates from how they are fused."
- Why: The sentence is built on abstract nouns ("having the dates").
- Rewrite: "An ablation and test-time probes separate the value of seeing the dates from that of the fusion mechanism."

**I11. `1_intro.tex:32–34` (contribution bullets).** See the "five worst" section for the full rewrite.
- Why: The bold label plus colon template reads mechanically. The bullets are 35 to 60 words long and carry results and caveats ("half of that lead shared by the single-composite network; one snowy ROI decides the overall mean", "(1.0 dB under a best-validation checkpoint rule)"). The parallelism "three findings that change what results measure, three that hinder reproducing them" is formulaic. The same result formula appears almost verbatim in the abstract (line 8), here (line 33) and in the conclusion (line 19), and repeating one sentence across sections is a strong machine-writing signal. Published bullets say what is contributed, not what the numbers are.
- Effect: **saves about 8 to 10 lines.**

### Related work (`sec/2_related.tex`)

**R1. `2_related.tex:13`** "U-TILISE maps a cloudy sequence to a clear one, and UnCRtainTS encodes each date with MBConv blocks, aggregates the dates with lightweight temporal attention computed on a 32×32 max-pooled map and upsampled, and predicts a per-pixel variance alongside the image; neither model receives cloud masks."
- Rewrite: "U-TILISE [25] maps a cloudy sequence to a clear one. UnCRtainTS [7] encodes each date with MBConv blocks, aggregates the dates with lightweight temporal attention [22] computed on a 32×32 max-pooled map and upsampled, and predicts a per-pixel variance alongside the image. Neither model receives cloud masks."

**R2. `2_related.tex:15`** "Operational compositing picks, per pixel, the best clear observation by cloud, date and other scores; our attention instead learns to average the clear dates (Sec. 6.3), and we compare it with a nearest-in-time clear-pixel composite (Tab. 1)."
- Why: This forward-references a finding inside related work and joins it with a semicolon.
- Rewrite: "Operational best-available-pixel compositing selects, for each pixel, the best clear observation according to cloud, date and other scores [9, 28]. We include a nearest-in-time variant of this rule as a baseline (Tab. 1)."
- Move "our attention learns to average the clear dates" to Sec. 6.3, where the evidence is.

**R3. `2_related.tex:17–18` ("Diffusion and bridges" paragraph).** A separate run-in heading for a component that the paper itself shows does nothing at inference (Sec. 4.2) spends space and draws attention to it.
- Merge into the first paragraph as one sentence: "Diffusion and bridge models [10, 16, 33] have also been applied to cloud removal [18, 31, 36]. Our noise-free bridge reduces to a one-step regressor (Sec. 4.2)."
- Effect: **saves about 3 lines.**

**R4. Missing paragraph: benchmark and evaluation audits (structural).** The paper's first contribution is an audit, yet related work cites no prior audit, leakage or spatial-validation work. Every published paper in the set grounds its main contribution in related work. Add about 6 lines, paid for by R3 and by M3/M4. Candidate references (please verify before citing):
- Kapoor and Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science", *Patterns* 2023;
- Ploton et al., "Spatial validation reveals poor predictive performance of large-scale ecological mapping models", *Nature Communications* 2020;
- Roberts et al., "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure", *Ecography* 2017;
- Recht et al., "Do ImageNet classifiers generalize to ImageNet?", ICML 2019.

Suggested text: "**Benchmark audits.** Evaluation choices can change conclusions as much as methods do. Leakage between training and test data inflates reported performance across machine-learning-based science [Kapoor], and in Earth observation, spatially correlated samples make random splits and per-sample statistics over-optimistic [Ploton, Roberts]. We find a form of leakage in SEN12MS-CR-TS (Sec. 3) and resample whole ROIs to account for spatial correlation."

### Protocol (`sec/3_protocol.tex`)

**P1. `3_protocol.tex:5`** "…53 regions of interest (ROIs), filed under Africa, America, East Asia, West Asia and Europe; the 13 test ROIs lie between 34°S and 49°N, three in the southern hemisphere, and one filed under East Asia lies in northern Queensland, Australia."
- Why: "Filed under" is a folder metaphor, used twice. The semicolon joins three clauses, and the trivia ("three in the southern hemisphere") is already in the lat. column of Tab. 2.
- Rewrite: "SEN12MS-CR-TS [6] contains 53 regions of interest (ROIs), stored in five continental folders. The 13 test ROIs span 34°S to 49°N (Tab. 2), and one ROI in the East Asia folder actually lies in northern Queensland, Australia."

**P2. `3_protocol.tex:10`** "…shadows are not masked; 10% of test targets contain some masked cloud and 2% more than 1% (excluding these changes our headline differences by at most 0.03 dB)."
- Why: "2% more than 1%" stacks one percentage on another and is ambiguous. There is also a semicolon and a parenthetical.
- Rewrite: "At 10 m, a 2-pixel dilation leaves thin cloud edges unmasked, and cloud shadows are not masked at all. Some masked cloud remains in 10% of the test targets, and in 2% it covers more than 1% of the patch. Excluding these targets changes our headline differences by at most 0.03 dB."

**P3. `3_protocol.tex:14`** "…three properties that change what it measures (i, iii, v) and three that hinder reproducing results (ii, iv, vi)."
- Why: The numbering interleaves, so the reader has to track two lists at once.
- Fix: renumber so that (i) to (iii) change what is measured (target as input, Jan–Feb inputs, snow) and (iv) to (vi) hinder reproduction (tie-break, duplicates, published numbers). Better still, use Table A below.
- Update the cross-references "finding v" (`6_results.tex:80`) and "finding (v)" (`6_results.tex:108`).

**P4. `3_protocol.tex:21`** "(ii) The target is ambiguous, and the tie is broken by the CPU."
- Why: Personification ("broken by the CPU"), written as a catchy line.
- Rewrite: "(ii) Ties between equally clear targets are broken non-deterministically."

**P5. `3_protocol.tex:23`** One sentence carries the code, its comment, NumPy's sort behaviour, a fix, and an unrelated statistic in parentheses.
- Rewrite: "The sampler takes `argsort(coverage)[0]`, which its comment describes as the earliest such date. However, NumPy's default sort is not stable, and its vectorised kernels differ between processors.[footnote: Passing `kind="stable"` fixes the rule. Our frozen targets are the earliest tied date on 73% of patches.]"

**P6. `3_protocol.tex:25`** "…the released UnCRtainTS scores 28.42 and 27.89 dB on the same two sets (up to 4.9 dB apart on one ROI), as much as its overall difference from our model."
- Why: The punchline is an elliptical appositive ("as much as…") with no clear referent.
- Rewrite: "Under our protocol, where a different target also changes the inputs, the released UnCRtainTS scores 28.42 and 27.89 dB on the two sets, up to 4.9 dB apart on one ROI. This 0.53 dB shift equals the overall difference between UnCRtainTS and our model."

**P7. `3_protocol.tex:38`** "On 12% of test patches (448) some input shows snow (NDSI>0.4, B8>0.11) on at least 5% of the patch in pixels the cloud mask calls clear, while only 46 targets have more than 5% snow (23 of them among the 448); two thirds of these patches come from one Balkan ROI (Europe 1970/20, 94% of its patches)."
- Why: 60 words and 8 numbers, and "these patches" is ambiguous (the 448 or the 46?).
- Rewrite: "On 12% of test patches (448), at least one input shows snow (NDSI > 0.4 and B8 > 0.11) on at least 5% of the pixels that the cloud mask calls clear. Only 46 targets have more than 5% snow, and only 23 of them belong to the 448 patches. Two thirds of the 448 come from a single Balkan ROI, Europe 1970/20, where 94% of patches are affected."

**P8. `3_protocol.tex:39`** "Masks and snow interact: s2cloudless also flags many NDSI-snow pixels as cloud (counting masked pixels, 1,389 patches show input snow), either confusing snow with cloud or ice cloud with snow."
- Why: An aphoristic topic sentence, then a colon, then a parenthetical.
- Rewrite: "The cloud mask complicates this. s2cloudless also flags many NDSI-snow pixels as cloud, confusing either snow with cloud or ice cloud with snow. If masked pixels are counted, 1,389 patches show snow in an input."

**P9. `3_protocol.tex:40`** "A model that reproduces the snow it sees is penalised there."
- Rewrite: "On these patches, a model that faithfully reproduces the snow in its inputs is penalised."

What to keep: `3_protocol.tex:17–19` (finding i) and line 31 ("The benchmark therefore mixes two tasks…") are clear and read as a human expert would write. Use them as the model for the rest.

### Method (`sec/4_method.tex`)

**M1. `4_method.tex:8`** "…in a preliminary single-composite run on an earlier split, adding it changed PSNR by −0.04 dB on the ROIs not duplicated in training."
- Why: A lab-notebook entry ("preliminary run", "earlier split").
- Fix: delete it, or keep only "(adding it did not help in a preliminary experiment)". **Saves about 2 lines.**

**M2. `4_method.tex:23`** One 55-word sentence chaining flow matching, rectified flow, DB-CR, InDI and cold diffusion.
- Rewrite: "This is the straight path of flow matching and rectified flow [15, 17] with a cosine time schedule, and a noise-free variant of the DB-CR bridge [11]."
- InDI and cold diffusion are already cited in related work, so drop them here.

**M3. `4_method.tex:27`** Heading: "Sampling, and what the bridge does not do."
- Why: A conversational heading that signals a defensive revision.
- Rewrite: "**Sampling.**"

**M4. `4_method.tex:29–30`** "…so only the first step infers anything… we keep the bridge only because all our networks were trained with it."
- Why: The content is candid and correct, but the voice is chatty.
- Rewrite: "Because no noise is added and $x_1$ is an input, $x_0=(x_t-\alpha_t x_1)/(1-\alpha_t)$ for any $t<1$, so all inference happens in the first step: one, three and ten steps give 29.07, 29.10 and 28.83 dB (seed 42). At inference the model is therefore a single-pass regressor of $x_0$, not a posterior sampler. We retain the bridge formulation because all our networks were trained with it."
- Structural: the whole of Sec. 4.2 (three run-in paragraphs, about 28 lines) can become one paragraph of about 14 lines. Composite, Eq. (1), the training $t$ range, and the line above are all the reader needs. **Saves about 12 lines.**

**M5. `4_method.tex:60`** "…the network computes what the single-composite architecture computes (no weights are copied)."
- Why: The parenthetical is cryptic.
- Rewrite: "…so at initialisation the temporal branch adds nothing and the network computes the same function as the single-composite architecture, although it is trained from scratch."

**M6. `4_method.tex:74`** "(Training feeds them in B2–B3–B4 order, as all our runs did; evaluation uses RGB order, Sec. 5.)"
- Why: A full sentence in parentheses that reads like an erratum.
- Fix: fold it into line 73: "LPIPS [30] uses the AlexNet backbone on B2, B3 and B4, in that channel order, scaled to [−1, 1], with λ = 0.1." Setup already states the RGB order used for evaluation. **Saves 1 line.**

### Experimental setup (`sec/5_setup.tex`)

**E1. `5_setup.tex:10`** "Three baselines need no learning: the least cloudy input; the composite $x_1$ that our bridge starts from; and a nearest-in-time clear-pixel composite, which, as in best-available-pixel compositing, takes each pixel from … or copies the least cloudy input if no pixel is clear."
- Why: 66 words, a semicolon list, and a nested "which, as in…, takes… and fills…, or copies…".
- Rewrite: "Three baselines need no training: the least cloudy input, the composite $x_1$ from which our bridge starts, and a nearest-in-time clear-pixel composite. The last follows best-available-pixel compositing. Each pixel comes from the clear input closest in time to the target, pixels clear in no input take the median of the filled pixels, and a patch with no clear pixel copies its least cloudy input."

**E2. `5_setup.tex:13–18`** "They differ from our models in five ways… : they were trained…; they see…; they receive…; they were not…; and they have…" (one 97-word sentence).
- Why: A five-item list written as one sentence with semicolons.
- Fix: in most published papers this goes into the results table as columns. See the "five worst" section and Table 1 change T4. **Saves about 6 lines.**

**E3. `5_setup.tex:23`** "…the latter follows from the patch and masked MSEs."
- Why: Cryptic.
- Rewrite: "…observed-pixel PSNR is computed from the patch MSE and the never-observed MSE."

**E4. `5_setup.tex:24–25`** One sentence defines three statistics, and the bracket notation used throughout Results is never declared.
- Rewrite: "Patches within an ROI are correlated, so all uncertainty estimates resample whole ROIs. For each paired difference of patch-weighted means, we report a 95% percentile interval from 10,000 bootstrap resamples of the 13 test ROIs [8], written $\Delta$ [low, high]. We also report an exact two-sided sign-flip p-value that flips whole ROIs, and the number of ROIs on which a method is ahead (among ROIs with at least 20 patches in the subset). With only 13 clusters, percentile intervals can be too narrow, so we judge significance by the sign-flip test."

**E5. `5_setup.tex:29`** A 60-word implementation sentence.
- Rewrite: "We train with AdamW [19] (learning rate 5×10⁻⁵, weight decay 0.01, 1,000 warm-up steps, cosine decay over 100 epochs) at an effective batch size of 8 on one V100 GPU in FP32, with gradient clipping at 1 and dropout 0.1. We evaluate an exponential moving average of the weights (decay 0.9999) and validate every two epochs with five sampling steps. Training for 100 epochs takes about nine days."

**E6. `5_setup.tex:32`** "…except for the seed-42 temporal and single-composite models, whose epoch-100 files were lost (we report their best-validation checkpoints, epochs 60 and 94)."
- Why: "Files were lost" is lab-notebook voice, and a reviewer reads it as carelessness. The fact can stay. The phrasing should change.
- Rewrite: "For seed 42, only the best-validation checkpoints of the temporal and single-composite models are available (epochs 60 and 94), and we report those."

**E7. `5_setup.tex:33`** "Validation PSNR is a poor selector here: in the composite, 69% … so validation rewards copying, and for seed 1 it peaked at epochs 10 (temporal) and 44 (single composite), which score 27.94 and 27.72 dB on test; we adopted the last epoch after seeing this."
- Why: More than 70 words with a colon and a semicolon chain. "We adopted the last epoch after seeing this" is diary voice. The disclosure must stay, but in standard terms.
- Rewrite: "Validation PSNR is a poor model-selection criterion on this benchmark. In the composite, 69% of validation pixels but only 24% of test pixels come from a date within 30 days of the target, so validation rewards copying. For seed 1, validation PSNR peaked at epoch 10 for the temporal network and epoch 44 for the single-composite network, which score 27.94 and 27.72 dB on test. We therefore report the last epoch, a rule we adopted after observing this on the test set."

**E8. `5_setup.tex:34`** "…with α=0.5 the temporal network gains +1.71 dB."
- Why: This is an error of omission, flagged in round 4 (`round4_senior_reviewer.md:121`) and still not fixed: gains over what? `numbers.json: alpha05_gain` is computed as temporal (α = 0.5) minus the single-composite network, giving [1.71, 1.12, 2.30].
- Rewrite: "…with α = 0.5, the temporal network still gains 1.71 dB [1.12, 2.30] over the single-composite network (α = 0.8)."

### Results (`sec/6_results.tex`)

**Tab. 1 caption, `6_results.tex:16–21`** (112 words).
- Why: It mixes definitions, the protocol, a disclaimer ("± … (not an uncertainty)") and the ∞ explanation.
- Rewrite (about 60 words): "**Comparison on SEN12MS-CR-TS** (B2, B3, B4, B8; $T{=}3$; 3,716 test patches, frozen dates). *Never obs.*: pixels cloudy in all inputs. Baselines are released weights re-run on our samples (Sec. 5). Our rows are two-seed means (seeds differ by 0.08 and 0.28 dB in PSNR). Bold: best under our protocol. Last column: original sampling, where the target can be an input. ∞ marks exact copies (Sec. 3)."
- Remove the "±" entries from the cells. The seed range now sits in the caption. **Saves about 5 column-line equivalents.**

**Fig. 2 caption, `6_results.tex:28–31`** (123 words).
- Rewrite (about 70 words): "**Examples** (seed-1 model, chosen by hand). Row 1: Australia 1868/73†, least cloudy input 40 days from the target. Row 2: Europe 2017/63, unobserved by every input, June target. Row 3: a failure in Africa 2017/32†. The three rows lie at the 84th, 93rd and 14th percentiles of our per-patch gain over UnCRtainTS. RGB: B4, B3, B2, 1 to 99% stretch. SAR of $t_1$: VV, mean, VH. Labels: cloud cover (inputs) and PSNR / LPIPS (outputs)."
- Also fix the label conflict F6. **Saves about 5 column-line equivalents.**

**Results 1. `6_results.tex:40`** "The trivial baselines trail every network on average; the composite $x_1$ scores only 13.1 dB on never-observed pixels, which keep a cloudy mean, and choosing each pixel's date by proximity … (27.12 against 27.27 dB), yet this nearest clear pixel beats our model on 4 of 13 ROIs (Sec. 6.2)."
- Why: Four ideas linked by ";", "and" and "yet".
- Rewrite: "All learned models outperform the three trivial baselines on average. The composite $x_1$ reaches only 13.1 dB on never-observed pixels, which keep the cloudy mean. Selecting each pixel's date by proximity instead of cloud cover does not help on observed pixels (27.12 vs. 27.27 dB), although this nearest-clear-pixel baseline beats our model on 4 of the 13 ROIs (Sec. 6.2)."
- (The nearest-clear row is being re-run, per meta_review_round4 M5. Re-check "4 of 13" after the re-run.)

**Results 2. `6_results.tex:43–45` ("Temporal fusion").** Three sentences carry 20 numbers.
- Rewrite, with the subset gains moving to Table B: "Giving the network the individual dates raises PSNR from 27.20 to 28.96 dB (+1.76 dB, p = 0.0002). The gain appears on all 13 ROIs and on 78% of patches, and SSIM, SAM and LPIPS improve on at least 12 ROIs. It holds for observed and never-observed pixels, for near and far targets, without snow patches (Tab. B), and for each seed separately (+1.86 and +1.66 dB). With best-validation checkpoints it shrinks to +1.04 dB. Sec. 6.3 compares the two networks with matched information."

**Results 3. `6_results.tex:48–54` ("Comparison with released models").** This paragraph has 6 intervals and 5 p-values, and uses "PSNR is a tie" and "rests on".
- Rewrite, with intervals and ROI counts moving to Table B: "Against UnCRtainTS, the PSNR difference is not significant (+0.53 dB, p = 0.61, ahead on 6 of 13 ROIs). Most of the mean comes from Europe 1970/20 (Sec. 6.2). Leaving out one ROI at a time moves the difference between −0.15 and +0.93 dB. Our spectral angle is lower on 9 of 13 ROIs, but our higher mean SSIM depends on Europe 1970/20 (our SSIM is higher on only 4 of 13 ROIs). On never-observed pixels our model leads by 1.28 dB (p = 0.11), and on observed pixels the two are level. Our LPIPS is lower (\lpFull{} vs. \lpUnc{}), but part of this gap is expected, because only our loss contains an LPIPS term. Against U-TAE, our model is ahead by 1.51 dB (p = 0.04) and better in SSIM and LPIPS on all 13 ROIs. Under the original sampling the difference to UnCRtainTS is −0.34 dB. On patches where the target is an input, our model, never trained to copy, reaches 33.6 dB against 37.4 dB."

**Results 4. `6_results.tex:57`** "…a sharp but wrong pattern can mislead more than a blurry one."
- Why: An aphorism after a data sentence, which is a common machine pattern. It is optional to change.
- Rewrite: "Sharper output is not necessarily more accurate: a sharp but wrong pattern can mislead more than a blurred one."

**Fig. 3 caption, `6_results.tex:63–65`.**
- "Where our model wins or loses" is informal.
- "ours + paste-back" appears in the legend but is never defined.
- Rewrite: "**PSNR by temporal gap and by unobserved area** (our protocol, two-seed means). (a) PSNR by the gap between the target and the nearest input. *Paste-back*: clear composite pixels from dates within 30 days of the target copied into our output (Sec. 6.2). (b) PSNR difference to UnCRtainTS by the share of the patch that no input sees clear, with 95% ROI-bootstrap intervals and the number of patches and ROIs per bin."

**Results 5. `6_results.tex:105` heading** "Where does our model win or lose?"
- Use a noun phrase like the other headings: "**Analysis by snow, temporal gap and observed area**".

**Results 6. `6_results.tex:108`** "Both released models collapse on Europe 1970/20…"
- Rewrite: "Both released models perform poorly on Europe 1970/20…"

**Results 7. `6_results.tex:116`.** This 71-word sentence with three p-values is in the "five worst" section.

**Results 8. `6_results.tex:117`** "Half of this lead needs no dates: the single-composite network, which sees none, already leads UnCRtainTS there by +1.72 dB [+0.51, +3.24] (8 of 8 ROIs, p=0.006); giving it the dates adds +1.47 dB, and stacking them does better than attention on far targets (Tab. 3)."
- Why: "Needs no dates" personifies a number. The sentence then runs a colon, a semicolon and another clause.
- Rewrite: "About half of this lead does not depend on the dates. The single-composite network, which sees no dates, already leads UnCRtainTS on far targets by 1.72 dB (p = 0.006, all 8 ROIs). Adding the dates contributes a further 1.47 dB, and on far targets stacking them as channels works better than attention (Tab. 3)."

**Results 9. `6_results.tex:118–119`** "…candidate causes that only a retrained UnCRtainTS could separate. The split is also one of climate:…"
- Rewrite: "Model capacity, training pairs drawn at any gap and the loss are all possible causes, and only a retrained UnCRtainTS could separate them. The gap split also follows climate. Our model leads on the three ROIs where most targets are far, all European (by 2.6 to 7.9 dB), and trails on the four where almost none are, at 34°S, in the Mojave and in Queensland (by 0.8 to 5.0 dB)."

**Results 10. `6_results.tex:114` and `:121`, headings.** "Temporal gap and observed pixels." is followed by "Observed pixels.", so the same topic is announced twice.
- Rename the first heading to "**Temporal gap.**"

**Results 11. `6_results.tex:122`** One sentence holds two intervals, four p-values and four ROI counts.
- Rewrite, with the full cells in Table B: "Crossing temporal gap with pixel set (Tab. B) shows that far targets favour our model on both never-observed and observed pixels (+2.64 and +3.19 dB). For near targets, UnCRtainTS tends to be better on observed pixels (−1.70 dB, p = 0.09, ahead on 10 of 12 ROIs), and neither model is better on never-observed pixels."
- Note: far-all (+3.19) and far-observed (+3.19) look like a copy error, but they are not: `numbers.json` gives 3.1908 and 3.1920. In a table this is self-evident. In prose a reader will suspect a typo.

**Results 12. `6_results.tex:124`** "Three choices of ours plausibly contribute: …; …; and…"
- Rewrite: "Three of our design choices probably contribute. Training inputs have at least 10% cloud whenever three such dates exist, so nearly clear inputs are rare. The loss weights observed pixels by only 1 − α = 0.2. Finally, the network re-predicts every pixel instead of passing visible ones through."

**Results 13. `6_results.tex:132`** "Giving it the composite's cloud mask changes nothing (−0.08 dB)."
- Rewrite: "Adding the composite's cloud mask as an input has no measurable effect (−0.08 dB)."

**Results 14. `6_results.tex:135`** "…attention gains +2.19 dB […] for near targets and −0.98 dB […] (p=0.08) for far ones…"
- Why: "Gains −0.98 dB" is a negative gain.
- Rewrite: "Relative to stacking, attention gains 2.19 dB on near targets but is 0.98 dB worse on far ones (p = 0.08). There the stacked model, which receives the target day of year as input channels, predicts the other season better."

**Results 15. `6_results.tex:136`** "Our full model's checkpoint was chosen on validation, which favours near targets (Sec. 5); against the epoch-100 attention models (no-DOY row; seed 1) the near gain is +1.43 and +1.82 dB (p≤0.03) and the far loss −0.37 and −1.08 dB (p≥0.13)."
- Why: This is the hardest sentence in the paper to parse: a semicolon, nested parentheses, paired values and inequality p-values.
- Rewrite: "Because the full model's checkpoint was selected on validation data, which favour near targets (Sec. 5), we repeated this comparison with two epoch-100 attention models, the no-DOY row and seed 1. The near-target gain persists (+1.43 and +1.82 dB, p ≤ 0.03), and the far-target difference (−0.37 and −1.08 dB) is not significant (p ≥ 0.13)."
- Do not write "shrinks": −1.08 is larger in magnitude than −0.98.

**Results 16. `6_results.tex:137`.**
- Split it: "Removing the target day of year from the conditioning embedding $e$ changes PSNR by −0.29 dB, which is not significant. The date encoder still receives the target day of year through $\phi$, so this row does not test its value."

**Results 17. `6_results.tex:140`** "Against an unprobed CPU run of the seed-42 model (29.13 dB), replacing each SAR channel by its patch mean costs 0.79 dB [−1.22, −0.33] (10 of 13 ROIs, p=0.009): 1.12 dB on never-observed pixels and nothing on fully observed patches (+0.04 dB)."
- Why: "Unprobed CPU run" is lab jargon. The sign is inconsistent: a "cost" of 0.79 sits next to a negative interval.
- Rewrite: "Probes alter the trained seed-42 model at test time, and we compare against the unaltered model run on the same CPU (29.13 dB). Replacing each SAR channel by its patch mean lowers PSNR by 0.79 dB (95% CI 0.33 to 1.22 dB, p = 0.009, 10 of 13 ROIs). The loss falls on never-observed pixels (1.12 dB) and is absent on fully observed patches (+0.04 dB)."

**Results 18. `6_results.tex:142`** "…those that no input observes put 95% of their weight on the null token, other pixels 7%; where two or more dates are clear, the nearest and the least cloudy receive 43% and 44% of the date weight, as equal weights would (43%)."
- Rewrite: "At the finest scale, pixels that no input observes put on average 95% of their attention on the null token, against 7% for other pixels. Where two or more dates are clear, the nearest and the least cloudy date receive 43% and 44% of the date weight, close to the 43% that equal weights would give."

**Tab. 2 caption, `6_results.tex:80`.** This is fine at 57 words. In `tables/roi.tex`, write "34°N", not "34N". After renumbering, "(finding v)" becomes "(finding iii)" or a Table A reference.

**Tab. 3 caption, `6_results.tex:97–101`** (96 words).
- Rewrite (about 60 words): "**Ablation** (our protocol, seed 42, 3 steps). Δ: PSNR change relative to the row above (last row: relative to the full model), with 95% ROI-bootstrap interval. *Stacked*: all dates, masks, offsets and the target day of year appended as input channels. *Attention*: the fusion of Sec. 4.4. Single-composite and full models use best-validation checkpoints (epochs 94, 60), the others epoch 100."
- Drop "(seed 42)" from the column header (`6_results.tex:92`), since the caption already says it.

### Discussion and conclusion (`sec/7_conclusion.tex`)

**D1. `7_conclusion.tex:6`** "Under persistent cloud it commits to a plausible surface without any measure of confidence, which UnCRtainTS provides, and it removes snow whether or not the target date was snowy, which rules it out for snow monitoring as trained; and it has 224 times the parameters of UnCRtainTS."
- Why: Two "which" clauses, then a semicolon-appended checklist item.
- Rewrite: "Under persistent cloud, it produces a plausible surface without any measure of confidence, which UnCRtainTS does provide. It also removes snow whether or not the target date was snowy, which rules it out for snow monitoring in its current form. Finally, it has 224 times as many parameters as UnCRtainTS."

**D2. `7_conclusion.tex:13`** "We have not compared the bridge with a network trained only for its single step (Sec. 4.2), trained more than two seeds or under one checkpoint rule (Sec. 5), …"
- Why: The grammar is garbled: "trained … under one checkpoint rule".
- Rewrite: "We have not compared the bridge with a network trained only for its single step (Sec. 4.2), trained more than two seeds, applied one checkpoint rule to all models (Sec. 5), measured inference time, or tested other benchmarks and sequence lengths."

**D3. `7_conclusion.tex:18–19`.** See the "five worst" section.

What to keep: `7_conclusion.tex:20` (the recommendations) is concrete and reads as a human expert would write it. Keep it unchanged.

### Figure and table text

**F1. `figures/method.tex:88–92` (legend box).** The legend contains method prose: "T: temporal fusion. At every pixel, attend over the 3 dates and a learned null token; cloudy dates are down-weighted by the log of their clear fraction. Output projection starts at zero." A legend should hold labels.
- Replace with: "N: NAFBlock · S: SAR cross-attention · T: temporal attention · V: Vision Mamba".
- Move the content into the caption (I1) or rely on Sec. 4.4. This frees about 20% of the figure width, so the diagram can grow.

**F2. `figures/method.tex:84`** "1 or 3 steps (same accuracy)": an editorial remark inside a figure. Drop it. Round 3 asked for the same change for the earlier wording.

**F3. `figures/method.tex:34`.** This is an error, flagged in round 3 and still present. The arrow into the composite starts only at $t_3$ (`in2.south east`), which suggests the composite uses one date. Draw arrows from all three inputs, or one bracket arrow from the stack.

**F4. Fig. 1 legibility.**
- The smallest text is `\tiny` inside `\resizebox{0.9\textwidth}`, about 4.5 pt at print size: "per date: image, cloud mask…", "date features, 3 scales (computed once)", "4 bands, 129 M parameters". Published figures stay at 6 pt or above.
- Use `\scriptsize` as the minimum and stop scaling below 1.0, or enlarge the diagram after F1 frees width.

**F5. Fonts in matplotlib figures.**
- `pdffonts` shows **Type 3 DejaVu Serif** in Figs. 2 and 3, while the body text is Times (Nimbus Roman). The mismatch is visible, and Type 3 fonts are often flagged by IEEE Xplore and PDF checks.
- In `scripts/paper_qualitative.py:47` and `scripts/paper_tables.py:605`, set `"pdf.fonttype": 42, "font.serif": ["Nimbus Roman", "Times New Roman", "Times"], "mathtext.fontset": "stix"`.

**F6. `scripts/paper_qualitative.py:26` (Fig. 2 row labels).**
- The labels read "gap 15 d" and "gap 10 d". The caption says row 1's least cloudy input is 40 days away, and the text (`6_results.tex:58`) cites a clear input 35 days away in row 3.
- Neither is wrong, because the labels give the gap to the *nearest* input, but a reader sees "15 d" next to "40 days" and assumes an error.
- Write "nearest input 15 d" in the label, or define "gap" in the caption.

**F7. `scripts/paper_tables.py:551` (Fig. 3a).**
- The "ours" curve is almost completely hidden under "ours + paste-back": the legend lists four series, but only three are visible.
- Either drop paste-back from (a), since it already has its own sentence in Sec. 6.2, or draw it dashed with hollow markers. Define it in the caption either way.

**T1. Table 1, "±" with "(not an uncertainty)".** A disclaimer attached to a symbol is a tell: the symbol is the wrong choice. Remove ± from the cells and give the seed range in the caption (see the Tab. 1 caption above).

**T2. Table 1, header "UnCRtainTS prot." (`6_results.tex:7`).** This column is our re-implementation of their sampler, which scores about 1.1 dB above the published numbers (finding vi). Rename it "orig. sampling" (round 3 also asked for this).

**T3. Table 1, ∞ means.**
- A mean of ∞ is defensible but unusual.
- Optional: show "copy" with a footnote, or the PSNR on the 68 to 69% of patches that are not exact copies. Do not change it unless the second figure is computed.

**T4. Table 1, new columns.** Add two narrow columns: "Params" (0.6 M, 1.3 M, 129 M) and "Mask / target date" (✗ / ✓). These replace the five-way list at `5_setup.tex:13–18`. The table is full-width already, so this is space-neutral for the table and saves about 6 lines of Setup prose.

---

## Structural and formatting issues

1. **No page-1 figure.** All five EarthVision papers place Figure 1 on page 1. Ours opens with 1.5 columns of dense text. Round 3 already recommended a teaser, and it was not added.
   - Proposed: a single-column figure at the top of page 1's right column, about 2 in tall, showing the protocol problem.
   - (a) A month histogram over the 3,716 test patches: input dates (all January–February) against target dates (spread over 2018). This comes from `scripts/protocol_manifest.py`.
   - (b) One patch strip from Europe 1970/20: its snowy January–February inputs and its snow-free April–May target.
   - Caption about 35 words. This turns the paper's lead finding into its first image. Cost: about +17 lines, paid for by items 1, 6 and 8 of the priority list.

2. **The audit has no table.** The six findings are italic run-in paragraphs (`3_protocol.tex:16–44`, about 60 lines). Audits in the venue tabulate their findings. See Table A below.

3. **Statistics belong in a table.** EarthVision readers do not expect p-values. When they do appear, they should sit in one place with the format declared once. See Table B below.

4. **The two models have no names.** Name them once, for example "**CATA**" (cloud-aware temporal attention) and "**CATA w/o dates**", or "Ours-T" and "Ours-C". Use these names in text, tables, figure legends and captions. This also removes most of the naming variants.

5. **Related-work balance.** About 320 words, against 450 to 1,060 in the venue, with nothing on audits (R4) and a full paragraph on bridges (R3). Swap them.

6. **The bridge takes space out of proportion to its role.** About 28 lines (Sec. 4.2) plus a related-work paragraph, for a component that the paper shows acts as a one-step regressor. Compress it (M4).

7. **Repeated result formula.** "Ties UnCRtainTS overall… leads on distant targets… half of that lead shared… one snowy ROI decides the mean" appears in the abstract, the contributions, Results and the conclusion with near-identical wording. Published papers vary the wording and the level of detail across these places.

8. **Question devices.** The question title, two italic questions in the intro (`1_intro.tex:21–22`) and a question heading (`6_results.tex:105`). Keep the title and drop the other two.

9. **Title (optional).** The two-line, two-topic title reads like two papers joined together. One option: "What Does SEN12MS-CR-TS Measure? Auditing a SAR–Optical Cloud-Removal Benchmark", with the temporal attention introduced in the abstract as the case study. This is the author's call.

10. **Page budget.** The current sources run 6 lines over with the \TODO boxes and fit exactly without them. Rebuild `paper/main.pdf` before circulating it: the committed PDF predates the latest source edits.

11. **Spelling.** British spelling is used consistently (penalised, initialised, colour, favours). CVPR accepts it, so no change is needed.

## Proposed tables (numbers already in the paper or in `numbers.json`)

**Table A: properties of the standard test sampling.** Single column, `\footnotesize`, `p{}` columns. It replaces most of `3_protocol.tex:16–44`, and the prose keeps only mechanisms: the argsort tie, the snow and mask interaction, and the duplicated folder names.

| | Property | Extent | Effect | Our protocol |
|---|---|---|---|---|
| i | Target can be an input | 32% of patches (1,196) | UnCRtainTS 37.4 vs. 26.2 dB on the rest | target excluded |
| ii | Inputs only from Jan–Feb | 34% of targets more than 60 d and 16% more than 120 d from every input | mixes gap filling with seasonal prediction | results by gap |
| iii | Snow in inputs, not targets | 12% of patches (448), against 46 snowy targets | penalises reproducing input snow | results by snow |
| iv | CPU-dependent tie-break | ties on 85%; target differs on 60% across two node types | UnCRtainTS 28.42 vs. 27.89 dB | frozen dates released |
| v | Test ROIs duplicated in train archive | 3 ROIs, 716 patches | runs that read them gained 1.0 to 1.9 dB there (0.4 to 0.7 dB elsewhere) | excluded from training |
| vi | Published scores not reproduced | UnCRtainTS 28.98 vs. 27.84 dB; U-TAE 27.54 vs. 27.05 dB | cause not isolated | all baselines re-run |

Rows i to iii change what is measured, and rows iv to vi hinder reproduction. That is the renumbering from P3.

**Table B: paired PSNR differences (dB) by subset.** Single column, `\footnotesize`. It replaces the intervals, p-values and ROI counts in `6_results.tex:43–54, 108–126`.
- Columns: Subset, *n*, Ours − UnCRtainTS (Δ [95% CI], ROIs ahead, p), Ours − single composite (Δ), Ours − U-TAE (Δ).
- Rows: all, observed pixels, never-observed pixels, near (≤ 60 d), far (> 60 d), near × observed, near × never-obs., far × observed, far × never-obs., without snow patches. The far row can also carry single composite − UnCRtainTS (+1.72 [+0.51, +3.24]).
- Every cell is already produced by `scripts/paper_tables.py`. The keys are `diff_full_unc_psnr_*`, `diff_full_v1_psnr_*`, `diff_full_utae_psnr_*`, `diff_v1_unc_psnr_far` and `snow/*`, each stored as [mean, lo, hi], with p-values and ROI counts in the neighbouring keys.
- Put the Marmara-cluster p = 0.03 and the leave-one-ROI-out ranges in a table note.
- No new computation is needed.

Space: about 18 lines for the table, against about 25 lines removed from the prose, **so a net saving of about 7 lines**.

---

## Step 4: Ten priorities

Line counts are lines of one column; a full page holds about 100. "+" means longer.

| # | Change | Why it matters for the "AI-written" impression | Page effect |
|---|---|---|---|
| 1 | **Rewrite the abstract** (A6): about 185 words, 4 headline numbers, no intervals, no four-finding sentence, fix the garden path A3 | It is the first thing a reviewer reads, and currently the densest | **−7 lines** |
| 2 | **Move the statistics out of the Results prose into Table B.** Rewrite 6.1 and 6.2 so that each paragraph opens with what the table shows and interprets it, with at most 2 or 3 numbers per sentence. Declare the "Δ [low, high]" format once (E4) | Removes the strongest signal: 20 intervals and 20 p-values in running text, and sentences with up to 12 numbers | **about −7** (−25 prose, +18 table) |
| 3 | **Sentence surgery everywhere.** Split the 42 sentences over 35 words. Cut the semicolons from 78 to under 10. Remove nested parentheticals. Replace figurative or informal phrasing ("hand the model its target", "broken by the CPU", "is a tie", "collapse", "erase", "needs no dates", "a lead half shared by", "one of climate") | This is what makes individual sentences read as machine-compressed | **about +2** |
| 4 | **Add a page-1 teaser** that shows the protocol problem (Structural 1) | All five EarthVision references have one, and it makes the audit visible | **about +17**, paid for by 1, 6 and 8 |
| 5 | **Rewrite the contributions** as three verb-first bullets of 15 to 25 words with no numbers. **Name the two models** and use the names everywhere. Stop repeating the same result formula in the abstract, contributions and conclusion | Removes the bold-label template, the repetition and the naming drift | **−8 to −10** |
| 6 | **Put the audit in Table A** and regroup the findings so that i to iii change what is measured and iv to vi hinder reproduction (P3) | It turns a 60-line italic list into the format readers expect from an audit | **−8 to −14** |
| 7 | **Bring captions to venue length.** Tab. 1 from 112 to about 60 words, Fig. 2 from 123 to about 70, Tab. 3 from 96 to about 60, and Fig. 1 as three sentences | Long captions full of definitions and caveats are a giveaway | **about −10** (full-width captions count double) |
| 8 | **Compress the bridge** (Sec. 4.2 into one paragraph, M3/M4) and fold "Diffusion and bridges" into one sentence (R3). **Add a "Benchmark audits" related-work paragraph** (R4) | It puts space behind the main contribution, not behind a component the paper shows does nothing at inference | **about −9** (−15, +6) |
| 9 | **Remove the lab-notebook asides** (M1, M6, E6, P5, and "(not an uncertainty)"), rewrite the disclosure in E7 in standard terms, and gather the remaining caveats in Limitations | Diary voice ("files were lost", "after seeing this") reads as unedited | **about −6** |
| 10 | **Figure and table fixes**: Type 3 and DejaVu fonts (F5); Fig. 1 text at 6 pt or above, legend prose out, composite arrow from all dates (F1 to F4); Fig. 3a overplot and undefined paste-back (F7); Fig. 2 gap labels (F6); Table 1 ±, header and Params/mask columns (T1, T2, T4); fix "+1.71 dB over what" (E8) | Mismatched fonts and tiny diagram text look like auto-generated output, and three of these are factual or visual errors | **about −4** (−6 Setup, +2 Fig. 1) |

**Net:** about −40 to −50 lines if everything is done, or about 0.4 to 0.5 page. That covers the teaser (+17) and leaves about 25 lines spare for the PROBE results and the mask-audit sentence.

---

## The five passages with the worst AI-style writing

**1. `0_abstract.tex:5` (garden-path sentence)**
> As a case study, we give a SAR–optical restoration network for the four 10 m bands, which otherwise sees one composite of the dates, a per-date encoder and per-pixel attention over the dates, biased by where each date is cloudy.

Rewrite:
> As a case study, we add a per-date encoder and per-pixel temporal attention, biased by each date's cloud mask, to a SAR–optical restoration network that otherwise sees a single composite of the input dates.

**2. `1_intro.tex:32–34` (contribution bullets)**
> **An audit of the SEN12MS-CR-TS test protocol**: three findings that change what results measure, three that hinder reproducing them, and a frozen list of test dates that makes results comparable across papers. / **A controlled comparison** … Our model ties UnCRtainTS overall and leads on distant targets, half of that lead shared by the single-composite network; one snowy ROI decides the overall mean. / **Cloud-aware temporal attention** … It improves the same backbone fed a single composite by 1.8 dB PSNR on all 13 test ROIs (1.0 dB under a best-validation checkpoint rule), beats stacking the same dates as channels only for targets with an input within 60 days, and averages the clear dates rather than selecting one.

Rewrite:
> - We audit the SEN12MS-CR-TS test protocol, report six properties that change what it measures or hinder reproducing results, and release frozen test dates that make results comparable across papers (Sec. 3).
> - We compare against the released UnCRtainTS and U-TAE models on identical samples, stratified by temporal gap, unobserved area and snow, with ROI-level uncertainty (Sec. 6).
> - We propose cloud-aware temporal attention for a SAR–optical restoration network, and use an ablation and test-time probes to separate the value of the dates from that of the fusion (Secs. 4 and 6.3).

**3. `6_results.tex:116` (71 words, three p-values)**
> For the 34% of patches whose target is more than 60 days from every input, our model leads by +3.19 dB [+1.31, +4.87] (6 of 8 ROIs, p=0.02; +2.28 to +3.57 dB when leaving out one ROI; p=0.03 with the two Marmara ROIs, 90 km apart, as one cluster), and by +2.41 dB without snow patches; within 60 days the difference is −0.85 dB [−2.37, +0.95] (p=0.37).

Rewrite (interval, ROI count and Marmara p-value move to Table B and its note):
> On the 34% of patches whose target lies more than 60 days from every input, our model leads UnCRtainTS by 3.2 dB (p = 0.02, Tab. B). The lead holds when any single ROI is left out and when snow patches are removed (2.4 dB). Within 60 days, the two models do not differ significantly (−0.9 dB, p = 0.37).

**4. `5_setup.tex:13–18` (a five-item list in one 97-word sentence)**
> They differ from our models in five ways, which we cannot remove without retraining them: they were trained with their own sampler, in which the target can be an input; they see the input dates but not the target date, whereas our model is told the target's day of year and each input's offset from it; they receive no cloud masks, whereas ours does (masks computed from all 13 bands); they were not trained with a perceptual loss; and they have about 0.6 M (UnCRtainTS) and 1.3 M (U-TAE) parameters, against 129 M for our model.

Rewrite (parameters and mask/date access move to two new Table 1 columns, T4):
> These baselines differ from our model in ways that only retraining could remove (Tab. 1). They were trained with a sampler in which the target can be an input. They receive neither cloud masks nor the target date, whereas our model is given masks (computed from all 13 bands), the target's day of year and each input's offset from it. They were trained without a perceptual loss, and they are 100 to 200 times smaller.

**5. `7_conclusion.tex:18–19`**
> The standard sampling of SEN12MS-CR-TS hands models their target, depends on the CPU, and mixes cloud filling with prediction months ahead and with snow removal, and its overall mean hides these regimes. Under a protocol that removes the target and freezes the test dates, a SAR–optical network given the individual dates gains 1.8 dB over its single-composite version on every test ROI, ties UnCRtainTS overall, where one snowy ROI decides the mean, and leads on distant targets, a lead half shared by the network that sees no dates.

Rewrite:
> The standard test sampling of SEN12MS-CR-TS can give a model its own target, depends on the processor, and mixes short-range cloud filling with seasonal prediction and snow removal. A single overall mean hides these regimes. Under a protocol that excludes the target and freezes the test dates, giving a SAR–optical network the individual dates improves it by 1.8 dB on every test ROI. The resulting model is tied with UnCRtainTS overall. It leads on targets far from every input, but about half of that lead is present without the dates, and one snowy ROI decides the overall mean.

Runners-up: `6_results.tex:136` (rewrite in Results 15), `6_results.tex:122` (Results 11), `5_setup.tex:33` (E7) and `3_protocol.tex:38` (P7).

---

## Errors found along the way (not style)

1. `figures/method.tex:34`: the composite arrow comes only from $t_3$ (F3). Flagged in round 3 and still present.
2. `5_setup.tex:34`: "+1.71 dB" has no reference model (E8). Flagged in round 4 and still present.
3. `6_results.tex:140`: a "cost" of 0.79 dB is given with a negative interval [−1.22, −0.33]. The sign convention is inconsistent (Results 17).
4. `6_results.tex:135`: "gains … −0.98 dB" (Results 14).
5. `7_conclusion.tex:13`: the "trained … under one checkpoint rule" grammar is garbled (D2).
6. Fig. 3a: one of the four legend series is invisible, and "paste-back" is undefined (F7).
7. Fig. 2: the "gap" labels conflict with the caption and text at first reading (F6).
8. Figs. 2 and 3 use Type 3 fonts (F5).
9. `6_results.tex:114/121`: duplicated heading topic (Results 10).
10. The committed `paper/main.pdf` is older than the sources. With the \TODO boxes, the current text runs 6 lines past page 8.
11. Verified, not errors: the two +3.19 dB values (3.1908 and 3.1920); 28.42 − 27.89 = 0.53 dB, which equals the overall difference in P6; 1.72 / 3.19 ≈ 54%, so "about half" is correct.
