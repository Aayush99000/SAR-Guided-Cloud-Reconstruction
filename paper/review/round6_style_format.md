# Round 6: style and format review

Reviewer role: EarthVision area chair who also copy-edits for remote-sensing journals (IEEE TGRS, ISPRS).
Question: after the rewrite, does the paper read as if an experienced remote-sensing / deep-learning researcher wrote it, and does it look like a published EarthVision paper?
Scope: wording, structure and formatting only. No science, no number-checking. No file under `paper/` or `scripts/` was edited. I ignored PROBEC and the \TODO boxes.

## 1. Verdict

**Sections 1 to 5 mostly no longer read as machine-written. Section 6 and the abstract-intro-conclusion frame still do.**

The rewrite fixed what round 5 measured:

- The semicolons are gone: 0 per 1,000 words, against 12.6 before and 0 to 1.3 in the reference papers.
- Sentence length now matches the venue: mean 23.0 words, 90th percentile 36, 10% of sentences over 35 words. The references give 19.5 to 23.3, 32 to 39, and 7 to 12.5%.
- Captions are within the venue's range.
- There is a page-1 figure.
- The contributions are three verb-first bullets with no numbers.
- Figure fonts are now TrueType Times and at least 6 pt.
- The worst sentences of round 5 are gone: the garden-path abstract, "hands models their target", "broken by the CPU", "files were lost".

Most of Sections 2 to 5 now reads like terse, careful prose by a human engineer. Some sentences are what a strong remote-sensing author would write. Examples: 3_protocol:49 ("The benchmark therefore mixes two tasks…"), 7_conclusion:12 ("On top-of-atmosphere reflectance, predicting another season also means predicting its illumination") and 7_conclusion:14 ("Our probes show that the network relies on SAR, not that SAR is needed…").

Five things still give the impression of generated text:

1. **The Results read like a statistics printout.** Sec. 6 carries 6.8 decimals per 100 words: 93 decimals in 1,359 words, 14 p-values and 7 bracketed intervals. Over the whole prose the rate is 2.9 decimals per 100 words, against 0.17 to 0.45 in the references (6 to 17 times as dense). The same pattern repeats sentence after sentence: "X dB [a, b] (p=…, k of 13 ROIs)". Table 3 was added to hold these numbers, but **at least nine sentences still restate its cells**: 6_results:49, 52, 116, 120, 122, 124, 132, 133, 137. No published EarthVision paper has a dB value in its running text more than about once per 1,000 words. This paper has 14 per 1,000.
2. **Concession and pairing rhythm.** The semicolons were replaced by ", and" and ", but". Each sentence pairs a claim with a second claim or a qualifier. Counts per 1,000 words, ours against the references:
   - ", but": 2.8 against 0.2 to 0.8.
   - "only": 4.4 against 0.7 to 2.7.
   - ", and": 16.3 against 8.9 to 13.0.

   Some pairs join unrelated facts:
   - 6_results:46: "With best-validation checkpoints the gain is 1.04 dB, and Sec. 6.3 compares the networks with matched inputs."
   - 5_setup:29: "Patches are randomly rotated and flipped, and the duplicated test ROIs (Sec. 3) are not used."
   - 7_conclusion:11: "The day-of-year conditioning carries no latitude, and targets are not guaranteed to be free of cloud or shadow."
   - 6_results:55: "Under the original sampling the difference is −0.34 dB, and where the target is an input, …"
3. **The same summary appears three times.** The abstract, the third intro paragraph and the conclusion give the same points in the same order: target as input, processor, January–February/season, snow, "a protocol that excludes the target and freezes the test dates", 1.8 dB on every ROI, not significant against UnCRtainTS, far targets, half without the dates, one snowy region.
   - The abstract and conclusion share 14 five-word sequences. One sentence is verbatim: 0_abstract:11 = 7_conclusion:24, "We will release the frozen test dates, per-patch scores and evaluation scripts."
   - The abstract and intro share 6: 0_abstract:5 ≈ 1_intro:30, "…inputs show snow that the targets do not".
   - "Under a protocol that excludes the target" appears at 0_abstract:9, 1_intro:31 and 7_conclusion:21.
   - "learns to average the clear dates rather than select one" appears at 0_abstract:8 and 6_results:160.
4. **Lab-notebook vocabulary remains.**
   - 3_protocol:62 "On two node types of our cluster".
   - 3_protocol:68 "our early runs, which read every tile under train, gained 1.0 to 1.9 dB" (gained relative to what?).
   - 6_results:146 "two epoch-100 attention models, the last row of Tab. 5 and seed 1" ("seed 1" is not a model).
   - 6_results:151 "the unaltered network run on the same CPU (29.13 dB)" (why a CPU? The reader sees 29.13 here and 29.10 in Tab. 5).
   - "the seed-42 temporal network" used as a model name (6_results:146, 151).
   - Note-style brackets: 3_protocol:59 "(median: eight)" and 3_protocol:71 "(U-TAE: 27.54 against 27.05 dB)".
5. **A few sentences are ungrammatical or garden paths.** An expert reader stops at these, and the rest of the text is otherwise clean:
   - 0_abstract:6 "a SAR–optical network for the four 10 m bands that otherwise sees…": the relative clause attaches to "bands".
   - 3_protocol:63 "scores 28.42 and 27.89 dB on the two sets, and up to 4.9 dB apart on one ROI": the second clause has no verb.
   - 7_conclusion:22 "its advantage lies on targets far from every input, about half of it already present without the dates, and on one snowy ROI": an absolute phrase splits the coordination.
   - 3_protocol:56 starts with a lowercase "s2cloudless" and contains a dangling "counting masked pixels".
   - 6_results:50 "Most of the mean comes from…" should be "most of the mean *difference*".
   - 4_method:67 "…adds nothing, although the network is trained from scratch": the concession has nothing to concede against.

Smaller tells:

- **Figurative or odd word choices:**
  - 0_abstract:10 "decides the overall mean".
  - 6_results:127 "The gap split also follows climate": the precise term is *confounded with* geography.
  - 6_results:153 "The loss falls on never-observed pixels": "loss" will be read as the training loss.
  - 6_results:58 "where UnCRtainTS is smooth or tinted, although a sharp but wrong pattern can mislead…": "where" is used for "whereas", and an aphorism is hung on "although".
  - 7_conclusion:11 "carries no latitude".
  - 3_protocol:34 "headline differences".
  - "against" as a comparison word: 1.7 per 1,000 words, against 0 to 0.4 in the references.
- **Names used before they are defined.** "temporal network" appears in the Fig. 2 caption (1_intro:19) and at 3_protocol:64, and "Our composite network" at 2_related:7. Both are defined only at 4_method:44–45.

How a reader will take it now: a careful but terse non-native author, except in Sec. 6, where the density of statistics reads like generated output. Items 1 to 8 below remove most of what is left. Together they **save about 10 to 12 lines**, which I measured by building the changes (Sec. 5).

---

## 2. Text statistics

**Method.** Same script as round 5 (`/private/tmp/claude-501/s/982523937841/scratchpad/r5/style_stats.py`, prose = pdftotext `-raw` lines of at least 45 characters, references cut). One change: I built a **float-free camera-ready variant** (tables and figures removed) of the current sources and of the round-5 sources.
- Why: run as-is on the full PDF, the script gives 6.0 decimals per 100 words for us, because pdftotext emits our table rows (Tab. 2, Tab. 3, Tab. 4) as long prose lines. That is an artefact.
- The reference papers' tables come out as short lines and are already filtered out, so the comparison is fair.
- The extended counts come from `/private/tmp/claude-501/s/982523937841/scratchpad/r6/tools/ext_stats.py`, which uses the same prose extraction.

| Measure | **Now** | Round-5 draft | UnCRtainTS EV23 | L1BSR EV23 | Okabayashi EV24 | ODEED EV24 | CoDEx EV25 | U-TILISE TGRS23 |
|---|---|---|---|---|---|---|---|---|
| Prose words | 4,590 | 4,749 | 6,935 | 6,674 | 6,538 | 6,618 | 4,469 | 12,351 |
| Mean sentence length | **23.0** | 31.6 | 19.5 | 21.6 | 23.3 | 21.7 | 22.3 | 23.2 |
| 90th percentile sentence length | **36** | 53 | 32 | 34 | 38 | 39 | 37 | 43 |
| Sentences > 35 words (%) | **10.1** | 36.0 | 6.8 | 9.1 | 12.1 | 12.5 | 11.0 | 18.4 |
| **Decimals per 100 words** | **2.92** | 3.90 | 0.23 | 0.33 | 0.17 | 0.45 | 0.34 | 0.39 |
| dB values per 100 words | **1.37** | 1.56 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.11 |
| Sentences with ≥ 3 decimals (%) | **9.5** | 22.7 | 0.0 | 0.3 | 0.0 | 1.0 | 0.0 | 0.6 |
| p-values in prose (source count) | **14** | 20 | ~0 | 0 | 0 | 0 | 0 | 0 |
| Semicolons per 1,000 words | **0.0** | 12.6 | 0.7 | 0.3 | 0.0 | 0.3 | 0.7 | 1.3 |
| Parentheses per 100 words | **2.14** | 2.70 | 0.76 | 1.30 | 1.30 | 1.93 | 1.45 | 1.36 |
| ", but" per 1,000 words | **2.8** | 2.1 | 0.3 | 0.3 | 0.8 | 0.2 | 0.4 | 0.7 |
| ", and" per 1,000 words | **16.3** | 12.6 | 12.1 | 9.3 | 8.9 | 9.1 | 13.0 | 9.9 |
| "only" per 1,000 words | **4.4** | 2.7 | 1.0 | 0.7 | 0.8 | 1.1 | 2.7 | 1.7 |
| "against" per 1,000 words | **1.7** | 2.5 | 0.4 | 0.3 | 0.0 | 0.2 | 0.2 | 0.2 |
| "shows that / indicates / we observe" per 1,000 words | **0.4** | 0.2 | 0.7 | 0.3 | 2.0 | 1.5 | 1.6 | 0.9 |

Decimals per 100 words by section, from the source with floats excluded:

| Section | Value |
|---|---|
| Abstract | 0.44 |
| Intro, Related | 0 |
| Protocol | 2.47 |
| Method | 0.99 |
| Setup | 1.71 |
| **Results** | **6.84** |
| Conclusion | 0.24 |

The number-density problem is now almost entirely in Sec. 6, with a smaller one in Sec. 3 (v) and (vi).

Reading the table: sentence length and semicolons are fixed. Number density in Sec. 6 and the ", but" and "only" rhythm are the remaining measurable gaps. Parentheses are still about 1.5 times the venue rate.

---

## 3. Venue-format comparison

| Convention | Published papers (5 EarthVision, 1 TGRS) | Round 5 | Now | Status |
|---|---|---|---|---|
| Page-1 figure | All 5 EarthVision papers | None | Fig. 1: two panels at column width with 7 pt fonts (month histogram, gap curve) | **Resolved.** Three fixes for Fig. 1 (`scripts/paper_tables.py:656–667`): the y-label "patches beyond (%)" is unclear; the dashed 60-day line is not explained in the caption; the x-ticks are only 0 and 200 (use 0, 60, 120, …) |
| Abstract | 125 to 183 words (TGRS 202), 0 to 2 result numbers | 256 words, about 16 numbers | 227 words (24 lines), 6 numbers (32%, a third, 60 d, 1.8 dB, 13, 60 d) | Improved. Still the longest in the set. About 200 words is the floor if the two round-4 hedges stay (item 6) |
| Contributions | 3 verb-first bullets of 12 to 30 words. Usually one "We show…" | 35 to 60 words, with numbers | 3 bullets of 22 to 26 words, no numbers | **Resolved.** Optional: let bullet 2 state a finding in words |
| Introduction | 440 to 1,150 words (median about 560). Usually says what the experiments show | 740 | 442 | At the venue's minimum. No sentence on findings, which is fine given the abstract |
| Related work | 450 to 1,060 words, 2 or 3 groups, each with a topic sentence | 320 | 376, three run-in paragraphs including "Benchmark audits" (3 sentences) | Improved, still the thinnest in the set. Every paragraph opens with a citation and has no topic sentence. The audit paragraph has no remote-sensing-specific citation (item 19) |
| Numbers in results prose | 0.17 to 0.45 decimals per 100 words. Prose says what the table shows | 3.4 to 3.9 | 2.9 overall, **6.8 in Sec. 6** | **Main remaining gap** (items 1 to 4) |
| Uncertainty | None of the references report any | In prose | Table 3 plus prose | The table is good. The prose duplicates it |
| Captions | Tables 10 to 57 words (median about 25). Figures 15 to 50. Qualitative grids 80 to 137 | 112, 123, 96 | Tab. 1: 18, Tab. 2: 64, Tab. 3: 41, Tab. 4: 51, Tab. 5: 42, Fig. 1: 29, Fig. 2: 53, Fig. 3: 89, Fig. 4: 20 | **Resolved** |
| Tables | booktabs, 2 to 6 tables | 3 | 5, booktabs, `\footnotesize`, intervals in `\scriptsize` | Looks like the venue. The Tab. 2 "Mask" ✓ for the composite network contradicts 4_method:45 ("without the mask input") (item 17) |
| Figure legibility | Times-family fonts, at least 6 pt | Type 3 DejaVu, 4.5 pt diagram text | `pdffonts`: TrueType Times New Roman throughout. Fig. 2 at `\scriptsize` (7 pt) and natural width. Fig. 1 at 7 pt. Fig. 3 overlays about 6 pt | **Resolved** |
| Headings | Noun phrases | One question heading | Noun phrases throughout. The 6.2 heading wraps onto two lines. "Discussion and limitations" holds a two-sentence discussion | Minor (item 20) |
| References | 34 to 66 (TGRS 84) | 37 | 40 | Fine |
| Float order | | | Tab. 4 is first cited on p. 3 (3_protocol:28) but printed on p. 6. Flush-bottom stretch leaves visible gaps before run-in headings on pp. 2, 3, 5, 6 and 8 | Cosmetic |

**Page budget, measured.** In the review build with \TODO off, appending text to the conclusion showed that about 3 to 4 lines fit before the main text spills onto page 9. The gaps around "Limitations" and "Conclusion" on p. 8 are that slack being stretched. With items 1 to 12 applied together in a scratch build (in near-final wording: the abstract, conclusion and naming sentence differ slightly from the versions below, and those versions were built separately), the references start on **page 8 at line 546** (now: page 9, line 558). That frees roughly 13 to 15 lines for PROBEC and the TODO results.

---

## 4. Ranked rewrites (highest value first)

Line costs are numbered single-column lines, **measured** by building the change in a scratch copy where marked "(built)". The rest are estimates. "−" saves space. All rewrites avoid semicolons and keep at most about three numbers per sentence. Rewrites are given as LaTeX so they can be pasted.

### 1. 6_results:49–55, "Comparison with released models" (built: −2)
Why: 7 sentences, 5 restated Table 3 cells, "Most of the mean comes from", and three ", but"/", and" pairings. It is the paragraph a reviewer reads most closely.
```latex
In PSNR, the temporal network and UnCRtainTS do not differ significantly (\cref{tab:diffs}).
Ours is ahead on only 6 of 13 ROIs, most of the mean difference comes from Europe 1970/20 (\cref{sec:when}), and leaving out any one ROI keeps it between $-0.15$ and $+0.93$\dB.
The same holds separately for observed and never-observed pixels.
Our spectral angle is lower on 9 ROIs and our SSIM higher on only 4.
Our LPIPS is lower on \lpRoisUnc{} ROIs (\lpFull{} vs.\ \lpUnc{}), but only our loss contains an LPIPS term.
U-TAE trails the temporal network by 1.51\dB ($p{=}0.04$) and is worse in SSIM and LPIPS on all 13 ROIs.
Under the original sampling, UnCRtainTS leads by 0.34\dB.
On patches whose target is an input, it reaches 37.4\dB, against 33.6\dB for our network, which was never trained to copy.
```

### 2. 6_results:119–128, "Temporal gap" (built: −3)
Why: it restates Tab. 3 (3.19, −0.85, 1.72, p values). "The gap split also follows climate" is imprecise, and 127–128 stack appositives ("all European, by 2.6 to 7.9 dB", "two at 34°S, one in the Mojave and one in Queensland, by 0.8 to 5.0 dB"). The point about stacking being better on far targets is already made in 6.3.
```latex
\Cref{fig:strat} and \cref{tab:diffs} split the test set by the gap between the target and the nearest input.
Within 60 days, the two models do not differ significantly.
On the 34\% of patches whose target lies more than 60 days from every input, the temporal network leads by 3.19\dB ($p{=}0.02$), and the lead survives leaving out any single ROI or removing the snow patches.
About half of it does not depend on the dates: the composite network, which sees none, already leads UnCRtainTS there by 1.72\dB on all 8 ROIs.
Model capacity, training pairs drawn at any gap and the loss are all possible causes, and only a retrained UnCRtainTS could separate them.
The gap is also confounded with geography.
The temporal network leads by 2.6 to 7.9\dB on the three ROIs where most targets are far, all in Europe, and trails by 0.8 to 5.0\dB on the four where almost none are: two at 34$^\circ$S, one in the Mojave Desert and one in Queensland (\cref{tab:roi}).
```

### 3. 6_results:43–46, "Temporal fusion" (built: −3)
Why: "from 27.20 to 28.96 dB, a difference of 1.76 dB [..] (p<0.001)" packs 6 numbers into the first sentence, and the endpoints are already in Tab. 2. Line 46 joins unrelated clauses.
```latex
Giving the network the individual dates raises PSNR by 1.76\dB\ci{1.22}{2.29} ($p{<}0.001$).
The gain appears on all 13 ROIs and 78\% of patches, in every subset of \cref{tab:diffs} and for each seed, and SSIM, SAM and LPIPS improve on at least 12 ROIs.
With best-validation checkpoints it shrinks to 1.04\dB.
\Cref{sec:ablation} compares the two networks with matched inputs.
```
Tab. 3 shows differences against UnCRtainTS only, so "in every subset of Tab. 3" makes the reader subtract one column from the other. Add to the Tab. 3 caption: "Temporal − composite is the difference of the two Δ columns." (+1 line in the caption.) Alternatively, keep "(1.86 and 1.66 dB)" after "for each seed" if the per-seed values matter.

### 4. 6_results:131–137, "Observed pixels" (built: −2)
Why: it repeats Tab. 3 cells (1.70, 2.88, 2.62). The colon list at :135 is 38 words. "Conversely" is a weak link.
```latex
Crossing the gap with the pixel set (\cref{tab:diffs}) shows that far targets favour the temporal network on both pixel sets.
For near targets, UnCRtainTS tends to be better on observed pixels (ahead on 10 of 12 ROIs, $p{=}0.09$).
On the 898 fully observed patches, both UnCRtainTS and the nearest-clear-pixel baseline beat our network (baseline 32.30 vs.\ 30.60\dB), and the baseline is also ahead on 4 of 13 ROIs overall.
Three of our design choices probably contribute.
Nearly clear inputs are rare in training (\cref{sec:setup}), the loss weights observed pixels by only $1-\beta=0.2$, and the network re-predicts every pixel instead of passing visible ones through.
Pasting back the clear composite pixels from dates within 30 days of the target raises PSNR on fully observed patches to 32.13\dB, but overall by only 0.19\dB\ci{-0.41}{0.95}.
Where more than 90\% of the patch is never observed, the temporal network leads instead (2.62\dB, $p{=}0.13$).
```

### 5. 7_conclusion:20–24, Conclusion (built: −3)
Why: this is the third pass through the abstract's formula. Line 22 is garbled. Line 24 copies the abstract word for word. A conclusion should draw out the implication, not replay the results.
```latex
The standard sampling of SEN12MS-CR-TS can give a model its own target as input, depends on the processor, and averages short-range gap filling, seasonal prediction and snow removal into a single score.
Separating these regimes changes what a comparison shows.
Giving a SAR--optical network the individual dates helps on every test ROI.
Against UnCRtainTS, however, the overall tie hides a lead on distant targets and on one snowy ROI, and weaker results where a clear input is close in time.
We recommend that results on this benchmark exclude the target from the inputs, share the exact test dates, state the bands used, report results by temporal gap and snow, and resample ROIs rather than patches.
```
The release sentence remains in the abstract. If you want it in the body as well, put it once at the end of "Our protocol" (3_protocol:76), not here.

### 6. 0_abstract:2–11, Abstract (built: −2, 203 words)
Why: it fixes the garden path at :6, the informal "decides the overall mean", and the "a protocol … re-runs the baselines" personification. Both round-4 hedges stay (attention beats stacking only within 60 days, and it averages the clear dates). Going much below about 200 words would mean dropping one of those hedges.
```latex
Multi-temporal cloud-removal models reconstruct cloud-free Sentinel-2 images from several cloudy acquisitions and Sentinel-1 SAR, and are usually compared on SEN12MS-CR-TS.
We audit its test protocol.
For 32\% of test patches the target is one of the inputs, and ties between equally clear candidate dates are broken in a processor-dependent way.
All inputs are January--February acquisitions, so a third of the targets lie more than 60 days from every input, and many inputs show snow that the targets lack.
As a case study, we add a per-date encoder and cloud-aware temporal attention to a four-band SAR--optical network that otherwise sees only a composite of the inputs.
This raises PSNR by 1.8\dB, with a gain in every test region.
Attention beats stacking the dates as channels only when an input lies within 60 days of the target, and it averages the clear dates rather than selecting one.
On frozen test samples that exclude the target, with the released baselines re-run, the network does not differ significantly from UnCRtainTS overall.
About half of its lead on distant targets is present without the dates, and one snowy region drives most of the overall difference.
We will release the frozen test dates, per-patch scores and evaluation code.
```

### 7. 1_intro:29–31, vary the wording against the abstract (built: 0)
Why: lines 29–30 restate abstract sentences 3 and 4 almost word for word. Line 31 is a 46-word four-verb list.
```latex
As \cref{fig:teaser} shows, the inputs are always the first acquisitions of the year, whereas the target can come from any month.
The sampler can also give the model its own target as an input, picks different targets on different processors, and often pairs snowy inputs with snow-free targets.
We therefore evaluate on frozen test dates with the target excluded, re-run every baseline on these samples, and report results by temporal gap and snow.
Uncertainty is estimated by resampling whole regions of interest (ROIs).
```

### 8. 1_intro:33, define the two names at first use (built: +1)
Why: both names are used on pp. 2 and 3 (Fig. 2 caption, 2_related:7, 3_protocol:64) but defined only at 4_method:44–45. Published papers name the method in the introduction.
```latex
For the second question, we add a temporal branch to a SAR--optical restoration network that sees only a composite, turning this \emph{composite network} into a \emph{temporal network} (\cref{fig:method}).
```
4_method:44–45 can keep the italics as a reminder.

### 9. 3_protocol:63, ungrammatical (0)
"…scores 28.42 and 27.89 dB on the two sets, and up to 4.9 dB apart on one ROI." becomes:
```latex
Under our protocol, where a different target also changes the inputs, the released UnCRtainTS scores 28.42 and 27.89\dB on the two sets of targets, with a difference of up to 4.9\dB on a single ROI.
```

### 10. 3_protocol:56, lowercase sentence start and dangling participle (0)
"s2cloudless also flags many snow pixels as cloud, and counting masked pixels, 1,389 patches show snow in an input." becomes:
```latex
Because s2cloudless also flags many snow pixels as cloud, the count rises to 1{,}389 patches if masked pixels are included.
```

### 11. 4_method:67, concession that does not follow (0 to +1)
"…so that at initialisation the temporal branch adds nothing, although the network is trained from scratch." becomes:
```latex
We initialise $W_O$, $\kappa^\varnothing$, $\nu^\varnothing$ and $W_e$ to zero, so the temporal branch contributes nothing at initialisation. No weights are copied from the composite network.
```

### 12. 6_results:58, Examples (+1, or −1 for the short version)
"the temporal network draws field boundaries and terrain that no optical input shows, where UnCRtainTS is smooth or tinted, although a sharp but wrong pattern can mislead more than a blurred one." becomes:
```latex
In rows 1 and 2 of \cref{fig:qual}, the temporal network reconstructs field boundaries and terrain that no optical input shows, whereas UnCRtainTS is smooth or colour-shifted. Sharper is not necessarily better, since a sharp but wrong pattern can mislead more than a blurred one.
```
Short version (−1): keep only the first sentence.

### 13. 6_results:146 and :151, lab-notebook phrasing (0 to +1)
- :146 "…we repeated this comparison with two epoch-100 attention models, the last row of Tab. 5 and seed 1." becomes:
```latex
Because the seed-42 temporal network was selected on validation data, which favour near targets (\cref{sec:setup}), we repeated this comparison with two attention models taken at epoch 100: the last row of \cref{tab:ablation} and the seed-1 temporal network.
```
- :151 "…we compare against the unaltered network run on the same CPU (29.13 dB)." becomes:
```latex
Probes alter the trained seed-42 temporal network at test time. We compare each probe with the unaltered network run in the same CPU setting, which scores 29.13\dB instead of 29.10\dB on GPU.
```
Check that the CPU/GPU explanation is the true reason for 29.13 against 29.10.

### 14. 3_protocol:62 and :68, lab-notebook phrasing (0 to +1; needs two facts from you)
- :62 "On two node types of our cluster" becomes "On two CPU types (*[model A]* and *[model B]*)". Naming the processors also answers the first question a reviewer will ask.
- :68 "but our early runs, which read every tile under train, gained 1.0 to 1.9 dB on these ROIs, against 0.4 to 0.7 dB elsewhere." The comparator is missing: gained relative to what? Suggested form:
```latex
The UnCRtainTS split lists exclude them, but a loader that reads every tile under \texttt{train} does not. Networks we trained this way scored 1.0 to 1.9\dB higher on these ROIs than [comparator], against 0.4 to 0.7\dB on the other ROIs.
```

### 15. 6_results:153 and :155, wording collisions (0)
- :153 "The loss falls on never-observed pixels (1.12 dB) and is absent on fully observed patches" collides with the training loss. Rewrite:
```latex
The drop comes from never-observed pixels (1.12\dB), and fully observed patches are unaffected ($+0.04$\dB).
```
- :155 "lowers it to 22.1 dB, by 12.8 dB on never-observed pixels" collides "to" with "by". Rewrite:
```latex
Removing the null token lowers it to 22.1\dB, with a drop of 12.8\dB on never-observed pixels and none on fully observed patches ($-0.03$\dB).
```

### 16. Ablation: move the four intervals into Tab. 5 (built: −1 prose, +1 caption, net 0)
- Add a column "Δ [95% int.]" with `\scriptsize` intervals, as in Tab. 3, and shorten the row labels ("+ mask input", "+ stacked dates", "+ attention", "w/o target DOY"). With `\tabcolsep` of 2.2 pt it fits the column (checked visually).
- Caption clause: "Δ: PSNR change from the row above (last row: from row 4), with 95% ROI-bootstrap interval."
- Prose at 6_results:142–144, 148:
```latex
Adding the composite's cloud mask as an input has no measurable effect.
Stacking all dates as extra input channels raises PSNR, though not significantly, and lowers SSIM.
Replacing stacking by per-pixel attention gains a further 1.10\dB ($p{=}0.04$, 8 of 13 ROIs) and restores SSIM.
...
Removing the target day of year (DOY) from $e$ has no significant effect, but the date encoder still receives it through $\phi$, so this row does not test its value.
```

### 17. Tab. 2 caption (5_setup:17) and 5_setup:64 (0)
- "*Mask*, *Date*: use of cloud masks and of the target date." The composite network has ✓ under Mask, but 4_method:45 says it lacks the mask input. Rewrite:
  - "*Mask*: cloud masks used, to build the composite or as input. *Date*: target date used."
- 5_setup:64 "With β=0.5, the temporal network still gains 1.71 dB […] over the composite network" leaves the composite network's β unclear. Rewrite:
```latex
Trained with $\beta{=}0.5$, the temporal network still gains 1.71\dB\ci{1.12}{2.30} over the composite network ($\beta{=}0.8$).
```

### 18. 7_conclusion:4 and :11 (+1)
- :4 is a prescriptive opener, and "where" is ambiguous. Rewrite:
```latex
In operational use, pixels that a nearly simultaneous input shows clear should be passed through rather than re-predicted: there the temporal network is worse than UnCRtainTS and the nearest-clear-pixel baseline (\cref{sec:when}).
```
- :11 joins two unrelated limitations, and "carries no latitude" is unclear. Rewrite:
```latex
The day-of-year conditioning ignores latitude, so the same date can mean different seasons. Targets are also not guaranteed to be free of cloud or shadow.
```

### 19. Related work (0, or +2 with the optional sentence)
- 2_related:17 "Neither model receives cloud masks." follows three models. Rewrite: "None of these models receives cloud masks."
- 2_related:23 "inflates reported performance across machine-learning-based science" lifts the cited paper's title. Rewrite: "…in many fields that apply machine learning~\cite{kapoor2023leakage}."
- Optional (+2): the "Benchmark audits" paragraph has no remote-sensing citation, although the paper is an EO audit. Suggested sentence, **verify the reference before citing**: "For convolutional networks on remote-sensing imagery, spatially autocorrelated validation samples inflate accuracy estimates~\cite{kattenborn2022spatial}." The reference is Kattenborn et al., *ISPRS Open Journal of Photogrammetry and Remote Sensing* 5:100018, 2022.

### 20. 6_results:107, heading (built: −1)
"Analysis by snow, temporal gap and observed area" wraps onto two lines. Rename it "**Stratified analysis**". The three run-in headings below it already name the strata.

### Zero-cost fixes (do them all)
- 6_results:110 "finding (iii)" becomes "property (iii)". Tab. 1 and Sec. 3 call them properties.
- 3_protocol:76 "re-run on exactly our samples (3,716 test patches)" becomes "re-run on the same 3,716 test samples". At 5_setup:35, "on exactly our samples" becomes "on the same samples".
- 6_results:114 "plausibly learned this" becomes "probably learned this behaviour".
- 6_results:116 "the two models differ by only −0.10 dB": a signed value after "differ by". Rewrite: "the difference falls to −0.10 dB".
- 3_protocol:59 "(median: eight)" becomes "…several dates, a median of eight, have zero cloud cover."
- 3_protocol:71 "(U-TAE: 27.54 against 27.05 dB)" becomes "(U-TAE: 27.54 vs. 27.05 dB)".
- 3_protocol:34 "our headline differences" becomes "the differences in Tab. 3".
- 1_intro:4 "revisit every location every few days" becomes "revisit each location every five days".
- 1_intro:26 drop "actually".
- Fig. 2 caption (1_intro:19). "T: per-pixel attention over the input dates, whose features a shared encoder computes from…" has an object-fronted relative clause. Rewrite: "T: per-pixel attention over features of the input dates, computed by a shared encoder from each date's image, cloud mask, SAR and offset to the target."
- Fig. 1 (`scripts/paper_tables.py:664–667`):
  - y-label "patches beyond (%)" becomes "targets farther (%)".
  - x-label becomes "days from target to nearest input".
  - x-ticks at 0, 60, 120, 180, 240, 300.
  - Add "Dashed: 60 days." to the caption. The last caption line has room.

**Net effect if 1 to 20 are all done:** about −10 to −12 lines. The measured groups give: Results −11 (including the heading), abstract −2, conclusion −3, intro 0, names +1. The sentence fixes cost about +3 together, and items 18 and 19 about +1 to +3. Add the existing 3 to 4 lines of slack and about 13 to 15 lines are free on p. 8. With items 1 to 12 applied together in a scratch build (near-final wording), the references begin on page 8 at line 546.

---

## 5. What a native-English expert reader would find wrong or odd

Most of these also appear in Sec. 4. They are listed here so that nothing is missed.

1. 0_abstract:6 "a SAR–optical network for the four 10 m bands that otherwise sees": the relative clause attaches to the wrong noun.
2. 0_abstract:9 "a protocol that … re-runs the released baselines": a protocol does not run anything.
3. 0_abstract:10 "a single snowy region decides the overall mean": informal. Use "dominates" or "drives most of the difference".
4. 1_intro:5 "these gaps": "gaps" has no antecedent. Cloud was mentioned, gaps were not.
5. 2_related:17 "Neither model" after three models.
6. 2_related:23 "across machine-learning-based science": an unidiomatic phrase lifted from the cited title.
7. 3_protocol:28 "one of them, stored in the East Asia folder, lies in northern Queensland": this reads as trivia unless the reader knows it explains the paper's label "Australia 1868/73". Say so: "we label it Australia 1868/73".
8. 3_protocol:34 "headline differences": journalistic.
9. 3_protocol:56 lowercase sentence start and dangling "counting masked pixels".
10. 3_protocol:59 "(median: eight)" and 3_protocol:71 "(U-TAE: 27.54 against 27.05 dB)": note style.
11. 3_protocol:62 "two node types of our cluster": lab jargon, and it does not name the processors.
12. 3_protocol:63 the second clause has no verb.
13. 3_protocol:68 "gained 1.0 to 1.9 dB" with no comparator, and "our early runs".
14. 3_protocol:76 and 5_setup:35 "on exactly our samples": unidiomatic word order.
15. 4_method:29 "…, with N=3." tacked onto the end of a long sentence. Start with "We use N=3 steps on the grid…".
16. 4_method:67 "although the network is trained from scratch": a concession with nothing to concede against.
17. 5_setup:64 "With β=0.5": unclear which network.
18. 6_results:46 and 5_setup:29: unrelated clauses joined by ", and".
19. 6_results:50 "Most of the mean comes from": should be "most of the mean difference".
20. 6_results:58 "where UnCRtainTS is smooth or tinted": "whereas" is meant, "tinted" is odd (use "colour-shifted"), and the aphorism hangs on "although".
21. 6_results:110 "finding (iii)": the paper calls them properties.
22. 6_results:116 "differ by only −0.10 dB": signed value after "differ by".
23. 6_results:127 "The gap split also follows climate": "is confounded with geography". Lines 127–128 also stack appositives.
24. 6_results:146 "the last row of Tab. 5 and seed 1": a seed is not a model.
25. 6_results:153 "The loss falls on…": collides with the training loss.
26. 6_results:155 "lowers it to 22.1 dB, by 12.8 dB on…": "to" and "by" collide.
27. 7_conclusion:4 "…should keep pixels that a nearly simultaneous input shows clear, where the temporal network is worse": "where" is ambiguous.
28. 7_conclusion:11 "carries no latitude": compressed. The sentence also joins two unrelated limitations.
29. 7_conclusion:22 garbled coordination, and "its advantage" right after "not significantly better".
30. Tab. 2 Mask ✓ for the composite network against 4_method:45 "without the mask input".
31. Fig. 1(b) y-label "patches beyond (%)".
32. Seed values as model names ("the seed-42 temporal network", "seed 1"). This is acceptable in moderation, but it is the most common remaining ML-notebook marker. Consider "run 1 (seed 42)" and "run 2 (seed 1)" defined once in Sec. 5.

Spelling is consistently British (normalised, initialise, analyse, colour, favour, penalised). CVPR accepts this, so no change is needed.

---

## 6. Status of the round-5 items

**Resolved:**
- A1 to A5. I1 to I11. R1 to R4. P1 to P7 and P9. M1 to M4 and M6. E1 to E8.
- Results 1 to 3 and 5 to 18.
- All captions. F1 to F7: legend prose removed, composite arrow drawn as a bracket from all dates, `\scriptsize` at natural width, TrueType Times fonts, "nearest input" labels, paste-back removed from Fig. 4.
- T1, T2, T4.
- Page-1 teaser. Audit table (Tab. 1). Contributions. Question devices. Semicolons. Long-sentence tail.

**Partly resolved:**
- A6, abstract length: 227 words against the 185 target. About 200 is realistic (item 6).
- Structural 7, repeated formula: reworded, but the same sequence remains in three places plus one verbatim sentence (items 5 and 7).
- Priority 2, statistics out of the prose: Table 3 exists, but the prose still restates it (items 1 to 4 and 16).
- Structural 5, related-work balance: the audit paragraph was added, but the section is 376 words and has no EO-specific audit citation (item 19).
- Structural 4, naming: descriptive names were adopted, but they are used before they are defined (item 8).
- P8: 3_protocol:56 is still awkward (item 10).
- M5: replaced by a new non-sequitur at 4_method:67 (item 11).
- Results 4: the aphorism is now hung on "although" (item 12).

**Unchanged, optional:**
- T3: ∞ in the "orig. sampling" column. Defensible as captioned.
- The two-topic title. Your call. Question titles are acceptable at CVPR.

---

## 7. Files used

- Review build (with \TODO off): `/private/tmp/claude-501/s/982523937841/scratchpad/r6s/main.pdf`.
- Page renders: `/private/tmp/claude-501/s/982523937841/scratchpad/r6/pg-01.png` to `/private/tmp/claude-501/s/982523937841/scratchpad/r6/pg-10.png`.
- Float-free statistics inputs: `/private/tmp/claude-501/s/982523937841/scratchpad/r6/nofloat_r6.raw.txt` (now) and `/private/tmp/claude-501/s/982523937841/scratchpad/r6/nofloat_r5.raw.txt` (round 5).
- Statistics script: `/private/tmp/claude-501/s/982523937841/scratchpad/r6/tools/ext_stats.py`.
- Trial rewrites that were built and measured:
  - `/private/tmp/claude-501/s/982523937841/scratchpad/r6/tools/rewrites.py`
  - `/private/tmp/claude-501/s/982523937841/scratchpad/r6/tools/rewrites2.py`
  - `/private/tmp/claude-501/s/982523937841/scratchpad/r6/tools/apply.py` applies them to a copy.
- Build with all rewrites applied: `/private/tmp/claude-501/s/982523937841/scratchpad/r6/try/all/main.pdf`.
