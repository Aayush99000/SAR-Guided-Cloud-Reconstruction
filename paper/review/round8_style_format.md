# Round 8: style and format review

**Reviewer.** A senior editor for CVPR workshop papers in remote sensing, and a native English speaker.

**Question.** What in the current draft still reads as machine-written, and what departs from EarthVision / CVPR format?

**Scope.** Wording, structure and typesetting. There is no science or number audit, except where a sentence is ambiguous or cannot be checked.

**Inputs.**
- The review build `scratchpad/r8rev/main.pdf` (commit 44a160b, TODO notes hidden), read cold first.
- The current sources.
- The five EarthVision papers and U-TILISE in `scratchpad/refpapers/`.
- The CVPR 2027 author kit.

I formed the view below before reading `round7_style_format.md` and `meta_review_round7.md`. Sec. 6 compares with them.

No file under `paper/` other than this report was edited.

**Line numbers refer to commit 44a160b**, the source of the r8rev build. While this review was running (about 17:25–17:27 on Dec 30), another process changed all eight `paper/sec/*.tex` files and `numbers.json` in the working tree. Examples: the abstract now gives "34\% of our targets, and 72\% of those another processor selects", the method merges the Sampling paragraph into the bridge paragraph, and Sec. 6 states the original-sampling comparison as "ahead, though not significantly". After those edits, the rewrite tuples a1, b1, g1, g2, i1, l1, m1, n1, p1, r1, w1, x1 (in 3_protocol and 4_method) and fn1 in `scratchpad/r8/style/tools/rw8.py` no longer match the sources character for character. Re-locate them by content before applying. Their line costs were measured against 44a160b. Some of the concurrent edits add new instances of the tells listed below, such as ", so" in 4_method ("so only draws near $t{=}1$", "so the network acts as a one-pass regressor"), a new semicolon join ("regressor; we use $N{=}3$") and "though not significantly".

---

## 1. Verdict

**The risk of reading as machine-written is moderate, at the low end.** A reader who is not looking for AI text will take this for a terse, careful author with a statistics habit. A reader who is primed will find signs in four places.

**What reads as human.**
- The vocabulary is clean. None of these appear: leverage, crucial, notably, comprehensive, novel, furthermore, moreover, delve, highlight, robust.
- There are no em-dash asides and no rhetorical questions.
- Sec. 3 has the kind of detail a generator rarely produces unprompted: the processor models and NumPy version, frozen ponds near Tianjin, the ROI filed under East Asia that lies in Queensland. It is the most convincing section.
- Sentence length (mean 21.5 words) is within the venue range. So are hedges and first person.

**What still reads as generated.** In order of how strongly a reader will notice:

1. **The abstract is a list of findings.**
   - It has eleven one-fact sentences, ten numbers and 224 words. The EarthVision references have 125–183 words and no result numbers.
   - It orders the findings badly: the one-seed ablation comes before the main comparison.
   - It ends results sentences with tacked-on ", and …" clauses (0_abstract.tex:5, 8, 10).
   - It ends on a free-standing sentence whose referent is unclear: "One snowy region drives most of the overall difference" (0_abstract.tex:11).
2. **Sec. 6 has a ledger cadence.**
   - Nearly every sentence is a claim, then an ROI count, then a p-value, then a qualifier.
   - Sec. 6.3 says "not significant(ly)" four times in nine sentences.
   - **Four of the last five Results paragraphs end on a qualifier** (6_results.tex:140, 152, 159, 163).
   - One of these endings is an aphorism of the "X, not Y" kind that readers now associate with LLM prose: "the probes show reliance, not necessity" (6_results.tex:159).
3. **A new cadence tell: ", so [consequence]".**
   - It appears 16 times: **3.5 per 1,000 words, against 0.0–0.2 in all six references.**
   - It combines with five "therefore" and eight "because" to give a reasoning-chain rhythm. Every fact is followed by its implication, as in "…, so the network acts as a one-pass regressor", "…, so this row tests the e pathway alone" and "…, so the attention spreads its weight".
   - This is largely what round 7's removal of ", but" turned into. The concession pattern became a consequence pattern.
4. **Compressed, cryptic sentences and rebuttal asides.** They read like machine output edited down:
   - "About half of it needs no dates." (6_results.tex:125)
   - "because validation rewards copying" (5_setup.tex:40)
   - "Overall, the baseline is still ahead on 4 of 13 ROIs." (6_results.tex:136; ambiguous)
   - "We keep the bridge because our networks were trained with it." (4_method.tex:31)
   - "Only retraining could remove their other differences from our networks." (5_setup.tex:15, placed before the differences it refers to)
   - "The temporal network is trained from scratch." (4_method.tex:93)
   - There is also one grammatical error a copy editor will flag at once, a dangling modifier: "Split further by pixel set (Tab. 3), far targets favour …" (6_results.tex:133).

**What the numbers say** (Sec. 2):
- The universal-quantifier excess is content, not style. Excluding per-date, per-pixel and "all 13 ROIs" uses, it is 6.1% of sentences, inside the reference range of 2.6–12.0%.
- Contrast/concession (14.1%) and negation (14.1% after excluding "never observed" and significance reporting) remain about twice the EarthVision papers. They are near U-TILISE (11.6% and 13.7%).
- Decimal numbers in prose are 5–10 times the references. This is inherent to an audit, and a reviewer will accept it.

**The rewrite package (Sec. 3)** addresses items 1–4:
- **It frees 6 lines**: References move from line 544 to line 538, with every float on the same page.
- It halves ", so" (3.5 → 1.8 per 1,000 words).
- It brings ", and" chaining close to the venue range (15.0 → 13.6; the references range 8.9–13.0).
- It brings colons to the edge of the venue range (2.4 → 4.7; the references range 4.9–9.8).
- It removes the aphorism, the "so" in the attention paragraph that does not follow from its evidence, the "though not significantly" ending, the dangling modifier and the cryptic sentences.
- Three Sec. 6.3 paragraphs still close on a qualified statement: "(not significant)", "might compensate" and "by only 0.14 dB". That is honest ablation reporting, and I did not force it further.

With it, I would put the risk at low.

---

## 2. Measured statistics against the references

**Method.**
- Copied `paper/` to `scratchpad/r8/style/nofloat/`.
- Stripped floats with `r6/tools/strip_floats.py`.
- Switched to camera-ready `cvpr` and set `\renewcommand{\TODO}[1]{}`.
- Built with `tectonic` and ran `pdftotext -raw`.
- Ran `r5/style_stats.py`, `r7/style/tools/sentmarks.py` and `r7/style/tools/tells.py`.
- New scripts, using the same prose extraction:
  - `r8/style/tools/words.py`: per-1,000-word rates;
  - `r8/style/tools/adjusted.py`: negation without "never observed" and significance phrases; quantifiers without per-date, per-pixel and "all 13 ROIs" uses;
  - `r8/style/tools/marklist.py`: lists the sentences carrying two or more marker types.
- "Package" is the same pipeline on the build with every Sec. 3 rewrite applied except the optional ones (`scratchpad/r8/style/nofloat_pkg/`).

The current values match the round-7 final stats exactly (14.1 / 18.8 / 20.7 / 9.4), so the text has not drifted since then.

| Measure | **Now** | Package | L1BSR EV23 | UnCRtainTS EV23 | Cross-sensor SR EV24 | ODEED EV24 | CoDEx EV25 | U-TILISE TGRS23 | Ref. range |
|---|---|---|---|---|---|---|---|---|---|
| Prose words / sentences | 4,603 / 213 | 4,474 / 201 | 6,674 / 309 | 6,935 / 354 | 6,538 / 281 | 6,618 / 304 | 4,469 / 200 | 12,351 / 510 | |
| Mean sentence length | 21.5 | 22.2 | 21.6 | 19.5 | 23.3 | 21.7 | 22.3 | 23.2 | 19.5–23.3 |
| CV of sentence length | **0.52** | 0.52 | 0.57 | 0.61 | 0.60 | 0.67 | 0.64 | 0.64 | 0.57–0.67 |
| Sentences ≤ 10 words | 13.1% | 12.4% | 15.9 | 18.4 | 14.6 | 20.4 | 17.5 | 19.2 | 14.6–20.4 |
| Sentences > 35 words | 8.5% | 9.0% | 9.1 | 6.8 | 12.1 | 12.5 | 11.0 | 18.4 | 6.8–18.4 |
| Decimals per 100 words | **1.98** | 1.99 | 0.33 | 0.23 | 0.17 | 0.45 | 0.34 | 0.39 | 0.17–0.45 |
| Parentheses per 100 words | **2.19** | 2.21 | 1.30 | 0.76 | 1.30 | 1.93 | 1.45 | 1.36 | 0.76–1.93 |
| Colons per 1,000 words | **2.4** | 4.7 | 6.1 | 6.8 | 5.7 | 8.5 | 9.8 | 4.9 | 4.9–9.8 |
| Semicolons per 1,000 words | 0.2 | 0.4 | 0.3 | 0.7 | 0.0 | 0.3 | 0.7 | 1.3 | 0–1.3 |
| **", so" per 1,000 words** | **3.5** | 1.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0–0.2 |
| ", and" per 1,000 words | **15.0** | 13.6 | 9.3 | 12.1 | 8.9 | 9.1 | 13.0 | 9.9 | 8.9–13.0 |
| "only" per 1,000 words | **3.0** | 2.7 | 0.7 | 1.0 | 0.8 | 1.1 | 2.7 | 1.7 | 0.7–2.7 |
| Sentences with contrast/concession marker | **14.1%** | 13.4% | 7.8 | 5.9 | 10.0 | 8.2 | 11.0 | 11.6 | 5.9–11.6 |
| Sentences with negation | **18.8%** | 17.4% | 5.5 | 2.8 | 4.3 | 6.2 | 5.5 | 13.7 | 2.8–13.7 |
| … excluding "never observed" and significance reporting | 14.1% | 13.9% | 5.5 | 2.8 | 4.3 | 6.2 | 5.5 | 13.7 | 2.8–13.7 |
| Sentences with every/each/all/any | **20.7%** | 21.9% | 9.1 | 7.3 | 9.3 | 2.6 | 13.5 | 13.1 | 2.6–13.5 |
| … excluding per-date, per-pixel and "all 13 ROIs" uses | 6.1% | 7.0% | 9.1 | 5.4 | 8.5 | 2.6 | 12.0 | 11.4 | 2.6–12.0 |
| Sentences with ≥ 2 of the three markers | **9.4%** | 8.5% | 1.6 | 2.8 | 2.5 | 2.6 | 6.5 | 7.6 | 1.6–7.6 |
| Sentences with a parallel triplet | 10.8% | 10.9% | 16.5 | 18.1 | 17.4 | 17.1 | 22.0 | 5.9 | 5.9–22.0 |
| Hedges per 1,000 words (probably, may, …) | 1.5 | 1.6 | 1.2 | 0.9 | 0.8 | 1.2 | 1.6 | 2.0 | 0.8–2.0 |
| we/our/us per 1,000 words | 13.9 | 13.0 | 17.2 | 14.7 | 11.5 | 14.1 | 23.5 | 9.9 | 9.9–23.5 |
| Abstract: words / result numbers | **224 / 10** | 220 / 10 | 181 / 0 | 142 / 0 | 171 / 0 | 183 / 0 | 125 / 0 | 202 | 125–202 |
| Paragraphs whose last sentence has a qualifier word (crude regex: not/no/only/but/still/without/may/…) | 14 of 50 | 13 of 50 | | | | | | | |

**Reading the table.**
- **At venue level:** mean sentence length, long sentences, semicolons, hedges, first person, triplets, and quantifiers once technical uses are excluded.
- **Mildly off:** rhythm. The CV is 0.52 against at least 0.57, and there are slightly too few short sentences. ", and" chaining and parentheses are also mildly off.
- **Clearly off, and stylistic:** ", so" (3.5 against ≤ 0.2) and colons (2.4 against ≥ 4.9).
  - These two are linked. Where the references write "X: Y" or start a new sentence, this draft writes "X, so Y".
  - The package moves both.
- **Clearly off, and partly content:** contrast/concession and negation.
  - The remaining negations mostly describe absences that are the subject of the paper: "no added noise", "without the mask input", "no perceptual loss", "is given no date", "no SAR from the target date", "Without the 448 snow patches".
  - "only" (14 instances) is the largest single contrast marker. About half of its uses are definitional ("sees only a composite", "only the best-validation checkpoints are available").
  - The package removes the editorial uses. Going further means rewriting sentences that carry content.
- **Off by design:** decimals (5–10 times the references). Sec. 3 has 3.1 decimals per 100 words and Sec. 6 has 3.4. Almost none restates a table cell, so leave them.
- **Why the per-sentence shares barely move under the package:** several rewrites merge two sentences (b1, c2, n1, o1), which shrinks the denominator. In absolute counts, the package removes 6 of 34 contrast markers and 3 of 47 negations.

---

## 3. Ranked rewrites

**How line costs were measured.**
- Each rewrite was applied alone to a scratch copy of the review build, with TODO notes hidden. The harness is `scratchpad/r8/style/tools/measure1.sh` with `tools/rw8.py`.
- I recorded the line number of the "References" heading. It is **544 on page 8 now**, and page 8 ends at line 548.
- "Cost" is the change in that number. It is 0 when a rewrite only re-breaks a paragraph.
- I also checked that Tables 2 and 5 and Figures 3 and 4 stay on pages 5, 7, 7 and 7.
- **The package (everything below except the items marked *optional*) gives References at line 538, a gain of 6 lines, with all floats in place.** The build is `scratchpad/r8/style/package_review_build.pdf`.
- No rewrite in the package adds a line on its own.

### 1. Abstract (0_abstract.tex:5–11). Cost 0
**Why:**
- It puts the comparison before the ablation, following the order of the paper.
- It replaces ", so" with a colon.
- It splits off the two tacked-on ", and" clauses.
- It turns the free-standing "One snowy region drives most of the overall difference" into a clause attached to the result it qualifies.
- It uses "frozen test dates", the term of the last sentence, instead of "frozen samples".

Result: 220 words, 11 sentences. To get under 205, drop "It spreads its weight over the clear dates." (−8 words; that finding is then only in Sec. 6.3).

**Meaning:** "its overall lead comes from one snowy region" is the direct form of "drives most of the overall difference". The mean difference goes from +0.53 to −0.15 dB without Europe 1970/20.

Before:
```latex
All inputs are January--February acquisitions, so a third of the targets lie more than 60 days from every input, and many inputs show snow that the targets lack.
As a case study, we add a per-date encoder and cloud-aware temporal attention to a four-band SAR--optical network that otherwise sees only a composite of the inputs.
This raises PSNR by 1.0 to 1.8\dB, depending on how checkpoints are selected.
In a one-seed ablation, attention outperforms stacking the dates as channels for targets within 60 days of an input but not for distant ones, and it spreads its weight over the clear dates.
With the target excluded and all baselines re-run on frozen samples, the network does not differ significantly from the strongest baseline, UnCRtainTS.
On targets more than 60 days from every input it is 3\dB better, and the original composite-only network already has half of this margin.
One snowy region drives most of the overall difference.
```
After:
```latex
All inputs are January--February acquisitions: a third of the targets lie more than 60 days from every input, and many inputs show snow that the targets lack.
As a case study, we add a per-date encoder and cloud-aware temporal attention to a four-band SAR--optical network that otherwise sees only a composite of the inputs.
This raises PSNR by 1.0 to 1.8\dB, depending on how checkpoints are selected.
With the target excluded and all baselines re-run on frozen test dates, the network does not differ significantly from the strongest baseline, UnCRtainTS, and its overall lead comes from one snowy region.
On targets more than 60 days from every input it is 3\dB better, half of which the composite-only network already achieves.
In a one-seed ablation, attention outperforms stacking the dates as channels for targets within 60 days of an input but not for distant ones.
It spreads its weight over the clear dates.
```

### 2. The aphorism (6_results.tex:159). Cost 0
**Why:** "X, not Y" closers are the most recognisable generated construction left. The replacement says what the caveat means. It keeps the round-7 S8 caveat in substance.

Before:
```latex
Because the network was trained with all three, the probes show reliance, not necessity.
```
After:
```latex
A network trained without one of these components might compensate for it.
```

### 3. Dangling modifier (6_results.tex:133). Cost 0
**Why:** this is a grammatical error, since the targets are not "split further". Round 7's #16 introduced it.

Before:
```latex
Split further by pixel set (\cref{tab:diffs}), far targets favour the temporal network on both observed and never-observed pixels.
```
After:
```latex
Far targets favour the temporal network on both observed and never-observed pixels (\cref{tab:diffs}).
```

### 4. "About half of it needs no dates" (6_results.tex:125–127). Cost 0
**Why:**
- The first sentence is cryptic: the reader has to work out that "it" is the 3 dB margin and that "needs no dates" means the composite network.
- The third sentence ends on a "which" with no clear antecedent.

**Meaning:** "Possible causes are…" puts the adjacent-date sampler on the same footing as capacity and loss. The current text states the sampler as a fact and adds that the others "may also contribute". This is a slight softening of the sampler explanation. Keep the original third sentence if you want to keep that emphasis.

Before:
```latex
About half of it needs no dates.
The composite network already leads UnCRtainTS there, on all 8 ROIs with enough far targets.
UnCRtainTS was trained only on adjacent dates (\cref{sec:protocol}), and model capacity and the loss may also contribute, which only a retrained UnCRtainTS could separate.
```
After:
```latex
The composite network, which sees no individual dates, already has about half of this margin and leads UnCRtainTS on all 8 ROIs with enough far targets.
Possible causes are the adjacent-date training of UnCRtainTS (\cref{sec:protocol}), model capacity and the loss, which only a retrained UnCRtainTS could separate.
```

### 5. Bridge: ", so" and the rebuttal sentence (4_method.tex:26 and 30–31). Cost 0
**Why:**
- "We keep the bridge because our networks were trained with it" is an apology answering a question nobody has asked yet. The replacement conveys the same fact ("trained on this bridge") without the defensive tone. Limitations (7_conclusion.tex:17) already says that direct regression is untested.
- "Train the task" is not idiomatic; use "pose".

Before (line 26, end of sentence):
```latex
follows by algebra for every $t<1$, so only draws near $t{=}1$ train the task solved at test time.
```
After:
```latex
follows by algebra for every $t<1$.
Only draws near $t{=}1$ pose the task solved at test time.
```
Before (lines 30–31):
```latex
One, three and ten steps give 29.07, 29.10 and 28.83\dB (seed 42), so the network acts as a one-pass regressor.
We keep the bridge because our networks were trained with it.
```
After:
```latex
One, three and ten steps give 29.07, 29.10 and 28.83\dB (seed 42): at test time, the network trained on this bridge acts as a one-pass regressor.
```

### 6. Ablation: "not significant" stack and the "but … still …, so" chain (6_results.tex:145–146 and 152). Cost −1 (d1)
**Why:** Sec. 6.3 reports non-significance four times in nine sentences, and its last sentence chains three clauses.

**Meaning:** the −0.08 dB value and the direction of stacking (+0.84 dB) leave the prose. Both are in Tab. 5 with their intervals.

Before (145–146):
```latex
Adding the composite's cloud mask as an input changes PSNR by $-0.08$\dB (not significant).
Stacking all dates as extra input channels raises PSNR, though not significantly, and lowers SSIM.
```
After:
```latex
Neither adding the composite's cloud mask as an input nor stacking all dates as extra channels changes PSNR significantly, and stacking lowers SSIM.
```
Before (152):
```latex
Removing the target day of year from $e$ changes PSNR by $-0.29$\dB (not significant), but the date encoder still sees it through $\phi$, so this row tests the $e$ pathway alone.
```
After:
```latex
Removing the target day of year from $e$, which leaves it in the date encoder through $\phi$, changes PSNR by $-0.29$\dB (not significant).
```

### 7. Attention: the "so" that does not follow (6_results.tex:162–163). Cost 0
**Why:**
- "…lowers PSNR by only 0.14 dB (p=0.005, …), mostly on near targets, so the attention spreads its weight over the clear dates" draws the conclusion from the wrong evidence. The spreading is shown by the 43% and 44% weights, not by the PSNR change.
- "Close to the 43% of equal weights" is hard to parse.

The replacement states the claim first, then the evidence.

Before:
```latex
Where two or more dates are clear, the nearest and the least cloudy date receive 43\% and 44\% of the date weight, close to the 43\% of equal weights.
Replacing the learned date weights by weights proportional to $\rho^k_\ell(p)$, with the null weight kept, lowers PSNR by only 0.14\dB ($p{=}0.005$, 10 of 13 ROIs), mostly on near targets, so the attention spreads its weight over the clear dates.
```
After:
```latex
The attention spreads its weight over the clear dates: where two or more are clear, the nearest and the least cloudy date receive 43\% and 44\% of the date weight, close to equal weighting (43\%).
Replacing the learned date weights by weights proportional to $\rho^k_\ell(p)$, with the null weight kept, lowers PSNR by only 0.14\dB ($p{=}0.005$, 10 of 13 ROIs), mostly on near targets.
```

### 8. Observed pixels: ambiguity, announcement plus list, and the qualifier at the end (6_results.tex:135–140). Cost 0
**Why:**
- **"Overall, the baseline is still ahead"** can be read as "all things considered". It means "in overall PSNR". `numbers.json` (`nearest_vs_full.rois_nearest_ahead = 4`) confirms this.
- "Three of our design choices probably contribute." followed by the list is signposting.
- The paragraph ends on "though not significantly". The replacement gives the p from Tab. 3, in the same form as the fully-observed sentence two lines above.

Before:
```latex
score 2.9\dB ($p{=}0.15$) and 1.7\dB higher than the temporal network.
Overall, the baseline is still ahead on 4 of 13 ROIs.
Three of our design choices probably contribute.
Nearly clear inputs are rare
```
After:
```latex
score 2.9\dB ($p{=}0.15$) and 1.7\dB higher than the temporal network.
In overall PSNR, this baseline is ahead on 4 of 13 ROIs.
Three design choices probably contribute: nearly clear inputs are rare
```
And at line 138, `by only $1-\beta{=}0.2$` → `by $1-\beta{=}0.2$`. At line 140:
```latex
the temporal network leads instead, though not significantly.
```
→
```latex
the temporal network leads instead ($p{=}0.13$).
```

### 9. Seeds and checkpoints, reordered (5_setup.tex:38–43). Cost −2
**Why:**
- The paragraph says "using epoch 100 for seed 1" in sentence 1 and explains it in sentence 5, with "We therefore report the last epoch" repeating it.
- "Validation rewards copying" is compressed past clarity.
- "Both networks use β=0.8" repeats Sec. 4.5.

The replacement gives the rule, then the reason, then the disclosure. It keeps "a rule we adopted after seeing … on test", which must stay.

**Meaning:** "the validation ROIs favour near targets" is how Sec. 6.3 (line 150) already describes the same issue. Check that this is what "rewards copying" meant: Sec. 3 (ii) says 69% vs 24% of composite pixels within 30 days.

Before:
```latex
Both networks are trained with seeds 42 and 1, and we report their mean, using epoch 100 for seed 1.
For seed 42, only the best-validation checkpoints of the temporal and composite networks are available (epochs 60 and 94), and we report those.
Validation PSNR is a poor model-selection criterion here, because validation rewards copying (\cref{sec:protocol}).
For seed 1, validation PSNR peaked at epoch 10 (temporal network) and 44 (composite network), which score 27.94 and 27.72\dB on test.
We therefore report the last epoch, a rule we adopted after observing this on the test set.
Both networks use $\beta{=}0.8$, and with $\beta{=}0.5$ (seed 42) the temporal network still gains 1.71\dB\ci{1.01}{2.39} over the composite network.
```
After:
```latex
Both networks are trained with seeds 42 and 1, and we report their mean.
For seed 42, only the best-validation checkpoints are available (temporal network: epoch 60, composite: 94).
For seed 1, we report epoch 100, a rule we adopted after seeing that the best-validation checkpoints (temporal: epoch 10, composite: 44) score 27.94 and 27.72\dB on test.
Validation PSNR is a poor selection criterion here, because the validation ROIs favour near targets (\cref{sec:protocol}).
With $\beta{=}0.5$ (seed 42), the temporal network still gains 1.71\dB\ci{1.01}{2.39} over the composite network.
```

### 10. Baselines: the pre-emptive caveat and the run-on (5_setup.tex:15–16). Cost 0
**Why:**
- "Only retraining could remove their other differences" comes before the differences it refers to.
- The next sentence tacks an unrelated clause onto the list (", and Tab. 2 lists …").

Moving the caveat after the list makes it a conclusion rather than a defence.

Before:
```latex
Only retraining could remove their other differences from our networks.
They were trained on the acquisitions adjacent to the target (\cref{sec:protocol}), use no perceptual loss and have 100 to 225 times fewer parameters, and \cref{tab:main} lists which models use cloud masks and the target date.
```
After:
```latex
They were trained on the acquisitions adjacent to the target (\cref{sec:protocol}), use no perceptual loss and have 100 to 225 times fewer parameters.
Only retraining could remove these differences.
\Cref{tab:main} lists which models use cloud masks and the target date.
```

### 11. Comparison with released models: ledger rhythm (6_results.tex:52–54). Cost −1
**Why:**
- The paragraph has seven sentences, each of the form "metric + ROI count".
- Line 53 chains "…on only 4, so its higher mean SSIM also comes from …".

The replacement groups the explanation by cause and drops one ", so".

Before:
```latex
The temporal network is ahead on 6 of 13 ROIs, the median ROI difference is $-0.16$\dB, and without Europe 1970/20 (\cref{sec:when}) the mean difference falls to $-0.15$\dB.
The spectral angle of the temporal network is lower on 9 ROIs and its SSIM higher on only 4, so its higher mean SSIM also comes from Europe 1970/20.
Its LPIPS is lower on \lpRoisUnc{} ROIs, as expected from the LPIPS term in our loss.
```
After:
```latex
The temporal network is ahead on 6 of 13 ROIs with a median ROI difference of $-0.16$\dB, and without Europe 1970/20 (\cref{sec:when}) the mean difference falls to $-0.15$\dB.
Its higher mean SSIM also comes from that ROI, since its SSIM is higher on only 4 ROIs.
Its LPIPS is lower on \lpRoisUnc{} ROIs, as expected from the LPIPS term in our loss, and its spectral angle on 9.
```

### 12. Snow, property (iii), reordered (3_protocol.tex:56–60). Cost 0
**Why:**
- The current order is: definition, visual audit, targets plus the Tianjin audit, the Balkan ROI, implication, masked count. The implication ("a model that reproduces the snow … is penalised") is buried in sentence 5.
- "16 of 17 sampled" does not say what was sampled.
- The Tianjin ROI is never named, so it cannot be found in Tab. 4.

The replacement goes: count, then implication, then where, then audits. It names the ROI as E. Asia 1868/119, following the round-7 meta-review (39.3°N, 117.2°E).

**Meaning:** "penalised on nearly all of them" is the precise form: 23 of the 448 have snowy targets.

Before:
```latex
Of 36 such inputs drawn at random, 26 show snow on land, 6 ice on water, 3 surf or cloud, and 1 is unclear.
Only 46 targets have more than 5\% snow, 23 of them among the 448, and 32 of the 46 lie in one ROI near Tianjin, where 16 of 17 sampled show frozen ponds.
Two thirds of the 448 come from a single Balkan ROI, Europe 1970/20, where 94\% of patches are affected.
On these patches, a model that reproduces the snow in its inputs is penalised.
Because s2cloudless also flags many snow pixels as cloud, the count rises to 1{,}389 patches if masked pixels are included.
```
After:
```latex
Only 46 targets have more than 5\% snow, 23 of them among the 448, so a model that reproduces the snow in its inputs is penalised on nearly all of them.
Two thirds of the 448 come from a single Balkan ROI, Europe 1970/20, where 94\% of patches are affected.
Of 36 flagged inputs drawn at random, 26 show snow on land, 6 ice on water, 3 surf or cloud, and 1 is unclear.
Of the 46 snowy targets, 32 lie in E.\,Asia 1868/119 near Tianjin, where 16 of 17 sampled show frozen ponds.
Including masked pixels gives 1{,}389 patches, as s2cloudless also flags much snow as cloud.
```

### 13. Snow mechanism chain (6_results.tex:117). Cost 0
**Why:** the sentence has the shape "Because …, … either, so … probably". "Either" has no clear partner. The replacement puts the claim first.

Before:
```latex
Because s2cloudless flags much snow as cloud, snowy dates rarely qualify as training targets either, so our networks have probably learned to remove snow.
```
After:
```latex
Our networks have probably learned to remove snow, since snowy dates, which s2cloudless often flags as cloud, rarely qualify as training targets.
```

### 14. Introduction: mixed-tense triplet and "which … which" (1_intro.tex:30 and 25). Cost 0
**Why:**
- At line 30, "can also give …, picks …, and often pairs …" mixes a modal verb with plain present tense in one triplet.
- At line 25, "which discards which date" repeats "which".

Line 30, `the sampler can also give the model its own target as an input, picks different targets` → `the sampler sometimes gives the model its own target as an input, picks different targets`.

Line 25:
```latex
They can take several dates merged into one cloud-aware composite, which discards which date each pixel came from and how far that date lies from the target.
```
→
```latex
They can take several dates merged into one cloud-aware composite, losing the date each pixel came from and its distance from the target.
```

### 15. Discussion: unrelated limitations joined, "On them", and the "so …, although" chain (7_conclusion.tex:4–6, 15). Cost 0
- **Lines 4–5.** `are better copied from that input.` / `On them, the temporal network scores lower` → `are better copied from that input: on such pixels, the temporal network scores lower`.
- **Line 6.** This joins two unrelated limitations, with three markers ("no", "unlike", "whether or not"):
  ```latex
  The network also gives no confidence measure, unlike UnCRtainTS, and removes snow whether or not the target date was snowy, which rules it out for snow monitoring.
  ```
  →
  ```latex
  Unlike UnCRtainTS, the network gives no confidence measure.
  It also removes snow even when the target date is snowy, which rules it out for snow monitoring.
  ```
- **Line 15.** `from January--February data, although an operational system` → `from January--February data.` + new sentence `An operational system …`.
- **Line 17.** `and $T{=}3$, and still lacks inference times` → `and $T{=}3$, and lacks inference times`.

### 16. Smaller edits, all cost 0 except t1 (−1)

| id | file:line | Current | Replacement | Why |
|---|---|---|---|---|
| n1 | 3_protocol.tex:39–40 | `…six properties (\cref{tab:audit}).` / `The first three change what is measured, and the last three hinder reproduction.` | `…six properties (\cref{tab:audit}): three change what is measured and three hinder reproduction.` | Signposting pair; it also re-breaks the visibly squeezed line 142. |
| p1 | 3_protocol.tex:68 | `from 28.96 to 29.46\dB, so its lead over UnCRtainTS rises from` | `from 28.96 to 29.46\dB, raising its lead over UnCRtainTS from` | ", so" |
| r1 | 3_protocol.tex:33–34 | `…in 76 (2\%).` / `Excluding them changes` | `…in 76 (2\%); excluding these 76 changes` | "Them" can mean the 10% or the 76. `numbers.json` `target_cloudy.n = 76` confirms the 76. |
| s1 | 3_protocol.tex:76 | `while the paper reports 27.84\dB` | `while its paper reports 27.84\dB` | "The paper" reads as this paper. |
| fn1 | 3_protocol.tex:65 (footnote) | `…fixes the rule. We froze the targets of our first runs, which are the earliest tied date on 73\% of patches.` | `…makes the choice deterministic. Our frozen targets, taken from our first runs, are the earliest tied date on 73\% of patches.` | "Fixes the rule" is ambiguous (repairs or fixes in place?). The "which" clause can attach to "runs". |
| o1 | 4_method.tex:92–93 | `…to zero, so the temporal branch is initially inactive.` / `The temporal network is trained from scratch.` | `…to zero, so that the temporal branch starts inactive, and train the whole network from scratch.` | The stray one-line rebuttal is folded in. The zero-initialisation is a purpose, so "so that". |
| y10 | 4_method.tex:90 | `lets a pixel ignore all dates, for example when every date is cloudy there, and fall back…` | `lets a pixel ignore the dates, for example where all are cloudy, and fall back…` | Two quantifiers become one. |
| t1 | 5_setup.tex:26 | `and a 95\% interval, written as $\Delta$\ci{…}, that holds the shifts of the difference this test does not reject~\cite{…}.` | `and the 95\% interval $\Delta$\ci{…} obtained by inverting this test~\cite{…}.` | "Inverting the test" is the standard phrase. If you want the gloss for non-statisticians, write `…obtained by inverting this test, that is, the shifts it does not reject~\cite{…}` (cost 0). |
| u1 | 7_conclusion.tex:24 | `is better on distant targets` | `is better on far targets` | Same term as Tab. 3 and Sec. 6.2 (see Sec. 4, terminology). |
| h6 | 6_results.tex:43 | `\paragraph{Temporal fusion.}` | `\paragraph{Effect of the dates.}` | Duplicates the Sec. 4.4 heading for different content. |
| v1 | 6_results.tex:142 | `\subsection{Ablation}` | `\subsection{Ablation and probes}` | Half the subsection is probes and attention statistics. The intro bullet says "ablation and test-time probes". |
| w1 | 6_results.tex:66 (Fig. 4 caption) | `…temporal gap} (two-seed means) from the target to the nearest input, with the number of patches per bin.` | `…temporal gap} from the target to the nearest input (two-seed means; $n$: patches per bin).` | The parenthesis split the noun phrase. |

### Optional

- **opt1, the second contribution bullet states a finding (1_intro.tex:41). Cost +1; in the package, net −5.**
  - The introduction never says what the comparison found. Bullet 2 is an activity ("We compare …").
  - UnCRtainTS and CoDEx each have a "We show" bullet.
  - Table 2 stays on page 5.
  ```latex
  \item On identical samples, we compare our networks with the released UnCRtainTS and U-TAE by temporal gap, never-observed area and snow, and show that the overall score averages away opposite differences (\cref{sec:results}).
  ```
- **z1, delete 6_results.tex:41. Cost −2, but in the package Table 5 moves to page 6.**
  - "On observed pixels, the nearest-clear-pixel baseline and the least cloudy input score the same 27.12 dB." This is a number without a point.
  - Either delete it, or say what it shows: that choosing the nearest clear date instead of the least cloudy one does not help on observed pixels.

---

## 4. Format and template issues

| # | Item | Where | Action |
|---|---|---|---|
| F1 | **Table captions are below all five tables.** The CVPR 2027 kit says "Table captions should be above tables, while figure captions should be below figures" (`author-kit/sec/2_formatting.tex:54`). UnCRtainTS (EV23) and CoDEx (EV25) follow it. | Tabs. 1–5 | Move each `\caption{…}\label{…}` above `\begin{tabular}`. **Measured cost 0, floats unchanged** (group x1 in `rw8.py`). |
| F2 | **"95% int."** in the Tab. 3 and Tab. 5 headers. "Int." is not a standard abbreviation. | 6_results.tex:9, :98 | A test-inversion interval is a confidence interval. Use "95% CI" in the headers (narrower), and "95% confidence interval" once in Sec. 5. Check with the statistics reviewer if "CI" was avoided on purpose. |
| F3 | **Terminology drift: the same thing named several ways.** | | Pick one term per item; see the list below. |
| F4 | **Notation clashes.** $x^k$ (input date $k$) and $x_1$ (composite) are different objects one sub/superscript apart, so $x^1$ and $x_1$ are both used. "N" and "T" label NAFBlock and the attention block in Fig. 2, but $N$ = steps and $T$ = dates in the text. $p$ is a pixel in Eq. (2) and a p-value throughout. | Sec. 4, Fig. 2 | Lowest-cost fix for the figure: label the attention block "A" and add "(not $N$ or $T$ of the text)"; or leave it. For $x^k$/$x_1$, consider $x^{(k)}$ for dates. Author's call. |
| F5 | **Tab. 3 header** splits "comp. −" / "UnCRt." over two rows. **Tab. 4** has percentage columns ("far", "never", "snow") with no % in the header. **Tab. 5** is set at `\tabcolsep` 1.2 pt, so "PSNR↑ SSIM↑" runs together at print size (checked at 200 dpi). | Tabs. 3–5 | Minor. For Tab. 4, "far (%)" etc. would widen the table; the caption defines them, which is acceptable. |
| F6 | **Duplicate heading** "Temporal fusion" (Sec. 4.4 and a Sec. 6.1 paragraph). **Scope of the Sec. 6.3 heading.** | | h6, v1 (Sec. 3.16). |
| F7 | **Fig. 2.** (a) The "bridge state $x_t=(1-\alpha_t)x_0+\alpha_t x_1$" box shows $x_0$ as an input, which the network does not have at test time. (b) The "$t$ + target day of year" box has no arrow. (c) The orange arrows for SAR reuse the colour that Fig. 1 uses for targets and Fig. 4 for UnCRtainTS. | 1_intro.tex:16–21 | Round-7 items, still open. (a) is the one a reviewer may query. Label it "bridge state $x_t$ (training)". |
| F8 | **Footnote.** The kit asks authors to avoid footnotes. | 3_protocol.tex:65 | Keep it (folding it in costs about 1 line), but reword (fn1). |
| F9 | **TODO notes print in the repository build.** `preamble.tex:32` still has `% \renewcommand{\TODO}[1]{}`, and there are three `\TODO` calls (5_setup.tex:44, 6_results.tex:165, 7_conclusion.tex:18). | | This blocks submission if forgotten (README checklist). |
| F10 | **Dead `\author` and `\paperID`.** `\author{Anonymous EarthVision submission\\ Paper ID \paperID}` is ignored in review mode; the kit prints "Anonymous CVPR submission" and "CVPR 2027 Submission". The 2027 kit removed the paper-ID slot. | main.tex:24, 41–42 | Harmless now. Replace at camera-ready. Check whether the EarthVision call wants "EarthVision" in `\confName`. |
| F11 | **Uneven justification.** Lines 033, 097, 142, 149, 162, 219, 369, 371, 375, 418 and 462 are squeezed until `pdftotext` drops the spaces. At 220 dpi, 371 ("overall PSNR. The composite $x_1$ is worst…") sits visibly tight next to the loose line 373. tectonic (XeTeX) applies microtype protrusion but not font expansion. | | Rewrites n1 and d1 re-break 142 and 462. A pdfLaTeX build would even the spacing but re-flow the text, so re-check the fit if you switch engines. Low priority. |
| F12 | **Mixed `\Cref` forms in one sentence**: "Table 2 compares the methods, and Tab. 3 gives …". | 6_results.tex:38 | Cleveref is right, but a reader sees two forms of the same word in one line. Reorder: "The methods are compared in \cref{tab:main}, and the paired differences in \cref{tab:diffs}." (round-7 item, still open). |
| F13 | **Table 5 caption** says which checkpoints rows 1 and 4 use, but not rows 2, 3 and 5. Sec. 6.3 implies row 5 is epoch 100. | 6_results.tex:106 | Add "others: epoch 100" if that is true. I cannot check it. |
| F14 | **Abstract length.** 224 words against 125–183 in the EarthVision references. CVPR sets no limit. | | Optional trim (Sec. 3.1). |

**Checked and fine:**
- **Headings:** sentence case throughout, as the kit asks; run-in `\paragraph` heads end with a period.
- **Captions:** a bold lead phrase on every caption.
- **Tables:** booktabs with no vertical rules; thousands separators; signed differences; intervals in `\scriptsize`; Tab. 2's bold row is qualified by "significance in Tab. 3".
- **Units:** `\dB` with a thin space, "10 m", "60 d" in tables and "60 days" in text, degrees.
- **Spelling:** British throughout (normalised, initialise, colour, favour, analyse), with no mixed -ize forms.
- **Citations:** sorted numeric citations with `~\cite`. No "et al." in the text, so `\etal` is not needed.
- **Equations:** Eq. (2) is centred as a gathered block, and Eqs. (2) and (3) are punctuated.
- **Bibliography:** venue names are consistent; the [41] URL now sets cleanly.
- **Hyphenation:** model names no longer break ("UnCR-tainTS" is gone).
- **Figures:** text is legible at print size. Figure 3 overlays are about 6 pt; Fig. 4 has distinct markers.
- **Page count:** 8 pages plus references.

**Terminology drift (F3), with the term I would use first:**
- **far target** / "distant" (0_abstract.tex:8, 7_conclusion.tex:24) / "more than 60 days from every input" (four times) / ">60 d". Define "far (>60 d)" and "near" once in Sec. 3 (ii) and use them in Secs. 6–8. The abstract can keep the long form.
- **near target** / "within 60 days of an input" / "where a clear input is close in time" (7_conclusion.tex:24) / "nearly simultaneous" (three times).
- **frozen test dates** / "frozen samples" (0_abstract.tex:9) / "frozen dates" (Tab. 1, 3_protocol.tex:80).
- **original sampling** (Tab. 2, Sec. 6.1) / "standard (test) sampling" (Sec. 3 heading, Tab. 1, Sec. 8) / "default settings" / "the released loader's defaults". Two of these are fine: "standard sampling" for the benchmark procedure and "original sampling" for the evaluation column. Use them consistently.
- **composite network** / "the original composite-only network" (abstract). Rewrite 1 keeps "composite-only network" because the abstract never names the composite network. Acceptable.
- **clear-fraction bias** (6_results.tex:157) / "cloud-aware bias" (2_related.tex:18) / "biased by each date's local clear fraction" (1_intro.tex:36).
- **temporal branch** / "per-date encoder" (abstract) / "date encoder" (Sec. 4.4) / "temporal fusion". The abstract's "per-date encoder and cloud-aware temporal attention" is a fair gloss of "temporal branch", so this one is acceptable.
- **never observed** / "cloudy in every input" (5_setup.tex:22, Fig. 2) / "cloudy in all inputs" (Tab. 2 and Tab. 4 captions) / "pixels that no input observes" (6_results.tex:161) / "cloudy on all dates" (4_method.tex:15). The defining sentence in Sec. 5 is fine. Elsewhere, prefer "never-observed".
- **released models / weights** against "the strongest baseline, UnCRtainTS" (abstract). Fine.

---

## 5. Section-by-section notes

- **Abstract.**
  - It reads as a findings list (Sec. 1).
  - It lacks one sentence of implication. "We recommend …" is only in the conclusion.
  - "The released loader" does not say whose loader (UnCRtainTS's). Keep "released loader" if space is tight; the reader learns it in Sec. 3.
- **Introduction.**
  - Strong first paragraph; "Two other sources can fill these gaps." is a good short sentence.
  - "For the first question … For the second question …" is acceptable signposting.
  - The audit findings now appear in four places: the abstract, the intro, Table 1 with Sec. 3, and the conclusion, each worded differently. That is acceptable.
  - **The introduction never states the comparison result** (opt1).
- **Related work.**
  - It is thin (three paragraphs) but adequate for a workshop.
  - "AllClear is larger … but we audit the latter because …" (2_related.tex:13) is a defensive aside. It is fine to keep, but it would sit better as the first sentence of Sec. 3.
  - "U-TILISE maps a cloudy sequence to a clear one." is a one-line catalogue entry; acceptable.
- **Sec. 3.**
  - This is the best-written section.
  - The Data paragraph ends on a pre-emptive robustness check (r1 clarifies it).
  - (iii) is number soup and needs reordering (rewrite 12).
  - The (iv) footnote is unclear (fn1).
  - Lines 142, 149 and 162 are visibly squeezed.
- **Sec. 4.**
  - The bridge paragraph has two rebuttal sentences (rewrite 5).
  - "The temporal network is trained from scratch." stands alone (o1).
  - Notation clash (F4).
  - Line 107's "(the reverse of the evaluation order)" is an honest aside and should stay.
- **Sec. 5.**
  - The checkpoint paragraph is out of order (rewrite 9).
  - The Baselines caveat comes first (rewrite 10).
  - The Metrics sentence at 5_setup.tex:20 stacks two parentheses around citations ("SSIM [31] (scikit-image, …)" and "(SAM, in degrees) [16]"). Acceptable, but put the citation right after the name each time.
- **Sec. 6.1.**
  - The opening paragraph is about trivial baselines and ends on a trivia sentence (z1). The headline (best mean in every column, not significant in PSNR) comes only in the third paragraph.
  - Duplicate heading (h6).
  - The comparison paragraph has a ledger rhythm (rewrite 11).
- **Sec. 6.2.**
  - b1, c1, c2 and l1 (rewrites 4, 3, 8 and 13).
  - "The gap is also confounded with geography." is a good, plain sentence.
- **Sec. 6.3.**
  - It is the most machine-sounding stretch: three "not significant", "though not significantly", "neither … significant", the aphorism and the non sequitur (rewrites 2, 6 and 7).
  - "The last row of Tab. 5" used as an attention model at epoch 100 will puzzle readers. Consider "the epoch-100 model of Tab. 5's last row".
- **Sec. 7.**
  - The Limitations paragraph is nine sentences of caveats. It is long, but each item is specific.
  - Rewrite 15 splits the two unrelated items in the opening paragraph.
- **Sec. 8.**
  - It does its job: findings and a recommendation. Fix "distant" (u1).

---

## 6. Comparison with round 7

Sources: `round7_style_format.md` and `meta_review_round7.md`, read after the sections above were written.

### Fixed since round 7
- **Concession density.** It went from 21.6% to 14.1% of sentences, negation from 23.1% to 18.8%, quantifiers from 27.4% to 20.7%, and two or more markers from 14.4% to 9.4%. ", but" is down to 3 instances, from a rate of 2.0 per 1,000 words.
- **The aphorism.** "Sharper is not necessarily better…" is deleted (r7 #5). "Separating these regimes changes what a comparison shows" is gone (r7 #4).
- **Applied in substance:** the intro first and second paragraphs (#2, #3), the conclusion (#4), the probes (#6), the bridge's first mention (#8), the leave-one-ROI-out merge (#10), the loss motivation (#12), the comparatives (#14, except three uses of "against"), the limitations (#15), captions (#18) and related work line 18 (#19).
- **Zero-cost list:**
  - the model-name hyphenation;
  - the Queensland ROI name;
  - "flags pixels in";
  - "cloud gaps";
  - "a code comment";
  - "ignore all dates";
  - zero-initialised;
  - the LPIPS channel order explained;
  - "never-observed area";
  - "This baseline takes";
  - the sign-flip wording;
  - "5 show";
  - CTGAN cited directly;
  - the Fig. 3 caption;
  - the Mojave latitude;
  - W → Γ;
  - Eq. (2) gathered;
  - the Marmara ROIs named;
  - the Tab. 5 Δ units;
  - the Tab. 2 bold qualifier.
- **Layout.** No overfull boxes; Table 2 is on page 5.

### Still open from round 7
- **Rebuttal asides (r7 Verdict item 2).** These remain:
  - "We keep the bridge because …" (#11 applied partly; now rewrite 5);
  - "Excluding them changes … at most 0.03 dB" (kept; r1 only clarifies it);
  - the β check (now in the seeds paragraph; rewrite 9);
  - "We run them on CPU, where …" (acceptable).
- **The quantifier pile at 6_results.tex:45** ("on all 13 ROIs, on 78% of patches and in every subset"): r7 #9 was applied partly. This is minor now that the adjusted quantifier share is within the venue range.
- **"against"** at Tab. 1 row (iii), 3_protocol.tex:52 and 6_results.tex:161 (r7 #14 zero-cost item).
- **Mixed `\Cref` forms** at 6_results.tex:38 (F12).
- **The Tab. 3 header split, Tab. 4 % units and Tab. 5 spacing** (F5). The author decided on Tab. 5.
- **Fig. 1 orange reuse; Fig. 2 bridge-state box and the arrowless conditioning box** (F7).
- **TODO notes and the dead `\paperID`** (F9, F10).
- **Rhythm.** The CV is 0.52 against at least 0.57, and there are slightly too few short sentences. This is unchanged from round 7 (0.53).

### New in round 8
- **", so" consequence clauses: 3.5 per 1,000 words against 0.0–0.2 in all six references.** Most came from round-7 rewrites that turned "claim, but caveat" into "claim, so implication" (for example r7 #2's opener, #7's "so this row tests the e pathway alone", and #20). Colons are correspondingly scarce (2.4 against at least 4.9). This is now the most distinctive cadence tell.
- **Defects introduced by the round-7 rewrites themselves:**
  - the dangling modifier "Split further by pixel set, far targets …" (r7 #16);
  - the cryptic "About half of it needs no dates." (r7 #17);
  - "Only retraining could remove …" placed before the list (r7 #17);
  - "because validation rewards copying" (compressed from r7 #17);
  - the "Because …, … either, so … probably" chain (r7 #20);
  - the "but … still …, so …" chain at 6_results.tex:152 (r7 #7).
- **The aphorism "reliance, not necessity"** (round-7 S8 wording). Round 7's style report had marked a near relative as optional; the meta-review adopted it.
- **The abstract's ordering** (ablation before comparison), "composite-only network", "frozen samples", and the free-standing "One snowy region drives …" sentence.
- **Paragraph endings.** Four of the last five Results paragraphs end on a qualifier.
- **Table captions below tables** (F1). This is a kit violation that round 7 did not raise; the fix costs zero.
- **Smaller items:**
  - the duplicate "Temporal fusion" heading;
  - the scope of the Sec. 6.3 heading;
  - the unclear (iv) footnote;
  - the "so" in the attention paragraph that does not follow;
  - the ambiguous "Overall, … still ahead";
  - the ambiguous "Excluding them";
  - the unnamed Tianjin ROI;
  - the $x^k$/$x_1$ notation clash;
  - the terminology drift list (F3);
  - squeezed lines (F11);
  - the unstated checkpoints for Tab. 5 rows 2, 3 and 5.
- **Measurement.** The quantifier excess is content: excluding per-date, per-pixel and "all 13 ROIs" uses, it is 6.1%, inside the 2.6–12.0% range. This confirms the round-7 meta-review's reading. The negation excess (14.1% adjusted, against at most 13.7%) is now mostly descriptive of absences that the paper is about.

---

## 7. Files

- **Float-free statistics inputs:**
  - now: `/private/tmp/claude-501/s/982523937841/scratchpad/r8/style/nofloat/main.raw.txt`;
  - with the package: `/private/tmp/claude-501/s/982523937841/scratchpad/r8/style/nofloat_pkg/main.raw.txt`.
- **All rewrites as (group, file, old, new) tuples:** `/private/tmp/claude-501/s/982523937841/scratchpad/r8/style/tools/rw8.py`.
  - Package: a1, b1, c1–c3, d1, d2, e1, f1, g1, g2, h1, i1, j1, k1, l1, m1, m2, n1, o1, p1, q1, q2, r1, s1, t1, u1, v1, w1, x1, y6, y8, y10, y11, fn1, h6.
  - Optional: opt1, z1.
  - k2 is superseded; do not apply it.
- **Line-cost harness:** `/private/tmp/claude-501/s/982523937841/scratchpad/r8/style/tools/measure1.sh`.
  - Usage: `measure1.sh rw8.py <groups|all|none> <workdir>`.
  - It uses `r6/tools/apply.py`.
- **Review build with the package (References at line 538):** `/private/tmp/claude-501/s/982523937841/scratchpad/r8/style/package_review_build.pdf`.
- **New statistics scripts:**
  - `/private/tmp/claude-501/s/982523937841/scratchpad/r8/style/tools/words.py`;
  - `/private/tmp/claude-501/s/982523937841/scratchpad/r8/style/tools/adjusted.py`;
  - `/private/tmp/claude-501/s/982523937841/scratchpad/r8/style/tools/marklist.py`;
  - `/private/tmp/claude-501/s/982523937841/scratchpad/r8/style/tools/texsents.py`.
