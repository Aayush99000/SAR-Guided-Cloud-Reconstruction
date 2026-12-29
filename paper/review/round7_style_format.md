# Round 7: style and format review

Reviewer role: senior editor for CVPR workshop papers in remote sensing, native English speaker.
Question: what still reads as machine-written, and what departs from the EarthVision / CVPR format?
Scope: wording, structure, typesetting. No science and no number audit, except where a sentence is ambiguous or cannot be checked. No file under `paper/` other than this report was edited.

Inputs: review build `scratchpad/r7rev/main.pdf` (TODO notes hidden), current sources, the six reference papers in `scratchpad/refpapers/`, the CVPR 2027 author kit. I formed the view below before reading the round-6 reports. Sec. 7 gives the status of the round-6 items.

---

## 1. Verdict

**A reviewer who is not looking for AI text will read this as a careful, terse author with a statistics habit. A reviewer who is primed to look for it will find signs in the abstract and in Sec. 6.1. The risk is low to moderate, and most of it comes from one habit: almost every claim carries its own qualifier.**

The vocabulary tells are gone:
- no "leverage", "crucially", "notably", "comprehensive", "novel", "Moreover/Furthermore", "delve";
- no em-dash asides;
- no semicolon chains;
- no rhetorical questions.

The abstract, the introduction and the conclusion no longer share wording. They share no five-word sequence (round 6: 14 between abstract and conclusion). Sentence length matches the venue, and parentheses are now within the venue range.

What still reads as generated is structural. In order of how strongly a reader will notice it:

1. **Every claim brings its own concession.** Of the sentences, 21.6% carry a contrast or concession marker (", but", "although", "only", "rather than", "instead", "whereas"). The references have 6 to 12%. Negation is in 23% of sentences, against 3 to 14% (21.6% if "never observed" and "not significant" are excluded). The first paragraph of the paper shows it most: three of its four sentences have the shape "claim, but/although caveat" (1_intro.tex:4, 6, 7). The abstract's results sentences do the same: "only when … rather than" (0_abstract.tex:8), "does not differ significantly" (:9). This even-handed, self-qualifying voice is the pattern readers now associate with LLM prose.
2. **Rebuttal asides.** After six review rounds, the paper answers questions nobody has asked yet:
   - "Excluding these 76 changes our main paired differences by at most 0.03 dB" (3_protocol.tex:34);
   - "we keep the bridge only because all our networks were trained with it" (4_method.tex:32);
   - "No weights are copied from the composite network" (4_method.tex:68);
   - the β=0.5 check (5_setup.tex:63–64);
   - "Leaving out any one ROI keeps the difference between …" (6_results.tex:52);
   - "This row does not test the value of the date …" (6_results.tex:152);
   - "which scores 29.13 dB instead of 29.10 dB on GPU" (6_results.tex:156);
   - a five-item "We have not …" list (7_conclusion.tex:15).

   Each is honest. Together they read like a rebuttal letter folded into the paper.
3. **Universal quantifiers and antitheses.**
   - Quantifiers: 27% of sentences contain "every/each/all/any", against 3 to 13.5%. The worst case is 6_results.tex:45: "on all 13 ROIs and 78% of patches, in every subset … and for each seed, and … on at least 12 ROIs".
   - Antitheses: "X rather than Y" or "X, not Y" appear 11 times (list in Sec. 2.2). Two are near-verbatim repeats: 0_abstract.tex:8 and 6_results.tex:165.
4. **Aphorisms and empty summary sentences.**
   - "Sharper is not necessarily better, since a sharp but wrong pattern can mislead more than a blurred one." (6_results.tex:61)
   - "Separating these regimes changes what a comparison shows." (7_conclusion.tex:21)

   Generated text inserts general truths like these. A domain author would say what the figure shows.
5. **Number density.** It is down from 2.92 to 1.65 decimals per 100 words, which is still 4 to 10 times the references, with 8 p-values in the running text. This follows from the paper being an audit, and a reviewer will accept it. Together with items 1 to 3, it gives Sec. 6 a ledger-like rhythm.

Smaller items:
- uniform rhythm (few short sentences);
- the race vocabulary "ahead / leads / trails / beats / level", used 20 times;
- "against" as a comparison word, 6 times;
- the same three audit findings listed in the same order in the abstract, the introduction and the conclusion, now with different wording.

**The ranked rewrites in Sec. 4 address items 1 to 4.** I applied them all together in a scratch build:
- **They free 9 lines on page 8**: slack goes from 9 to 18 lines, and the page and float layout stays the same.
- Contrast/concession falls from 21.6% to 14.6% of sentences.
- Negation falls from 23.1% to 17.0% (14.6% adjusted).
- Sentences carrying two or more of these markers fall from 14.4% to 9.2%.

---

## 2. Where the remaining tells are (file:line)

### 2.1 Paired claim + concession (", but", "although", "only", "though")
- 1_intro.tex:4 "revisit each location every five days, **but** on a typical day about two thirds of the globe lies under cloud"
- 1_intro.tex:6 "penetrates cloud, **but** it measures surface structure and moisture **rather than** reflectance, and its images are speckled"
- 1_intro.tex:7 "measure reflectance directly, **although** the surface may have changed in the meantime"
- 1_intro.tex:24 "are larger and use more elaborate losses, **but** they see **only** one optical image"
- 1_intro.tex:25 "gives them a time series, **but** discards which date each pixel came from"
- 2_related.tex:13 "AllClear is larger than SEN12MS-CR-TS, **but** we audit the latter because …" (defensive)
- 3_protocol.tex:48 "The median gap … is 15 days, **but** a third of the targets lie more than 60 days away."
- 3_protocol.tex:68 "exclude them, **but** a loader … does **not**"
- 3_protocol.tex:72 "could explain this, **but** we have **not** isolated the cause"
- 3_protocol.tex:75 "We keep the benchmark's sampler for comparability, **but** exclude the target"
- 4_method.tex:76–77 "These can **only** be inferred, and the weighting keeps the network from learning **only** to copy visible pixels" ("only" twice in one sentence)
- 5_setup.tex:60 "69% … in validation **but only** 24% in test"
- 6_results.tex:51 "ahead on **only** 6 of 13 ROIs"; :53 "its SSIM higher on **only** 4"
- 6_results.tex:119 "beats both models by more than 1 dB, **although** 32 of these targets come from one ROI"
- 6_results.tex:139 "leads **instead**, **though not** significantly"; :145 "raises PSNR, **though not** significantly"
- 0_abstract.tex:6 "otherwise sees **only** a composite"; :8 "**only** when … **rather than** selecting one"

### 2.2 Antithesis ("X rather than / instead of / not Y")
- 0_abstract.tex:8
- 1_intro.tex:6
- 2_related.tex:9 "by direct iteration rather than by denoising"
- 4_method.tex:32 "a single-pass regressor of $x_0$, not a posterior sampler"
- 6_results.tex:41
- 6_results.tex:137
- 6_results.tex:139
- 6_results.tex:165 (same words as the abstract)
- 7_conclusion.tex:4
- 7_conclusion.tex:14 "relies on SAR, not that SAR is needed". Round 6 praised this one. The sentence is precise on its own. It is optional to change, and only because of the 10 others.
- 7_conclusion.tex:24

### 2.3 Parallel triplets (in summary sentences, repeated)
- 1_intro.tex:30 "can also give the model its own target …, picks different targets …, and often pairs snowy inputs …" followed straight away by 1_intro.tex:31 "evaluate on frozen test dates …, re-run every baseline …, and report results …"
- 7_conclusion.tex:20 "can give a model its own target as input, depends on the processor, and averages short-range gap filling, seasonal prediction and snow removal": a triplet nested inside a triplet. It is the third time the same findings are listed (after 0_abstract.tex:4–5 and 1_intro.tex:29–30).
- 7_conclusion.tex:24 "exclude …, report …, and resample …". This is the same list as 1_intro.tex:31 and 3_protocol.tex:75–76.
- 2_related.tex:18 "attends at every pixel at three scales, is biased by each date's local clear fraction, and can attend to a null token". This repeats 1_intro.tex:35–36: five shared five-word sequences.
- 4_method.tex:45, 6_results.tex:127 ("Model capacity, training pairs drawn at any gap and the loss are all possible causes").

Raw triplet frequency (12% of sentences) is not above the references (6 to 22%). The problem is where the triplets sit (summary sentences) and that they repeat.

### 2.4 Hedging and rebuttal tone
- Rebuttal asides: see Verdict item 2.
- Hedges:
  - 6_results.tex:118 "probably learned this";
  - 6_results.tex:136 "Three of our design choices probably contribute";
  - 6_results.tex:54 "as expected from the LPIPS term in our loss" (deflates the paper's own result; keep it, it is fair);
  - 5_setup.tex:37 "in ways that only retraining could remove".
- Hedge frequency itself (1.8 per 1,000 words) is within the venue range (0.8 to 2.0). The tone comes from concession and negation, not from "may/might".

### 2.5 Stock phrases
None of the usual LLM vocabulary appears. What remains are stock constructions:
- "X such as Y", 4 times in the introduction: 1_intro.tex:4, 5, 23, 24.
- "For the first question … For the second question" (1_intro.tex:28, 34). Acceptable.
- "This paper asks what …" (1_intro.tex:26). Acceptable.
- Table as agent: "Table 2 compares all methods, and Tab. 3 gives …" (6_results.tex:38). Acceptable.

### 2.6 Repeated summaries
- The same audit findings, in the same order, appear at 0_abstract.tex:4–5, 1_intro.tex:29–30, Tab. 1, 3_protocol.tex:37–72 and 7_conclusion.tex:20. Since round 6 the wording differs (0 shared 5-grams between abstract and conclusion), but the conclusion is still a recap in four of its five sentences.
- "every test region / every test ROI / all 13 ROIs": 0_abstract.tex:7, 6_results.tex:45, 7_conclusion.tex:22.
- "37.4 dB" for UnCRtainTS on target-as-input patches: 3_protocol.tex:43 and 6_results.tex:57.
- "resample whole ROIs": 1_intro.tex:32, 2_related.tex:25, 5_setup.tex:46.

### 2.7 Number density in prose against tables
Decimals per 100 words, by section (source, floats removed):

| Section | Value |
|---|---|
| Abstract | 0.49 |
| Introduction | 0 |
| Related work | 0 |
| Sec. 3, Protocol | 2.38 |
| Sec. 4, Method | 1.00 |
| Sec. 5, Setup | 1.85 |
| Sec. 6, Results | 2.58 (round 6: 6.84) |
| Sec. 7–8, Conclusion | 0 |

Almost no prose number now restates a table cell. The remaining density comes from findings that appear only in prose.

Densest sentences:
- 5_setup.tex:64: 5 decimals ("1.71 dB [1.12, 2.30] … (β=0.8)");
- 3_protocol.tex:71: 4;
- 6_results.tex:44: 4;
- 3_protocol.tex:68: 4;
- 4_method.tex:31: 3;
- 3_protocol.tex:63: 3.

Rewrites #10 and #13 below reduce two of these. The rest are the audit's evidence and should stay.

### 2.8 Parentheses
1.89 per 100 words, within the venue range (0.76 to 1.93). No action.

### 2.9 Names and terms used before they are defined
- **2_related.tex:9 "our bridge".** The bridge is never mentioned in the abstract or the introduction. Fig. 2 shows it, but the text introduces it at 4_method.tex:18.
- **0_abstract.tex:9 "UnCRtainTS".** The abstract never says what it is.
- **0_abstract.tex:10 "its lead on distant targets".** The previous sentence says the difference is not significant, and no lead has been stated.
- **Tab. 3 caption (6_results.tex:17) "the two Marmara ROIs".** Tab. 4 has no such names. They are Europe 2017/108 and W. Asia 1868/100 (`results/protocol/roi_location.csv`).
- **6_results.tex:129 "one in the Mojave Desert".** This is America 1158/106. Tab. 4 gives only its latitude.
- **6_results.tex:156 "the same CPU setting".** The text never says that probes run on CPU. A reader will confuse this with the CPU-dependent tie-break of property (iv).
- **3_protocol.tex:28.** The ROI "stored in the East Asia folder" in Queensland is called "Australia 1868/73" in every table, but the text never says so.
- **Terminology drift for the same pixel set:**
  - "never observed" (5_setup.tex:43, Tab. 2);
  - "unobserved area" (1_intro.tex:41, 5_setup.tex:50);
  - "pixels cloudy on every date" (4_method.tex:15, :76);
  - "cloudy in all inputs" (Tab. 2 caption);
  - "pixels that no input observes" (6_results.tex:162).
- "test region" (abstract) against "ROI" (body). Acceptable, since the abstract avoids the acronym.

### 2.10 Odd, informal or figurative word choices
- **"beats"**: 0_abstract.tex:8, 6_results.tex:119, :134.
- **Race vocabulary**: "ahead" 6, "lead(s)" 7, "trails" 2, "level" 1. Some are fine. Twenty is a lot.
- **"calls clear"**: 3_protocol.tex:52, Tab. 4 caption (6_results.tex:85). Use "labels clear".
- **"nearly level"**: 6_results.tex:120.
- **"against" as "compared with"**:
  - 3_protocol.tex:12 (Tab. 1);
  - 3_protocol.tex:68. Here it is also ambiguous: the reader cannot tell whether "against 0.4 to 0.7 dB" means "also higher by".
  - 3_protocol.tex:71;
  - 6_results.tex:57;
  - 6_results.tex:162.
- **"Crossing the gap with the pixel set"**: 6_results.tex:132. Unclear; "cross-tabulating" is meant.
- **"gives them a time series"**: 1_intro.tex:25. A composite is not a time series.
- **"filling clouds"**: 3_protocol.tex:49. Cloud gaps are filled, not clouds.
- **"Some masked cloud remains in 10% of the test targets"**: 3_protocol.tex:33. Means "the mask flags some cloud in …".
- **"which its comment describes"**: 3_protocol.tex:60. Means "a code comment".
- **"lets a pixel draw on no date"**: 4_method.tex:65.
- **"an MLP whose last layer starts at zero"**: 4_method.tex:71. Means zero-initialised.
- **"in that channel order"**: 4_method.tex:83. Unexplained. The reader cannot see why the order matters until Sec. 5 gives a different one.
- **"In the last,"**: 5_setup.tex:33.
- **"a sign-flip p-value that flips the sign"**: 5_setup.tex:48. Redundant.
- **"which rewards copying"**: 5_setup.tex:60. Unclear antecedent.
- **"the composite network, which sees none"**: 6_results.tex:126. Inaccurate: it sees all dates, merged.
- **"the networks probably learned this from the benchmark's choice of targets"**: 6_results.tex:118. Training targets come from *our* sampler (Sec. 5). The likely mechanism is that s2cloudless flags snow as cloud, so snowy dates are rarely picked as targets in training or test.
- **"because there the temporal network is worse"**: 7_conclusion.tex:4. Awkward "there".
- **Two unrelated limitations joined by ", and"**: 7_conclusion.tex:11. Round 6 item 18 asked for a split, and it was not done.
- **"hides a lead on distant targets … and weaker results"**: 7_conclusion.tex:23. A zeugma.
- **"five" next to "59"** in one sentence: 7_conclusion.tex:10.
- **Model names hyphenated across lines** in the review PDF:
  - "UnCR-tainTS" at lines 130, 434 and 507;
  - "CT-GAN" at 091;
  - "NAF-Blocks" at 237.

  A native reader will notice these; they look careless.

### 2.11 Template repetition
- Probes, 6_results.tex:157, 159, 160, 164: four sentences of the form "Replacing/Removing X lowers PSNR by/to Y".
- Related work, 2_related.tex:5, 6, 8, 12: "[Method] does A, and [Method] does B" catalogue sentences. Every paragraph opens with a citation, and there is no topic sentence.

---

## 3. Measured comparison with the venue

**Method.** I followed rounds 5 and 6 exactly:
- copied `paper/` to `scratchpad/r7/style/nofloat_r7/`;
- stripped floats with `r6/tools/strip_floats.py`;
- used camera-ready `cvpr`;
- set `\renewcommand{\TODO}[1]{}`;
- built with `tectonic` and ran `pdftotext -raw`;
- ran `r5/style_stats.py` and `r6/tools/ext_stats.py`.

The new columns come from two scripts that use the same prose extraction: `scratchpad/r7/style/tools/tells.py` and `tools/sentmarks.py`. "After package" is the same pipeline on the build with all Sec. 4 rewrites applied (`scratchpad/r7/style/nf_F.raw.txt`).

| Measure | **Now (r7)** | After Sec. 4 package | Round-6 draft | UnCRtainTS EV23 | L1BSR EV23 | Cross-sensor SR EV24 | ODEED EV24 | CoDEx EV25 | U-TILISE TGRS23 | Ref. range |
|---|---|---|---|---|---|---|---|---|---|---|
| Prose words | 4,437 | 4,290 | 4,590 | 6,935 | 6,674 | 6,538 | 6,618 | 4,469 | 12,351 | |
| Mean sentence length | **21.3** | 20.8 | 23.0 | 19.5 | 21.6 | 23.3 | 21.7 | 22.3 | 23.2 | 19.5–23.3 |
| 90th pct. sentence length | 34 | 33 | 36 | 32 | 34 | 38 | 39 | 37 | 43 | 32–43 |
| Sentences > 35 words | 9.1% | 8.3% | 10.1% | 6.8 | 9.1 | 12.1 | 12.5 | 11.0 | 18.4 | 6.8–18.4 |
| SD of sentence length | 11.4 | 11.0 | 11.5 | 12.0 | 12.4 | 14.0 | 14.6 | 14.2 | 14.8 | 12.0–14.8 |
| CV of sentence length | **0.53** | 0.53 | 0.50 | 0.61 | 0.57 | 0.60 | 0.67 | 0.64 | 0.64 | 0.57–0.67 |
| Sentences ≤ 10 words | 13.5% | 15.0% | 9.5% | 18.4 | 15.9 | 14.6 | 20.4 | 17.5 | 19.2 | 14.6–20.4 |
| **Decimals per 100 words** | **1.65** | 1.63 | 2.92 | 0.23 | 0.33 | 0.17 | 0.45 | 0.34 | 0.39 | 0.17–0.45 |
| dB values per 100 words | 0.77 | 0.79 | 1.37 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.11 | 0–0.11 |
| Sentences with ≥ 3 decimals | 2.9% | 2.9% | 9.5% | 0.0 | 0.3 | 0.0 | 1.0 | 0.0 | 0.6 | 0–1.0 |
| p-values in prose | 8 | 8 | 13 | 1 | 0 | 0 | 0 | 0 | 0 | 0–1 |
| Semicolons per 1,000 words | 0.0 | 1.2 | 0.0 | 0.7 | 0.3 | 0.0 | 0.3 | 0.7 | 1.3 | 0–1.3 |
| Parentheses per 100 words | 1.89 | 1.98 | 2.14 | 0.76 | 1.30 | 1.30 | 1.93 | 1.45 | 1.36 | 0.76–1.93 |
| ", but" per 1,000 words | **2.0** | 1.4 | 3.1 | 0.3 | 0.3 | 0.8 | 0.2 | 0.4 | 0.7 | 0.2–0.8 |
| ", and" per 1,000 words | 15.3 | 15.2 | 16.6 | 12.5 | 9.4 | 9.5 | 9.2 | 13.4 | 9.9 | 9.2–13.4 |
| "only" per 1,000 words | **4.3** | 3.0 | 4.4 | 1.0 | 0.7 | 0.8 | 1.1 | 2.7 | 1.7 | 0.7–2.7 |
| "against" per 1,000 words | 1.1 | 0.0 | 1.7 | 0.4 | 0.3 | 0.0 | 0.2 | 0.2 | 0.2 | 0–0.4 |
| **Sentences with contrast/concession marker** | **21.6%** | 14.6% | 21.1% | 5.9 | 7.8 | 10.0 | 8.2 | 11.0 | 11.6 | 5.9–11.6 |
| **Sentences with negation** | **23.1%** | 17.0% | 25.6% | 2.8 | 5.5 | 4.3 | 6.2 | 5.5 | 13.7 | 2.8–13.7 |
| …excluding "never observed", "not significant" | 21.6% | 14.6% | 21.6% | 2.8 | 5.5 | 4.3 | 6.2 | 5.5 | 13.7 | |
| **Sentences with every/each/all/any** | **27.4%** | 24.8% | 28.6% | 7.3 | 9.1 | 9.3 | 2.6 | 13.5 | 13.1 | 2.6–13.5 |
| Sentences with ≥ 2 of the three above | 14.4% | 9.2% | 16.1% | 2.8 | 1.6 | 2.5 | 2.6 | 6.5 | 7.6 | 1.6–7.6 |
| Hedges per 1,000 words (probably, may, could, …) | 1.8 | 1.9 | 1.5 | 0.9 | 1.2 | 0.8 | 1.2 | 1.6 | 2.0 | 0.8–2.0 |
| we/our/us per 1,000 words | 14.2 | 14.5 | 15.0 | 14.7 | 17.2 | 11.5 | 14.1 | 23.5 | 9.9 | 9.9–23.5 |
| Abstract words (sentences) | 204 (10) | 212 (11) | 227 | 142 (7) | 181 (9) | 171 (8) | 183 (8) | 125 (7) | 202 (6) | 125–202 |
| Shared 5-grams, abstract–conclusion | 0 | 0 | 14 | | | | | | | |
| Caption words, figures | 36, 59, 87, 20 | | | 49–114 | 27–42 | 12–137 | 15–133 | 21–82 | 17–90 | median ≈ 40 |
| Caption words, tables | 18, 68, 51, 66, 66 | | | 15–54 | 17–34 | 10–24 | 52–67 | 13–57 | – | median ≈ 26 |

**Reading the table.**
- *At venue level:* sentence length, long-sentence share, semicolons, parentheses, hedges, first person.
- *Mildly off:* rhythm. The CV is 0.53 against at least 0.57, and there are slightly too few short sentences. Also ", and" at 15.3 against at most 13.4.
- *Clearly off, two to four times the references:* contrast/concession, negation, universal quantifiers and their co-occurrence. These are what the reader experiences as hedged and machine-even. The package in Sec. 4 halves the gap for concession and negation, but not for quantifiers. Many quantifiers are technical ("each date", "each pixel") and should stay.
- *Off by design:* decimals, dB values and p-values (an audit paper). Leave them, apart from #10 and #13.

The negation and quantifier counts are partly inflated by content. "Not significant" is correct statistical reporting, and "each pixel/date" is the method. The adjusted negation figure still sits at 21.6% against at most 13.7%, so the excess is stylistic.

---

## 4. Ranked rewrites (highest value first)

**How line costs were measured.**
- **Baseline.** I built every rewrite in a scratch copy of the review build (review mode, `\TODO` off), using `scratchpad/r7/style/tools/measure.sh` with `tools/rw7.py`. In the review build, the conclusion ends at line 547 and page 8 ends at line 556, so **slack = 9 lines** before the main text spills to page 9.
- **"Slack Δ".** This is the measured change in that number. "Text Δ" is the change in the line number where "References" starts.
- **They can differ.** Column and page breaks absorb single lines. Several savings show text −1 or −2 but slack 0 on their own, and they add up when combined.
- **Hot spot.** A net **+1 line anywhere in Sec. 1 to 4 pushes Table 2 from page 5 to page 6. That reshuffles the floats and costs about 6 lines of slack.** This happened in isolation with #1, and with an early wording of a zero-cost fix in Sec. 4. Additions before Sec. 5 must be paid for on the same pages.
- **Whole package.** Items 1 to 19 together give **slack 18 (+9)**, with Table 2 still on page 5 and the same page count. The build is `scratchpad/r7/style/package_all_rewrites.pdf`. Item 20 is optional; with it the slack is 15 (+6).

### 1. Abstract, last results sentences (0_abstract.tex:8–10). Text +1 line on p. 1. Alone, slack −6 (Table 2 moves to p. 6). With #2: slack 0
Why: "beats" is informal. "Only when … rather than selecting one" stacks two qualifiers. "The resulting network" comes after a front-loaded double modifier. UnCRtainTS is not introduced. "Its lead on distant targets" refers to a lead nobody has stated. Splitting the last sentence also adds the short sentence the abstract lacks. Result: 212 words. To get back to about 205, drop "on the same frozen samples" → "on frozen samples".

Current:
```latex
Attention beats stacking the dates as channels only when an input lies within 60 days of the target, and it averages the clear dates rather than selecting one.
On frozen test samples that exclude the target, with the released baselines re-run, the resulting network does not differ significantly from UnCRtainTS overall.
About half of its lead on distant targets is present without the dates, and one snowy region drives most of the overall difference.
```
Replacement:
```latex
Attention outperforms stacking the dates as channels only when an input lies within 60 days of the target, and it spreads its weight over the clear dates.
With the target excluded and the released baselines re-run on the same frozen samples, the network does not differ significantly from the strongest baseline, UnCRtainTS.
It is 3\dB better on targets more than 60 days from every input, but half of this gain remains without the dates.
One snowy region drives most of the overall difference.
```

### 2. Introduction, first paragraph (1_intro.tex:4–7). Text −1, slack 0. Pays for #1
Why: three of the four opening sentences are "claim, but/although caveat". "Such as" appears twice. "These gaps" has no antecedent. This is the first prose a reviewer reads after the abstract.

Current:
```latex
Optical satellites such as Sentinel-2~\cite{drusch2012sentinel2} revisit each location every five days, but on a typical day about two thirds of the globe lies under cloud~\cite{king2013clouds}.
Applications such as crop and forest monitoring need observations on specific dates, so these gaps must be filled.
Sentinel-1 synthetic aperture radar (SAR)~\cite{torres2012sentinel1} penetrates cloud, but it measures surface structure and moisture rather than reflectance, and its images are speckled.
Optical acquisitions from other dates measure reflectance directly, although the surface may have changed in the meantime.
```
Replacement:
```latex
About two thirds of the globe lies under cloud on a typical day~\cite{king2013clouds}, so Sentinel-2~\cite{drusch2012sentinel2}, which revisits each location every five days, often misses the dates that crop and forest monitoring need.
Two other sources can fill these gaps.
Sentinel-1 synthetic aperture radar (SAR)~\cite{torres2012sentinel1} penetrates cloud and records surface structure and moisture in speckled images, from which reflectance must be inferred.
Optical images from other dates record reflectance directly, from a surface that may since have changed.
```

### 3. Introduction, second paragraph (1_intro.tex:23–25). Text −1, slack 0
Why: two more ", but" pairs. "Such as" appears twice more. "Gives them a time series" is inaccurate. "Are compared on SEN12MS-CR-TS" echoes abstract sentence 1.

Current:
```latex
Multi-temporal models such as U-TAE~\cite{garnot2021utae}, U-TILISE~\cite{stucker2023utilise} and UnCRtainTS~\cite{ebel2023uncrtaints} fuse a short series of cloudy acquisitions, optionally with SAR, and are compared on SEN12MS-CR-TS~\cite{ebel2022sen12mscrts}.
Single-date SAR--optical networks such as DSen2-CR~\cite{meraner2020dsen2cr} and DB-CR~\cite{hu2025dbcr} are larger and use more elaborate losses, but they see only one optical image.
Merging the dates into one cloud-aware composite gives them a time series, but discards which date each pixel came from and how far that date lies from the target.
```
Replacement:
```latex
U-TAE~\cite{garnot2021utae}, U-TILISE~\cite{stucker2023utilise} and UnCRtainTS~\cite{ebel2023uncrtaints} fuse a short series of cloudy acquisitions, optionally with SAR, and are benchmarked on SEN12MS-CR-TS~\cite{ebel2022sen12mscrts}.
Single-date SAR--optical networks such as DSen2-CR~\cite{meraner2020dsen2cr} and DB-CR~\cite{hu2025dbcr} are larger and use more elaborate losses.
They can take several dates merged into one cloud-aware composite, which discards which date each pixel came from and how far that date lies from the target.
```

### 4. Conclusion (7_conclusion.tex:20–23). Text −2, slack +2
Why:
- It replays the abstract's findings in the same order.
- Line 20 nests a triplet inside a triplet.
- Line 21 is an empty aphorism.
- Line 23 has a zeugma ("hides a lead … and weaker results") and uses "Against".

The replacement keeps both findings and turns "changes what a comparison shows" into the concrete claim. Line 24 (the recommendation) stays.

Current:
```latex
The standard sampling of SEN12MS-CR-TS can give a model its own target as input, depends on the processor, and averages short-range gap filling, seasonal prediction and snow removal into a single score.
Separating these regimes changes what a comparison shows.
Giving a SAR--optical network the individual dates helps on every test ROI.
Against UnCRtainTS, however, the overall difference is not significant and hides a lead on distant targets and on one snowy ROI, and weaker results where a clear input is close in time.
```
Replacement:
```latex
The standard sampling of SEN12MS-CR-TS can leak the target into the inputs, and its single score mixes gap filling from nearly simultaneous dates with seasonal prediction and snow removal.
Giving a SAR--optical network the individual dates helps in every test ROI.
Compared with UnCRtainTS, the temporal network is better on distant targets and on one snowy ROI and worse where a clear input is close in time, differences that the overall score averages away.
```

### 5. Delete the aphorism (6_results.tex:61). Text −2, slack 0 alone
"Sharper is not necessarily better, since a sharp but wrong pattern can mislead more than a blurred one." This is the most generated-sounding sentence left. Round 6 offered it as the long option of its item 12, and the short option (delete) is better. If you want the caveat, make it specific to Fig. 3, and do it only after checking the figure. For example: "In row 2 the field layout matches the target, but the crop colours do not."

### 6. Probes paragraph (6_results.tex:155–160). Text −2, slack +4
Why:
- Four sentences use the same template ("Replacing/Removing X lowers PSNR …").
- "The same CPU setting" is opaque, and the GPU comparison is a rebuttal aside.
- The big effects (bias, null token) come after the small one (SAR).

The replacement opens with a short sentence and orders the effects by size.

Current:
```latex
Probes alter the trained seed-42 temporal network at test time.
We compare each probe with the unaltered network run in the same CPU setting, which scores 29.13\dB instead of 29.10\dB on GPU.
Replacing each SAR channel by its patch mean lowers PSNR by 0.79\dB ($p{=}0.009$, 10 of 13 ROIs).
The drop comes from never-observed pixels, and fully observed patches are unaffected.
Removing the clear-fraction bias of \cref{eq:attn} lowers PSNR to 18.2\dB.
Removing the null token lowers it to 22.1\dB, with a drop of 12.8\dB on never-observed pixels and none on fully observed patches.
```
Replacement:
```latex
Probes alter the trained seed-42 temporal network at test time.
We run them on CPU, where the unaltered network scores 29.13\dB.
Dropping the clear-fraction bias of \cref{eq:attn} lowers PSNR to 18.2\dB, and dropping the null token lowers it to 22.1\dB, a loss of 12.8\dB on never-observed pixels and none on fully observed patches.
SAR matters less: replacing each SAR channel by its patch mean costs 0.79\dB ($p{=}0.009$, 10 of 13 ROIs), and the loss comes from never-observed pixels.
```

### 7. Negations turned positive (14 edits). Text −1, slack 0
Why: this is the cheapest way to lower the negation rate. Each edit says what *is* the case.

| file:line | Current | Replacement |
|---|---|---|
| 3_protocol.tex:32 | `and cloud shadows are not masked at all.` | `and the mask ignores cloud shadows.` |
| 3_protocol.tex:68 | `but a loader that reads every tile under \texttt{train} does not.` | `but a loader that reads every tile under \texttt{train} includes them.` |
| 3_protocol.tex:72 | `Different cloud masks or the tie-break (iv) could explain this, but we have not isolated the cause.` | `Different cloud masks or the tie-break (iv) could explain the gap, and we leave the cause open.` |
| 4_method.tex:8 | `As in UnCRtainTS, SAR from the target date is not used, so no acquisition on the target date is needed.` | `As in UnCRtainTS, SAR comes only from the input dates.` |
| 4_method.tex:68 | `No weights are copied from the composite network.` | `The temporal network is trained from scratch.` |
| 5_setup.tex:29 | `… (\cref{sec:protocol}) are not used.` | `… (\cref{sec:protocol}) are excluded.` |
| 6_results.tex:41 | `Selecting each pixel's date by proximity instead of cloud cover does not help on observed pixels.` | `On observed pixels, the nearest-clear-pixel baseline and the least cloudy input score the same 27.12\dB.` |
| 6_results.tex:125 | `the temporal network leads by about 3\dB, and the lead remains when any single ROI or all snow patches are left out.` | `the temporal network is about 3\dB better, and the margin survives leaving out any one ROI or the snow patches.` |
| 6_results.tex:144 | `Adding the composite's cloud mask as an input has no measurable effect.` | `Adding the composite's cloud mask as an input changes PSNR by $-0.08$\dB, within noise.` |
| 6_results.tex:151–152 | `Removing the target day of year from $e$ has no significant effect.` / `This row does not test the value of the date, because the date encoder still receives it through $\phi$.` | `Removing the target day of year from $e$ changes PSNR by $-0.29$\dB, within noise, but the date encoder still receives the date through $\phi$, so this row tests the $e$ pathway alone.` |
| 7_conclusion.tex:8 | `Our networks read four bands while the baselines read thirteen, and we do not reconstruct the 20\,m and 60\,m bands.` | `Our networks read and reconstruct the four 10\,m bands, and the baselines read all thirteen.` |
| 7_conclusion.tex:11 | `so the same date can mean different seasons, and targets are not guaranteed to be free of cloud or shadow.` | `so the same date can mean different seasons. Targets may also contain residual cloud or shadow (\cref{sec:protocol}).` (also splits the unrelated pair, round 6 item 18) |
| 7_conclusion.tex:13 | `is not controlled` | `is uncontrolled` |

### 8. Define the bridge on first mention (2_related.tex:9). Slack 0
Why: "our bridge" appears here before the reader knows there is one. The replacement also removes a "rather than".
```latex
Like InDI~\cite{delbracio2023indi} and cold diffusion~\cite{bansal2023cold}, we train a noise-free bridge from the cloudy composite to the target, which at inference reduces to a one-step regressor (\cref{sec:bridge}).
```

### 9. The quantifier pile (6_results.tex:45). Slack 0
Why: "all … every … each … at least" sits in one sentence. "For each seed" can also be misread as "on all 13 ROIs for each seed". That is false for seed 1 alone, which is ahead on 12 of 13 (round-2 audit, items 1–2).
```latex
The gain is positive for each seed alone, and the two-seed mean improves PSNR on all 13 ROIs and 78\% of patches; SSIM, SAM and LPIPS improve on at least 12 ROIs.
```

### 10. Merge the leave-one-ROI-out sentence (6_results.tex:51–52). Text −2, slack 0 alone
Why: it removes a rebuttal aside and an "only". It also makes the point directly instead of through a range.

**Verify first** that $-0.15$ is the value with Europe 1970/20 left out. It is consistent with $0.53 - 7.92\cdot315/3716 \approx -0.14$.
```latex
The temporal network is ahead on 6 of 13 ROIs, and without Europe 1970/20 (\cref{sec:when}) the difference falls to $-0.15$\dB.
```

### 11. Sampling paragraph (4_method.tex:29–32). Text −1, slack 0
Why:
- "with $N{=}3$" is tacked onto the end (round 6 noted this).
- "Not a posterior sampler" is an antithesis.
- "We keep the bridge only because …" is apologetic.
```latex
We use $N{=}3$ steps on the grid $t_n=1-n/N$: starting at $x=x_1$, we iterate $x\leftarrow(1-r_n)\,\hat x_0+r_n\,x$ with $r_n=\alpha_{t_{n+1}}/\alpha_{t_n}$ and return the last $\hat x_0$, clipped to $[0,1]$.
Because no noise is added and $x_1$ is an input, $x_0=(x_t-\alpha_t x_1)/(1-\alpha_t)$ for any $t<1$, so the first step does all the work, and the network acts as a one-pass regressor (one, three and ten steps: 29.07, 29.10 and 28.83\dB, seed 42).
We keep the bridge because all our networks were trained with it.
```

### 12. Loss motivation (4_method.tex:76–77). Slack 0
Why: "only" appears twice in one sentence. It also fixes the terminology drift.
```latex
We weight the loss towards never-observed pixels, which must be inferred, so that the network does not learn merely to copy visible pixels:
```

### 13. β check (5_setup.tex:63–64). Text −2, slack 0 alone
Why: this rebuttal aside is the densest sentence in the paper. Keep it, but in one line. If EarthVision allows supplementary material, move it there.
```latex
Both networks use $\beta{=}0.8$; with $\beta{=}0.5$ (seed 42) the temporal network still gains 1.71\dB\ci{1.12}{2.30}.
```

### 14. Informal comparatives (8 edits). Slack 0
- 3_protocol.tex:68: `…trained on the official split, and 0.4 to 0.7\dB higher on the other ROIs.` (was "against 0.4 to 0.7 dB on the other ROIs")
- 3_protocol.tex:71: `…under our re-implementation of its sampler; the original paper reports 27.84\dB (U-TAE: 27.54 vs.\ 27.05\dB).`
- 3_protocol.tex:52: `calls clear` → `labels clear`. Do the same in the Tab. 4 caption.
- 6_results.tex:57: `On patches whose target is an input, the temporal network, which was never trained to copy, reaches 33.6\dB (UnCRtainTS: 37.4\dB).`
- 6_results.tex:119: `beats both models by` → `outscores both models by`. Same length. The Snow paragraph's last line is full, and +1 line here costs 2.
- 6_results.tex:120: `Without the 448 snow patches, the models are within 0.1\dB (\cref{tab:diffs}).`
- 6_results.tex:134: `…are both better than the temporal network, the baseline by 1.7\dB.`
- 6_results.tex:162: `…on the null token, compared with 7\% for other pixels.`

### 15. Limitations, last two sentences (7_conclusion.tex:14–15). Text −1, slack 0
Why: a five-item "We have not …" list reads as a reply to reviewers. The SAR sentence is optional (see Sec. 2.2).
```latex
The SAR probe shows that the trained network uses SAR; showing that SAR is needed would require retraining on optical data alone.
Our evidence rests on two seeds, mixed checkpoint rules, one benchmark and $T{=}3$, and inference time and a comparison of the bridge with direct regression remain to be measured.
```

### 16. "Crossing the gap with the pixel set" (6_results.tex:132). Slack 0
```latex
Split further by pixel set (\cref{tab:diffs}), far targets favour the temporal network on both observed and never-observed pixels.
```

### 17. Rhythm splits, Fig. 2 caption and the discussion opener (5 edits). Text −1, slack 0
- 6_results.tex:126: `About half of it needs no dates. The composite network already leads UnCRtainTS there, on all 8 ROIs with enough far targets.` This also removes the inaccurate "which sees none".
- 5_setup.tex:37: `Only retraining could remove their other differences from our networks (\cref{tab:main}). They were trained with a sampler in which the target can be an input, receive neither cloud masks nor the target date, use no perceptual loss, and have 100 to 220 times fewer parameters.`
- 5_setup.tex:60: `Validation PSNR is a poor model-selection criterion here. In validation, 69\% of composite pixels come from a date within 30 days of the target, compared with 24\% in test, so validation rewards copying.`
- 7_conclusion.tex:4: `In operational use, pixels that a nearly simultaneous input shows clear are better copied from that input. On them, the temporal network is worse than UnCRtainTS and the nearest-clear-pixel baseline (\cref{sec:when}).`
- Fig. 2 caption (1_intro.tex:19). The object-fronted relative clause was flagged in round 6 and is still there. Replace: `T: per-pixel attention over date features, computed by a shared encoder from each date's image, cloud mask, SAR and offset to the target.`

### 18. Captions (3 edits). Slack 0
- Tab. 5 (6_results.tex:105). The current text is "Rows 3 and 4 give row 2 all dates … as input channels or by attention".
  ```latex
  Row 3 adds all dates, masks, offsets and the target day of year to row 2 as input channels, and row 4, the temporal network, fuses them by attention instead. Row 5 removes the target day of year from $e$.
  ```
- Tab. 2 (5_setup.tex:18). The reader cannot tell which network has which spread. From Tab. 5 and Tab. 2, composite: 27.24 against 27.16; temporal: 29.10 against 28.82.
  ```latex
  Our rows average two seeds, whose PSNRs differ by 0.08\dB (composite) and 0.28\dB (temporal); seed 42 is at its best-validation epoch.
  ```
- Tab. 3 (6_results.tex:17): name the "Marmara" ROIs.
  ```latex
  Far targets: $p{=}0.03$ if Europe 2017/108 and W.\,Asia 1868/100, 90\,km apart on the Sea of Marmara, count as one cluster.
  ```

### 19. Related work, line 18 repeats the introduction (2_related.tex:18). Text −1, slack 0
```latex
Our fusion instead attends per pixel at three scales, with a cloud-aware bias and a null token (\cref{sec:temporal}).
```

### 20. Optional: what the networks learned about snow (6_results.tex:118). Slack −2 alone, −3 in the package
Why: "the benchmark's choice of targets" is imprecise, because training targets come from our sampler. **Check the mechanism before using this.**
```latex
Because s2cloudless flags much snow as cloud, snowy dates are rarely chosen as targets in training either, so the networks have probably learned to remove snow.
```

**Package total (1–19): slack 9 → 18 lines.** That pays for the optional #20 and leaves about 6 lines for the TODO results or a contributions bullet that states a finding.

---

## 5. Zero-cost fixes

These were measured at slack 0, or are character-neutral.

- **Hyphenation of names.** Add after `\def\paperID…` in `main.tex`:
  ```latex
  \hyphenation{UnCRtainTS NAFBlock NAFBlocks CTGAN}
  ```
  Measured: slack 0. It removes "UnCR-tainTS" at lines 130, 434 and 507, "CT-GAN" at 091 and "NAF-Blocks" at 237.
- **3_protocol.tex:28.** `…lies in northern Queensland, Australia.` → `…lies in northern Queensland; we call it Australia 1868/73.`
- **3_protocol.tex:33.** `The cloud mask flags some pixels in 10\% of the test targets, and more than 1\% of the patch in 76 targets (2\%).`
- **3_protocol.tex:49.** `filling clouds` → `filling cloud gaps`.
- **3_protocol.tex:60.** `which its comment describes as` → `which a code comment describes as`.
- **3_protocol.tex:12 (Tab. 1 row iii).** `448 patches (12\%) against 46 snowy targets` → `448 patches (12\%) vs.\ 46 snowy targets`. This matches row (vi).
- **4_method.tex:65.** `lets a pixel draw on no date` → `lets a pixel ignore all dates`.
- **4_method.tex:71.** `an MLP whose last layer starts at zero` → `an MLP with zero-initialised output`. *Not* "with a zero-initialised last layer": that version adds a line in Sec. 4 and moves Table 2 to p. 6 (measured slack −6).
- **4_method.tex:83.** `in that channel order` is unexplained. Say why it matters: `fed as red, green and blue, the reverse of the evaluation order (\cref{sec:setup})`. This adds about half a line in the page-4 hot spot, so do it only together with #11 or #12.
- **1_intro.tex:41 and 5_setup.tex:50.** `unobserved area` → `never-observed area`.
- **5_setup.tex:33.** `In the last, each pixel comes from …` → `This baseline takes each pixel from …`.
- **5_setup.tex:48.** `an exact two-sided sign-flip $p$-value that flips the sign of whole ROIs` → `the $p$-value of an exact two-sided sign-flip test over ROIs`.
- **7_conclusion.tex:10.** `and five show` → `and 5 show`. It sits next to "59" in the same sentence.
- **2_related.tex:12.** Cite CTGAN at its name, not through the dataset: `CTGAN~\cite{huang2022ctgan} and PMAA~\cite{zou2023pmaa} fuse three cloudy dates with attention on Sen2\_MTC.`
- **Fig. 3 caption (6_results.tex:25).** Row 1 says "least cloudy input is 40 days from the target", while the row label in the figure says "nearest input 15 d". Write `whose nearest input is 15 days and least cloudy input 40 days from the target`.
- **6_results.tex:129.** "One in the Mojave Desert" cannot be checked against Tab. 4. Write `one at 35$^\circ$N in the Mojave Desert`, or name America 1158/106.
- **Symbols.**
  - $W$ is the loss weight map in Eq. (3) and also the projection matrices in Eq. (2), and $w$ is the attention weights. Rename the loss weight map, e.g. $B=\beta\tilde M+(1-\beta)(1-\tilde M)$.
  - Spacing around "=" is inconsistent. Use tight `{=}` everywhere in prose, or nowhere: compare "$1-\beta=0.2$" at 6_results.tex:137 with "$\beta{=}0.8$".
- **Eq. (2).** Wrap the `gather` in `\begin{equation}\begin{gathered}…\end{gathered}\end{equation}`. The number then sits at the vertical centre instead of on the third line.
- **"Figure 4 and Tab. 3 split …"** (6_results.tex:123) and **"Table 2 compares …, and Tab. 3 gives"** (:38). Cleveref spells the name out at sentence start and abbreviates it mid-sentence, so the same sentence shows both forms. Reorder so the reference is not first, e.g. `We split the test set by … (\cref{fig:strat}, \cref{tab:diffs}).`
- **Race vocabulary.** Beyond #14, turn about half of the remaining "ahead / leads / trails" into "higher / lower PSNR" or "better / worse". For example:
  - 6_results.tex:55: "U-TAE trails the temporal network" → "U-TAE is 1.5 dB lower";
  - 6_results.tex:129: "leads … trails" → "is better … is worse".

---

## 6. Venue format

| Item | Venue (5 EV papers + template) | This paper | Action |
|---|---|---|---|
| Section structure | Intro / Related Work / Method / Experiments / Conclusion; some add Discussion | Intro / Related work / Protocol / Method / Setup / Results / Discussion and limitations / Conclusion | Fits the paper: the audit comes before the method. "Discussion and limitations" has a two-sentence discussion and a nine-sentence limitations paragraph. With #7, #15 and #17 it reads less like a confession. Headings are consistently in sentence case. The references use "Related Work"; either is fine. |
| Abstract | 125–202 words, 6–9 sentences, 0 decimals in EV | 204 words, 10 sentences, 1 decimal (1.8 dB) | Longest of the set. #1 adds 8 words. Trim "on the same frozen samples" if you want to go below 205. There is no implication sentence beyond "we will release"; that is acceptable. |
| Contributions | 3 bullets, "We introduce / propose / show"; UnCRtainTS and CoDEx each have one "We show / obtain" finding | 3 bullets: audit, compare, propose | Fine. Bullet 2 ("We compare our networks …") is an activity, not a finding. Optional (+1 line, paid by the package): "We show that, on identical samples, the overall comparison with the released models hides opposite results by temporal gap and snow (\cref{sec:results})." |
| Caption style | Bold lead phrase plus text (UnCRtainTS, CoDEx); median ≈ 40 words for figures, ≈ 26 for tables | Bold lead phrase ✓. Figures 20–87 words. Tables 18, 68, 51, 66, 66 | Tables 2, 4 and 5 are at the top of the reference range and read as glossaries ("*Lat.*: latitude. *Far*: …"). Acceptable for dense tables. #18 fixes the three unclear clauses. |
| Table design | booktabs, no vertical rules, best in bold | booktabs ✓, no vertical rules ✓, `\footnotesize`, intervals in `\scriptsize` ✓, signed differences ✓, thousands separators ✓ | (a) **Tab. 5 header is cramped.** `\tabcolsep` is 1.2 pt, and "PSNR↑ SSIM↑ ≤60 d >60 d" runs together at print size (checked at 220 dpi). Try 2 pt with "Composite net." or a shorter label. (b) Tab. 3 splits the header "comp. −" / "UnCRt." over two rows. Use one header cell "comp.\ $-$ UnCRt." if it fits, or "C$-$U" defined in the caption. (c) Tab. 4 has percentage columns without "%" in the header. (d) Tab. 2 bolds the whole temporal row although Tab. 3 shows the lead over UnCRtainTS is not significant. Add "Bold: best mean; see Tab. 3 for significance", or accept it as venue convention. (e) Header case is mixed: "Method, Params" against "all, never obs., observed". Minor. (f) Units: Tab. 5 does not say its Δ is in dB. Add "(dB)" to the caption's Δ clause. |
| Figure legibility | Times-family fonts, ≥ 6 pt | TrueType Times New Roman throughout. Fig. 1 7 pt; Fig. 4 tick labels 6.5 pt; Fig. 3 overlays ≈ 6.3 pt after scaling to 0.8 textwidth; Fig. 2 `\scriptsize` (subscripts ≈ 5 pt) | Legible at print size. Fig. 4 line widths 1.6 pt with distinct markers ✓. |
| Colour and colour-blind safety | | Blue / orange / teal with distinct markers (Fig. 4) and letter labels N/S/T (Fig. 2) | Safe. One inconsistency: orange means UnCRtainTS in Fig. 4 but "targets" and the 60-day line in Fig. 1, and SAR in Fig. 2. Use grey/black for Fig. 1 (`scripts/paper_tables.py:652–662`). |
| Fig. 2 content | | | (a) The "bridge state $x_t=(1-\alpha_t)x_0+\alpha_t x_1$" box shows $x_0$ as an input, which the network does not have at test time. Label it "bridge state $x_t$ (training)" or show $x_1$ at inference. (b) The "$t$ + target day of year" box has no arrow. (c) Wide empty margins at natural width. All cosmetic. |
| Equations | Numbered displays, punctuation inside | Eq. (1) and (3) punctuated ✓. Eq. (2) numbered on line 3 of 4. Symbol reuse: $W$, $N$ (steps / NAFBlock), $T$ (dates / attention block), $p$ (pixel / p-value), $d_h$ against $\Delta d$ | Fix $W$ (Sec. 5). The others are tolerable. |
| Citation style | Numeric, sorted (`ieeenat_fullname`), `~\cite` | ✓, with back-references (`pagebackref`) | CTGAN cited via the dataset (Sec. 5). |
| Bibliography | Consistent venue names, full author lists | Consistent. Full author lists, diacritics ✓, TGRS article-number pages ✓ | **[40] s2cloudless.** The Medium URL is typeset with spaces between every token ("https : / / medium . com / …", p. 10). Shorten it or load `xurl`. Alternatively cite the `sentinel2-cloud-detector` GitHub repository or the CMIX intercomparison (Skakun et al., *RSE* 2022; **verify before citing**). Kruse initials and the AALTD venue pattern are unchanged from round 6 and fine. |
| First page | Column or full-width teaser | Title (2 lines), abstract fills the left column, Fig. 1 at the top of the right column | Fine. |
| Template compliance | CVPR 2027 kit, review mode | `[review]` ✓, line numbers ✓, "CVPR 2027 Submission. CONFIDENTIAL REVIEW COPY" ✓, 8 pages + references ✓, all fonts embedded, no Type 3 ✓, no author metadata in the PDF ✓, no identifying text ✓, `cvpr.sty` and `preamble.tex` identical to the kit ✓ | **(a) TODO boxes.** `\renewcommand{\TODO}[1]{}` is still commented out (`preamble.tex:32`). Built from the repo, the PDF prints three red TODO boxes: 5_setup.tex:65, 6_results.tex:167, 7_conclusion.tex:16. This blocks submission if forgotten. **(b) Paper ID.** The 2027 kit has no paper-ID slot. `\def\paperID{*****}` and the custom `\author{Anonymous EarthVision submission\\Paper ID \paperID}` are dead code in review mode and would print in camera-ready. Harmless now; replace at camera-ready. (c) `\confName{CVPR}` prints "CVPR 2027 Submission". This is the kit default. Check the EarthVision call in case it asks otherwise. |

---

## 7. Status of the round-6 items

Sources: `round6_style_format.md` and `meta_review_round6.md`.

**Resolved**
- **Number density in Results:** 6.84 → 2.58 decimals per 100 words in Sec. 6. Prose no longer restates table cells, the Tab. 5 Δ column was added, and p-values in prose fell from 13 to 8.
- **Verbatim repetition:**
  - abstract–conclusion 5-grams 14 → 0;
  - the duplicate release sentence was removed;
  - "Under a protocol that excludes the target" no longer repeats.
- **Garden paths (all six):** 0_abstract:6, 3_protocol:63, 3_protocol:56, 6_results:50, 7_conclusion:22, 4_method:67.
- **Lab-notebook words:**
  - "node types of our cluster", "early runs", "seed 1" as a model, "(median: eight)" and "(U-TAE: … against …)" are all fixed;
  - the comparator for (v) was added.
- **Smaller wording items:** "decides the overall mean", "follows climate" → "confounded with geography", "The loss falls", "headline differences", "finding (iii)" → "property (iii)", "exactly our samples", "plausibly", "actually".
- **Names before definition:** "composite network" and "temporal network" are now defined at 1_intro.tex:34.
- **Fig. 1:** "targets farther (%)", ticks at 0/60/120…, and "Dashed: 60 days" in the caption. Item 20, the heading "Stratified analysis", is done. Item 17, the Tab. 2 Mask/Date caption, is done.
- **Parentheses:** 2.14 → 1.89 per 100 words, now inside the venue range.

**Partly resolved**
- **Concession rhythm** (round-6 style item 2). ", but" 3.1 → 2.0 and "against" 1.7 → 1.1 per 1,000 words. "Only" is unchanged (4.4 → 4.3), and the share of sentences with a contrast marker is unchanged (21.1% → 21.6%). The meta-review's "concessions … split into separate sentences" moved them without removing them. Now #1 to #7 and #14.
- **Same summary three times.** The wording differs, but the conclusion still recaps the abstract's findings in order in four of five sentences. The meta-review's statement that "the conclusion gives a recommendation instead of a recap" holds only for its last sentence. Now #4.
- **Item 12 (Examples).** The long version was applied, and it kept the aphorism, which round 6 itself proposed. Delete it (#5).
- **Item 13 (CPU/GPU probe baseline).** It was applied as "in the same CPU setting … instead of 29.10 dB on GPU". This is still opaque and reads as a rebuttal aside. Now #6.
- **Item 14 (CPU models).** The processors are still unnamed. "Available to us" is acceptable if they cannot be recovered. "Against 0.4 to 0.7 dB" is still there (#14).
- **Item 18 (7_conclusion:4 and :11).** ":11" now says "ignores latitude" but still joins two unrelated limitations (#7). ":4" now reads "…rather than re-predicted, because there …" (#17).
- **Item 19 (related work).** The two wording fixes are done. The optional EO-specific audit citation (Kattenborn et al. 2022) was not added; the author decided this. Related work is still the thinnest in the set, and no paragraph has a topic sentence.
- **Zero-cost list.** The Fig. 2 caption's object-fronted relative clause is unchanged (#17).
- **"Differ by only −0.10 dB".** It was replaced by "nearly level", which is a new informal phrase (#14).
- **Nits the meta-review left open.** Symbol reuse ($N$, $T$, $W$, $p$) and 5 pt subscripts in Fig. 2 remain. I would fix $W$ at least (Sec. 5).

**New in this round**

Seen in round 6 or before, but not raised:
- negation and universal-quantifier density;
- rebuttal asides as a class;
- "beats" and race vocabulary;
- hyphenated model names in the PDF;
- the page-4 / Table 2 float hazard for line costs;
- the "Marmara" and "Mojave" names;
- the "for each seed" ambiguity at 6_results.tex:45;
- the s2cloudless URL spacing;
- the cramped Tab. 5 header;
- the TODO boxes still enabled in the repository build.

**Unchanged, author's choice**
- The two-topic title.
- ∞ in the "orig. sampling" column.

---

## 8. Files

- Float-free statistics input:
  - now: `/private/tmp/claude-501/s/982523937841/scratchpad/r7/style/nofloat_r7.raw.txt`;
  - with all rewrites: `/private/tmp/claude-501/s/982523937841/scratchpad/r7/style/nf_F.raw.txt`.
- Extra statistics scripts, same extraction as `r5/style_stats.py`:
  - `/private/tmp/claude-501/s/982523937841/scratchpad/r7/style/tools/tells.py`;
  - `/private/tmp/claude-501/s/982523937841/scratchpad/r7/style/tools/sentmarks.py`.
- All rewrites as (group, file, old, new) tuples: `/private/tmp/claude-501/s/982523937841/scratchpad/r7/style/tools/rw7.py`. Groups r1–r21 map to the items above.
- Line-cost harness:
  - `/private/tmp/claude-501/s/982523937841/scratchpad/r7/style/tools/measure.sh` (usage: `measure.sh rw7.py <groups> <workdir>`);
  - `/private/tmp/claude-501/s/982523937841/scratchpad/r7/style/tools/slack.py`.
- Review build with all rewrites 1–19: `/private/tmp/claude-501/s/982523937841/scratchpad/r7/style/package_all_rewrites.pdf`. Slack is 18 lines, and the floats are on the same pages as now, except that Tab. 5 joins Tabs. 3–4 on p. 6.
