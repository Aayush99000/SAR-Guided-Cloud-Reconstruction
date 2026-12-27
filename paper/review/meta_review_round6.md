# Meta-review, rounds 5 and 6

## Why these rounds

The author read the round-4 draft and said it looked machine-written. The earlier reviewers had checked content and numbers only. Rounds 5 and 6 therefore added two reviewers with different jobs:
- **Style and venue format.** This reviewer compares the prose with published EarthVision papers (UnCRtainTS EV23, L1BSR EV23, Okabayashi EV24, ODEED EV24, CoDEx EV25) and U-TILISE (TGRS23), and with the CVPR template.
- **Objective mistakes.** This reviewer works as a proceedings chair and copy editor. It checks numbers against the CSVs, internal consistency, compile warnings, grammar that changes meaning, the bibliography and anonymity.

Round 5 reviewed the round-4 draft. Before round 6, the paper was rewritten in full, and round 6 reviewed the rewrite.

Files:
- `round5_style_format.md`
- `round5_mistakes.md`
- `round6_style_format.md`
- `round6_mistakes.md`

## What made the draft read as machine-written (round 5)

1. **Long, packed sentences.**
   - Mean sentence length was 31.6 words, against 19.5–23.3 in the references.
   - 36% of sentences ran over 35 words.
   - There were 12.6 semicolons per 1,000 words, against 0–1.3.
2. **Numbers in every sentence.** Most sentences followed the same pattern: "X dB [a, b] (p=…, k of 13 ROIs)". There were 3.9 decimals per 100 words, against 0.2–0.5.
3. **The same summary three times.** The abstract, the introduction and the conclusion listed the same points in the same order.
4. **Lab-notebook words and private names.**
   - Run names such as "v1", "paste-back" and "full" appeared in the text.
   - Names were used before their definitions.
   - "Question" devices were used as headings.
5. **Template drift.**
   - The teaser was not on page 1.
   - The audit was not summarised in a table.
   - Captions repeated the legend.
   - The figures used Type 3 fonts.
   - The bibliography read "and others" and was missing diacritics.

## Decisions on round 5

All five groups above were accepted. The paper was rewritten, not patched:
- The audit leads the paper.
- Table 1 lists the six properties.
- Fig. 1 (the test sampling) is on page 1.
- The two networks have descriptive names ("composite network" and "temporal network"), defined in Sec. 1 and Sec. 4.
- Statistics moved into a table of paired differences (Table 3).
- Contributions are verb-first, with no numbers.
- Semicolons were removed.
- The figures were regenerated with TrueType Times.
- The bibliography carries full author lists, verified against ADS and ESA.

Round 5 also found errors, which were fixed:
- the 5% snow denominator;
- the nearest-clear fill rule;
- the parameter ratio;
- label rounding in the figures.

## Decisions on round 6

Round 6 measured the rewrite: sentence length was fixed, but the Results still restated table cells.

| Item | Decision |
|---|---|
| A1 parameter ratio "100 to 200" (true range 101–225) | Fixed: "100 to 220". |
| A2 snow denominator (clear pixels vs. whole patch) | Fixed in Sec. 3 and in the Table 4 caption. |
| A3 "a different target also changes the inputs" (inputs change on only 10.9%) | Fixed: "can also change". |
| A4 Fig. 3 row 3 "100% cloud" for cover 0.99992 | Fixed. The tiles' cover files round to 3 decimals, so `paper_qualitative.py` now reads cover from the frozen manifest. The label is now 99%. |
| A5 "p≤0.03" where the value is 0.0305 | Fixed, then removed with the number cut below. |
| E1 Fig. 2 arrow from S3 landed inside the 2×Vim+N box | Fixed: the box was moved. |
| C1–C3 inconsistencies (Table 2 mask column, conclusion's attribution of the 1.8 dB, "our model") | Fixed. |
| H1 "et al." inconsistency in references | Fixed with full author lists. |
| Style 1, number density in Results | Accepted. Two passes cut every number that restates a cell of Tables 2–5. The intervals for the ablation moved into Table 5. |
| Style 2, ", but" / ", and" rhythm | Partly accepted. Concessions inside the Results paragraphs were split into separate sentences. |
| Style 3, the same summary three times | Accepted. The abstract, the introduction and the conclusion now differ in order and wording. The conclusion gives a recommendation instead of a recap. |
| Style 4, lab-notebook words | Accepted: "paste-back", "v1" and run names are gone from the text. |
| Style 5, garden-path sentences | All 6 fixed. |
| Ranked rewrites 1–20 | Applied, with two exceptions. Item 14 is partly done: the comparator for (v) was added from git `fa20781`, but the two CPU models are not named because the second node type is not recorded. Item 19's optional Kattenborn et al. citation was not added. |
| Title | Left to the author. Alternative: "What Does SEN12MS-CR-TS Measure? Auditing a SAR–Optical Cloud-Removal Benchmark". |
| Nits not fixed | Kruse initials. AALTD venue pattern. 5 pt subscripts in Fig. 2. No SAR/mask arrows into the date encoder in Fig. 2. Reused symbols N, T, W, p. A few loose lines. None changes meaning. |

## Measured effect

Method: the round-5 script on a float-free camera-ready build, with references cut.

| Measure | Round-5 draft | Round-6 draft | Now | References |
|---|---|---|---|---|
| Mean sentence length | 31.6 | 23.0 | 21.1 | 19.5–23.3 |
| Sentences > 35 words | 36.0% | 10.1% | 8.6% | 6.8–18.4% |
| Semicolons per 1,000 words | 12.6 | 0.0 | 0.0 | 0–1.3 |
| Decimals per 100 words | 3.90 | 2.92 | 1.58 | 0.17–0.45 |
| Decimals per 100 words, Results | — | 6.84 | 2.44 | — |
| Sentences with ≥ 3 decimals | 22.7% | 9.5% | 2.9% | 0–1% |
| p-values in prose | 20 | 13 | 7 | ~0 |
| Parentheses per 100 words | 2.70 | 2.14 | 1.85 | 0.76–1.93 |

The numbers are still about four times the reference density. That is expected for a protocol audit, whose findings are counts and differences. Sec. 3 (2.4 per 100 words) carries most of the rest.

## Numbers the author must confirm

These numbers are not traceable to a file in the repository:
- **Training time, "about nine days".** Estimated from checkpoint timestamps (seed 1: epoch 10 on 27 Nov, epoch 100 on 6 Dec). Confirm from W&B.
- **Seed-1 best-validation epochs 10 and 44.**
- **Visual mask audit, 59 of 64 with cloud or haze and 5 with the surface visible through haze.** Counted by eye from the grid. No file in `results/` records the count.
- **Published UnCRtainTS 27.84 dB and U-TAE 27.05 dB.** These are from the papers and are not in the repository.
- **Order of the VV/VH bands in the SAR input.**
- **The two CPU models behind property (iv),** if they can be named.

## Result added after round 6

The masked-mean probe (round-4 item M3) finished:
- **Probe.** The learned date weights are replaced by weights proportional to ρ, with the null weight kept.
- **Result.** PSNR changes by −0.14 dB [−0.21, −0.07] (p=0.005, worse on 10 of 13 ROIs).
- **Split by gap.** Near targets: −0.19 dB (p=0.006). Far targets: −0.05 dB (p=0.31).
- **Where it goes.** Sec. 6.3 places it next to the attention statistics. It supports the claim in the abstract that the attention averages the clear dates.
- **Data.** Shards are merged in `results/probes_a08_s42/masked_mean/`.
