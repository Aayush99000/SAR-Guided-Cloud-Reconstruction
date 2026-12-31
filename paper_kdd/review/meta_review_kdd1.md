# Round kdd1: decisions

Reviews in this round:
- `kdd1_senior_reviewer.md`: senior EO/ML reviewer for the KDD AI for Sciences track. Score 3/6, or 4/6 after the Must items plus a domain co-author.
- `kdd1_mistakes.md`: errors and inconsistencies, checked against the repository.
- `kdd1_style_format.md`: prose and ACM format.
- `kdd1_factcheck.md`: a fresh agent's check of the text written in this round.

I verified each reviewer number with my own script before using it. All checks passed:
- temporal − composite: near +1.91 dB vs far +1.47 dB (main rule); +1.26 vs +0.63 (best validation);
- best-validation rule: overall +0.10 dB (p = 0.91), far +2.37 dB [0.75, 3.81] (p = 0.008);
- far-target scope: 1,247 of 1,275 far targets fall in April–September, 82.6% are in Europe or Turkey, 4 are in the southern hemisphere.

## New analyses (CPU only, no training)

| Analysis | Script / output | Result used in the paper |
|---|---|---|
| WorldCover 2020 class fractions per test patch | `scripts/worldcover_per_patch.py` → `results/protocol/worldcover_per_patch.csv` (3,716 rows) | Far patches dominated by trees: +5.8 dB [3.6, 7.0] over UnCRtainTS (best validation: +4.2), p = 0.008, all 8 ROIs positive. Without the snowy ROI: +4.7 dB. Lead by tree fraction: +1.0 → +6.6 dB. Other far patches: +1.3 dB (p = 0.03). Near grassland: −2.7 dB (p = 0.02). |
| Training-sampler gaps | `scripts/train_sampler_gaps.py` → `results/protocol/train_sampler_gaps.csv` (40,668 rows) | Ours: 34% of samples have a gap > 60 d (median 47 d). UnCRtainTS adjacent sampler: 0% > 30 d (median 10 d). |
| Best-validation rule for both seeds, far-target scope | `scripts/paper_tables.py` (KDD block) → `paper/numbers.json["kdd"]`, `paper/tables/main_bestval.tex` | Two rows added to Table 2; best-validation numbers in Sec. 6. |

## Senior reviewer

| Item | Decision |
|---|---|
| M1 contribution 2 | Applied. The lead over UnCRtainTS is confined to targets in another season, mostly forests; the composite network already has half or more of it. Abstract, intro and conclusion now agree. |
| M2 both checkpoint rules | Applied: Table 2 best-validation rows; Sec. 5 note; best-validation numbers in Sec. 6.1, 6.2 and land cover; abstract "1.0 to 1.8", "2.4 to 3.2", "half or more". SSIM stays bold in the main-rule row (best in its column); the text states that best-validation SSIM is below UnCRtainTS. |
| M3 method as a controlled probe | Applied in part. Sec. 4.2–4.3 merged into "Base Network"; architecture moved to new Appendix C; the composite network is introduced as the control. Fig. 2 is not redrawn (shared TikZ figure). |
| M4 title | Open, for the authors. The current title is from style edit F15. The reviewer's two options are in the user report. |
| M5 authors and EO co-author | Open, for the authors. Deadline 18 Jan. |
| M6 data collection | Applied in the Sec. 3 Data paragraph (ROI sampling, 30 pairs, ≤2 weeks apart, manual QC, L1C TOA, splits). The licence is a TODO: mediaTUM blocked automated access. |
| M7 code link | Open (URL TODO). The release list in Availability names test dates, per-patch scores and evaluation code; the authors choose whether weights and audit labels are included. |
| M8 calibration | Applied: snow removal "probably"; duplicates "suggests roughly 0.5 to 1.2 dB"; tie-break advice is now "use the released test dates or a stable sort"; attention substitution "at test time"; Marmara wording fixed. |
| M9 limitations and ethics | Applied: Discussion merged; no human subjects or consent; tropics absent; area of applicability [Meyer & Pebesma]; LPIPS dagger; "Each of our final networks". Total GPU time is not given: there is no training log, see N12. |
| M10 EO considerations | Applied in part: one intro sentence ties the calendar, snow and spatial correlation to the protocol. |
| M11 far-target scope | Applied in Sec. 6.2 and the abstract. |
| S1 NDVI error, S3 judge agreement, S5 neighbour dates | Deferred: they need inference jobs; asking the authors first. |
| S2 land cover | Applied (new paragraph in Sec. 6.2). |
| S4 stable sort | Resolved by recommending the released dates. |
| S6 cut detail | Not applied; the Sec. 4 merge freed the space. |
| S7 primer | Applied in part (Sec. 3 Data paragraph). |
| S8 place names | Deferred: Table 4 is shared with the EarthVision version. |
| S9 LPIPS dagger | Applied. |
| S10 Table 5 rules | Applied in the table note. |
| S11 abstract | Rewritten. About 250 words, more than the suggested 200; ACM sets no limit. |
| S12 EO related work | Applied: SAR–optical vegetation gap filling, CloudSEN12, area of applicability. |
| S13 sampler share | Applied (Sec. 3 (ii), Sec. 6.2, abstract). |
| S14 small fixes | Applied in part: appendix cited from the main text; split attributed to UnCRtainTS. Table 1 block and Fig. 4 intervals not done. |
| C1–C5 | Not done. |
| R1–R6 GPU runs | For the authors. Kept as `% TODO` comments and listed in `paper_kdd/README.md`. |

## Mistakes review

| Item | Decision |
|---|---|
| E1 contribution 2 | Fixed (see M1). |
| I1 nearly simultaneous pixels stated as fact | Fixed: hedged, and moved into the Ethics advice. |
| I2 snow removal asserted | Fixed: "probably". |
| I3 "region" | Fixed: the rewritten abstract no longer uses it. |
| N1 "most acquisitions" | Fixed: "many". |
| N2 NumPy versions | Fixed: the abstract now says only that the target depends on the processor. |
| N3 manifest fields | Fixed. |
| N4 patch counts | Fixed: 238 to 345 per ROI. |
| N5 appendix never cited | Fixed: cited from Sec. 3, 4 and 5. |
| N6 observed PSNR from seed means | Deferred: 0.01 dB, and it touches tables shared with the EarthVision version. |
| N7 Table 5 note | Fixed. |
| N8, N9 overfull boxes | Fixed. One `\vbox` warning remains on the last appendix page; it predates this round and nothing is visible on the page. |
| N10 `\Description` | Added to all four figures. |
| N11 bibliography | Deferred: refs.bib is shared with the CVPR build. |
| N12 "nine days", epochs 10/44 | Open, for the authors (no log in the repository). Wording changed to "Each of our final networks". |
| N13 submission build | Noted in the README: fill the URL and acknowledgments before switching the TODOs off. |

## Style and format review

76 of the 81 scripted edits were applied. The other five were skipped:
- P2 and P4: the abstract was rewritten instead.
- P14: contribution 2 was rewritten for E1.
- P30 and P39: alternatives to P38, which was applied; the advice text went into Ethics.

## Fact-check (`kdd1_factcheck.md`)

All 20 items were applied.

Errors:
- 1: tree-cover ROIs now follow the 20-patch rule ("ahead on all 5 ROIs with at least 20 such patches", p = 0.008 under both rules).
- 2: the Table 2 caption gives the seed differences for both rules (0.08 / 0.28 dB main, 0.48 / 1.16 dB best validation).

Overclaims:
- 3: the intro says "significant only for targets in another season".
- 4: the abstract restores the NumPy-version condition.
- 5: the sampler is "one candidate cause".

Other fixes:
- Land cover added to the exploratory analyses (6).
- Exact parameter counts (7).
- Fig. 1, 2 and 3 descriptions and the Fig. 2 caption (8, 9, 12, 13).
- Queensland ROI named in Ethics (10).
- The multiple-testing sentence was dropped, since Sec. 5 now covers land cover (11).
- Leakage sentence in (vi) (14).
- Recommendation (v) added to the conclusion (15).
- "April–September" replaces "growing season" (16).
- NDVI defined (17).
- LPIPS backbone restored in Sec. 5 (18).
- Consent wording (19).
- Rebuilt (20).

## Fit

- 0 overfull lines.
- REFERENCES start near the bottom of page 8, about five column lines of slack with the TODO boxes in place.
- The acknowledgment and URL TODOs were shortened; the draft generative-AI wording moved to the README.
- The three GPU-run TODOs were turned into comments so they take no space.
