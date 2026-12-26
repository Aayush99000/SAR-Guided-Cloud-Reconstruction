# Area-chair review (R3): structure, framing, clarity, format

**Paper:** "Attending Across Dates: Temporal Diffusion Bridges for SAR-Guided Cloud Removal in Satellite Time Series"
**Target:** EarthVision 2027 (CVPR kit, 8 pages excluding references)
**Read:** `paper/main.tex`, `sec/0_abstract.tex`–`sec/6_conclusion.tex`, `tables/*.tex`, `figures/method.tex`, `refs.bib`, `numbers.json`, and all 8 pages of `paper/main.pdf`, viewed as images.
**Caveats:**
- `main.pdf` (built 22:36) is older than the uncommitted edits to `sec/3_method.tex` and `sec/4_setup.tex`. The PDF still shows the red LPIPS TODO, and its byline reads "Anonymous CVPR submission".
- LPIPS values are being re-scored, so I ignored their exact values.

---

## Step 1: Format conventions from related papers

### Papers checked, and how

| # | Paper (venue) | How I checked it |
|---|---|---|
| 1 | UnCRtainTS, Ebel et al. (CVPRW / EarthVision 2023) | Fetched the arXiv HTML of 2304.05464 |
| 2 | SEN12MS-CR-TS, Ebel et al. (IEEE TGRS 2022) | Fetched the arXiv HTML of 2201.09613 |
| 3 | GLF-CR, Xu et al. (ISPRS 2022) | Fetched the ar5iv HTML of 2206.02850 |
| 4 | DiffCR, Zou et al. (IEEE TGRS 2024) | Fetched the arXiv HTML of 2308.04417 |
| 5 | DB-CR, Hu et al. (TGRS 2025; arXiv 2504.03607) | Fetched the arXiv HTML v1 |
| 6 | SeqDMs, Zhao & Jia (Remote Sensing 2023) | Fetched the MDPI page |
| 7 | Okabayashi et al., "Cross-sensor super-resolution of irregularly sampled Sentinel-2 time series" (EarthVision 2024): diffusion, S2 time series, L-TAE, perception–distortion | Fetched the arXiv HTML of 2404.16409 |
| 8 | SADER, Zhang et al. (arXiv 2602.00536, 2026; submitted to IEEE): multi-temporal diffusion, reports on SEN12MS-CR-TS (EA subset) | Fetched the arXiv HTML. I checked it as a competitor, not as a format model |
| 9 | AGFlow, Fallah et al. (arXiv 2605.27726, 2026): S1/S2 time-series flow matching | Fetched the arXiv HTML. The page states no venue; a search snippet called it a CVPR 2026 workshop paper, which I did not confirm |
| – | EMRDM, Liu et al. (CVPR 2025): mean-reverting bridge with a multi-temporal variant | Search results and abstract only |
| – | AllClear, Zhou et al. (NeurIPS 2024 Datasets & Benchmarks) | Abstract page only |
| – | DSen2-CR, Meraner et al. (ISPRS 2020) | From memory |
| – | EarthVision 2026 call for papers (grss-ieee.org) | Fetched. It asks for an "anonymous, 8-page (references excluded) submission", using the CVPR author kit, with double-blind review |

The CVF open-access index pages for EarthVision 2025 and 2026 returned HTTP 403, so I could not browse the proceedings list. The only verified EarthVision papers in the set are #1 and #7.

### What these papers share (the template)

| Element | What the papers do | Typical size |
|---|---|---|
| Abstract | Problem → gap → method in 1–2 sentences → data → 1–3 headline numbers → takeaway. No confidence intervals, no protocol detail. | 150–250 words |
| Fig. 1 on page 1–2 | Teaser in UnCRtainTS (architecture plus uncertainty map) and in Okabayashi (the task). GLF-CR opens with a large-scene example, SEN12MS-CR-TS with sample images, DB-CR and DiffCR with an overview diagram. **Every paper has something visual in its first 1–2 pages.** | ~1/3 page |
| Introduction | 4–5 paragraphs plus 3–4 contribution bullets. Bullets name the method (UnCRtainTS, DB-CR, GLF-CR, SADER, DiffCR) and say what it is, not what number it gets. | 0.75–1 page |
| Related work | 2–4 run-in paragraphs or subsections. | 0.5–0.75 page |
| Data | Its own section in the dataset and EO-centric papers: SEN12MS-CR-TS §II has a ROI world map and cloud-cover histograms; Okabayashi §4.1 has a study-area map. Method papers on a known dataset use a one-paragraph Data subsection with no map (UnCRtainTS §4.1, DB-CR IV-A, DiffCR IV-A). A map appears when the paper changes or questions the split. | 0.25–1 page |
| Method | Architecture figure plus 3–5 subsections. | 1.5–2 pages |
| Main table | PSNR, SSIM and SAM, plus MAE or RMSE. Generative papers add LPIPS or FID (DB-CR, DiffCR, SADER). **Generative papers put Params and MACs in the main table** (DB-CR Table I, DiffCR Table VI) **or in a dedicated table or plot** (SADER Table VII and its Pareto Fig. 6). UnCRtainTS gives params and GFLOPs; DiffCR gives latency against the number of steps. | |
| Ablations | One row per claimed component: GLF-CR "w/o each block"; DB-CR backbone, fusion, **with vs. without bridge training**, NFE, SDE vs. ODE; DiffCR five ablations; SADER block, loss and resampling. | |
| Results by cloud cover | Standard in cloud removal: SEN12MS-CR-TS Table V, GLF-CR Figs. 6 and 8, DB-CR Table III, SeqDMs Table 3. | |
| Results by temporal gap or sequence length | GLF-CR Table 4 (gap of 13, 25 and 72 days); Okabayashi Fig. 3 (MAE by gap); SEN12MS-CR-TS Fig. 12 (S1–S2 gap). Sequence length T = 2–5: UnCRtainTS Table 6, SEN12MS-CR-TS Table IV, SeqDMs Table 2. | |
| Trivial baselines | "Least cloudy" and "mosaicing" in SEN12MS-CR-TS Table I and SeqDMs Table 1. In SeqDMs, mosaicing has the highest PSNR. | |
| Qualitative results | 2–4 scenes, often with error maps (UnCRtainTS Fig. 4). Failure cases in DiffCR IV-E and GLF-CR Fig. 9. | |
| Limitations | Rarely a section of its own: DiffCR "IV-E Failure cases and limitations", GLF-CR "Discussion", AGFlow "Conclusion and Limitations". A short Limitations paragraph or section is accepted at CVPR. | 0.2–0.4 page |
| References | 35–79: DB-CR 40, Okabayashi 42, SEN12MS-CR-TS 49, GLF-CR 52, UnCRtainTS 77, DiffCR 79, SeqDMs 35. | |
| Code or data statement | Common: Okabayashi, DiffCR, EMRDM and SADER all give one. | 1 line |

**How the draft compares.** The draft fills about 6.6 of its 8 pages: the body ends in the middle of page 7 and the references fill page 8. It has:
- no teaser;
- no complexity numbers;
- 27 references, the fewest of any paper in the set;
- no trivial baselines;
- no analysis by temporal gap or sequence length;
- ablations that do not isolate the components it claims as novel.

The first four would fit in the unused ~1.4 pages.

---

## 1. Problem statement: can a reader say what the paper solves after the title, abstract and page 1?

**Only partly.**

- **Clear:** the paper does cloud removal for Sentinel-2 with Sentinel-1 SAR and a short series of cloudy dates, and it extends a SAR-guided bridge (DB-CR).
- **Not clear: the actual task.** A reader assumes the model removes clouds from one of the cloudy dates. In fact the target is a clear date that is not among the inputs, and at test time the inputs are the first three acquisitions of 2018 (input policy `first`, `data/sen12mscrts_dataset.py:22,286-287`). The target is the least-cloudy date anywhere in the year. So the model is asked to synthesise the surface at an unseen date, which can be days or about 11 months after the inputs. For 43% of test patches the target falls outside winter, i.e. in a different season from the January inputs. This explains the seasonal results, the importance of date conditioning and why the paste-back gate exists, yet the reader learns it only on page 4, and only implicitly (`4_setup.tex:18`).
- **Not clear: why it matters for Earth observation.** There is one clause, `1_intro.tex:5` ("monitoring crops, forests and floods"), and nothing in the abstract.
- **Not clear: what is new.** The abstract spends 4 of its 15 sentences on architecture and 9 on numbers. The two messages worth a workshop slot are buried:
  - *how* dates are fused matters as much as *having* them;
  - generation beats regression under heavy cloud but not on nearly clear inputs.
- **Two papers in one.** Paragraph 4 of the introduction is effectively a second paper: an audit of the SEN12MS-CR-TS evaluation protocol. The contribution list does not name it as such.

**The problem-statement paragraph the paper should have** (end of the introduction's first paragraph, or the start of the second):

> Cloud cover makes optical time series irregular. On any given date much of the land surface is hidden, so a user who needs a clear Sentinel-2 view at a particular date (to map a crop stage or assess a flood) must reconstruct it from other evidence. Two sources are available. Other optical dates show true reflectance, but are themselves partly cloudy and may be weeks or seasons away. Sentinel-1 SAR sees through cloud but does not measure colour. Current methods use one source well and the other poorly. Multi-temporal regressors such as U-TAE and UnCRtainTS fuse several dates but blur where the surface is hidden on most of them. SAR-guided bridge models such as DB-CR produce sharp images, but from a single date. We ask whether a SAR-guided bridge can exploit a short time series, deciding at each pixel which date to trust, and under which cloud conditions this beats regression. Answering that on SEN12MS-CR-TS needs a leakage-free protocol. We therefore keep the target date out of the inputs, re-run released baselines on identical samples, and measure uncertainty across test ROIs rather than patches.

---

## 2. Title and abstract

**The title is accurate in its parts but misleading as a whole.**

- **"Diffusion" bridges.** The bridge is deterministic: "no added noise" (`3_method.tex:38`), "noise-free relative" (`:40`). One step is as good as three (`5_results.tex:159-164`), and the one-step model is "a direct regression of x0 from the composite" (`3_method.tex:50`). A reviewer who reads the title and then §5.4 will feel misled. "Bridge" is defensible; "diffusion" is not.
- **"Attending Across Dates"** is catchy but vague.
- **"Satellite Time Series"** oversells T = 3.

**Alternative titles:**
1. *Which Date to Trust? Cloud-Aware Temporal Attention for SAR-Guided Cloud Removal in Sentinel-1/2 Time Series*
2. *Beyond a Single Cloudy Date: Temporal Fusion for SAR-Guided Bridge Models, Evaluated under a Leak-Free SEN12MS-CR-TS Protocol*
3. *Fusing Cloudy Dates and SAR in One Pass: A Temporal Bridge Model for Cloud Removal in Short Sentinel-2 Time Series*

**Problems with the current abstract (234 words; `0_abstract.tex`):**
- It contains 9 numbers and 2 confidence intervals. The intervals are selective: the significant paste-back interval on the clean ROIs is given, while the non-significant +1.25 dB has none (`:12`).
- It claims an LPIPS gain (`:13`) without saying that the model is trained with an LPIPS loss.
- It implies a baseline-leak story (`:11-12`) that is probably wrong (see P0-1 below).
- It ends on "One sampling step is as accurate as three" (`:16`). That reads as a weakness of a "diffusion" paper rather than as a strength.

**Proposed abstract (about 200 words; LPIPS values are placeholders until the re-scoring is done):**

> Optical satellite time series are interrupted by cloud, and the dates users need are often the hidden ones. Existing methods either regress a clear image from several cloudy dates, which blurs under heavy cloud, or synthesise one from a single date guided by cloud-penetrating Sentinel-1 SAR, which ignores the rest of the series. We give a SAR-guided bridge model access to a short Sentinel-1/2 time series. A shared encoder reads each date with its cloud mask, SAR and offset from the target date. Masked per-pixel attention, biased by each date's local clear fraction and with a null token for pixels hidden on every date, fuses the dates at three scales. We evaluate on SEN12MS-CR-TS (four 10 m bands, three input dates) under a protocol that keeps the target date out of the inputs and re-runs released baselines on identical samples. Temporal fusion improves the same model fed a single composite by 1.76 dB PSNR (95% CI 1.22–2.29) on every test ROI, and stacking the dates as channels recovers only half of that gain. Against UnCRtainTS, PSNR is tied overall, LPIPS is lower [update], and the lead reaches 2.1 dB when inputs are more than 90% cloudy. On nearly clear inputs regression still wins, and a date-gated paste-back of clear pixels recovers most of that gap. The model runs in a single forward pass.

---

## 3. Structure compared with the template: proposed outline and page budget

**What is missing, misplaced or over-long:**
- **Missing:**
  - teaser figure;
  - complexity reporting (params, MACs, time);
  - a Data/Protocol section that matches the weight the paper puts on its protocol;
  - trivial baselines;
  - analysis by temporal gap and by sequence length;
  - component ablations;
  - a code/data statement.
- **Misplaced:** the protocol audit is split across `1_intro.tex:22-28`, `4_setup.tex:14-34` and `5_results.tex:50-58`. A reader cannot find "the protocol" in one place.
- **Over-long:**
  - the Results prose (1,285 words), which is mostly numbers repeated from tables;
  - the Denoiser paragraph (`3_method.tex:56-65`), whose widths and block counts belong in Implementation;
  - "Region and season" (`5_results.tex:87-92`), whose PSNR numbers appear in no table.
- **Too short:** Related work (about 290 words, below every paper in the set).

**Proposed outline (8.0 pages excluding references):**

| § | Section | Content | Pages |
|---|---|---|---|
| – | Title, abstract | As in §2 above | 0.35 |
| 1 | Introduction | Problem paragraph (§1 above); gap; idea; protocol in one paragraph; 3 contributions. **Fig. 1 teaser.** | 0.9 + 0.35 teaser |
| 2 | Related work | (a) SAR–optical cloud removal; (b) multi-temporal cloud removal, adding U-TILISE, CTGAN/Sen2_MTC, PMAA, EMRDM-MT, SADER, AllClear; (c) bridges, flow matching and diffusion for cloud removal (DiffCR, DB-CR, EMRDM, SeqDMs); (d) temporal attention for satellite image time series (PSE-TAE, L-TAE/U-TAE, TSViT; Okabayashi EV2024 for diffusion with L-TAE and the perception–distortion trade-off in S2 series). | 0.6 |
| 3 | **Data and evaluation protocol** (new; merges `4_setup.tex:4-41` with `1_intro.tex:22-28`) | Dataset; **Fig. 2: ROI world map** (train, val, test, plus the 3 test ROIs with copies under `train/`); date sampling for train and test, **stated as a task**; target-among-inputs issue; duplicated tiles; **reproduction check table** (published vs. re-scored, 13 bands); metrics; ROI bootstrap. | 0.8 |
| 4 | Method | Problem setup; composite and bridge; denoiser (say plainly that it adopts DB-CR's two-branch NAFBlock and SAR fusion design; details go to §5.1); temporal fusion; loss; paste-back. Architecture figure. | 1.5 |
| 5 | Experiments | | 3.2 |
| 5.1 | Implementation | Short | 0.2 |
| 5.2 | Main comparison | Table with **Params, GMACs, ms/patch**, ΔPSNR vs. UnCRtainTS [CI], and **trivial baselines** (composite x1, least-cloudy input) | 0.6 |
| 5.3 | Qualitative | Add a single-composite column, zoom crops, error maps, and the selection rule | 0.6 |
| 5.4 | Where it helps | Cloud cover; **input–target gap**; per-ROI view (map or scatter) | 0.7 |
| 5.5 | Ablations | Existing ladder plus cloud bias, null token, 1 vs. 3 scales, **bridge vs. direct regression**, loss weighting, LPIPS term | 0.6 |
| 5.6 | Inference options | Steps and paste-back merged into one column-width table; optional T = 2/4/5 at test time | 0.5 |
| 6 | Discussion and limitations | Grouped, see item 20 of §7 | 0.35 |
| 7 | Conclusion | 4–5 sentences, plus a code and sample-list statement | 0.15 |
| | **Total** | | **≈ 8.0** |

The method could stay in front of the data section if you prefer CVPR order. In that case keep the protocol as its own section, "Evaluation protocol", rather than a paragraph inside Setup.

---

## 4. Figures and tables

**Each existing item:**

| Item | Verdict |
|---|---|
| **Fig. 1, method** (`figures/method.tex`, page 3) | Clear and well organised, and the N/S/T legend helps. Problems: (a) `\tiny` text is barely legible at print size; (b) the arrow into the composite comes only from t3 (`method.tex:34`, `in2.south east`), which suggests the composite uses one date; (c) the legend box takes about 20% of the width, so move its text into the caption; (d) "3 sampler steps (1 is nearly as good)" weakens the figure, so drop it. |
| **Fig. 2, qualitative** (page 5) | Works well. Issues: (a) the selection rule is not stated. The examples are hand-picked (`scripts/paper_qualitative.py:25`, indices 1364, 3406, 12, 393) and three of the four are large wins, while the per-patch PSNR win rate is 52%. Say how they were chosen, and put random examples per cloud bin in the supplement. (b) Add the **single-composite bridge** column, since temporal fusion is your controlled claim. (c) Add zoom crops or error maps (UnCRtainTS Fig. 4 has error maps). (d) Say which date's SAR is shown and which checkpoint produced "Ours"; the script uses seed 1, epoch 100. |
| **Fig. 3, stratified** (page 7, full width) | (a) is the most informative plot in the paper. Problems: the 70–90% bin (+0.0 dB) is never discussed in the text, although the abstract says "gains are largest under the heaviest cloud". (b) LPIPS by continent is low-value: it shows only 5 groups, uses "region" for continent, LPIPS is being re-scored, and the Americas bar is near zero for both methods. Replace (b) with ΔPSNR by input–target gap, or with a per-ROI scatter or map, and make the figure column width. |
| **Table 1, main** | Good choice of controlled rows. Problems: (a) no Params, MACs or time; (b) no CI column, even though CIs are the paper's strength; (c) "± is half the difference between two seeds" is unusual, so say "range/2 over 2 seeds" or show both seeds; (d) the "UnCRtainTS protocol" header suggests their exact protocol, but it is your re-implementation and gives about 1.1 dB higher scores than the published numbers; (e) the paste-back row is bolded as if it were a method; put it in a "post-processing" group; (f) no trivial baselines (composite x1, least-cloudy input). |
| **Table 2, ablation** (full width, 5 rows) | Shows a clean "fusion matters" result. Problems: (a) the internal name "(v1)" remains; (b) "Each row changes one thing" is not true of the "stacked" row, which adds dates, masks, offsets and target day of year at once; (c) the full model uses a different checkpoint (epoch 60 vs. 100); (d) it does not test the three things `2_related.tex:15` says distinguish the method from U-TAE: per-pixel attention at three scales, the cloud-cover bias and the null token. Drop the "UnCRtainTS prot." column and set the table at column width. |
| **Tables 3 and 4, steps and paste-back** | Both are fine. Merge them into one column-width "inference options" table, or move the full paste-back sweep to the supplement and keep the D ∈ {off, 30, ∞} rows. |
| `tables/stratified.tex` | Generated but never shown. That is fine, but the cloud-bin numbers quoted in §5.2 should come from a table or figure the reader can see. |

**Missing items, in priority order:**
1. **Complexity**, as columns in Table 1 or a small table: Params, GMACs per 256² patch, ms per patch at 1 and 3 steps on a V100.
   - The fetched UnCRtainTS paper gives about 0.5 M parameters for UnCRtainTS and about 1.2 M for U-TAE.
   - The draft's model has 129.4 M (`3_method.tex:65`), about 260 times more.
   - Reviewers will attribute the gains to capacity unless you show this and point to the same-size single-composite control.
   - Inference time is also an open TODO (`4_setup.tex:54`).
2. **Teaser (Fig. 1).** For example, one heavy-cloud scene (three cloudy dates + SAR → UnCRtainTS / single-composite / ours / target) next to the ΔPSNR-by-cloud-cover curve. `preamble.tex:8` already loads `cuted` for a two-column teaser.
3. **ROI world map** (column width): train, val and test ROIs, with the 3 duplicated ROIs ringed. If space is short, colour the test markers by per-ROI ΔPSNR, which replaces Fig. 3b.
4. **Input–target gap**: a histogram plus ΔPSNR by gap bin (as in GLF-CR Table 4 and Okabayashi Fig. 3). Without it the season paragraph cannot be interpreted.
5. **Reproduction-check mini-table**: published vs. re-scored 13-band PSNR for UnCRtainTS (27.84 vs. 28.98) and U-TAE (27.05 vs. 27.54).

**Captions and references.** Every figure and table is referenced in the text (`fig:method`, `fig:qual`, `fig:strat`, `tab:main`, `tab:ablation`, `tab:steps`, `tab:paste`). Most captions stand alone. The Table 1 caption is overloaded: six sentences, mixing protocol and the LPIPS caveat. Move the protocol detail to §3 and keep a pointer.

---

## 5. Writing: clarity, consistency, unsupported claims

**Style.** One short declarative sentence per line, with few connectives ("Two sources of evidence help.", `1_intro.tex:6`). It is precise but reads like notes, and the Results section reads like a list of numbers. Add a topic sentence that states the finding at the start of each results paragraph, then give at most 2–3 numbers, and leave the rest to the tables.

**Inconsistencies and accuracy problems:**

| # | Location | Problem |
|---|---|---|
| W1 | `4_setup.tex:33`, `5_results.tex:54-55`, `1_intro.tex:25`, `0_abstract.tex:11-12`, `6_conclusion.tex:18` | The text says UnCRtainTS's released weights were "presumably trained on the released `train` directory, including the three duplicated test ROIs", and that "the pattern is … what training on the duplicated ROIs would produce". The project's own code says the opposite. `data/sen12mscrts_dataset.py:73-76` reads "Official splits, as hard-coded in the UnCRtainTS loader", and commit 8ce8c92 says the leak came from **your** loader globbing `train/`. If the UnCRtainTS train list excludes these tiles, the insinuation is wrong. It would also be read by authors who are regulars at EarthVision. The "pattern" argument is weak as well: in the seed-1 per-patch CSV, the three ROIs have mean input cover 0.58 (clean ROIs 0.61), with **no** patches ≤10% cover, so the gap is not explained by clear inputs either. **Highest priority.** |
| W2 | Title, `0_abstract.tex:4`, `1_intro.tex:11-12`, `5_results.tex:84-85` vs. `3_method.tex:50`, `5_results.tex:162-164`, `6_conclusion.tex:9` | The paper motivates itself with "generative models avoid [blur]" and explains its results by "a generator commits to a plausible surface". It also shows that the one-step model, a direct regression with an L1+LPIPS loss, is as good as three steps. Without a control (same network trained only at t = 1, as in DB-CR Table IV), the generative explanation is unsupported. `5_results.tex:85` also contradicts the cited theory: Blau & Michaeli predict that committing to a sample *loses* PSNR. |
| W3 | `0_abstract.tex:14`, `6_conclusion.tex:19` vs. `tables/stratified.tex:5` | "Gains are largest under the heaviest cloud". True for >90%, but at 70–90% the gain is +0.0 dB (28.62 vs. 28.66), and the text never mentions that bin. |
| W4 | `1_intro.tex:24` ("exactly on 32%") vs. `4_setup.tex:22` ("at least 32%") | The two passages disagree, and the project notes say 31% (paste-back analysis). The figure is not in `numbers.json`, although `paper/README.md:13` says all numbers come from it. |
| W5 | "region" used for ROI (`0_abstract.tex:9,11`; `1_intro.tex:32-33`; `6_conclusion.tex:18`) **and** for continent (Fig. 3b title, `5_results.tex:72,87`) | Use "ROI" (or "test site") for the 13 and "continent" for the 5 groups. |
| W6 | Table 1 "Bridge, single composite" vs. Table 2 "Single composite (v1)" | One baseline, two names, plus an internal tag. Name it once, e.g. "single-composite bridge (DB-CR-style)". Also give *your* method a name; every comparator does. |
| W7 | `1_intro.tex:10-11` | STGAN is a GAN, so "They are trained to regress the clear image" is wrong for it. |
| W8 | `4_setup.tex:31-32` | "Our test samples are therefore easier than those behind the published numbers." Under which sampling? Say that it is your re-implementation of their sampler, that the 1.1 dB discrepancy is unresolved, and what you checked (cloud-mask parameters, date lists). |
| W9 | `4_setup.tex:15-16` vs. `:18` | Training inputs have 10–100% cloud; test inputs have 0–100%. The model has never seen nearly clear inputs, a plausible cause of the −2.8 dB at ≤10%. The text explains that loss only through perception–distortion theory (`5_results.tex:82-85`). State the shift, or retrain with 0–100%. |
| W10 | `2_related.tex:22` | "None of these bridge models fuses a time series with per-date cloud masks." EMRDM (CVPR 2025) has a multi-temporal bridge-like variant, and SADER (2026) is a multi-temporal mean-reverting diffusion model with a cloud-aware loss that reports on SEN12MS-CR-TS. Neither is cited. Qualify the claim and position against both. |
| W11 | `2_related.tex:5` | "DSen2-CR … It introduced the global SEN12MS-CR benchmark [Ebel 2021]". The citation does not match the subject of the sentence. Rephrase as "DSen2-CR [..] and the SEN12MS-CR benchmark [..]". |
| W12 | `0_abstract.tex:13`, `1_intro.tex:33` | LPIPS gains are claimed without the LPIPS-loss caveat, which appears only in `5_results.tex:60-63` and in Limitations. |
| W13 | `4_setup.tex:7` | "official split of 35 training, 5 validation and 13 test ROIs". SEN12MS-CR-TS defines 40 training and 13 test ROIs; the 5 validation ROIs are held out in the UnCRtainTS code. Say so. |
| W14 | `4_setup.tex:12` | s2cloudless is not cited. SAM has no citation (Kruse et al. 1993). |
| W15 | `5_results.tex:91` | "autumn (25.86 against 24.66)" rests on 103 patches (2.8%). Give the n. |
| W16 | `paper/README.md:3` | Says "8 pages including references". The EarthVision call for papers says 8 pages **excluding** references, so the draft leaves about 1.4 pages unused. |

---

## 6. "Why is this included?" and "Why is this not included?"

**Why is this included?**
1. **Vision Mamba bottleneck** (`3_method.tex:63`): it is not ablated, adds an unusual dependency and is not in DB-CR as described. Either justify it (inherited from your single-date model?) or say "inherited, not tuned".
2. **Target day-of-year conditioning** is in the model, the contribution bullet (`1_intro.tex:32`) and the conclusion, but the ablation says it is not significant (`5_results.tex:122-123`). Keep it in the model, but remove it from the contribution claims.
3. **Paste-back** appears in the abstract, the main table (bolded) and the headline clean-ROI claim, yet its test gain is +0.19 dB [−0.41, +0.95], and it lowers SSIM and raises LPIPS. The only significant PSNR win over UnCRtainTS (+1.53 [+0.23, +2.96]) needs **two** choices made after the fact: the clean subset and paste-back. Reviewers will notice. Present it as a practical option, not a headline.
4. **"UnCRtainTS protocol" column.** If the protocol is flawed, why report it? There is a good answer: it links your numbers to the literature. Say that explicitly.
5. **"UnCRtainTS, L2" row.** What does it tell the reader? One sentence, or drop it.
6. **Region and season PSNR numbers in prose with no table** (`5_results.tex:89-92`): move them to a table or to the supplement.
7. **A 129 M-parameter backbone when the temporal branch is 1.4 M.** Did you try a smaller backbone? This is what reviewers will ask once complexity is reported.
8. **Validation with 5 steps, test with 3** (`4_setup.tex:49`): why?
9. **The 0.8/0.2 cloud-weighted loss** (`3_method.tex:97-107`) is presented as a design choice with no evidence. Your uniform-loss temporal run (official split, seed 42) scored 28.94 dB against 29.10 for α = 0.8. The checkpoints differ (epochs 34 vs. 60), so this is not a clean comparison. Say in one sentence that the weighting is not a source of the gain.

**Why is this not included?**
1. **Complexity and runtime**, which the template requires (see §4).
2. **Bridge training vs. direct regression** with the same network and loss: the only way to support "bridge" or "generative".
3. **Ablations of the components claimed as novel**: the cloud-cover logit bias, the null token, and 1 vs. 3 fusion scales.
4. **Trivial baselines**: the composite x1 itself and the least-cloudy input. They cost nothing and are standard (SEN12MS-CR-TS, SeqDMs). The composite is also the bridge's starting point, so readers will want to know how much the network adds to it.
5. **Analysis by input–target gap**, and an explicit statement that test inputs are early-2018 acquisitions.
6. **Sequence length**: T = 2, 4, 5 at test time with no retraining, since attention over dates handles any T. This is standard (UnCRtainTS Table 6, SeqDMs Table 2) and cheap.
7. **Recent multi-temporal diffusion competitors** (EMRDM-MT, SADER). Compare, or explain why not (different subset, bands or SAR use; code availability).
8. **13-band results**, or at least why 4 bands: the SEN12MS-CR-TS leaderboard asks for all bands. A justification in §3, and "four 10 m bands" in the abstract, would pre-empt the question.
9. **Downstream or EO-relevant evaluation**: NDVI error, per-band RMSE, or the WorldCover land-cover "judge" analysis already in the repo. EarthVision reviewers ask "is it useful?".
10. **Target-date SAR**: operationally, SAR at the target date is available. You have this experiment (memory notes: the gain vanishes on clean ROIs). One sentence answers the obvious question.
11. **Confidence intervals by cloud bin**: the main stratified claim rests on point estimates.
12. **A code, sample-list and duplicate-hash statement.** Since the paper argues about protocol, release the exact (patch, input dates, target date) lists.

---

## 7. Concrete edits in priority order

**P0: fix before anything else (accuracy or credibility)**

1. **Baseline-leak insinuation** (W1). First check UnCRtainTS's hard-coded train list.
   - If the list excludes the three tiles:
     - Replace `4_setup.tex:33-34` with:
       > "The UnCRtainTS code draws tiles from hard-coded split lists [cite file], so its released weights should not have seen these copies; any pipeline that reads the whole `train` directory, as ours originally did, does. As a robustness check we also report the 3,000 patches of the 10 ROIs without copies."
     - Replace `5_results.tex:50-55` with:
       > "On the three ROIs with copies in the training archive (716 patches) UnCRtainTS leads by 2.5 dB. Their input cloud cover is typical (mean 58% vs. 61%), and we cannot attribute the gap. On the other ten ROIs our model leads by +1.25 dB [−0.70, +3.34], and by +1.53 dB [+0.23, +2.96] with paste-back."
     - Remove the clean-ROI sentences from the abstract (`:11-12`).
     - Change `6_conclusion.tex:18` to "…ties UnCRtainTS in PSNR, with a non-significant lead on the ten ROIs without training copies".
   - If the list does include them, say so with the file and line.
2. **Diffusion or generative framing** (W2). Either:
   - (a) add the direct-regression control. This is preferred: one more training run, which turns a weakness into a finding. Or:
   - (b) reframe throughout:
     - Title: drop "Diffusion".
     - `1_intro.tex:11-14`: "…they tend to predict the mean of the plausible images, which looks blurry. DB-CR [..] instead trains a cloudy-to-clear bridge with attention-based SAR fusion and produces sharp single-date reconstructions."
     - `5_results.tex:82-85` → "When an input shows the surface, copying it is the best PSNR strategy, and UnCRtainTS passes such pixels through almost unchanged. Our model re-synthesises every pixel and pays for small colour and brightness shifts. Its training inputs also never contain dates with under 10% cloud (§3). When nothing is visible, per-pixel attention over SAR and partial views gives it more usable evidence, and it wins in PSNR as well as LPIPS."
3. **Complexity**: add Params, GMACs and ms/patch to Table 1, and resolve the TODO at `4_setup.tex:54`.
4. **Mixed checkpoints** (`4_setup.tex:50-53`): retrain seed 42 to epoch 100 as planned. Otherwise report seed 1 as primary and seed 42 as a supplementary check.

**P1: framing and structure**

5. **Abstract**: replace with the version in §2.
6. **Problem paragraph**: insert the §1 paragraph after `1_intro.tex:5`.
7. **Contributions** (`1_intro.tex:30-35`), replace with:
   > - **[Name]**, a SAR-guided bridge model that fuses a short Sentinel-1/2 series by masked per-pixel attention over dates, biased by local clear fraction and with a null token for pixels cloudy on every date. Date features are computed once, and the model runs in one forward pass.
   > - **A leak-free evaluation of SEN12MS-CR-TS**: the target is excluded from the inputs, released baselines are re-run on identical samples, CIs are bootstrapped over ROIs, and we document test tiles duplicated in the training archive. We release the sample lists.
   > - **An analysis of when temporal fusion and generation help**: how dates are fused matters as much as having them (+0.8 dB over channel stacking); our model leads under heavy cloud while regression wins on nearly clear inputs; and a date-gated paste-back closes most of that gap.
8. **Move the protocol into its own section 3** (per the outline): merge `1_intro.tex:22-28` (shortened to 3 sentences), `4_setup.tex:4-41`, and the reproduction-check numbers.
9. **State the task in `3_method.tex:17-22` and `4_setup.tex:18`**, adding:
   > "At test time the inputs are the first three acquisitions of 2018 (the UnCRtainTS fixed sampler) and the target is the least-cloudy remaining date, so the target can lie days to eleven months from the inputs (median X days, Fig. Y). 57% of targets fall in winter."
10. **Add the train/test input-cover shift** after `4_setup.tex:16`:
    > "Training inputs therefore never include nearly clear dates, whereas test inputs can; §5.4 shows the consequence."
11. **Figures**: add the teaser (Fig. 1), the ROI map, and the gap analysis. Replace Fig. 3b. Make Fig. 3 column width.
12. **Related work**: add EMRDM, SADER, U-TILISE, CTGAN/Sen2_MTC, PMAA, AllClear, L-TAE, TSViT, Okabayashi EV2024, s2cloudless and SAM; qualify `2_related.tex:22`; fix `2_related.tex:5`. Aim for 40–50 references.
13. **Ablations**: add the cloud bias, the null token and 1 vs. 3 scales. If that is not possible, change `2_related.tex:15` from "differs … in three ways" to "makes three design choices, which we do not ablate individually".

**P2: tables, figures, wording**

14. **Table 1**:
    - add the ΔPSNR vs. UnCRtainTS [CI] column and trivial-baseline rows;
    - rename the last column "UnCRtainTS-style sampling (target may be an input; our re-implementation)";
    - put paste-back in a "post-processing" group without bold;
    - define ± as half the range of two seeds.
15. **Table 2**: rename "(v1)"; reword the caption from "Each row changes one thing relative to the row above" to "Rows add components cumulatively"; drop the "UnCRtainTS prot." column; set it at column width.
16. **Merge Tables 3 and 4** into one column-width table.
17. **Fig. 2 caption**: add "Examples were selected from the >90% cover bin [or: by hand] from the seed-1, epoch-100 model; SAR shown is from input date k". Add the single-composite column.
18. **Fig. 1**: draw composite arrows from all three dates, remove the "3 sampler steps…" label, enlarge the `\tiny` text, and move the legend into the caption.
19. **Terminology**: ROI vs. continent (W5); one name for the baseline (W6); name the method; fix STGAN (W7); "32%" (W4), generated by `paper_tables.py`.

**P3: polish**

20. **Limitations** (`6_conclusion.tex:3-11`): regroup into three items: (i) evaluation scope, (ii) model, (iii) data quality. Add:
    - s2cloudless does not detect cloud shadows, which affects both the masks and paste-back;
    - S1 and S2 acquisitions are a few days apart;
    - 5 validation ROIs are unrepresentative (paste-back replaces 69% of pixels on val vs. 24% on test);
    - only 13 bootstrap clusters;
    - hand-picked qualitative examples.
21. **Code statement**: add an anonymised code link and a line on sample lists.
22. `paper/README.md:3`: change to "8 pages excluding references".
23. Rebuild the PDF. It is stale: it shows the LPIPS TODO and "Anonymous CVPR submission". Check the header against the EarthVision 2027 kit when it is released.

---

## 8. Rating (presentation, EarthVision)

**Current: Borderline, leaning weak reject on presentation.**

**Strengths:**
- unusually careful statistics: ROI bootstrap, paired CIs, two seeds, honest negative results on day-of-year conditioning and on sampling steps;
- a well-controlled main claim (same backbone with and without temporal fusion, +1.76 dB on 13/13 ROIs);
- a protocol finding the community should hear;
- a clean method figure.

**Weaknesses:**
- the baseline-leak insinuation contradicts the project's own code;
- the title and introduction promise a diffusion or generative model, and the results show a one-pass regressor without the control that would separate the two;
- no complexity numbers for a model 260 times larger than its baseline;
- the task (synthesis at an unseen date, up to 11 months away, from three early-January dates) is never stated;
- no ablation of the components claimed as novel;
- thin related work that misses the two closest 2025–26 competitors;
- 1.4 pages of the page budget unused.

**What would raise it:**
- **To weak accept:** fix P0 items 1–4 and P1 items 5–12. These are mostly writing and restructuring, plus one complexity measurement.
- **To accept:** also the direct-regression control and the cloud-bias and null-token ablations (P0-2a, P1-13), the input–target gap analysis, and test-time T = 2/4/5. These turn the paper from "DB-CR + U-TAE-style attention" into a paper with a clear finding about *when* and *why* temporal SAR-guided bridges help.
