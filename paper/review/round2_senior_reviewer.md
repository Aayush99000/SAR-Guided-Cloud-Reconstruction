# Round-2 review: senior EarthVision reviewer (optical/SAR remote sensing)

**Paper:** "Which Date to Trust? Cloud-Aware Temporal Attention for SAR–Optical Cloud Removal, and What SEN12MS-CR-TS Measures"

**What I read and checked:**
- the meta-review and all three round-1 reviews;
- every source file in `paper/sec/`, `paper/tables/` and `figures/method.tex`, plus `numbers.json`;
- the compiled PDF, rendered page by page;
- `results/protocol/test_manifest.csv` and the per-patch CSVs behind Tables 1–3.

**How I checked the numbers.** I recomputed the statistics the paper does not report: per-ROI sign-flip tests and leave-one-ROI-out ranges for the subsets the paper stratifies by, the best-validation fusion gain per ROI, and the europa/20 breakdown. All of it was read-only; my scripts are in the session scratchpad. Every number the paper does quote matches `numbers.json`.

**Not judged, as instructed:**
- LPIPS values, pending the re-score;
- the two trivial-baseline rows, pending;
- the UNCHECKED bib entries;
- the deferred `\TODO` experiments: seed-42 retrain, t≡1 control, SAR probe, UnCRtainTS retrain, timing/FLOPs. I raise them only where the text claims something they would be needed to support.

Line numbers below are source lines, `file:line`.

---

## Summary

The paper does two things. The first is a method: a shared per-date encoder plus per-pixel attention over three cloudy Sentinel-2 dates, with the logits biased by each date's local clear fraction and a learned null token. This is added to a 128 M-parameter SAR–optical restoration network that otherwise sees one cloud-aware composite. The second is an audit of the SEN12MS-CR-TS test protocol, with five findings:
- the target is one of the inputs on 32% of test patches;
- tied targets are broken by a CPU-dependent sort;
- all inputs come from January–February;
- three test ROIs are duplicated in the training archive;
- published numbers are not reproduced by re-scoring the released weights.

The authors then re-run the released UnCRtainTS and U-TAE weights on identical frozen samples and stratify by temporal gap and never-observed share. The main findings:
- Under the paper's main checkpoint rule, temporal fusion adds +1.76 dB over the composite network on all 13 ROIs. My recomputation confirms this.
- Overall, the model ties UnCRtainTS.
- It leads clearly when the target is more than 60 days from every input. This survives a per-ROI test I ran: 7 of 11 ROIs, sign-flip p = 0.043, leave-one-ROI-out +2.28 to +3.57 dB.

The revision is a large improvement. The diffusion framing is gone, the bridge is described honestly, and the protocol section is the most useful thing in the paper. What remains is mostly **calibration**:
- the abstract, introduction and discussion still claim more than the results section shows: robustness to checkpoint rule, a "ranking flip" near in time, and mechanisms attributed to SAR and the target date;
- the fusion headline is not information-matched, which is the same objection the paper raises against the UnCRtainTS comparison;
- one ROI that carries the overall tie is still undiagnosed, and my numbers say its failure is not seasonal.

Most fixes are text changes plus a few hours of analysis on existing outputs. The page budget is full (the conclusion ends on page 8), so every addition needs a matching cut. I suggest cuts below.

## Problem solved

**What the paper solves.** It answers two questions.
1. Should a SAR–optical cloud-removal network see the individual cloudy dates and weigh them per pixel, or one pre-merged composite?
2. What does the standard SEN12MS-CR-TS test protocol actually measure?

Behind both is the user's task: reconstruct a clear Sentinel-2 image at a known date from three cloudy acquisitions and their Sentinel-1.

**Is it stated clearly?** Mostly. Abstract sentence 2 and intro lines 13–15 state the two questions plainly, and Sec. 4.1 states the task precisely. What is missing from the abstract:
- **The task itself.** One sentence would do: three cloudy dates plus their S1 in, a clear image at a different, known date out, with the target date's own S1 not used.
- **"Four 10 m bands".** This is essential. Readers will compare the numbers with the 13-band leaderboard.

**Does the EarthVision community care?** Yes. S1/S2 cloud removal is a staple topic at EarthVision, and SEN12MS-CR-TS is its reference time-series benchmark. The audit is the most reusable part of the paper:
- target leakage into the inputs;
- CPU-dependent target selection;
- a benchmark that silently mixes gap filling with seasonal prediction.

The audit should lead the abstract's results, not follow the method.

## Strengths

1. **Baselines are re-run on identical, frozen samples, and the frozen dates are released.** This is rare and is exactly what the benchmark lacks.
2. **The protocol audit is concrete and verified.** I checked against the manifest:
   - 85% of patches have tied zero-cloud targets;
   - on the 32% of patches where the target is one of the first three dates, the inputs shift past it;
   - the 60-day split puts 34% of patches in the "far" class.

   One result in the authors' favour that they do not state: **the far/near split does not depend on the tie-break**. The frozen targets differ from the "earliest tied date" rule on 27% of patches, yet the far share is 34% under both rules (my approximate recomputation from the manifest). That makes findings (ii) and (iii) independent; say so.
3. **ROI-level statistics.** The paper uses a ROI bootstrap, sign-flip p-values, a per-ROI table and a leave-one-ROI-out range. This is well above the EarthVision norm.
4. **Honest negatives, and an honest bridge section.**
   - The x₀-recoverability argument (`4_method.tex:47–52`) is correct and clearly written.
   - One sampling step equals three.
   - Paste-back is not significant on test, and the D = 15 gate was found post hoc and is reported as such.
   - The target-DOY ablation is called null.
   - LPIPS is flagged as part of the loss.
5. **The fusion gain over the composite network is real under the main rule.** It holds on 13 of 13 ROIs, with a leave-one-ROI-out range of +1.62 to +1.87 dB (my computation). It is similar on observed and never-observed pixels and on near and far targets.
6. **Useful discussion.** The "What SEN12MS-CR-TS measures" recommendations (`7_conclusion.tex:4–7`) and the "Implications for use" paragraph are the kind of guidance EarthVision readers want.

---

## Major issues

### M1. The fusion headline overstates robustness to the checkpoint rule
**Where:** `0_abstract.tex:5`, `1_intro.tex:26`, `7_conclusion.tex:25`.

The abstract says "+1.8 dB … on all 13 test regions, under every checkpoint rule we tried", and the intro says "for both seeds and either checkpoint rule". The results section (`6_results.tex:44`) itself reports +1.04 dB when both seeds use best-validation checkpoints. My recomputation from the per-patch CSVs:

| Rule | Gain | ROIs ahead | Sign-flip p |
|---|---|---|---|
| Main (seed 42 best-val epochs 60/94, seed 1 epoch 100) | +1.76 | 13/13 | 0.0002 |
| Best-val, both seeds | +1.04 | **12/13** (min −0.50) | 0.0005 |
| Seed 1 best-val only (epoch 10 vs 44) | **+0.22** | 8/13 (min −2.61) | 0.50 |

So "1.8 dB under every rule" is false, and "all 13 ROIs under every rule" is false. The defence is legitimate but must be stated: seed 1's validation PSNR peaks at epoch 10, so best-val is a broken selector, not a credible alternative rule.

Separately, the meta-review promised the α = 0.5 run as a robustness check (+1.71 dB [1.12, 2.30], in `numbers.json` as `alpha05_gain`). It is not in the paper.

**Fix:**
- In the abstract, write "+1.8 dB (95% interval 1.2–2.3) on all 13 test ROIs; +1.0 dB if both seeds use best-validation checkpoints".
- Make the same change in the intro bullet and the conclusion.
- In `5_setup.tex:40` or `6_results.tex:44`, add one sentence: the seed-1 temporal best-val checkpoint is epoch 10, which is why the authors do not treat best-val as a credible rule.
- Add the α = 0.5 replicate to `6_results.tex:44` in one clause.

### M2. The fusion gain is not information-matched, and the paper does not apply its own asymmetry caveat to it
**Where:** `0_abstract.tex:5` ("the same network fed a composite"), `6_results.tex:41` ("Giving the network the individual dates raises PSNR"), `1_intro.tex:26`.

The single-composite network is not told the target date: `configs/sen12mscrts.yaml` inherits `date_conditioning: false`, and it has no Δd. The temporal network gets Δd_k and doy* in φ, and doy* in e. The +1.76 dB therefore bundles two things: per-date access, and target-date information. The paper rightly discounts its far-target win over UnCRtainTS for exactly this reason (`6_results.tex:84–85`), but not its own headline.

The paper already has the evidence to defend the claim:
- The gain is +1.91 dB on near targets (≤ 60 d), where the target date matters least.
- The information-matched comparison is attention vs. stacked channels: +1.10 dB, since both know the target date.

**Fix:**
- In Sec. 5 (Baselines) or the Table 3 caption, state that the single-composite network receives no date information.
- Reword "the same network fed a composite" to "the same backbone fed a composite (and not told the target date)".
- Add one sentence in `6_results.tex:43` citing the near-target gain and the attention-vs-stacking gain as the information-controlled evidence.
- If you want a clean number, the stacked → attention step is it.

### M3. Secondary claims exceed the paper's own statistical safeguard
**Where:**
- `0_abstract.tex:8` ("trails where a nearly simultaneous input already shows the surface");
- `1_intro.tex:28` ("better … on never-observed pixels, and worse where a nearly simultaneous input…");
- `6_results.tex:50`, `:83`, `:89–93`;
- `7_conclusion.tex:6` ("a 0.6 M-parameter regressor wins near in time").

`5_setup.tex:26` says the ROI bootstrap "can be optimistic, so … we also give … an exact two-sided sign-flip p-value". The stratified claims get only the bootstrap. Applying the paper's own test (my computation, per-ROI means, exact sign-flip):

| Claim | Δ vs. UnCRtainTS | ROIs ahead | p | Comment |
|---|---|---|---|---|
| Far targets (> 60 d) | +3.19 | 7/11 | **0.043** | LOO +2.28..+3.57; **supported**, report it |
| Near targets (≤ 60 d) | −0.85 | 5/13 | 0.89 | median −0.20; driven by africa/32 (−5.0), america/132 (−4.6), asiaEast/139 (−3.0) |
| Fully observed patches | −2.88 | 3/8 | 0.60 | median −1.15 |
| > 90% never observed | +2.62 | 4/6 | 0.125 | asiaWest/100 alone is +6.8 |
| Never-observed pixels, all | +1.28 | 8/13 | 0.33 | already in `numbers.json` |

So:
- the far-target lead is the one stratified claim that survives;
- "UnCRtainTS wins near in time" and "rankings flip" are not established across ROIs;
- what is established is a **large deficit on a few near-only, fully observed ROIs**.

That is still an interesting finding, and it is the honest one.

**Fix:**
- Add "k of n ROIs, p = …" to every stratified number quoted in the text. Space-neutral.
- Abstract L8: "It leads by 3.2 dB when the target is more than 60 days from every input (7 of 11 ROIs, p = 0.04) … and is up to 5 dB worse on ROIs where a near-simultaneous clear input exists."
- Discussion L6: "Across seasons the 129 M network leads clearly. Near in time, UnCRtainTS is much better on some ROIs, but not significantly across ROIs. The overall mean hides both."
- Intro L28: drop "on never-observed pixels".

### M4. Mechanisms are attributed to the target date and to SAR without evidence, and the paper's own numbers point elsewhere
**Where:**
- `6_results.tex:84` ("our model is told the target's day of year … whereas UnCRtainTS is not, and its outputs stay close to the winter inputs");
- `6_results.tex:93` ("there, SAR and the target date are the only evidence");
- `6_results.tex:142` ("a guess constrained by SAR and season");
- `7_conclusion.tex:11` ("a plausible surface inferred from SAR and the season");
- `1_intro.tex:26` ("because it picks the clear observation of each pixel").

Five problems:
1. **The composite network already leads on far targets without any date information.** It beats UnCRtainTS by **+1.72 dB on far targets** (24.23 vs. 22.50 dB; 9 of 11 ROIs ahead, p = 0.37), and it is not told the target date. That is half of the 3.2 dB lead, and Fig. 3a shows it.
2. **Removing doy\* from e raises far-target PSNR.** The no-DOY variant scores 26.35 vs. 25.74 dB (Table 3). Target-date conditioning has not been shown to cause the far-target lead. Training distribution, capacity and loss are equally plausible.
3. **"Its outputs stay close to the winter inputs" is not shown anywhere.**
4. **SAR is untested, and it is the wrong SAR for this regime.** SAR's contribution is untested (the deferred probe), and the limitations say so (`7_conclusion.tex:17`). Yet three sentences credit SAR. And the SAR is from the January–February input dates, not the target date. For a July target it shows structure, not the July surface state.
5. **The "picks the clear observation" mechanism is plausible but not shown.** It is consistent with the near/far split in Table 3, but there are no attention weights. The stacked model is also better on far targets by 0.98 dB.

**Fix:**
- Replace `6_results.tex:84` with: "Far targets differ in phenology from the January–February inputs. Our model is told the target date, but the single-composite network, which is not, already leads UnCRtainTS by 1.7 dB there. We cannot separate information, training sampler and capacity without retraining UnCRtainTS (Sec. 7)."
- Change L93 to "… our model leads … (4 of 6 ROIs, p = 0.13)" and delete the evidence clause.
- Change L142 and Sec. 7 L11 to "a plausible surface not observed in any input".
- Change the intro to "consistent with picking the clear observation of each pixel (Sec. 6.3)".
- When the SAR probe lands, restore the SAR wording only if the probe supports it.

### M5. europa/ROIs1970/20 decides the overall comparison and is still undiagnosed; its failure is not seasonal
**Where:** `6_results.tex:48` ("all released models collapse there"), Table 2, `3_protocol.tex` (no mention).

This ROI moves the overall difference from −0.15 to +0.53 dB. The paper groups it with the far-target story, since 81% of its targets are far. But the collapse also happens **near in time**:

| europa/20 subset | n | median gap | UnCRtainTS | single composite | ours |
|---|---|---|---|---|---|
| near (≤ 60 d) | 59 | 13 d | **15.75** | 23.15 | 28.38 |
| far | 256 | 120 d | 18.86 | 24.00 | 25.69 |
| "fully observed" (no input cloud per s2cloudless) | 29 | 120 d | 18.85 | 22.63 | 25.27 |

A copying model that scores 15.8 dB against a target 13 days from a nearly clear input is not a season effect. The likely causes, from an RS standpoint:
- **Snow** in the January inputs (snowfall or melt between dates; s2cloudless's known snow/cloud confusion);
- undetected haze;
- a data defect: no-data, misregistration, or saturation.

Round-1 R1 already suggested that a validation site has "bright, snow-like clear targets". The paper never mentions snow, although most of its non-tropical ROIs have January–February inputs.

**Fix (hours, existing data):**
- Look at 10 europa/20 patches.
- From the 13-band files, compute NDSI = (B3 − B11)/(B3 + B11) for inputs and targets.
- Overlay the s2cloudless masks and check for no-data.
- If it is snow:
  - add a sentence to Sec. 3 (snow in January–February inputs is part of what the benchmark measures);
  - add a limitation: the 4-band model has no SWIR, so it cannot separate snow from cloud spectrally and relies on the s2cloudless mask;
  - report the UnCRtainTS comparison with and without this ROI next to each other. The leave-one-ROI-out range already does half of this.
- If it is a defect, say so and exclude it.

Either way, the reader must learn why the tie depends on one ROI.

### M6. The claimed novelties of the fusion are untested, and the title rests on one of them
**Where:** title ("Cloud-Aware"), `2_related.tex:15` ("Our fusion differs in three ways: it attends at every pixel at three scales, it is biased by each date's local clear fraction, and it can attend to a null token"), `4_method.tex:76–89`.

R1 (§5 #14), R2 (Q7) and R3 (#13) all asked for this. The meta-review neither accepted nor deferred it, and the text is unchanged. The only fusion ablation is attention vs. stacking. Nothing in the paper shows that:
- the log-clear-fraction bias,
- the null token, or
- three scales instead of one

matter. Separately, the novelty claim against UnCRtainTS rests on its L-TAE being "computed at reduced resolution" (`2_related.tex:13`). `paper/README.md` still lists that description as unverified.

**Fix (cheap, no retraining):** run test-time probes on the trained model, like the SAR probe (about 1 h each):
- (a) set the log c bias to 0;
- (b) feed all-clear masks to the bias and the date encoder;
- (c) mask out the null token.

Also report two attention statistics: mean null-token weight as a function of never-observed share, and the weight on the clearest and the nearest date. Two numbers and one sentence each.

If you will not run them, use R3's wording: "makes three design choices that we do not ablate individually". Then either drop "Cloud-Aware" from the title or justify it with probe (a). Verify the UnCRtainTS resolution claim against its code before submission.

### M7. Season and hemisphere: "winter" is wrong for part of the test set, and DOY without latitude is not "season"
**Where:**
- `3_protocol.tex:27` ("(iii) The inputs are always winter dates");
- `1_intro.tex:21` ("midwinter acquisitions");
- `7_conclusion.tex:26` ("draws all inputs from midwinter");
- `6_results.tex:84` ("winter inputs");
- `0_abstract.tex:8` and `6_results.tex:84` ("another season" used for > 60 d);
- `4_method.tex:94` ("so every date feature knows how far, and in which season, the target lies").

The meta-review dropped the season analysis because "Northern-Hemisphere season labels mean little". The same NH framing is still in the abstract, intro, protocol heading and conclusion. Fig. 2 row 3 (africa/ROIs2017/140) shows the problem: 82–100% cloud on 9–29 January, then a clear, dry-looking surface on 8 July. That looks like a tropical or southern wet/dry-season site, not winter versus another season.

The model's DOY embedding has no latitude or hemisphere input. The same doy\* means opposite seasons in the two hemispheres and wet versus dry season in the tropics. The network can only infer the phenological phase from the inputs, which may be why removing doy\* from e does not hurt.

**Fix:**
- Replace "winter" and "midwinter" with "January–February acquisitions" everywhere.
- Replace "another season" with "more than 60 days from every input", or define it once.
- Change `4_method.tex:94` to "how far, and at which day of year".
- Add a latitude (or climate-zone) column to Table 2. Space-neutral if ROI labels are shortened. This makes the seasonal argument checkable.
- Add one limitation: DOY conditioning without location.

### M8. Protocol finding (v) is worded as an accusation and its causes are speculative; finding (ii) is not quantified
**Where:** `3_protocol.tex:37–40`; `3_protocol.tex:21–25`.

**Finding (v).** The heading "(v) Published numbers are not reproducible from the released weights" and "Cloud masks and the tie-breaking of (ii) are two sources of such differences" assert a cause that was not tested. The re-score is **higher** than the published number (28.98 vs. 27.84 dB), so it does not suggest the authors inflated anything. But the heading reads as if they made an error. Round 1 already went wrong once on a named competitor (meta-review finding 1), and the UnCRtainTS authors review at EarthVision.

**Finding (ii).** This is the paper's most striking finding. The paper never says how much it moves a score. The authors have both target sets: the one evaluated, and the one from the deviating node type.

**Fix:**
- Rename (v) to "Re-scoring the released weights does not reproduce the published numbers".
- Write "Possible sources include the cloud masks, tie-breaking (ii) and the test-sample selection, which is not published; we did not isolate them."
- For (ii), add one number: UnCRtainTS PSNR under the two target sets. If it moves by tenths of a dB, (ii) becomes a headline. If it does not, say that too.

### Claims not supported by the evidence shown (Q4), quoted

1. "On SEN12MS-CR-TS this adds 1.8\dB PSNR … on all 13 test regions, under every checkpoint rule we tried." (`0_abstract.tex:5`)
   - Best-val gives +1.04 dB on 12/13 ROIs (M1).
   - The networks are not information-matched (M2).
2. "It improves the same network fed a single composite by +1.76\dB … for both seeds and either checkpoint rule." (`1_intro.tex:26`) Same as item 1.
3. "Per-pixel attention beats stacking the dates as channels by 1.1\dB, because it picks the clear observation of each pixel." (`1_intro.tex:26`)
   - The mechanism is not shown (M4).
   - Single seed, epoch 60 vs. epoch 100.
   - Stacking is better on far targets.
4. "it is better for targets in another season and on never-observed pixels, and worse where a nearly simultaneous input already shows the surface. We trace both to information and training choices rather than to architecture alone." (`1_intro.tex:28`)
   - Never-observed: p = 0.33.
   - Near: p = 0.89 (M3).
   - "Trace" overstates `6_results.tex:91`, which says "plausibly".
5. "It leads by 3.2\dB when the target lies in another season, which only our model is told, and trails where a nearly simultaneous input already shows the surface." (`0_abstract.tex:8`)
   - "Another season" is not defined (M7).
   - "Trails" is not significant across ROIs (M3).
6. "Far targets lie in another season, and our model is told the target's day of year … whereas UnCRtainTS is not, and its outputs stay close to the winter inputs." (`6_results.tex:84`) No evidence for the last clause, and the composite network leads on far targets without the date (M4).
7. "When more than 90\% of the patch is never observed, our model leads by 2.62\dB \ci{+0.68}{+5.48}; there, SAR and the target date are the only evidence." (`6_results.tex:93`)
   - Six ROIs, p = 0.125.
   - SAR is untested and comes from the input dates.
   - Other evidence also exists: the cloud-contaminated composite mean, thin-cloud signal, and spatial context.
8. "Under near-total cloud, our model recovers field boundaries and terrain where UnCRtainTS produces smooth or tinted output." (`6_results.tex:141`) In Fig. 2 row 2 the predicted field layout does not match the target's. "Recovers" contradicts the next sentence's "a guess". Use "produces plausible field boundaries".
9. "Rankings can flip between these regimes: in our experiments a 0.6\,M-parameter regressor wins near in time…" (`7_conclusion.tex:6`) (M3).
10. "Under persistent cloud it commits to a plausible surface inferred from SAR and the season" (`7_conclusion.tex:11`). This contradicts the paper's own limitation at L17 (M4).
11. "(v) Published numbers are not reproducible from the released weights." / "Cloud masks and the tie-breaking of (ii) are two sources of such differences." (`3_protocol.tex:37,39`) (M8).
12. "SSIM (+0.013) and SAM (−1.9°) favour our model, but not significantly." (`6_results.tex:49`) Our model's SSIM is better on only **4 of 13** ROIs. The mean favours it, the ROIs do not. Say "SSIM is level (better on 4 of 13 ROIs)".
13. "Our fusion differs in three ways …" (`2_related.tex:15`) The differences are not shown to matter, and one of them depends on an unverified description of UnCRtainTS (M6).
14. "a typical failure (row 4)" (Fig. 2 caption, `6_results.tex:28`). One hand-picked case. Say "a failure".

---

## Minor issues

### A. Section by section: what to cut, what to add (Q2)

**Abstract.**
- Add: the task in one clause; "four 10 m bands"; the best-val range; "7 of 11 ROIs" for the far lead.
- Cut: the CPU sentence is long. Write "breaks ties among equally clear targets (85% of patches) with a CPU-dependent sort".

**Introduction.**
- Cut: the CIs in the contribution bullets. EarthVision bullets say *what*; numbers go in the abstract and results.
- Add: one sentence on why the audit matters to users. Published numbers on this benchmark are not comparable unless samples are shared. That is your strongest selling point and is currently buried in Sec. 3 L40.

**Related work.**
- Cut: halve the "Diffusion, bridges and direct iteration" paragraph (`2_related.tex:17–22`). The paper makes no generative claim, so two sentences suffice and save about 6 lines for the M-fixes.
- Add:
  - classical RS compositing and gap filling, which the method is a learned version of. For example, best-available-pixel compositing with day-of-year scoring (Griffiths et al. 2013, IEEE JSTARS; White et al. 2014, CJRS) and smoothing/gap-filling of dense time series (e.g., Vuolo et al. 2017);
  - SAR–optical regression of vegetation time series (e.g., Garioud et al. 2021, RSE);
  - SADER: position it, or say why it is not compared (R1, R3).

  Check these citations against the publisher, as you are doing for the rest.

**Sec. 3 (data and protocol).** Add the following; several fit in the Data paragraph in a few words each:
- the S2 processing level (L1C top-of-atmosphere reflectance, not surface reflectance; "reflectance" alone is ambiguous);
- the S1 product (GRD σ⁰) and the S1–S2 pairing interval;
- train and val patch counts;
- the validation protocol: same sampler as test, 5 ROIs, **not** frozen, so validation targets are CPU-dependent too. The validation/test mismatch is large: paste-back replaces 69% of validation pixels vs. 24% of test pixels. That, not only "validation PSNR is a poor selector", is worth one sentence;
- that the far share is unchanged under an earliest-date tie-break (see Strengths 2);
- that under your protocol the target precedes at least one input on 32% of patches (the inputs shift past it). Fig. 2 row 4 is such a case: target on 10 January, inputs 10, 30 and 35 days later;
- target cloud: 10.3% of targets have some s2cloudless cloud and 2.0% have more than 1%. Promised as a limitation in the meta-review; absent.

Cut: the parenthetical "(they also differ in validation tiles)" can go to a footnote, and say which of "1.0 and 1.9 dB" is which model.

**Sec. 4 (method).**
- Add one sentence on why the target date's own S1 is not used: benchmark convention and comparability. A legacy run with target-date S1 gave +0.14 dB; that answers the first question an RS reviewer asks.
- Add one sentence that the 28-block bottleneck and the Vision Mamba bottleneck are inherited from the single-date model and not tuned (R3).
- Cut: the Sampling paragraph can be two lines, since one step suffices.
- Rename "denoiser" (Sec. 4.3 title, Fig. 1, L56). Nothing is denoised. "Restoration network" or "predictor" is accurate.

**Sec. 5 (setup).**
- The "differ from our models in four ways" list (`5_setup.tex:14–18`) omits two differences:
  - the 13-band input, which is listed separately and reads as if it were not a difference;
  - as far as I know, the baselines do not receive the s2cloudless masks as input while your model does. Verify, and list it if true. The masks are computed from all 13 bands, so the 4-band model indirectly uses SWIR and cirrus information.
- Add training cost per run (GPU-days). Cheap, and partly answers the deferred timing item.
- Add a code and weights release statement (R3).
- Add one clause on why validation uses 5 steps and test 3 (R3).

**Sec. 6 (results).**
- Cut: `6_results.tex:41–53` repeats much of Table 1 in prose. Keep the paired differences, CIs, ROI counts and p-values; drop absolute values that are in the table.
- Cut Sec. 6.4 to two sentences.
- Either explain the "UnCRtainTS, L₂" row in one clause or drop it (R3).
- Add: ROI counts and p for stratified claims (M3); the composite network's far-target number (M4); the europa/20 diagnosis (M5); CIs in Fig. 3a (Fig. 3b has them).
- Fig. 3b's bins are confounded with gap. The 0–10% never-observed bin, with a +2.1 dB lead, is 59% far-target patches. One sentence, or a gap-coloured marker, would prevent misreading.

**Sec. 7 (discussion, limitations).** Add:
- targets not guaranteed clear (numbers above);
- snow (M5);
- DOY conditioning without location (M7);
- that a 4-band model cannot discriminate snow from cloud spectrally;
- in the recommendations, "state the band subset, or evaluate on all bands as the leaderboard asks".

**Page budget.** The main text ends on page 8. Removing the three `\TODO` boxes frees about 10 lines. The two pending Table-1 rows cost about 2. The cuts above (related-work diffusion paragraph, Sec. 6.1 prose, Sec. 6.4, Sampling paragraph, Fig. 1 legend moved into the caption) free roughly half a column, enough for the M-fixes.

### B. Structure against EarthVision and remote-sensing conventions (Q3)

Compared with UnCRtainTS (CVPRW 2023), SEN12MS-CR-TS (TGRS 2022), U-TILISE (TGRS 2023) and AllClear (NeurIPS D&B 2024), the paper is now close to the template of a method plus benchmark-audit paper.

**Matches the conventions:**
- a dedicated data/protocol section;
- an explicit evaluation protocol with released sample lists (better than most of these papers);
- released baselines re-run under one protocol;
- PSNR, SSIM and SAM;
- stratified analysis: by temporal gap and never-observed share, which is a better variable than mean cloud cover and is the equivalent of the usual "by cloud cover" table, so say so in one clause;
- a per-ROI table;
- a limitations section.

**Missing relative to conventions:**
1. **RMSE or MAE.** RMSE is the SEN12MS-CR-TS/UnCRtainTS leaderboard metric. `mae` is already in the CSVs, so one column is cheap.
2. **One ablation row per claimed component** (M6).
3. **A sequence-length sweep, T = 2, 4, 5, at test time.** UnCRtainTS Table 6 and SEN12MS-CR-TS Table IV have one. Attention over dates handles any T without retraining, so this is a cheap, natural test of the design; it fits as one line of text.
4. **Study-area information.** The paper declined a ROI map for space, which is fine. But ROI location (latitude), climate or land cover should appear somewhere; Table 2 is the place. AllClear-style breakdowns by land cover would be more meaningful than the continent analysis that was rightly dropped.
5. **Trivial baselines.** Pending, but add a third: **per-pixel nearest-in-time clear observation**, falling back to the composite mean. This is the operational RS reference (BAP-style compositing with DOY scoring). Your composite x₁ selects by whole-image cover and ignores the target date, so it does not answer "does the network beat what an analyst would do?". Mosaicking (SEN12MS-CR-TS, SeqDMs) is the other standard row.
6. **Complexity** (deferred) and a **code statement**.

### C. Domain correctness (Q5)

- **Cloud and shadow masking.**
  - s2cloudless at threshold 0.4, averaging 4, dilation 2 is inherited from UnCRtainTS. As far as I know, these defaults were set for s2cloudless's coarse processing resolution; at 10 m a 2-pixel (20 m) dilation is a thin buffer that misses semi-transparent cloud edges.
  - With no shadow mask, "observed" pixels include shadow and cloud-edge haze. This deflates observed-pixel PSNR and the paste-back gain for every method, and it feeds wrong clear fractions into the attention bias.
  - State this in one sentence in Sec. 3 next to "Cloud shadows are not masked". Also report the target-cloud numbers.
- **Band choice and the 4- vs 13-band comparison.**
  - B2/B3/B4/B8 is a defensible 10 m choice, and scoring the 13-band baselines on those four bands is acceptable. The direction of the bias is unclear:
    - the baselines see SWIR, cirrus (B10) and red edge, which help detect haze and snow and are lost in a 4-band model;
    - but they split a ~0.6 M-parameter capacity over 13 output bands.
  - The paper says this only in limitations (`7_conclusion.tex:15`). Put "four 10 m bands" in the abstract and Table 1 caption. Add the missing items to the differences list in `5_setup.tex` (see A).
  - The loss of SWIR matters for snow (M5) and for the 20 m bands vegetation users need.
- **Seasonality.** See M7. The 60-day split is a sound, hemisphere-free variable; use it consistently instead of "season".
- **ROI-level statistics.** Good practice overall. Three refinements:
  - (a) The bootstrap estimates the patch-weighted mean and the sign-flip the ROI-unweighted mean. For the UnCRtainTS comparison these differ (+0.53 vs. +0.29 dB). Say which is which.
  - (b) Stratified bins with 5–8 ROIs need the sign-flip too (M3).
  - (c) Report leave-one-ROI-out for the far-target lead (+2.28 to +3.57 dB). It supports you.
- **"Target date known".** Handled honestly for the UnCRtainTS comparison:
  - disclosed in the setup, the Table 1 caption, the results, the limitations and the abstract;
  - "a user always knows which date they want" is the right framing.

  It is not applied to the fusion headline (M2). The paper also misses that its own composite network, without the date, already explains half the far-target lead (M4). That actually *weakens* the asymmetry objection and is worth saying.
- **SAR.** The SAR is from the input dates only. Without the probe, nothing in the paper shows that SAR, rather than the optical stack, produces the never-observed structure. The `\TODO` is fine. The prose claims are not (M4).
- **SAR preprocessing.** The VH clip at −25 dB saturates open water and smooth bare soil. "As in UnCRtainTS" is stated; add "which saturates calm water" for flood-oriented readers (R1 m8).
- **LPIPS on unstretched reflectance** (R1 m5, separate from the pending channel-order fix). L1C reflectance mapped linearly from [0,1] to [−1,1] gives AlexNet dark, low-contrast images far from its training data. One clause in Sec. 5 suffices until a non-trained perceptual metric is added.

### D. Writing, terminology and consistency (Q6)

1. **ψ vs. e.** Table 3 row "without target DOY in ψ" is wrong notation. ψ(t) is the bridge-time embedding (`4_method.tex:58`), and doy\* is *added* to ψ(t) to form e (`4_method.tex:93`). Use "in e" or "in the conditioning embedding", as the caption does.
2. **ROI names take four forms:**
   - "europa/20" (`6_results.tex:48`);
   - "Europe 1970/20" (Table 2);
   - "africa/32, america/106, asiaEast/73" (`3_protocol.tex:33`);
   - "regions" (abstract, `1_intro.tex:22,26`).

   Use the Table 2 form throughout and "ROI" everywhere.
3. **Table 1 caption.** "Bold: best in the column", but the UnCRtainTS-protocol column has no bold (correctly). Write "best in each column under our protocol". "while our networks are" is a dangling ellipsis; write it out ("are told the target date and trained with LPIPS").
4. **Fig. 1.**
   - The composite arrow comes from t₃ only (`figures/method.tex:42`); draw it from all three dates (R3).
   - The label "3 sampler steps (1 is nearly as good)" contradicts the text's "one step is indeed as accurate as three" (29.07 vs. 29.10 dB). Remove it or write "1 step suffices".
   - "denoiser f_θ(x_t,t)" omits the conditioning c used in the text.
   - The `\tiny` legend is unreadable at print size; move it into the caption.
5. **Fig. 2.**
   - Rows are labelled by continent only. Give the ROI, target date and gap; the gap is your paper's main variable. For reference:
     - row 1: asiaEast/ROIs1868/73, 15 d;
     - row 2: europa/ROIs2017/63, 145 d, all inputs 100% cloud;
     - row 3: africa/ROIs2017/140, 160 d;
     - row 4: africa/ROIs2017/32, target before all inputs.
   - Rows 1 and 4 come from ROIs marked † (duplicated) in Table 2. That is legitimate, since neither model trained on them, but say so (R1 m13).
   - State which date's SAR is shown and which checkpoint produced the outputs (seed 1, epoch 100, per `scripts/paper_qualitative.py:24`).
   - An NIR false-colour column or an error map would serve RS readers (R1); optional given space.
6. **Undefined threshold.** "trails on all four where almost none is" (`6_results.tex:86`): Africa 140 has 7% far targets and leads, so state the threshold (≤ 1%).
7. **Model labels in Sec. 3.** "they scored 1.0 and 1.9 dB higher … against 0.4 and 0.7 dB" (`3_protocol.tex:35`): say temporal and single-composite, respectively.
8. **31% vs. 32%.** "on 31% pasting its clear pixels reproduces the target exactly" (`3_protocol.tex:18`) next to 32%: add "(targets with any cloud excluded)" so the reader sees why the numbers differ.
9. **"Bridge state", "deterministic bridge", "denoiser", "sampler steps".** Now that the paper says it is a regressor, keep the bridge vocabulary to Sec. 4.2 and use plain terms elsewhere.
10. **"on all continents"** (`3_protocol.tex:5`): "on all inhabited continents".
11. **README.** `paper/README.md:3` still says "8 pages including references". The meta-review listed this as fixed.

---

## Round-1 follow-up

| Round-1 point (meta-review "accepted") | Status | Note |
|---|---|---|
| Reframe: title without "Diffusion"; lead with fusion and audit; UnCRtainTS stated as a tie | **Addressed** | The tie is stated well. The fusion headline is over-generalised (M1, M2). |
| Bridge described honestly, x₀-recoverability | **Addressed** | `4_method.tex:47–52` is correct. Residual "denoiser"/"sampler" vocabulary (D9). |
| Perception–distortion explanation removed | **Addressed** | Kept only as the reason for LPIPS. |
| New Sec. 3 with five protocol findings | **Mostly** | Good. (v) needs rewording, (ii) needs one number (M8), and the "winter" heading (M7). |
| Main table: params, never/observed PSNR, target-in-pool column unbolded, paste-back removed, clean column dropped | **Addressed** | Caption "Bold: best in the column" is inconsistent (D3). Trivial rows pending (not judged). |
| Stratification by gap and never-observed share with ROI-bootstrap CIs | **Partly** | Fig. 3a has no CIs. No sign-flip on the stratified claims (M3). Fig. 3b is confounded with gap (A, Sec. 6). |
| Season and continent analyses dropped | **Partly** | Analyses dropped, but NH season language remains in the abstract, intro, Sec. 3 and conclusion (M7). |
| Per-ROI table and leave-one-ROI-out range | **Addressed** | Add latitude. LOO for the far subset would strengthen it. |
| Exact sign-flip p-values on headline comparisons | **Partly** | Present for the main comparisons. Missing for the abstract's far-target and near-deficit claims (M3). |
| Ablation ladder reordered, near/far PSNR | **Addressed** | The stacked row still adds dates and DOY together, but the caption discloses it. |
| Checkpoint rule stated per row; best-val numbers; α = 0.5 run as robustness | **Partly** | The rule is stated and best-val reported. α = 0.5 is absent. The abstract and intro still claim invariance (M1). |
| Information asymmetry disclosed | **Partly** | Disclosed for UnCRtainTS. Not applied to the fusion headline (M2). The far-target attribution is unsupported (M4). |
| Near-clear deficit explained by training recipe | **Addressed** in results ("plausibly") | The intro upgrades it to "we trace" (Q4 item 4). |
| 31.4% vs. 32% | **Addressed** | Now two distinct numbers (32% in pool, 31% exact); add one clarifying clause (D8). |
| Null-token conditioning description | **Addressed** | `4_method.tex:81` matches the code's full embedding. |
| ROI / continent terminology | **Partly** | "Regions" in the abstract and intro; four ROI name forms (D2). |
| "v1" label | **Addressed** | |
| Fig. 2 caption and selection rule | **Partly** | Selection rule and percentiles given. ROI, date, gap, duplicated-ROI and SAR-date information missing (D5). |
| Table 1 caption | **Addressed** | Except D3. |
| README page limit | **Not addressed** | D11. |
| Related work additions (U-TILISE, AllClear, CTGAN, PMAA, EMRDM, InDI, cold diffusion, L-TAE, s2cloudless, SAM) | **Addressed** | Classical compositing and gap filling, SAR–optical vegetation regression and SADER still missing. UnCRtainTS L-TAE resolution unverified (M6). |
| Limitations: cross-season, asymmetry, hallucination, shadows, targets not clear, 224× params | **Partly** | "Targets not guaranteed clear" is missing. Snow and DOY-without-location should be added. |

**Round-1 points the meta-review neither accepted nor deferred, still open:**
- ablation of the claimed fusion components (R1 §5 #14, R2 Q7, R3 #13): M6;
- LPIPS on unstretched reflectance (R1 m5): C;
- RMSE (R1 m18): B;
- Fig. 1 composite arrows and label (R3 #18): D4;
- test-time T sweep (R3 #6): B;
- code statement (R3 #21): A;
- one sentence on target-date S1 (R1 #11, R3 #10): A.

**Deferred items** (seed-42 retrain, t≡1, SAR probe, UnCRtainTS retrain, timing/FLOPs): not judged. They are correctly flagged as `\TODO`. The text overclaims on one of them: SAR (M4). The SAR probe and the timing are about 1 h each. The meta-review named them the condition for a clear accept, and I agree. They are the cheapest way to move this paper up a score point.

---

## Score and confidence

**Score: 3 / 5 (borderline, leaning accept)** for EarthVision 2027 in its current state. Scale: 1 strong reject, 2 weak reject, 3 borderline, 4 weak accept, 5 strong accept.

**What earns the score:**
- the protocol audit, which has real community value;
- the controlled re-evaluation on frozen samples;
- the ROI-level statistics;
- a fusion gain that is robust under the main rule;
- an honest bridge section.

**What holds it back:**
- headline sentences that claim more than the results section shows (M1, M3, M4);
- a fusion headline that is not information-matched (M2);
- one undiagnosed ROI that decides the overall comparison (M5);
- untested "cloud-aware" novelty (M6);
- NH-centric season language in a paper whose own meta-review rejected it (M7).

**Ready to submit?** Not yet, but close:
- M1–M4, M7 and M8 are text edits, plus numbers already computed (about one day);
- M5 is a few hours of looking at data;
- M6 is three 1-hour probes, or a wording change.

With those done, plus the SAR probe and timing, I would move to **4 (weak accept)**.

**Confidence: 4 / 5.** I verified the key numbers from the per-patch CSVs and the manifest. I am less certain on two points, flagged as such above: the s2cloudless parameter guidance, and whether UnCRtainTS takes cloud masks as input.
