# Paper draft: cloud-aware temporal attention for SAR–optical cloud removal, and an audit of the SEN12MS-CR-TS test protocol (EarthVision / CVPR workshop format)

CVPR 2027 author kit, review mode (anonymous, line numbers). 8 pages of main text; references do not count.

## Build

```bash
python scripts/paper_tables.py        # tables/*.tex, tables/lpips_macros.tex, numbers.json, figures/stratified.pdf
python scripts/paper_qualitative.py --tiles <tile dirs>   # figures/qualitative.pdf
cd paper && tectonic main.tex         # or upload the folder to Overleaf (pdflatex)
```

All numbers in the text come from `numbers.json`: two-seed means, 3 sampling steps, our protocol,
exact sign-flip p-values over the 13 test ROIs, and 95% intervals obtained by inverting that test
(the shifts it does not reject), so an interval excludes 0 exactly when p < 0.05. With fewer than
6 ROIs in a subset the test cannot reject and the interval is infinite. LPIPS values in the
text are macros from `tables/lpips_macros.tex`. If results change, rerun the script and check the other
numbers quoted in `sec/*.tex`. `tables/steps.tex` and `tables/paste.tex` are still generated, but the text
now quotes their numbers directly instead of including the tables.

Test dates are frozen in `results/protocol/test_manifest.csv` (one row per patch and protocol), which
`configs/sen12mscrts.yaml` points to. Without that file the target ("least cloudy") is ambiguous on 85% of
test patches, and `np.argsort` breaks the tie differently on different CPUs (Sec. 3, property iv).
`scripts/protocol_manifest.py` regenerates the file and scores the two trivial baselines.

Reviews and the author responses are in `review/`. The visual audits behind Sec. 3 are in
`results/protocol/mask_audit/` (64 cloud-masked inputs) and `results/protocol/snow_audit/`
(36 snow-flagged inputs, 24 snowy targets; `scripts/snow_audit.py`).

Layout: the main text ends on page 8, with References starting at the bottom of page 8 and
about 2 lines to spare (TODO notes hidden). Table 2 is defined in `sec/4_method.tex`, not
`sec/5_setup.tex`, so that LaTeX reads it on page 4 and places it at the top of page 5. Table 4 is
defined next to Table 3 at the top of `sec/6_results.tex`, so that both go to page 6; defined later,
it slides to page 7 and pushes Table 5 onto page 8. Table captions are above the tables, as the
CVPR kit requires. `cvpr.sty` sets `\hfuzz=30pt`, which hides overfull lines; add `\hfuzz=0.5pt`
before `\begin{document}` to see them.

## Before submission

- [x] Fix the LPIPS channel order. Evaluation now feeds B4,B3,B2 as RGB (`utils/metrics.py`), and
      every model and baseline in the paper was re-scored. The training loss still feeds B2,B3,B4 (BGR);
      this is kept so new runs match the trained checkpoints, and Sec. 4 says so.
- [x] Freeze the test dates and re-run the baselines on them.
- [ ] Retrain seed 42 to epoch 100, so both seeds use the same checkpoint rule (TODO in Sec. 5).
- [ ] Train the same network with t ≡ 1 (direct regression) as an ablation row (TODO in Sec. 6.3).
- [x] Test-time SAR probe: each SAR channel replaced by its patch mean (Sec. 6.3, CPU and GPU agree).
- [ ] Retrain UnCRtainTS on 4 bands under our protocol, with and without the target date (TODO in Sec. 7).
- [ ] Measure inference time and FLOPs per patch at 1 and 3 steps.
- [ ] Check every `refs.bib` entry against the publisher page, starting with the ones marked UNCHECKED.
- [x] Confirm the S1 band order (VV, VH): in a test tile, band 1 averages −9.8 dB and band 2 −17.4 dB.
- [ ] Remove the `\TODO{}` notes (or disable them in `preamble.tex`), and switch to camera-ready
      mode with the author block after acceptance.
