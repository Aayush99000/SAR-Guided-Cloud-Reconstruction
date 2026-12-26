# Paper draft: cloud-aware temporal attention for SAR–optical cloud removal, and an audit of the SEN12MS-CR-TS test protocol (EarthVision / CVPR workshop format)

CVPR 2027 author kit, review mode (anonymous, line numbers). 8 pages of main text; references do not count.

## Build

```bash
python scripts/paper_tables.py        # tables/*.tex, tables/lpips_macros.tex, numbers.json, figures/stratified.pdf
python scripts/paper_qualitative.py --tiles <tile dirs>   # figures/qualitative.pdf
cd paper && tectonic main.tex         # or upload the folder to Overleaf (pdflatex)
```

All numbers in the text come from `numbers.json`: two-seed means, 3 sampling steps, our protocol,
ROI bootstrap over the 13 test ROIs, and exact sign-flip p-values on per-ROI means. LPIPS values in the
text are macros from `tables/lpips_macros.tex`. If results change, rerun the script and check the other
numbers quoted in `sec/*.tex`. `tables/steps.tex` and `tables/paste.tex` are still generated, but the text
now quotes their numbers directly instead of including the tables.

Test dates are frozen in `results/protocol/test_manifest.csv` (one row per patch and protocol), which
`configs/sen12mscrts.yaml` points to. Without that file the target ("least cloudy") is ambiguous on 85% of
test patches, and `np.argsort` breaks the tie differently on different CPUs (Sec. 3, finding ii).
`scripts/protocol_manifest.py` regenerates the file and scores the two trivial baselines.

Reviews and the author responses are in `review/`.

## Before submission

- [x] Fix the LPIPS channel order. Evaluation now feeds B4,B3,B2 as RGB (`utils/metrics.py`), and
      every model and baseline in the paper was re-scored. The training loss still feeds B2,B3,B4 (BGR);
      this is kept so new runs match the trained checkpoints, and Sec. 4 says so.
- [x] Freeze the test dates and re-run the baselines on them.
- [ ] Retrain seed 42 to epoch 100, so both seeds use the same checkpoint rule (TODO in Sec. 5).
- [ ] Train the same network with t ≡ 1 (direct regression) as an ablation row (TODO in Sec. 6.4).
- [ ] Test-time SAR probe: zero or shuffle the SAR channels (TODO in Sec. 7).
- [ ] Retrain UnCRtainTS on 4 bands under our protocol, with and without the target date (TODO in Sec. 7).
- [ ] Measure inference time and FLOPs per patch at 1 and 3 steps.
- [ ] Check every `refs.bib` entry against the publisher page, starting with the ones marked UNCHECKED.
- [ ] Confirm the S1 band order (VV, VH) in the dataset files.
- [ ] Remove the `\TODO{}` notes (or disable them in `preamble.tex`), and switch to camera-ready
      mode with the author block after acceptance.
