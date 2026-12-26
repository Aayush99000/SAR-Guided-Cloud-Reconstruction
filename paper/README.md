# Paper draft: temporal SAR-guided diffusion bridge (EarthVision / CVPR workshop format)

CVPR 2027 author kit, review mode (anonymous, line numbers). 8 pages including references.

## Build

```bash
python scripts/paper_tables.py        # tables/*.tex, numbers.json, figures/stratified.pdf
python scripts/paper_qualitative.py --tiles <tile dirs>   # figures/qualitative.pdf
cd paper && tectonic main.tex         # or upload the folder to Overleaf (pdflatex)
```

All numbers in the text come from `numbers.json` (two-seed means, NFE 3, our protocol,
tile bootstrap over the 13 test ROIs). If results change, rerun the script and update the
numbers quoted in `sec/*.tex`.

## Before submission

- [ ] Fix the LPIPS channel order (bands B2,B3,B4 are fed as RGB, i.e. BGR) in `utils/metrics.py`
      and `models/cloud_aware_loss.py`; re-score every model and baseline (red TODO in Sec. 4).
- [ ] Retrain seed 42 to epoch 100 so both seeds use the same checkpoint rule (red TODO in Sec. 4).
- [ ] Measure inference time per patch at 1 and 3 steps.
- [ ] Check every entry in `refs.bib` against the publisher page (entries not marked "checked").
- [ ] Check the related-work descriptions of UnCRtainTS (MBConv + temporal encoder) and CR-TS Net.
- [ ] Confirm the S1 band order (VV, VH) in the dataset files.
- [ ] Remove the `\TODO{}` notes (or disable them in `preamble.tex`), and switch to camera-ready
      mode with the author block after acceptance.
