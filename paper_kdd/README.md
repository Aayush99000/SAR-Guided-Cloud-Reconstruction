# KDD 2027 AI for Sciences version

Target: KDD 2027 (San Jose, 1–5 Aug 2027), AI for Sciences track, Cycle 2, on OpenReview
(`KDD.org/2027/AI4Sciences_Track_Cycle_2`).

- Abstract registration: 18 Jan 2027 (AoE). The author list and order are final at this point,
  and placeholder abstracts are desk-rejected.
- Paper: 25 Jan 2027 (AoE). Notification 3 May 2027, camera-ready 17 May 2027.
- Every author needs an up-to-date OpenReview profile. New profiles can take up to two weeks to be
  moderated; an institutional e-mail activates them at once.

## Format rules (from the track call)

- `\documentclass[sigconf,review]{acmart}`, one PDF.
- Single-blind: author names and affiliations must be in the PDF (desk reject otherwise).
- At most 8 content pages, then References and an optional Appendix with no page limit. The first
  8 pages must be self-contained (reviewers need not read the Appendix).
- A separate section titled **Limitations and Ethical Considerations** is required inside the 8 pages
  (data privacy, consent, bias, potential misuse, limitations).
- Detailed description of how the data were collected, preprocessed, managed and analysed is required.
- Code link: not required but highly recommended; it must be in the submission, since the rebuttal
  allows no links.
- No concurrent review at any venue with proceedings (IGARSS full papers, CVPR workshops). Non-archival
  workshops and arXiv preprints are allowed.

Review criteria named in the call: domain-specific data and analysis (papers that use existing
benchmarks "without special considerations" are less preferred), advancing the science of the
domain rather than building complex frameworks, interdisciplinary co-authorship with domain
affiliations, and ethics/limitations.

## Build

```bash
cd paper_kdd && tectonic main.tex
```

Tables (`../paper/tables`), figures (`../paper/figures`, via `\graphicspath`) and `../paper/refs.bib`
are shared with the EarthVision version, so `scripts/paper_tables.py` updates both. The section
files in `sec/` are copies that will diverge from `../paper/sec` as this version is reframed.

Build from the repository root (`tectonic paper_kdd/main.tex`) or from `paper_kdd/`; both resolve
the `../paper` paths. tectonic ships acmart v1.83; compile once with acmart v2.x (e.g. Overleaf)
before submitting.

Fit check: the main text (through the Acknowledgments) must end on page 8, so REFERENCES may start
at the top of page 9 at the latest. Check with `pdftotext -f 8 -l 9 main.pdf - | grep -n REFERENCES`.
After round kdd1, REFERENCES start near the bottom of page 8 with the TODO boxes in place.
One `Overfull \vbox` warning on the last appendix page is harmless (it predates round kdd1).

## Open items before submission

In the PDF (red TODO boxes): author list and OpenReview profiles, dataset licence, repository URL,
generative-AI disclosure and funding in the Acknowledgments.

Draft generative-AI disclosure for the Acknowledgments (check ACM's authorship policy first):
"The authors used Claude (Anthropic) to help draft and edit the text and the analysis scripts.
The authors checked all content and take full responsibility for it." Add funding and the
Explorer cluster (Northeastern Research Computing) if applicable. If there are no
acknowledgments, keep only the Copernicus line.

GPU runs, the authors' decision, kept as `% TODO` comments in `sec/` so they take no space:
- retrain seed 42 to epoch 100, so that one checkpoint rule covers every row (Sec. 5);
- retrain UnCRtainTS on the four bands under our protocol, with both training samplers (Sec. 7);
- train the network with t = 1 fixed (direct regression) as a row of Table 5 (Sec. 6);
- measure inference time and FLOPs per patch (Sec. 5).

Review rounds and decisions: `review/`.
