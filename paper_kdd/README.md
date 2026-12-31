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

Fit check: the main text must end on page 8; find the REFERENCES heading with
`pdftotext main.pdf - | grep -n REFERENCES` page by page.
