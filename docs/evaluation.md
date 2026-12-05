# Evaluation

Everything here is reproducible from the repository. `make bench` recomputes every number below from
the per-reference results committed in [`bench/results/`](../bench/results/), offline and in a few
seconds. `make bench-run` runs CiteVet on the datasets again (network required; API answers change
over time, so a fresh run can differ slightly).

## Results (CiteVet 0.3.0, test splits)

"Flagged" means a *not found* or *mismatch* verdict, the two that fail a run by default. Recall is the
share of problem references flagged; false alarms are the share of real references flagged. Brackets
hold 95% Wilson intervals. BibTeX datasets use the default configuration; reference-string datasets
use the default too (rules parser, no language model) unless marked.

| Dataset | Input | References | Recall | False alarms (raw) | False alarms (adjudicated) | Can't check | Incomplete |
|---|---|---:|---:|---:|---:|---:|---:|
| Real references from 12 arXiv papers | BibTeX | 342 | — | 2.3% (1.2–4.5) | **2.1% (1.0–4.2)** | 4.1% | 0.0% |
| Seeded faults, 7 kinds | BibTeX | 70 | **97.1% (90.2–99.2)** | — | — | 0.0% | 0.0% |
| ICLR 2026 desk-rejection citations | BibTeX | 40 | **90.0% (76.9–96.0)** | — | — | 10.0% | 0.0% |
| check-hallucinations corpus (10 invented, 37 real) | BibTeX | 47 | 80.0% (49.0–94.3) | 5.4% (1.5–17.7) | 5.4% (1.5–17.7) | 6.4% | 0.0% |
| CiteResolve real-world hallucinated citations | strings | 50 | **80.0% (67.0–88.8)** | — | — | 6.0% | 0.0% |
| Badalova & Mayr (36 problematic, 68 verified) | strings | 104 | 77.8% (61.9–88.3) | 8.8% (4.1–17.9) | — | 6.7% | 0.0% |

Recall per seeded fault (10 of each): invented 10, wrong authors 10, wrong year 10, swapped DOI 10,
unregistered DOI 10, chimera title 9, wrong venue 9.

### Compared with the tools in Badalova & Mayr (2026)

[Badalova & Mayr](https://arxiv.org/abs/2607.22693) labelled 104 references from three documents by hand
and ran six citation checkers on them (dataset v1.3.0 on Zenodo, CC BY 4.0). Precision, recall, F1
and false-positive rate on the same references and labels:

| Tool | Precision | Recall | F1 | False-positive rate |
|---|---:|---:|---:|---:|
| RefChecker | 50.0% | 94.4% | 0.65 | 50.0% |
| Hallucinator | 52.6% | 83.3% | 0.65 | 39.7% |
| CheckIfExist | 47.7% | 86.1% | 0.61 | 50.0% |
| HalluCiteChecker | 47.4% | 50.0% | 0.49 | 29.4% |
| HalRef | 35.1% | 75.0% | 0.48 | 73.5% |
| bibCheck | 46.9% | 41.7% | 0.44 | 25.0% |
| **CiteVet** (default) | **82.4%** | 77.8% | **0.80** | **8.8%** |
| **CiteVet** `--llm` | 85.3% | 80.6% | 0.83 | 7.4% |
| **CiteVet** `--llm` with the recovery agent | 85.7% | 83.3% | 0.85 | 7.4% |
| CiteVet without the rules parser | 66.7% | 55.6% | 0.61 | 14.7% |

The six tools' outputs are the ones the dataset's authors recorded (June–July 2026, mostly through the
tools' public interfaces with default settings); CiteVet ran in December 2026. That is not a
same-day, same-conditions comparison: tools change and APIs answer differently over time. CiteVet
treats "can't check" as not flagged; 7 of the 104 references got it.

### Reading reference lists from PDFs

The PDFs of the 12 papers behind the real-reference dataset, read with `references_from_pdf` and
compared with each paper's cited BibTeX entries (a title counts as found when its normalised form has
`partial_ratio` ≥ 90 with some extracted entry).

| Measurement | Entries extracted (of 489) | Titles found | Printed titles found | Entries holding several references |
|---|---:|---:|---:|---:|
| Before the splitting fixes (held out) | 395 | 92.4% (89.7–94.4) | 98.3% (96.6–99.1) | 14 (100 references) |
| CiteVet 0.3.0 | 440 | 92.8% (90.2–94.8) | 98.7% (97.2–99.4) | 5 (48 references) |

Eleven of the twelve papers split one-to-one. The remaining one draws its two columns out of reading
order, so 48 references end up in 5 entries. "Titles found" counts the astronomy paper, whose style
prints no article titles; "printed titles found" leaves those out.

The first row is a clean held-out measurement: these PDFs were never used to develop the PDF code.
That run showed three splitting patterns (entries ending in volume and page, page-numbered running
heads, scrambled two-column order); they were fixed and tested on other PDFs, and the second row is
the re-measurement, which is therefore **not** held out.

### The claim check (CiteVet 0.6.0)

The judge (Groq `gpt-oss-120b`, one request per cited abstract) on two public labelled sets. Every
claim was judged by the same model; tables and answers are in
[`bench/results/0.6.0/`](../bench/results/0.6.0/).

**SciFact** (90 dev claims, each with one abstract it cites; 30 per label; SUPPORT → supported,
CONTRADICT → not supported, NOT ENOUGH INFO → can't tell):

| Measure | Value |
|---|---:|
| Accuracy | 75.6% (65.8–83.3) |
| Macro-F1 | 0.75 |
| "Not supported": precision / recall | 86.4% / 63.3% |
| "Supported": precision / recall | 87.0% / 66.7% |
| Can't tell (all claims) | 50.0% |
| Model quotes found verbatim | 90.0% |

**Citation-Integrity** (60 real citing sentences from biomedical papers, labelled against the cited
article's full text, judged here against its abstract only, so "can't tell" counts as abstaining):

| Measure | Value |
|---|---:|
| Accurate citations called "not supported" | **0 of 30** (0–11.4%) |
| Inaccurate or irrelevant citations called "supported" | 6 of 30, 20.0% (9.5–37.3) |
| Can't tell (all citations) | 68.3% |

Read "not supported" as a reason to re-read the cited paper: on these sets it was right 86% (SciFact)
and 100% (2 of 2, Citation-Integrity) of the time, but most problems end up as "can't tell" because
abstracts rarely say enough.

Disclosure: the first evaluation run rejected every quote that elided words with "..." and so
turned 16 correct verdicts into "can't tell" (accuracy 63.3%, macro-F1 0.62). The guard was then
changed to accept an elided quote whose every part appears verbatim and in order, and the same cached
answers were scored again. The first run's results are kept in
[`bench/results/0.6.0/first-guard/`](../bench/results/0.6.0/first-guard/).

### What each part adds (ablations)

BibTeX input:

| Dataset | Measure | All sources | Crossref only | Identifiers only |
|---|---|---:|---:|---:|
| Real references | False alarms | 2.3% | 13.5% | 0.9% |
| Real references | Can't check | 4.1% | 5.0% | 53.2% |
| Seeded faults | Recall | 97.1% | 98.6% | 45.7% |
| ICLR 2026 citations | Recall | 90.0% | 87.5% | 25.0% |

Reference strings:

| Dataset | Measure | No parsing | Rules (default) | + language model | + recovery agent |
|---|---|---:|---:|---:|---:|
| CiteResolve | Recall | 60.0% | 80.0% | 82.0% | 82.0% |
| Badalova & Mayr | Recall | 55.6% | 77.8% | 80.6% | 83.3% |
| Badalova & Mayr | False alarms | 14.7% | 8.8% | 7.4% | 7.4% |
| Both | Language-model calls per reference | — | — | 0.04 | 0.43–0.90 |

Checking DOIs alone can't say anything about half of a typical bibliography. Crossref alone flags one
real reference in seven, mostly conference papers and preprints it doesn't index; asking the broad
indexes before saying "not found" cuts those false alarms by more than four fifths. For reference strings, the
rules parser does most of the work (it read 75–86% of the strings); the language model reads most of
the rest. The recovery agent found no matches in these two sets — one is all fabricated citations,
and on the other the remaining real references are mostly ones no database indexes — so its small
recall difference reflects run-to-run variation in the language model's reading, not the agent.

## Datasets

All data files are in [`bench/data/`](../bench/data/) with their sources, licences and attribution in
[`bench/data/README.md`](../bench/data/README.md).

- **Real references (489; 147 dev, 342 test).** Every cited entry of the `.bib` files in the LaTeX
  sources of 12 arXiv papers from 2019–2025 across 11 fields, kept exactly as the authors wrote them.
  Split by paper. Only the metadata of cited entries is redistributed, never source files or PDFs.
- **Seeded faults (140; 70 dev, 70 test).** Made from verified real entries, seven kinds, ten per kind
  per split: an invented reference (written by a language model and kept only if no Crossref result has
  its title), the author list of another paper, a year at least three years off, a different
  well-known venue, another paper's DOI, an unregistered DOI, and a title spliced from two real titles.
- **ICLR 2026 desk rejections (60; 20 dev, 40 test).** Citations ICLR reviewers judged "do not refer to
  real documents and/or have major errors in bibliographic information", from the dataset released
  with the CiteTracer paper (MIT); records the source's parser had garbled were left out.
- **check-hallucinations corpus (47, test).** ASSERT-KTH's MIT-licensed corpus: real references with
  awkward titles and invented ones.
- **SciFact (90) and Citation-Integrity (60).** Claim–abstract pairs (CC BY 4.0 claims, ODC-By
  abstracts) and real citing sentences with full-text labels (MIT), for the claim check.
- **CiteResolve (70; 20 dev, 50 test).** Real-world hallucinated citations as printed (CC BY 4.0),
  sampled by recoverability.
- **Badalova & Mayr (104, test).** Hand-labelled references from three documents, with six tools'
  outputs (CC BY 4.0).

## Protocol

- Test files are frozen by SHA-256 before tuning ([`hashes.json`](../bench/data/hashes.json)); the runner
  refuses to evaluate a test file whose hash changed.
- Changes were made from dev evidence only: the dev splits, plus PDFs and reference lists outside the
  benchmark for the PDF and parsing work in 0.3.0. They are listed in the [changelog](../CHANGELOG.md).
- Disclosures: the ICLR and check-hallucinations test items were run once with CiteVet 0.1.0 before
  any tuning and some errors were looked at (no change was made for them; the untuned results are in
  [`bench/results/0.1.0/`](../bench/results/0.1.0/)). The PDF splitting patterns above were found on
  the held-out PDFs, as described. One Badalova & Mayr reference was looked at while diagnosing a
  parsing bug that the dev material also showed.
- Every flagged real reference of the BibTeX datasets was **adjudicated** against the publisher's
  record, the DOI record or the arXiv page: `citation_error` (the citation is wrong) or `tool_error`
  (CiteVet is). Decisions, evidence links and notes are in
  [`adjudications.csv`](../bench/data/adjudications.csv). Badalova & Mayr's labels are used as published.
- Each run records the CiteVet version, git commit, configuration, thresholds and dataset hashes in
  `run_meta.json`; language-model calls and tokens are recorded too.

## Where CiteVet still errs

The adjudicated errors on real references fall into a few groups:

- **Grey literature and unindexed venues** (a magazine essay, a working paper, a journal no database
  searched indexes) come out *not found*.
- **A wrong record for a short or common title** (an encyclopedia entry named "Epistemology"; a 1964
  book edition matched to an article of the same title).
- **Metadata errors in the sources** (a record listing the wrong author, or three of five authors).
- **Spelling**: a one-letter misspelling of a first author's surname counts as a different person.
- **Retitled papers**: preprints cited by a title their later versions changed.
- **Throttling**: without a Semantic Scholar key its shared pool is often busy, and some conference and
  workshop papers are then only asked of Crossref and OpenAlex.

Samples are small, so the intervals are wide: treat differences of a few points as noise.
