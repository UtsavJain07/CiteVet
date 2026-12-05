# Evaluation

Everything here is reproducible from the repository. `make bench` recomputes every number below from
the per-reference results committed in [`bench/results/0.2.0/`](../bench/results/0.2.0/), offline and in
a few seconds. `make bench-run` runs CiteVet on the datasets again (network required; API answers
change over time, so a fresh run can differ slightly).

## Results (CiteVet 0.2.0, test splits)

"Flagged" means a *not found* or *mismatch* verdict, the two that fail a run by default. Recall is the
share of problem references flagged; false alarms are the share of real references flagged. Brackets
hold 95% Wilson intervals.

| Dataset | References | Recall | False alarms (raw) | False alarms (adjudicated) | Can't check | Incomplete |
|---|---:|---:|---:|---:|---:|---:|
| Real references from 12 arXiv papers | 342 | — | 3.2% (1.8–5.7) | **2.6% (1.4–5.0)** | 4.4% | 0.0% |
| Seeded faults, 7 kinds | 70 | **97.1% (90.2–99.2)** | — | — | 0.0% | 0.0% |
| ICLR 2026 desk-rejection citations | 40 | **90.0% (76.9–96.0)** | — | — | 10.0% | 0.0% |
| check-hallucinations corpus (10 invented, 37 real) | 47 | 80.0% (49.0–94.3) | 8.1% (2.8–21.3) | 8.1% (2.8–21.3) | 6.4% | 0.0% |

Recall per seeded fault (10 of each): invented 10, wrong authors 10, wrong year 10, swapped DOI 10,
unregistered DOI 10, chimera title 9, wrong venue 9. Each seeded fault also got the verdict it should
(*not found* for invented and chimera entries, *mismatch* on the altered field for the others) in the
same proportions.

### What each part adds (ablation)

| Dataset | Measure | All sources | Crossref only | Identifiers only |
|---|---|---:|---:|---:|
| Real references | False alarms | 3.2% | 13.5% | 0.6% |
| Real references | Can't check | 4.4% | 5.0% | 53.2% |
| Seeded faults | Recall | 97.1% | 98.6% | 45.7% |
| ICLR 2026 citations | Recall | 90.0% | 87.5% | 25.0% |
| Real references | Calls per reference | 1.17 | 0.99 | 0.42 |

Checking DOIs alone catches fewer than half of the seeded faults and a quarter of the ICLR citations,
and can't say anything about half of a typical bibliography. Searching Crossref alone catches as much
but flags one real reference in seven, mostly conference papers and preprints that Crossref doesn't
index. Asking the broad indexes before saying "not found" cuts those false alarms by three quarters.
"Calls per reference" counts requests and cache hits together.

## Datasets

All data files are in [`bench/data/`](../bench/data/) with their sources, licences and attribution in
[`bench/data/README.md`](../bench/data/README.md).

- **Real references (489; 147 dev, 342 test).** Every cited entry of the `.bib` files in the LaTeX
  sources of 12 arXiv papers from 2019–2025, chosen across 11 fields (computational linguistics, machine
  learning, computer vision, statistics, two in neuroscience, planetary astronomy, particle physics,
  materials science, economics, social physics, quantum computing), kept exactly as the authors wrote
  them. Split by paper: no paper contributes to both splits. Only the metadata of cited entries is
  redistributed, never source files.
- **Seeded faults (140; 70 dev, 70 test).** Made from real entries that CiteVet verified, seven kinds,
  ten per kind per split, with a fixed seed: an invented reference (written by a language model and
  kept only if no Crossref result has its title), the author list of a different paper, a year at least
  three years from every year of the work, a different well-known venue, another paper's DOI, an
  unregistered DOI (confirmed with the DOI handle system), and a "chimera" title spliced from two
  real titles.
- **ICLR 2026 desk rejections (60; 20 dev, 40 test).** Citations that ICLR reviewers judged "do not
  refer to real documents and/or have major errors in bibliographic information", from the dataset
  released with the CiteTracer paper (MIT). Records the source's parser had garbled (two references
  joined, unusable author lists or titles) were left out; at most three per submission.
- **check-hallucinations corpus (47, test only).** The MIT-licensed corpus of ASSERT-KTH's
  check-hallucinations tool: 37 real references chosen for awkward titles (punctuation, symbols,
  classics without DOIs) and 10 invented ones.

## Protocol

- Test files are frozen by SHA-256 before tuning ([`hashes.json`](../bench/data/hashes.json)); the runner
  refuses to evaluate a test file whose hash changed.
- Changes to CiteVet during this version were made from **dev-split** evidence only: the real dev
  papers, the seeded dev faults and the ICLR dev citations. The changes are listed in the changelog
  (author lists that records shorten, invented given names, section labels in front of titles,
  different subtitles, shorter distinctive titles, astronomy journal macros, free OpenAlex lookups).
- One disclosure: the ICLR and check-hallucinations **test** items were run once with CiteVet 0.1.0
  before any of these changes, and some of their errors were looked at. No change was made for those
  items. The untuned numbers were the same for ICLR (recall 90.0%) and slightly worse for
  check-hallucinations (false alarms 10.8% instead of 8.1%; the difference is one reference that the
  new OpenAlex lookup finds). Those results are kept in [`bench/results/0.1.0/`](../bench/results/0.1.0/).
- Every flagged real reference was **adjudicated**: compared with the publisher's record, the DOI
  record or the arXiv page to decide whether the citation itself is wrong (`citation_error`) or
  CiteVet is (`tool_error`). Decisions, evidence links and notes are in
  [`adjudications.csv`](../bench/data/adjudications.csv). Citation errors count as problems in the
  adjudicated rates. Of the 15 real references flagged by the full configuration, 3 were genuine
  citation errors: a DOI that belongs to another paper, ICCV 2019 cited as ECCV, and an author cited
  without the family name.
- Each run records the CiteVet version, git commit, configuration, thresholds and dataset hashes in
  [`run_meta.json`](../bench/results/0.2.0/run_meta.json).

## Where CiteVet still errs

The twelve adjudicated tool errors on real references fall into a few groups, which are the known
limitations of this version:

- **Grey literature and magazines.** A *London Review of Books* essay, a conflict-data working
  paper and a journal not indexed by the databases searched come out *not found*.
- **A wrong record for a short or common title.** "Epistemology" (an encyclopedia entry) matched an
  unrelated book chapter; a 1964 book edition matched a 1954 article with the same title.
- **Metadata errors in the sources.** One OpenAlex record lists the wrong author for an arXiv paper;
  one Crossref record lists three of a paper's five authors.
- **Spelling.** A one-letter misspelling of a first author's surname ("Jollife" for "Jolliffe") counts
  as a different person.
- **Retitled papers.** Preprints whose later versions changed their title are cited by the first title.
- **Throttling.** Without a Semantic Scholar key, its shared pool is often busy: five of the *not
  found* errors (among them two ICML papers) came while it was answering "busy" (HTTP 429), so only
  Crossref and OpenAlex were asked.

Samples are small, so the intervals are wide: treat differences of a few points as noise.
