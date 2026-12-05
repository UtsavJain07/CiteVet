# Benchmark data

Every file here is JSON Lines: one `Item` (defined in `bench/common.py`) per line, sorted by `id`.
An item is one reference to check (`kind = "bibtex"` with one BibTeX entry, or `kind = "raw"`
with the reference as printed), its `split` (`dev` or `test`), its `label` (`real` or `problem`)
and, for problems, a `fault`: the seeded fault type or the external dataset's own category.
`meta` keeps what the source said about the item.

`hashes.json` holds the SHA-256 of every data file. Test-split hashes are frozen before any
tuning and checked by `bench.run`; the scripts that write these files refuse to change a file
whose hash is recorded unless they are given `--force`.

The claim-support items under `claims/` (citing sentences with the abstract they cite) have a
format of their own, with their hashes in `claims/manifest.json`; see
[Claim-support datasets](#claim-support-datasets-claims) below.

| Path | Made by | Kind | Items | Split |
|---|---|---|---|---|
| `real/` | `bench/build_real.py` | bibtex | cited entries of arXiv papers | by paper |
| `seeded/invented_candidates.jsonl` | `bench/invent.py` | bibtex | 40 | 20 dev, 20 test |
| `seeded/{dev,test}.jsonl` | `bench/seed_faults.py` | bibtex | faults seeded into `real` entries | follows the paper |
| `external/iclr2026.jsonl` | `bench/import_external.py` | bibtex | 60 | 20 dev, 40 test |
| `external/citeresolve.jsonl` | `bench/import_external.py` | raw | 70 | 20 dev, 50 test |
| `external/badalova_mayr.jsonl` | `bench/import_external.py` | raw | 104 | test |
| `external/check_hallucinations.jsonl` | `bench/import_external.py` | bibtex | 47 | test |

## External datasets

`uv run python -m bench.import_external [--only NAME]` downloads each source once, at the
revision pinned below, into `bench/.cache/external/` (not committed), checks it against the
SHA-256 recorded in the script, and writes the items. Samples use seed 0 and an ordering built
on `random.Random(0).random()`, whose output Python keeps stable across versions, so a rerun
writes byte-identical files. All sources were fetched on 2026-12-04.

### `real` (bench/data/real/)
Cited BibTeX entries from the LaTeX sources of the arXiv papers listed in `bench/papers.toml`
(version pinned), downloaded from export.arxiv.org and rebuilt by `python -m bench.build_real`.
Only the bibliographic metadata of the cited entries is redistributed, never source files. Each
paper's arXiv licence URL is recorded in `real/manifest.json`; credit goes to the papers' authors.
Entries are kept as written (minus abstract, keywords and local-file fields); they may contain
genuine citation errors, which the adjudication file records.

### `iclr2026.jsonl`: ICLR 2026 desk-rejection citations

- **Source:** the ICLR 2026 set of the Hallucinated Citation dataset (CiteTracer),
  `iclr2026_hallucinated/hallucinated_refs_structured.json` at revision
  `0e36cb80c250e76c02a7aff8760823620adf3078` (2026-05-18) of
  <https://huggingface.co/datasets/Afrostnova/Hallucinated_Citation>
  (latest version: `.../resolve/main/iclr2026_hallucinated/hallucinated_refs_structured.json`).
  SHA-256 `d8861bbec7e09117b6ae2c8e37b85ea99cbdaa3e7af991151fa504fd6aecca0a`.
- **Licence:** MIT (dataset card). The citations were taken from the desk-rejection comments
  ICLR 2026 posted on OpenReview, which state that the listed references "do not refer to real
  documents and/or have major errors in bibliographic information": the set mixes invented
  references with real works cited wrongly.
- **Attribution:** Mingzhe Li, Zhiqiang Lin and Shiqing Ma, *Source or It Didn't Happen: A
  Multi-Agent Framework for Citation Hallucination Detection*, arXiv:2605.08583, 2026.
- **How the items were made.** The file holds 807 structured citations from 647 submissions.
  The structures come from a parse of the comments that is often wrong, so a citation is used
  only when its record can be checked against its own `raw_text`:
  - its title is at least three words, is found in the printed text, and is not the second
    half of a title cut at a colon or at "vs.";
  - its author list accounts for the printed text before the title (names that are words of
    the title are dropped; any other mismatch, a stray sentence or a missing name, rejects it);
  - nothing after the reference's closing year other than a link, DOI or arXiv id, and no two
    lines of the comment that each end like a reference, are found in it (the parse often joins
    the next references onto one record).

  That leaves 544 citations from 401 submissions (118 records join several references, 90 have
  an unusable author list, 55 an unusable title). Submissions are shuffled (seed 0); each one
  contributes all its usable citations, or a seeded three when it has more, to the first split
  that still has room: 20 dev, then 40 test, so no submission spans both splits.

  Each citation becomes one BibTeX entry. The venue is read from the printed text after the
  title (the record's own venue field lost words in places); "In", editors, months and links
  are removed; volume, number, pages, series and a trailing publisher are split off where the
  pattern is unambiguous ("In Speech Communication, volume 47, pp. 95-121, 2007" gives journal
  *Speech Communication*, volume 47, pages 95--121). The entry type follows the venue: arXiv
  and other preprints `@misc` (with `eprint` and `archiveprefix` when an arXiv id is printed),
  journals `@article`, conferences and workshops `@inproceedings`, a bare publisher `@book`,
  anything else `@misc`. The year is the one closing the printed venue. A DOI is taken as
  printed, rejoined where a line break split it (the records cut a quarter of them at the
  break); an arXiv id is kept only when printed as one, not when it is digits inside a DOI.
  Authors are written as printed, with "et al." as `and others`.
- **Item fields:** `label = "problem"`, `fault = "iclr2026"`, `origin` = the OpenReview forum
  id, `id = iclr2026:<forum id>:<citation number>`; `meta` keeps `raw_text`, `citation_id`,
  `submission_title`, the OpenReview URL and the area chair's note when there is one.

### `citeresolve.jsonl`: CiteResolve

- **Source:** `citeresolve.jsonl` at revision `0b0e7ccedbe51a4d6d31827a39efd378943f3b8d`
  (2026-10-23) of <https://huggingface.co/datasets/cheney777/CiteResolve>
  (latest version: `.../resolve/main/citeresolve.jsonl`). SHA-256
  `a9b8982200543f960dc152b6d1b364fd4045450432f102b2e9f0a875bb76ec69`.
- **Licence:** CC BY 4.0.
- **Attribution:** CiteResolve, by Chenyi Tong, Ping Nie and Yu Zhang, from *CiteAnchor:
  Source-Aware Grounding for Hallucinated Citation Detection and Resolution*,
  arXiv:2610.30355, 2026, <https://huggingface.co/datasets/cheney777/CiteResolve>, licensed
  under CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>). Changes: 70 of the 423
  rows were sampled, whitespace in the citation strings was collapsed, and the fields were
  moved into the item format.
- **How the items were made.** 423 real-world hallucinated citations: 252 `Recoverable` (with
  the gold source and a corrected citation) and 171 `Unrecoverable`. A sample stratified by
  label (seed 0): dev 12 recoverable + 8 unrecoverable, test 30 + 20.
- **Item fields:** `kind = "raw"` (the citation string), `label = "problem"`,
  `fault = "recoverable"` or `"unrecoverable"`, `origin` = the row id,
  `id = citeresolve:<split>:<row id>`; `meta` keeps the gold `source` and the
  `corrected_citation` (both null when unrecoverable).

### `badalova_mayr.jsonl`: Badalova & Mayr manual verification

- **Source:** `manual_reference_verification_dataset.csv` of Zenodo record 24762550, version
  1.3.0 (2026-12-02), <https://doi.org/10.5281/zenodo.24762550> (all versions:
  <https://doi.org/10.5281/zenodo.21457491>), downloaded from
  `https://zenodo.org/api/records/24762550/files/manual_reference_verification_dataset.csv/content`.
  MD5 `80fe4054970541b0f5a16d86678b99d8` (as listed by Zenodo), SHA-256
  `27e9e9da5a729fb78484f8848dab8dc4a2b20d8ec0a953a44067e5ab57285da8`.
- **Licence:** CC BY 4.0.
- **Attribution:** Fidan Badalova and Philipp Mayr, *Manual Reference Verification Dataset for
  Hallucinated and Suspicious Citation Detection Tools* (version 1.3.0), Zenodo, 2026,
  <https://doi.org/10.5281/zenodo.24762550>, licensed under CC BY 4.0
  (<https://creativecommons.org/licenses/by/4.0/>); it accompanies *Detecting Hallucinated and
  Suspicious Citations: What Current Tools Can and Cannot Do*, arXiv:2607.22693. Changes:
  whitespace in the reference strings was collapsed and the other columns were moved into
  `meta`.
- **How the items were made.** All 104 references from three documents, in the test split.
  The file's labels are `verified` (68) and `problematic` (36): `verified` becomes
  `label = "real"`, `problematic` becomes `label = "problem"` with `fault = "problematic"`. The
  six tools' standardised outputs (`flagged` or `not_flagged`) are kept in `meta["tools"]`
  (CheckIfExist, HalluCiteChecker, Hallucinator, HalRef and RefChecker run in June and July
  2026, bibCheck in November 2026). The authors note that the documents are a convenience
  sample, not an estimate of how common such citations are.
- **Item fields:** `kind = "raw"`, `origin` = the dataset's own id (`P2_R7`),
  `id = badalova_mayr:<document>:<reference number>`; `meta` keeps the manual label, the tool
  outputs and the source document's title, URL, venue and year.

### `check_hallucinations.jsonl`: check-hallucinations corpus

- **Source:** the `scripts/corpus/` directory of <https://github.com/ASSERT-KTH/check-hallucinations>
  at commit `fa86732a33bb249aa771b24a01ca1f1f1feaae59` (2026-10-20), listed through GitHub's
  tree API and fetched from `raw.githubusercontent.com`; each file is checked against the git
  blob id in the listing.
- **Licence:** MIT, Copyright (c) 2025 Martin Monperrus (notice below).
- **How the items were made.** The corpus marks its labels by directory, as its
  `scripts/live_check.py` reads them: every entry of `real/*.bib` must be confirmed by a
  checker and every entry of `invented/*.bib` reported. `real/` holds 37 entries
  (`classics.bib` 13, `punctuation.bib` 18, `symbols.bib` 6) and becomes `label = "real"`.
  `invented/` holds 10: `classics.bib` repeats six of the real classics with one field invented
  (`fault = "invented_field"`) and `invented.bib` has four invented titles
  (`fault = "invented_title"`). Each entry is copied as written; all items are in the test
  split.
- **Item fields:** `id = check_hallucinations:<directory>-<file>:<entry number>`, `origin` =
  `<directory>/<file>:<key>`; `meta` keeps the file path and the file's leading comment.

## Invented references: `seeded/invented_candidates.jsonl`

Made by `uv run --env-file .env python -m bench.invent` (it needs `GROQ_API_KEY`; nothing else
is read from `.env`). The model's answers and the Crossref hits are cached in
`bench/.cache/invent/`, so a rerun rebuilds the same file without any request.

- **Generation.** `openai/gpt-oss-20b` on Groq wrote 60 references in three requests of 20
  (strict JSON schema, temperature 1, low reasoning effort), asked to be plausible but not to
  exist: 12 in machine learning, NLP or computer vision, 7 each in statistics, genomics or
  molecular biology, astrophysics, particle physics, materials science and economics, 6 in
  social physics; real venues of each area, years 2015 to 2024, volume and pages for about half.
  The second and third requests list the titles already written so that they are not repeated.
- **Filter**, independent of CiteVet's own matching. Titles are normalised (markup removed,
  accents stripped, case folded, punctuation turned into spaces). A candidate is dropped when
  its title is a near-duplicate of an earlier candidate's (similarity of 90 or more, ignoring
  word order and split words), or when it equals, after normalisation, the title of one of the
  top five Crossref `query.bibliographic` hits for it, read with or without the hit's subtitle
  (one search per candidate, title only, at least 1.1 s apart, `User-Agent: citevet-bench`, no
  e-mail address).
- **Result** (answers of 2026-12-03 UTC). All 60 references were usable; no near-duplicates
  and no title known to Crossref were found, so 60 survived and 40 were kept in proportion to
  the areas: 8 machine learning, NLP or vision, 5 each statistics, biology, astrophysics and
  particle physics, 4 each materials science, economics and social physics. The closest
  Crossref titles score 40 to 85.5 (median 66) on a 0-100 similarity. The run sent 3 requests
  to Groq and 61 to Crossref (one search was answered with HTTP 429 and repeated after a pause).
  Before writing, the model's typography (non-breaking hyphens, curly apostrophes) is replaced
  by plain characters and values it wrote as "null" are left out, so that invented entries
  cannot be told from real ones by such details.
- **Item fields:** `id = seeded:invented:<n>`, alternately `dev` and `test` in an order that
  interleaves the areas in proportion; `label = "problem"`, `fault = "invented"`; `meta` keeps
  the area, the model, the date of the answer, the SHA-256 of the full request (prompt, schema
  and settings) and the closest Crossref title with its DOI and similarity, for review by hand.
- **Licence:** the entries are generated text with no third-party content. They describe no
  real work as far as the filter can tell; the filter only catches exact titles, so a close
  real title remains possible and `crossref_closest` is there to spot it.

## Claim-support datasets: `claims/`

They measure the claim check's judge (`python -m bench.claims_eval`), which reads a citing
sentence and the abstract of the cited paper and answers `supported`, `not_supported` or
`cant_tell`. `uv run python -m bench.import_claims [--only NAME] [--force]` downloads each
source once into `bench/.cache/claims/` (not committed), checks it against the SHA-256 recorded
in the script, and writes the items; `claims/manifest.json` records each file's SHA-256, and the
script refuses to change a recorded file without `--force`. Samples use seed 0 through the same
`seeded_order` as the external datasets, so a rerun writes byte-identical files. Sources were
fetched on 2026-12-04.

Each line is a `ClaimItem` (defined in `bench/import_claims.py`): `id`, `dataset`, `sentence`
(what the judge reads as the citing sentence), `abstract` (what it reads as the cited paper's
abstract), `title`, `paper` (items of one paper share its abstract and are judged together,
up to eight to a request), `gold` (the dataset's label), `fine` (Citation-Integrity's error
type), `origin` and `meta`.

| Path | Items | Labels |
|---|---|---|
| `claims/scifact_dev.jsonl` | 90 claim–abstract pairs (86 abstracts) | 30 SUPPORT, 30 CONTRADICT, 30 NOT_ENOUGH_INFO |
| `claims/citation_integrity_dev.jsonl` | 60 citing sentences (8 cited articles) | 30 ACCURATE, 18 NOT_ACCURATE, 12 IRRELEVANT |

### `scifact_dev.jsonl`: SciFact

- **Source:** `data/claims_dev.jsonl` and `data/corpus.jsonl` of the SciFact release
  <https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz> (last modified
  2021-01-26), SHA-256 `11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be`.
  Project page: <https://github.com/allenai/scifact>.
- **Licence:** the claims are licensed under CC BY 4.0
  (<https://creativecommons.org/licenses/by/4.0/>); the abstracts come from S2ORC and are
  licensed under the Open Data Commons Attribution License (ODC-By 1.0,
  <https://opendatacommons.org/licenses/by/1-0/>).
- **Attribution:** SciFact, by David Wadden, Shanchuan Lin, Kyle Lo, Lucy Lu Wang, Madeleine
  van Zuylen, Arman Cohan and Hannaneh Hajishirzi, *Fact or Fiction: Verifying Scientific
  Claims*, EMNLP 2020, pages 7534–7550, doi:10.18653/v1/2020.emnlp-main.609. Changes: 90 of
  the dev set's 339 claim–abstract pairs were sampled, each abstract's sentences were joined
  into one text with whitespace collapsed, and the labels were renamed as described below.
- **How the items were made.** SciFact's experts rewrote citing sentences into atomic claims
  (CONTRADICT claims are mostly negations) and labelled each claim against the abstracts it
  cites, from the abstract alone. Every distinct claim–cited-abstract pair of the dev set is a
  candidate (one claim lists the same abstract twice; it counts once): 138 SUPPORT, 71
  CONTRADICT, and 130 NOT_ENOUGH_INFO, which is a cited abstract without rationale for the
  claim. Thirty pairs of each label were drawn in a seeded order. The judge is expected to
  answer `supported`, `not_supported` and `cant_tell` respectively. Four abstracts are cited by
  two sampled claims each (one of them by a SUPPORT and a CONTRADICT claim); the evaluation
  judges such claims in one request, as CiteVet does for sentences citing the same paper.
- **Item fields:** `id = scifact:<claim id>:<abstract id>`, `paper = scifact:<abstract id>`,
  `gold` = `SUPPORT`, `CONTRADICT` or `NOT_ENOUGH_INFO`; `meta` keeps the claim and abstract
  ids and the rationale sentences.

### `citation_integrity_dev.jsonl`: Citation-Integrity

- **Source:** `Data/multivers-format/claims-dev.jsonl` and `Data/multivers-format/corpus.jsonl`
  at commit `e9823957bb263db9ae402351b76d88ff1a723712` (2025-02-08) of
  <https://github.com/ScienceNLP-Lab/Citation-Integrity>, fetched from
  `raw.githubusercontent.com`; SHA-256 `f7b6def22db00a74d6447dbdca4299d60d3773fa4d221065a26b85af1bc8d81a`
  and `59f2309e1124c9d2ef8240d9c725e1a9377ced43ae34a13f222c7c42d40d8167`. Europe PMC's REST API
  (<https://www.ebi.ac.uk/europepmc/webservices/rest/search>, one request per article, under two
  a second) was used to identify each cited article and to locate its abstract; nothing from
  Europe PMC is redistributed except the identifiers, journal, year and licence field kept in
  `meta`.
- **Licence:** MIT, Copyright (c) 2022 ScienceNLP-Lab (notice below). The paper is CC BY 4.0.
- **Attribution:** Citation-Integrity, by Maria Janina Sarol, Shufan Ming, Shruthan
  Radhakrishna, Jodi Schneider and Halil Kilicoglu, *Assessing citation integrity in biomedical
  publications: corpus annotation and NLP models*, Bioinformatics 40(7), btae420, 2024,
  doi:10.1093/bioinformatics/btae420.
- **How the items were made.** The dev set has 316 real citing sentences (or clauses) from
  biomedical papers citing 10 highly cited articles, labelled against the cited article's full
  text. The corpus holds each article as paragraphs numbered from its title. Labels: an
  instance with no evidence in the article is IRRELEVANT; ACCURATE is kept; the error types
  CONTRADICT, NOT_SUBSTANTIATE, OVERSIMPLIFY, MISQUOTE, INDIRECT and ETIQUETTE are NOT_ACCURATE
  (the type is kept in `fine`).
  - *Abstracts.* Each article was identified in Europe PMC by its title (PMIDs pinned in the
    script; the import checks the titles again). Two articles have no abstract (a Lancet HIV
    comment, PMID 32272084, and a Nature Reviews Immunology comment, PMID 32358580); their 46
    instances are left out, as CiteVet sends nothing to the judge without an abstract. For the
    other eight, the abstract is the dataset's own copy: the paragraphs after the title that
    match part of Europe PMC's abstract (partial similarity ≥ 85; abstract paragraphs score 93
    or more, body paragraphs 70 or less), with section headings such as "Objectives" kept as a
    prefix and the paragraphs joined by spaces. The space a line break left after a hyphen
    ("Child- Pugh", "SARS- CoV-2") is removed where Europe PMC's abstract writes the word with a
    plain hyphen, so that a quote copied from the published abstract is found in this text.
    Their similarity to Europe PMC's text is 96.3 to 100 (two Nature letters are the manuscript's
    version, with reference numbers). The judge reads at most 3,000 characters of an abstract,
    so the longer abstracts of two articles are cut at a sentence end.
  - *Citing sentences.* The dataset marks the cited article as `<|cit|>` or `<|multi_cit|>`
    and other works as `<|other_cit|>`; they are written as `1` and `2`, in brackets unless
    already in a bracketed list (`[2,18,2]`), as a sentence read from a PDF would print them.
  - *Sample.* Of the 270 instances citing an article with an abstract (173 ACCURATE, 57
    NOT_ACCURATE, 40 IRRELEVANT), half the sample is ACCURATE and the other half is split
    between NOT_ACCURATE and IRRELEVANT in proportion: 30, 18 and 12, each drawn in a seeded
    order. In 23 of the 48 ACCURATE or NOT_ACCURATE instances the annotators' evidence lies in
    the abstract's paragraphs (`meta.evidence_in_abstract`).
- **Item fields:** `id = citation_integrity:<instance id>`, `paper = pmid:<PMID>`, `gold` =
  `ACCURATE`, `NOT_ACCURATE` or `IRRELEVANT`; `meta` keeps the PMID, PMCID, DOI, journal, year
  and Europe PMC licence field of the cited article, the corpus ids of its abstract paragraphs,
  their similarity to Europe PMC's abstract, the corpus ids of the evidence paragraphs and
  whether any of them is part of the abstract.

## Licence notices

The MIT-licensed sources (the CiteTracer ICLR 2026 set, the check-hallucinations corpus and
Citation-Integrity) are redistributed here in modified form under the MIT License. The
check-hallucinations corpus carries this notice:

```text
MIT License

Copyright (c) 2025 Martin Monperrus

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The Hallucinated Citation dataset card declares the MIT License without a copyright line; the
same permission notice applies to it, with the copyright held by its authors named above.

Citation-Integrity carries the same notice with the copyright line
"Copyright (c) 2022 ScienceNLP-Lab".

The CC BY 4.0 sources (CiteResolve, the Badalova & Mayr dataset and the SciFact claims) and the
ODC-By 1.0 SciFact abstracts are attributed in their sections above, with the changes made to
them.
