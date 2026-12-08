# CiteVet

[![CI](https://github.com/UtsavJain07/CiteVet/actions/workflows/ci.yml/badge.svg)](https://github.com/UtsavJain07/CiteVet/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/citevet.svg)](https://pypi.org/project/citevet/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/UtsavJain07/CiteVet/blob/main/LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)

**Find invented and incorrect references in your bibliography before a reviewer does.**
CiteVet checks every reference of a `.bib` file, a PDF or a pasted reference list against Crossref,
DataCite, OpenAlex, Semantic Scholar, arXiv and Open Library, and tells you which references don't
exist, which ones have the wrong authors, year, venue or DOI, and which ones are fine, with a link to
the record behind every verdict.

```console
$ citevet check examples/sample.bib
sample.bib: 11 references checked in 4.3 s
⚠ 3 mismatches · ✗ 1 not found · – 1 can't check · ✓ 6 verified
Flags: 1 retracted · 1 duplicate · 3 DOIs to add

 Entry                  Verdict         Title                Details
 ──────────────────────────────────────────────────────────────────────────────────────────────────
 vaswani2012attention   ⚠ Mismatch      Attention is All     Matches Semantic Scholar
 line 66                                you Need             arXiv:1706.03762, but year differs:
                                                             cited 2012, record 2017
 devlin2019bert         ⚠ Mismatch      BERT: Pre-training   Matches Crossref 10.18653/v1/n19-1423,
 line 73                                of Deep ...          but first author John Smith is not in
                                                             the record's author list
 jumper2021alphafold    ⚠ Mismatch      Highly accurate      Matches Crossref
 line 80                                protein structure    10.1038/s41586-021-03819-2, but DOI
                                        prediction with ...  10.1038/s41586-021-03819-9 is not
                                                             registered
 hamilton2023neural     ✗ Not found     Neural Topological   Not found in Crossref, Semantic
 line 88                                Priors for ...       Scholar or OpenAlex
 wakefield1998ileal     ✓ Verified      Ileal-lymphoid-no…   Matches Crossref
 line 46                                                     10.1016/s0140-6736(97)11096-0
                                                             Retracted
 scikit-learn-repo      – Can't check   scikit-learn         Software repositories are outside the
 line 58                                                     databases searched
 ...
```

## Why

Reference lists now contain works that were never written: plausible titles under real authors'
names, real papers with someone else's authors, DOIs that resolve to nothing. Conferences desk-reject
papers for it. Checking by hand doesn't scale, and the existing checkers are noisy: in a 2026
comparison of five tools on 104 hand-labelled references, between 28% and 75% of the *valid*
references were flagged as problems ([Badalova & Mayr, arXiv:2607.22693](https://arxiv.org/abs/2607.22693);
rates computed from the paper's Table 4).

CiteVet is built around not crying wolf:

- **Severity levels.** "NIPS" vs "NeurIPS", a missing middle author or a subtitle is a minor note on a
  verified entry. A first author who isn't on the paper, a year that matches no version of the work,
  or a DOI that belongs to another paper is a major issue.
- **Versions are expected.** Preprint and journal years, conference and journal versions, book
  editions and reprints are compared as versions of one work. When a search turns up a reprint or a
  re-deposit first, CiteVet asks the other sources before calling the citation wrong.
- **"Not found" needs evidence.** It is said only when Crossref and at least one broad index
  (Semantic Scholar or OpenAlex) answered. If they couldn't be reached, the verdict is *incomplete*,
  never a guess.
- **Some things can't be checked.** Web pages, software repositories, standards and patents are
  outside these databases; CiteVet says so instead of reporting them missing. Books, theses and
  reports that aren't found get "can't check" too, because databases often lack them.

## How well it works

Measured on the benchmark in [`bench/`](https://github.com/UtsavJain07/CiteVet/tree/main/bench) (test splits; references checked with CiteVet 0.3.0, the claim check with 0.6.0). Every number is recomputed
from committed per-reference results with `make bench`; method, datasets, ablations and disclosures
are in [docs/evaluation.md](https://github.com/UtsavJain07/CiteVet/blob/main/docs/evaluation.md).

| Dataset | References | Result |
|---|---:|---|
| Real references from 12 arXiv papers in 11 fields (BibTeX) | 342 | **2.1%** wrongly flagged (2.3% flagged, one of them a genuine citation error); 0% incomplete |
| Seeded faults: invented, wrong authors, year, venue, swapped or unregistered DOI, spliced titles | 70 | **97.1%** caught |
| Citations from ICLR 2026 desk rejections | 40 | **90.0%** caught |
| Real-world hallucinated citations from CiteResolve (printed strings) | 50 | **80.0%** caught |
| Reference lists read from the 12 papers' PDFs | 489 | **98.7%** of printed titles recovered; 11 of 12 lists split exactly |
| Claim check on SciFact (claim vs. cited abstract) | 90 | **75.6%** accuracy; "not supported" right 86% of the time |
| Claim check on real citing sentences (Citation-Integrity) | 60 | **0 of 30** accurate citations called "not supported" |

On the 104 hand-labelled references of [Badalova & Mayr (2026)](https://arxiv.org/abs/2607.22693),
which compared six citation checkers:

| | Precision | Recall | F1 | False-positive rate |
|---|---:|---:|---:|---:|
| Best of the six tools (RefChecker, Hallucinator) | 50–53% | 83–94% | 0.65 | 40–50% |
| CiteVet | 82% | 78% | **0.80** | **8.8%** |
| CiteVet `--llm` | 85% | 81% | 0.83 | 7.4% |

The tools' numbers are the outputs the dataset's authors recorded in mid-2026; CiteVet ran later, so
this is not a same-day comparison.

### Head-to-head, same day and same machine

On 2026-12-06, CiteVet 1.0.0 and three other open-source checkers checked the same 277 BibTeX entries,
one tool at a time on one machine, all with default settings, no API keys and an empty cache at the
start of every run. Every tool is scored against the same labels:

| | CiteVet 1.0.0 | RefChecker 3.1.17 | Hallucinator 0.2.2 | check-hallucinations 0.23.0 |
|---|---:|---:|---:|---:|
| Real references wrongly flagged (120, CiteVet's test split) | 3.4% | 10.8% | 22.6% | 4.1%\* |
| Seeded faults caught (70, CiteVet's test split) | 97.1% | 72.9% | 73.9% | 83.9%\* |
| ICLR 2026 hallucinated citations caught (40, third party) | 90.0% | 97.5% | 97.4% | 100%\* |
| check-hallucinations' own corpus: caught / real wrongly flagged (10 + 37) | 88.9% / 8.3% | 80.0% / 43.2% | 88.9% / 38.7% | 100% / 0.0%\* |
| Entries left unchecked (of 277) | 4 | 0 | 14 | 135 |
| Seconds per entry | 1.3 | 5.6 | 17.2 | 58.0 |

\* Of the entries it could check: without a key, Semantic Scholar refused most of its lookups, so it
left 47 real, 39 seeded, 33 ICLR and 16 corpus entries unchecked.

Read it with its limits. The real and seeded sets are CiteVet's own benchmark: the test split was
frozen before any tuning, but the kinds of fault are ones CiteVet was built to catch, and a wrong year
or venue is only a warning for some of the other tools. The corpus is check-hallucinations' own. On
the one third-party set, RefChecker and Hallucinator catch more: CiteVet reports the four it misses,
cited as `@misc` or `@book` and not found, as "can't check" rather than flagging them. Rerunning on
another day or network can move every tool's unchecked share. Per-dataset and per-fault tables, the
exact commands, every run and all caveats are in
[`bench/results/1.0.0/compare.md`](https://github.com/UtsavJain07/CiteVet/blob/main/bench/results/1.0.0/compare.md).

## Install

CiteVet needs Python 3.12 or newer.

```bash
uv tool install citevet
# or
pipx install citevet
```

Add the `web` extra (`"citevet[web]"`) for the web demo, or use the [container image](#web-demo).
The latest code on `main` installs with `uv tool install git+https://github.com/UtsavJain07/CiteVet`.
The optional language-model features need a free [Groq](https://console.groq.com/) API key.

## Usage

```bash
citevet check refs.bib                          # table in the terminal
citevet check paper.pdf                         # the reference list of a PDF
citevet check references.txt                    # a pasted list, one reference per paragraph
citevet check refs.bib -o report.md             # Markdown (format follows the file name)
citevet check refs.bib --format json -o report.json
citevet check refs.bib -o report.html             # a self-contained HTML page
pbpaste | citevet check -                       # standard input: BibTeX or a pasted list
citevet check refs.bib --only-problems          # hide entries with nothing to fix
citevet check refs.bib --fail-on not_found      # exit 1 only for references that weren't found
```

`citevet check --help` lists every option. `citevet cache info` and `citevet cache clear` manage the
local response cache.

### PDFs and pasted lists

CiteVet finds the reference section of a PDF (numbered or author-year, one or two columns, several
lists in one document), splits it into references and reads each one: authors, title, year, venue,
and the identifiers printed in it. References printed without a title, as physics and chemistry
journals do (`A. K. Geim, Science 324, 1530 (2009).`), are matched by first author, journal, volume,
page and year. The PDF is read in a separate process with time, size and memory limits, so a broken
or hostile file can't hang or crash the check. Scanned PDFs without a text layer need OCR first.

### Optional: help from a language model

`--llm` lets a language model on [Groq](https://groq.com/)'s free tier read the printed references the
rules can't, and run a short recovery search (at most three steps) for references that weren't
found. The model only proposes what to read or search; a record is accepted only by the same checks
as everything else, so it can't make a reference pass. Every step it took is in the report.

It needs a free `GROQ_API_KEY`. **With `--llm`, the reference strings (nothing else from your
document) are sent to Groq**, whose terms forbid training on them. Without `--llm`, nothing goes to
any language model.

### Does the cited paper say that? (opt-in)

```bash
citevet check paper.tex --claims            # LaTeX source with its .bib (found automatically)
citevet check paper.pdf --claims            # citation markers in a PDF
```

With `--claims`, CiteVet finds every sentence that cites a reference (`\cite{}` commands in LaTeX;
numbered or author-year markers in PDFs), fetches the cited paper's abstract (arXiv, OpenAlex,
Crossref, Semantic Scholar) and asks a language model on Groq whether the abstract supports the
sentence: **supported**, **not supported** or **can't tell**. A verdict other than "can't tell" must
quote the abstract verbatim, without leaving out a negation, or it is discarded. Abstracts are
short, so "can't tell" is common and expected; treat "not supported" as a prompt to re-read the
paper, not as proof. It needs `GROQ_API_KEY`; **the citing sentences and the abstracts are sent to
Groq.**

### Fix what it finds

```bash
citevet fix refs.bib                 # show the corrections as a diff
citevet fix refs.bib --in-place      # apply them (the original is kept as refs.bib.bak)
citevet fix refs.bib -o fixed.bib    # write the corrected file elsewhere
```

`fix` changes only what the check found to be wrong: the authors, year, venue or DOI of an entry with
a major issue, and a missing DOI when the matched record has one (unless it belongs to another edition
or version). Entries it can't correct, such as references that weren't found, get a `% CiteVet:`
comment above them. Everything else in the file stays byte for byte as it was.

### In pull requests and pre-commit

The GitHub Action checks the `.bib` files of a repository and puts each problem on the line of the
entry, with a summary of the run:

```yaml
- uses: actions/checkout@v7
- uses: UtsavJain07/CiteVet@v1.0.0
  with:
    files: "paper/**/*.bib"
    fail-on: not_found,mismatch
```

As a [pre-commit](https://pre-commit.com/) hook:

```yaml
repos:
  - repo: https://github.com/UtsavJain07/CiteVet
    rev: v1.0.0
    hooks:
      - id: citevet
```

[docs/github-action.md](https://github.com/UtsavJain07/CiteVet/blob/main/docs/github-action.md) covers the inputs, outputs, caching and examples.
`citevet check refs.bib --format github` prints the same annotations in any CI.

### Verdicts

| Verdict | Meaning |
|---|---|
| ✓ **Verified** | A record matches the title, authors and year. Minor differences are listed as notes. |
| ⚠ **Mismatch** | The work exists, but at least one field has a major issue: authors, year, venue, or a DOI or arXiv id that is unregistered or belongs to another work. |
| ✗ **Not found** | Crossref and at least one broad index answered, and none holds the work. |
| – **Can't check** | Outside what these databases cover (web pages, software, standards, patents), or a book, thesis or report they don't list. |
| ⏸ **Incomplete** | Not matched, and a source needed for a "not found" verdict couldn't be reached. Run it again later. |

**Flags** can appear with any verdict: *Retracted* (Crossref and Retraction Watch data), *Duplicate*
(two entries point to the same work), *Published version* (a cited preprint has a version of record)
and *DOI available* (the entry has no DOI, and the matched record has one).

### Exit status

| Status | When |
|---|---|
| 0 | Nothing matched `--fail-on` (default `not_found,mismatch`) |
| 1 | At least one entry matched `--fail-on` |
| 2 | Usage error, the input couldn't be read, or no source could be reached for any entry that can be checked |

`--fail-on` accepts any verdicts and flags, for example `--fail-on not_found,mismatch,retracted`, or
`none`.

## Web demo

A small web app lets people check a `.bib` file, a PDF or a pasted list in the browser, with live
progress and HTML, JSON and Markdown downloads. Run it locally:

```bash
docker run --rm -p 8000:8000 ghcr.io/utsavjain07/citevet:latest
# or, from a clone:
uv sync --extra web && uv run uvicorn citevet.web.app:app --port 8000
```

Uploads are read in memory and never saved, results are deleted after an hour, and per-visitor and
daily limits keep a free instance within the APIs' limits. [docs/deploy.md](https://github.com/UtsavJain07/CiteVet/blob/main/docs/deploy.md) shows how to
deploy the same image on Render's free tier.

## How it works

1. **Read.** BibTeX is parsed with line numbers; LaTeX accents and math become Unicode; DOIs, arXiv
   ids and ISBNs are pulled out of whichever field they hide in. PDFs and pasted lists are split into
   references and parsed by rules (and, with `--llm`, a language model for the rest). Each entry is
   classified: paper, book, thesis, report, web page, software, dataset, standard or patent.
2. **Look up identifiers first.** DOIs go to Crossref, then DataCite (arXiv, Zenodo and other DataCite
   DOIs aren't in Crossref), then the DOI handle system to tell "unregistered" from "registered
   elsewhere". arXiv ids are looked up in one batched request. ISBNs go to Open Library.
3. **Search, verify, and ask again when in doubt.** Without an identifier match, sources are searched
   in order: Crossref, Semantic Scholar, OpenAlex, then arXiv and DBLP as fallbacks. Every candidate
   must pass verification (title similarity, first author, no correction notices). If the accepted
   record disagrees with the citation on a field that varies between versions, the remaining sources
   are asked too and the best-fitting record wins.
4. **Compare and decide.** Title, authors, year, venue, DOI, volume and pages are compared, each
   difference gets a severity, and the verdict follows from the major issues and from which sources
   answered.

Requests respect each provider's published limits (a token bucket and concurrency cap per source),
retry with backoff and `Retry-After`, stop calling a failing source (circuit breaker), and are cached
in a local SQLite file, so a second run is fast and `--offline` works from the cache alone. Details
are in [docs/architecture.md](https://github.com/UtsavJain07/CiteVet/blob/main/docs/architecture.md).

## Configuration

Every setting is optional. Put them in the environment or in a `.env` file in the working directory
(see [.env.example](https://github.com/UtsavJain07/CiteVet/blob/main/.env.example)).

| Variable | Effect |
|---|---|
| `CONTACT_EMAIL` | Sent to Crossref as a contact address; unlocks its faster pool (3 searches a second instead of 1). Same as `--email`. |
| `OPENALEX_API_KEY` | Free key from openalex.org: about 1,000 title searches a day instead of about 100. |
| `SEMANTIC_SCHOLAR_API_KEY` | Semantic Scholar key. Without one, requests share a public pool that is often busy. |
| `CITEVET_SOURCES` | Comma-separated sources to consult (default: all). Same as `--sources`. |
| `CITEVET_CACHE_PATH` | Cache file (default `~/.cache/citevet/http-cache.sqlite3`). |
| `CITEVET_CACHE`, `CITEVET_OFFLINE` | `false` disables the cache; `true` answers from the cache only. |
| `CITEVET_CONCURRENCY`, `CITEVET_TIMEOUT` | References checked at once (default 4); request timeout in seconds (default 20). |
| `GROQ_API_KEY`, `CITEVET_LLM` | Key for the optional language model; `true` turns `--llm` on by default. |
| `CITEVET_MAX_LLM_CALLS` | Most language-model requests in one run (default 40). |

## Use it from Python

```python
from citevet import check_path

report = check_path("refs.bib")
for result in report.results:
    print(result.reference.id, result.verdict.value, result.summary)

failing = report.failing({"not_found", "mismatch"})
```

`check_path` reads `.bib`, `.pdf`, `.txt` and `.md` files; `check_bib_text`, `check_text` and
`check_pdf` take BibTeX, a pasted list or a PDF path directly, and each has an async form (`acheck_*`).
A `Report` serialises to the same JSON that `--format json` writes (`report.model_dump_json()`).

## Privacy

CiteVet sends the titles, authors, years and identifiers of your references to the public APIs it
consults, and nothing else. PDFs are read on your machine. With `--llm`, the printed reference strings
also go to Groq; with `--claims`, so do the sentences that cite each reference and the cited
abstracts. It keeps no data apart from the local response cache, sends no telemetry, and never fetches
the URLs written in your references. API keys and your contact address are never written to
the cache, the logs or the reports.

## Limitations

- Coverage follows the databases: very recent papers, non-English venues, books and theses are less
  likely to be found. CiteVet reports those as "can't check" or "incomplete" rather than "not found"
  where it can tell.
- Without keys, Semantic Scholar's shared pool is often throttled and OpenAlex allows about 100 title
  searches a day per IP address. DBLP currently answers scripts with a bot check, so it is skipped
  automatically.
- A citation can name a real paper and still be the wrong one to cite. The opt-in claim check reads
  only the cited abstract, so it often can't tell; it never sees the full text.

## Development

```bash
uv sync
make check        # ruff, mypy --strict, pytest (offline, about 5 seconds)
make test-live    # a few tests against the real APIs
```

Tests never touch the network unless marked `live`; recorded API responses live in
`tests/fixtures/`.

## Acknowledgements

Metadata comes from [Crossref](https://www.crossref.org/), [DataCite](https://datacite.org/),
[OpenAlex](https://openalex.org/), [Semantic Scholar](https://www.semanticscholar.org/),
[Open Library](https://openlibrary.org/) and [DBLP](https://dblp.org/). Thank you to arXiv for use of
its open access interoperability.

## License

[MIT](https://github.com/UtsavJain07/CiteVet/blob/main/LICENSE)
