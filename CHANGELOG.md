# Changelog

All notable changes to CiteVet are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-06

Compared with other checkers, and hardened.

### Added

- Benchmark: a head-to-head comparison with three other open-source reference checkers
  (RefChecker, Hallucinator, check-hallucinations) on four datasets: CiteVet's held-out real and
  seeded test references, a third party's hallucinated citations from ICLR 2026, and
  check-hallucinations' own regression corpus. One tool at a time on one machine, all without API
  keys (`make bench-compare`). Every figure uses the same labels for every tool; a table without
  check-hallucinations' corpus is given beside the pooled one. CiteVet wrongly flagged 3.4% of
  its 120 real test references, against 10.8% (RefChecker), 22.6% (Hallucinator) and 4.1%
  (check-hallucinations, which left 47 of them unchecked); on the third party's ICLR 2026 citations,
  RefChecker and Hallucinator caught more (97.5% and 97.4%, against 90.0%). Results, runs and
  caveats are in [bench/results/1.0.0/compare.md](bench/results/1.0.0/compare.md).
- The Release workflow can publish to PyPI with trusted publishing once it is set up; until then
  the job is skipped (see [docs/releasing.md](docs/releasing.md)).
- `SECURITY.md`: how to report a vulnerability privately, and what CiteVet treats as untrusted.

### Changed

- The claim check's quote guard is stricter. A quote must start and end on whole words, and it may
  not leave out a negation that bears on what it quotes: one just before it in its clause
  ("does … improve" from "does not improve", "linear" from "non-linear"), or one among the words its
  ellipsis leaves out. A `supported` or `not_supported` verdict needs at least three words that
  aren't function words, single letters or repeated numbers ("in this paper" or "p < 0.001" no
  longer backs one). The stored answers of the claim-check benchmark, scored again offline, keep
  every verdict.
- The README's links are absolute, so they work on the package's PyPI page.

### Fixed

- `citevet fix --in-place` writes the backup to a new file that replaces any old `FILE.bak` instead of
  writing through it, refuses a `FILE.bak` that is a symbolic link (a cloned repository could point
  it at any file), and gives the backup the original's permissions.
- `citevet fix -o -` and a piped `--diff` write the file's own bytes: its encoding, byte-order mark
  and line endings.
- `citevet fix --in-place` refuses a file that is a symbolic link to its own backup, which would
  otherwise be overwritten with the fixed text.
- `citevet fix` edits the right entry when two entries with the same key share a line, and leaves a
  line alone, with a warning, when text in a field value looks like the entry's own head
  (`@misc{key` in a title), instead of editing the wrong entry. It leaves an entry alone, with a
  note, when the record's value can't be written safely (unbalanced braces, a trailing backslash)
  instead of stopping the whole run, and the mismatch comment for that issue is still written.
- `.tex` input: an included file must be a TeX file (`.tex`, `.bbl`...) outside hidden folders, so
  `\input{.git/config}` or `\input{.env}` is skipped with a warning, and only `.bib` files are read as
  bibliographies; the `.bbl` file named after the main file follows the same rules. Input that took
  time quadratic or worse in its size is now read in about linear time: many `\begin{document}`,
  unclosed environments, verbatim blocks, `\(` or `\[` math, groups (`\footnote{`, `\cite{`,
  `\newcommand{`...) or `\verb` commands, a macro that repeats a long argument, and the line numbers
  of many citations in one long file. A document's bibliography entries share one macro-expansion
  budget.
- PDF claim check: a long hyphenated word, or a long list of capitalised words, no longer takes
  exponential or quadratic time when author-year citations are sought, and names with a
  one-letter part before an apostrophe (O'Neil, D'Amico) are read.
- The pre-commit hook treats only names ending in `.bib` as files to check, so an option's value,
  such as the file after `--cache-path`, is never taken for one.

## [0.6.0] - 2026-12-04

Does the cited paper say that?

### Added

- `--claims` (opt-in, needs `GROQ_API_KEY`): for each verified reference, the sentences that cite it
  (from `\cite{}` commands in a `.tex` source, or citation markers in a PDF) are judged against the
  cited paper's abstract: supported, not supported or can't tell. A verdict other than "can't tell"
  must quote the abstract verbatim (an elided quote needs every part verbatim, in order). Abstracts
  come from arXiv, OpenAlex, Crossref or Semantic Scholar; without one, no request is made. Per-run and
  daily caps keep it within Groq's free tier. The citing sentences and abstracts are sent to Groq.
- `.tex` input (`citevet check paper.tex [--bib refs.bib]`, `check_tex` in the API): the bibliography is
  found from `\bibliography{}`/`\addbibresource{}` or the source's `\bibitem` entries; very large
  shared `.bib` files are read for the cited keys only.
- Claims in every report format; `--fail-on not_supported`.
- Benchmark: the claim check on SciFact (90 claim–abstract pairs) and Citation-Integrity (60 real
  citing sentences).

### Changed

- The language-model client can stay with the requested model while only pacing delays it, so the
  claim judge's verdicts come from one model.

## [0.5.0] - 2026-12-04

Corrections, pull-request annotations and a pre-commit hook.

### Added

- `citevet fix`: rewrites a `.bib` file to correct what the check found (the authors, year, venue or
  DOI of entries with a major issue, and missing DOIs), adds a `% CiteVet:` comment above entries it
  can't correct, and leaves everything else byte for byte as it was. Shows a diff by default;
  `--in-place` keeps a backup; `--only` limits the kinds of fixes.
- A GitHub Action (`uses: UtsavJain07/CiteVet@v0.5.0`): annotations on the exact `.bib` lines, a job
  summary, `fail-on`, response caching between runs, and `problems`/`checked` outputs.
- `--format github` for workflow annotations in any CI, and a pre-commit hook (`id: citevet`).

## [0.4.0] - 2026-12-04

A web demo and a container image.

### Added

- `citevet[web]`: a web app to check a `.bib` file, a PDF or a pasted list in the browser, with live
  progress and HTML, JSON and Markdown downloads. Uploads are read in memory and never stored, and
  results are deleted after an hour.
- Hardening for a small public instance: files are read in a child process with memory, CPU and time
  limits; entry counts are checked before parsing; concurrent and slow uploads are capped; one check
  at a time per visitor, per-IP and daily limits and a bounded queue; cached lookups are purged after
  an hour; reports don't reveal which lookups came from the cache; client addresses come only from the
  trusted proxy hop; strict Content-Security-Policy, HSTS and related headers on every response.
- `--format html` (or `-o report.html`): a self-contained HTML report that reads well without
  JavaScript, in light and dark mode.
- A Docker image (non-root, health check), built and pushed to GHCR with build provenance when a
  version is tagged, and a workflow that redeploys it on Render through a deploy hook
  ([docs/deploy.md](docs/deploy.md)).

### Changed

- CI installs the `web` extra, so the web app is type-checked and tested.
- BibTeX entries with repeated keys are numbered in linear time (a file of many identical keys used to
  take seconds to read).

## [0.3.0] - 2026-12-04

PDFs, pasted reference lists, and optional help from a language model.

### Added

- `citevet check paper.pdf` and `citevet check references.txt` (or `-` for standard input, detected
  as BibTeX or text; `--input-format` to choose). Reference sections are found in PDFs whether numbered
  or author-year, in one or two columns, with several lists per document; running headers, footers,
  footnotes and page numbers are removed. Reports give the page of each reference.
- PDFs are read in a separate process with time, size, page, memory and text limits.
- A rules parser for printed references (APA, Chicago, IEEE/ACM, Vancouver, Nature, natbib, arXiv,
  physics and chemistry styles). References printed without a title are matched by first author,
  journal, volume, page and year, through structured Crossref and OpenAlex queries. Chapters cited as
  "in <book>, edited by ..." are recognised.
- `--llm` (opt-in, needs `GROQ_API_KEY`): a language model on Groq's free tier reads the references the
  rules can't, and a bounded recovery agent (three steps, fixed actions) searches again for references
  not found. Every value the model returns must be printed in the reference; a record is accepted only
  by CiteVet's own checks; every step is in the report. Daily and per-run caps and a response cache
  keep it within the free tier. Only the reference strings are sent.
- `check_text`, `check_pdf` and their async forms in the Python API.
- Benchmark: PDF extraction on the 12 papers, the CiteResolve and Badalova & Mayr reference-string
  datasets with four configurations, and the comparison with the six tools Badalova & Mayr tested.

### Changed

- A spent OpenAlex daily budget stops only its metered searches; the free lookups keep working.
- Crossref article numbers are read as page numbers.

### Fixed

- Author pairing for author lists under 50 names checks every name, so it always agrees with the name
  matcher.

## [0.2.0] - 2026-12-04

A benchmark, and the changes it led to.

### Added

- The `bench/` benchmark: 489 cited BibTeX entries from 12 arXiv papers in 11 fields, 140 entries with
  seeded faults of 7 kinds, 60 citations from ICLR 2026 desk rejections, and the check-hallucinations
  corpus. Splits are by paper, test files are frozen by hash, and every number in the README is
  recomputed offline from committed per-reference results with `make bench`. Includes ablations
  (Crossref only, identifiers only), 95% Wilson intervals and an adjudication sheet for flagged real
  references.
- `CITEVET_LOOKUP=identifiers` looks up DOIs, arXiv ids and ISBNs without searching.
- Journal macros from astronomy BibTeX exports (`\mnras`, `\apj`, `\icarus`...) become journal names.

### Changed

- OpenAlex titles are looked up through its autocomplete endpoint and single-record lookups, which
  don't count against the daily budget. The metered title search runs only when autocomplete offers
  nothing similar, and stops while the day's budget is low.
- Author lists: names a record leaves out after all of its own authors are matched (a truncated
  record, or a citation that lists contributors) are a minor note. Wrong given names on two or more
  authors are a major issue.
- Titles: a leading section label ("Higher Neural Functions and Behavior: ...") is tolerated; two
  different subtitles under the same main title no longer count as the same work; a title of four or
  more words and 25 or more characters is distinctive enough to match despite different authors.

## [0.1.0] - 2026-12-04

First release: check a BibTeX file from the command line or from Python.

### Added

- `citevet check` for `.bib` files (or standard input) with five verdicts: verified, mismatch,
  not found, can't check and incomplete. Field-level issues carry a severity (major or minor), and
  flags mark retracted works, duplicate entries, preprints with a published version, and DOIs that
  could be added.
- Lookups in Crossref, DataCite, the DOI handle system, OpenAlex, Semantic Scholar, arXiv, Open
  Library and DBLP: identifiers first (DOI, batched arXiv ids, ISBN), then searches whose candidates
  must pass title, author and notice checks. When the accepted record disagrees on a field that
  varies between versions, the other sources are asked before a mismatch is reported.
- "Not found" requires answers from Crossref and from Semantic Scholar or OpenAlex; otherwise the
  result is incomplete and names the source that couldn't be reached.
- BibTeX reading that keeps line numbers and handles `@string`, `crossref` inheritance, biblatex
  fields, LaTeX accents and math, and identifiers hidden in URLs and notes. Web pages, software,
  datasets, standards and patents are classified as outside database coverage.
- Output as a terminal table, JSON (schema version 1) or Markdown; exit status 0, 1 or 2 with
  `--fail-on` to choose what fails a run.
- An HTTP layer with per-source rate limits and concurrency caps, retries that honour `Retry-After`,
  circuit breakers, bot-check detection, and a SQLite response cache with an offline mode.
- A Python API: `check_path`, `check_bib_text` and their async forms.
- Continuous integration: ruff, mypy in strict mode and the offline test suite on Python 3.12 and 3.13.

[1.0.0]: https://github.com/UtsavJain07/CiteVet/releases/tag/v1.0.0
[0.6.0]: https://github.com/UtsavJain07/CiteVet/releases/tag/v0.6.0
[0.5.0]: https://github.com/UtsavJain07/CiteVet/releases/tag/v0.5.0
[0.4.0]: https://github.com/UtsavJain07/CiteVet/releases/tag/v0.4.0
[0.3.0]: https://github.com/UtsavJain07/CiteVet/releases/tag/v0.3.0
[0.2.0]: https://github.com/UtsavJain07/CiteVet/releases/tag/v0.2.0
[0.1.0]: https://github.com/UtsavJain07/CiteVet/releases/tag/v0.1.0
