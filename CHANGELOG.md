# Changelog

All notable changes to CiteVet are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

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

[0.2.0]: https://github.com/UtsavJain07/CiteVet/releases/tag/v0.2.0
[0.1.0]: https://github.com/UtsavJain07/CiteVet/releases/tag/v0.1.0
