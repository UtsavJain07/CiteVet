# Changelog

All notable changes to CiteVet are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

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

[0.1.0]: https://github.com/UtsavJain07/CiteVet/releases/tag/v0.1.0
