# Architecture

CiteVet turns each entry of the input into a `Reference`, looks it up in scholarly sources (each answer
is a `Work`), compares the two, and records a `CheckResult`. A `Report` holds the results of one run.
All of these are pydantic models in `src/citevet/models.py`; the JSON output is `Report` serialised.

```
.bib file ──► extract ──► Reference{fields, ids, line} ──► classify ──► checkable? book? web page?
                                                                              │
                ┌─────────────────────────────────────────────────────────────┘
                ▼
          lookup cascade (per reference, several references at once)
            1. identifiers   DOI: Crossref → DataCite → DOI handle system
                             arXiv id: one batched request for the whole input
                             ISBN: Open Library
            2. search        Crossref → Semantic Scholar → OpenAlex → arXiv → DBLP
                             each candidate verified; second opinion on version-dependent mismatches
                ▼
          compare fields ──► issues (major / minor) ──► verdict + flags ──► report
```

## PDFs, pasted lists and the language model

```
PDF ──► worker process (PDFium; time, size, page and memory limits) ──► page text
                                                                              │
pasted text ─────────────────────────────────────────────────────────────────┤
                                                                              ▼
                        reference section(s) ──► split into references ──► rules parser
                                                                              │
                         (--llm) language model reads what the rules couldn't ┤
                                                                              ▼
                                            lookup cascade (as for BibTeX) ──► verdict
                                                                              │
                     (--llm) recovery agent for references not found ◄──────┘
```

- **Extraction** runs PDFium in a child process with a timeout, size and page caps, a memory limit and a
  cap on extracted text, so a hostile PDF can't hang or crash the run. Two-column pages are read column
  by column. Every reference section is collected (a supplement can have its own list), and running
  headers, footers and page numbers are dropped.
- **The rules parser** reads authors, title, year, venue and identifiers from common styles (APA,
  Chicago, IEEE/ACM, Vancouver, Nature, natbib, arXiv). A title must be an exact substring of the
  string; with too little evidence it returns no title, and the raw string is searched instead.
  References printed without a title (APS, AIP, ACS, Science) get the journal, volume and page, which
  are matched by structured Crossref and OpenAlex queries and accepted only when first author, year,
  volume and page all agree.
- **The language model** (opt-in, Groq `gpt-oss-20b` with `gpt-oss-120b` as fallback, strict JSON
  schemas) reads the strings the rules couldn't, in batches. Every value it returns must be printed in
  the string: the title is replaced by the matching span of the string, initials are kept only when
  printed next to that name. Daily and per-run caps, a response cache and Groq's rate-limit headers
  keep it within the free tier.
- **The recovery agent** gets at most three steps for a reference no source matched. Each step the
  model picks one action from a fixed list (search a title or an author and year in one source, look up
  a DOI or an arXiv id, or stop). API text reaches the model only inside a marked data block, and a
  record is accepted only by the same verification as every other candidate, so text inside a title
  can't make a reference pass. Every step is recorded in the report.

## The claim check (opt-in)

```
.tex source ──► \cite{} commands + sentences ─┐
PDF body    ──► numbered / author-year markers ┤──► citing sentences per reference
                                               ▼
          verified or mismatched references ──► abstract (arXiv → OpenAlex → Crossref → S2)
                                               ▼
                    judge (Groq gpt-oss-120b, strict schema, ≤ 8 sentences per request)
                                               ▼
    guard: a verdict other than "can't tell" must quote the abstract verbatim ──► report
```

Citing sentences come from `\cite`-family commands in LaTeX (includes resolved safely: only TeX files
inside the document's folder and outside hidden folders such as `.git`; math and cross-references
made readable) or from citation markers in a PDF's body text, mapped to references by number or by
first author and year. Only references that were matched are judged, and only when an abstract exists.
The judge reads the abstract and the sentences as data in marked blocks and must answer with one of
three labels and a quote. The verdict becomes "can't tell" when the quote isn't in the abstract (for
an elided quote: any part that isn't, or parts out of order) as whole words, when it leaves out a
negation that bears on what it quotes ("does … improve" from "does not improve", "linear" from
"non-linear"), or when it has fewer than three words that aren't function words, single letters or
repeated numbers ("in this paper", "p < 0.001"). So whatever the input says, a verdict always points at
words the abstract contains.

## The web demo

`citevet.web` (FastAPI, optional `web` extra) wraps the same `check` functions. A submitted file is read
in memory (a PDF only touches a private temporary folder while its text is extracted), queued, and
checked by one background worker at a time, the right size for a 0.1-CPU free instance. Progress
reaches the browser as server-sent events; the finished report is kept in memory for an hour and
offered as HTML, JSON or Markdown. Per-IP limits (counted from the proxy's `X-Forwarded-For` hop), a
daily cap, a bounded queue and a separate cap on language-model jobs protect the instance and the
APIs. Every response carries a strict Content-Security-Policy and related headers; the page's script
is a static file, and user text is only ever inserted as text. The Docker image (non-root, `/healthz`
health check) is built and pushed to GHCR when a version is tagged, with build provenance, and a
deploy hook redeploys it on Render.

## Modules

| Package | What it does |
|---|---|
| `extract/` | BibTeX parsing with line numbers (`bib.py`), LaTeX to Unicode (`latex.py`), BibTeX name lists (`names.py`), PDF reading (`pdf.py`, `pdf_worker.py`), reference sections and splitting (`sections.py`, `split.py`, `text.py`), the rules and language-model parsers (`rules.py`, `llm_parse.py`), and the classifier that decides what can be checked (`classify.py`). |
| `ids.py` | DOI, arXiv id and ISBN normalisation and extraction from free text and URLs. |
| `net/` | The HTTP layer every source uses: token buckets and concurrency caps (`ratelimit.py`), retries with backoff and `Retry-After` (`retry.py`), circuit breakers (`breaker.py`), the SQLite response cache (`cache.py`) and the client that ties them together (`http.py`). |
| `sources/` | One client per source. Each turns its API's records into `Work` objects with a pure parser, so parsing is tested against recorded responses. |
| `match/` | Normalisation (`normalize.py`), author and venue comparison (`authors.py`, `venues.py`), candidate verification (`score.py`) and ranking (`rank.py`), field comparison into issues (`compare.py`) and the verdict (`verdict.py`). |
| `llm/`, `agent/` | The Groq client with budgets and a response cache, and the bounded recovery agent. |
| `claims/` | Citing sentences from LaTeX and PDFs, abstracts, and the guarded claim judge. |
| `pipeline/` | Parsing printed references, query building, the per-reference cascade, duplicate detection and the async runner. |
| `report/` | Terminal table, JSON and Markdown renderers. |
| `api.py`, `cli.py` | The public Python API and the `citevet` command. |
| `web/` | The web demo: app, job queue, limits, security headers, templates and static files. |

## Lookup order

The order spends scarce resources last. Measured in December 2026:

| Source | Limits CiteVet respects | Used for |
|---|---|---|
| Crossref | 5 lookups/s and 1 search/s, one request at a time (10/s, 3/s and 3 at a time with a contact address) | DOI lookups, the first search, retractions |
| DataCite | well above what CiteVet needs | DOIs that Crossref doesn't hold (arXiv, Zenodo, figshare...) |
| DOI handle system | ~3 requests/s | telling unregistered DOIs from DOIs registered with other agencies |
| Semantic Scholar | 1 request/s; the keyless pool is shared and often answers 429 | title match |
| OpenAlex | keyless: 1,000 credits a day per IP, 10 per title search (≈100 searches) | title search |
| arXiv | one request every 3 s, one connection; throttles after bursts | batched id lookups; title search as a fallback |
| Open Library | 1 request/s | ISBNs and book titles |
| DBLP | currently answers scripts with a bot-check page | detected and skipped |

arXiv's title search runs only for citations that look like preprints, or when both Semantic Scholar
and OpenAlex failed, because both index arXiv fully.

## Verification and comparison

A candidate is accepted as the cited work when its title is close enough to the cited one (normalised
fuzzy similarity of at least 90 out of 100), its first author is among the cited authors (or the title
is long, distinctive and nearly identical), and it isn't a correction notice, reply or comment. Records
fetched by the cited DOI, arXiv id or ISBN get a more lenient title check, because the identifier
already points at them. A title that only nearly matches is rejected when the years are two or more
apart, because it is probably a related paper by the same authors (books excepted, since editions span
years).

Field comparison then assigns severities:

| Field | Major | Minor |
|---|---|---|
| Authors | first author not on the record; several cited authors missing | order; missing middle authors; spelling |
| Year | off by 2 or more from every version of the work | off by one; another version's year; book editions |
| Venue | two well-known venues that differ (ICML vs NeurIPS) | naming differences, abbreviations, series |
| DOI / arXiv id | unregistered, or belongs to another work | the DOI of another version of the same work |
| Title | (only for identifier lookups) clearly a different title | case, punctuation, missing subtitle |
| Volume, pages | | different |

When a search's best record has a major issue in a field that varies between versions (year, venue,
authors, title), the remaining search sources are asked as well, and the record with the fewest major
issues, then the fewest minor issues, then the closest year, is kept. This stops reprints, journal
extensions and third-party re-deposits from turning correct citations into mismatches.

## Verdicts

- **Verified** / **Mismatch**: a record was accepted; mismatch when any issue is major.
- **Not found**: nothing accepted, Crossref answered, and Semantic Scholar or OpenAlex answered.
- **Incomplete**: nothing accepted, and that quorum wasn't met because a source failed. The summary
  names the sources that couldn't be reached and why.
- **Can't check**: the classifier ruled the entry out (web page, software, dataset, standard,
  patent, no title), or a book, thesis or report wasn't found.

## Failure handling

The HTTP layer distinguishes answers from failures, because a failure must never read as "not found":

- 200 is data. A record fetched by its identifier is cached for 30 days; a search answer (or a batch
  lookup that leaves unknown ids out) for 2 days, because new papers get indexed. 404 is a definite
  "no such record", cached for 2 days for the same reason. `--offline` answers from the cache even
  with expired entries; online runs ignore them.
- 429, 5xx and timeouts are retried with exponential backoff and `Retry-After`; a `Retry-After` longer
  than a minute marks the source unavailable for that long.
- 202 responses and 2xx bodies of the wrong kind (an HTML bot check where JSON was expected) mark the
  source unavailable for the rest of the run. So do 401 and 403.
- Five consecutive failures open a circuit breaker for a minute; references checked meanwhile record
  the source as unavailable without sending requests.
- Errors are never cached. Credentials are stripped from cache keys, stored URLs and log lines.
