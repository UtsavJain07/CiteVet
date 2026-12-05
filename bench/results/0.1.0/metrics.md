# Benchmark metrics: CiteVet 0.1.0

Recomputed by `python -m bench.metrics` from the result lines in this folder. Flagged means a `not_found` or `mismatch` verdict; intervals are 95% Wilson intervals.

Adjudication decisions: citation_error 3, tool_error 70.

## Dev split

### Verdicts, detection and false alarms

| Dataset | Config | n | Verified | Mismatch | Not found | Can't check | Incomplete | Recall | False alarms | False alarms (adjudicated) | F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| iclr2026 | full | 20 | 1 | 3 | 15 | 1 | 0 | 90.0% (69.9–97.2) | — | — | — |
| all datasets | full | 20 | 1 | 3 | 15 | 1 | 0 | 90.0% (69.9–97.2) | — | — | — |

### Recall per fault

Expected outcome: the share of seeded faults with the verdict they should get, `not_found` for invented and chimera entries and `mismatch` with a major issue on the altered field for the others.

| Dataset | Config | Fault | Flagged | Recall | Expected outcome |
| :--- | :--- | :--- | ---: | ---: | ---: |
| iclr2026 | full | iclr2026 | 18/20 | 90.0% (69.9–97.2) | — |

## Test split

### Verdicts, detection and false alarms

| Dataset | Config | n | Verified | Mismatch | Not found | Can't check | Incomplete | Recall | False alarms | False alarms (adjudicated) | F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| iclr2026 | full | 40 | 0 | 4 | 32 | 4 | 0 | 90.0% (76.9–96.0) | — | — | — |
| check_hallucinations | full | 47 | 32 | 4 | 8 | 3 | 0 | 80.0% (49.0–94.3) | 10.8% (4.3–24.7) | 10.8% (4.3–24.7) | 0.73 |
| all datasets | full | 87 | 32 | 8 | 40 | 7 | 0 | 88.0% (76.2–94.4) | 10.8% (4.3–24.7) | 10.8% (4.3–24.7) | 0.90 |

### Recall per fault

Expected outcome: the share of seeded faults with the verdict they should get, `not_found` for invented and chimera entries and `mismatch` with a major issue on the altered field for the others.

| Dataset | Config | Fault | Flagged | Recall | Expected outcome |
| :--- | :--- | :--- | ---: | ---: | ---: |
| iclr2026 | full | iclr2026 | 36/40 | 90.0% (76.9–96.0) | — |
| check_hallucinations | full | invented_field | 4/6 | 66.7% (30.0–90.3) | — |
| check_hallucinations | full | invented_title | 4/4 | 100.0% (51.0–100.0) | — |

## Cost per check

Per check, over every session in `run_meta.json`: wall-clock seconds, network requests (retries included) and calls (requests plus cache hits). A warm cache lowers requests and seconds but not calls. The LLM columns count requests to Groq, calls (requests plus cached answers) and tokens (prompt and answer, reasoning included), for the configs that use the language model.

| Dataset | Config | Checks | Seconds | Requests | Calls | LLM requests | LLM calls | LLM tokens | Requests by source |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| iclr2026 | full | 60 | 3.23 | 3.28 | 3.28 | — | — | — | crossref 1.07, openalex 1.10, semanticscholar 0.57, arxiv 0.50, openlibrary 0.03, dblp 0.02 |
| check_hallucinations | full | 47 | 1.18 | 1.72 | 1.79 | — | — | — | crossref 0.96, datacite 0.06, doiorg 0.06, openalex 0.34, semanticscholar 0.26, openlibrary 0.02, dblp 0.02 |
