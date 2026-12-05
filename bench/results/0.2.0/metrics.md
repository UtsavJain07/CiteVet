# Benchmark metrics: CiteVet 0.2.0

Recomputed by `python -m bench.metrics` from the result lines in this folder. Flagged means a `not_found` or `mismatch` verdict; intervals are 95% Wilson intervals.

Adjudication decisions: citation_error 3, tool_error 70.

## Dev split

### Verdicts, detection and false alarms

| Dataset | Config | n | Verified | Mismatch | Not found | Can't check | Incomplete | Recall | False alarms | False alarms (adjudicated) | F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| real | full | 147 | 142 | 1 | 0 | 4 | 0 | — | 0.7% (0.1–3.8) | 0.0% (0.0–2.6) | — |
| real | crossref | 147 | 125 | 0 | 18 | 4 | 0 | — | 12.2% (7.9–18.5) | 11.6% (7.4–17.9) | — |
| real | ids | 147 | 72 | 0 | 1 | 74 | 0 | — | 0.7% (0.1–3.8) | 0.0% (0.0–2.6) | — |
| seeded | full | 70 | 1 | 48 | 21 | 0 | 0 | 98.6% (92.3–99.7) | — | — | — |
| seeded | crossref | 70 | 0 | 38 | 32 | 0 | 0 | 100.0% (94.8–100.0) | — | — | — |
| seeded | ids | 70 | 0 | 11 | 18 | 41 | 0 | 41.4% (30.6–53.1) | — | — | — |
| iclr2026 | full | 20 | 0 | 5 | 15 | 0 | 0 | 100.0% (83.9–100.0) | — | — | — |
| iclr2026 | crossref | 20 | 1 | 1 | 17 | 1 | 0 | 90.0% (69.9–97.2) | — | — | — |
| iclr2026 | ids | 20 | 0 | 1 | 8 | 11 | 0 | 45.0% (25.8–65.8) | — | — | — |
| all datasets | full | 237 | 143 | 54 | 36 | 4 | 0 | 98.9% (94.0–99.8) | 0.7% (0.1–3.8) | 0.0% (0.0–2.6) | 0.99 |
| all datasets | crossref | 237 | 126 | 39 | 67 | 5 | 0 | 97.8% (92.3–99.4) | 12.2% (7.9–18.5) | 11.6% (7.4–17.9) | 0.90 |
| all datasets | ids | 237 | 72 | 12 | 27 | 126 | 0 | 42.2% (32.5–52.5) | 0.7% (0.1–3.8) | 0.0% (0.0–2.6) | 0.59 |

### Recall per fault

Expected outcome: the share of seeded faults with the verdict they should get, `not_found` for invented and chimera entries and `mismatch` with a major issue on the altered field for the others.

| Dataset | Config | Fault | Flagged | Recall | Expected outcome |
| :--- | :--- | :--- | ---: | ---: | ---: |
| seeded | full | chimera | 10/10 | 100.0% (72.2–100.0) | 100.0% (72.2–100.0) |
| seeded | full | fake_doi | 10/10 | 100.0% (72.2–100.0) | 90.0% (59.6–98.2) |
| seeded | full | invented | 10/10 | 100.0% (72.2–100.0) | 100.0% (72.2–100.0) |
| seeded | full | swapped_doi | 10/10 | 100.0% (72.2–100.0) | 100.0% (72.2–100.0) |
| seeded | full | wrong_authors | 10/10 | 100.0% (72.2–100.0) | 100.0% (72.2–100.0) |
| seeded | full | wrong_venue | 9/10 | 90.0% (59.6–98.2) | 90.0% (59.6–98.2) |
| seeded | full | wrong_year | 10/10 | 100.0% (72.2–100.0) | 100.0% (72.2–100.0) |
| seeded | crossref | chimera | 10/10 | 100.0% (72.2–100.0) | 100.0% (72.2–100.0) |
| seeded | crossref | fake_doi | 10/10 | 100.0% (72.2–100.0) | 90.0% (59.6–98.2) |
| seeded | crossref | invented | 10/10 | 100.0% (72.2–100.0) | 100.0% (72.2–100.0) |
| seeded | crossref | swapped_doi | 10/10 | 100.0% (72.2–100.0) | 70.0% (39.7–89.2) |
| seeded | crossref | wrong_authors | 10/10 | 100.0% (72.2–100.0) | 60.0% (31.3–83.2) |
| seeded | crossref | wrong_venue | 10/10 | 100.0% (72.2–100.0) | 70.0% (39.7–89.2) |
| seeded | crossref | wrong_year | 10/10 | 100.0% (72.2–100.0) | 80.0% (49.0–94.3) |
| seeded | ids | chimera | 0/10 | 0.0% (0.0–27.8) | 0.0% (0.0–27.8) |
| seeded | ids | fake_doi | 10/10 | 100.0% (72.2–100.0) | 0.0% (0.0–27.8) |
| seeded | ids | invented | 0/10 | 0.0% (0.0–27.8) | 0.0% (0.0–27.8) |
| seeded | ids | swapped_doi | 10/10 | 100.0% (72.2–100.0) | 20.0% (5.7–51.0) |
| seeded | ids | wrong_authors | 3/10 | 30.0% (10.8–60.3) | 30.0% (10.8–60.3) |
| seeded | ids | wrong_venue | 3/10 | 30.0% (10.8–60.3) | 30.0% (10.8–60.3) |
| seeded | ids | wrong_year | 3/10 | 30.0% (10.8–60.3) | 30.0% (10.8–60.3) |
| iclr2026 | full | iclr2026 | 20/20 | 100.0% (83.9–100.0) | — |
| iclr2026 | crossref | iclr2026 | 18/20 | 90.0% (69.9–97.2) | — |
| iclr2026 | ids | iclr2026 | 9/20 | 45.0% (25.8–65.8) | — |

## Test split

### Verdicts, detection and false alarms

| Dataset | Config | n | Verified | Mismatch | Not found | Can't check | Incomplete | Recall | False alarms | False alarms (adjudicated) | F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| real | full | 342 | 316 | 7 | 4 | 15 | 0 | — | 3.2% (1.8–5.7) | 2.6% (1.4–5.0) | — |
| real | crossref | 342 | 279 | 6 | 40 | 17 | 0 | — | 13.5% (10.2–17.5) | 12.9% (9.8–16.9) | — |
| real | ids | 342 | 124 | 2 | 0 | 182 | 34 | — | 0.6% (0.2–2.1) | 0.6% (0.2–2.1) | — |
| seeded | full | 70 | 2 | 49 | 19 | 0 | 0 | 97.1% (90.2–99.2) | — | — | — |
| seeded | crossref | 70 | 1 | 44 | 25 | 0 | 0 | 98.6% (92.3–99.7) | — | — | — |
| seeded | ids | 70 | 0 | 15 | 17 | 38 | 0 | 45.7% (34.6–57.3) | — | — | — |
| iclr2026 | full | 40 | 0 | 4 | 32 | 4 | 0 | 90.0% (76.9–96.0) | — | — | — |
| iclr2026 | crossref | 40 | 0 | 2 | 33 | 5 | 0 | 87.5% (73.9–94.5) | — | — | — |
| iclr2026 | ids | 40 | 0 | 1 | 9 | 30 | 0 | 25.0% (14.2–40.2) | — | — | — |
| check_hallucinations | full | 47 | 33 | 5 | 6 | 3 | 0 | 80.0% (49.0–94.3) | 8.1% (2.8–21.3) | 8.1% (2.8–21.3) | 0.76 |
| check_hallucinations | crossref | 47 | 26 | 4 | 13 | 4 | 0 | 80.0% (49.0–94.3) | 24.3% (13.4–40.1) | 24.3% (13.4–40.1) | 0.59 |
| check_hallucinations | ids | 47 | 3 | 2 | 1 | 41 | 0 | 30.0% (10.8–60.3) | 0.0% (0.0–9.4) | 0.0% (0.0–9.4) | 0.46 |
| all datasets | full | 499 | 351 | 65 | 61 | 22 | 0 | 93.3% (87.4–96.6) | 3.7% (2.2–6.1) | 3.2% (1.8–5.5) | 0.91 |
| all datasets | crossref | 499 | 306 | 56 | 111 | 26 | 0 | 93.3% (87.4–96.6) | 14.5% (11.3–18.4) | 14.1% (10.9–17.9) | 0.78 |
| all datasets | ids | 499 | 127 | 20 | 27 | 291 | 34 | 37.5% (29.4–46.4) | 0.5% (0.1–1.9) | 0.5% (0.1–1.9) | 0.54 |

### Recall per fault

Expected outcome: the share of seeded faults with the verdict they should get, `not_found` for invented and chimera entries and `mismatch` with a major issue on the altered field for the others.

| Dataset | Config | Fault | Flagged | Recall | Expected outcome |
| :--- | :--- | :--- | ---: | ---: | ---: |
| seeded | full | chimera | 9/10 | 90.0% (59.6–98.2) | 90.0% (59.6–98.2) |
| seeded | full | fake_doi | 10/10 | 100.0% (72.2–100.0) | 100.0% (72.2–100.0) |
| seeded | full | invented | 10/10 | 100.0% (72.2–100.0) | 100.0% (72.2–100.0) |
| seeded | full | swapped_doi | 10/10 | 100.0% (72.2–100.0) | 100.0% (72.2–100.0) |
| seeded | full | wrong_authors | 10/10 | 100.0% (72.2–100.0) | 100.0% (72.2–100.0) |
| seeded | full | wrong_venue | 9/10 | 90.0% (59.6–98.2) | 90.0% (59.6–98.2) |
| seeded | full | wrong_year | 10/10 | 100.0% (72.2–100.0) | 100.0% (72.2–100.0) |
| seeded | crossref | chimera | 9/10 | 90.0% (59.6–98.2) | 90.0% (59.6–98.2) |
| seeded | crossref | fake_doi | 10/10 | 100.0% (72.2–100.0) | 100.0% (72.2–100.0) |
| seeded | crossref | invented | 10/10 | 100.0% (72.2–100.0) | 100.0% (72.2–100.0) |
| seeded | crossref | swapped_doi | 10/10 | 100.0% (72.2–100.0) | 70.0% (39.7–89.2) |
| seeded | crossref | wrong_authors | 10/10 | 100.0% (72.2–100.0) | 80.0% (49.0–94.3) |
| seeded | crossref | wrong_venue | 10/10 | 100.0% (72.2–100.0) | 100.0% (72.2–100.0) |
| seeded | crossref | wrong_year | 10/10 | 100.0% (72.2–100.0) | 90.0% (59.6–98.2) |
| seeded | ids | chimera | 0/10 | 0.0% (0.0–27.8) | 0.0% (0.0–27.8) |
| seeded | ids | fake_doi | 10/10 | 100.0% (72.2–100.0) | 20.0% (5.7–51.0) |
| seeded | ids | invented | 0/10 | 0.0% (0.0–27.8) | 0.0% (0.0–27.8) |
| seeded | ids | swapped_doi | 10/10 | 100.0% (72.2–100.0) | 10.0% (1.8–40.4) |
| seeded | ids | wrong_authors | 7/10 | 70.0% (39.7–89.2) | 70.0% (39.7–89.2) |
| seeded | ids | wrong_venue | 3/10 | 30.0% (10.8–60.3) | 30.0% (10.8–60.3) |
| seeded | ids | wrong_year | 2/10 | 20.0% (5.7–51.0) | 20.0% (5.7–51.0) |
| iclr2026 | full | iclr2026 | 36/40 | 90.0% (76.9–96.0) | — |
| iclr2026 | crossref | iclr2026 | 35/40 | 87.5% (73.9–94.5) | — |
| iclr2026 | ids | iclr2026 | 10/40 | 25.0% (14.2–40.2) | — |
| check_hallucinations | full | invented_field | 4/6 | 66.7% (30.0–90.3) | — |
| check_hallucinations | full | invented_title | 4/4 | 100.0% (51.0–100.0) | — |
| check_hallucinations | crossref | invented_field | 4/6 | 66.7% (30.0–90.3) | — |
| check_hallucinations | crossref | invented_title | 4/4 | 100.0% (51.0–100.0) | — |
| check_hallucinations | ids | invented_field | 3/6 | 50.0% (18.8–81.2) | — |
| check_hallucinations | ids | invented_title | 0/4 | 0.0% (0.0–49.0) | — |

## Cost per check

Per check, over every session in `run_meta.json`: wall-clock seconds, network requests (retries included) and calls (requests plus cache hits). A warm cache lowers requests and seconds but not calls. The LLM columns count requests to Groq, calls (requests plus cached answers) and tokens (prompt and answer, reasoning included), for the configs that use the language model.

| Dataset | Config | Checks | Seconds | Requests | Calls | LLM requests | LLM calls | LLM tokens | Requests by source |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| real | full | 1566 | 0.58 | 0.41 | 1.17 | — | — | — | crossref 0.29, datacite 0.00, openalex 0.04, semanticscholar 0.05, arxiv 0.02, dblp 0.01, doiorg 0.00, openlibrary 0.01 |
| real | crossref | 489 | 0.09 | 0.09 | 0.99 | — | — | — | crossref 0.09 |
| real | ids | 489 | 0.12 | 0.01 | 0.42 | — | — | — | crossref 0.00, arxiv 0.01 |
| seeded | full | 210 | 2.53 | 2.10 | 3.36 | — | — | — | crossref 0.65, datacite 0.10, doiorg 0.10, openalex 0.69, semanticscholar 0.45, arxiv 0.10, dblp 0.01 |
| seeded | crossref | 140 | 0.02 | 0.01 | 1.57 | — | — | — | crossref 0.01 |
| seeded | ids | 140 | 0.33 | 0.05 | 0.76 | — | — | — | arxiv 0.05 |
| iclr2026 | full | 120 | 1.32 | 0.97 | 3.73 | — | — | — | openalex 0.56, semanticscholar 0.32, arxiv 0.05, dblp 0.04 |
| iclr2026 | crossref | 60 | 0.06 | 0.03 | 1.02 | — | — | — | crossref 0.03 |
| iclr2026 | ids | 60 | 0.00 | 0.00 | 0.07 | — | — | — | — |
| check_hallucinations | full | 47 | 0.63 | 0.89 | 2.19 | — | — | — | openalex 0.60, semanticscholar 0.28, dblp 0.02 |
| check_hallucinations | crossref | 47 | 0.00 | 0.00 | 1.15 | — | — | — | — |
| check_hallucinations | ids | 47 | 0.00 | 0.00 | 0.30 | — | — | — | — |
