# Benchmark metrics: CiteVet 0.3.0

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
| citeresolve | raw | 20 | 6 | 0 | 14 | 0 | 0 | 70.0% (48.1–85.5) | — | — | — |
| citeresolve | full | 20 | 3 | 5 | 11 | 1 | 0 | 80.0% (58.4–91.9) | — | — | — |
| citeresolve | llm | 20 | 2 | 6 | 12 | 0 | 0 | 90.0% (69.9–97.2) | — | — | — |
| citeresolve | agent | 20 | 2 | 7 | 11 | 0 | 0 | 90.0% (69.9–97.2) | — | — | — |
| all datasets | raw | 20 | 6 | 0 | 14 | 0 | 0 | 70.0% (48.1–85.5) | — | — | — |
| all datasets | full | 257 | 146 | 59 | 47 | 5 | 0 | 95.5% (89.8–98.0) | 0.7% (0.1–3.8) | 0.0% (0.0–2.6) | 0.97 |
| all datasets | llm | 20 | 2 | 6 | 12 | 0 | 0 | 90.0% (69.9–97.2) | — | — | — |
| all datasets | agent | 20 | 2 | 7 | 11 | 0 | 0 | 90.0% (69.9–97.2) | — | — | — |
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
| citeresolve | raw | recoverable | 6/12 | 50.0% (25.4–74.6) | — |
| citeresolve | raw | unrecoverable | 8/8 | 100.0% (67.6–100.0) | — |
| citeresolve | full | recoverable | 9/12 | 75.0% (46.8–91.1) | — |
| citeresolve | full | unrecoverable | 7/8 | 87.5% (52.9–97.8) | — |
| citeresolve | llm | recoverable | 10/12 | 83.3% (55.2–95.3) | — |
| citeresolve | llm | unrecoverable | 8/8 | 100.0% (67.6–100.0) | — |
| citeresolve | agent | recoverable | 10/12 | 83.3% (55.2–95.3) | — |
| citeresolve | agent | unrecoverable | 8/8 | 100.0% (67.6–100.0) | — |

## Test split

### Verdicts, detection and false alarms

| Dataset | Config | n | Verified | Mismatch | Not found | Can't check | Incomplete | Recall | False alarms | False alarms (adjudicated) | F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| real | full | 342 | 320 | 5 | 3 | 14 | 0 | — | 2.3% (1.2–4.5) | 2.1% (1.0–4.2) | — |
| real | crossref | 342 | 279 | 6 | 40 | 17 | 0 | — | 13.5% (10.2–17.5) | 12.9% (9.8–16.9) | — |
| real | ids | 342 | 156 | 3 | 0 | 182 | 1 | — | 0.9% (0.3–2.5) | 0.9% (0.3–2.6) | — |
| seeded | full | 70 | 2 | 49 | 19 | 0 | 0 | 97.1% (90.2–99.2) | — | — | — |
| seeded | crossref | 70 | 1 | 44 | 25 | 0 | 0 | 98.6% (92.3–99.7) | — | — | — |
| seeded | ids | 70 | 0 | 15 | 17 | 38 | 0 | 45.7% (34.6–57.3) | — | — | — |
| iclr2026 | full | 40 | 0 | 4 | 32 | 4 | 0 | 90.0% (76.9–96.0) | — | — | — |
| iclr2026 | crossref | 40 | 0 | 2 | 33 | 5 | 0 | 87.5% (73.9–94.5) | — | — | — |
| iclr2026 | ids | 40 | 0 | 1 | 9 | 30 | 0 | 25.0% (14.2–40.2) | — | — | — |
| citeresolve | raw | 50 | 18 | 0 | 30 | 2 | 0 | 60.0% (46.2–72.4) | — | — | — |
| citeresolve | full | 50 | 7 | 16 | 24 | 3 | 0 | 80.0% (67.0–88.8) | — | — | — |
| citeresolve | llm | 50 | 6 | 19 | 22 | 3 | 0 | 82.0% (69.2–90.2) | — | — | — |
| citeresolve | agent | 50 | 6 | 19 | 22 | 3 | 0 | 82.0% (69.2–90.2) | — | — | — |
| badalova_mayr | raw | 104 | 61 | 2 | 28 | 1 | 12 | 55.6% (39.6–70.5) | 14.7% (8.2–25.0) | 14.7% (8.2–25.0) | 0.61 |
| badalova_mayr | full | 104 | 63 | 6 | 28 | 7 | 0 | 77.8% (61.9–88.3) | 8.8% (4.1–17.9) | 8.8% (4.1–17.9) | 0.80 |
| badalova_mayr | llm | 104 | 63 | 9 | 25 | 7 | 0 | 80.6% (65.0–90.2) | 7.4% (3.2–16.1) | 7.4% (3.2–16.1) | 0.83 |
| badalova_mayr | agent | 104 | 62 | 10 | 25 | 7 | 0 | 83.3% (68.1–92.1) | 7.4% (3.2–16.1) | 7.4% (3.2–16.1) | 0.85 |
| check_hallucinations | full | 47 | 34 | 5 | 5 | 3 | 0 | 80.0% (49.0–94.3) | 5.4% (1.5–17.7) | 5.4% (1.5–17.7) | 0.80 |
| check_hallucinations | crossref | 47 | 26 | 4 | 13 | 4 | 0 | 80.0% (49.0–94.3) | 24.3% (13.4–40.1) | 24.3% (13.4–40.1) | 0.59 |
| check_hallucinations | ids | 47 | 3 | 2 | 1 | 41 | 0 | 30.0% (10.8–60.3) | 0.0% (0.0–9.4) | 0.0% (0.0–9.4) | 0.46 |
| all datasets | raw | 154 | 79 | 2 | 58 | 3 | 12 | 58.1% (47.6–68.0) | 14.7% (8.2–25.0) | 14.7% (8.2–25.0) | 0.68 |
| all datasets | full | 653 | 426 | 85 | 111 | 31 | 0 | 87.4% (82.1–91.2) | 3.6% (2.2–5.7) | 3.4% (2.1–5.5) | 0.90 |
| all datasets | llm | 154 | 69 | 28 | 47 | 10 | 0 | 81.4% (71.9–88.2) | 7.4% (3.2–16.1) | 7.4% (3.2–16.1) | 0.87 |
| all datasets | agent | 154 | 68 | 29 | 47 | 10 | 0 | 82.6% (73.2–89.1) | 7.4% (3.2–16.1) | 7.4% (3.2–16.1) | 0.88 |
| all datasets | crossref | 499 | 306 | 56 | 111 | 26 | 0 | 93.3% (87.4–96.6) | 14.5% (11.3–18.4) | 14.1% (10.9–17.9) | 0.78 |
| all datasets | ids | 499 | 159 | 21 | 27 | 291 | 1 | 37.5% (29.4–46.4) | 0.8% (0.3–2.3) | 0.8% (0.3–2.3) | 0.54 |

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
| citeresolve | raw | recoverable | 10/30 | 33.3% (19.2–51.2) | — |
| citeresolve | raw | unrecoverable | 20/20 | 100.0% (83.9–100.0) | — |
| citeresolve | full | recoverable | 20/30 | 66.7% (48.8–80.8) | — |
| citeresolve | full | unrecoverable | 20/20 | 100.0% (83.9–100.0) | — |
| citeresolve | llm | recoverable | 21/30 | 70.0% (52.1–83.3) | — |
| citeresolve | llm | unrecoverable | 20/20 | 100.0% (83.9–100.0) | — |
| citeresolve | agent | recoverable | 21/30 | 70.0% (52.1–83.3) | — |
| citeresolve | agent | unrecoverable | 20/20 | 100.0% (83.9–100.0) | — |
| badalova_mayr | raw | problematic | 20/36 | 55.6% (39.6–70.5) | — |
| badalova_mayr | full | problematic | 28/36 | 77.8% (61.9–88.3) | — |
| badalova_mayr | llm | problematic | 29/36 | 80.6% (65.0–90.2) | — |
| badalova_mayr | agent | problematic | 30/36 | 83.3% (68.1–92.1) | — |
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
| real | full | 489 | 1.32 | 0.54 | 1.12 | — | — | — | crossref 0.50, semanticscholar 0.03, dblp 0.00 |
| real | crossref | 489 | 0.20 | 0.09 | 0.98 | — | — | — | crossref 0.09 |
| real | ids | 489 | 0.03 | 0.01 | 0.43 | — | — | — | crossref 0.00, arxiv 0.01 |
| seeded | full | 140 | 1.98 | 0.97 | 3.14 | — | — | — | crossref 0.67, openalex 0.03, semanticscholar 0.25, arxiv 0.01, dblp 0.01 |
| seeded | crossref | 140 | 0.12 | 0.04 | 1.57 | — | — | — | crossref 0.04 |
| seeded | ids | 140 | 0.00 | 0.00 | 0.73 | — | — | — | — |
| iclr2026 | full | 60 | 2.54 | 1.08 | 3.88 | — | — | — | crossref 0.97, semanticscholar 0.08, dblp 0.03 |
| iclr2026 | crossref | 60 | 0.06 | 0.03 | 1.02 | — | — | — | crossref 0.03 |
| iclr2026 | ids | 60 | 0.00 | 0.00 | 0.07 | — | — | — | — |
| citeresolve | raw | 249 | 1.28 | 0.82 | 2.03 | — | — | — | crossref 0.22, semanticscholar 0.37, arxiv 0.20, dblp 0.02 |
| citeresolve | full | 145 | 0.93 | 0.90 | 2.32 | — | — | — | openalex 0.41, semanticscholar 0.41, arxiv 0.05, dblp 0.02 |
| citeresolve | llm | 140 | 0.85 | 0.48 | 2.41 | 0.04 | 0.04 | 42 | openalex 0.15, semanticscholar 0.31, arxiv 0.01, dblp 0.01 |
| citeresolve | agent | 140 | 3.63 | 1.21 | 3.14 | 0.86 | 0.90 | 983 | crossref 0.41, datacite 0.01, openalex 0.11, semanticscholar 0.41, arxiv 0.22, openlibrary 0.01, dblp 0.02 |
| badalova_mayr | raw | 232 | 1.39 | 0.93 | 1.67 | — | — | — | crossref 0.35, datacite 0.04, doiorg 0.01, semanticscholar 0.36, arxiv 0.15, dblp 0.01 |
| badalova_mayr | full | 221 | 0.30 | 0.37 | 1.65 | — | — | — | crossref 0.01, openalex 0.20, semanticscholar 0.14, arxiv 0.01, dblp 0.01 |
| badalova_mayr | llm | 223 | 0.52 | 0.29 | 1.71 | 0.04 | 0.04 | 66 | openalex 0.09, semanticscholar 0.07, arxiv 0.11, dblp 0.01 |
| badalova_mayr | agent | 208 | 1.68 | 0.73 | 2.18 | 0.39 | 0.43 | 432 | crossref 0.13, openalex 0.12, semanticscholar 0.38, arxiv 0.09, dblp 0.01 |
| check_hallucinations | full | 47 | 2.27 | 1.11 | 2.13 | — | — | — | crossref 0.83, semanticscholar 0.26, dblp 0.02 |
| check_hallucinations | crossref | 47 | 0.00 | 0.00 | 1.15 | — | — | — | — |
| check_hallucinations | ids | 47 | 0.00 | 0.00 | 0.30 | — | — | — | — |

## Badalova & Mayr comparison

| Tool | Answered | TP | FP | TN | FN | Precision | Recall | F1 | FPR | Unchecked |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bibCheck | 104/104 | 15 | 17 | 51 | 21 | 46.9% (30.9–63.6) | 41.7% (27.1–57.8) | 0.44 | 25.0% (16.2–36.4) | — |
| CheckIfExist | 104/104 | 31 | 34 | 34 | 5 | 47.7% (36.0–59.6) | 86.1% (71.3–93.9) | 0.61 | 50.0% (38.4–61.6) | — |
| Hallucinator | 104/104 | 30 | 27 | 41 | 6 | 52.6% (39.9–65.0) | 83.3% (68.1–92.1) | 0.65 | 39.7% (28.9–51.6) | — |
| HalluCiteChecker | 104/104 | 18 | 20 | 48 | 18 | 47.4% (32.5–62.7) | 50.0% (34.5–65.5) | 0.49 | 29.4% (19.9–41.1) | — |
| HalRef | 104/104 | 27 | 50 | 18 | 9 | 35.1% (25.3–46.2) | 75.0% (58.9–86.2) | 0.48 | 73.5% (62.0–82.6) | — |
| RefChecker | 104/104 | 34 | 34 | 34 | 2 | 50.0% (38.4–61.6) | 94.4% (81.9–98.5) | 0.65 | 50.0% (38.4–61.6) | — |
| CiteVet (raw) | 104/104 | 20 | 10 | 58 | 16 | 66.7% (48.8–80.8) | 55.6% (39.6–70.5) | 0.61 | 14.7% (8.2–25.0) | 13 |
| CiteVet (full) | 104/104 | 28 | 6 | 62 | 8 | 82.4% (66.5–91.7) | 77.8% (61.9–88.3) | 0.80 | 8.8% (4.1–17.9) | 7 |
| CiteVet (llm) | 104/104 | 29 | 5 | 63 | 7 | 85.3% (69.9–93.6) | 80.6% (65.0–90.2) | 0.83 | 7.4% (3.2–16.1) | 7 |
| CiteVet (agent) | 104/104 | 30 | 5 | 63 | 6 | 85.7% (70.6–93.7) | 83.3% (68.1–92.1) | 0.85 | 7.4% (3.2–16.1) | 7 |
