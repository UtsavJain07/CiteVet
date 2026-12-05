"""A whole run over recorded source responses: real clients, cascade, runner and API.

Every response comes from ``tests/fixtures/sources``; requests that find nothing get the short
"no hits" bodies each API really sends. The .bib below mixes what a real bibliography holds: DOI,
arXiv and ISBN citations, papers found only by searching, a retracted article, a preprint with
a published version, a repeated entry, a web page, an invented paper, a DOI that was never
registered, and a paper whose search fails.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import httpx
from integration.recorded import MISSING_DOI, recorded_fetcher, serve

from citevet import api
from citevet.config import BucketPolicy, Settings, SourcePolicy, source_policies
from citevet.models import AttemptStatus, Flag, Report, Verdict
from citevet.net.cache import SqliteCache
from citevet.net.http import HttpClient

BIB = r"""
@article{lecun2015deep,
  title   = {Deep learning},
  author  = {LeCun, Yann and Bengio, Yoshua and Hinton, Geoffrey},
  journal = {Nature},
  volume  = {521},
  number  = {7553},
  pages   = {436--444},
  year    = {2015},
  doi     = {10.1038/nature14539}
}

@article{wakefield1998ileal,
  title   = {Ileal-lymphoid-nodular hyperplasia, non-specific colitis, and pervasive
             developmental disorder in children},
  author  = {Wakefield, Andrew J. and Murch, Simon H. and Anthony, A. and others},
  journal = {The Lancet},
  volume  = {351},
  number  = {9103},
  pages   = {637--641},
  year    = {1998},
  doi     = {10.1016/S0140-6736(97)11096-0}
}

@inproceedings{vaswani2017attention,
  title         = {Attention Is All You Need},
  author        = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob
                   and Jones, Llion and Gomez, Aidan N. and Kaiser, {\L}ukasz
                   and Polosukhin, Illia},
  booktitle     = {Advances in Neural Information Processing Systems},
  pages         = {5998--6008},
  year          = {2017},
  eprint        = {1706.03762},
  archivePrefix = {arXiv}
}

@article{maldacena1999large,
  title   = {The Large {N} limit of superconformal field theories and supergravity},
  author  = {Maldacena, Juan},
  journal = {arXiv preprint arXiv:hep-th/9711200},
  year    = {1997}
}

@inproceedings{devlin2019bert,
  title     = {{BERT}: Pre-training of Deep Bidirectional Transformers for Language
               Understanding},
  author    = {Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina},
  booktitle = {Proceedings of the 2019 Conference of the North {A}merican Chapter of the
               Association for Computational Linguistics},
  pages     = {4171--4186},
  year      = {2019}
}

@inproceedings{ammar2018construction,
  title     = {Construction of the Literature Graph in Semantic Scholar},
  author    = {Ammar, Waleed and Groeneveld, Dirk and Bhagavatula, Chandra and Beltagy, Iz
               and others},
  booktitle = {Proceedings of NAACL-HLT},
  year      = {2018}
}

@book{goodfellow2016deep,
  title     = {Deep Learning},
  author    = {Goodfellow, Ian and Bengio, Yoshua and Courville, Aaron},
  publisher = {MIT Press},
  year      = {2016},
  isbn      = {978-0262035613}
}

@article{smith2021quantum,
  title   = {Quantum gradient descent for sparse hypergraph transformers},
  author  = {Smith, Jane and Doe, John},
  journal = {Journal of Imaginary Results},
  volume  = {12},
  pages   = {1--20},
  year    = {2021}
}

@article{doe2020missing,
  title   = {Evidence for a missing link in citation networks},
  author  = {Doe, Jane},
  journal = {Nature},
  year    = {2020},
  doi     = {10.1038/citevet-test-missing-0000}
}

@online{pytorch,
  title   = {PyTorch documentation},
  author  = {{PyTorch Contributors}},
  url     = {https://pytorch.org/docs/stable/},
  urldate = {2024-05-01}
}

@inproceedings{tran2019robust,
  title     = {Robust federated distillation under adversarial label noise},
  author    = {Tran, Minh and Nguyen, Linh},
  booktitle = {Proceedings of the International Conference on Machine Learning},
  year      = {2019}
}

@article{lecun2015again,
  title   = {Deep Learning},
  author  = {LeCun, Y. and Bengio, Y. and Hinton, G.},
  journal = {Nature},
  year    = {2015},
  doi     = {10.1038/NATURE14539}
}
"""

EXPECTED: dict[str, Verdict] = {
    "lecun2015deep": Verdict.VERIFIED,
    "wakefield1998ileal": Verdict.VERIFIED,
    "vaswani2017attention": Verdict.VERIFIED,
    "maldacena1999large": Verdict.VERIFIED,
    "devlin2019bert": Verdict.VERIFIED,
    "ammar2018construction": Verdict.VERIFIED,
    "goodfellow2016deep": Verdict.VERIFIED,
    "smith2021quantum": Verdict.NOT_FOUND,
    "doe2020missing": Verdict.NOT_FOUND,
    "pytorch": Verdict.CANT_CHECK,
    "tran2019robust": Verdict.INCOMPLETE,
    "lecun2015again": Verdict.VERIFIED,
}


def _by_id(report: Report) -> dict[str, Any]:
    return {result.reference.id: result for result in report.results}


async def test_recorded_responses_give_the_expected_verdicts(settings: Settings) -> None:
    fetcher = recorded_fetcher()
    progress: list[int] = []

    report = await api.acheck_bib_text(
        BIB,
        settings=settings,
        input_name="refs.bib",
        http=fetcher,
        on_result=lambda result, done, total: progress.append(done),
    )

    results = _by_id(report)
    assert {key: result.verdict for key, result in results.items()} == EXPECTED
    assert list(results) == list(EXPECTED), "results keep input order"
    assert sorted(progress) == list(range(1, len(EXPECTED) + 1))
    assert report.warnings == []

    methods = {
        key: (result.match.work.source, result.match.method)
        for key, result in results.items()
        if result.match
    }
    assert methods == {
        "lecun2015deep": ("crossref", "doi"),
        "wakefield1998ileal": ("crossref", "doi"),
        "vaswani2017attention": ("arxiv", "arxiv_id"),
        "maldacena1999large": ("arxiv", "arxiv_id"),
        "devlin2019bert": ("openalex", "search"),
        "ammar2018construction": ("semanticscholar", "search"),
        "goodfellow2016deep": ("openlibrary", "isbn"),
        "lecun2015again": ("crossref", "doi"),
    }
    flags = {key: result.flags for key, result in results.items() if result.flags}
    assert flags == {
        "wakefield1998ileal": [Flag.RETRACTED],
        "maldacena1999large": [Flag.PUBLISHED_VERSION],
        "devlin2019bert": [Flag.DOI_SUGGESTED],
        "ammar2018construction": [Flag.DOI_SUGGESTED],
        "lecun2015again": [Flag.DUPLICATE],
    }
    assert results["maldacena1999large"].published_version == "10.1023/a:1026654312961"
    assert results["devlin2019bert"].suggested_doi == "10.18653/v1/n19-1423"
    assert results["ammar2018construction"].suggested_doi == "10.18653/v1/n18-3011"
    assert results["lecun2015again"].duplicate_of == "lecun2015deep"

    verified_with_notes = {
        key: [issue.message for issue in result.issues]
        for key, result in results.items()
        if result.verdict is Verdict.VERIFIED and result.issues
    }
    assert verified_with_notes == {
        "goodfellow2016deep": [
            "The citation lists 3 of the record's 4 authors",
            "Year differs: cited 2016, record 2017",
        ]
    }

    assert results["smith2021quantum"].summary == (
        "Not found in Crossref, Semantic Scholar or OpenAlex"
    )
    missing = results["doe2020missing"]
    assert missing.summary == "Not found in Crossref, DataCite, Semantic Scholar or OpenAlex"
    assert [issue.message for issue in missing.issues] == [f"DOI {MISSING_DOI} is not registered"]
    assert results["pytorch"].summary == "Web pages are outside the databases searched"
    assert results["pytorch"].attempts == []
    assert results["tran2019robust"].summary.startswith(
        "No match in Semantic Scholar and OpenAlex; couldn't reach Crossref (HTTP 503"
    )

    # One batched arXiv request; DBLP's bot check is met once and then skipped.
    assert len(fetcher.calls_to("https://export.arxiv.org")) == 1
    assert len(fetcher.calls_to("https://dblp.org")) == 1
    dblp = [a for r in report.results for a in r.attempts if a.source == "dblp"]
    assert len(dblp) == 3
    assert {attempt.status for attempt in dblp} == {AttemptStatus.UNAVAILABLE}


def _fast_policies(settings: Settings) -> dict[str, SourcePolicy]:
    """The real policies with rate limits lifted, so the test does not wait on them."""
    return {
        name: dataclasses.replace(
            policy, buckets=dict.fromkeys(policy.buckets, BucketPolicy(rate=1000.0, burst=1000))
        )
        for name, policy in source_policies(settings).items()
    }


async def _no_wait(seconds: float) -> None:
    return None


def _transport() -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        url = str(request.url.copy_with(query=None))
        status, text, content_type = serve(url, dict(request.url.params))
        return httpx.Response(status, text=text, headers={"content-type": content_type})

    return httpx.MockTransport(handle)


async def _run(settings: Settings, cache: SqliteCache) -> Report:
    async with HttpClient(
        settings,
        policies=_fast_policies(settings),
        cache=cache,
        transport=_transport(),
        sleep=_no_wait,
    ) as client:
        return await api.acheck_bib_text(BIB, settings=settings, http=client)


async def test_rerun_offline_from_the_cache_gives_the_same_verdicts(
    settings: Settings, tmp_path: Path
) -> None:
    cache = SqliteCache(tmp_path / "cache.sqlite3")
    try:
        online = await _run(settings, cache)
        offline = await _run(settings.model_copy(update={"offline": True}), cache)
    finally:
        cache.close()

    assert {key: result.verdict for key, result in _by_id(online).items()} == EXPECTED
    assert {key: result.verdict for key, result in _by_id(offline).items()} == EXPECTED
    answered = (AttemptStatus.MATCH, AttemptStatus.NO_MATCH)
    online_attempts = [a for r in online.results for a in r.attempts if a.status in answered]
    offline_attempts = [a for r in offline.results for a in r.attempts if a.status in answered]
    assert online_attempts
    # Within the first run only the repeated DOI lookup can come from the cache.
    cached_online = {r.reference.id for r in online.results for a in r.attempts if a.cached}
    assert cached_online <= {"lecun2015again"}
    assert len(offline_attempts) == len(online_attempts)
    assert all(attempt.cached for attempt in offline_attempts)
    assert sum(stats.requests for stats in offline.stats.sources.values()) == 0
    assert offline.stats.sources["crossref"].cache_hits > 0
