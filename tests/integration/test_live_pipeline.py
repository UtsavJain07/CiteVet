"""A live end-to-end check of well-known references and two invented ones.

Run with ``CITEVET_LIVE=1``. The run sends about fifteen to twenty requests: most references are
settled by one DOI, arXiv or ISBN lookup, and only the two invented ones reach the search
budgets of Semantic Scholar and OpenAlex. Real papers must never come out "not found" or
"mismatch", and invented ones must never be "verified". When throttled sources leave real
references incomplete, the test is skipped rather than failed.
"""

from __future__ import annotations

import dataclasses
from collections.abc import AsyncIterator

import pytest

from citevet import api
from citevet.config import Settings, source_policies
from citevet.models import Flag, Verdict
from citevet.net.http import HttpClient

pytestmark = pytest.mark.live

BIB = r"""
@article{lecun2015deep,
  title   = {Deep learning},
  author  = {LeCun, Yann and Bengio, Yoshua and Hinton, Geoffrey},
  journal = {Nature},
  volume  = {521},
  pages   = {436--444},
  year    = {2015},
  doi     = {10.1038/nature14539}
}

@inproceedings{vaswani2017attention,
  title         = {Attention Is All You Need},
  author        = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and others},
  booktitle     = {Advances in Neural Information Processing Systems},
  year          = {2017},
  eprint        = {1706.03762},
  archivePrefix = {arXiv}
}

@article{silver2016mastering,
  title   = {Mastering the game of {Go} with deep neural networks and tree search},
  author  = {Silver, David and Huang, Aja and Maddison, Chris J. and others},
  journal = {Nature},
  volume  = {529},
  pages   = {484--489},
  year    = {2016}
}

@article{wakefield1998ileal,
  title   = {Ileal-lymphoid-nodular hyperplasia, non-specific colitis, and pervasive
             developmental disorder in children},
  author  = {Wakefield, Andrew J. and Murch, Simon H. and Anthony, A. and others},
  journal = {The Lancet},
  volume  = {351},
  pages   = {637--641},
  year    = {1998},
  doi     = {10.1016/S0140-6736(97)11096-0}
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

@article{doe2022neural,
  title   = {Neural scaling laws for citation verification in large bibliographies},
  author  = {Doe, Jane and Roe, Richard},
  journal = {Nature},
  volume  = {601},
  pages   = {77--81},
  year    = {2022},
  doi     = {10.1038/s41586-022-99999-x}
}
"""

REAL = (
    "lecun2015deep",
    "vaswani2017attention",
    "silver2016mastering",
    "wakefield1998ileal",
    "goodfellow2016deep",
)
INVENTED = ("smith2021quantum", "doe2022neural")


@pytest.fixture
async def http(settings: Settings) -> AsyncIterator[HttpClient]:
    policies = source_policies(settings)
    # One retry is enough to tell a throttled source from a passing hiccup.
    for name in ("semanticscholar", "arxiv"):
        policies[name] = dataclasses.replace(policies[name], max_retries=1)
    async with HttpClient(settings, policies=policies) as client:
        yield client


async def test_known_and_invented_references(http: HttpClient, settings: Settings) -> None:
    report = await api.acheck_bib_text(BIB, settings=settings, input_name="live.bib", http=http)

    results = {result.reference.id: result for result in report.results}
    assert list(results) == [*REAL, *INVENTED]
    for key in REAL:
        assert results[key].verdict not in (Verdict.NOT_FOUND, Verdict.MISMATCH), (
            f"{key}: {results[key].summary}"
        )
    for key in INVENTED:
        assert results[key].verdict in (Verdict.NOT_FOUND, Verdict.INCOMPLETE), (
            f"{key}: {results[key].summary}"
        )
    unreached = [key for key in REAL if results[key].verdict is Verdict.INCOMPLETE]
    if unreached:
        pytest.skip(f"sources could not be reached for {', '.join(unreached)}")

    assert {key: results[key].verdict for key in REAL} == dict.fromkeys(REAL, Verdict.VERIFIED)
    assert Flag.RETRACTED in results["wakefield1998ileal"].flags
    assert results["silver2016mastering"].suggested_doi == "10.1038/nature16961"
    match = results["vaswani2017attention"].match
    assert match is not None
    assert match.method == "arxiv_id"
    assert [issue.message for issue in results["doe2022neural"].major_issues] == [
        "DOI 10.1038/s41586-022-99999-x is not registered"
    ]
    assert sum(stats.requests for stats in report.stats.sources.values()) <= 30
