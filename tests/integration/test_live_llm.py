"""Live checks of the Groq client and the batch parser against the real API.

Three requests when all goes well, one per test. Each test's budget caps its requests (one,
three and one), so retries after a rate limit cannot run away. They need ``GROQ_API_KEY`` in
the environment as well as ``CITEVET_LIVE=1``; the key is never printed. Token counts and
timings are logged at INFO.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import pytest
from rapidfuzz import fuzz

from citevet.config import Settings
from citevet.extract.llm_parse import parse_batch
from citevet.extract.rules import parse_reference
from citevet.llm.client import DEFAULT_MODEL, FALLBACK_MODEL, MODELS, GroqClient
from citevet.llm.schemas import nullable, strict_object
from citevet.match.normalize import normalize_text, normalize_title

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("GROQ_API_KEY"), reason="needs GROQ_API_KEY"),
]

logger = logging.getLogger(__name__)

YEAR_SCHEMA = strict_object({"year": nullable("integer")})
YEAR_PROMPT = "Give the year of publication printed in the reference."

# References printed carelessly enough that the rules leave them alone: titles first, missing
# punctuation, odd separators. Each with its title, first author's family name and year.
MESSY: list[tuple[str, str, str, int | None]] = [
    (
        "Attention is all you need. NIPS 2017. Vaswani et al.",
        "Attention is all you need",
        "Vaswani",
        2017,
    ),
    (
        "OpenAI (2023) GPT-4 Technical Report arXiv 2303.08774",
        "GPT-4 Technical Report",
        "OpenAI",
        2023,
    ),
    (
        "Hochreiter & Schmidhuber 1997 – Long short-term memory – Neural Computation 9(8) "
        "1735-1780",
        "Long short-term memory",
        "Hochreiter",
        1997,
    ),
    (
        "K He et al Deep Residual Learning for Image Recognition CVPR 2016 pp 770 778",
        "Deep Residual Learning for Image Recognition",
        "He",
        2016,
    ),
    (
        "BERT: pre-training of deep bidirectional transformers for language understanding "
        "(Devlin, Chang, Lee, Toutanova; NAACL 2019)",
        "BERT: pre-training of deep bidirectional transformers for language understanding",
        "Devlin",
        2019,
    ),
    (
        "Silver D et al 2016 Mastering the game of Go with deep neural networks and tree search "
        "Nature 529 484",
        "Mastering the game of Go with deep neural networks and tree search",
        "Silver",
        2016,
    ),
    (
        "Kingma and Ba, Adam: a method for stochastic optimization, ICLR 2015",
        "Adam: a method for stochastic optimization",
        "Kingma",
        2015,
    ),
    (
        "Ronneberger O, Fischer P & Brox T. U-net — convolutional networks for biomedical image "
        "segmentation, MICCAI 15",
        "U-net — convolutional networks for biomedical image segmentation",
        "Ronneberger",
        None,
    ),
    (
        "Goodfellow et al. 2014 Generative Adversarial Nets, in NeurIPS 27, 2672-2680",
        "Generative Adversarial Nets",
        "Goodfellow",
        2014,
    ),
    (
        "LeCun Y; Bengio Y; Hinton G - Deep learning - Nature (2015) 521:436-444",
        "Deep learning",
        "LeCun",
        2015,
    ),
    (
        "Mikolov T. et al.: Efficient Estimation of Word Representations in Vector Space (2013), "
        "arXiv 1301.3781",
        "Efficient Estimation of Word Representations in Vector Space",
        "Mikolov",
        2013,
    ),
    (
        "Rumelhart, Hinton & Williams 1986 Learning representations by back-propagating errors "
        "Nature 323 533–536",
        "Learning representations by back-propagating errors",
        "Rumelhart",
        1986,
    ),
]


def live_settings(tmp_path: Path, max_llm_calls: int) -> Settings:
    """Settings for one test: help on, the key from the environment, files under ``tmp_path``."""
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm=True,
        cache_path=tmp_path / "http-cache.sqlite3",
        user_agent="citevet-tests",
        max_llm_calls=max_llm_calls,
    )


def report(client: GroqClient, label: str) -> None:
    for call in client.history:
        logger.info(
            "%s: %s %s, %d prompt + %d completion tokens (%d reasoning), %d ms",
            label,
            call.model,
            call.outcome,
            call.prompt_tokens,
            call.completion_tokens,
            call.reasoning_tokens,
            call.elapsed_ms,
        )


def limits(caplog: pytest.LogCaptureFixture) -> None:
    for record in caplog.records:
        if record.name == "citevet.llm.client" and "left" in record.getMessage():
            logger.info("rate limits after the call: %s", record.getMessage())


def key_leaked(text: str) -> bool:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    return bool(key) and key in text


async def ask_year(
    tmp_path: Path, model: str, reference: str
) -> tuple[dict[str, object], GroqClient]:
    async with GroqClient.from_settings(live_settings(tmp_path, 1)) as client:
        answer = await client.complete_json(
            model, YEAR_PROMPT, reference, YEAR_SCHEMA, max_tokens=256
        )
    return answer, client


async def test_the_default_model_answers_in_the_schema(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="citevet.llm")
    answer, client = await ask_year(
        tmp_path,
        DEFAULT_MODEL,
        "Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need. Adv Neural Inf "
        "Process Syst. 2017;30:5998-6008.",
    )
    report(client, "year")
    limits(caplog)
    leaked = key_leaked(caplog.text)
    assert not leaked, "the API key appeared in the logs"
    assert answer == {"year": 2017}
    assert client.stats().answered == 1
    assert client.history[-1].model == DEFAULT_MODEL
    assert client.history[-1].completion_tokens < 256


async def test_messy_references_are_parsed_and_every_field_checked(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="citevet.llm")
    raws = [raw for raw, *_ in MESSY]
    assert all(parse_reference(raw).title is None for raw in raws)
    async with GroqClient.from_settings(live_settings(tmp_path, 3)) as client:
        started = time.perf_counter()
        results = await parse_batch(raws, client)
        elapsed = time.perf_counter() - started
        again = await parse_batch(raws, client)
        stats = client.stats()
    report(client, "batch")
    limits(caplog)
    logger.info("batch of %d references parsed in %.2f s", len(raws), elapsed)
    titles = firsts = years = 0
    for (raw, title, first, year), parsed in zip(MESSY, results, strict=True):
        assert parsed is not None
        family = parsed.authors[0].family if parsed.authors else None
        logger.info(
            "%-58s -> title=%r first=%r year=%r venue=%r",
            raw[:58],
            parsed.title,
            family,
            parsed.year,
            parsed.venue,
        )
        if parsed.title is not None:
            assert fuzz.partial_ratio(normalize_title(parsed.title), normalize_text(raw)) >= 90
            titles += normalize_title(parsed.title) == normalize_title(title)
        firsts += family == first
        if parsed.year is not None:
            assert parsed.year == year
            years += 1
    logger.info(
        "titles right %d/%d, first authors %d/%d, years %d/%d",
        titles,
        len(MESSY),
        firsts,
        len(MESSY),
        years,
        sum(year is not None for *_, year in MESSY),
    )
    leaked = key_leaked(caplog.text)
    assert not leaked, "the API key appeared in the logs"
    assert titles >= 9
    assert firsts >= 10
    assert again == results
    assert stats.cache_hits == 1
    assert stats.answered >= 1


async def test_the_fallback_model_takes_the_same_request(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="citevet.llm")
    answer, client = await ask_year(
        tmp_path,
        FALLBACK_MODEL,
        "Hochreiter S, Schmidhuber J. Long short-term memory. Neural Comput. 1997;9(8):1735-80.",
    )
    report(client, "year")
    limits(caplog)
    leaked = key_leaked(caplog.text)
    assert not leaked, "the API key appeared in the logs"
    assert answer == {"year": 1997}
    assert client.history[-1].model in MODELS
