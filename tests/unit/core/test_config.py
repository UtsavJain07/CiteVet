from __future__ import annotations

import pytest

from citevet.config import ALL_SOURCES, DAY, Settings, source_policies


def test_user_agent_never_carries_the_contact_address() -> None:
    settings = Settings(_env_file=None, contact_email="someone@example.org", user_agent=None)  # type: ignore[call-arg]
    assert "someone@example.org" not in settings.http_user_agent
    assert settings.http_user_agent.startswith("citevet/")


def test_sources_accept_a_comma_separated_string_in_canonical_order() -> None:
    settings = Settings(_env_file=None, sources="arxiv, crossref")  # type: ignore[call-arg]
    assert settings.sources == ("crossref", "arxiv")


def test_unknown_source_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown source"):
        Settings(_env_file=None, sources="crossref,scholar")  # type: ignore[call-arg]


def test_contact_address_unlocks_crossrefs_faster_pool() -> None:
    public = source_policies(Settings(_env_file=None, contact_email=None))  # type: ignore[call-arg]
    polite = source_policies(Settings(_env_file=None, contact_email="a@b.org"))  # type: ignore[call-arg]
    assert public["crossref"].bucket("crossref.search").rate == 1.0
    assert polite["crossref"].bucket("crossref.search").rate == 3.0
    assert polite["crossref"].concurrency == 3
    assert set(public) == set(ALL_SOURCES)


def test_search_answers_are_cached_for_days_and_lookups_for_a_month() -> None:
    policies = source_policies(Settings(_env_file=None))  # type: ignore[call-arg]
    for name, policy in policies.items():
        assert policy.ttl_hit == 30 * DAY, name
        assert policy.ttl_search == 2 * DAY, name
        assert policy.ttl_search < policy.ttl_hit, name
