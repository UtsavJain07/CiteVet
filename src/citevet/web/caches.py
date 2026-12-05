"""What the web app caches between checks, and for how long.

The lookups keep their HTTP cache where :func:`~citevet.web.settings.check_settings` puts it
(the system's temporary directory unless ``CITEVET_CACHE_PATH`` says otherwise). Its rows hold
request URLs, with the titles and author names of the references checked, so :class:`Caches`
deletes every row once it is ``max_age`` seconds old, however long the source would allow it to
be kept.

The language model's answers hold what it read from people's references. They are kept in a
folder only this process can read, created on first use and removed when the app stops; each
answer expires after ``max_age`` seconds and is then deleted. The daily request counts stay next
to the HTTP cache: they hold nothing from anyone's references.
"""

from __future__ import annotations

import contextlib
import logging
import shutil
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path

from citevet.config import Settings
from citevet.errors import CiteVetError
from citevet.llm.budget import LLMBudget
from citevet.llm.cache import LLMCache
from citevet.llm.client import GroqClient
from citevet.net.cache import SqliteCache

__all__ = ["Caches"]

logger = logging.getLogger(__name__)

_ANSWERS_FILE = "llm-cache.sqlite3"


class Caches:
    """The HTTP cache's upkeep and the language model's answers for one process.

    ``settings`` are the check settings (their ``cache_path`` and ``use_cache``); nothing is
    cached when ``use_cache`` is off.
    """

    def __init__(self, settings: Settings, *, max_age: float) -> None:
        self._settings = settings
        self._max_age = max_age
        self._lookups: SqliteCache | None = None
        self._lookups_failed = False
        self._folder: Path | None = None

    @property
    def max_age(self) -> float:
        """Seconds a cached answer is kept at most."""
        return self._max_age

    @property
    def answers_path(self) -> Path | None:
        """The file of the language model's answers, once the first check with it has run."""
        return self._folder / _ANSWERS_FILE if self._folder is not None else None

    @contextlib.asynccontextmanager
    async def groq(self, settings: Settings) -> AsyncIterator[GroqClient]:
        """A language-model client for one check with ``settings``, its answers cached in this
        process's folder for ``max_age`` seconds; closed, with its files, on exit."""
        budget = LLMBudget.from_settings(settings)
        answers = self._open_answers() if settings.use_cache else None
        client = GroqClient(settings, budget=budget, cache=answers)
        try:
            yield client
        finally:
            await client.aclose()
            budget.close()
            if answers is not None:
                answers.close()

    def purge(self) -> None:
        """Delete cached answers older than ``max_age`` seconds. Blocks on file access: call it
        from a worker thread."""
        if not self._settings.use_cache:
            return
        lookups = self._open_lookups()
        if lookups is not None:
            removed = lookups.purge_older_than(self._max_age)
            if removed:
                logger.debug("deleted %d cached lookups", removed)
        if self.answers_path is not None and self.answers_path.exists():
            # Opening the answer cache deletes every answer that has expired.
            answers = self._open_answers()
            if answers is not None:
                answers.close()

    def close(self) -> None:
        """Close the HTTP cache and delete the folder of the language model's answers."""
        if self._lookups is not None:
            self._lookups.close()
            self._lookups = None
        if self._folder is not None:
            shutil.rmtree(self._folder, ignore_errors=True)
            self._folder = None

    def _open_lookups(self) -> SqliteCache | None:
        if self._lookups is None and not self._lookups_failed:
            try:
                self._lookups = SqliteCache(self._settings.cache_path)
            except CiteVetError as exc:
                self._lookups_failed = True
                logger.warning("cached lookups cannot be purged: %s", exc)
        return self._lookups

    def _open_answers(self) -> LLMCache | None:
        if self._folder is None:
            self._folder = Path(tempfile.mkdtemp(prefix="citevet-llm-"))
        try:
            return LLMCache(self._folder / _ANSWERS_FILE, ttl=self._max_age)
        except CiteVetError as exc:
            logger.warning("language-model answer cache disabled: %s", exc)
            return None
