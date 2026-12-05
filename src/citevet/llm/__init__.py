"""Optional help from a language model on Groq: parsing references the rules cannot.

Nothing here sends anything unless ``Settings.llm`` is on and a Groq API key is set. Answers are
JSON constrained by a schema; requests are capped per run and per day and cached on disk.
"""

from __future__ import annotations

from citevet.llm.budget import DAILY_REQUESTS, DAILY_TOKENS, LLMBudget, Usage
from citevet.llm.cache import LLMCache
from citevet.llm.client import (
    DEFAULT_MODEL,
    FALLBACK_MODEL,
    MODELS,
    GroqClient,
    LLMBadResponse,
    LLMCall,
    LLMStats,
)

__all__ = [
    "DAILY_REQUESTS",
    "DAILY_TOKENS",
    "DEFAULT_MODEL",
    "FALLBACK_MODEL",
    "MODELS",
    "GroqClient",
    "LLMBadResponse",
    "LLMBudget",
    "LLMCache",
    "LLMCall",
    "LLMStats",
    "Usage",
]
