"""
LLM factory — picks the right client based on .env config.
Swap providers without touching agent code.
"""

import os
from enum import Enum
from typing import Union
from loguru import logger

from .groq_client import GroqClient
from .gemini_client import GeminiClient


class LLMProvider(str, Enum):
    GROQ = "groq"
    GEMINI = "gemini"


# module-level cache so we don't recreate the client on every call
_client_cache: dict = {}


def get_llm(provider: str = None) -> Union[GroqClient, GeminiClient]:
    """
    Returns the configured LLM client.
    Caches the instance — no point spinning up a new one every time.
    """
    global _client_cache

    provider = provider or os.getenv("LLM_PROVIDER", "groq").lower()

    if provider in _client_cache:
        return _client_cache[provider]

    if provider == LLMProvider.GROQ:
        logger.info("Using Groq as LLM provider")
        client = GroqClient()
    elif provider == LLMProvider.GEMINI:
        logger.info("Using Google Gemini as LLM provider")
        client = GeminiClient()
    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER: '{provider}'. Set it to 'groq' or 'gemini' in your .env"
        )

    _client_cache[provider] = client
    return client


def clear_cache():
    """Mostly useful in tests."""
    global _client_cache
    _client_cache = {}
