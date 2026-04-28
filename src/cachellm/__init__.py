"""
cachellm — One-line LLM API caching. 60% cost reduction, zero code changes.

A lightweight caching layer for LLM API calls with semantic matching,
cost tracking, and zero external dependencies.
"""

from .cache import LLMCache, ClientWrapper, cache
from .cost import CostTracker, calculate_cost, register_model, estimate_tokens
from .hash import hash_request, hash_text
from .semantic import SemanticMatcher, cosine_similarity
from .storage import InMemoryStorage, SQLiteStorage, StorageBackend

__version__ = "0.1.0"
__all__ = [
    "LLMCache",
    "ClientWrapper",
    "cache",
    "CostTracker",
    "calculate_cost",
    "register_model",
    "estimate_tokens",
    "hash_request",
    "hash_text",
    "SemanticMatcher",
    "cosine_similarity",
    "InMemoryStorage",
    "SQLiteStorage",
    "StorageBackend",
]
