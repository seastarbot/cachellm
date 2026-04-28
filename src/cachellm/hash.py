"""
Deterministic request hashing for exact-match caching.

Provides stable hashing of LLM API request payloads, handling
nested dicts, lists, and non-deterministic key ordering.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def _canonicalize(obj: Any) -> Any:
    """Recursively canonicalize an object for deterministic hashing.

    - Sort dicts by key
    - Convert tuples/lists to sorted lists (for set-like matching)
    - Preserve primitives as-is
    """
    if isinstance(obj, dict):
        return {k: _canonicalize(obj[k]) for k in sorted(obj.keys())}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize(item) for item in obj]
    if isinstance(obj, set):
        return sorted([_canonicalize(item) for item in obj])
    return obj


def hash_request(
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    extra_params: dict[str, Any] | None = None,
) -> str:
    """Compute a deterministic SHA-256 hash of a chat completion request.

    Args:
        model: Model identifier (e.g. "gpt-4o").
        messages: List of message dicts with 'role' and 'content'.
        temperature: Sampling temperature (excluded from hash if None).
        max_tokens: Max output tokens (excluded from hash if None).
        extra_params: Additional parameters to include in the hash.

    Returns:
        Hex-encoded SHA-256 hash string.
    """
    payload: dict[str, Any] = {
        "model": model,
        "messages": _canonicalize(messages),
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if extra_params:
        payload["extra"] = _canonicalize(extra_params)

    canonical = json.dumps(payload, sort_keys=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def hash_text(text: str) -> str:
    """Compute a fast SHA-256 hash of arbitrary text.

    Useful for semantic cache keys built from serialized embeddings.

    Args:
        text: Input string to hash.

    Returns:
        Hex-encoded SHA-256 hash string.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
