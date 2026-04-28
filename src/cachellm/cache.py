"""
Core LLM cache layer — the main entry point for cachellm.

Provides @cache装饰器和 client wrapper for intercepting LLM API calls
with transparent caching, cost tracking, and semantic matching.
"""

from __future__ import annotations

import time
from functools import wraps
from typing import Any, Callable

from .cost import CostTracker
from .hash import hash_request
from .semantic import SemanticMatcher, extract_prompt_text
from .storage import InMemoryStorage, StorageBackend


class LLMCache:
    """Transparent LLM API cache with exact and semantic matching.

    Wraps LLM API calls to provide caching, cost tracking, and optional
    semantic matching. Works as a decorator or a client wrapper.

    Args:
        backend: Storage backend (default: InMemoryStorage).
        ttl: Time-to-live for cache entries in seconds (default: 3600 = 1 hour).
        max_size: Maximum number of cached entries (default: 10000).
        semantic: Enable semantic similarity matching (default: True).
        semantic_threshold: Minimum cosine similarity for a match (default: 0.95).
    """

    def __init__(
        self,
        backend: StorageBackend | None = None,
        ttl: float = 3600,
        max_size: int = 10_000,
        semantic: bool = True,
        semantic_threshold: float = 0.95,
    ) -> None:
        self._backend = backend or InMemoryStorage(max_size=max_size)
        self._ttl = ttl
        self._max_size = max_size
        self._semantic_enabled = semantic
        self._semantic_matcher = SemanticMatcher(threshold=semantic_threshold) if semantic else None
        self._cost_tracker = CostTracker()

    @property
    def cost_tracker(self) -> CostTracker:
        """Access the cost tracker for savings statistics."""
        return self._cost_tracker

    @property
    def backend(self) -> StorageBackend:
        """Access the underlying storage backend."""
        return self._backend

    @property
    def semantic_enabled(self) -> bool:
        """Whether semantic matching is enabled."""
        return self._semantic_enabled

    def get(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Look up a cached response for an LLM request.

        First tries exact hash match, then falls back to semantic matching
        if enabled.

        Args:
            model: Model identifier.
            messages: List of message dicts.
            temperature: Sampling temperature.
            max_tokens: Max output tokens.
            extra_params: Additional request parameters.

        Returns:
            Cached response dict or None if not found.
        """
        # Clean up expired entries periodically
        self._backend.cleanup_expired(self._ttl)

        # Try exact match first
        key = hash_request(model, messages, temperature=temperature, max_tokens=max_tokens, extra_params=extra_params)
        result = self._backend.get(key)
        if result is not None:
            # Record cache hit
            entry_count = result.get("_token_count", 0)
            self._cost_tracker.record_cache_hit(model, entry_count // 2, entry_count // 2)
            return result.get("response", result)

        # Try semantic match
        if self._semantic_matcher:
            prompt_text = extract_prompt_text(messages)
            if prompt_text.strip():
                sem_key, similarity = self._semantic_matcher.find_match(prompt_text)
                if sem_key is not None:
                    result = self._backend.get(sem_key)
                    if result is not None:
                        entry_count = result.get("_token_count", 0)
                        self._cost_tracker.record_cache_hit(model, entry_count // 2, entry_count // 2)
                        return result.get("response", result)

        return None

    def put(
        self,
        model: str,
        messages: list[dict[str, Any]],
        response: dict[str, Any],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_params: dict[str, Any] | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        """Store a response in the cache.

        Args:
            model: Model identifier.
            messages: List of message dicts.
            response: The API response to cache.
            temperature: Sampling temperature.
            max_tokens: Max output tokens.
            extra_params: Additional request parameters.
            input_tokens: Number of input tokens used.
            output_tokens: Number of output tokens used.
        """
        key = hash_request(model, messages, temperature=temperature, max_tokens=max_tokens, extra_params=extra_params)
        total_tokens = input_tokens + output_tokens

        # Wrap response with metadata
        wrapped = {
            "response": response,
            "_cached": True,
            "_cached_at": time.time(),
            "_model": model,
            "_token_count": total_tokens,
        }

        self._backend.set(
            key,
            wrapped,
            token_count=total_tokens,
            model=model,
            cost_saved=0.0,
        )

        # Index for semantic matching
        if self._semantic_matcher:
            prompt_text = extract_prompt_text(messages)
            if prompt_text.strip():
                self._semantic_matcher.index(key, prompt_text)

        # Record the API cost
        self._cost_tracker.record_api_call(model, input_tokens, output_tokens)

    def invalidate(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> bool:
        """Invalidate (remove) a specific cached entry.

        Args:
            model: Model identifier.
            messages: List of message dicts.
            temperature: Sampling temperature.
            max_tokens: Max output tokens.
            extra_params: Additional request parameters.

        Returns:
            True if the entry was found and removed.
        """
        key = hash_request(model, messages, temperature=temperature, max_tokens=max_tokens, extra_params=extra_params)
        return self._backend.delete(key)

    def clear(self) -> int:
        """Clear all cached entries.

        Returns:
            Number of entries removed.
        """
        if self._semantic_matcher:
            self._semantic_matcher.clear()
        return self._backend.clear()

    def stats(self) -> dict[str, Any]:
        """Return cache statistics.

        Returns:
            Dict with size, semantic_enabled, ttl, and cost tracker summary.
        """
        return {
            "cache_size": self._backend.size(),
            "semantic_enabled": self._semantic_enabled,
            "semantic_indexed": self._semantic_matcher.size() if self._semantic_matcher else 0,
            "ttl_seconds": self._ttl,
            "max_size": self._max_size,
            "total_requests": self._cost_tracker.total_requests,
            "cache_hits": self._cost_tracker.total_cache_hits,
            "hit_rate": self._cost_tracker.hit_rate,
            "cost_spent": self._cost_tracker.total_spent,
            "cost_saved": self._cost_tracker.total_saved,
            "tokens_saved": self._cost_tracker.total_tokens_saved,
        }


def cache(
    ttl: float = 3600,
    max_size: int = 10_000,
    semantic: bool = True,
    semantic_threshold: float = 0.95,
) -> Callable:
    """Decorator for caching LLM API calls.

    Wrap any function that takes (model, messages, **kwargs) and returns
    a response dict. On cache hit, the function is not called.

    Example:
        @cache(ttl=7200)
        def call_llm(model, messages, **kwargs):
            return client.chat.completions.create(model=model, messages=messages, **kwargs)

    Args:
        ttl: Time-to-live in seconds.
        max_size: Maximum cache entries.
        semantic: Enable semantic matching.
        semantic_threshold: Minimum similarity for semantic match.

    Returns:
        Decorator function.
    """
    cache_instance = LLMCache(
        ttl=ttl,
        max_size=max_size,
        semantic=semantic,
        semantic_threshold=semantic_threshold,
    )

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(model: str, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
            # Extract kwargs for hashing
            temperature = kwargs.get("temperature")
            max_tokens = kwargs.get("max_tokens")
            extra = {k: v for k, v in kwargs.items() if k not in ("temperature", "max_tokens")}

            # Try cache
            cached = cache_instance.get(
                model, messages,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_params=extra or None,
            )
            if cached is not None:
                return cached

            # Call original function
            result = fn(model, messages, **kwargs)

            # Extract token counts if present
            input_tokens = 0
            output_tokens = 0
            if isinstance(result, dict):
                usage = result.get("usage", {})
                input_tokens = usage.get("prompt_tokens", 0)
                output_tokens = usage.get("completion_tokens", 0)

            # Cache the result
            cache_instance.put(
                model, messages, result,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_params=extra or None,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
            return result

        # Attach cache instance for inspection
        wrapper.cache = cache_instance  # type: ignore[attr-defined]
        return wrapper

    return decorator


class ClientWrapper:
    """Wraps an LLM client to transparently add caching.

    Intercepts `chat.completions.create()` calls and routes them
    through the cache layer.

    Args:
        client: The original LLM client (e.g., OpenAI, Anthropic).
        ttl: Cache TTL in seconds.
        max_size: Maximum cache entries.
        semantic: Enable semantic matching.
        semantic_threshold: Minimum similarity threshold.
    """

    def __init__(
        self,
        client: Any,
        ttl: float = 3600,
        max_size: int = 10_000,
        semantic: bool = True,
        semantic_threshold: float = 0.95,
    ) -> None:
        self._client = client
        self._cache = LLMCache(
            ttl=ttl,
            max_size=max_size,
            semantic=semantic,
            semantic_threshold=semantic_threshold,
        )

    @property
    def cache(self) -> LLMCache:
        """Access the underlying LLMCache instance."""
        return self._cache

    def __getattr__(self, name: str) -> Any:
        """Proxy all attributes to the wrapped client, intercepting create calls."""
        attr = getattr(self._client, name)
        if name == "chat":
            return _WrappedChat(attr, self._cache)
        if callable(attr):
            return attr
        return attr


class _WrappedChat:
    """Intercepts .chat.completions.create() for caching."""

    def __init__(self, chat: Any, cache: LLMCache) -> None:
        self._chat = chat
        self._cache = cache

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._chat, name)
        if name == "completions":
            return _WrappedCompletions(attr, self._cache)
        return attr


class _WrappedCompletions:
    """Intercepts .completions.create() for caching."""

    def __init__(self, completions: Any, cache: LLMCache) -> None:
        self._completions = completions
        self._cache = cache

    def create(self, **kwargs: Any) -> Any:
        """Cached version of completions.create()."""
        model = kwargs.get("model", "")
        messages = kwargs.get("messages", [])
        temperature = kwargs.get("temperature")
        max_tokens = kwargs.get("max_tokens")
        extra = {k: v for k, v in kwargs.items() if k not in ("model", "messages", "temperature", "max_tokens")}

        # Check cache
        cached = self._cache.get(
            model, messages,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_params=extra or None,
        )
        if cached is not None:
            return cached

        # Call original
        result = self._completions.create(**kwargs)

        # Extract token usage
        input_tokens = 0
        output_tokens = 0
        usage = getattr(result, "usage", None)
        if usage:
            input_tokens = getattr(usage, "prompt_tokens", 0)
            output_tokens = getattr(usage, "completion_tokens", 0)
        elif isinstance(result, dict):
            usage_dict = result.get("usage", {})
            input_tokens = usage_dict.get("prompt_tokens", 0)
            output_tokens = usage_dict.get("completion_tokens", 0)

        # Convert to dict if needed
        response_dict = result if isinstance(result, dict) else {"content": str(result)}

        self._cache.put(
            model, messages, response_dict,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_params=extra or None,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._completions, name)
