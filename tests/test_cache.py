"""Tests for cache.py — core LLMCache and decorator."""

import pytest
from cachellm.cache import LLMCache
from cachellm.storage import InMemoryStorage


class TestLLMCache:
    def _make_cache(self, **kwargs):
        return LLMCache(backend=InMemoryStorage(), **kwargs)

    def test_put_and_get(self):
        c = self._make_cache()
        msgs = [{"role": "user", "content": "Hello"}]
        response = {"content": "Hi there", "usage": {"prompt_tokens": 5, "completion_tokens": 10}}
        c.put("gpt-4o", msgs, response, input_tokens=5, output_tokens=10)
        result = c.get("gpt-4o", msgs)
        assert result is not None
        assert result == response

    def test_cache_miss(self):
        c = self._make_cache()
        result = c.get("gpt-4o", [{"role": "user", "content": "Hello"}])
        assert result is None

    def test_invalidate(self):
        c = self._make_cache()
        msgs = [{"role": "user", "content": "test"}]
        c.put("gpt-4o", msgs, {"content": "ok"})
        assert c.invalidate("gpt-4o", msgs) is True
        assert c.get("gpt-4o", msgs) is None

    def test_clear(self):
        c = self._make_cache()
        c.put("gpt-4o", [{"role": "user", "content": "a"}], {"content": "x"})
        c.put("gpt-4o", [{"role": "user", "content": "b"}], {"content": "y"})
        assert c.clear() == 2
        assert c.backend.size() == 0

    def test_stats(self):
        c = self._make_cache()
        msgs = [{"role": "user", "content": "test"}]
        c.put("gpt-4o", msgs, {"content": "ok"}, input_tokens=100, output_tokens=50)
        c.get("gpt-4o", msgs)  # cache hit
        stats = c.stats()
        assert stats["cache_size"] >= 1
        assert stats["cache_hits"] == 1
        assert stats["hit_rate"] > 0

    def test_semantic_matching(self):
        c = self._make_cache(semantic=True, semantic_threshold=0.5)
        msgs1 = [{"role": "user", "content": "What is the Python programming language?"}]
        c.put("gpt-4o", msgs1, {"content": "Python is a programming language"}, input_tokens=10, output_tokens=20)

        # Similar query — should find semantic match
        msgs2 = [{"role": "user", "content": "Tell me about the Python programming language"}]
        result = c.get("gpt-4o", msgs2)
        assert result is not None  # Semantic match

    def test_semantic_disabled(self):
        c = self._make_cache(semantic=False)
        msgs1 = [{"role": "user", "content": "What is Python?"}]
        c.put("gpt-4o", msgs1, {"content": "A language"})

        msgs2 = [{"role": "user", "content": "What is Python?"}]
        result = c.get("gpt-4o", msgs2)  # Exact match should still work
        assert result is not None

    def test_cost_tracking(self):
        c = self._make_cache()
        msgs = [{"role": "user", "content": "test"}]
        c.put("gpt-4o", msgs, {"content": "ok"}, input_tokens=1000, output_tokens=500)
        assert c.cost_tracker.total_requests == 1
        assert c.cost_tracker.total_api_cost > 0

    def test_ttl_expiry(self):
        import time
        c = self._make_cache(ttl=0.01)  # 10ms TTL
        msgs = [{"role": "user", "content": "test"}]
        c.put("gpt-4o", msgs, {"content": "ok"})
        time.sleep(0.02)
        result = c.get("gpt-4o", msgs)
        assert result is None

    def test_different_models_different_keys(self):
        c = self._make_cache()
        msgs = [{"role": "user", "content": "test"}]
        c.put("gpt-4o", msgs, {"content": "fast"})
        c.put("gpt-4o-mini", msgs, {"content": "cheap"})
        r1 = c.get("gpt-4o", msgs)
        r2 = c.get("gpt-4o-mini", msgs)
        assert r1["content"] == "fast"
        assert r2["content"] == "cheap"
