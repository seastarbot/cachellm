"""Tests for hash.py — deterministic request hashing."""

import pytest
from cachellm.hash import hash_request, hash_text, _canonicalize


class TestCanonicalize:
    def test_dict_key_order(self):
        d1 = {"b": 1, "a": 2}
        d2 = {"a": 2, "b": 1}
        assert _canonicalize(d1) == _canonicalize(d2)

    def test_nested_dict(self):
        d1 = {"a": {"z": 1, "m": 2}, "b": 3}
        d2 = {"b": 3, "a": {"m": 2, "z": 1}}
        assert _canonicalize(d1) == _canonicalize(d2)

    def test_list_order(self):
        assert _canonicalize([1, 2, 3]) == _canonicalize([1, 2, 3])

    def test_set_to_sorted(self):
        assert _canonicalize({3, 1, 2}) == [1, 2, 3]

    def test_primitives(self):
        assert _canonicalize("hello") == "hello"
        assert _canonicalize(42) == 42
        assert _canonicalize(3.14) == 3.14
        assert _canonicalize(True) is True
        assert _canonicalize(None) is None


class TestHashRequest:
    def test_same_request_same_hash(self):
        msgs = [{"role": "user", "content": "hello"}]
        h1 = hash_request("gpt-4o", msgs)
        h2 = hash_request("gpt-4o", msgs)
        assert h1 == h2

    def test_different_content_different_hash(self):
        h1 = hash_request("gpt-4o", [{"role": "user", "content": "hello"}])
        h2 = hash_request("gpt-4o", [{"role": "user", "content": "world"}])
        assert h1 != h2

    def test_different_model_different_hash(self):
        msgs = [{"role": "user", "content": "hello"}]
        h1 = hash_request("gpt-4o", msgs)
        h2 = hash_request("gpt-4o-mini", msgs)
        assert h1 != h2

    def test_key_order_independence(self):
        """Requests with same params but different creation order should match."""
        msgs = [{"role": "user", "content": "test"}]
        h1 = hash_request("gpt-4o", msgs, temperature=0.7, max_tokens=100)
        h2 = hash_request("gpt-4o", msgs, max_tokens=100, temperature=0.7)
        assert h1 == h2

    def test_temperature_none_excluded(self):
        """When temperature is None, it should not affect the hash."""
        msgs = [{"role": "user", "content": "test"}]
        h1 = hash_request("gpt-4o", msgs, temperature=None)
        h2 = hash_request("gpt-4o", msgs)
        assert h1 == h2

    def test_extra_params_included(self):
        msgs = [{"role": "user", "content": "test"}]
        h1 = hash_request("gpt-4o", msgs, extra_params={"top_p": 0.9})
        h2 = hash_request("gpt-4o", msgs, extra_params={"top_p": 0.95})
        assert h1 != h2

    def test_hash_length(self):
        h = hash_request("gpt-4o", [{"role": "user", "content": "test"}])
        assert len(h) == 64  # SHA-256 hex length


class TestHashText:
    def test_basic(self):
        h1 = hash_text("hello")
        h2 = hash_text("hello")
        assert h1 == h2
        assert len(h1) == 64

    def test_different(self):
        assert hash_text("a") != hash_text("b")
