"""Tests for semantic.py — TF-IDF semantic matching."""

import pytest
from cachellm.semantic import (
    _tokenize,
    _build_tfidf,
    cosine_similarity,
    extract_prompt_text,
    SemanticMatcher,
)


class TestTokenize:
    def test_basic(self):
        tokens = _tokenize("Hello world, this is a test!")
        assert "hello" in tokens
        assert "world" in tokens
        assert "test" in tokens

    def test_stop_words_filtered(self):
        tokens = _tokenize("The quick brown fox is very fast")
        assert "the" not in tokens
        assert "is" not in tokens
        assert "very" not in tokens

    def test_empty(self):
        tokens = _tokenize("")
        assert tokens == []


class TestCosineSimilarity:
    def test_identical(self):
        v = {"a": 1.0, "b": 2.0}
        assert cosine_similarity(v, v) == pytest.approx(1.0)

    def test_orthogonal(self):
        v1 = {"a": 1.0}
        v2 = {"b": 1.0}
        assert cosine_similarity(v1, v2) == pytest.approx(0.0)

    def test_empty_vectors(self):
        assert cosine_similarity({}, {"a": 1.0}) == 0.0
        assert cosine_similarity({}, {}) == 0.0

    def test_similar(self):
        v1 = {"python": 0.8, "code": 0.6}
        v2 = {"python": 0.7, "code": 0.7}
        sim = cosine_similarity(v1, v2)
        assert 0.9 < sim <= 1.0


class TestBuildTfidf:
    def test_basic(self):
        tokens_list = [
            ["hello", "world"],
            ["hello", "python"],
        ]
        vectors = _build_tfidf(tokens_list)
        assert len(vectors) == 2
        # Both terms should have positive TF-IDF weights
        assert vectors[0].get("world", 0) > 0
        assert "hello" in vectors[0]

    def test_empty_list(self):
        assert _build_tfidf([]) == []

    def test_consistent_vectors(self):
        """Same inputs should produce same vectors."""
        tokens_list = [["a", "b"], ["b", "c"]]
        v1 = _build_tfidf(tokens_list)
        v2 = _build_tfidf(tokens_list)
        assert v1 == v2


class TestExtractPromptText:
    def test_simple_messages(self):
        msgs = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there"}]
        text = extract_prompt_text(msgs)
        assert "Hello" in text
        assert "Hi there" in text

    def test_multimodal_content(self):
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "Analyze this"},
            {"type": "image_url", "image_url": {"url": "http://example.com/img.png"}},
        ]}]
        text = extract_prompt_text(msgs)
        assert "Analyze this" in text

    def test_empty(self):
        assert extract_prompt_text([]) == ""


class TestSemanticMatcher:
    def test_exact_match(self):
        m = SemanticMatcher(threshold=0.95)
        m.index("key1", "How do I write a Python function?")
        sim_key, sim = m.find_match("How do I write a Python function?")
        assert sim_key == "key1"
        assert sim > 0.99

    def test_semantic_match(self):
        m = SemanticMatcher(threshold=0.30)
        m.index("key1", "How to create a Python function that reads files")
        sim_key, sim = m.find_match("How to write a Python function for reading files")
        # TF-IDF captures shared terms; similarity depends on vocabulary overlap
        assert sim > 0.3  # Should find some similarity
        assert sim_key == "key1"

    def test_no_match_different(self):
        m = SemanticMatcher(threshold=0.95)
        m.index("key1", "What is the capital of France?")
        sim_key, sim = m.find_match("Explain quantum computing in detail")
        # Very different topics
        assert sim < 0.5  # Should be low similarity

    def test_empty_index(self):
        m = SemanticMatcher()
        sim_key, sim = m.find_match("anything")
        assert sim_key is None
        assert sim == 0.0

    def test_size(self):
        m = SemanticMatcher()
        assert m.size() == 0
        m.index("a", "first prompt")
        assert m.size() == 1
        m.index("b", "second prompt")
        assert m.size() == 2

    def test_clear(self):
        m = SemanticMatcher()
        m.index("a", "test")
        assert m.size() == 1
        m.clear()
        assert m.size() == 0

    def test_threshold(self):
        m = SemanticMatcher(threshold=0.25)
        m.index("key1", "The cat sat on the mat")
        sim_key, sim = m.find_match("A cat was sitting on a mat")
        # Should match with lower threshold
        assert sim_key == "key1"

    def test_threshold_too_high(self):
        m = SemanticMatcher(threshold=0.99)
        m.index("key1", "The cat sat on the mat")
        sim_key, sim = m.find_match("A cat was sitting on a mat")
        # With very high threshold, may not match exactly
        assert sim < 1.0  # Just verify similarity is computed

    def test_multiple_entries(self):
        m = SemanticMatcher(threshold=0.90)
        m.index("key1", "What is Python?")
        m.index("key2", "How does machine learning work?")
        m.index("key3", "What is Python programming?")

        # Should match key3 (closest to key1)
        sim_key, sim = m.find_match("What is Python programming?")
        assert sim_key == "key3"

    def test_find_best_among_many(self):
        m = SemanticMatcher(threshold=0.10)
        m.index("key1", "Red apples are delicious")
        m.index("key2", "Green vegetables are healthy")
        m.index("key3", "Fresh red apples taste great")

        sim_key, sim = m.find_match("Fresh red apples are so delicious")
        # Should match key1 or key3, not key2
        assert sim_key in ("key1", "key3")
