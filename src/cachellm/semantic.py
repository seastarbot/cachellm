"""
Semantic similarity matching for LLM responses.

Uses TF-IDF vectorization with cosine similarity to detect
semantically similar prompts without requiring external embedding APIs.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any


# Common English stop words for TF-IDF filtering
_STOP_WORDS: set[str] = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "as", "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "again", "further", "then",
    "once", "and", "but", "or", "nor", "not", "so", "yet", "both",
    "either", "neither", "each", "every", "all", "any", "few", "more",
    "most", "other", "some", "such", "no", "only", "own", "same", "than",
    "too", "very", "just", "because", "if", "when", "where", "how", "what",
    "which", "who", "whom", "this", "that", "these", "those", "i", "me",
    "my", "myself", "we", "our", "ours", "you", "your", "he", "him", "his",
    "she", "her", "it", "its", "they", "them", "their", "about", "up",
}


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase words, filtering stop words and punctuation."""
    text = text.lower()
    # Remove punctuation
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    return [t for t in tokens if t and t not in _STOP_WORDS and not t.isdigit()]


def _build_tfidf(tokens_list: list[list[str]]) -> list[dict[str, float]]:
    """Build TF-IDF vectors for a list of token lists.

    Returns a list of dicts mapping term -> tfidf weight.
    Uses smoothed IDF: log((N+1) / (df+1)) + 1 to ensure all weights are positive.
    """
    n_docs = len(tokens_list)
    if n_docs == 0:
        return []

    # Document frequency
    df: Counter[str] = Counter()
    for tokens in tokens_list:
        for t in set(tokens):
            df[t] += 1

    vectors: list[dict[str, float]] = []
    for tokens in tokens_list:
        tf = Counter(tokens)
        total = max(len(tokens), 1)
        vec: dict[str, float] = {}
        for term, count in tf.items():
            # Smoothed IDF ensures positive weights
            idf = math.log((n_docs + 1) / (df[term] + 1)) + 1.0
            vec[term] = (count / total) * idf
        vectors.append(vec)
    return vectors


def cosine_similarity(vec1: dict[str, float], vec2: dict[str, float]) -> float:
    """Compute cosine similarity between two sparse vectors.

    Args:
        vec1: First vector as dict[str, float].
        vec2: Second vector as dict[str, float].

    Returns:
        Cosine similarity in [0.0, 1.0].
    """
    # Find common terms
    common = set(vec1.keys()) & set(vec2.keys())
    dot = sum(vec1[t] * vec2[t] for t in common)
    mag1 = math.sqrt(sum(v * v for v in vec1.values()))
    mag2 = math.sqrt(sum(v * v for v in vec2.values()))
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot / (mag1 * mag2)


def extract_prompt_text(messages: list[dict[str, Any]]) -> str:
    """Extract concatenated text content from chat messages.

    Args:
        messages: List of message dicts with 'content' key.

    Returns:
        Concatenated text from all messages.
    """
    parts: list[str] = []
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            # Handle multimodal content (OpenAI format)
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(part.get("text", ""))
    return " ".join(parts)


class SemanticMatcher:
    """TF-IDF based semantic similarity matcher for LLM prompts.

    Stores indexed prompt texts and finds the most similar cached
    prompt within a configurable similarity threshold. No external
    embedding API required — works entirely offline.

    Uses batch TF-IDF computation at query time for accurate IDF
    weights across all indexed documents.

    Args:
        threshold: Minimum cosine similarity to consider a match (default 0.95).
    """

    def __init__(self, threshold: float = 0.95) -> None:
        self._threshold = threshold
        self._prompts: list[str] = []
        self._keys: list[str] = []

    @property
    def threshold(self) -> float:
        """The similarity threshold for matching."""
        return self._threshold

    def index(self, key: str, prompt_text: str) -> None:
        """Add a prompt to the semantic index.

        Args:
            key: Cache key associated with this prompt.
            prompt_text: The text to index.
        """
        self._prompts.append(prompt_text)
        self._keys.append(key)

    def find_match(self, prompt_text: str) -> tuple[str | None, float]:
        """Find the most similar cached prompt.

        Computes TF-IDF vectors for all indexed prompts plus the query,
        then finds the best match above the similarity threshold.

        Args:
            prompt_text: The text to find matches for.

        Returns:
            Tuple of (cache_key, similarity) if a match above threshold is found,
            or (None, best_similarity) if no match meets the threshold.
        """
        if not self._prompts:
            return None, 0.0

        # Tokenize all texts including the query
        all_tokens = [_tokenize(p) for p in self._prompts]
        query_tokens = _tokenize(prompt_text)

        # Build TF-IDF vectors for all documents + query together
        # so IDF is computed correctly across the full vocabulary
        all_tokens.append(query_tokens)
        vectors = _build_tfidf(all_tokens)
        query_vec = vectors[-1]  # Last one is the query

        best_sim = 0.0
        best_idx = -1
        for i in range(len(self._prompts)):
            sim = cosine_similarity(query_vec, vectors[i])
            if sim > best_sim:
                best_sim = sim
                best_idx = i

        if best_sim >= self._threshold and best_idx >= 0:
            return self._keys[best_idx], best_sim
        return None, best_sim

    def size(self) -> int:
        """Return the number of indexed prompts."""
        return len(self._prompts)

    def clear(self) -> None:
        """Clear all indexed prompts."""
        self._prompts.clear()
        self._keys.clear()
