"""Semantic cache example — similar prompts are matched, not just exact duplicates."""

from cachellm import LLMCache

cache = LLMCache(semantic=True, semantic_threshold=0.60)


def simulate_api_call(prompt: str) -> dict:
    """Simulate an expensive LLM API call."""
    print(f"  💸 API called for: {prompt[:50]}...")
    return {
        "choices": [{"message": {"content": f"Response to: {prompt}"}}],
        "usage": {"prompt_tokens": len(prompt.split()), "completion_tokens": 50},
    }


if __name__ == "__main__":
    print("=== Semantic Cache Example ===\n")
    print(f"Similarity threshold: {cache._semantic_matcher.threshold}\n")

    queries = [
        "What is the Python programming language used for?",
        "Tell me about Python programming language applications",
        "How do I use Python for web development?",
        "What programming language should I learn first?",
        "Explain Python's role in web development",
    ]

    for i, query in enumerate(queries, 1):
        msgs = [{"role": "user", "content": query}]
        cached = cache.get("gpt-4o", msgs)

        if cached:
            print(f"{i}. ✅ CACHE HIT: '{query[:50]}...'")
            print(f"   -> {cached['choices'][0]['message']['content'][:50]}...\n")
        else:
            response = simulate_api_call(query)
            cache.put("gpt-4o", msgs, response, input_tokens=len(query.split()), output_tokens=50)
            print(f"{i}. ❌ MISS: '{query[:50]}...'\n")

    print("=== Summary ===")
    stats = cache.stats()
    print(f"  Total queries: {len(queries)}")
    print(f"  Cache hits: {stats['cache_hits']}")
    print(f"  Hit rate: {stats['hit_rate']}%")
    print(f"  Cost saved: ${stats['cost_saved']:.6f}")
