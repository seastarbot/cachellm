"""Cost tracking example — monitor LLM API spending in real time."""

from cachellm import LLMCache, CostTracker

cache = LLMCache()
tracker = cache.cost_tracker


def simulate_calls():
    """Simulate a series of LLM API calls with varying cache hit/miss patterns."""

    prompts = [
        "What is machine learning?",
        "Explain neural networks",
        "What is machine learning?",      # repeat
        "How does gradient descent work?",
        "Explain neural networks",         # repeat
        "What is machine learning?",      # repeat again
        "What is deep learning?",
        "Explain neural networks",         # repeat
        "How does gradient descent work?", # repeat
        "What is a transformer model?",
    ]

    for prompt in prompts:
        msgs = [{"role": "user", "content": prompt}]
        cached = cache.get("gpt-4o", msgs)

        if cached:
            # Record cache hit — this money was saved
            input_t = len(prompt.split()) * 3
            output_t = 50
            tracker.record_cache_hit("gpt-4o", input_t, output_t)
            print(f"  ✅ HIT: '{prompt[:40]}...' — saved ${calculate_cost_str(input_t, output_t)}")
        else:
            # Record actual API call
            input_t = len(prompt.split()) * 3
            output_t = 50
            cost = tracker.record_api_call("gpt-4o", input_t, output_t)
            cache.put("gpt-4o", msgs, {"content": f"Answer: {prompt}"}, input_tokens=input_t, output_tokens=output_t)
            print(f"  ❌ MISS: '{prompt[:40]}...' — cost ${cost:.6f}")


def calculate_cost_str(input_tokens: int, output_tokens: int) -> str:
    from cachellm.cost import calculate_cost
    cost = calculate_cost("gpt-4o", input_tokens, output_tokens)
    return f"{cost:.6f}"


if __name__ == "__main__":
    print("=== Cost Tracking Example ===\n")
    simulate_calls()

    print(f"\n{tracker.summary()}")

    print("\nPer-query breakdown:")
    for model in ["gpt-4o"]:
        stats = tracker.get_model_stats(model)
        print(f"  Model: {model}")
        print(f"    API calls: {stats['requests']}")
        print(f"    Cache hits: {stats['hits']}")
        print(f"    API cost: ${stats['api_cost']:.6f}")
        print(f"    Saved: ${stats['cached_cost']:.6f}")
        print(f"    Tokens saved: {stats['tokens_saved']}")
