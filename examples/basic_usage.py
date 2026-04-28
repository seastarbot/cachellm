"""Basic usage example — wrap any LLM call with caching."""

from cachellm import LLMCache

# Create a cache instance
cache = LLMCache(ttl=3600, max_size=10_000, semantic=True)

# Simulate an LLM API call
def fake_llm_call(model: str, messages: list, **kwargs) -> dict:
    """Simulates an LLM API response."""
    return {
        "choices": [{"message": {"content": f"Response to: {messages[-1]['content']}"}}],
        "usage": {"prompt_tokens": 15, "completion_tokens": 42},
    }


# First call — hits the "API" and caches
model = "gpt-4o"
messages = [{"role": "user", "content": "What is a hash table?"}]

cached_response = cache.get(model, messages)
if cached_response:
    print(f"Cache HIT: {cached_response}")
else:
    response = fake_llm_call(model, messages)
    cache.put(model, messages, response, input_tokens=15, output_tokens=42)
    print(f"Cache MISS: {response}")

# Second call — instant cache hit
cached_response = cache.get(model, messages)
if cached_response:
    print(f"Cache HIT: {cached_response}")

# Print statistics
print(f"\nCache size: {cache.backend.size()}")
print(f"Hit rate: {cache.cost_tracker.hit_rate}%")
print(f"Cost saved: ${cache.cost_tracker.total_saved:.6f}")
