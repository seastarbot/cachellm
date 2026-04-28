"""Decorator pattern example — cache any function with @cache()."""

from cachellm import cache


# Simulate an LLM API client
class FakeLLMClient:
    def chat_completions_create(self, model: str, messages: list, **kwargs) -> dict:
        print(f"  [API CALL] model={model}, msg={messages[-1]['content'][:30]}...")
        return {
            "choices": [{"message": {"content": f"Answer: {messages[-1]['content']}"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
        }


client = FakeLLMClient()


@cache(ttl=7200, semantic=True)
def ask_llm(model: str, messages: list, **kwargs):
    """Cached LLM call — decorator handles caching transparently."""
    return client.chat_completions_create(model=model, messages=messages, **kwargs)


if __name__ == "__main__":
    print("=== Decorator Pattern Example ===\n")

    # First call — API call
    print("1. First call:")
    result1 = ask_llm("gpt-4o", [{"role": "user", "content": "What is recursion?"}])
    print(f"   Result: {result1['choices'][0]['message']['content'][:50]}\n")

    # Second call — cache hit (no API call)
    print("2. Second call (same prompt):")
    result2 = ask_llm("gpt-4o", [{"role": "user", "content": "What is recursion?"}])
    print(f"   Result: {result2['choices'][0]['message']['content'][:50]}\n")

    # Third call — different prompt, API call
    print("3. Third call (different prompt):")
    result3 = ask_llm("gpt-4o", [{"role": "user", "content": "What is a linked list?"}])
    print(f"   Result: {result3['choices'][0]['message']['content'][:50]}\n")

    # Stats
    print("=== Cache Statistics ===")
    stats = ask_llm.cache.stats()
    for k, v in stats.items():
        print(f"  {k}: {v}")
