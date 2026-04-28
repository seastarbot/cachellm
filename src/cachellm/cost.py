"""
LLM API cost tracking and savings estimation.

Provides a built-in pricing table for major LLM providers and
calculates per-request and cumulative cost savings from caching.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ModelPricing:
    """Pricing per million tokens for a model."""

    input_per_m: float
    output_per_m: float
    display_name: str = ""


# Built-in pricing table (USD per million tokens)
# Updated as of 2025; extendable via register_model()
PRICING_TABLE: dict[str, ModelPricing] = {
    "gpt-4o": ModelPricing(2.50, 10.0, "GPT-4o"),
    "gpt-4o-mini": ModelPricing(0.15, 0.60, "GPT-4o Mini"),
    "gpt-4-turbo": ModelPricing(10.0, 30.0, "GPT-4 Turbo"),
    "gpt-4": ModelPricing(30.0, 60.0, "GPT-4"),
    "gpt-3.5-turbo": ModelPricing(0.50, 1.50, "GPT-3.5 Turbo"),
    "claude-sonnet-4-20250514": ModelPricing(3.0, 15.0, "Claude Sonnet 4"),
    "claude-3-5-sonnet-20241022": ModelPricing(3.0, 15.0, "Claude 3.5 Sonnet"),
    "claude-3-haiku-20240307": ModelPricing(0.25, 1.25, "Claude 3 Haiku"),
    "claude-3-opus-20240229": ModelPricing(15.0, 75.0, "Claude 3 Opus"),
    "gemini-1.5-pro": ModelPricing(1.25, 5.0, "Gemini 1.5 Pro"),
    "gemini-1.5-flash": ModelPricing(0.075, 0.30, "Gemini 1.5 Flash"),
    "gemini-2.0-flash": ModelPricing(0.10, 0.40, "Gemini 2.0 Flash"),
}


def register_model(model_id: str, input_per_m: float, output_per_m: float, display_name: str = "") -> None:
    """Register a custom model's pricing.

    Args:
        model_id: Model identifier (e.g. "my-custom-model").
        input_per_m: Cost per million input tokens in USD.
        output_per_m: Cost per million output tokens in USD.
        display_name: Human-readable name (optional).
    """
    PRICING_TABLE[model_id] = ModelPricing(input_per_m, output_per_m, display_name or model_id)


def calculate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Calculate the cost of an API call in USD.

    Args:
        model: Model identifier.
        input_tokens: Number of input (prompt) tokens.
        output_tokens: Number of output (completion) tokens.

    Returns:
        Cost in USD. Returns 0.0 if the model is unknown.
    """
    pricing = PRICING_TABLE.get(model)
    if pricing is None:
        return 0.0
    cost = (input_tokens / 1_000_000) * pricing.input_per_m + (output_tokens / 1_000_000) * pricing.output_per_m
    return round(cost, 8)


def estimate_tokens(text: str) -> int:
    """Estimate token count for text using a simple heuristic.

    Falls back to a word-count heuristic when tiktoken is not available.

    Args:
        text: Input text.

    Returns:
        Estimated token count.
    """
    try:
        import tiktoken

        enc = tiktoken.encoding_for_model("gpt-4o")
        return len(enc.encode(text))
    except Exception:
        # Fallback: ~4 chars per token for English, ~2 for CJK
        ascii_chars = sum(1 for c in text if ord(c) < 128)
        non_ascii = len(text) - ascii_chars
        return max(1, (ascii_chars // 4) + (non_ascii // 2))


@dataclass
class CostTracker:
    """Tracks cumulative cost savings from caching.

    Maintains running totals of total spend, cached spend, and
    per-model breakdowns for reporting and dashboards.
    """

    total_api_cost: float = 0.0
    total_cached_cost: float = 0.0
    total_requests: int = 0
    total_cache_hits: int = 0
    total_tokens_saved: int = 0
    _per_model: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)

    def record_api_call(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Record an API call that actually hit the provider.

        Args:
            model: Model identifier.
            input_tokens: Input token count.
            output_tokens: Output token count.

        Returns:
            The cost of this call in USD.
        """
        cost = calculate_cost(model, input_tokens, output_tokens)
        self.total_api_cost += cost
        self.total_requests += 1

        if model not in self._per_model:
            self._per_model[model] = {"api_cost": 0.0, "cached_cost": 0.0, "requests": 0, "hits": 0, "tokens_saved": 0}
        self._per_model[model]["api_cost"] += cost
        self._per_model[model]["requests"] += 1
        return cost

    def record_cache_hit(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Record a cache hit (saved API call).

        Args:
            model: Model identifier.
            input_tokens: Input token count that was cached.
            output_tokens: Output token count that was cached.

        Returns:
            The amount saved in USD.
        """
        saved = calculate_cost(model, input_tokens, output_tokens)
        self.total_cached_cost += saved
        self.total_cache_hits += 1
        self.total_tokens_saved += input_tokens + output_tokens

        if model not in self._per_model:
            self._per_model[model] = {"api_cost": 0.0, "cached_cost": 0.0, "requests": 0, "hits": 0, "tokens_saved": 0}
        self._per_model[model]["cached_cost"] += saved
        self._per_model[model]["hits"] += 1
        self._per_model[model]["tokens_saved"] += input_tokens + output_tokens
        return saved

    @property
    def hit_rate(self) -> float:
        """Cache hit rate as a percentage (0-100)."""
        total = self.total_requests + self.total_cache_hits
        if total == 0:
            return 0.0
        return round((self.total_cache_hits / total) * 100, 2)

    @property
    def total_saved(self) -> float:
        """Total amount saved in USD."""
        return round(self.total_cached_cost, 6)

    @property
    def total_spent(self) -> float:
        """Total amount spent (actual API calls) in USD."""
        return round(self.total_api_cost, 6)

    def get_model_stats(self, model: str) -> dict[str, Any]:
        """Get cost stats for a specific model.

        Args:
            model: Model identifier.

        Returns:
            Dict with api_cost, cached_cost, requests, hits, tokens_saved.
        """
        return self._per_model.get(model, {
            "api_cost": 0.0, "cached_cost": 0.0, "requests": 0, "hits": 0, "tokens_saved": 0
        })

    def summary(self) -> str:
        """Return a human-readable summary of cost tracking."""
        lines = [
            "╔══════════════════════════════════════════╗",
            "║         cachellm Cost Report             ║",
            "╠══════════════════════════════════════════╣",
            f"║  Total API Calls:  {self.total_requests:>8}            ║",
            f"║  Cache Hits:       {self.total_cache_hits:>8}            ║",
            f"║  Hit Rate:         {self.hit_rate:>7.1f}%             ║",
            f"║  Tokens Saved:     {self.total_tokens_saved:>8}            ║",
            f"║  Cost Spent:       ${self.total_spent:>10.4f}         ║",
            f"║  Cost Saved:       ${self.total_saved:>10.4f}         ║",
            "╠══════════════════════════════════════════╣",
        ]
        for model, stats in sorted(self._per_model.items()):
            name = PRICING_TABLE.get(model, ModelPricing(0, 0, model)).display_name
            lines.append(f"║  {name[:30]:<30}         ║")
            lines.append(f"║    Calls: {stats['requests']:>5}  Hits: {stats['hits']:>5}    ║")
            lines.append(f"║    Saved: ${stats['cached_cost']:>8.4f}                ║")
        lines.append("╚══════════════════════════════════════════╝")
        return "\n".join(lines)
