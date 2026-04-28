"""Tests for cost.py — cost tracking and estimation."""

import pytest
from cachellm.cost import (
    calculate_cost,
    estimate_tokens,
    register_model,
    CostTracker,
    PRICING_TABLE,
)


class TestCalculateCost:
    def test_gpt4o(self):
        cost = calculate_cost("gpt-4o", 1_000_000, 1_000_000)
        assert cost == 12.50  # $2.50 + $10.00

    def test_gpt4o_mini(self):
        cost = calculate_cost("gpt-4o-mini", 1_000_000, 1_000_000)
        assert cost == 0.75  # $0.15 + $0.60

    def test_claude_sonnet(self):
        cost = calculate_cost("claude-sonnet-4-20250514", 1_000_000, 1_000_000)
        assert cost == 18.0  # $3.00 + $15.00

    def test_unknown_model(self):
        cost = calculate_cost("unknown-model-xyz", 1_000_000, 1_000_000)
        assert cost == 0.0

    def test_zero_tokens(self):
        cost = calculate_cost("gpt-4o", 0, 0)
        assert cost == 0.0

    def test_partial_tokens(self):
        cost = calculate_cost("gpt-4o", 1000, 500)
        expected = (1000 / 1_000_000) * 2.50 + (500 / 1_000_000) * 10.0
        assert abs(cost - expected) < 1e-8


class TestRegisterModel:
    def test_register_custom(self):
        register_model("my-llm", 1.0, 5.0, "My LLM")
        assert "my-llm" in PRICING_TABLE
        assert PRICING_TABLE["my-llm"].input_per_m == 1.0
        assert PRICING_TABLE["my-llm"].output_per_m == 5.0
        # Verify calculation
        cost = calculate_cost("my-llm", 1_000_000, 1_000_000)
        assert cost == 6.0


class TestEstimateTokens:
    def test_english_text(self):
        text = "Hello world this is a test of token estimation"
        tokens = estimate_tokens(text)
        assert tokens > 0
        assert tokens < len(text)  # Should be fewer tokens than chars

    def test_cjk_text(self):
        text = "你好世界这是一个测试"
        tokens = estimate_tokens(text)
        assert tokens > 0

    def test_empty_text(self):
        tokens = estimate_tokens("")
        assert tokens >= 1


class TestCostTracker:
    def test_record_api_call(self):
        t = CostTracker()
        cost = t.record_api_call("gpt-4o", 1000, 500)
        assert cost > 0
        assert t.total_requests == 1

    def test_record_cache_hit(self):
        t = CostTracker()
        saved = t.record_cache_hit("gpt-4o", 1000, 500)
        assert saved > 0
        assert t.total_cache_hits == 1
        assert t.total_tokens_saved == 1500

    def test_hit_rate(self):
        t = CostTracker()
        t.record_api_call("gpt-4o", 1000, 500)
        t.record_cache_hit("gpt-4o", 1000, 500)
        t.record_cache_hit("gpt-4o", 1000, 500)
        assert t.hit_rate == pytest.approx(66.67, rel=0.01)

    def test_hit_rate_empty(self):
        t = CostTracker()
        assert t.hit_rate == 0.0

    def test_get_model_stats(self):
        t = CostTracker()
        t.record_api_call("gpt-4o", 1000, 500)
        t.record_cache_hit("gpt-4o", 1000, 500)
        stats = t.get_model_stats("gpt-4o")
        assert stats["requests"] == 1
        assert stats["hits"] == 1

    def test_summary(self):
        t = CostTracker()
        t.record_api_call("gpt-4o", 1000, 500)
        t.record_cache_hit("gpt-4o", 1000, 500)
        summary = t.summary()
        assert "Cost Report" in summary
        assert "GPT-4o" in summary or "gpt-4o" in summary
