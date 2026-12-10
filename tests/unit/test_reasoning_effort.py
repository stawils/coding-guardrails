"""reasoning_effort normalization (measured against llama-server + Qwen4).

Qwen4's chat template answers ``medium`` with HTTP 400 and raises (HTTP 500) when
the value arrives nested inside ``chat_template_kwargs``. The proxy therefore
hoists it to the top level and maps it to a level the profile declares.
"""

from __future__ import annotations

from coding_guardrails.proxy.handler import _sanitize_reasoning_effort

QWEN4 = "Qwen4-35B-A3B-UD-IQ3_XXS"  # declares ("off", "low", "high", "xhigh")
LEGACY = "Inkling-2-Mini-IQ4_NL"  # declares no reasoning_efforts


class TestSanitize:
    def test_none_sampling_is_untouched(self) -> None:
        assert _sanitize_reasoning_effort(QWEN4, None) is None

    def test_supported_level_passes_through(self) -> None:
        out = _sanitize_reasoning_effort(QWEN4, {"reasoning_effort": "low"})
        assert out["reasoning_effort"] == "low"

    def test_medium_is_mapped_not_forwarded(self) -> None:
        """`medium` is the value that 400s the whole request."""
        out = _sanitize_reasoning_effort(QWEN4, {"reasoning_effort": "medium"})
        assert out["reasoning_effort"] == "high"

    def test_unknown_level_falls_back_to_high(self) -> None:
        out = _sanitize_reasoning_effort(QWEN4, {"reasoning_effort": "turbo"})
        assert out["reasoning_effort"] == "high"

    def test_nested_value_is_hoisted_and_removed(self) -> None:
        """Nested reasoning_effort makes the Qwen4 template raise."""
        out = _sanitize_reasoning_effort(
            QWEN4, {"chat_template_kwargs": {"reasoning_effort": "medium"}}
        )
        assert out["reasoning_effort"] == "high"
        assert "chat_template_kwargs" not in out

    def test_nested_value_does_not_override_top_level(self) -> None:
        out = _sanitize_reasoning_effort(
            QWEN4,
            {"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "xhigh"}},
        )
        assert out["reasoning_effort"] == "low"
        assert "chat_template_kwargs" not in out

    def test_other_template_kwargs_survive(self) -> None:
        out = _sanitize_reasoning_effort(
            QWEN4, {"chat_template_kwargs": {"enable_thinking": False}}
        )
        assert out["chat_template_kwargs"] == {"enable_thinking": False}

    def test_profile_without_declared_levels_is_untouched(self) -> None:
        out = _sanitize_reasoning_effort(LEGACY, {"reasoning_effort": "medium"})
        assert out["reasoning_effort"] == "medium"

    def test_sampling_is_not_mutated(self) -> None:
        original = {"reasoning_effort": "medium", "temperature": 1.0}
        _sanitize_reasoning_effort(QWEN4, original)
        assert original["reasoning_effort"] == "medium"
