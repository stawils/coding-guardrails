"""Unit tests for the usage-carrying boundary in the proxy.

Regression: the proxy re-serializes the response instead of relaying the
backend body, so `usage` was dropped and every client saw 0/0/0 — while the
subagent token accounting read exactly those zeros.
"""
from types import SimpleNamespace

from coding_guardrails.proxy.handler import attach_usage, attach_usage_to_events


def _payload(usage=None):
    body = {"id": "chatcmpl-x", "object": "chat.completion", "choices": [{"index": 0}]}
    if usage is not None:
        body["usage"] = usage
    return body


def _client(usage):
    return SimpleNamespace(last_usage=usage)


class TestAttachUsage:
    def test_zero_usage_replaced_from_client(self):
        client = _client({0: SimpleNamespace(prompt_tokens=17, completion_tokens=5, total_tokens=22)})
        out = attach_usage(_payload({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}), client)
        assert out["usage"] == {"prompt_tokens": 17, "completion_tokens": 5, "total_tokens": 22}

    def test_missing_usage_key_added(self):
        client = _client({0: SimpleNamespace(prompt_tokens=3, completion_tokens=4, total_tokens=7)})
        out = attach_usage(_payload(), client)
        assert out["usage"]["total_tokens"] == 7

    def test_dict_usage_objects_accepted(self):
        client = _client({0: {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}})
        out = attach_usage(_payload(), client)
        assert out["usage"]["total_tokens"] == 3

    def test_existing_nonzero_usage_is_not_overwritten(self):
        client = _client({0: SimpleNamespace(prompt_tokens=99, completion_tokens=99, total_tokens=198)})
        keep = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
        out = attach_usage(_payload(keep), client)
        assert out["usage"] == keep

    def test_no_capture_leaves_zeros(self):
        out = attach_usage(_payload({"total_tokens": 0}), _client({}))
        assert out["usage"] == {"total_tokens": 0}

    def test_client_without_attribute_is_safe(self):
        """No capture seam at all: payload passes through with no usage key."""
        out = attach_usage(_payload(), SimpleNamespace())
        assert "usage" not in out

    def test_total_derived_when_missing(self):
        client = _client({0: SimpleNamespace(prompt_tokens=8, completion_tokens=2)})
        out = attach_usage(_payload(), client)
        assert out["usage"]["total_tokens"] == 10

    def test_cache_counters_surfaced(self):
        client = _client({0: SimpleNamespace(
            prompt_tokens=5, completion_tokens=1, total_tokens=6, cache_read_input_tokens=40)})
        out = attach_usage(_payload(), client)
        assert out["usage"]["prompt_tokens_details"] == {"cached_tokens": 40}

    def test_non_dict_payload_untouched(self):
        events = [{"data": "x"}]
        assert attach_usage(events, _client({0: SimpleNamespace(prompt_tokens=1)})) is events

    def test_all_zero_capture_does_not_invent_counts(self):
        client = _client({0: SimpleNamespace(prompt_tokens=0, completion_tokens=0, total_tokens=0)})
        out = attach_usage(_payload({"total_tokens": 0}), client)
        assert out["usage"] == {"total_tokens": 0}


class TestAttachUsageToEvents:
    """Streaming clients saw no usage at all: forge's SSE converters hardcode
    zeros, and attach_usage deliberately ignores event lists. pi asks for
    ``stream_options.include_usage`` and was reading those zeros into subagent
    accounting (measured 2026-12-10: meta.usage all zeros, direct curl fine)."""

    @staticmethod
    def _events():
        return [
            {"id": "chatcmpl-a", "object": "chat.completion.chunk", "created": 123,
             "model": "Qwen4", "choices": [{"index": 0, "delta": {"content": "hi"}}]},
        ]

    def test_usage_chunk_is_appended_before_done(self):
        events = self._events()
        client = _client({0: SimpleNamespace(prompt_tokens=17, completion_tokens=5, total_tokens=22)})
        out = attach_usage_to_events(events, client)
        assert len(out) == 2
        assert out[-1]["usage"] == {"prompt_tokens": 17, "completion_tokens": 5, "total_tokens": 22}
        assert out[-1]["choices"] == []  # spec: usage chunk carries no choices

    def test_usage_chunk_reuses_the_stream_identity(self):
        out = attach_usage_to_events(self._events(), _client({0: {"total_tokens": 3}}))
        assert out[-1]["id"] == "chatcmpl-a"
        assert out[-1]["model"] == "Qwen4"
        assert out[-1]["object"] == "chat.completion.chunk"
        assert out[-1]["created"] == 123

    def test_not_requested_leaves_events_untouched(self):
        events = self._events()
        client = _client({0: SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2)})
        assert attach_usage_to_events(events, client, requested=False) is events

    def test_no_capture_appends_nothing(self):
        events = self._events()
        assert attach_usage_to_events(events, _client({})) is events

    def test_existing_nonzero_usage_is_not_duplicated(self):
        events = self._events()
        events[0]["usage"] = {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}
        client = _client({0: SimpleNamespace(prompt_tokens=99, completion_tokens=99, total_tokens=198)})
        out = attach_usage_to_events(events, client)
        assert out is events
        assert len(out) == 1

    def test_empty_event_list_is_safe(self):
        assert attach_usage_to_events([], _client({0: {"total_tokens": 5}})) == []

    def test_non_list_payload_untouched(self):
        assert attach_usage_to_events({"a": 1}, _client({0: {"total_tokens": 5}})) == {"a": 1}
