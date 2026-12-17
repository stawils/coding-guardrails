"""Model-identity validation at the proxy boundary.

Regression: the proxy forwarded whatever `model` string it was given. With a
single-model llama-server the name is ignored, so a typo'd id, a job label, or
the doubled provider prefix pi's subagent emits (`coding-guardrails/
coding-guardrails/<id>`) all returned HTTP 200 — indistinguishable from a
correct request. Measured 2026-12-10: `model: "totally-bogus-model"` → 200.

The rule now: resolve to a served id, or 400. Prefix forms resolve (with a
warning) because the subagent tool really does send them; anything else fails
before the queue or the GPU is touched.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from coding_guardrails.proxy.server import GuardrailProxyServer

QWEN4 = "Qwen4-35B-A3B-UD-IQ3_XXS"


class FakeWriter:
    def __init__(self) -> None:
        self.writes: list[bytes] = []

    def write(self, payload: bytes) -> None:
        self.writes.append(payload)

    def is_closing(self) -> bool:
        return False

    def close(self) -> None:
        pass

    async def drain(self) -> None:
        return None


def make_server(model_name: str = QWEN4, backend_manager=None, strict: bool = True):
    srv = object.__new__(GuardrailProxyServer)
    srv._model_name = model_name
    srv._backend_manager = backend_manager
    srv._strict_model = strict
    return srv


def _request_body(model) -> bytes:
    body = {"messages": [{"role": "user", "content": "hi"}]}
    if model is not None:
        body["model"] = model
    return json.dumps(body).encode()


class TestResolveModel:
    def test_exact_id_is_accepted(self):
        assert make_server()._resolve_model(QWEN4) == QWEN4

    def test_provider_prefixed_id_resolves_to_served_id(self):
        srv = make_server()
        assert srv._resolve_model(f"coding-guardrails/{QWEN4}") == QWEN4

    def test_doubled_provider_prefix_resolves(self):
        """What pi's subagent tool actually sent on 2026-12-10."""
        srv = make_server()
        assert srv._resolve_model(f"coding-guardrails/coding-guardrails/{QWEN4}") == QWEN4

    def test_unknown_id_is_rejected(self):
        assert make_server()._resolve_model("totally-bogus-model") is None

    def test_unknown_id_with_matching_looking_prefix_is_rejected(self):
        assert make_server()._resolve_model("openrouter/some-other-model") is None

    def test_suffix_that_is_not_the_served_id_is_rejected(self):
        """A prefix strip must land on the served id, not merely shorten."""
        assert make_server()._resolve_model("a/b/Qwen4") is None

    def test_missing_model_resolves_to_first_served_id(self):
        assert make_server()._resolve_model(None) == QWEN4
        assert make_server()._resolve_model("") == QWEN4

    def test_multi_model_manager_ids_are_all_served(self):
        mgr = SimpleNamespace(model_ids=["A-model", "B-model"])
        srv = make_server(backend_manager=mgr)
        assert srv._resolve_model("A-model") == "A-model"
        assert srv._resolve_model("coding-guardrails/B-model") == "B-model"
        assert srv._resolve_model("C-model") is None

    def test_empty_string_ids_are_ignored(self):
        mgr = SimpleNamespace(model_ids=[""])
        srv = make_server(backend_manager=mgr)
        assert srv._served_model_ids() == [QWEN4]

    def test_strict_off_accepts_anything(self):
        """Escape hatch for clients that label requests with a job name."""
        srv = make_server(strict=False)
        assert srv._resolve_model("my-eval-label") == "my-eval-label"
        assert srv._resolve_model(None) == QWEN4


class TestHandleCompletions:
    async def test_unknown_model_gets_400_and_never_reaches_the_backend(self):
        srv = make_server()
        w = FakeWriter()
        await srv._handle_completions(w, _request_body("totally-bogus-model"))

        raw = b"".join(w.writes)
        assert raw.startswith(b"HTTP/1.1 400"), raw[:80]
        assert b"Unknown model" in raw
        assert QWEN4.encode() in raw  # the error names what IS served

    async def test_prefixed_model_is_rewritten_to_the_served_id(self):
        srv = make_server()

        async def fake_handler(body):
            return {"id": "x", "object": "chat.completion", "model": body["model"],
                    "choices": [{"index": 0}]}

        srv._run_handler = fake_handler  # type: ignore[method-assign]
        srv._client = SimpleNamespace(last_usage=None)
        srv._serialize = False
        w = FakeWriter()
        await srv._handle_completions(
            w, _request_body(f"coding-guardrails/coding-guardrails/{QWEN4}")
        )

        raw = b"".join(w.writes)
        assert raw.startswith(b"HTTP/1.1 200"), raw[:80]
        assert json.loads(raw.partition(b"\r\n\r\n")[2])["model"] == QWEN4
