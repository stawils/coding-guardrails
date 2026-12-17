"""Conversation history must survive preprocessing intact.

Regression: the proxy used to strip assistant text-only messages from inbound
history whenever the request declared tools (Pi always declares tools). In a
normal chat that removed every prior answer, leaving a run of consecutive user
messages. The model then treated older user turns as unanswered and re-answered
them each request — the conversation "flow" was cut.
"""

from __future__ import annotations

from forge.context.manager import ContextManager
from forge.context.strategies import TieredCompact
from forge.core.workflow import TextResponse

from coding_guardrails.middleware import CodingGuardrails
from coding_guardrails.proxy.handler import handle_chat_completions

from tests.unit.test_handler_respond import _FakeClient, _tool


BASH = _tool("bash", {"command": {"type": "string"}})


def _ctx() -> ContextManager:
    return ContextManager(strategy=TieredCompact(), budget_tokens=32000)


async def test_assistant_text_history_preserved_when_tools_declared() -> None:
    """Prior assistant replies remain in the prompt sent to the backend."""
    client = _FakeClient([TextResponse("Sure, here is the detailed answer to your question, with enough words to pass the text-passthrough length threshold comfortably.")])
    body = {
        "model": "m",
        "stream": False,
        "tools": [BASH],
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Hello! How can I help?"},
            {"role": "user", "content": "who are you"},
            {"role": "assistant", "content": "I am a coding assistant."},
            {"role": "user", "content": "what is 2+2"},
        ],
    }

    await handle_chat_completions(
        body, client, _ctx(), CodingGuardrails(), max_retries=2,
    )

    sent = client.sent[0]
    conversation = [
        (m["role"], m.get("content"))
        for m in sent
        if m.get("role") in ("user", "assistant")
    ]
    assert conversation == [
        ("user", "hi"),
        ("assistant", "Hello! How can I help?"),
        ("user", "who are you"),
        ("assistant", "I am a coding assistant."),
        ("user", "what is 2+2"),
    ]


async def test_empty_user_message_still_normalized() -> None:
    """Pi's empty 'continue' user turn is still rewritten."""
    client = _FakeClient([TextResponse("ok, continuing with the work now and providing a response that is long enough to pass through without retrying.")])
    body = {
        "model": "m",
        "stream": False,
        "tools": [BASH],
        "messages": [
            {"role": "user", "content": "start"},
            {"role": "assistant", "content": "working"},
            {"role": "user", "content": "\n"},
        ],
    }

    await handle_chat_completions(
        body, client, _ctx(), CodingGuardrails(), max_retries=2,
    )

    sent = client.sent[0]
    users = [m.get("content") for m in sent if m.get("role") == "user"]
    assert users == ["start", "Continue working."]
