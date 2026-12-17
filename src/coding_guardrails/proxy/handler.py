"""Request handler — bridges HTTP, Forge Layer 1, and our Layer 2 guardrails.

Chain of responsibility:
1. Agent → OpenAI request → our proxy
2. Layer 1 (Forge): run_inference → rescue, validate, retry
3. Layer 2 (our rules): check tool calls against coding guardrails
4. If blocked → return tool-error response
5. If allowed → return OpenAI-compatible response to agent
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any

from forge.clients.base import LLMClient
from forge.context.manager import ContextManager
from forge.core.inference import fold_and_serialize
from coding_guardrails.proxy.layer1 import run_inference_instrumented as run_inference
from forge.core.workflow import ToolCall, ToolSpec, TextResponse
from forge.errors import ToolCallError
from forge.guardrails import ErrorTracker, ResponseValidator
from forge.proxy.convert import (
    openai_to_messages,
    tool_calls_to_openai,
    tool_calls_to_sse_events,
    text_response_to_openai,
    text_to_sse_events,
)
from forge.tools.respond import RESPOND_TOOL_NAME

from coding_guardrails.middleware import CodingGuardrails
from coding_guardrails.models.profiles import get_profile
from coding_guardrails.proxy.acceptance import wrap_bare_acceptance_report
from coding_guardrails.rules.base import ToolCall as GuardrailToolCall

logger = logging.getLogger("coding_guardrails.proxy")

# ── Banner helpers ──────────────────────────────────────────────────────────

_BANNER_WIDTH = 60


def _banner(label: str, char: str = "-") -> str:
    pad = _BANNER_WIDTH - len(label) - 4
    left = pad // 2
    right = pad - left
    return f"{char * left} >> {label} << {char * right}"


def _short(msg: str, width: int = 80) -> str:
    if len(msg) <= width:
        return msg
    return msg[:width - 3] + "..."


def _fmt_tools(calls: list[ToolCall]) -> str:
    parts = [f"{tc.tool}({','.join(f'{k}={_short(str(v),20)}' for k, v in list(tc.args.items())[:3])})" for tc in calls]
    return " | ".join(parts)


def _fmt_elapsed(seconds: float) -> str:
    if seconds < 1.0:
        return f"{seconds * 1000:.0f}ms"
    return f"{seconds:.1f}s"


def attach_usage(payload: Any, client: Any) -> Any:
    """Copy the backend's token counts onto an outgoing OpenAI payload.

    The proxy re-serializes forge's validated response instead of relaying the
    backend body, so the ``usage`` object was dropped and every client saw
    ``0/0/0`` -- which silently breaks agent token accounting and cost reports.
    forge already normalizes the backend's numbers into ``client.last_usage``
    (keyed by slot); copy them here at the boundary.

    Deliberately conservative:
    - non-dict payloads (SSE event lists) are returned untouched here; the
      streaming equivalent is :func:`attach_usage_to_events`;
    - a payload that already carries a non-zero total is left alone, so a
      backend that does report usage end-to-end is never second-guessed;
    - if forge captured nothing (backend without a usage field), the payload
      keeps its zeros rather than inventing counts.

    Caveat, documented rather than hidden: ``last_usage`` holds the LAST attempt
    of a request, so a request that Forge retried reports the final attempt's
    tokens, not the sum across attempts. Reporting the last attempt beats
    reporting zero, but it is not an exact bill.
    """
    if not isinstance(payload, dict):
        return payload

    existing = payload.get("usage")
    if isinstance(existing, dict) and (existing.get("total_tokens") or 0) > 0:
        return payload

    usage = _client_usage(client)
    if usage is None:
        return payload

    payload["usage"] = usage
    return payload


def _client_usage(client: Any) -> dict[str, Any] | None:
    """The backend's token counts for the last inference, as an OpenAI usage dict.

    Single source of truth for both response shapes: the non-streaming body
    (:func:`attach_usage`) and the trailing SSE chunk (:func:`attach_usage_to_events`).
    Returns ``None`` when forge captured nothing, so the caller keeps its own
    zeros rather than inventing counts.
    """
    raw = getattr(client, "last_usage", None)
    if not isinstance(raw, dict) or not raw:
        return None

    usage = raw.get(0)
    if usage is None:
        usage = next(iter(raw.values()), None)
    if usage is None:
        return None

    def _count(name: str) -> int:
        if isinstance(usage, dict):
            return int(usage.get(name) or 0)
        return int(getattr(usage, name, 0) or 0)

    prompt = _count("prompt_tokens")
    completion = _count("completion_tokens")
    total = _count("total_tokens") or (prompt + completion)
    if prompt == 0 and completion == 0:
        return None

    out = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }
    # Anthropic-style cache counters, carried when the backend reports them.
    cached = _count("cache_read_input_tokens")
    if cached:
        out["prompt_tokens_details"] = {"cached_tokens": cached}
    return out


def attach_usage_to_events(
    events: Any, client: Any, requested: bool = True
) -> Any:
    """Append the OpenAI usage chunk to a streaming response's event list.

    forge's SSE converters hardcode ``usage`` to zeros on every chunk, so a
    streaming client saw no token counts at all even though the proxy buffers
    the response and therefore *has* the backend's numbers. pi asks for them
    (``stream_options.include_usage``) and read zeros into subagent accounting.

    Per the OpenAI spec the usage chunk is an empty-``choices`` event placed
    just before ``[DONE]``, and it is only sent when the client opted in — so
    ``requested=False`` returns the events untouched. A list that already
    carries a non-zero usage anywhere is left alone (never second-guess a
    backend that reports usage end to end).
    """
    if not requested or not isinstance(events, list) or not events:
        return events

    for event in events:
        if not isinstance(event, dict):
            continue
        existing = event.get("usage")
        if isinstance(existing, dict) and (existing.get("total_tokens") or 0) > 0:
            return events

    usage = _client_usage(client)
    if usage is None:
        return events

    # Copy the identifying fields from the last real chunk so the usage event is
    # indistinguishable from the stream it belongs to (id/model must match).
    template = next((e for e in reversed(events) if isinstance(e, dict)), {})
    chunk = {
        "id": template.get("id", f"chatcmpl-{uuid.uuid4().hex[:12]}"),
        "object": "chat.completion.chunk",
        "created": template.get("created", int(time.time())),
        "model": template.get("model", "coding-guardrails"),
        "choices": [],
        "usage": usage,
    }
    return [*events, chunk]


# OpenAI-compatible top-level body fields plumbed from inbound to client.
# Note: max_tokens / n_predict are handled by SafeLlamafileClient, not here.
_SAMPLING_FIELDS = (
    "temperature", "top_p", "top_k", "min_p",
    "repeat_penalty", "presence_penalty", "seed",
    "chat_template_kwargs",
    # Thinking control (llama.cpp /v1/chat/completions): OpenAI-style effort
    # level passed to the jinja template + reasoning block token budget.
    "reasoning_effort", "thinking_budget_tokens",
)


#: Closest supported level for a value a model's template rejects. "medium" is
#: the trap in practice: it is the generic middle value many clients send, and
#: Qwen4's template answers it with HTTP 400 (measured 2026-12-09).
_EFFORT_FALLBACK = {"medium": "high", "minimal": "low", "none": "off", "auto": "high"}


def _sanitize_reasoning_effort(
    model_name: str, sampling: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Normalize ``reasoning_effort`` to a value the model's template accepts.

    Two rules, both measured against llama-server + Qwen4 on 2026-12-09:

    1. The value must travel **top-level**. Nested inside ``chat_template_kwargs``
       the Qwen4 template raises (HTTP 500), so a nested copy is hoisted out.
    2. Only the levels the profile declares are sent. Anything else is mapped to
       the nearest supported level (``medium`` -> ``high``) instead of 400-ing
       the whole request.

    A profile that declares no ``reasoning_efforts`` is left untouched.
    """
    if not sampling:
        return sampling
    out = dict(sampling)

    ckw = dict(out.get("chat_template_kwargs") or {})
    nested = ckw.pop("reasoning_effort", None)
    if nested is not None and "reasoning_effort" not in out:
        out["reasoning_effort"] = nested
    if ckw:
        out["chat_template_kwargs"] = ckw
    else:
        out.pop("chat_template_kwargs", None)

    effort = out.get("reasoning_effort")
    if effort is None:
        return out
    profile = get_profile(model_name)
    allowed = getattr(profile, "reasoning_efforts", None) if profile else None
    if allowed and effort not in allowed:
        mapped = _EFFORT_FALLBACK.get(effort, "high")
        if mapped not in allowed:
            mapped = allowed[0]
        logger.info(
            "reasoning_effort %r -> %r (profile %s accepts %s)",
            effort, mapped, profile.name, list(allowed),
        )
        out["reasoning_effort"] = mapped
    return out


def _extract_sampling(body: dict[str, Any]) -> dict[str, Any] | None:
    """Pull recognized sampling fields from the inbound request body."""
    extracted = {f: body[f] for f in _SAMPLING_FIELDS if f in body}
    # Also forward max_tokens variants — SafeLlamafileClient handles them
    for field in ("max_tokens", "max_completion_tokens", "n_predict"):
        if field in body:
            extracted[field] = body[field]
    # Normalize: max_completion_tokens → max_tokens
    if "max_completion_tokens" in extracted and "max_tokens" not in extracted:
        extracted["max_tokens"] = extracted.pop("max_completion_tokens")
    else:
        extracted.pop("max_completion_tokens", None)
    return extracted or None


# ── Vision captioning (image → caption → text) ──────────────────────────────
# Multimodal backends (e.g. Qwen3.8-27B with an mmproj attached) can see
# images, but the guardrails message pipeline is text-only (Forge's converter
# drops image_url blocks). So before conversion we ask the backend to caption
# each inbound image and substitute a text block: [image: <caption>]. The
# main request stays text-only; the caption call goes straight to the backend.
_VISION_CAPTION_PROMPT = (
    "Describe this image in 1-2 concise sentences for an AI coding agent. "
    "Report visible text, numbers, shapes, UI elements, or diagrams exactly. "
    "Do not speculate beyond what is visible."
)
_VISION_MAX_TOKENS = 256
_VISION_TIMEOUT = 60.0


def _image_urls_in(content: Any) -> list[str]:
    """Extract image_url values from OpenAI list-style content."""
    if not isinstance(content, list):
        return []
    return [
        (b.get("image_url") or {}).get("url", "")
        for b in content
        if isinstance(b, dict) and b.get("type") == "image_url"
    ]


async def _caption_image_url(client: LLMClient, image_url: str) -> str:
    """Ask the (multimodal) backend to caption one image. Returns '' on failure."""
    http = getattr(client, "_http", None)
    base = getattr(client, "base_url", "")
    if http is None or not base:
        return ""
    body: dict[str, Any] = {
        "model": "vision-caption",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": _VISION_CAPTION_PROMPT},
            ],
        }],
        "max_tokens": _VISION_MAX_TOKENS,
        "temperature": 0.1,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        resp = await asyncio.wait_for(
            http.post(f"{base}/chat/completions", json=body),
            timeout=_VISION_TIMEOUT,
        )
        if resp.status_code != 200:
            logger.warning("vision caption failed (HTTP %s)", resp.status_code)
            return ""
        data = resp.json()
        return (data["choices"][0]["message"].get("content") or "").strip()
    except Exception as exc:  # noqa: BLE001 — degrade, never kill the request
        logger.warning("vision caption error: %s", exc)
        return ""


async def caption_images_in_messages(
    openai_messages: list[dict[str, Any]],
    client: LLMClient,
    *,
    captioner=None,
) -> list[dict[str, Any]]:
    """Replace image_url blocks with '[image: caption]' text blocks.

    Each image is captioned once via the backend. On failure a placeholder
    keeps the request alive (e.g. text-only backend without mmproj).
    """
    caption = captioner or (lambda url: _caption_image_url(client, url))
    out: list[dict[str, Any]] = []
    for msg in openai_messages:
        content = msg.get("content")
        if not _image_urls_in(content):
            out.append(msg)
            continue
        blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
        new_blocks: list[dict[str, Any]] = []
        for block in blocks:
            if isinstance(block, dict) and block.get("type") == "image_url":
                url = (block.get("image_url") or {}).get("url", "")
                caption_text = await caption(url) if url else ""
                text = f"[image: {caption_text}]" if caption_text else "[image: (unavailable)]"
                new_blocks.append({"type": "text", "text": text})
            else:
                new_blocks.append(block)
        out.append({**msg, "content": new_blocks})
    return out


# ── Role normalization (system/developer to the front) ─────────────────────
# The Qwen3.5/3.8 jinja chat template requires the first message to be a
# system/developer message; llama-server's --jinja parser generation hard-fails
# with "System message must be at the beginning" if a `developer`-role message
# appears later in the stream. OpenAI clients legitimately emit developer
# messages mid-conversation (repo context, runtime instructions). Hoisting all
# system/developer messages to the front preserves semantics and satisfies the
# template. Verified trigger matrix 2026-08-31 via direct backend probes.
_CONVERGENCE_NUDGE = (
    "You have been working through several tool calls. If the task is complete "
    "and the deliverable file is written and verified, STOP calling tools and "
    "produce your final summary/report now. Only continue if real work remains."
)

_CONVERGENCE_NUDGE_FIRM = (
    "You have completed many tool calls. If you have not written the deliverable "
    "file yet, write it NOW in one tool call, then STOP and emit your final "
    "summary/report. Do not launch into more analysis or re-verification."
)


def _convergence_nudge_openai(openai_messages: list[dict[str, Any]], after: int, firm_after: int = 12) -> str | None:
    """Return a convergence reminder when the conversation already contains many
    assistant tool-call turns. Targets the 'keeps going' terminal-discipline
    failure (model re-verifies instead of finalizing). Soft (conditional) up to
    ``firm_after`` tool-call turns; imperative beyond it. ``after <= 0`` disables."""
    if after <= 0:
        return None
    tool_calls = sum(
        1
        for m in openai_messages
        if m.get("role") == "assistant" and m.get("tool_calls")
    )
    if tool_calls >= firm_after:
        return _CONVERGENCE_NUDGE_FIRM
    if tool_calls >= after:
        return _CONVERGENCE_NUDGE
    return None


def _normalize_message_roles(openai_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Move all system/developer messages to the front, preserving relative order."""
    if not openai_messages:
        return openai_messages
    sys_msgs = [m for m in openai_messages if m.get("role") in ("system", "developer")]
    if not sys_msgs:
        return openai_messages
    rest = [m for m in openai_messages if m.get("role") not in ("system", "developer")]
    normalized = sys_msgs + rest
    return normalized if normalized != openai_messages else openai_messages


def _extract_tool_specs(request_tools: list[dict[str, Any]] | None) -> list[ToolSpec]:
    """Extract ToolSpec objects from OpenAI tools array."""
    if not request_tools:
        return []
    specs = []
    for tool in request_tools:
        if tool.get("type") != "function":
            continue
        func = tool.get("function", {})
        specs.append(ToolSpec.from_json_schema(
            name=func.get("name", ""),
            description=func.get("description", ""),
            schema=func.get("parameters", {}),
        ))
    return specs


def _forge_call_to_guardrail_call(tc: ToolCall) -> GuardrailToolCall:
    """Convert a Forge ToolCall to our guardrail ToolCall."""
    return GuardrailToolCall(tool=tc.tool, args=dict(tc.args))


def _make_block_response(
    blocked_tool: str,
    nudge: str,
    model: str = "coding-guardrails",
) -> dict[str, Any]:
    """Create an OpenAI tool-error response for a blocked call.

    Returns the nudge as a tool result with an error indicator,
    so the agent sees it as a failed tool call and can adapt.
    """
    import uuid
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": blocked_tool,
                        "arguments": json.dumps({}),
                    },
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "guardrail": {
            "blocked": True,
            "nudge": nudge,
        },
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _text_retry_nudge(raw_response: str) -> str:
    """Softer retry nudge that acknowledges the task might be done."""
    return (
        "Your previous response was text instead of a tool call. "
        "If the task is complete, respond with a plain text summary. "
        "Otherwise, make a tool call to continue working."
    )


def _terminal_retry_nudge(raw_response: str) -> str:
    """Retry nudge for terminal-tool workflows (request declared a respond tool).

    Mirrors pi's proven enforcement: name the exact tool and the exact action.
    The generic "respond with a tool call" nudge leaves models to guess which
    tool — they re-answer in prose and exhaust retries.
    """
    return (
        "Your previous response was text instead of a tool call. "
        "If the task is complete, call the respond tool with your final answer. "
        "Otherwise, make a tool call to continue working."
    )


def _text_response_to_openai_relayed(
    text: str,
    model: str = "coding-guardrails",
    reasoning: str = "",
    reasoning_replay: str = "keep-last",
) -> dict[str, Any]:
    """OpenAI-compatible response for a plain text answer, optionally carrying
    captured reasoning per the replay policy (mirrors Forge's tool-call
    converters): 'keep-last' → reasoning_content field; 'full' → merged into
    content; 'none' → plain text only."""
    response = text_response_to_openai(text, model=model)
    if not reasoning:
        return response
    message = response["choices"][0]["message"]
    if reasoning_replay == "keep-last":
        message["reasoning_content"] = reasoning
    elif reasoning_replay == "full":
        message["content"] = (reasoning + "\n\n" + text) if text else reasoning
    return response


def _text_to_sse_events_relayed(
    text: str,
    model: str = "coding-guardrails",
    reasoning: str = "",
    reasoning_replay: str = "keep-last",
) -> list[dict[str, Any]]:
    """SSE chunks for a plain text answer with an optional leading reasoning
    delta (DeepSeek-style reasoning_content), matching `_text_response_to_openai_relayed`."""
    if not reasoning:
        return text_to_sse_events(text, model=model)
    cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    events: list[dict[str, Any]] = []
    delta: dict[str, Any] = {"role": "assistant"}
    if reasoning_replay == "full":
        delta["content"] = reasoning
        events.append({
            "id": cmpl_id, "object": "chat.completion.chunk", "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        })
    elif reasoning_replay == "keep-last":
        delta["reasoning_content"] = reasoning
        events.append({
            "id": cmpl_id, "object": "chat.completion.chunk", "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        })
    events.extend(text_to_sse_events(text, model=model))
    return events


def _reset_conversation_state(guardrails: CodingGuardrails) -> None:
    """Reset per-conversation rule state on a fresh conversation.

    Triggered when a request arrives with no assistant messages in history
    (a new/fresh conversation, /new, /resume, or an eval runner's first
    request). Delegates to the middleware, which resets every stateful rule
    that exposes ``reset()`` — critically the session budget, which was a
    per-process counter otherwise, so after ~100 cumulative edits every later
    conversation was hard-blocked with "Budget exhausted" — a long-horizon
    task killer that looked like the model refusing to work.
    """
    guardrails.reset_conversation_state()


async def handle_chat_completions(
    body: dict[str, Any],
    client: LLMClient,
    context_manager: ContextManager,
    guardrails: CodingGuardrails,
    max_retries: int = 3,
    rescue_enabled: bool = True,
    auto_no_thinking: bool = False,
    vision_captioning: bool = True,
    convergence_nudge_after: int = 0,
    reasoning_replay: str = "keep-last",
    thinking_budget_tokens: int = 4096,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Handle /v1/chat/completions with Forge Layer 1 + our Layer 2.

    1. Forge validates, rescues, retries (Layer 1)
    2. Our guardrails check tool calls (Layer 2)
    3. Return OpenAI-compatible response
    """
    openai_messages = body.get("messages", [])
    request_tools = body.get("tools")
    is_stream = body.get("stream", False)
    model_name = body.get("model", "coding-guardrails")
    sampling = _sanitize_reasoning_effort(model_name, _extract_sampling(body))

    # Role normalization first: hoist system/developer to the front so the
    # jinja template's "system message at the beginning" guard never fires
    # (llama-server --jinja parser generation 400s on mid-stream developer).
    openai_messages = _normalize_message_roles(openai_messages)

    # Vision captioning: replace image_url blocks with captions before any
    # processing (Forge's converter would otherwise drop the images entirely).
    # The backend must be multimodal (mmproj attached) for captions to work;
    # otherwise each image degrades to a placeholder and the request proceeds.
    if vision_captioning:
        openai_messages = await caption_images_in_messages(openai_messages, client)

    # Reset stateful rules on new conversations.
    # Detect new conversation: no assistant messages in history (no prior
    # tool calls or text responses). This handles /new, /resume to fresh
    # sessions, and first requests from eval runners. More robust than
    # checking message count, which varies with system prompt length.
    has_assistant = any(m.get("role") == "assistant" for m in openai_messages)
    if not has_assistant:
        _reset_conversation_state(guardrails)

    # Normalize empty user messages to continue signals. Pi sends empty user
    # messages ("\n") as "continue" signals, which local models otherwise see
    # as an empty turn.
    #
    # Do NOT strip assistant text-only messages from history. They are the
    # conversation's prior answers; dropping them leaves a run of consecutive
    # user messages with no replies in between, so the model treats older user
    # turns as unanswered and re-answers them on every request (chat flow
    # breaks). The tool-call enforcement prompt already steers tool loops;
    # history must stay intact.
    if request_tools:
        cleaned = []
        for m in openai_messages:
            role = m.get("role", "")
            content = m.get("content", "")

            # Replace empty/trivial user messages
            if role == "user" and (not content or (isinstance(content, str) and content.strip() == "")):
                m = {**m, "content": "Continue working."}

            cleaned.append(m)
        openai_messages = cleaned

    # Input scanning — detect prompt-injection signatures in message content
    # (indirect injection via tool results is the dangerous class). Mark mode
    # inserts a spotlighting warning after tainted tool output so the model
    # treats it as data; user messages are flagged (logged) only.
    if guardrails.input_scanning:
        scan = guardrails.input_scanning.scan_messages(openai_messages)
        if scan.has_findings:
            logger.warning(
                "INPUT SCAN: %d injection signature(s) detected", len(scan.findings),
            )
        openai_messages = scan.messages

    # Inject tool-call enforcement. Two regimes:
    #   - Request declared a respond-style terminal tool → finish with respond().
    #   - Real coding agent (bash/read/edit/write, no respond tool) → finish with
    #     a plain-text summary (Pi/Cline treat text as the terminal signal).
    _REAL_AGENT_TOOLS = {"bash", "read", "write", "edit"}
    tool_names_lower = set()
    if request_tools:
        for t in request_tools:
            fname = t.get("function", {}).get("name", "")
            if fname:
                tool_names_lower.add(fname.lower())

    if RESPOND_TOOL_NAME in tool_names_lower:
        # Terminal-tool enforcement — mirrors pi's proven wording. Without it,
        # models answer in prose and terminal-tool workflows (Forge evals,
        # custom respond() agents) retry until they fail.
        enforcement = (
            "When the task is COMPLETE and you have a final answer, call the "
            f"{RESPOND_TOOL_NAME} tool with your final answer. "
            "Do NOT reply in free text when a respond tool is available."
        )
    elif _REAL_AGENT_TOOLS & tool_names_lower:
        enforcement = (
            "When working on a task, respond by calling tools (bash, read, edit, write). "
            "When the task is COMPLETE and you have nothing left to do, respond with plain text summarizing what was done. "
            "Do NOT call unnecessary tools just to have a tool call. If unsure, call bash with 'echo ready'. "
            "Before finishing, run the project's linter (e.g. ruff check) on every file you touched; apply only the trivial single-line fixes it reports (unused import, extraneous f-prefix) and note anything larger rather than silently applying it."
        )
    else:
        enforcement = None

    # Convergence nudge: if the conversation is already deep into a tool loop,
    # append a conditional reminder so the model finalizes instead of continuing
    # to re-verify (terminal-discipline failure mode).
    nudge = _convergence_nudge_openai(openai_messages, convergence_nudge_after)
    if nudge and enforcement:
        enforcement = enforcement + "\n\n" + nudge

    if enforcement and openai_messages:
        first = openai_messages[0]
        if first.get("role") == "system":
            content = first.get("content", "")
            if enforcement not in content:
                openai_messages[0] = {**first, "content": content + "\n\n" + enforcement}
        else:
            openai_messages.insert(0, {"role": "system", "content": enforcement})

    # Canary token — plant the tripwire in the system prompt. Injected every
    # request when absent (idempotent); the canary rule (Layer 2) blocks any
    # tool call that echoes it back.
    if guardrails.canary and request_tools and openai_messages:
        canary_text = guardrails.canary.injection_text
        first = openai_messages[0]
        if first.get("role") == "system":
            content = first.get("content", "")
            if guardrails.canary.token not in content:
                openai_messages[0] = {**first, "content": content + "\n\n" + canary_text}
        else:
            openai_messages.insert(0, {"role": "system", "content": canary_text})

    # Convert inbound
    messages = openai_to_messages(openai_messages)
    tool_specs = _extract_tool_specs(request_tools)

    # Note: we do NOT inject Forge's respond() tool. With local models like
    # Qwen3.5-9B, respond() becomes an escape hatch — the model calls respond()
    # instead of action tools (bash, read, edit), causing high retry rates.
    # Forge handles this gracefully: text responses pass through Layer 1 as-is.

    tool_names = [s.name for s in tool_specs]

    # No tools → plain chat completion (generation).
    #
    # Thinking policy:
    #  - auto-no-thinking (default) disables thinking for clean direct answers;
    #    a request that explicitly opts in wins (enable_thinking via
    #    chat_template_kwargs, or a top-level reasoning_effort).
    #  - When thinking runs we bound the reasoning block (thinking_budget_tokens)
    #    so it cannot eat max_tokens and leave an empty answer.
    #  - If the model still returns reasoning without content (budget cliff),
    #    retry once with thinking off so the client always gets a real answer.
    #  - Captured reasoning is delivered per reasoning_replay (default keep-last
    #    → reasoning_content field, matching the tool-call path).
    if not tool_specs:
        if sampling is None:
            sampling = {}
        request_ckw = dict(sampling.get("chat_template_kwargs") or {})
        effort = sampling.get("reasoning_effort")
        if effort == "none":
            want_thinking = False
        elif effort is not None:
            want_thinking = True
        elif "enable_thinking" in request_ckw:
            want_thinking = bool(request_ckw["enable_thinking"])
        else:
            # No request knob: auto-no-thinking decides. Off → leave the template
            # default alone (thinking stays on for reasoning models); on → force
            # a clean direct answer.
            want_thinking = not auto_no_thinking
            if auto_no_thinking:
                request_ckw["enable_thinking"] = False
        if request_ckw:
            sampling.setdefault("chat_template_kwargs", {}).update(request_ckw)
        if (
            want_thinking
            and effort is None
            and sampling.get("thinking_budget_tokens") is None
            and thinking_budget_tokens
        ):
            sampling["thinking_budget_tokens"] = thinking_budget_tokens

        logger.info(
            "Plain text (no tools) [thinking=%s]%s",
            "on" if want_thinking else "off",
            f" [budget={sampling['thinking_budget_tokens']}]"
            if sampling.get("thinking_budget_tokens") else "",
        )
        t0 = time.monotonic()
        api_format = getattr(client, "api_format", "ollama")
        api_messages = fold_and_serialize(messages, api_format)
        response = await client.send(api_messages, tools=None, sampling=sampling)
        elapsed = time.monotonic() - t0
        text = response.content if isinstance(response, TextResponse) else ""
        reasoning = getattr(client, "last_thinking", "") or ""

        # Reliability fallback: thinking consumed the whole output budget
        # (reasoning present, answer empty). Retry ONCE with thinking off so
        # the agent still gets a usable answer. Reasoning from the failed
        # attempt is logged and dropped from the wire (it would mislabel a
        # different generation).
        if want_thinking and not text and reasoning:
            logger.warning(
                "Plain response empty after %d thinking chars — retrying once with enable_thinking=false",
                len(reasoning),
            )
            retry = dict(sampling)
            retry["chat_template_kwargs"] = dict(retry.get("chat_template_kwargs") or {})
            retry["chat_template_kwargs"]["enable_thinking"] = False
            retry.pop("reasoning_effort", None)
            retry.pop("thinking_budget_tokens", None)
            t0 = time.monotonic()
            response = await client.send(api_messages, tools=None, sampling=retry)
            elapsed = time.monotonic() - t0
            text2 = response.content if isinstance(response, TextResponse) else ""
            if text2:
                text = text2
                reasoning = ""
            logger.info("Text response (retry, %s, %d chars)", _fmt_elapsed(elapsed), len(text2))
        else:
            logger.info("Text response (%s, %d chars)", _fmt_elapsed(elapsed), len(text))
        if is_stream:
            return _text_to_sse_events_relayed(text, model=model_name, reasoning=reasoning, reasoning_replay=reasoning_replay)
        return _text_response_to_openai_relayed(text, model=model_name, reasoning=reasoning, reasoning_replay=reasoning_replay)

    # ── Layer 1: Forge (rescue, validate, retry) ──
    logger.info(_banner("LAYER 1 - Forge"))
    logger.info("Tools: %d, msgs: %d", len(tool_names), len(messages))
    t0 = time.monotonic()

    validator = ResponseValidator(
        tool_names,
        rescue_enabled=rescue_enabled,
        retry_nudge_fn=_terminal_retry_nudge
        if RESPOND_TOOL_NAME in tool_names_lower
        else _text_retry_nudge,
    )
    error_tracker = ErrorTracker(max_retries=max_retries)

    try:
        result = await run_inference(
            messages=messages,
            client=client,
            context_manager=context_manager,
            validator=validator,
            error_tracker=error_tracker,
            tool_specs=tool_specs,
            sampling=sampling,
        )
    except ToolCallError as exc:
        raw = exc.raw_response or ""
        logger.warning("Layer 1 failed after %d retries (%s)", max_retries, _short(raw, 80))
        raw = wrap_bare_acceptance_report(raw)
        if is_stream:
            return text_to_sse_events(raw, model=model_name)
        return text_response_to_openai(raw, model=model_name)

    elapsed_l1 = time.monotonic() - t0

    if result is None:
        logger.info("WARN: Model returned empty (attempts exhausted)")
        if is_stream:
            return text_to_sse_events("", model=model_name)
        return text_response_to_openai("", model=model_name)

    attempts = result.attempts
    response = result.response

    # If the model returned text (not tool calls), pass it through to the agent.
    if isinstance(response, TextResponse):
        text = wrap_bare_acceptance_report(response.content)
        logger.info("Model responded with text (%d chars, %s, %d attempt%s)",
                    len(text), _fmt_elapsed(elapsed_l1),
                    attempts, "s" if attempts != 1 else "")
        if is_stream:
            return text_to_sse_events(text, model=model_name)
        return text_response_to_openai(text, model=model_name)

    tool_calls = response

    # If all calls are respond(), pass them through as tool calls.
    # Forge's eval runner needs to see the terminal tool executed.
    respond_calls = [tc for tc in tool_calls if tc.tool == RESPOND_TOOL_NAME]
    other_calls = [tc for tc in tool_calls if tc.tool != RESPOND_TOOL_NAME]

    if respond_calls and not other_calls:
        attempts_tag = "[%d attempt%s]" % (attempts, "s" if attempts != 1 else "") if attempts > 1 else ""
        # If the agent declared a respond tool in this request, it expects the
        # call back — pass it through (Forge eval runners and custom terminal
        # workflows capture the terminal tool). Converting it to text here makes
        # every terminal-tool workflow look like a prose failure.
        if RESPOND_TOOL_NAME in tool_names_lower:
            logger.info("L1 done %s (respond() passed through — declared in request)", attempts_tag)
            if is_stream:
                return tool_calls_to_sse_events(respond_calls, model=model_name, reasoning_replay=reasoning_replay)
            return tool_calls_to_openai(respond_calls, model=model_name, reasoning_replay=reasoning_replay)
        # Convert respond() to text — most agents (Pi, Cline, etc.)
        # don't have a respond tool. The model is saying "I'm done."
        msg = respond_calls[0].args.get("message", respond_calls[0].args.get("answer", ""))
        logger.info("L1 done %s (%s, respond -> text: %s)",
                    attempts_tag, _fmt_elapsed(elapsed_l1), _short(msg, 60))
        if is_stream:
            return text_to_sse_events(msg, model=model_name)
        return text_response_to_openai(msg, model=model_name)

    if not other_calls:
        logger.info("WARN: No actionable tool calls")
        if is_stream:
            return text_to_sse_events("", model=model_name)
        return text_response_to_openai("", model=model_name)

    attempts_tag = "[%d attempt%s]" % (attempts, "s" if attempts != 1 else "") if attempts > 1 else ""
    logger.info("L1 done %s (%s, %d tool calls: %s)",
                attempts_tag, _fmt_elapsed(elapsed_l1), len(other_calls), _fmt_tools(other_calls))

    # ── Layer 2: Coding guardrails ──
    logger.info(_banner("LAYER 2 - Guardrails"))
    t1 = time.monotonic()

    # Feed conversation context to thoroughness rule
    if guardrails.thoroughness:
        available = {t.get("function", {}).get("name", "") for t in (request_tools or [])}
        available.discard("")
        guardrails.thoroughness.set_context(openai_messages, available)

    guardrail_calls = [_forge_call_to_guardrail_call(tc) for tc in other_calls]
    guardrail_result = guardrails.check(guardrail_calls)

    # Record executed calls (for stateful rules like prerequisites)
    if guardrail_result.allowed:
        guardrails.record(guardrail_result.allowed)

    elapsed_l2 = time.monotonic() - t1

    # If any call was hard-blocked, return block responses
    if guardrail_result.has_blocks:
        logger.info("BLOCKED (%s)", _fmt_elapsed(elapsed_l2))
        block = guardrail_result.blocked[0]
        nudge_text = block.nudge or "Action blocked by guardrails."

        if guardrail_result.has_nudges:
            extra = " ".join(n.nudge for n in guardrail_result.nudges if n.nudge)
            if extra:
                nudge_text = f"{nudge_text} {extra}"

        if is_stream:
            return text_to_sse_events(nudge_text, model=model_name)
        # Return as text so the agent sees the nudge directly.
        # Empty-args tool-call blocks confuse agents into retrying.
        return text_response_to_openai(nudge_text, model=model_name)

    # All clear
    logger.info("PASSED (%s)", _fmt_elapsed(elapsed_l2))

    if is_stream:
        return tool_calls_to_sse_events(other_calls, model=model_name, reasoning_replay=reasoning_replay)
    return tool_calls_to_openai(other_calls, model=model_name, reasoning_replay=reasoning_replay)
