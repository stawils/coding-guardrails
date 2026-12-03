"""SSE keep-alive emission in GuardrailProxyServer._wait_future.

Pi (undici) aborts a streaming response whose body stays idle for
``httpIdleTimeoutMs`` (default 300 s) — the proxy's buffered Layer 1+2 path
would otherwise hand the client a zero-byte body for minutes and die with
``UND_ERR_BODY_TIMEOUT``. ``_wait_future`` must emit an SSE comment chunk on
every idle second while the future is pending, and keep working when the
writer is already closed.
"""

from __future__ import annotations

import asyncio

from coding_guardrails.proxy.server import GuardrailProxyServer, _SSE_KEEPALIVE


class FakeWriter:
    """Minimal stand-in for asyncio.StreamWriter: records writes, flags closing."""

    def __init__(self, start_closed: bool = False) -> None:
        self.writes: list[bytes] = []
        self._closed = start_closed

    def write(self, payload: bytes) -> None:
        self.writes.append(payload)

    def is_closing(self) -> bool:
        return self._closed

    def close(self) -> None:
        self._closed = True

    async def drain(self) -> None:
        return None


def make_server() -> GuardrailProxyServer:
    """A server instance without any client/context/guardrail wiring."""
    return object.__new__(GuardrailProxyServer)


def _count_keepalives(w: FakeWriter) -> int:
    return sum(1 for chunk in w.writes if _SSE_KEEPALIVE in chunk)


async def test_wait_future_emits_keepalive_while_streaming() -> None:
    srv = make_server()
    w = FakeWriter()
    loop = asyncio.get_running_loop()
    fut = loop.create_future()

    async def complete_later() -> None:
        await asyncio.sleep(0.35)
        fut.set_result("done")

    task = loop.create_task(complete_later())
    ok = await srv._wait_future(fut, w, heartbeat=True, tick=0.05)
    await task

    assert ok is True
    assert _count_keepalives(w) >= 1, f"expected keep-alive chunks, got {w.writes!r}"
    # every keep-alive is a well-formed HTTP chunk: hex len \r\n payload \r\n
    for chunk in w.writes:
        if _SSE_KEEPALIVE not in chunk:
            continue
        head, _, rest = chunk.partition(b"\r\n")
        # hex length prefix, per the chunked-encoding spec
        assert head == format(len(_SSE_KEEPALIVE), "x").encode("ascii"), f"bad chunk length {head!r}"
        assert rest.endswith(b"\r\n")


async def test_wait_future_no_keepalive_when_not_streaming() -> None:
    srv = make_server()
    w = FakeWriter()
    loop = asyncio.get_running_loop()
    fut = loop.create_future()

    async def complete_later() -> None:
        await asyncio.sleep(0.2)
        fut.set_result("done")

    task = loop.create_task(complete_later())
    ok = await srv._wait_future(fut, w, heartbeat=False, tick=0.05)
    await task

    assert ok is True
    assert _count_keepalives(w) == 0, "no keep-alive expected for non-stream"


async def test_wait_future_returns_false_when_writer_closes_first() -> None:
    srv = make_server()
    w = FakeWriter(start_closed=True)  # client disconnected before the future settles
    loop = asyncio.get_running_loop()
    fut = loop.create_future()

    ok = await srv._wait_future(fut, w, heartbeat=True)

    assert ok is False
    assert fut.cancelled() is False  # we must NOT cancel the caller's future
    assert _count_keepalives(w) == 0  # no writes to a dead writer


async def test_write_chunk_frames_http_chunk() -> None:
    srv = make_server()
    w = FakeWriter()
    payload = b"data: [DONE]\n\n"
    await srv._write_chunk(w, payload)
    assert w.writes == [f"{len(payload):x}\r\n".encode() + payload + b"\r\n"]


async def test_sse_keepalive_is_a_comment() -> None:
    """The keep-alive must be an SSE comment: ':' first byte, blank-line terminated."""
    assert _SSE_KEEPALIVE.startswith(b":")
    assert _SSE_KEEPALIVE.endswith(b"\n\n")
    line = _SSE_KEEPALIVE.split(b"\n")[0]
    assert not line.startswith(b"data:")
    assert not line.startswith(b"event:")
    assert b"{" not in line
