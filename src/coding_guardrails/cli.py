"""CLI entry point for coding-guardrails."""

from __future__ import annotations

import asyncio
import logging
import sys

import click

from coding_guardrails.middleware import CodingGuardrails


@click.group()
@click.version_option(package_name="coding-guardrails")
def main() -> None:
    """coding-guardrails — Safe, reliable local coding agent backend.

    Layer 1: Forge (rescue parsing, retries, validation).
    Layer 2: Coding guardrails (read-before-edit, path safety, etc.).
    """


@main.command()
@click.option("--backend-url", required=True, help="URL of the llama-server backend (e.g. http://localhost:8080)")
@click.option("--model", "models", required=True, multiple=True,
              help="Model profile(s) this proxy serves. Repeat for a single-port multi-model proxy (unload-before-load swap), e.g. --model Qwen3.8-27B-UD-Q3_K_XL --model MiniCPM5-2B-Q4_K_M.")
@click.option("--port", default=8081, type=int, help="Proxy listen port (default: 8081)")
@click.option("--allow-any-model", is_flag=True,
              help="Accept any request `model` instead of 400ing on unknown ids. The proxy validates the model field and resolves provider-prefixed forms (coding-guardrails/<id>, or the doubled coding-guardrails/coding-guardrails/<id> pi's subagent emits) to the served id. With this flag an unrecognised name is forwarded as-is, which is right only for clients that label requests with a job name (the 2026-11-22 Inkling eval did exactly that). Default off: a typo'd id must fail loudly, not be answered by whatever the backend happens to hold.")
@click.option("--host", default="127.0.0.1", help="Proxy listen host")
@click.option("--config", "config_path", help="Path to guardrail-config.yaml")
@click.option("--max-retries", default=3, type=int, help="Max Forge retries per request (default: 3)")
@click.option("--no-rescue", is_flag=True, help="Disable Forge rescue parsing")
@click.option("--no-guardrails", is_flag=True, help="Disable Layer 2 guardrails (Forge only)")
@click.option("--serialize", is_flag=True, help="Serialize requests (single-GPU)")
@click.option("--timeout", default=600, type=float, help="Backend request timeout in seconds (default: 600)")
@click.option("--verbose", "-v", is_flag=True, help="Verbose logging")
@click.option("--log-file", default=None, help="Also log to this file (for eval)")
@click.option("--manage-backend", is_flag=True,
              help="Manage the llama-server backend lifecycle: lazy load + idle-unload, with a VRAM-gate + queue. The proxy stays always-on; the GPU model loads on demand and frees VRAM when idle (shares the GPU with ComfyUI/Ollama).")
@click.option("--idle-timeout", default=90.0, type=float,
              help="Seconds idle before the managed backend unloads (frees VRAM). Default 90.")
@click.option("--queue-timeout", default=120.0, type=float,
              help="Seconds to wait for free VRAM before giving up (→ 503 → fleet L2 fallback). Default 120.")
@click.option("--vram-margin", default=2.0, type=float,
              help="Safety margin (GB) of free VRAM required above the model's footprint before loading. Lower for tight GPUs with a known baseline; the model must still fit. Default 2.")
@click.option("--auto-no-thinking/--no-auto-no-thinking", default=False,
              help="Auto-disable thinking (enable_thinking=false) for no-tool/generation requests — clean direct output instead of reasoning eating the token budget. A request that explicitly opts in overrides this: chat_template_kwargs.enable_thinking=true or a reasoning_effort level. Default OFF: the shipped default model (Qwen4-35B-A3B with DFlash2 since 2026-12-17; Qwen4-35B-A3B MTP and Qwen3.8-27B-pi-adapted before it) reasons by design, and the proxy no longer silently strips thinking from generation calls. Turn it back on for token-bound generation workloads.")
@click.option("--vision-captioning/--no-vision-captioning", default=True,
              help="Caption inbound images via the (multimodal) backend and substitute text blocks — the guardrails pipeline is text-only. Requires the backend to run with an mmproj. Default on.")
@click.option("--convergence-nudge-after", default=0, type=int,
              help="Inject a conditional finalize-now reminder into the enforcement once the conversation exceeds this many assistant tool-call turns. 0 disables (default). Experimental — measured NOT to fix open-ended task drift (2026-08-31); bounded task templates do. Default 0.")
@click.option("--reasoning-replay", default="keep-last", type=click.Choice(["full", "keep-last", "none"]),
              help="How much captured model thinking to deliver to the agent in responses: 'full' (thinking as message content), 'keep-last' (thinking in the reasoning_content field, forge's recommended channel), or 'none' (drop — observability only). Applies to both tool-call and plain-text responses. Default keep-last.")
@click.option("--thinking-budget-tokens", default=4096, type=int,
              help="Token cap on the reasoning block for plain (no-tool) requests when thinking is enabled and the request did not set its own reasoning_effort/thinking_budget_tokens. Bounding prevents thinking from eating max_tokens and returning an empty answer (the empty-content cliff); 0 disables the cap. The empty-after-thinking case still retries once with thinking off. Default 4096.")
@click.option("--context-budget", default=12000, type=int,
              help="Layer-1 compaction budget in tokens (TieredCompact fires at ~75% of it). Measured 2026-08-31: Qwen3.8-27B tool-calling is 100%% reliable at <=~19K real tokens through the proxy and collapses to prose at ~20-27K — the 128K profile budget never compacted before the cliff. Default 12000 (TieredCompact -> ~11K prompts, the measured solid zone; 13-19K compacted prompts ran ~2/3 flaky regardless of temperature, 2026-08-31). Raise only for text-heavy single-shot work.")
def serve(
    backend_url: str,
    models: tuple[str, ...],
    port: int,
    allow_any_model: bool,
    host: str,
    config_path: str | None,
    max_retries: int,
    no_rescue: bool,
    no_guardrails: bool,
    serialize: bool,
    timeout: float,
    verbose: bool,
    log_file: str | None,
    manage_backend: bool,
    idle_timeout: float,
    queue_timeout: float,
    vram_margin: float,
    auto_no_thinking: bool,
    vision_captioning: bool,
    convergence_nudge_after: int,
    reasoning_replay: str,
    thinking_budget_tokens: int,
    context_budget: int,
) -> None:
    """Start the coding-guardrails proxy server."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
            datefmt="%H:%M:%S",
        ))
        logging.getLogger().addHandler(file_handler)
    # Silence httpx/httpcore noise
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    click.echo(f"Starting coding-guardrails proxy on {host}:{port}")
    click.echo(f"  Backend:    {backend_url}")
    click.echo(f"  Model:      {', '.join(models)}(" + ("multi-model, unload-before-load swap" if len(models) > 1 else "single") + ")")
    click.echo(f"  Config:     {config_path or '(defaults)'}")
    click.echo(f"  Guardrails: {'disabled' if no_guardrails else 'enabled'}")

    try:
        asyncio.run(_run_proxy(
            backend_url=backend_url,
            models=models,
            port=port,
            allow_any_model=allow_any_model,
            host=host,
            config_path=config_path,
            max_retries=max_retries,
            rescue_enabled=not no_rescue,
            guardrails_enabled=not no_guardrails,
            serialize=serialize,
            timeout=timeout,
            manage_backend=manage_backend,
            idle_timeout=idle_timeout,
            queue_timeout=queue_timeout,
            vram_margin=vram_margin,
            auto_no_thinking=auto_no_thinking,
            vision_captioning=vision_captioning,
            convergence_nudge_after=convergence_nudge_after,
            reasoning_replay=reasoning_replay,
            thinking_budget_tokens=thinking_budget_tokens,
            context_budget=context_budget,
        ))
    except KeyboardInterrupt:
        click.echo("\nStopped.")


async def _run_proxy(
    backend_url: str,
    models: tuple[str, ...],
    port: int,
    host: str,
    config_path: str | None,
    max_retries: int,
    rescue_enabled: bool,
    guardrails_enabled: bool,
    serialize: bool,
    timeout: float = 600.0,
    manage_backend: bool = False,
    idle_timeout: float = 90.0,
    queue_timeout: float = 120.0,
    vram_margin: float = 2.0,
    auto_no_thinking: bool = False,
    vision_captioning: bool = True,
    convergence_nudge_after: int = 0,
    reasoning_replay: str = "keep-last",
    thinking_budget_tokens: int = 4096,
    context_budget: int = 12000,
    allow_any_model: bool = False,
) -> None:
    """Async proxy startup and run loop."""
    from coding_guardrails.proxy.client import SafeLlamafileClient
    from forge.context.manager import ContextManager
    from forge.context.strategies import TieredCompact
    from coding_guardrails.proxy.server import GuardrailProxyServer
    from coding_guardrails.config import load_guardrail_config

    # ── Forge Layer 1 setup ──
    base = backend_url.rstrip("/")
    if not base.endswith("/v1"):
        base = base + "/v1"

    client = SafeLlamafileClient(
        gguf_path=models[0],
        base_url=base,
        mode="native",
        timeout=timeout,
        # Output cap for the backend. Must be large enough for the model to
        # emit a complete tool call (e.g. a full file in a `write` args JSON-
        # wrapped) WITHOUT mid-stream truncation. 8192 was too small for
        # verbose models (Gemma 4 26B) writing multi-KB files: the truncated
        # JSON args failed validation, the agent retried, and the same cap
        # truncated it again — an infinite loop. 16384 fits typical file
        # writes + JSON overhead and matches pi's maxTokens for these models.
        # pi can still override per-request; this is only the default.
        default_max_tokens=16384,
    )

    # Context budget: in managed mode the backend isn't up yet (lazy), so use the
    # smallest model profile budget across all served models (capped by
    # --context-budget) so every served model stays under its measured tool-call
    # cliff; otherwise auto-detect from the backend, then cap the same way.
    if manage_backend:
        from coding_guardrails.models.profiles import get_profile
        budgets = []
        for mid in models:
            prof = get_profile(mid)
            raw_budget = prof.context_tokens if prof else 8192
            profile_cap = prof.context_budget if prof else None
            budgets.append(min(raw_budget, profile_cap or context_budget))
        budget = min(budgets)
        logging.info(
            "Context budget: %d tokens (min across %s; flag %d; backend lazy)",
            budget, list(models), context_budget,
        )
    else:
        ctx_len = await client.get_context_length()
        raw_budget = ctx_len if ctx_len is not None else 8192
        budget = min(raw_budget, context_budget)
        logging.info("Context budget: %d tokens (detected %d capped by --context-budget %d)",
                     budget, raw_budget, context_budget)

    context_manager = ContextManager(
        strategy=TieredCompact(),
        budget_tokens=budget,
    )

    # ── Layer 2 guardrails setup ──
    if guardrails_enabled:
        guardrail_config = load_guardrail_config(config_path)
        guardrails = CodingGuardrails.from_config(guardrail_config)
        click.echo(f"  Rules:      {', '.join(r.name for r in guardrails._active_rules())}")
    else:
        guardrails = CodingGuardrails()  # No rules

    # ── Managed backend (lazy load + idle-unload, VRAM-gate + queue) ──
    backend_manager = None
    if manage_backend:
        from coding_guardrails.server.manager import BackendManager, BackendConfig, MultiBackendManager
        if len(models) == 1:
            backend_manager = BackendManager(BackendConfig(
                profile=models[0], idle_timeout=idle_timeout, queue_timeout=queue_timeout,
                vram_margin_gb=vram_margin,
            ))
            click.echo(f"  Managed backend: lazy load + idle-unload ({idle_timeout:.0f}s), "
                       f"VRAM-queue ({queue_timeout:.0f}s → 503 → fleet L2)")
        else:
            configs = {
                mid: BackendConfig(
                    profile=mid, idle_timeout=idle_timeout, queue_timeout=queue_timeout,
                    vram_margin_gb=vram_margin,
                )
                for mid in models
            }
            backend_manager = MultiBackendManager(configs)
            click.echo(f"  Managed backends: {', '.join(models)}")
            click.echo(f"    one port, {len(models)} models — lazy load + idle-unload, "
                       f"unload-before-load swap, VRAM-queue ({queue_timeout:.0f}s → fleet L2)")

    # ── Start server ──
    server = GuardrailProxyServer(
        client=client,
        context_manager=context_manager,
        guardrails=guardrails,
        host=host,
        port=port,
        serialize_requests=serialize,
        max_retries=max_retries,
        rescue_enabled=rescue_enabled,
        model_name=models[0],
        strict_model=not allow_any_model,
        backend_manager=backend_manager,
        auto_no_thinking=auto_no_thinking,
        vision_captioning=vision_captioning,
        convergence_nudge_after=convergence_nudge_after,
        reasoning_replay=reasoning_replay,
        thinking_budget_tokens=thinking_budget_tokens,
    )
    await server.start()
    click.echo(f"\n  Proxy ready at http://{host}:{port}")
    click.echo(f"  Point your agent at http://{host}:{port}/v1/chat/completions")

    # Block until interrupted
    try:
        while True:
            await asyncio.sleep(0.5)
    except asyncio.CancelledError:
        pass
    finally:
        await server.stop()


@main.command()
@click.option("--backend-url", required=True, help="URL to probe")
def probe(backend_url: str) -> None:
    """Probe model + backend compatibility."""
    import json

    click.echo(f"Probing {backend_url}...")

    try:
        import urllib.request
        base = backend_url.rstrip("/")
        if not base.endswith("/v1"):
            base = base + "/v1"

        # Check /v1/models
        resp = urllib.request.urlopen(f"{base}/models", timeout=10)
        data = json.loads(resp.read())
        models = data.get("data", [])
        if models:
            click.echo(f"  Models: {', '.join(m.get('id', '?') for m in models)}")
        else:
            click.echo("  Models: (none listed)")

        # Check /health if available
        try:
            resp = urllib.request.urlopen(f"{base.replace('/v1', '')}/health", timeout=5)
            click.echo(f"  Health: {resp.status} OK")
        except Exception:
            click.echo("  Health: (no /health endpoint)")

        # Check props
        try:
            resp = urllib.request.urlopen(f"{base.replace('/v1', '')}/props", timeout=5)
            props = json.loads(resp.read())
            ctx = props.get("default_generation_settings", {}).get("n_ctx", "?")
            click.echo(f"  Context: {ctx}")
        except Exception:
            click.echo("  Context: (couldn't detect)")

        click.echo("\n  Backend reachable")

    except Exception as exc:
        click.echo(f"  Error: {exc}", err=True)
        sys.exit(1)


@main.command("models")
def list_models() -> None:
    """Show supported model profiles."""
    from coding_guardrails.models.profiles import list_profiles

    profiles = list_profiles()
    click.echo("Supported models:\n")
    for p in profiles:
        arch = p.architecture.upper()
        swe = f"{p.swe_bench_verified}% SWE-bench" if p.swe_bench_verified else ""
        click.echo(f"  {p.name:<40s} ~{p.file_size_gb:.0f}GB  {swe}  ({arch})")

    click.echo("\nBoot command (primary):")
    primary = profiles[0] if profiles else None
    if primary:
        # Reconstruct flags with paired args
        boot_parts = []
        i = 0
        while i < len(primary.boot_flags):
            f = primary.boot_flags[i]
            if (f.startswith("--") or f.startswith("-")) and i + 1 < len(primary.boot_flags) and not primary.boot_flags[i + 1].startswith("-"):
                boot_parts.append(f"{f} {primary.boot_flags[i + 1]}")
                i += 2
            else:
                boot_parts.append(f)
                i += 1
        click.echo("  llama-server -m <model>.gguf \\")
        for part in boot_parts:
            click.echo(f"    {part} \\")


# ── Fleet bundle: cg up / down / status (node 1.5) ──────────────────────────

@main.command("up")
@click.option("-m", "--model", "models", multiple=True,
              help="Model profile(s) to serve on demand. Repeat for a multi-model proxy, e.g. -m Qwen4-35B-A3B-UD-IQ3_XXS-dflash2 -m MiniCPM5-2B-Q4_K_M (defaults to Qwen4-35B-A3B-UD-IQ3_XXS-dflash2 when omitted).")
@click.option("--vram-margin", default=2.0, type=float, show_default=True,
              help="Free-VRAM margin (GB) above the model footprint required to load.")
@click.option("--port", default=8081, type=int, show_default=True, help="Proxy port.")
@click.option("--backend-port", default=8080, type=int, show_default=True, help="Backend llama-server port.")
@click.option("--idle-timeout", default=90.0, type=float, show_default=True)
@click.option("--queue-timeout", default=120.0, type=float, show_default=True)
def _up(models, vram_margin, port, backend_port, idle_timeout, queue_timeout):
    """Start the managed proxy (always-on, lazy GPU backend) — one-command fleet up."""
    import subprocess
    import sys
    import time

    from coding_guardrails.server.paths import proxy_pid_file, proxy_log_file, run_dir
    from coding_guardrails.server.proxy_process import pid_is_proxy, proxy_processes

    if not models:
        models = ("Qwen4-35B-A3B-UD-IQ3_XXS-dflash2",)

    # Only trust a pid file whose pid is verifiably a cg proxy. A stale file
    # with a recycled pid must not make `cg up` refuse to start forever.
    pf = proxy_pid_file()
    if pf.exists():
        try:
            pid = int(pf.read_text().strip())
        except (ValueError, OSError):
            pid = None
        if pid is not None and pid_is_proxy(pid):
            click.secho(f"proxy already running (pid {pid}). Run: cg down", fg="yellow", err=True)
            sys.exit(1)
        if pid is not None:
            click.secho(
                f"stale proxy pid file (pid {pid} is not a cg proxy); ignoring",
                fg="yellow", err=True,
            )

    # A proxy running without a usable pid file (orphan) still holds the port.
    # Starting another one would die on bind and send systemd into a restart
    # loop, so refuse and tell the operator to run `cg down`.
    running = [p for p, _ in proxy_processes()]
    if running:
        click.secho(
            f"proxy process(es) already running without a usable pid file: {running}. "
            f"Run: cg down",
            fg="yellow", err=True,
        )
        sys.exit(1)

    run_dir().mkdir(parents=True, exist_ok=True)
    argv = [
        sys.executable, "-m", "coding_guardrails", "serve",
        "--manage-backend",
        "--vram-margin", str(vram_margin),
        "--port", str(port),
        "--backend-url", f"http://localhost:{backend_port}",
        "--idle-timeout", str(idle_timeout),
        "--queue-timeout", str(queue_timeout),
        "--serialize",
    ]
    for mid in models:
        argv += ["--model", mid]
    log = proxy_log_file().open("a", buffering=1)
    log.write(f"\n=== cg up {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
    proc = subprocess.Popen(
        argv, stdout=log, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True,
    )
    pf.write_text(f"{proc.pid}\n")
    click.secho(f"Managed proxy up (pid {proc.pid}) → http://127.0.0.1:{port}/v1", fg="green")
    click.echo(f"  models={', '.join(models)} | idle-unload {idle_timeout:.0f}s | queue-timeout {queue_timeout:.0f}s | log={proxy_log_file()}")


@main.command("down")
def _down() -> None:
    """Stop the managed proxy + unload the GPU backend (clean: VRAM freed, no orphans)."""
    from coding_guardrails.server import launcher
    from coding_guardrails.server.manager_vram import free_vram_gb, llama_processes
    from coding_guardrails.server.paths import proxy_pid_file
    from coding_guardrails.server.proxy_process import (
        pid_is_proxy,
        proxy_processes,
        terminate,
    )

    pf = proxy_pid_file()
    pid = None
    if pf.exists():
        try:
            pid = int(pf.read_text().strip())
        except (ValueError, OSError):
            pid = None

    # Collect targets: the pid-file pid (only if it verifiably IS a proxy) plus
    # any proxy found by scanning. Relying on the pid file alone is what left a
    # 15-day orphan holding :8081 and sent systemd into a restart loop.
    targets: list[int] = []
    if pid is not None and pid_is_proxy(pid):
        targets.append(pid)
    elif pid is not None:
        click.secho(
            f"ignoring pid file: pid {pid} is not a cg proxy", fg="yellow", err=True
        )
    for other_pid, _ in proxy_processes():
        if other_pid not in targets:
            targets.append(other_pid)

    stopped_proxy = False
    for target in targets:
        if terminate(target):
            stopped_proxy = True
            click.echo(f"proxy (pid {target}) stopped")
        else:
            click.secho(f"failed to stop proxy (pid {target})", fg="yellow", err=True)

    if pf.exists():
        try:
            pf.unlink()
        except OSError:
            pass

    # Belt-and-suspenders: ensure the backend llama-server is gone (the proxy may
    # not run its finally/unload on SIGTERM).
    if launcher.is_running():
        launcher.stop()
        click.echo("backend llama-server stopped")

    orphans = llama_processes()
    click.echo(f"VRAM free: {free_vram_gb():.1f} GB | orphan llama-server: {len(orphans)}")
    if orphans:
        click.secho(f"  ⚠ orphans remain: {[p for p, _ in orphans]}", fg="yellow", err=True)
    elif stopped_proxy or launcher.is_running():
        click.secho("down (clean).", fg="green")
    else:
        click.secho("not running.", fg="yellow")


@main.command("status")
def _status() -> None:
    """Show managed-proxy + backend + GPU state."""
    import os
    import urllib.request

    from coding_guardrails.server import launcher
    from coding_guardrails.server.manager_vram import free_vram_gb, llama_processes
    from coding_guardrails.server.paths import proxy_pid_file
    from coding_guardrails.server.proxy_process import proxy_processes

    pf = proxy_pid_file()
    proxy_up = False
    if pf.exists():
        try:
            pid = int(pf.read_text().strip())
            try:
                os.kill(pid, 0)
                proxy_up = True
            except ProcessLookupError:
                pid = None
            click.echo(f"Proxy:   {'up' if proxy_up else 'down'}" + (f" (pid {pid})" if pid else ""))
        except (ValueError, OSError):
            click.echo("Proxy:   ? (bad pid file)")
    else:
        click.echo("Proxy:   down (no pid file — run: cg up)")

    # A proxy can be running without a usable pid file. Surface it so the
    # operator can `cg down` instead of letting systemd restart-loop.
    orphans = [p for p, _ in proxy_processes()]
    if orphans and not proxy_up:
        click.secho(
            f"  ⚠ orphan proxy process(es) without pid file: {orphans} (run: cg down)",
            fg="yellow", err=True,
        )

    try:
        urllib.request.urlopen("http://127.0.0.1:8081/health", timeout=3)
        click.echo("  /health: ok")
    except Exception:
        if proxy_up:
            click.echo("  /health: (no response)")

    click.echo(f"Backend: {'loaded (llama-server running)' if launcher.is_running() else 'unloaded (lazy)'}")
    procs = llama_processes()
    click.echo(f"GPU:     {free_vram_gb():.1f} GB free | llama-server procs: {len(procs)}")
    if procs:
        click.echo(f"  pids: {[p for p, _ in procs]}")


# Import and register the eval command
from coding_guardrails.eval import eval_cmd  # noqa: E402 — deferred: heavy import
main.add_command(eval_cmd, "eval")

# Register the server command group (cg-owned llama.cpp lifecycle)
from coding_guardrails.server.cli import server_cmd  # noqa: E402 — deferred: heavy import
main.add_command(server_cmd)


if __name__ == "__main__":
    main()
