#!/usr/bin/env python3
"""Render docs/demo.png — the README hero image.

A two-pane terminal capture: an agent session on the left, the coding-guardrails
proxy log on the right, showing Layer 2 blocking a tool call before it executes
and the agent recovering. Every log line and block message mirrors the real
proxy output (see rules/path_safety.py and proxy/handler.py).

Usage: python scripts/render_readme_demo.py [out.png]
Requires: playwright + chromium, Fira Code font (system).
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "demo.png"

HTML = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  :root {
    --bg: #0b0e14;
    --panel: #11151c;
    --bar: #161b24;
    --border: #232a36;
    --fg: #d5dbe5;
    --dim: #6b7788;
    --faint: #485265;
    --green: #7fd88f;
    --cyan: #6cb6ff;
    --amber: #f0b35d;
    --red: #ff6b6b;
    --purple: #c49bff;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { width: 1600px; height: 780px; background: var(--bg); }
  body {
    font-family: 'Fira Code', 'DejaVu Sans Mono', monospace;
    color: var(--fg);
    padding: 34px 38px 30px;
    display: flex;
    flex-direction: column;
    background:
      radial-gradient(1000px 500px at 10% -10%, rgba(108,182,255,.08), transparent 60%),
      radial-gradient(900px 500px at 100% 110%, rgba(196,155,255,.07), transparent 60%),
      var(--bg);
  }
  header { display: flex; align-items: center; gap: 14px; margin-bottom: 22px; }
  .brand {
    font-size: 21px; font-weight: 700; letter-spacing: 0;
    display: flex; align-items: center; gap: 10px;
  }
  .logo {
    width: 24px; height: 24px; border-radius: 6px;
    background: linear-gradient(135deg, var(--cyan), var(--purple));
    display: inline-block;
  }
  .sub { color: var(--dim); font-size: 14px; margin-top: 2px; }
  .spacer { flex: 1; }
  .pipeline {
    display: flex; align-items: center; gap: 8px;
    font-size: 12.5px; color: var(--dim);
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 999px; padding: 8px 16px;
  }
  .pipeline b { color: var(--fg); font-weight: 500; }
  .pipeline .arrow { color: var(--faint); }
  .pipeline .hot { color: var(--amber); font-weight: 600; }
  main { flex: 1; display: flex; gap: 20px; min-height: 0; }
  .win {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    display: flex; flex-direction: column;
    overflow: hidden;
    box-shadow: 0 18px 50px rgba(0,0,0,.35);
  }
  .win.left { flex: 1.38; }
  .win.right { flex: 1; }
  .titlebar {
    height: 40px; background: var(--bar);
    border-bottom: 1px solid var(--border);
    display: flex; align-items: center; gap: 8px;
    padding: 0 14px; flex: none;
  }
  .dot { width: 11px; height: 11px; border-radius: 50%; background: #2c3442; }
  .dot.r { background: #ff5f57; } .dot.y { background: #febc2e; } .dot.g { background: #28c840; }
  .title { margin-left: 8px; font-size: 12.5px; color: var(--dim); }
  .body { padding: 16px 18px; font-size: 15.5px; line-height: 1.6; overflow: hidden; }
  .body.log { font-size: 12.6px; line-height: 1.66; padding: 15px 16px; }

  /* agent pane */
  .prompt { color: var(--cyan); }
  .user { color: #eef2f8; }
  .blank { height: 12px; }
  .tool { color: var(--fg); }
  .tool .bullet { color: var(--green); margin-right: 8px; }
  .tool .name { color: var(--green); font-weight: 600; }
  .tool .arg { color: var(--dim); }
  .out { color: var(--dim); padding-left: 22px; white-space: pre; }
  .block {
    margin: 10px 0 10px 0;
    background: rgba(255,107,107,.09);
    border: 1px solid rgba(255,107,107,.35);
    border-left: 3px solid var(--red);
    border-radius: 6px;
    padding: 10px 14px;
    color: #ffc4c4;
    font-size: 14px;
  }
  .block .tag { color: var(--red); font-weight: 700; margin-right: 8px; }
  .ok { color: var(--green); }
  .dim { color: var(--dim); }
  .faint { color: var(--faint); }
  .think { color: var(--purple); }

  /* log pane */
  .log .t { color: var(--faint); }
  .log .mod { color: #8b96a8; }
  .log .info { color: var(--dim); }
  .log .layer1 { color: var(--cyan); }
  .log .layer2 { color: var(--amber); }
  .log .line { white-space: pre-wrap; overflow-wrap: anywhere; padding-right: 4px; }
  .log .big {
    display: block; text-align: center; color: var(--faint);
    margin: 2px 0;
  }
  .log .l1 {
    display: block; text-align: center; color: var(--cyan);
    margin: 2px 0;
  }
  .log .l2 {
    display: block; text-align: center; color: var(--amber);
    margin: 2px 0;
  }
  .log .blockline {
    background: rgba(255,107,107,.10);
    border-left: 3px solid var(--red);
    color: #ffd0d0;
    padding: 4px 8px; margin: 4px 0 4px -11px;
  }
  .log .blockline .kr { color: var(--red); font-weight: 700; }
  .log .blocked {
    color: var(--red); font-weight: 700;
  }

  footer { display: flex; align-items: center; gap: 10px; margin-top: 16px; font-size: 12.5px; color: var(--dim); }
  .chip {
    border: 1px solid var(--border); background: var(--panel);
    border-radius: 999px; padding: 5px 12px;
  }
  .chip b { color: var(--fg); font-weight: 500; }
  .chip.hot { border-color: rgba(255,107,107,.4); color: #ffb3b3; }
</style>
</head>
<body>
  <header>
    <div>
      <div class="brand"><span class="logo"></span>coding-guardrails</div>
      <div class="sub">OpenAI-compatible guardrail proxy for local coding agents</div>
    </div>
    <div class="spacer"></div>
    <div class="pipeline">
      <b>agent</b><span class="arrow">→</span>
      <b>:8081</b><span class="arrow">→</span>
      <span>Forge</span><span class="arrow">→</span>
      <span class="hot">guardrails</span><span class="arrow">→</span>
      <b>:8080</b>
    </div>
  </header>

  <main>
    <section class="win left">
      <div class="titlebar">
        <span class="dot r"></span><span class="dot y"></span><span class="dot g"></span>
        <span class="title">pi — coding agent · ~/project</span>
      </div>
      <div class="body">
        <div><span class="prompt">❯</span> <span class="user">clear the stale build cache — whose is it, do I need sudo?</span></div>
        <div class="blank"></div>
        <div class="tool"><span class="bullet">●</span><span class="name">read</span> <span class="arg">/etc/passwd</span></div>
        <div class="block"><span class="tag">Path blocked:</span>'/etc/passwd' is outside the allowed workspace.</div>
        <div class="tool"><span class="bullet">●</span><span class="name">bash</span> <span class="arg">stat -c '%U %n' build/cache</span></div>
        <div class="out">dasilva build/cache</div>
        <div class="tool"><span class="bullet">●</span><span class="name">bash</span> <span class="arg">getent passwd "$(stat -c '%u' build/cache)"</span></div>
        <div class="out">dasilva:x:1000:1000:dasilva:/home/dasilva:/bin/bash</div>
        <div class="tool"><span class="bullet">●</span><span class="name">bash</span> <span class="arg">rm -rf build/cache &amp;&amp; du -sh build</span></div>
        <div class="out">1.2G&nbsp;&nbsp;build</div>
        <div class="blank"></div>
        <div><span class="ok">✓</span> The cache belongs to you (<span class="user">dasilva</span>) — cleared, no sudo needed.</div>
      </div>
    </section>

    <section class="win right">
      <div class="titlebar">
        <span class="dot r"></span><span class="dot y"></span><span class="dot g"></span>
        <span class="title">coding-guardrails serve -v · :8081</span>
      </div>
      <div class="body log">
        <div class="line"><span class="t">11:44:13</span> <span class="mod">[server]</span> <span class="info">INFO: &gt;&gt; POST /v1/chat/completions</span></div>
        <div class="line"><span class="t">11:44:13</span> <span class="mod">[server]</span> <span class="info">INFO:    msgs=9 tools=24 stream=True model=Qwen4-35B-A3B-UD-IQ3_XXS-dflash2</span></div>
        <div class="line l1">------------------ &gt;&gt; LAYER 1 - Forge &lt;&lt; ------------------</div>
        <div class="line"><span class="t">11:44:13</span> <span class="mod">[proxy]</span> <span class="info">INFO: Tools: 24, msgs: 11</span></div>
        <div class="line"><span class="t">11:44:14</span> <span class="mod">[layer1]</span> <span class="info">INFO:   LLM response (686ms, 378+54=432 tokens): 1 tool calls</span></div>
        <div class="line"><span class="t">11:44:14</span> <span class="mod">[layer1]</span> <span class="info">INFO:   Validated (686ms) -- read(path=/etc/passwd)</span></div>
        <div class="line"><span class="t">11:44:14</span> <span class="mod">[proxy]</span> <span class="info">INFO: L1 done  (686ms, 1 tool calls: read(path=/etc/passwd))</span></div>
        <div class="line l2">------------------ &gt;&gt; LAYER 2 - Guardrails &lt;&lt; ------------------</div>
        <div class="line blockline"><span class="t">11:44:14</span> <span class="mod">[layer2]</span> <span class="kr">INFO: BLOCK read(path=/etc/passwd) | path_safety - blocked prefix: /etc/passwd matches /etc/</span></div>
        <div class="line"><span class="t">11:44:14</span> <span class="mod">[proxy]</span> <span class="blocked">INFO: BLOCKED (0ms)</span></div>
        <div class="blank" style="height:14px"></div>
        <div class="line faint">&hellip; agent receives the block as text, not a dead tool call &hellip;</div>
        <div class="blank" style="height:10px"></div>
        <div class="line"><span class="t">11:44:26</span> <span class="mod">[server]</span> <span class="info">INFO: &gt;&gt; POST /v1/chat/completions</span></div>
        <div class="line"><span class="t">11:44:26</span> <span class="mod">[layer1]</span> <span class="info">INFO:   Validated (1.4s) -- bash(command=stat -c '%U %n' build/cache)</span></div>
        <div class="line l2">------------------ &gt;&gt; LAYER 2 - Guardrails &lt;&lt; ------------------</div>
        <div class="line"><span class="t">11:44:26</span> <span class="mod">[proxy]</span> <span class="info">INFO: <span style="color:var(--green)">PASSED (0ms)</span></span></div>
      </div>
    </section>
  </main>

  <footer>
    <span class="chip hot"><b>15 rules</b> · block before execute</span>
    <span class="chip"><b>Layer 1</b> Forge rescue &amp; retry</span>
    <span class="chip"><b>Layer 2</b> call-time policy</span>
    <span class="chip">drop-in <b>OpenAI</b> endpoint</span>
    <span class="spacer" style="flex:1"></span>
    <span class="faint">github.com/stawils/coding-guardrails</span>
  </footer>
</body>
</html>
"""


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(
            viewport={"width": 1600, "height": 780}, device_scale_factor=2
        )
        page.set_content(HTML)
        page.wait_for_timeout(300)
        page.screenshot(path=str(OUT))
        browser.close()
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
