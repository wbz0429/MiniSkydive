#!/usr/bin/env python3
"""Immutable Black-Box Skydive-Arena Evaluation Harness (Playwright + Web Audio PCM Tap).

FAIRNESS & BLACK-BOX INVARIANTS (DO NOT MODIFY DURING AUTORESEARCH):
1. Serves `skydive-arena/` untouched over loopback HTTP.
2. Uses official Skydive-Arena UI setup (`role=agent`, `seedMode=official`, official standardized prompt).
3. Feeds MiniSkydive ONLY raw rendered viewport JPEG pixels + raw rendered Web Audio 16 kHz PCM16 chunks.
4. Executes ONLY Playwright mouse/keyboard events mapped from MiniSkydive's ActionCommand output.
5. NEVER inspects stage DOM/JS state to assist the agent; extracts ONLY the official JSON scorecard
   after the official Results screen appears (`#download` / `#rDownload`).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import csv
import http.server
import io
import json
import os
import re
import socketserver
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image
from playwright.async_api import Page, async_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from skydive_agent.actions.executor import _catmull_rom_smooth  # noqa: E402
from skydive_agent.actions.parser import match_instant_partial_prep  # noqa: E402
from skydive_agent.agent.runtime import SkyDiveRuntime, _OVERLAY_VERBS  # noqa: E402
from skydive_agent.api.skydive_session import _is_incomplete_partial_prefix, _is_voice_filler  # noqa: E402
from skydive_agent.audio.asr import make_asr  # noqa: E402
from skydive_agent.config import AppConfig, load_config  # noqa: E402
from skydive_agent.context.history_store import HistoryStore  # noqa: E402
from skydive_agent.llm.client import UnifiedDualModeLLM  # noqa: E402
from skydive_agent.types import ActionCommand, ActionResult, EngineEvent, ScreenFrame  # noqa: E402

ALL_TASKS = [
    "cups", "penguin", "that", "chorus", "foley", "stop", "studio",
    "courier", "festival", "duet", "desk", "mask", "robot",
]
DEV5_TASKS = ["cups", "that", "foley", "stop", "mask"]
VARIANT_TASKS = {"that", "chorus", "foley", "duet", "courier", "festival", "desk"}

VIEWPORT_W = 1280
VIEWPORT_H = 760

# Black-box Web Audio speaker tap: duplicates rendered speaker audio into 16 kHz Int16 PCM chunks.
AUDIO_TAP_JS = r"""
(() => {
  const OrigAC = window.AudioContext || window.webkitAudioContext;
  if (!OrigAC || window.__arenaAudioHooked) return;
  window.__arenaAudioHooked = true;
  const origConnect = AudioNode.prototype.connect;
  function attachTap(ctx) {
    if (ctx.__arenaTap) return ctx.__arenaTap;
    const tap = ctx.createGain();
    tap.gain.value = 1.0;
    const proc = ctx.createScriptProcessor(2048, 1, 1);
    const muteOut = ctx.createGain();
    muteOut.gain.value = 0.0;
    const srcRate = ctx.sampleRate || 48000;
    const dstRate = 16000;
    let phase = 0;
    proc.onaudioprocess = (e) => {
      const inp = e.inputBuffer.getChannelData(0);
      const ratio = srcRate / dstRate;
      const outLen = Math.floor((inp.length - phase) / ratio);
      if (outLen <= 0) {
        phase = Math.max(0, phase - inp.length);
        return;
      }
      const pcm = new Int16Array(outLen);
      for (let i = 0; i < outLen; i++) {
        const idx = Math.floor(phase + i * ratio);
        const s = Math.max(-1, Math.min(1, inp[idx] || 0));
        pcm[i] = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
      }
      phase = (phase + outLen * ratio) - inp.length;
      const u8 = new Uint8Array(pcm.buffer);
      let bin = '';
      for (let i = 0; i < u8.length; i++) bin += String.fromCharCode(u8[i]);
      if (window.__arenaAudioChunk) {
        window.__arenaAudioChunk(btoa(bin), performance.now());
      }
    };
    origConnect.call(tap, proc);
    origConnect.call(proc, muteOut);
    origConnect.call(muteOut, ctx.destination);
    ctx.__arenaTap = tap;
    ctx.__arenaProc = proc;
    return tap;
  }
  AudioNode.prototype.connect = function(dest, ...rest) {
    const ret = origConnect.call(this, dest, ...rest);
    try {
      const ctx = this.context;
      if (ctx && dest === ctx.destination && this !== ctx.__arenaTap && this !== ctx.__arenaProc && (!this.gain || this.gain.value !== 0)) {
        const tap = attachTap(ctx);
        origConnect.call(this, tap);
      }
    } catch {}
    return ret;
  };
})();
"""

_KEY_MAP: dict[str, str] = {
    "enter": "Enter",
    "return": "Enter",
    "space": "Space",
    " ": "Space",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "backspace": "Backspace",
    "delete": "Backspace",
    "del": "Delete",
    "forwarddelete": "Delete",
    "left": "ArrowLeft",
    "right": "ArrowRight",
    "up": "ArrowUp",
    "down": "ArrowDown",
    "home": "Home",
    "end": "End",
    "pageup": "PageUp",
    "page_up": "PageUp",
    "pagedown": "PageDown",
    "page_down": "PageDown",
    "cmd": "Meta",
    "command": "Meta",
    "meta": "Meta",
    "super": "Meta",
    "ctrl": "Control",
    "control": "Control",
    "alt": "Alt",
    "opt": "Alt",
    "option": "Alt",
    "shift": "Shift",
}


def _map_pw_key(raw_key: str) -> str:
    k = raw_key.strip()
    low = k.lower()
    if low in _KEY_MAP:
        return _KEY_MAP[low]
    if len(k) == 1:
        return k
    if low.startswith("f") and low[1:].isdigit():
        return low.upper()
    return k


class PlaywrightActionExecutor:
    """Black-box Playwright mouse & keyboard executor matching MiniSkydive's ActionExecutor protocol."""

    def __init__(self, page: Page, *, viewport_w: int = VIEWPORT_W, viewport_h: int = VIEWPORT_H, coord_space: str = "pixel"):
        self.page = page
        self.viewport_w = viewport_w
        self.viewport_h = viewport_h
        self.coord_space = coord_space
        self._mouse_down = False
        self._lock = asyncio.Lock()

    def _xy(self, x: float, y: float, frame: ScreenFrame | None) -> tuple[float, float]:
        if self.coord_space == "pixel":
            if frame is not None and frame.width > 0 and frame.height > 0:
                sx = float(x) * (self.viewport_w / float(frame.width))
                sy = float(y) * (self.viewport_h / float(frame.height))
            else:
                sx, sy = float(x), float(y)
        else:
            sx = float(x) / 1000.0 * self.viewport_w
            sy = float(y) / 1000.0 * self.viewport_h
        return (
            max(0.0, min(float(self.viewport_w - 1), sx)),
            max(0.0, min(float(self.viewport_h - 1), sy)),
        )

    async def execute(self, cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        t0 = time.perf_counter()
        verb = cmd.verb.lower()
        args = cmd.args
        if verb in ("noop", "done", "say", "escalate", *_OVERLAY_VERBS):
            return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        if verb in ("open_app", "open_url"):
            return ActionResult(
                command=cmd,
                ok=False,
                error="Arena rule: stay on the current browser page (do not open external apps/URLs)",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        async with self._lock:
            try:
                if verb == "wait":
                    ms = max(0, min(10_000, int(args.get("ms", 200))))
                    await asyncio.sleep(ms / 1000.0)
                elif verb == "move":
                    px, py = self._xy(args["x"], args["y"], frame)
                    steps = 6 if self._mouse_down else 1
                    await self.page.mouse.move(px, py, steps=steps)
                elif verb == "click":
                    px, py = self._xy(args["x"], args["y"], frame)
                    if self._mouse_down:
                        await self.page.mouse.up()
                        self._mouse_down = False
                    btn = str(args.get("button", "left")).lower()
                    if btn not in ("left", "right", "middle"):
                        btn = "left"
                    await self.page.mouse.click(px, py, button=btn)
                elif verb == "double_click":
                    px, py = self._xy(args["x"], args["y"], frame)
                    if self._mouse_down:
                        await self.page.mouse.up()
                        self._mouse_down = False
                    await self.page.mouse.dblclick(px, py)
                elif verb == "right_click":
                    px, py = self._xy(args["x"], args["y"], frame)
                    if self._mouse_down:
                        await self.page.mouse.up()
                        self._mouse_down = False
                    await self.page.mouse.click(px, py, button="right")
                elif verb == "mouse_down":
                    px, py = self._xy(args["x"], args["y"], frame)
                    await self.page.mouse.move(px, py)
                    await self.page.mouse.down()
                    self._mouse_down = True
                elif verb == "mouse_up":
                    if "x" in args and "y" in args:
                        px, py = self._xy(args["x"], args["y"], frame)
                        await self.page.mouse.move(px, py)
                    await self.page.mouse.up()
                    self._mouse_down = False
                elif verb == "drag":
                    x1, y1 = self._xy(args["x1"], args["y1"], frame)
                    x2, y2 = self._xy(args["x2"], args["y2"], frame)
                    if self._mouse_down:
                        await self.page.mouse.up()
                        self._mouse_down = False
                    await self.page.mouse.move(x1, y1)
                    await self.page.mouse.down()
                    await self.page.mouse.move(x2, y2, steps=12)
                    await self.page.mouse.up()
                elif verb == "stroke":
                    raw_pts = [self._xy(float(p[0]), float(p[1]), frame) for p in (args.get("points") or []) if len(p) >= 2]
                    pts = _catmull_rom_smooth(raw_pts) if len(raw_pts) >= 2 else raw_pts
                    if len(pts) >= 2:
                        if self._mouse_down:
                            await self.page.mouse.up()
                            self._mouse_down = False
                        await self.page.mouse.move(pts[0][0], pts[0][1])
                        await self.page.mouse.down()
                        for px, py in pts[1:]:
                            await self.page.mouse.move(px, py, steps=2)
                        await self.page.mouse.up()
                elif verb in ("circle", "ellipse"):
                    import math
                    cx, cy = self._xy(float(args["cx"]), float(args["cy"]), frame)
                    if verb == "circle":
                        rx_pt, _ = self._xy(float(args["cx"]) + float(args["r"]), float(args["cy"]), frame)
                        rx = ry = max(2.0, abs(rx_pt - cx))
                        ang = 0.0
                    else:
                        rx_pt, _ = self._xy(float(args["cx"]) + float(args["rx"]), float(args["cy"]), frame)
                        _, ry_pt = self._xy(float(args["cx"]), float(args["cy"]) + float(args["ry"]), frame)
                        rx, ry = max(2.0, abs(rx_pt - cx)), max(2.0, abs(ry_pt - cy))
                        ang = math.radians(float(args.get("angle", 0.0)))
                    segs = max(16, min(60, int(args.get("segments", 28))))
                    ca, sa = math.cos(ang), math.sin(ang)
                    pts = []
                    for i in range(segs + 1):
                        th = 2.0 * math.pi * i / segs
                        lx, ly = rx * math.cos(th), ry * math.sin(th)
                        pts.append((cx + lx * ca - ly * sa, cy + lx * sa + ly * ca))
                    if self._mouse_down:
                        await self.page.mouse.up()
                        self._mouse_down = False
                    await self.page.mouse.move(pts[0][0], pts[0][1])
                    await self.page.mouse.down()
                    for px, py in pts[1:]:
                        await self.page.mouse.move(px, py)
                    await self.page.mouse.up()
                elif verb == "scroll":
                    px, py = self._xy(args["x"], args["y"], frame)
                    await self.page.mouse.move(px, py)
                    await self.page.mouse.wheel(float(args.get("dx", 0)), float(args.get("dy", 0)))
                elif verb == "type":
                    text = str(args.get("text", ""))
                    if text:
                        if all(32 <= ord(c) <= 126 for c in text):
                            await self.page.keyboard.type(text, delay=8)
                        else:
                            await self.page.keyboard.insert_text(text)
                elif verb in ("press", "hotkey"):
                    keys = [_map_pw_key(str(k)) for k in (args.get("keys") or []) if str(k).strip()]
                    if len(keys) == 1:
                        await self.page.keyboard.press(keys[0])
                    elif len(keys) > 1:
                        for mod in keys[:-1]:
                            await self.page.keyboard.down(mod)
                        await self.page.keyboard.press(keys[-1])
                        for mod in reversed(keys[:-1]):
                            await self.page.keyboard.up(mod)
                else:
                    return ActionResult(
                        command=cmd,
                        ok=False,
                        error=f"Unsupported verb: {verb}",
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
            except Exception as exc:
                return ActionResult(
                    command=cmd,
                    ok=False,
                    error=str(exc)[:180],
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )


class _ArenaHTTPServer:
    def __init__(self, arena_dir: Path):
        self.arena_dir = arena_dir.resolve()
        self._httpd: socketserver.TCPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> str:
        directory = str(self.arena_dir)

        class QuietHandler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *a: Any, **kw: Any) -> None:
                super().__init__(*a, directory=directory, **kw)

            def log_message(self, *a: Any) -> None:
                pass

        socketserver.TCPServer.allow_reuse_address = True
        self._httpd = socketserver.TCPServer(("127.0.0.1", 0), QuietHandler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


@dataclass
class TaskTelemetry:
    task: str
    score: int = 0
    passed: int = 0
    valid_rounds: int = 0
    voided: bool = False
    timed_out: bool = False
    wall_s: float = 0.0
    action_count: int = 0
    reflect_count: int = 0
    reflect_total_ms: float = 0.0
    asr_count: int = 0
    fast_ttft_ms: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    cached_tokens: int = 0
    official_report: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        p50_ttft = round(statistics.median(self.fast_ttft_ms), 1) if self.fast_ttft_ms else 0.0
        p95_ttft = (
            round(sorted(self.fast_ttft_ms)[int(0.95 * (len(self.fast_ttft_ms) - 1))], 1)
            if self.fast_ttft_ms
            else 0.0
        )
        kv_pct = round(100.0 * self.cached_tokens / self.prompt_tokens, 1) if self.prompt_tokens > 0 else 0.0
        return {
            "task": self.task,
            "score": self.score,
            "passed": self.passed,
            "valid_rounds": self.valid_rounds,
            "voided": self.voided,
            "timed_out": self.timed_out,
            "wall_s": round(self.wall_s, 1),
            "action_count": self.action_count,
            "reflect_count": self.reflect_count,
            "reflect_total_ms": round(self.reflect_total_ms, 1),
            "asr_count": self.asr_count,
            "p50_ttft_ms": p50_ttft,
            "p95_ttft_ms": p95_ttft,
            "kv_hit_pct": kv_pct,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "error": self.error,
            "rounds": self.official_report.get("rounds", []),
        }


def _extract_cached_tokens(usage: dict[str, Any]) -> tuple[int, int]:
    if not isinstance(usage, dict):
        return 0, 0
    pt = int(usage.get("prompt_tokens") or 0)
    cached = int(usage.get("prompt_cache_hit_tokens") or 0)
    if cached == 0:
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            cached = int(details.get("cached_tokens") or 0)
    return pt, cached


async def _configure_game_and_get_prompt(
    page: Page,
    base_url: str,
    task: str,
    *,
    lang: str,
    mode: str,
    level: int,
    edition: str,
) -> str:
    """Open the game using official UI settings, switch player to Agent, and copy the official Skydive prompt."""
    if task == "cups":
        await page.goto(f"{base_url}/cups.html?lang={lang}&role=agent", wait_until="domcontentloaded")
        await page.wait_for_selector("#btnStart", state="visible", timeout=15000)
        await page.click("#btnSettings")
        await page.wait_for_selector("#segPlayer", state="visible", timeout=5000)
        await page.click('#segPlayer [data-v="agent"]')
        cups_mode = "ladder" if mode == "ladder" else "drill"
        await page.click(f'#modes [data-v="{cups_mode}"]')
        if cups_mode == "drill":
            chip = page.locator(f'#levelChips [data-v="{level}"]')
            if await chip.count():
                await chip.click()
        await page.click('#segSeed [data-v="official"]')
        await page.click("#btnCloseSettings")
        await page.click("#agentGuide")
        await page.wait_for_selector("#prompt", state="visible", timeout=5000)
        prompt_text = await page.locator("#prompt").input_value()
        await page.click("#guideClose")
        return prompt_text.strip()

    await page.goto(f"{base_url}/index.html?lang={lang}#{task}", wait_until="domcontentloaded")
    await page.wait_for_selector("#start", state="visible", timeout=15000)
    await page.click("#choose")
    await page.wait_for_selector("#role", state="visible", timeout=5000)
    await page.click('#role [data-value="agent"]')
    arena_mode = "ladder" if mode == "ladder" else "single"
    await page.click(f'#mode [data-value="{arena_mode}"]')
    await page.click(f'#level [data-value="{level}"]')
    await page.click('#seedMode [data-value="official"]')
    if task in VARIANT_TASKS:
        ed_btn = page.locator(f'#edition [data-value="{edition}"]')
        if await ed_btn.count():
            await ed_btn.click()
    await page.click("#save")
    await page.wait_for_selector("#agentGuide", state="visible", timeout=5000)
    await page.click("#agentGuide")
    await page.wait_for_selector("#prompt", state="visible", timeout=5000)
    prompt_text = await page.locator("#prompt").input_value()
    await page.click("#close")
    return prompt_text.strip()


async def _check_official_results_ready(page: Page, task: str) -> bool:
    try:
        if task == "cups":
            return await page.locator("#results #rDownload").is_visible()
        return await page.locator("section.result #download").is_visible()
    except Exception:
        return False


async def _extract_official_report(page: Page, task: str, *, timed_out: bool) -> dict[str, Any]:
    """Download the official untouched JSON scorecard from Skydive-Arena's Results screen."""
    if timed_out and not await _check_official_results_ready(page, task):
        # End the run cleanly via the official Exit/Quit button to collect whatever score was achieved.
        try:
            if task == "cups":
                if await page.locator("#btnQuit").is_visible():
                    await page.click("#btnQuit")
                    await asyncio.sleep(0.5)
            else:
                if await page.locator("#exit").is_visible():
                    await page.click("#exit")
                    await asyncio.sleep(0.5)
        except Exception:
            pass

    btn_sel = "#results #rDownload" if task == "cups" else "section.result #download"
    if await page.locator(btn_sel).is_visible():
        try:
            async with page.expect_download(timeout=6000) as dl_info:
                await page.click(btn_sel)
            dl = await dl_info.value
            tmp_path = await dl.path()
            if tmp_path:
                return json.loads(Path(tmp_path).read_text(encoding="utf-8"))
        except Exception:
            pass

    # Fallback: parse the visible score number from the Results card if download was unavailable
    try:
        big_sel = "#resultsCard .big" if task == "cups" else "section.result .big"
        if await page.locator(big_sel).is_visible():
            txt = (await page.locator(big_sel).inner_text()).strip()
            m = re.search(r"(\d+)", txt)
            if m:
                return {"id": task, "score": int(m.group(1)), "average": int(m.group(1)), "fallback_parse": True}
    except Exception:
        pass
    return {"id": task, "score": 0, "average": 0, "no_results_screen": True}


def _parse_score_from_report(task: str, rep: dict[str, Any]) -> tuple[int, int, int, bool]:
    if task == "cups":
        s = rep.get("summary") or {}
        if s:
            raw_score = int(round(float(s.get("score") or 0)))
            max_score = int(round(float(s.get("max") or 1000)))
            norm = int(round(1000.0 * raw_score / max(1, max_score))) if max_score != 1000 else raw_score
            return norm, int(s.get("correct") or 0), int(s.get("rounds") or 0), False
        return int(rep.get("score") or 0), 0, 0, False

    if "average" in rep and rep["average"] is not None:
        rounds = rep.get("rounds") or []
        any_void = any(bool(r.get("voided")) for r in rounds)
        return (
            int(round(float(rep["average"]))),
            int(rep.get("passed") or 0),
            int(rep.get("valid") or len(rounds)),
            any_void,
        )
    return (
        int(round(float(rep.get("score") or 0))),
        1 if rep.get("pass") else 0,
        1 if "score" in rep and not rep.get("no_results_screen") else 0,
        bool(rep.get("voided", False)),
    )


async def run_single_task(
    task: str,
    *,
    base_url: str,
    base_cfg: AppConfig,
    shared_asr: Any,
    lang: str,
    mode: str,
    level: int,
    edition: str,
    timeout_s: float,
    verbose: bool = False,
) -> TaskTelemetry:
    tel = TaskTelemetry(task=task)
    t_start = time.perf_counter()

    cfg = copy.deepcopy(base_cfg)
    cfg.agent.dry_run = False
    cfg.agent.auto_capture_screen = False
    cfg.agent.proactive_screen_watch = True
    cfg.agent.watch_max_edge = VIEWPORT_W
    cfg.agent.allow_slow_bash = False  # Strict black-box Arena rule: no shell/log peeking
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False

    with tempfile.TemporaryDirectory(prefix=f"arena_{task}_") as tmp_dir:
        cfg.context.runs_dir = tmp_dir
        history = HistoryStore(tmp_dir, session_id=f"arena_{task}_{int(time.time())}")
        llm = UnifiedDualModeLLM(cfg.llm, session_id=history.session_id)

        latest_frame_holder: dict[str, ScreenFrame | None] = {"frame": None}
        stop_bg = asyncio.Event()
        pcm_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=512)
        bg_tasks: list[asyncio.Task[Any]] = []

        async with async_playwright() as p:
            browser = await p.chromium.launch(
                channel="chrome",
                headless=True,
                args=[
                    "--autoplay-policy=no-user-gesture-required",
                    "--mute-audio",
                    "--enable-unsafe-swiftshader",
                ],
            )
            ctx = await browser.new_context(
                viewport={"width": VIEWPORT_W, "height": VIEWPORT_H},
                device_scale_factor=1,
                accept_downloads=True,
            )
            page = await ctx.new_page()
            await page.add_init_script(AUDIO_TAP_JS)

            async def on_audio_chunk(b64: str, _ts_ms: float) -> None:
                if stop_bg.is_set():
                    return
                try:
                    pcm_queue.put_nowait(base64.b64decode(b64))
                except asyncio.QueueFull:
                    try:
                        pcm_queue.get_nowait()
                        pcm_queue.put_nowait(base64.b64decode(b64))
                    except Exception:
                        pass

            await page.expose_function("__arenaAudioChunk", on_audio_chunk)
            cdp = await ctx.new_cdp_session(page)
            cdp_lock = asyncio.Lock()

            async def capture_cdp_frame(seq: int) -> ScreenFrame:
                async with cdp_lock:
                    shot = await cdp.send(
                        "Page.captureScreenshot",
                        {"format": "jpeg", "quality": int(cfg.agent.jpeg_quality)},
                    )
                jpg = base64.b64decode(shot["data"])
                fr = ScreenFrame(jpeg_bytes=jpg, width=VIEWPORT_W, height=VIEWPORT_H, seq=seq, ts=time.time())
                latest_frame_holder["frame"] = fr
                return fr

            def sync_frame_provider(seq: int) -> ScreenFrame:
                fr = latest_frame_holder["frame"]
                if fr is None:
                    buf = io.BytesIO()
                    Image.new("RGB", (VIEWPORT_W, VIEWPORT_H), (0, 0, 0)).save(buf, format="JPEG", quality=60)
                    fr = ScreenFrame(jpeg_bytes=buf.getvalue(), width=VIEWPORT_W, height=VIEWPORT_H, seq=seq, ts=time.time())
                return ScreenFrame(
                    jpeg_bytes=fr.jpeg_bytes,
                    width=fr.width,
                    height=fr.height,
                    seq=seq,
                    ts=fr.ts,
                )

            executor = PlaywrightActionExecutor(page, viewport_w=VIEWPORT_W, viewport_h=VIEWPORT_H, coord_space=cfg.agent.coord_space)
            runtime = SkyDiveRuntime(
                cfg,
                llm=llm,
                asr=shared_asr,
                executor=executor,
                history=history,
                frame_provider=sync_frame_provider,
                fresh_frame_provider=capture_cdp_frame,
            )

            # Telemetry listener on runtime events
            async def on_ev(ev: EngineEvent) -> None:
                if ev.type == "action.emit":
                    verb = str(ev.data.get("verb") or "").lower()
                    if verb not in ("noop", "wait"):
                        tel.action_count += 1
                    if verbose:
                        print(f"  [{task} FAST s={ev.data.get('step')}] {ev.data.get('raw')}", flush=True)
                elif ev.type == "reflection.json":
                    tel.reflect_count += 1
                    tel.reflect_total_ms += float(ev.data.get("elapsed_ms") or 0.0)
                    pt, ct = _extract_cached_tokens(ev.data.get("usage") or {})
                    tel.prompt_tokens += pt
                    tel.cached_tokens += ct
                    if verbose:
                        dec = ev.data.get("decision") or {}
                        print(
                            f"  [{task} REFLECT s={ev.data.get('step')}] {ev.data.get('elapsed_ms')}ms "
                            f"done={dec.get('task_completed')} cont={dec.get('should_continue')} "
                            f"plan={str(dec.get('next_action_plan') or '')[:80]!r}",
                            flush=True,
                        )
                elif ev.type == "task.completed":
                    pass

            runtime.on_event(on_ev)

            # Hook llm.stream_fast_action usage & ttft capture cleanly via wrapper
            orig_stream = llm.stream_fast_action

            async def _tracked_stream(messages: list[dict[str, Any]]):
                async for chunk in orig_stream(messages):
                    yield chunk
                if llm.last_ttft_ms is not None and llm.last_ttft_ms > 0:
                    tel.fast_ttft_ms.append(float(llm.last_ttft_ms))
                pt, ct = _extract_cached_tokens(llm.last_usage)
                tel.prompt_tokens += pt
                tel.cached_tokens += ct

            llm.stream_fast_action = _tracked_stream  # type: ignore[method-assign]

            try:
                prompt_text = await _configure_game_and_get_prompt(
                    page, base_url, task, lang=lang, mode=mode, level=level, edition=edition
                )
                first_frame = await capture_cdp_frame(1)
                runtime.update_frame(first_frame.jpeg_bytes, first_frame.width, first_frame.height, label="arena_init")

                # Background frame streamer (~8 Hz, mirroring MiniSkydive.app ScreenCaptureKit)
                async def frame_loop() -> None:
                    prev_jpg: bytes | None = first_frame.jpeg_bytes
                    last_active_push = 0.0
                    last_watch_trigger = 0.0
                    seq = 1
                    while not stop_bg.is_set():
                        await asyncio.sleep(0.12)
                        if stop_bg.is_set():
                            break
                        try:
                            seq += 1
                            fr = await capture_cdp_frame(seq)
                        except Exception:
                            continue
                        ratio = SkyDiveRuntime._visual_diff_ratio(prev_jpg, fr.jpeg_bytes)
                        if ratio >= 0.004:
                            prev_jpg = fr.jpeg_bytes
                        # Hook for AutoResearch frame ring buffer & stream ingestion
                        if hasattr(runtime, "on_live_frame"):
                            try:
                                await runtime.on_live_frame(fr, ratio)  # type: ignore[attr-defined]
                                continue
                            except Exception:
                                pass
                        # Default upstream MiniSkydive `skydive_session.py` behavior
                        now_m = time.monotonic()
                        ag = runtime.cfg.agent
                        if runtime._state == "running":
                            if ratio >= ag.active_stream_min_change_ratio and (now_m - last_active_push) >= ag.active_stream_min_interval_s:
                                last_active_push = now_m
                                runtime.push_live_stream_update(frame=fr, change_ratio=ratio)
                        elif runtime.is_idle and not runtime.vad.in_speech:
                            if (
                                ratio >= ag.watch_min_change_ratio
                                and (now_m - last_watch_trigger) >= ag.watch_min_interval_s
                                and (now_m - runtime.last_action_finished_at) >= ag.watch_post_action_cooldown_s
                            ):
                                last_watch_trigger = now_m
                                await runtime.submit_screen_watch(fr, change_ratio=ratio, wait=False)

                # Background audio VAD + ASR loop (mirroring `skydive_session.py`)
                async def audio_loop() -> None:
                    utterance_gen = 0
                    last_partial = ""
                    early_attempt_count = 0
                    early_acted_count = 0
                    last_early_len = 0
                    partial_task: asyncio.Task[Any] | None = None

                    def cancel_partial() -> None:
                        nonlocal partial_task
                        if partial_task is not None and not partial_task.done():
                            partial_task.cancel()
                        partial_task = None

                    async def run_partial(pcm16k: bytes, gen: int, onset_ts: float) -> None:
                        nonlocal last_partial, early_attempt_count, early_acted_count, last_early_len
                        try:
                            asr_ev = await runtime.asr.transcribe(pcm16k, 16000)
                            if gen != utterance_gen or not runtime.vad.in_speech or stop_bg.is_set():
                                return
                            partial = asr_ev.text.strip()
                            if not partial or _is_voice_filler(partial) or partial == last_partial:
                                return
                            last_partial = partial
                            if verbose:
                                print(f"  [{task} ASR-PARTIAL {asr_ev.elapsed_ms:.0f}ms] {partial!r}", flush=True)
                            if hasattr(runtime, "on_live_audio_event"):
                                await runtime.on_live_audio_event("speech_partial", text=partial, onset_ts=onset_ts)  # type: ignore[attr-defined]
                                return
                            cleaned_len = len(partial.strip("。，！？,.!?…~～、 "))
                            ag = runtime.cfg.agent
                            has_instant = match_instant_partial_prep(partial, target=runtime._resolved_target()) is not None
                            if ag.early_action_on_partial and (
                                has_instant
                                or (
                                    not _is_incomplete_partial_prefix(partial)
                                    and cleaned_len >= max(ag.early_action_min_chars, 5 if early_attempt_count == 0 else ag.early_action_min_chars)
                                    and early_acted_count < ag.early_action_max_per_utterance
                                    and (early_attempt_count == 0 or (cleaned_len - last_early_len) >= 4)
                                )
                            ):
                                early_attempt_count += 1
                                last_early_len = cleaned_len
                                if runtime._state == "running":
                                    runtime.push_live_stream_update(speech=partial, frame=latest_frame_holder["frame"])
                                else:
                                    res = await runtime.submit_partial_speech(partial, wait=False)
                                    if res.get("status") in ("early_acted", "early_started"):
                                        early_acted_count += 1
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            pass

                    async def run_final(pcm16k: bytes, onset_ts: float) -> None:
                        try:
                            asr_ev = await runtime.asr.transcribe(pcm16k, 16000)
                            if stop_bg.is_set():
                                return
                            transcript = asr_ev.text.strip()
                            tel.asr_count += 1
                            if verbose:
                                print(f"  [{task} ASR-FINAL {asr_ev.elapsed_ms:.0f}ms] {transcript!r}", flush=True)
                            if hasattr(runtime, "on_live_audio_event"):
                                await runtime.on_live_audio_event("speech_final", text=transcript, onset_ts=onset_ts)  # type: ignore[attr-defined]
                                return
                            if transcript and not _is_voice_filler(transcript):
                                await runtime.submit_text(transcript, source="voice", wait=False)
                            else:
                                runtime.set_soft_pause(False)
                        except Exception:
                            runtime.set_soft_pause(False)

                    current_onset_ts = 0.0
                    while not stop_bg.is_set():
                        pcm = await pcm_queue.get()
                        if pcm is None or stop_bg.is_set():
                            break
                        for ev in runtime.vad.feed(pcm):
                            if ev.kind == "speech_start":
                                utterance_gen += 1
                                current_onset_ts = time.time() - (ev.duration_ms / 1000.0)
                                last_partial = ""
                                early_attempt_count = 0
                                early_acted_count = 0
                                last_early_len = 0
                                cancel_partial()
                                if hasattr(runtime, "on_live_audio_event"):
                                    await runtime.on_live_audio_event("speech_start", onset_ts=current_onset_ts, prob=ev.speech_prob)  # type: ignore[attr-defined]
                                else:
                                    if runtime._state in ("running", "watching"):
                                        runtime.set_soft_pause(True)
                            elif ev.kind == "speech_partial":
                                if partial_task is None or partial_task.done():
                                    partial_task = asyncio.create_task(run_partial(ev.pcm, utterance_gen, current_onset_ts))
                            elif ev.kind == "speech_end":
                                utterance_gen += 1
                                cancel_partial()
                                t = asyncio.create_task(run_final(ev.pcm, current_onset_ts))
                                bg_tasks.append(t)

                fl_task = asyncio.create_task(frame_loop())
                al_task = asyncio.create_task(audio_loop())
                bg_tasks.extend([fl_task, al_task])

                # Submit official Skydive prompt to start the task!
                await runtime.submit_text(prompt_text, source="text", wait=False)

                # Wait until official Results screen appears or safety timeout hits
                deadline = time.monotonic() + timeout_s
                while time.monotonic() < deadline:
                    if await _check_official_results_ready(page, task):
                        break
                    await asyncio.sleep(0.4)
                else:
                    tel.timed_out = True

                # Stop agent & background streams cleanly before exporting official scorecard
                stop_bg.set()
                try:
                    pcm_queue.put_nowait(None)
                except Exception:
                    pass
                await runtime.stop_current(reason="arena_finished")
                for t in bg_tasks:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*bg_tasks, return_exceptions=True)

                rep = await _extract_official_report(page, task, timed_out=tel.timed_out)
                tel.official_report = rep
                tel.score, tel.passed, tel.valid_rounds, tel.voided = _parse_score_from_report(task, rep)
            except Exception as exc:
                tel.error = str(exc)[:300]
                stop_bg.set()
            finally:
                try:
                    await runtime.aclose()
                except Exception:
                    pass
                await browser.close()

    tel.wall_s = time.perf_counter() - t_start
    return tel


def _git_short_commit() -> tuple[str, str]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        return commit, branch
    except Exception:
        return "unknown", "unknown"


def _append_results_tsv(
    tsv_path: Path,
    *,
    exp_id: str,
    models_label: str,
    hypothesis: str,
    results: dict[str, TaskTelemetry],
    status: str,
    notes: str,
) -> None:
    commit, branch = _git_short_commit()
    dev5_scores = [results[t].score for t in DEV5_TASKS if t in results]
    dev5_avg = f"{statistics.mean(dev5_scores):.1f}" if len(dev5_scores) == len(DEV5_TASKS) else (
        f"{statistics.mean(dev5_scores):.1f}*" if dev5_scores else ""
    )
    full13_scores = [results[t].score for t in ALL_TASKS if t in results]
    full13_avg = f"{statistics.mean(full13_scores):.1f}" if len(full13_scores) == len(ALL_TASKS) else ""
    all_ttfts = [x for r in results.values() for x in r.fast_ttft_ms]
    p50_ttft = f"{statistics.median(all_ttfts):.1f}" if all_ttfts else "0.0"
    tot_pt = sum(r.prompt_tokens for r in results.values())
    tot_ct = sum(r.cached_tokens for r in results.values())
    kv_pct = f"{100.0 * tot_ct / tot_pt:.1f}" if tot_pt > 0 else "0.0"

    row = [
        exp_id,
        commit,
        branch,
        models_label,
        hypothesis,
        str(results["cups"].score) if "cups" in results else "",
        str(results["that"].score) if "that" in results else "",
        str(results["foley"].score) if "foley" in results else "",
        str(results["stop"].score) if "stop" in results else "",
        str(results["mask"].score) if "mask" in results else "",
        dev5_avg,
        full13_avg,
        p50_ttft,
        kv_pct,
        status,
        notes,
    ]
    write_header = not tsv_path.exists() or tsv_path.stat().st_size == 0
    with tsv_path.open("a", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        if write_header:
            w.writerow([
                "exp_id", "commit", "branch", "models", "hypothesis",
                "A1_cups", "B1_that", "B3_foley", "C1_stop", "E3_mask",
                "dev5_avg", "full13_avg", "p50_ttft_ms", "kv_hit_pct", "status", "notes",
            ])
        w.writerow(row)


async def main_async(args: argparse.Namespace) -> int:
    cfg = load_config(REPO_ROOT / "config.toml")
    if args.s1_model:
        cfg.llm.model = args.s1_model
    if args.s2_model and hasattr(cfg.llm, "reflect_model"):
        setattr(cfg.llm, "reflect_model", args.s2_model)
    if args.reflect_mode:
        cfg.agent.reflect_mode = args.reflect_mode
    if args.max_steps:
        cfg.agent.max_steps_per_task = args.max_steps
    if args.async_reflect and hasattr(cfg.agent, "async_reflect"):
        setattr(cfg.agent, "async_reflect", True)

    if args.tasks.strip().lower() == "all":
        tasks = list(ALL_TASKS)
    elif args.tasks.strip().lower() == "dev5":
        tasks = list(DEV5_TASKS)
    else:
        tasks = [x.strip().lower() for x in args.tasks.split(",") if x.strip()]
    invalid = [t for t in tasks if t not in ALL_TASKS]
    if invalid:
        print(f"ERROR: unknown tasks: {invalid}. Valid: {ALL_TASKS}", file=sys.stderr)
        return 2

    s2_name = getattr(cfg.llm, "reflect_model", "") or cfg.llm.model
    models_label = cfg.llm.model if s2_name == cfg.llm.model else f"S1:{cfg.llm.model}+S2:{s2_name}"

    print(
        f"=== Skydive-Arena Black-Box Eval [{args.exp_id}] ===\n"
        f"Models: {models_label} | Mode: {args.mode} (L{args.level}) | Edition: {args.edition} | Lang: {args.lang}\n"
        f"Tasks ({len(tasks)}): {', '.join(tasks)} | Timeout: {args.timeout_s}s/task",
        flush=True,
    )

    shared_asr = make_asr(cfg.asr)
    if hasattr(shared_asr, "prewarm"):
        await shared_asr.prewarm()

    srv = _ArenaHTTPServer(REPO_ROOT / "skydive-arena")
    base_url = srv.start()
    results: dict[str, TaskTelemetry] = {}
    try:
        for task in tasks:
            print(f"\n>>> Running [{task}] ({args.mode}, L{args.level}, {args.edition}) ...", flush=True)
            tel = await run_single_task(
                task,
                base_url=base_url,
                base_cfg=cfg,
                shared_asr=shared_asr,
                lang=args.lang,
                mode=args.mode,
                level=args.level,
                edition=args.edition,
                timeout_s=args.timeout_s,
                verbose=args.verbose,
            )
            results[task] = tel
            d = tel.to_dict()
            lvl_str = ""
            if d["rounds"]:
                if task == "cups":
                    lvl_str = " | rounds=" + ",".join(f"R{i+1}:{'OK' if r.get('correct') else 'X'}" for i, r in enumerate(d["rounds"]))
                else:
                    lvl_str = " | levels=" + ",".join(f"L{r.get('level')}:{r.get('score')}" for r in d["rounds"])
            print(
                f"<<< [{task}] SCORE={d['score']}/1000 | pass={d['passed']}/{d['valid_rounds']} "
                f"| voided={d['voided']} timeout={d['timed_out']} | wall={d['wall_s']}s "
                f"| acts={d['action_count']} refl={d['reflect_count']} ({d['reflect_total_ms']}ms) "
                f"| p50_ttft={d['p50_ttft_ms']}ms kv={d['kv_hit_pct']}% asr={d['asr_count']}"
                + lvl_str
                + (f" | err={d['error']}" if d["error"] else ""),
                flush=True,
            )
    finally:
        srv.stop()
        if hasattr(shared_asr, "aclose"):
            await shared_asr.aclose()

    avg_score = statistics.mean([r.score for r in results.values()]) if results else 0.0
    print(f"\n=== SUMMARY [{args.exp_id}] AVG = {avg_score:.1f} / 1000 across {len(results)} task(s) ===", flush=True)
    for t, r in results.items():
        print(f"  {t:10s}: {r.score:4d}/1000  (pass {r.passed}/{r.valid_rounds}, wall {r.wall_s:.1f}s, voided={r.voided})", flush=True)

    logs_dir = REPO_ROOT / "autoresearch" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    ts_str = time.strftime("%Y%m%d_%H%M%S")
    log_file = logs_dir / f"{args.exp_id}_{ts_str}.json"
    summary_payload = {
        "exp_id": args.exp_id,
        "models": models_label,
        "hypothesis": args.hypothesis,
        "mode": args.mode,
        "level": args.level,
        "edition": args.edition,
        "lang": args.lang,
        "avg_score": round(avg_score, 2),
        "tasks": {t: r.to_dict() for t, r in results.items()},
    }
    log_file.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved detailed telemetry -> {log_file}", flush=True)

    if args.append_tsv:
        _append_results_tsv(
            REPO_ROOT / "autoresearch" / "results.tsv",
            exp_id=args.exp_id,
            models_label=models_label,
            hypothesis=args.hypothesis,
            results=results,
            status=args.status,
            notes=args.notes or f"mode={args.mode},L{args.level},{args.edition},{args.lang}",
        )
        print(f"Appended row -> {REPO_ROOT / 'autoresearch' / 'results.tsv'}", flush=True)

    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Black-Box Skydive-Arena AutoResearch Evaluator")
    ap.add_argument("--tasks", default="dev5", help="Comma-separated tasks, 'dev5', or 'all'")
    ap.add_argument("--mode", default="ladder", choices=["ladder", "single"], help="ladder (L1-L5) or single")
    ap.add_argument("--level", type=int, default=1, help="Starting level (1-5)")
    ap.add_argument("--edition", default="advanced", choices=["advanced", "classic"])
    ap.add_argument("--lang", default="zh", choices=["zh", "en"])
    ap.add_argument("--timeout-s", type=float, default=320.0, help="Wall-clock timeout per task in seconds")
    ap.add_argument("--max-steps", type=int, default=240, help="max_steps_per_task for long ladder runs")
    ap.add_argument("--s1-model", default="", help="Override fast System 1 model")
    ap.add_argument("--s2-model", default="", help="Override slow System 2 model (heterogeneous dual-brain)")
    ap.add_argument("--reflect-mode", default="", help="Override reflect_mode (always|smart)")
    ap.add_argument("--async-reflect", action="store_true", help="Enable RUA async non-blocking System 2")
    ap.add_argument("--exp-id", default="dev", help="Experiment ID (e.g. exp000)")
    ap.add_argument("--hypothesis", default="baseline", help="Short hypothesis tag")
    ap.add_argument("--status", default="BASELINE", help="Ledger status (BASELINE|KEEP|REVERT|SCREEN)")
    ap.add_argument("--notes", default="", help="Extra ledger notes")
    ap.add_argument("--append-tsv", action="store_true", help="Append result row to autoresearch/results.tsv")
    ap.add_argument("--verbose", action="store_true", help="Print live actions, ASR, and reflections")
    args = ap.parse_args()
    raise SystemExit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
