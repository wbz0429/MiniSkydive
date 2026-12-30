"""Regression tests for the 4 desktop A2A latency & reliability bottlenecks:

1. Double-pipe `<｜｜DSML｜｜>` and malformed attribute/hybrid-param outputs from DeepSeek v4.1.
2. Fast-brain vs Slow-brain (`LOW_THINK_REFLECT`) coordinate-space split (`800x519` vs `1024x665`).
3. Fast-action first-token (`TTFT`) short timeout & fresh-connection retry against 20s wedged workers.
4. Visibility-aware `/console` screenshot polling + short-TTL native screenshot cache + recursive `osascript` AX guard.
"""
from __future__ import annotations

import asyncio
import glob
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image
from starlette.testclient import TestClient

from skydive_agent.actions.bash_tool import run_safe_bash
from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.actions.parser import LineActionParser
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.console_ui import CONSOLE_HTML
from skydive_agent.api.server import create_app
from skydive_agent.config import AppConfig, LLMConfig, load_config
from skydive_agent.llm.client import LLMCallResult, UnifiedDualModeLLM
from skydive_agent.types import ScreenFrame


def _parse_stream(raw_text: str):
    p = LineActionParser()
    cmds = p.feed(raw_text)
    cmds.extend(p.flush())
    return cmds


def _make_jpeg_frame(width: int = 1024, height: int = 665, seq: int = 1) -> ScreenFrame:
    img = Image.new("RGB", (width, height), (36, 48, 64))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=60)
    return ScreenFrame(jpeg_bytes=buf.getvalue(), width=width, height=height, seq=seq, ts=time.time())


def test_double_pipe_and_malformed_dsml_variants_parse_cleanly() -> None:
    cases: list[tuple[str, str, dict[str, Any]]] = [
        # 1. Double-pipe string="true" invoke closed by </｜｜DSML｜｜ parameter>
        (
            '<｜｜DSML｜｜ calls>\n'
            '<｜｜DSML｜｜ invoke name="done" string="true">已在「王彬竹」单聊发送消息。</｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ invoke>\n'
            '</｜｜DSML｜｜ calls>',
            "done",
            {"text": "已在「王彬竹」单聊发送消息。"},
        ),
        # 2. Double-pipe escalate WITHOUT </｜｜DSML｜｜ invoke> closing tag
        (
            '<｜｜DSML｜｜ calls>\n'
            '<｜｜DSML｜｜ invoke name="escalate" string="true">"滚动无效，请检查前台窗口"</｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ calls>',
            "escalate",
            {"text": "滚动无效，请检查前台窗口"},
        ),
        # 3. Unclosed name="verb args</｜｜DSML｜｜ parameter>
        (
            '<｜｜DSML｜｜ calls>\n'
            '<｜｜DSML｜｜ invoke name="scroll 600 260 0 600</｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ invoke>\n'
            '</｜｜DSML｜｜ calls>',
            "scroll",
            {"x": 600, "y": 260, "dx": 0, "dy": 600},
        ),
        # 4. Missing `<` before closing ｜｜DSML｜｜ parameter>
        (
            '<｜｜DSML｜｜ calls>\n'
            '<｜｜DSML｜｜ invoke name="click 400 20"｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ invoke>\n'
            '</｜｜DSML｜｜ calls>',
            "click",
            {"x": 400, "y": 20},
        ),
        # 5. Hybrid positional x y on invoke line + named DX / DY parameter lines
        (
            '<｜｜DSML｜｜ calls>\n'
            '<｜｜DSML｜｜ invoke name="scroll" string="false">600 260</｜｜DSML｜｜ parameter>\n'
            '<｜｜DSML｜｜ parameter name="DX" string="false">0</｜｜DSML｜｜ parameter>\n'
            '<｜｜DSML｜｜ parameter name="DY" string="false">-600</｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ invoke>\n'
            '</｜｜DSML｜｜ calls>',
            "scroll",
            {"x": 600, "y": 260, "dx": 0, "dy": -600},
        ),
        # 6. Classic multi-line named parameters with double fullwidth pipes
        (
            '<｜｜DSML｜｜ calls>\n'
            '<｜｜DSML｜｜ invoke name="click">\n'
            '<｜｜DSML｜｜ parameter name="x" string="false">120</｜｜DSML｜｜ parameter>\n'
            '<｜｜DSML｜｜ parameter name="y" string="false">145</｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ invoke>\n'
            '</｜｜DSML｜｜ calls>',
            "click",
            {"x": 120, "y": 145},
        ),
        # 7. Inline space-separated coords inside invoke body
        (
            '<｜｜DSML｜｜ calls>\n'
            '<｜｜DSML｜｜ invoke name="move" string="false">600 260</｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ invoke>\n'
            '</｜｜DSML｜｜ calls>',
            "move",
            {"x": 600, "y": 260},
        ),
        # 8. Hotkey stuffed in name="hotkey cmd+k"｜｜DSML｜｜ parameter>
        (
            '<｜｜DSML｜｜ calls>\n'
            '<｜｜DSML｜｜ invoke name="hotkey cmd+k"｜｜DSML｜｜ parameter>\n'
            '</｜｜DSML｜｜ invoke>\n'
            '</｜｜DSML｜｜ calls>',
            "hotkey",
            {"keys": ["cmd", "k"]},
        ),
    ]
    for raw, expected_verb, expected_sub_args in cases:
        cmds = _parse_stream(raw)
        assert len(cmds) == 1, f"Failed to parse DSML raw:\n{raw}\nGot: {cmds}"
        assert cmds[0].verb == expected_verb
        for k, v in expected_sub_args.items():
            assert cmds[0].args.get(k) == v, f"Mismatch for {k} in {cmds[0]} vs {expected_sub_args}"

    # Replay local historical runs/*/events.jsonl DSML turns if present in workspace
    repo_root = Path(__file__).resolve().parents[1]
    run_files = glob.glob(str(repo_root / "runs" / "*" / "events.jsonl"))
    if run_files:
        replayed = 0
        recovered = 0
        for ev_path in run_files:
            with open(ev_path, encoding="utf-8") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    ev = json.loads(ln)
                    if ev.get("kind") == "fast_action":
                        raw = (ev.get("raw") or "").strip()
                        if "DSML" in raw and not (ev.get("results") or []):
                            if "click X Y" in raw:
                                continue
                            replayed += 1
                            if _parse_stream(raw):
                                recovered += 1
        if replayed > 0:
            assert recovered == replayed, f"Recovered {recovered}/{replayed} historical DSML turns"


def test_fast_and_slow_brain_share_identical_coordinate_grid(tmp_path: Path) -> None:
    repo_cfg_path = Path(__file__).resolve().parents[1] / "config.toml"
    before_env = set(os.environ.keys())
    try:
        prod_cfg = load_config(repo_cfg_path)
    finally:
        for added_k in set(os.environ.keys()) - before_env:
            os.environ.pop(added_k, None)
    assert prod_cfg.agent.model_frame_max_edge in (0, prod_cfg.agent.watch_max_edge), (
        f"config.toml must not split watch_max_edge={prod_cfg.agent.watch_max_edge} "
        f"and model_frame_max_edge={prod_cfg.agent.model_frame_max_edge}"
    )

    # Even when model_frame_max_edge < watch_max_edge is explicitly set, BOTH Fast and Slow brains
    # and the post-reflection _res_note MUST receive the exact same downscaled WxH image!
    seen_fast_dims: list[tuple[int, int]] = []
    seen_fast_texts: list[str] = []
    seen_reflect_dims: list[tuple[int, int]] = []

    def _extract_last_img_dims(messages: list[dict[str, Any]]) -> tuple[int, int] | None:
        import base64

        for msg in reversed(messages):
            content = msg.get("content")
            if isinstance(content, list):
                for part in reversed(content):
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        url = part.get("image_url", {}).get("url", "")
                        if "," in url:
                            raw_b = base64.b64decode(url.split(",", 1)[1])
                            with Image.open(io.BytesIO(raw_b)) as im:
                                return im.size
        return None

    class _RecordingLLM:
        def __init__(self) -> None:
            self.last_usage: dict[str, int] = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
            self.last_ttft_ms: float | None = 12.0
            self._fast_calls = 0
            self._reflect_calls = 0

        async def stream_fast_action(self, messages: list[dict[str, Any]]):
            self._fast_calls += 1
            dims = _extract_last_img_dims(messages)
            if dims:
                seen_fast_dims.append(dims)
            last_user = next(
                (
                    " ".join(p.get("text", "") for p in m["content"] if isinstance(p, dict) and p.get("type") == "text")
                    for m in reversed(messages)
                    if m.get("role") == "user" and isinstance(m.get("content"), list)
                ),
                "",
            )
            seen_fast_texts.append(last_user)
            if self._fast_calls == 1:
                yield 'click 400 260\nescalate "verify coordinate alignment"\n'
            else:
                yield 'done "aligned"\n'

        async def reflect_low_thinking(self, messages: list[dict[str, Any]], **_kw: Any) -> LLMCallResult:
            self._reflect_calls += 1
            dims = _extract_last_img_dims(messages)
            if dims:
                seen_reflect_dims.append(dims)
            if self._reflect_calls == 1:
                return LLMCallResult(
                    content='{"task_completed": false, "should_continue": true, "next_action_plan": "Finish now"}',
                    reasoning_content="",
                    usage=self.last_usage,
                    elapsed_ms=15.0,
                )
            return LLMCallResult(
                content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}',
                reasoning_content="",
                usage=self.last_usage,
                elapsed_ms=15.0,
            )

        async def aclose(self) -> None:
            return None

    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.context.persistent_desktop_memory = False
    cfg.agent.watch_max_edge = 1024
    cfg.agent.model_frame_max_edge = 800
    cfg.agent.post_action_settle_ms = 0
    cfg.agent.auto_capture_screen = True
    cfg.agent.reflect_mode = "always"

    seq_counter = 0

    def _provider(_next_seq: int) -> ScreenFrame:
        nonlocal seq_counter
        seq_counter += 1
        return _make_jpeg_frame(1024, 665, seq=seq_counter)

    rt = SkyDiveRuntime(cfg, llm=_RecordingLLM(), executor=DryRunExecutor(), frame_provider=_provider)
    res = asyncio.run(rt.submit_text("click target and finish", wait=True))
    assert res["status"] == "completed"
    assert seen_fast_dims and seen_reflect_dims
    assert seen_fast_dims[0] == (800, 519)
    assert seen_reflect_dims[0] == (800, 519), (
        f"Slow brain saw {seen_reflect_dims[0]} while Fast brain saw {seen_fast_dims[0]}"
    )
    assert "800x519" in seen_fast_texts[-1]
    assert "1024x665" not in seen_fast_texts[-1]


def test_fast_action_ttft_timeout_retries_stalled_stream_quickly() -> None:
    attempts = 0
    retry_conn_header = ""

    class _SlowThenFastStream(httpx.AsyncByteStream):
        def __init__(self, attempt_no: int) -> None:
            self.attempt_no = attempt_no

        async def __aiter__(self):
            if self.attempt_no == 1:
                await asyncio.sleep(5.0)
                yield b'data: {"choices":[{"delta":{"content":"noop\\n"}}]}\n\ndata: [DONE]\n\n'
            else:
                yield b'data: {"choices":[{"delta":{"content":"done \\"fast_retry_ok\\"\\n"}}]}\n\ndata: [DONE]\n\n'

        async def aclose(self) -> None:
            return None

    async def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts, retry_conn_header
        if request.url.path.endswith("/_dedup_health"):
            return httpx.Response(404)
        attempts += 1
        if attempts == 2:
            retry_conn_header = request.headers.get("connection", "")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_SlowThenFastStream(attempts))

    async def _run() -> tuple[str, float]:
        transport = httpx.MockTransport(_handler)
        async with httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(30.0)) as http_client:
            llm_cfg = LLMConfig(
                base_url="http://mock-maas.local/v1",
                model="deepseek-v4-1-flash-1214",
                timeout_s=30.0,
                fast_ttft_timeout_s=0.25,
            )
            llm = UnifiedDualModeLLM(llm_cfg, http_client=http_client)
            t0 = time.perf_counter()
            chunks: list[str] = []
            async for ch in llm.stream_fast_action([{"role": "user", "content": "hi"}]):
                chunks.append(ch)
            return "".join(chunks), time.perf_counter() - t0

    out, elapsed = asyncio.run(_run())
    assert attempts == 2
    assert "fast_retry_ok" in out
    assert elapsed < 1.2, f"Expected fast TTFT hedge <1.2s, took {elapsed:.2f}s"
    assert retry_conn_header.lower() == "close"


def test_console_visibility_polling_cache_and_osascript_entire_contents_guard(tmp_path: Path) -> None:
    # 1. Console UI must pause polling when tab is hidden and avoid hardcoded 450ms unconditional loop
    assert "document.hidden" in CONSOLE_HTML
    assert "setInterval(refreshScreen, 450);" not in CONSOLE_HTML

    # 2. /v1/device/screenshot.jpg must short-TTL cache back-to-back native captures
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.context.persistent_desktop_memory = False
    rt = SkyDiveRuntime(cfg, executor=DryRunExecutor())
    capture_calls = 0

    def _fake_capture(*, max_edge: int = 1024, jpeg_quality: int = 58, seq: int = 0) -> ScreenFrame:
        nonlocal capture_calls
        capture_calls += 1
        return _make_jpeg_frame(800, 500, seq=seq)

    rt._capture_native_screen = _fake_capture  # type: ignore[method-assign]
    app = create_app(cfg, runtime=rt)
    with TestClient(app) as client:
        r1 = client.get("/v1/device/screenshot.jpg?t=1")
        r2 = client.get("/v1/device/screenshot.jpg?t=2")
        assert r1.status_code == 200 and r2.status_code == 200
        assert capture_calls == 1, f"Expected 1 cached capture for back-to-back requests, got {capture_calls}"

    # 3. Recursive AppleScript AX tree walks (`entire contents` / recursive `UI elements` traversal)
    #    must be fast-blocked with an immediate actionable hint instead of stalling Electron for 8-30s
    slow_applescript = (
        'osascript -e \'tell application "System Events" to get entire contents of window 1 of process "Feishu"\''
    )
    t0 = time.perf_counter()
    res = asyncio.run(run_safe_bash(slow_applescript, cwd=tmp_path, timeout_s=12.0))
    assert (time.perf_counter() - t0) < 0.2
    assert res.blocked is True
    assert "entire contents" in res.block_reason.lower() or "screenshot" in res.block_reason.lower()
