"""Unit tests for RUA Dual-Brain (H1), Audio-Onset Frame Ring Buffer (H2), and Visual-Stagnation Cycle Detection (H3)."""
from __future__ import annotations

import asyncio
import io
import json
import time

from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from PIL import Image

from skydive_agent.agent.reflector import BlackboardState, parse_blackboard_json
from skydive_agent.agent.runtime import SkyDiveRuntime, _is_urgent_interrupt_partial, _needs_onset_visual_timeline
from skydive_agent.config import AppConfig, LLMConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult, UnifiedDualModeLLM
from skydive_agent.types import ScreenFrame


def _solid_frame(color: tuple[int, int, int], *, seq: int, ts: float, size: tuple[int, int] = (800, 475)) -> ScreenFrame:
    im = Image.new("RGB", size, color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=60)
    return ScreenFrame(jpeg_bytes=buf.getvalue(), width=size[0], height=size[1], seq=seq, ts=ts)


def test_heterogeneous_reflect_model_routing():
    cfg = LLMConfig(
        dialect="deepseek",
        base_url="http://127.0.0.1:8000/v1",
        model="deepseek-v4-flash",
        reflect_model="gpt-6.1-terra",
    )
    llm = UnifiedDualModeLLM(cfg)
    fast_p = llm.build_fast_action_payload([{"role": "user", "content": "click"}])
    slow_p = llm.build_low_reflect_payload([{"role": "user", "content": "reflect"}])
    assert fast_p["model"] == "deepseek-v4-flash"
    assert slow_p["model"] == "gpt-6.1-terra"
    assert fast_p["reasoning_effort"] == "none"
    assert slow_p["reasoning_effort"] == "low"


def test_audio_onset_timeline_extracts_before_onset_and_after(tmp_path):
    cfg = AppConfig()
    cfg.agent.dry_run = True
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False
    rt = SkyDiveRuntime(cfg, history=HistoryStore(tmp_path, session_id="t_ring"))

    t0 = time.time() - 4.0
    # Simulate 4 distinct slides (red -> green -> blue -> yellow) changing every 1.0s
    colors = [(220, 30, 30), (30, 210, 40), (30, 50, 230), (235, 220, 30)]
    seq = 0
    for idx, col in enumerate(colors):
        for sub in range(4):
            seq += 1
            rt.record_ring_frame(_solid_frame(col, seq=seq, ts=t0 + idx * 1.0 + sub * 0.2))

    # Speech onset happened during slide #2 (blue, at t0 + 2.15s)
    onset = t0 + 2.15
    tl = rt.extract_onset_timeline(onset, max_before=2, max_after=1)
    labels = [lbl for _, lbl, _ in tl]
    assert len(tl) == 4  # -2 (red), -1 (green), 0 (blue anchor), +1 (yellow)
    assert any("2 visual transition(s) BEFORE" in l for l in labels)
    assert any("1 visual transition(s) BEFORE" in l for l in labels)
    assert any("AT EXACT VOICE ONSET" in l for l in labels)
    assert any("1 visual transition(s) AFTER" in l for l in labels)
    # Timecode header banner adds 28px above the compact timeline thumbnail
    assert tl[0][2].height > 0 and len(tl[0][2].jpeg_bytes) > 100

    # Static screen should return empty timeline (zero overhead!)
    rt2 = SkyDiveRuntime(cfg, history=HistoryStore(tmp_path, session_id="t_static"))
    for k in range(8):
        rt2.record_ring_frame(_solid_frame((100, 100, 100), seq=k + 1, ts=t0 + k * 0.3))
    assert rt2.extract_onset_timeline(t0 + 1.0) == []


def test_blackboard_epoch_and_frame_cas_formatting():
    bb = parse_blackboard_json(
        json.dumps({
            "world_state": "Target is phone number on lane 2",
            "active_subgoal": "Hold mask over white card",
            "constraints": ["Avoid public coupon", "Release on 'show all'"],
            "correction": "Move slightly right to 620 310",
            "task_completed": False,
        }),
        base_frame_seq=10,
        plan_epoch=3,
    )
    assert isinstance(bb, BlackboardState)
    fresh_txt = bb.format_for_fast(current_frame_seq=14, stale_delta=8)
    assert "Immediate course correction" in fresh_txt
    stale_txt = bb.format_for_fast(current_frame_seq=25, stale_delta=8)
    assert "re-ground any pixel coordinates" in stale_txt
    assert "Avoid public coupon" in stale_txt


def test_non_destructive_mid_task_voice_injection(tmp_path):
    """Voice arriving mid-task must NOT cancel or overwrite the running top-level goal."""
    async def run():
        cfg = AppConfig()
        cfg.agent.dry_run = True
        cfg.agent.non_blocking_live_audio = True
        cfg.agent.async_reflect = False
        cfg.context.persistent_desktop_memory = False
        cfg.context.restore_recent_memory = False

        calls = 0

        def handler(req: httpx.Request) -> httpx.Response:
            nonlocal calls
            if req.method == "GET":
                return httpx.Response(404)
            calls += 1
            body = json.loads(req.content.decode())
            if body.get("stream"):
                cmd = "wait 400\n" if calls == 1 else 'done "heard voice"\n'
                sse = f'data: {{"choices":[{{"delta":{{"content":{json.dumps(cmd)}}}}}]}}\n\ndata: [DONE]\n\n'
                return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'}}]},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
            llm = UnifiedDualModeLLM(cfg.llm, http_client=hc)
            rt = SkyDiveRuntime(cfg, llm=llm, history=HistoryStore(tmp_path, session_id="t_voice"))
            rt.update_frame(_solid_frame((20, 20, 20), seq=1, ts=time.time()).jpeg_bytes, 800, 475)
            await rt.submit_text("Keep monitoring and pressing Enter", source="text", wait=False)
            await asyncio.sleep(0.05)
            assert rt._state == "running"
            orig_goal = rt._current_goal
            await rt.on_live_audio_event("speech_final", text="别停继续打印", onset_ts=time.time() - 0.5)
            # Goal must remain intact (NOT overwritten with '别停继续打印'!)
            assert rt._current_goal == orig_goal
            res = await rt._active_task
            assert res["goal"] == "Keep monitoring and pressing Enter"
            await rt.aclose()

    asyncio.run(run())


def test_two_tier_urgent_partial_classifier():
    assert _is_urgent_interrupt_partial("下一") is False
    assert _is_urgent_interrupt_partial("不要停继续打印") is False
    assert _is_urgent_interrupt_partial("小诺别停继续") is False
    assert _is_urgent_interrupt_partial("don't stop printing") is False
    assert _is_urgent_interrupt_partial("小诺马上停下") is True
    assert _is_urgent_interrupt_partial("请马上暂停") is True
    assert _is_urgent_interrupt_partial("Nova stop now") is True


def test_deictic_timeline_gate():
    assert _needs_onset_visual_timeline("上一张帮我留下来") is True
    assert _needs_onset_visual_timeline("就这张帮我收藏一下") is True
    assert _needs_onset_visual_timeline("save the previous slide") is True
    assert _needs_onset_visual_timeline("小诺别停继续打印") is False
    assert _needs_onset_visual_timeline("小诺马上停下来") is False
    assert _needs_onset_visual_timeline("Nova stop now") is False


def test_visual_servo_tracks_moving_card_and_ignores_static():
    from PIL import ImageDraw
    from skydive_agent.agent.visual_servo import VisualServoTracker

    def make_scene(cx: int, cy: int, *, occlude: bool = False) -> bytes:
        im = Image.new("RGB", (800, 475), (20, 32, 48))
        d = ImageDraw.Draw(im)
        # Colored card with white interior strip
        d.rounded_rectangle((cx - 85, cy - 38, cx + 85, cy + 38), radius=10, fill=(210, 175, 250))
        d.rectangle((cx - 60, cy - 10, cx + 60, cy + 20), fill=(255, 255, 255))
        if occlude:
            # Mosaic overlay covering central strip while leaving top/bottom card border visible
            d.rectangle((cx - 70, cy - 16, cx + 70, cy + 22), fill=(65, 72, 84))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=65)
        return buf.getvalue()

    tracker = VisualServoTracker(scale=4)
    t0 = 100.0
    f0 = make_scene(300, 220)
    # Static scene must NOT lock when require_local_motion=True
    assert tracker.lock(f0, 300, 220, t0 + 0.25, prev_jpeg=f0, prev_ts=t0, require_local_motion=True) is False
    assert tracker.active is False

    # Moving scene locks cleanly and tracks through central mosaic occlusion!
    f1 = make_scene(328, 220)
    assert tracker.lock(f1, 328, 220, t0 + 0.25, prev_jpeg=f0, prev_ts=t0, require_local_motion=True) is True
    assert tracker.active is True
    assert tracker.vx > 50.0

    f2 = make_scene(360, 224, occlude=True)
    upd = tracker.update(f2, t0 + 0.45)
    assert upd is not None
    assert abs(upd.x - 360) <= 12
    assert abs(upd.y - 224) <= 12
    tracker.disengage()
    assert tracker.active is False


def test_speculative_vision_pipeline_promotes_wait_and_discards_on_action(tmp_path: Path):
    """Multi-stage speculative pipeline overlaps read-only visual probes during `wait` and cancels cleanly on actions."""
    from skydive_agent.actions.executor import DryRunExecutor
    from skydive_agent.audio.asr import MockASR

    class _PipelinedMockLLM:
        def __init__(self) -> None:
            self.last_usage: dict[str, Any] = {}
            self.last_ttft_ms: float | None = 50.0
            self.calls: int = 0
            self.max_concurrent: int = 0
            self._in_flight: int = 0

        async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
            self.calls += 1
            idx = self.calls
            self._in_flight += 1
            self.max_concurrent = max(self.max_concurrent, self._in_flight)
            try:
                await asyncio.sleep(0.28 if idx in (2, 3) else 0.03)
                if idx <= 3:
                    yield "wait 150\n"
                elif idx == 4:
                    yield "press 1\n"
                else:
                    yield 'done "ok"\n'
            finally:
                self._in_flight -= 1

        async def reflect_low_thinking(
            self,
            messages: list[dict[str, Any]],
            *,
            reasoning_effort_override: str | None = None,
        ) -> LLMCallResult:
            return LLMCallResult(
                content='{"task_completed": true, "should_continue": false, "next_action_plan": ""}',
                elapsed_ms=5.0,
            )

        async def aclose(self) -> None:
            return None

    async def _run() -> None:
        cfg = AppConfig()
        cfg.context.runs_dir = str(tmp_path / "runs")
        cfg.agent.dry_run = True
        cfg.agent.auto_capture_screen = False
        cfg.agent.wait_coalesce_ms = 0
        cfg.agent.speculative_vision_pipeline = True
        cfg.agent.speculative_pipeline_delay_ms = 150
        cfg.agent.speculative_pipeline_depth = 2
        cfg.agent.async_reflect = True

        colors = [(20, 20, 20), (200, 30, 30), (30, 200, 30), (30, 30, 200), (220, 220, 40), (220, 40, 220)]
        idx_box = {"i": 0}

        def _make_fr(seq: int) -> ScreenFrame:
            c = colors[idx_box["i"] % len(colors)]
            idx_box["i"] += 1
            return _solid_frame(c, seq=seq, ts=time.time(), size=(320, 180))

        llm = _PipelinedMockLLM()
        rt = SkyDiveRuntime(
            cfg,
            llm=llm,
            asr=MockASR(),
            executor=DryRunExecutor(),
            frame_provider=_make_fr,
            fresh_frame_provider=_make_fr,
        )
        rt.record_ring_frame(_make_fr(1))
        rt.record_ring_frame(_make_fr(2))
        rt.record_ring_frame(_make_fr(3))

        async def _feed_frames() -> None:
            for k in range(2, 16):
                await asyncio.sleep(0.08)
                rt.record_ring_frame(_make_fr(k))

        feeder = asyncio.create_task(_feed_frames())
        try:
            res = await rt.submit_text("Watch live visual cues", source="text", wait=True)
        finally:
            feeder.cancel()
            await asyncio.gather(feeder, return_exceptions=True)
        assert res["status"] == "completed"
        assert llm.max_concurrent >= 2  # True overlapped speculative execution occurred!
        # Verify press 1 executed exactly once (no double-action from speculative probes)
        presses = [
            a["raw"]
            for st in res["steps"]
            for a in st["actions"]
            if a.get("verb") == "press"
        ]
        assert presses == ["press 1"]
        await rt.aclose()

    asyncio.run(_run())


def test_continuous_stream_gate_and_negated_speech_non_interrupt(tmp_path: Path):
    """Speculative pipeline activates ONLY on continuous visual motion without recent speech,
    and negated continuation speech ('不要停继续') logs context without triggering emergency cancel."""
    from skydive_agent.actions.executor import DryRunExecutor
    from skydive_agent.audio.asr import MockASR

    async def _run() -> None:
        cfg = AppConfig()
        cfg.context.runs_dir = str(tmp_path / "runs")
        cfg.agent.dry_run = True
        cfg.agent.auto_capture_screen = False
        rt = SkyDiveRuntime(cfg, asr=MockASR(), executor=DryRunExecutor())

        # Static slideshow frames (no consecutive diff) -> NOT a continuous video stream
        t0 = time.time()
        f_same = _solid_frame((40, 40, 40), seq=1, ts=t0, size=(320, 180))
        rt.record_ring_frame(f_same)
        rt.record_ring_frame(ScreenFrame(jpeg_bytes=f_same.jpeg_bytes, width=320, height=180, seq=2, ts=t0 + 0.2))
        rt.record_ring_frame(ScreenFrame(jpeg_bytes=f_same.jpeg_bytes, width=320, height=180, seq=3, ts=t0 + 0.4))
        assert rt._is_continuous_visual_stream() is False

        # 3 rapidly changing distinct frames -> continuous visual stream!
        rt.record_ring_frame(_solid_frame((200, 30, 30), seq=4, ts=t0 + 0.5, size=(320, 180)))
        rt.record_ring_frame(_solid_frame((30, 200, 30), seq=5, ts=t0 + 0.65, size=(320, 180)))
        rt.record_ring_frame(_solid_frame((30, 30, 200), seq=6, ts=t0 + 0.8, size=(320, 180)))
        assert rt._is_continuous_visual_stream() is True

        # Live speech disables continuous video pipelining AND negated continuation speech does not set cancel event
        rt._state = "running"
        rt._active_task = asyncio.create_task(asyncio.sleep(10.0))
        try:
            await rt.on_live_audio_event("speech_start", onset_ts=t0 + 0.9)
            assert rt._is_continuous_visual_stream() is False
            rt._live_speech_event.clear()
            await rt.on_live_audio_event("speech_final", text="小诺别停继续打印", onset_ts=t0 + 0.9)
            assert rt._live_speech_event.is_set() is False
            assert any("小诺别停继续打印" in n for n in rt._live_stream_notes)

            # Real urgent stop speech MUST still set the emergency interrupt event immediately!
            await rt.on_live_audio_event("speech_final", text="小诺马上停下来", onset_ts=t0 + 1.1)
            assert rt._live_speech_event.is_set() is True
        finally:
            rt._active_task.cancel()
            await asyncio.gather(rt._active_task, return_exceptions=True)
            rt._active_task = None
            rt._state = "idle"
            await rt.aclose()

    asyncio.run(_run())


def test_desktop_lock_screen_silence_and_filler_filter(monkeypatch):
    """Desktop session suppresses ambient noise fillers and skips VAD/watch while macOS screen is locked."""
    from skydive_agent.api import skydive_session as sess_mod

    assert sess_mod._is_voice_filler("Mm.") is True
    assert sess_mod._is_voice_filler("Well.") is True
    assert sess_mod._is_voice_filler("So.") is True
    assert sess_mod._is_voice_filler("嗯嗯。") is True
    assert sess_mod._is_voice_filler("打开飞书") is False

    # Verify lock-screen helper respects cache and Quartz mock cleanly
    monkeypatch.setattr(sess_mod, "_LOCK_CACHE_TS", 0.0)
    monkeypatch.setattr(sess_mod, "_LOCK_CACHE_VAL", False)
    if sess_mod.sys.platform == "darwin":
        import Quartz

        monkeypatch.setattr(Quartz, "CGSessionCopyCurrentDictionary", lambda: {"CGSSessionScreenIsLocked": True})
        assert sess_mod.is_macos_screen_locked(ttl_s=0.0) is True
        monkeypatch.setattr(Quartz, "CGSessionCopyCurrentDictionary", lambda: {"CGSSessionScreenIsLocked": False})
        assert sess_mod.is_macos_screen_locked(ttl_s=0.0) is False
