"""Unit tests for RUA Dual-Brain (H1), Audio-Onset Frame Ring Buffer (H2), and Visual-Stagnation Cycle Detection (H3)."""
from __future__ import annotations

import asyncio
import io
import json
import time

import httpx
from PIL import Image

from skydive_agent.agent.reflector import BlackboardState, parse_blackboard_json
from skydive_agent.agent.runtime import SkyDiveRuntime, _is_urgent_interrupt_partial, _needs_onset_visual_timeline
from skydive_agent.config import AppConfig, LLMConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import UnifiedDualModeLLM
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
