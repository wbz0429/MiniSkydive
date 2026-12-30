"""7x24 always-on streaming runtime with:
a) No-CoT fast streaming model -> actions execute IMMEDIATELY line-by-line while tokens are still streaming.
b) Post-action low-thinking model -> strict JSON deciding `task_completed`, `should_continue`, and `next_action_plan`.
c) Shared 32K KV-cache memory (immutable system prompt + append-only timestamped screenshots/actions)
   + persistent `history.txt` & `frames/` archive.
"""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import inspect
import io
import math
import time
from typing import Any, Awaitable, Callable

from PIL import Image, ImageDraw

from ..actions.bash_tool import parse_bash_directive, run_safe_bash
from ..actions.executor import (
    ActionExecutor,
    DryRunExecutor,
    MacOSExecutor,
    _catmull_rom_smooth,
    capture_macos_screen,
    capture_platform_screen,
    check_macos_permissions,
    check_platform_permissions,
    make_platform_executor,
    normalize_device_target,
)
from ..actions.parser import LineActionParser, match_instant_clear, match_instant_partial_prep, parse_action_line
from ..audio.asr import FastASR, make_asr
from ..audio.vad import StreamingVAD, make_vad
from ..config import AppConfig
from ..context.history_store import HistoryStore, parse_recall_directive
from ..context.memory import SharedKVCacheMemory32K
from ..llm.client import DualModeLLM, UnifiedDualModeLLM
from ..types import ActionCommand, ActionResult, EngineEvent, ReflectionDecision, ScreenFrame, format_ts
from .prompts import build_system_prompt
from .reflector import BlackboardState, PostActionReflector
from .visual_servo import HoverServoUpdate, MultiObjectHoverTracker, VisualServoTracker

EventCallback = Callable[[EngineEvent], Awaitable[None] | None]
_OVERLAY_VERBS = frozenset({"pen", "marker", "label", "caption", "clear"})
_EARLY_PARTIAL_SAFE_VERBS = _OVERLAY_VERBS | frozenset({
    "say", "open_app", "open_url", "move", "click", "double_click", "scroll", "wait", "noop",
})
_FAST_OUTPUT = (
    "Emit ONE GUI command (or for rhythmic/cooldown-gated actions, timed cues, or moving-target tracking, "
    "a short interruptible 2–5 line motor chunk of `action`/`wait MS`/`action` or `mouse_down`/`move`), "
    "or stream screen overlay lines followed by done, "
    'or reply with `say "..."` + `done` (never output `noop` to a direct user request). No thinking or prose.'
)


@dataclass
class _SpeculativeVisionProbe:
    """In-flight read-only speculative visual probe overlapped with an active observation turn."""

    user_text: str
    frame: ScreenFrame
    messages: list[dict[str, Any]]
    queue: asyncio.Queue[str | None]
    task: asyncio.Task[None]
    started_at: float

_URGENT_PARTIAL_KEYWORDS = (
    "停", "暂停", "取消", "算了", "松手", "松开", "放开", "放行", "别动",
    "不用遮", "别遮", "挪开", "换遮", "改遮",
    "stop", "halt", "cancel", "release", "let go", "uncover", "hold on", "show all", "show everything",
)
_NEGATED_STOP_PHRASES = (
    "别停", "不要停", "不用停", "没叫", "不是叫你", "不停", "继续",
    "don't stop", "do not stop", "not stop", "keep going", "keep printing",
)


_DEICTIC_TIMELINE_MARKERS = (
    "这张", "那张", "上一", "下一", "前两", "后两", "往前", "往后", "张", "页", "幅",
    "留下来", "收藏", "刚才", "刚刚", "这个", "那个", "改回", "原来", "之前", "前面", "后面", "倒回",
    "this one", "that one", "previous", "next one", "two back", "earlier", "just now", "last slide",
    "before that", "after that", "go back", "revert", "original", "photo", "picture", "image", "slide",
)


def _needs_onset_visual_timeline(text: str) -> bool:
    """True when speech contains a temporal/deictic reference to visual history around voice onset.

    Prevents attaching 4–5 historical timeline images on pure verbal control commands ('stop now',
    'keep printing'), slashing TTFT by ~450ms while preserving 100% audiovisual grounding for
    deictic/temporal visual references ('that one', 'previous', 'two back', 'that slide').
    """
    t = text.strip().lower()
    return any(m in t for m in _DEICTIC_TIMELINE_MARKERS)


def _is_urgent_interrupt_partial(text: str) -> bool:
    """True only when a streaming partial utterance looks like an un-negated urgent stop/switch cue.

    Prevents 2-character syllables or negated phrases ('不要停', '下一站') from thrashing active
    motor chunks while still enabling 300ms-earlier barge-in on real interrupts ('小诺马上停下').
    """
    t = text.strip().lower()
    if len(t.strip("。，！？,.!?…~～、 ")) < 4:
        return False
    if any(neg in t for neg in _NEGATED_STOP_PHRASES):
        return False
    return any(kw in t for kw in _URGENT_PARTIAL_KEYWORDS)


class SkyDiveRuntime:
    def __init__(
        self,
        cfg: AppConfig | None = None,
        *,
        llm: DualModeLLM | None = None,
        asr: FastASR | None = None,
        executor: ActionExecutor | None = None,
        history: HistoryStore | None = None,
        frame_provider: Callable[[int], ScreenFrame] | None = None,
        fresh_frame_provider: Callable[[int], ScreenFrame | Awaitable[ScreenFrame] | None] | None = None,
    ):
        self.cfg = cfg or AppConfig()
        if history is not None:
            self.history: HistoryStore = history
        elif self.cfg.context.persistent_desktop_memory:
            self.history = HistoryStore(
                self.cfg.context.runs_dir,
                session_id=self.cfg.context.desktop_memory_id,
                include_legacy_sessions=True,
            )
        else:
            self.history = HistoryStore(self.cfg.context.runs_dir)
        self._owns_llm = llm is None
        self._owns_asr = asr is None
        self.llm: DualModeLLM = llm or UnifiedDualModeLLM(self.cfg.llm, session_id=self.history.session_id)
        self.asr: FastASR = asr or make_asr(self.cfg.asr)
        self._custom_executor = executor is not None
        self.executor: ActionExecutor = executor or self._build_default_executor()
        self.vad: StreamingVAD = make_vad(self.cfg.vad)
        self.memory = SharedKVCacheMemory32K(build_system_prompt(self._resolved_target()), self.cfg.context)
        self.reflector = PostActionReflector(self.llm)
        self._frame_provider = frame_provider
        self._fresh_frame_provider = fresh_frame_provider

        self._latest_frame: ScreenFrame | None = None
        self._initial_frame_recorded: bool = False
        self._frame_seq: int = getattr(self.history, "last_frame_seq", 0)
        if self.cfg.context.restore_recent_memory and hasattr(self.history, "build_startup_digest"):
            digest = self.history.build_startup_digest()
            if digest:
                self.memory.append_user(digest, frame=None, tag="prior_memory_digest")
                self.memory.append_assistant(
                    "Understood — prior persistent computer memory loaded.",
                    tag="prior_memory_ack",
                )
        self._subscribers: set[asyncio.Queue[EngineEvent]] = set()
        self._callbacks: list[EventCallback] = []

        self._active_task: asyncio.Task[dict[str, Any]] | None = None
        self._prefill_task: asyncio.Task[None] | None = None
        self._server_len_checked: bool = False
        self._current_goal: str | None = None
        self._state: str = "idle"
        self._cancel_event = asyncio.Event()
        self._resume_event = asyncio.Event()
        self._resume_event.set()  # set = running; cleared = soft-paused while user is speaking
        self._last_reflection: ReflectionDecision | None = None
        self._started_at = time.time()
        self._tasks_processed = 0
        self._user_request_count = 0
        self._active_watch_items: list[str] = []
        self.last_action_finished_at: float = 0.0
        self._pending_partial_text: str | None = None
        self._partial_requeue_task: asyncio.Task[Any] | None = None
        self._early_instant_history: set[str] = set()
        self._last_visual_seq_seen: int = -1
        self._live_stream_notes: list[str] = []
        self._live_stream_frames: list[ScreenFrame] = []
        self._live_stream_event = asyncio.Event()
        self._live_speech_event = asyncio.Event()
        # H2: Rolling timestamped frame ring buffer for audio-onset visual timeline grounding
        self._frame_ring: deque[ScreenFrame] = deque(maxlen=160)
        self._last_active_frame_push_m: float = 0.0
        self._last_watch_trigger_m: float = 0.0
        self._active_speech_onset_ts: float = 0.0
        self._pending_voice_timelines: list[tuple[str, float, list[tuple[float, str, ScreenFrame]]]] = []
        self._recent_voice_log: list[str] = []
        self._speech_utterance_id: int = 0
        self._current_utterance_partials: list[str] = []
        self._last_urgent_utterance_id: int = -1
        # H1: RUA Asynchronous Non-Blocking System 2 Blackboard + Epoch/Frame CAS
        self._blackboard: BlackboardState | None = None
        self._plan_epoch: int = 0
        self._async_reflect_task: asyncio.Task[Any] | None = None
        self._async_reflect_kind: str = ""
        self._async_reflect_last_step: int = 0
        self._async_reflect_dirty: bool = False
        self._final_speech_seq: int = 0
        self._last_speech_wall_m: float = 0.0
        # System-0 Cerebellar 8 Hz Visual Servoing Trackers (hold-drag + armed multi-object hover)
        self._servo = VisualServoTracker()
        self._mouse_button_held: bool = False
        self._servo_busy: bool = False
        self._hover_servo = MultiObjectHoverTracker()
        self._hover_servo_busy: bool = False
        self._hover_servo_completed_note: str = ""
        # Live fast-turn RTT telemetry (EMA in ms) for self-calibrated real-time anticipation
        self._ema_fast_ttft_ms: float = 0.0
        self._browser_cua_active: bool = False

    @property
    def session_id(self) -> str:
        return self.history.session_id

    @property
    def is_idle(self) -> bool:
        return self._state == "idle" and (self._active_task is None or self._active_task.done())

    @staticmethod
    def _annotate_pointer_marker(
        frame: ScreenFrame | None,
        step_results: list[ActionResult],
        *,
        coord_space: str = "pixel",
    ) -> tuple[ScreenFrame | None, tuple[int, int] | None]:
        """Draw a crisp red crosshair at the last pointer target and mirror desktop overlay ink strokes
        so closed-loop verification sees `OverlayPanel` drawings excluded from ScreenCaptureKit."""
        if frame is None:
            return None, None
        pt: tuple[int, int] | None = None
        for r in reversed(step_results):
            v = r.command.verb.lower()
            a = r.command.args
            if v in ("click", "double_click", "right_click", "move", "scroll") and "x" in a and "y" in a:
                pt = (int(a["x"]), int(a["y"]))
                break
            if v == "drag" and "x2" in a and "y2" in a:
                pt = (int(a["x2"]), int(a["y2"]))
                break
        ink_cmds = [r.command for r in step_results if r.ok and r.command.verb.lower() in ("circle", "ellipse", "stroke")]
        if pt is None and not ink_cmds:
            return frame, None
        try:
            with Image.open(io.BytesIO(frame.jpeg_bytes)) as raw_im:
                im = raw_im.convert("RGB")
                w, h = im.size
                draw = ImageDraw.Draw(im)

                def _map_xy(x: float, y: float) -> tuple[float, float]:
                    if coord_space == "pixel":
                        return (max(0.0, min(float(w - 1), float(x))), max(0.0, min(float(h - 1), float(y))))
                    return (
                        max(0.0, min(1000.0, float(x))) / 1000.0 * max(1, w - 1),
                        max(0.0, min(1000.0, float(y))) / 1000.0 * max(1, h - 1),
                    )

                for cmd in ink_cmds:
                    cv = cmd.verb.lower()
                    ca = cmd.args
                    if cv == "circle":
                        cx_f, cy_f = _map_xy(float(ca["cx"]), float(ca["cy"]))
                        rx_f, _ = _map_xy(float(ca["cx"]) + float(ca["r"]), float(ca["cy"]))
                        rad_f = max(2.0, abs(rx_f - cx_f))
                        segs = max(16, min(72, int(ca.get("segments", 36))))
                        pts = [(cx_f + rad_f * math.cos(2.0 * math.pi * i / segs), cy_f + rad_f * math.sin(2.0 * math.pi * i / segs)) for i in range(segs + 1)]
                        draw.line(pts, fill=(252, 199, 46), width=5)
                    elif cv == "ellipse":
                        cx_f, cy_f = _map_xy(float(ca["cx"]), float(ca["cy"]))
                        rx_f, _ = _map_xy(float(ca["cx"]) + float(ca["rx"]), float(ca["cy"]))
                        _, ry_f = _map_xy(float(ca["cx"]), float(ca["cy"]) + float(ca["ry"]))
                        rx_v, ry_v = max(2.0, abs(rx_f - cx_f)), max(2.0, abs(ry_f - cy_f))
                        ang = math.radians(float(ca.get("angle", 0.0)))
                        cs, sn = math.cos(ang), math.sin(ang)
                        segs = max(16, min(72, int(ca.get("segments", 36))))
                        pts = []
                        for i in range(segs + 1):
                            th = 2.0 * math.pi * i / segs
                            lx, ly = rx_v * math.cos(th), ry_v * math.sin(th)
                            pts.append((cx_f + lx * cs - ly * sn, cy_f + lx * sn + ly * cs))
                        col = (46, 209, 122) if (cy_f > h * 0.56 and max(rx_v, ry_v) < min(w, h) * 0.11) else (245, 76, 138)
                        draw.line(pts, fill=col, width=5)
                    elif cv == "stroke":
                        raw_pts = [_map_xy(float(p[0]), float(p[1])) for p in (ca.get("points") or []) if len(p) >= 2]
                        smooth = _catmull_rom_smooth(raw_pts)
                        if len(smooth) >= 2:
                            dx = abs(raw_pts[-1][0] - raw_pts[0][0])
                            dy = raw_pts[-1][1] - raw_pts[0][1]
                            col = (46, 209, 122) if dy > max(40.0, dx * 1.1) else (56, 189, 248)
                            draw.line(smooth, fill=col, width=5)

                if pt is not None:
                    cx_i, cy_i = int(round(_map_xy(pt[0], pt[1])[0])), int(round(_map_xy(pt[0], pt[1])[1]))
                    rad = 14
                    draw.ellipse((cx_i - rad - 1, cy_i - rad - 1, cx_i + rad + 1, cy_i + rad + 1), outline=(255, 255, 255), width=2)
                    draw.ellipse((cx_i - rad, cy_i - rad, cx_i + rad, cy_i + rad), outline=(255, 32, 32), width=3)
                    draw.line((cx_i - rad - 7, cy_i, cx_i + rad + 7, cy_i), fill=(255, 32, 32), width=2)
                    draw.line((cx_i, cy_i - rad - 7, cx_i, cy_i + rad + 7), fill=(255, 32, 32), width=2)
                    draw.ellipse((cx_i - 3, cy_i - 3, cx_i + 3, cy_i + 3), fill=(255, 32, 32))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=65)
                return ScreenFrame(
                    jpeg_bytes=buf.getvalue(),
                    width=w,
                    height=h,
                    seq=frame.seq,
                    ts=frame.ts,
                    mime_type="image/jpeg",
                ), pt
        except Exception:
            return frame, pt

    @staticmethod
    def _downscale_frame(frame: ScreenFrame, max_edge: int, jpeg_quality: int = 65) -> ScreenFrame:
        if max_edge <= 0 or max(frame.width, frame.height) <= max_edge:
            return frame
        try:
            with Image.open(io.BytesIO(frame.jpeg_bytes)) as im:
                im = im.convert("RGB")
                w, h = im.size
                if max(w, h) <= max_edge:
                    return frame
                scale = max_edge / float(max(w, h))
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=jpeg_quality)
                return ScreenFrame(
                    jpeg_bytes=buf.getvalue(),
                    width=im.width,
                    height=im.height,
                    seq=frame.seq,
                    ts=frame.ts,
                    mime_type="image/jpeg",
                )
        except Exception:
            return frame

    # ----------------------------------------------------------------- events
    def subscribe(self) -> asyncio.Queue[EngineEvent]:
        q: asyncio.Queue[EngineEvent] = asyncio.Queue(maxsize=256)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[EngineEvent]) -> None:
        self._subscribers.discard(q)

    def on_event(self, cb: EventCallback) -> None:
        self._callbacks.append(cb)

    async def _emit(self, kind: str, **data: Any) -> None:
        ev = EngineEvent(kind, data)  # type: ignore[arg-type]
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(ev)
        for cb in list(self._callbacks):
            r = cb(ev)
            if asyncio.iscoroutine(r):
                await r

    # ------------------------------------------------------------------ state
    def status(self) -> dict[str, Any]:
        return {
            "state": self._state,
            "uptime_s": round(time.time() - self._started_at, 1),
            "session_id": self.history.session_id,
            "history_file": str(self.history.history_path),
            "current_goal": self._current_goal,
            "tasks_processed": self._tasks_processed,
            "has_frame": self._latest_frame is not None,
            "frame_seq": self._frame_seq,
            "dialect": self.cfg.llm.dialect,
            "model": self.cfg.llm.model,
            "llm_base_url": self.cfg.llm.base_url,
            "vad_backend": self.vad.backend_name,
            "asr_mode": self.cfg.asr.mode,
            "asr_endpoint": self.cfg.asr.endpoint,
            "asr_model": self.cfg.asr.model,
            "dry_run": self.cfg.agent.dry_run,
            "auto_capture_screen": self.cfg.agent.auto_capture_screen,
            "device_target": normalize_device_target(self.cfg.agent.device_target),
            "executor": type(self.executor).__name__,
            "browser_cua": {
                "enabled": bool(self.cfg.browser.enabled),
                "preset": self.cfg.browser.preset,
                "headless": bool(self.cfg.browser.headless),
                "active": bool(self._browser_cua_active),
            },
            "permissions": self._check_permissions(),
            "context": self.memory.stats(),
            "last_reflection": self._last_reflection.model_dump() if self._last_reflection else None,
        }

    def _resolved_target(self) -> str:
        return normalize_device_target(self.cfg.agent.device_target)

    def sync_target_prompt(self) -> bool:
        """Keep Message 0 aligned with the active resolved device target."""
        return self.memory.set_system_prompt(build_system_prompt(self._resolved_target()))

    def _build_default_executor(self) -> ActionExecutor:
        if self.cfg.agent.dry_run:
            return DryRunExecutor()
        target = self._resolved_target()
        if target == "macos":
            return MacOSExecutor(coord_space=self.cfg.agent.coord_space)
        return make_platform_executor(
            target=target,
            dry_run=False,
            coord_space=self.cfg.agent.coord_space,
            adb_serial=self.cfg.agent.adb_serial,
            adb_path=self.cfg.agent.adb_path,
        )

    def _check_permissions(self) -> dict[str, Any]:
        target = self._resolved_target()
        if target == "macos":
            return check_macos_permissions()
        return check_platform_permissions(
            target=target,
            adb_serial=self.cfg.agent.adb_serial,
            adb_path=self.cfg.agent.adb_path,
        )

    def _capture_native_screen(self, *, max_edge: int, jpeg_quality: int, seq: int) -> ScreenFrame:
        target = self._resolved_target()
        if target == "macos":
            return capture_macos_screen(max_edge=max_edge, jpeg_quality=jpeg_quality, seq=seq)
        return capture_platform_screen(
            target=target,
            max_edge=max_edge,
            jpeg_quality=jpeg_quality,
            seq=seq,
            adb_serial=self.cfg.agent.adb_serial,
            adb_path=self.cfg.agent.adb_path,
        )

    @property
    def latest_frame(self) -> ScreenFrame | None:
        return self._latest_frame

    def set_mode(self, *, dry_run: bool | None = None, auto_capture_screen: bool | None = None) -> dict[str, Any]:
        if dry_run is not None:
            self.cfg.agent.dry_run = bool(dry_run)
            if not self._custom_executor:
                self.executor = self._build_default_executor()
        if auto_capture_screen is not None:
            self.cfg.agent.auto_capture_screen = bool(auto_capture_screen)
        return {
            "dry_run": self.cfg.agent.dry_run,
            "auto_capture_screen": self.cfg.agent.auto_capture_screen,
            "executor": type(self.executor).__name__,
        }

    def capture_now(self, label: str = "manual_capture") -> ScreenFrame:
        if self._frame_provider is not None:
            self._frame_seq += 1
            f = self._frame_provider(self._frame_seq)
        else:
            self._frame_seq += 1
            f = self._capture_native_screen(
                max_edge=self.cfg.agent.watch_max_edge,
                jpeg_quality=self.cfg.agent.jpeg_quality,
                seq=self._frame_seq,
            )
        saved = self.history.save_frame(f, label=label)
        self._latest_frame = saved
        self._notify_frame_sync(saved, label)
        return saved

    def _notify_frame_sync(self, frame: ScreenFrame, label: str) -> None:
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(
                self._emit(
                    "frame.captured",
                    seq=frame.seq,
                    width=frame.width,
                    height=frame.height,
                    label=label,
                    saved_path=frame.saved_path,
                )
            )
        except RuntimeError:
            pass

    def update_frame(
        self,
        jpeg_bytes: bytes,
        width: int,
        height: int,
        *,
        mime_type: str = "image/jpeg",
        label: str = "screen",
    ) -> ScreenFrame:
        self._frame_seq += 1
        raw_frame = ScreenFrame(
            jpeg_bytes=jpeg_bytes,
            width=width,
            height=height,
            seq=self._frame_seq,
            mime_type=mime_type,
        )
        saved = self.history.save_frame(raw_frame, label=label)
        self._latest_frame = saved
        self._notify_frame_sync(saved, label)
        return saved

    def _capture_if_enabled(self, label: str) -> ScreenFrame | None:
        if self._frame_provider is not None:
            self._frame_seq += 1
            f = self._frame_provider(self._frame_seq)
            saved = self.history.save_frame(f, label=label)
            self._latest_frame = saved
            self._notify_frame_sync(saved, label)
            return saved
        if self.cfg.agent.auto_capture_screen:
            try:
                self._frame_seq += 1
                f = self._capture_native_screen(
                    max_edge=self.cfg.agent.watch_max_edge,
                    jpeg_quality=self.cfg.agent.jpeg_quality,
                    seq=self._frame_seq,
                )
                saved = self.history.save_frame(f, label=label)
                self._latest_frame = saved
                self._notify_frame_sync(saved, label)
                return saved
            except Exception:
                return self._latest_frame
        return self._latest_frame

    def _store_captured_frame(self, frame: ScreenFrame, label: str) -> ScreenFrame:
        """Sequence, archive, and publish a frame obtained from a pull/fresh capture source."""
        compact = self._prepare_model_frame(frame, max_edge=self.cfg.agent.model_frame_max_edge, jpeg_quality=55) or frame
        self._frame_seq += 1
        sequenced = ScreenFrame(
            jpeg_bytes=compact.jpeg_bytes,
            width=compact.width,
            height=compact.height,
            seq=self._frame_seq,
            ts=compact.ts,
            mime_type=compact.mime_type,
        )
        saved = self.history.save_frame(sequenced, label=label)
        self._latest_frame = saved
        self.record_ring_frame(saved)
        self._notify_frame_sync(saved, label)
        return saved

    async def _capture_post_action_frame(
        self,
        label: str,
        *,
        fresh_after: float,
    ) -> tuple[ScreenFrame | None, bool]:
        """Obtain a post-action confirmation frame that is guaranteed to postdate `fresh_after`.

        The streaming ScreenCaptureKit path can lag behind an action by up to ~2s (emission throttle,
        change-gated emit, heartbeat), and cached "latest frame" providers keep returning pre-action
        bytes/seq. Pulling a fresh frame (on-demand app capture, or waiting for a frame with a newer
        timestamp) prevents the model from verifying a toggle action against an old screenshot.
        Returns `(frame, is_fresh)` where `is_fresh=False` marks a timeout fallback.
        """
        if self._fresh_frame_provider is not None:
            try:
                cand = self._fresh_frame_provider(self._frame_seq + 1)
                if inspect.isawaitable(cand):
                    cand = await cand
                if cand is not None and cand.ts > fresh_after:
                    return self._store_captured_frame(cand, label), True
            except Exception as exc:
                print(f"[SCREEN] Fresh post-action capture failed ({label}): {exc}", flush=True)

        if self._frame_provider is not None:
            timeout_s = max(0.0, self.cfg.agent.post_action_fresh_timeout_ms / 1000.0)
            deadline = time.monotonic() + timeout_s
            last: ScreenFrame | None = None
            while True:
                try:
                    cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                except Exception:
                    cand = None
                if cand is not None:
                    last = cand
                    if cand.ts > fresh_after:
                        return self._store_captured_frame(cand, label), True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(0.04, remaining))
            if last is not None:
                return self._store_captured_frame(last, label), False

        if self.cfg.agent.auto_capture_screen:
            try:
                self._frame_seq += 1
                f = await asyncio.to_thread(
                    self._capture_native_screen,
                    max_edge=self.cfg.agent.watch_max_edge,
                    jpeg_quality=self.cfg.agent.jpeg_quality,
                    seq=self._frame_seq,
                )
                saved = self.history.save_frame(f, label=label)
                self._latest_frame = saved
                self._notify_frame_sync(saved, label)
                return saved, True
            except Exception:
                return self._latest_frame, False
        return self._latest_frame, True

    # ----------------------------------------------------------------- intake
    async def feed_audio_pcm(self, pcm16: bytes, sample_rate: int | None = None) -> list[dict[str, Any]]:
        rate = sample_rate or self.cfg.vad.sample_rate
        triggered: list[dict[str, Any]] = []
        for ev in self.vad.feed(pcm16):
            if ev.kind == "speech_start":
                await self._emit("vad.speech_start", duration_ms=round(ev.duration_ms, 1), prob=ev.speech_prob)
            elif ev.kind == "speech_end":
                await self._emit("vad.speech_end", duration_ms=round(ev.duration_ms, 1))
                try:
                    asr_ev = await self.asr.transcribe(ev.pcm, rate)
                except Exception as exc:
                    await self._emit("error", stage="asr", message=f"ASR failed ({self.cfg.asr.endpoint}): {exc}")
                    continue
                await self._emit("asr.final", text=asr_ev.text, elapsed_ms=round(asr_ev.elapsed_ms, 1))
                if asr_ev.text.strip():
                    info = await self.submit_text(asr_ev.text, source="voice", wait=False)
                    triggered.append({"text": asr_ev.text, **info})
        return triggered

    async def flush_audio(self, sample_rate: int | None = None) -> list[dict[str, Any]]:
        rate = sample_rate or self.cfg.vad.sample_rate
        triggered: list[dict[str, Any]] = []
        for ev in self.vad.flush():
            if ev.kind == "speech_end":
                await self._emit("vad.speech_end", duration_ms=round(ev.duration_ms, 1))
                try:
                    asr_ev = await self.asr.transcribe(ev.pcm, rate)
                except Exception as exc:
                    await self._emit("error", stage="asr", message=f"ASR failed ({self.cfg.asr.endpoint}): {exc}")
                    continue
                await self._emit("asr.final", text=asr_ev.text, elapsed_ms=round(asr_ev.elapsed_ms, 1))
                if asr_ev.text.strip():
                    info = await self.submit_text(asr_ev.text, source="voice", wait=False)
                    triggered.append({"text": asr_ev.text, **info})
        return triggered

    def set_soft_pause(self, paused: bool) -> None:
        """Pause/resume action dispatch immediately when user starts speaking (barge-in) without losing KV cache."""
        if paused:
            self._resume_event.clear()
        else:
            self._resume_event.set()

    def _drop_queued_partial(self) -> None:
        """Forget a queued partial and cancel its re-submission if that has not started a run yet."""
        self._pending_partial_text = None
        task = self._partial_requeue_task
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def stop_current(self, reason: str = "user_stop") -> None:
        self._cancel_event.set()
        self._resume_event.set()  # unblock any paused worker so cancellation finishes immediately
        self._drop_queued_partial()
        task = self._active_task
        if task is not None and not task.done():
            self._state = "stopping"
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._active_task = None
        self._current_goal = None
        self._mouse_button_held = False
        self._servo.disengage()
        self._hover_servo.disarm()
        self._hover_servo_completed_note = ""
        self._plan_epoch += 1
        if self._async_reflect_task is not None and not self._async_reflect_task.done():
            self._async_reflect_task.cancel()
            await asyncio.gather(self._async_reflect_task, return_exceptions=True)
            self._async_reflect_task = None
        if reason in ("user_esc", "user_stop") or reason.startswith("nack:"):
            self._active_watch_items.clear()
        self._state = "idle"
        self._cancel_event.clear()
        self.last_action_finished_at = time.monotonic()
        if reason in ("user_esc", "user_stop") or reason.startswith("nack:"):
            self.memory.append_user(
                f"[USER STOPPED TASK ({reason})] The user explicitly cancelled the previous task. Do NOT resume, retry, or repeat it.",
                frame=None,
                tag="user_cancelled_notice",
            )
            self.memory.append_assistant("Understood — stopped and will not resume the cancelled task.", tag="user_cancelled_ack")
        await self._emit("task.stopped", reason=reason)

    async def submit_text(
        self,
        text: str,
        *,
        source: str = "text",
        wait: bool = True,
    ) -> dict[str, Any]:
        goal = text.strip()
        if not goal:
            raise ValueError("empty input text")

        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None
        if self._active_task is not None and not self._active_task.done():
            await self.stop_current(reason="superseded_by_new_input")

        self._cancel_event.clear()
        self._resume_event.set()
        self._drop_queued_partial()
        self._early_instant_history.clear()
        self._live_stream_notes.clear()
        self._live_stream_frames.clear()
        self._live_stream_event.clear()
        self._live_speech_event.clear()
        self._current_goal = goal
        self._state = "running"
        self.history.log_user_input(goal, source=source)
        await self._emit("input.accepted", source=source, text=goal)
        self._active_task = asyncio.create_task(self._run_goal(goal, source=source))
        if wait:
            return await self._active_task
        return {"status": "started", "goal": goal, "source": source}

    async def submit_partial_speech(
        self,
        partial_text: str,
        *,
        wait: bool = False,
        allow_instant_match: bool = True,
    ) -> dict[str, Any]:
        """Speculatively run 1 safe preparatory action while the user is still speaking.

        1) Zero-LLM instant fast-path for unambiguous overlay clears and app/site opens.
        2) Otherwise runs a fast LLM speculative step (reusing fresh cached frame to avoid re-upload).
        3) If an earlier LLM partial is still running, queues the newest partial instead of dropping it.
        """
        text = partial_text.strip()
        if not self.cfg.agent.early_action_on_partial or not text:
            return {"status": "skipped", "reason": "disabled_or_empty"}
        if self._resolved_target() == "browser":
            return {"status": "skipped", "reason": "browser_waits_for_utterance"}

        # 1. Immediate overlay clear or app/site open.
        instant_cmd = (
            match_instant_partial_prep(text, target=self._resolved_target())
            if allow_instant_match
            else None
        )
        if instant_cmd is not None:
            sig = instant_cmd.raw.lower()
            if sig in self._early_instant_history:
                reason = "already_cleared" if instant_cmd.verb == "clear" else "already_opened"
                return {"status": "early_noop", "partial": text, "reason": reason}
            self._early_instant_history.add(sig)
            self._pending_partial_text = None
            if self._active_task is not None and not self._active_task.done() and self._state == "early_acting":
                await self.stop_current(reason="superseded_by_instant_partial")
            self.history.log_user_input(text, source="voice_partial")
            await self._emit("action.emit", step=1, raw=instant_cmd.raw, verb=instant_cmd.verb, args=instant_cmd.args)
            res = await self.executor.execute(instant_cmd, self._latest_frame)
            await self._emit("action.result", step=1, **res.to_dict())
            self.history.log_actions(1, instant_cmd.raw, [res])
            evicted = self.memory.append_user(
                f"[MODE: FAST_ACTION]\nTrigger: partial_speech (instant action)\n"
                f"Partial user speech: {text}",
                frame=None,
                tag="fast_partial_instant",
            )
            if evicted:
                st = self.memory.stats()
                self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
            self.memory.append_assistant(instant_cmd.raw, tag="fast_partial_instant_reply")
            self.last_action_finished_at = time.monotonic()
            print(f"[EARLY INSTANT] {res.elapsed_ms:.1f}ms -> {instant_cmd.raw}", flush=True)
            return {"status": "early_acted", "partial": text, "instant": True, "actions": [res.to_dict()]}

        # 2. If an earlier LLM partial is still in-flight, queue the newest partial so it fires right after
        if self._state == "early_acting" and self._active_task is not None and not self._active_task.done():
            self._pending_partial_text = text
            return {"status": "queued", "partial": text}

        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None
        if self._active_task is not None and not self._active_task.done():
            await self.stop_current(reason="superseded_by_partial_speech")

        self._cancel_event.clear()
        self._resume_event.set()
        self._pending_partial_text = None
        self._current_goal = f"[partial] {text}"
        self._state = "early_acting"
        self.history.log_user_input(text, source="voice_partial")
        self._active_task = asyncio.create_task(
            self._run_goal(text, source="voice_partial", early_partial=True)
        )
        if wait:
            return await self._active_task
        return {"status": "early_started", "partial": text}

    def _prepare_model_frame(
        self,
        frame: ScreenFrame | None,
        *,
        max_edge: int | None = None,
        jpeg_quality: int = 55,
    ) -> ScreenFrame | None:
        """Downscale a frame for low-latency model vision encoding while preserving metadata."""
        if frame is None:
            return None
        edge = int(max_edge if max_edge is not None else self.cfg.agent.model_frame_max_edge)
        if edge <= 0 or max(frame.width, frame.height) <= edge:
            return frame
        c = self._downscale_frame(frame, edge, jpeg_quality=jpeg_quality)
        return ScreenFrame(
            jpeg_bytes=c.jpeg_bytes,
            width=c.width,
            height=c.height,
            seq=frame.seq,
            ts=frame.ts,
            mime_type=c.mime_type,
            saved_path=frame.saved_path,
        )

    def record_ring_frame(self, frame: ScreenFrame) -> None:
        """Append a compact timestamped frame to the rolling audiovisual ring buffer."""
        compact = self._prepare_model_frame(frame, max_edge=self.cfg.agent.model_frame_max_edge, jpeg_quality=55)
        if compact is None:
            return
        if self._frame_ring and compact.jpeg_bytes == self._frame_ring[-1].jpeg_bytes and (compact.ts - self._frame_ring[-1].ts) < 0.15:
            return
        self._frame_ring.append(compact)
        cutoff = compact.ts - max(3.0, float(self.cfg.agent.frame_ring_max_seconds))
        while len(self._frame_ring) > 16 and self._frame_ring[0].ts < cutoff:
            self._frame_ring.popleft()

    @staticmethod
    def _burn_timecode_banner(
        frame: ScreenFrame,
        label: str,
        *,
        bg: tuple[int, int, int] = (30, 30, 30),
        fg: tuple[int, int, int] = (255, 255, 255),
    ) -> ScreenFrame:
        """Prepend a crisp 28px high-contrast timecode header bar ABOVE a compact historical timeline frame.

        Only used on non-clickable historical reference thumbnails (never alters the live clickable frame).
        """
        try:
            with Image.open(io.BytesIO(frame.jpeg_bytes)) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                bar_h = 28
                out = Image.new("RGB", (w, h + bar_h), bg)
                out.paste(rgb, (0, bar_h))
                draw = ImageDraw.Draw(out)
                draw.text((10, 7), label, fill=fg)
                buf = io.BytesIO()
                out.save(buf, format="JPEG", quality=58)
                return ScreenFrame(
                    jpeg_bytes=buf.getvalue(),
                    width=w,
                    height=h + bar_h,
                    seq=frame.seq,
                    ts=frame.ts,
                    mime_type="image/jpeg",
                    saved_path=frame.saved_path,
                )
        except Exception:
            return frame

    def extract_onset_timeline(
        self,
        onset_ts: float,
        *,
        max_before: int = 2,
        max_after: int = 2,
        diff_threshold: float = 0.04,
    ) -> list[tuple[float, str, ScreenFrame]]:
        """Extract visually distinct keyframes anchored around exact VAD voice onset (`onset_ts`).

        Returns chronological `(rel_sec, label, bannered_frame)` tuples ONLY when at least one real
        visual scene/slide transition occurred around `[onset_ts - 5.5s, now]` (zero token overhead
        on static desktop screens!).
        """
        if not self._frame_ring or onset_ts <= 0:
            return []
        # Compensate ~100ms audio capture/IPC buffer delay so 0.00s aligns tightly with true audio start
        eff_onset = onset_ts - 0.10
        frames = [f for f in self._frame_ring if (eff_onset - 5.5) <= f.ts <= (time.time() + 0.5)]
        if not frames:
            return []

        # Pick the frame closest to exact speech onset (preferring <= eff_onset + 0.08s so we don't jump ahead)
        anchor_idx = min(
            range(len(frames)),
            key=lambda i: (abs(frames[i].ts - eff_onset) + (0.06 if frames[i].ts > eff_onset + 0.08 else 0.0)),
        )
        anchor = frames[anchor_idx]

        # Walk backward from anchor collecting visually distinct prior states (-1, -2 transitions before onset)
        before: list[ScreenFrame] = []
        ref_jpg = anchor.jpeg_bytes
        for i in range(anchor_idx - 1, -1, -1):
            cand = frames[i]
            if self._visual_diff_ratio(ref_jpg, cand.jpeg_bytes) >= diff_threshold:
                before.append(cand)
                ref_jpg = cand.jpeg_bytes
                if len(before) >= max_before:
                    break
        before.reverse()

        # Walk forward from anchor collecting visually distinct later states (+1, +2 transitions after onset)
        after: list[ScreenFrame] = []
        ref_jpg = anchor.jpeg_bytes
        for i in range(anchor_idx + 1, len(frames)):
            cand = frames[i]
            if self._visual_diff_ratio(ref_jpg, cand.jpeg_bytes) >= diff_threshold:
                after.append(cand)
                ref_jpg = cand.jpeg_bytes
                if len(after) >= max_after:
                    break

        if not before and not after:
            return []

        motion_edge = int(self.cfg.agent.motion_frame_max_edge)
        timeline: list[tuple[float, str, ScreenFrame]] = []
        for idx_b, fr in enumerate(before):
            steps_back = len(before) - idx_b
            rel = fr.ts - eff_onset
            lbl = f"[-{steps_back} TRANSITION BEFORE VOICE ONSET | {rel:+.2f}s]"
            c = self._prepare_model_frame(fr, max_edge=motion_edge, jpeg_quality=55) or fr
            c = self._burn_timecode_banner(c, lbl, bg=(28, 78, 168))
            timeline.append((rel, f"{rel:+.2f}s ({steps_back} visual transition(s) BEFORE voice onset)", c))
        rel_a = anchor.ts - eff_onset
        lbl_a = f"[*** 0 AT EXACT VOICE ONSET (ANCHOR) | {rel_a:+.2f}s ***]"
        ca = self._prepare_model_frame(anchor, max_edge=motion_edge, jpeg_quality=58) or anchor
        ca = self._burn_timecode_banner(ca, lbl_a, bg=(188, 28, 28))
        timeline.append((rel_a, f"{rel_a:+.2f}s (AT EXACT VOICE ONSET — anchor frame)", ca))
        for idx_f, fr in enumerate(after):
            steps_fwd = idx_f + 1
            rel = fr.ts - eff_onset
            lbl = f"[+{steps_fwd} TRANSITION AFTER VOICE ONSET | {rel:+.2f}s]"
            c = self._prepare_model_frame(fr, max_edge=motion_edge, jpeg_quality=55) or fr
            c = self._burn_timecode_banner(c, lbl, bg=(32, 118, 56))
            timeline.append((rel, f"{rel:+.2f}s ({steps_fwd} visual transition(s) AFTER voice onset)", c))
        return timeline

    def _try_lock_visual_servo(
        self,
        x: float,
        y: float,
        exec_frame: ScreenFrame | None,
        ring_snapshot: list[ScreenFrame],
    ) -> tuple[bool, float, float]:
        """Lock System-0 onto `(x, y)` using `exec_frame` (the exact frame System 1 saw at `t_seen`),
        then TEMPORALLY FAST-FORWARD through `ring_snapshot` from `t_seen` -> `t_now` to eliminate
        ~1.2s VLM perception-to-action lag! Returns `(locked, live_x, live_y)` in `exec_frame` coords."""
        if not self.cfg.agent.visual_servo_on_hold or exec_frame is None:
            return False, float(x), float(y)
        seen_ts = exec_frame.ts
        prev_frame: ScreenFrame | None = None
        for cand in reversed(ring_snapshot):
            dt = seen_ts - cand.ts
            if 0.14 <= dt <= 0.55:
                prev_frame = cand
                break
        locked = self._servo.lock(
            exec_frame.jpeg_bytes,
            float(x),
            float(y),
            seen_ts,
            prev_jpeg=prev_frame.jpeg_bytes if prev_frame is not None else None,
            prev_ts=prev_frame.ts if prev_frame is not None else None,
            require_local_motion=True,
        )
        if not locked:
            return False, float(x), float(y)
        newer = [(f.jpeg_bytes, f.ts) for f in ring_snapshot if f.ts > seen_ts + 0.03]
        upd = self._servo.fast_forward(newer)
        if upd is not None:
            return True, upd.lead_x, upd.lead_y
        return True, float(x), float(y)

    @staticmethod
    def _format_hover_complete_note(upd: HoverServoUpdate) -> str:
        fx, fy = int(round(upd.x)), int(round(upd.y))
        return (
            f"[SYSTEM-0 HOVER SERVO COMPLETE: Tracked your target continuously at 8 Hz through motion; "
            f"all {upd.total_objects} objects have now stopped. Your tracked target rests at ({fx}, {fy}) "
            f"(position #{upd.slot_index} of {upd.total_objects} from left to right). "
            f"Click ({fx}, {fy}) immediately if selection is ready!]\n"
        )

    def _try_arm_hover_servo(
        self,
        x: float,
        y: float,
        exec_frame: ScreenFrame | None,
        ring_snapshot: list[ScreenFrame],
    ) -> HoverServoUpdate | None:
        if not self.cfg.agent.visual_servo_on_hover or exec_frame is None:
            return None
        ring_pairs = [(f.jpeg_bytes, f.ts) for f in ring_snapshot]
        return self._hover_servo.arm(float(x), float(y), exec_frame.ts, ring_pairs)

    async def on_live_frame(self, frame: ScreenFrame, change_ratio: float) -> None:
        """Unified live frame intake: updates rolling onset ring buffer + System-0 8Hz servo + active stream / watch."""
        self.record_ring_frame(frame)
        # System-0 Cerebellar Visual Servoing tick (~8 Hz, ~12ms pure NumPy, raw pixels only)
        if (
            self._servo.active
            and self._mouse_button_held
            and not self._servo_busy
            and self._state == "running"
            and self._frame_ring
        ):
            self._servo_busy = True
            try:
                compact = self._frame_ring[-1]
                upd = await asyncio.to_thread(self._servo.update, compact.jpeg_bytes, compact.ts)
                if upd is not None and self._servo.active and self._mouse_button_held:
                    lx, ly = int(round(upd.lead_x)), int(round(upd.lead_y))
                    await self.executor.execute(
                        ActionCommand(verb="move", args={"x": lx, "y": ly}, raw=f"move {lx} {ly}"),
                        compact,
                    )
            except Exception:
                pass
            finally:
                self._servo_busy = False
        hover_just_completed = False
        if (
            self.cfg.agent.visual_servo_on_hover
            and not self._mouse_button_held
            and (self._hover_servo.is_armed or self._hover_servo.is_tracking)
            and not self._hover_servo_busy
            and self._state == "running"
            and self._frame_ring
        ):
            self._hover_servo_busy = True
            try:
                compact = self._frame_ring[-1]
                h_upd = await asyncio.to_thread(self._hover_servo.on_frame, compact.jpeg_bytes, compact.ts)
                if h_upd is not None and not self._mouse_button_held:
                    if h_upd.state == "tracking":
                        lx, ly = int(round(h_upd.lead_x)), int(round(h_upd.lead_y))
                        await self.executor.execute(
                            ActionCommand(verb="move", args={"x": lx, "y": ly}, raw=f"move {lx} {ly}"),
                            compact,
                        )
                    elif h_upd.state == "completed":
                        fx, fy = int(round(h_upd.x)), int(round(h_upd.y))
                        await self.executor.execute(
                            ActionCommand(verb="move", args={"x": fx, "y": fy}, raw=f"move {fx} {fy}"),
                            compact,
                        )
                        self._hover_servo_completed_note = self._format_hover_complete_note(h_upd)
                        self._hover_servo.disarm()
                        hover_just_completed = True
            except Exception:
                pass
            finally:
                self._hover_servo_busy = False
        now_m = time.monotonic()
        ag = self.cfg.agent
        if self._state == "running":
            if hover_just_completed:
                self._last_active_frame_push_m = now_m
                self.push_live_stream_update(frame=frame, change_ratio=1.0)
            elif change_ratio >= ag.active_stream_min_change_ratio and (now_m - self._last_active_frame_push_m) >= ag.active_stream_min_interval_s:
                self._last_active_frame_push_m = now_m
                # Suppress visual wakeups while System-0 is actively servoing so System-1 stays peacefully in `wait` until voice/completion arrives
                suppress_wake = (self._servo.active and self._mouse_button_held) or self._hover_servo.is_tracking
                eff_ratio = 0.0 if suppress_wake else change_ratio
                self.push_live_stream_update(frame=frame, change_ratio=eff_ratio)
        elif self.is_idle and (not self.vad.in_speech or ag.non_blocking_live_audio):
            if (
                change_ratio >= ag.watch_min_change_ratio
                and (now_m - self._last_watch_trigger_m) >= ag.watch_min_interval_s
                and (now_m - self.last_action_finished_at) >= ag.watch_post_action_cooldown_s
            ):
                self._last_watch_trigger_m = now_m
                await self.submit_screen_watch(frame, change_ratio=change_ratio, wait=False)

    async def on_live_audio_event(
        self,
        kind: str,
        *,
        text: str = "",
        onset_ts: float = 0.0,
        prob: float | None = None,
    ) -> None:
        """Unified full-duplex audio intake with audio-onset timeline & non-destructive mid-task voice injection."""
        ag = self.cfg.agent
        if kind == "speech_start":
            self._speech_utterance_id += 1
            self._current_utterance_partials.clear()
            self._active_speech_onset_ts = onset_ts or time.time()
            # Do NOT update `_last_speech_wall_m` on raw VAD energy onset (non-speech sound effects can trip VAD);
            # update it only once ASR recognizes real non-filler speech (`speech_partial` / `speech_final`).
            if not ag.non_blocking_live_audio and self._state in ("running", "watching"):
                self.set_soft_pause(True)
            return

        cleaned = text.strip()
        stripped = cleaned.strip("。，！？,.!?…~～、 ")
        _fillers = {"嗯", "啊", "呃", "哦", "唉", "喂", "うん", "ん", "あ", "uh", "um", "hm", "hmm", "ah", "oh"}
        if not stripped or stripped.lower() in _fillers:
            if kind == "speech_final":
                self.set_soft_pause(False)
            return

        if len(stripped) >= 2:
            self._last_speech_wall_m = time.monotonic()

        if kind == "speech_partial":
            self._current_utterance_partials.append(cleaned)
            if len(self._current_utterance_partials) > 6:
                self._current_utterance_partials = self._current_utterance_partials[-6:]
            if self._state == "running":
                urgent = _is_urgent_interrupt_partial(cleaned)
                # Debounce: only fire urgent wakeup ONCE per utterance so successive partials don't double-abort!
                wake = urgent and (self._last_urgent_utterance_id != self._speech_utterance_id)
                if wake:
                    self._last_urgent_utterance_id = self._speech_utterance_id
                self.push_live_stream_update(speech=cleaned, frame=None, wake_speech=wake)
            elif ag.early_action_on_partial and self.is_idle:
                await self.submit_partial_speech(cleaned, wait=False)
            return

        if kind == "speech_final":
            self._final_speech_seq += 1
            self._last_speech_wall_m = time.monotonic()
            self._hover_servo.disarm()
            eff_onset = onset_ts or self._active_speech_onset_ts or (time.time() - 0.8)
            # Only extract multi-frame visual onset timeline when speech actually references visual time/deictics
            timeline = self.extract_onset_timeline(eff_onset) if _needs_onset_visual_timeline(cleaned) else []
            # Preserve best streaming partial alongside final ASR to self-correct Chinese/English homophone slips
            best_partial = ""
            if self._current_utterance_partials:
                cand_p = max(self._current_utterance_partials, key=len)
                if cand_p and cand_p != cleaned:
                    best_partial = cand_p
            voice_display = f'"{cleaned}" (streaming partial: "{best_partial}")' if best_partial else f'"{cleaned}"'
            self._recent_voice_log.append(f"[{format_ts(eff_onset)}] {voice_display}")
            if len(self._recent_voice_log) > 20:
                self._recent_voice_log = self._recent_voice_log[-20:]

            # Non-destructive mid-task voice injection: keep the active top-level goal & continuous loop alive!
            if (
                ag.non_blocking_live_audio
                and self._state == "running"
                and self._active_task is not None
                and not self._active_task.done()
            ):
                if timeline:
                    self._pending_voice_timelines.append((cleaned, eff_onset, timeline))
                    if len(self._pending_voice_timelines) > 4:
                        self._pending_voice_timelines = self._pending_voice_timelines[-4:]
                self._live_stream_notes.append(f"FINAL LIVE SPEECH (onset {format_ts(eff_onset)}): {voice_display}")
                if len(self._live_stream_notes) > 8:
                    self._live_stream_notes = self._live_stream_notes[-8:]
                if timeline or (len(stripped) >= 12 and not _is_urgent_interrupt_partial(cleaned)):
                    self._async_reflect_dirty = True
                # Only trigger the emergency Motor Cancel Barrier if the final utterance is NOT an explicit
                # continuation/negated-stop phrase (e.g. '不要停继续', 'keep going') — still logged in stream notes!
                low_cleaned = cleaned.lower()
                is_continue_only = any(neg in low_cleaned for neg in _NEGATED_STOP_PHRASES) and not timeline
                if not is_continue_only:
                    self._live_speech_event.set()
                    self._live_stream_event.set()
                self.set_soft_pause(False)
                return

            # Idle or watching: start a normal voice task while still preserving the onset visual timeline for step 1!
            if timeline:
                self._pending_voice_timelines.append((cleaned, eff_onset, timeline))
                if len(self._pending_voice_timelines) > 2:
                    self._pending_voice_timelines = self._pending_voice_timelines[-2:]
            await self.submit_text(cleaned, source="voice", wait=False)

    def _ingest_live_frame(self, frame: ScreenFrame, *, label: str) -> ScreenFrame:
        """Downscale, deduplicate, sequence, and archive a live stream frame consistently."""
        eff_edge = self.cfg.agent.model_frame_max_edge or self.cfg.agent.watch_max_edge
        compact = self._downscale_frame(frame, eff_edge, jpeg_quality=55)
        if self._latest_frame is not None and compact.jpeg_bytes == self._latest_frame.jpeg_bytes:
            return self._latest_frame
        self._frame_seq += 1
        sequenced = ScreenFrame(
            jpeg_bytes=compact.jpeg_bytes,
            width=compact.width,
            height=compact.height,
            seq=self._frame_seq,
            ts=compact.ts,
            mime_type=compact.mime_type,
        )
        saved = self.history.save_frame(sequenced, label=label)
        self._latest_frame = saved
        return saved

    def _drain_live_frames(self, *, label: str, min_ts: float | None = None) -> list[ScreenFrame]:
        """Archive and return all distinct queued live frames in chronological order."""
        if not self._live_stream_frames:
            return []
        raw_list = list(self._live_stream_frames)
        self._live_stream_frames.clear()
        if min_ts is not None:
            raw_list = [raw for raw in raw_list if raw.ts >= min_ts]
        archived: list[ScreenFrame] = []
        for raw in raw_list:
            prev_seq = self._frame_seq
            saved = self._ingest_live_frame(raw, label=label)
            if saved.seq != prev_seq or not archived:
                if not archived or saved.seq != archived[-1].seq:
                    archived.append(saved)
        return archived

    @classmethod
    def _sample_motion_frames(
        cls,
        frames: list[ScreenFrame],
        max_frames: int = 5,
        *,
        motion_edge: int = 560,
        live_edge: int = 800,
    ) -> tuple[ScreenFrame | None, list[ScreenFrame]]:
        """Select up to `max_frames` chronological frames (`primary`, `extras`) for temporal motion grounding.

        Intermediate trajectory frames are compacted to `motion_edge` to minimize token overhead while
        keeping the final live frame crisp (`live_edge`) for exact pixel coordinate grounding.
        """
        if not frames:
            return None, []
        if len(frames) == 1 or max_frames <= 1:
            final_fr = frames[-1]
            cf = cls._downscale_frame(final_fr, live_edge, jpeg_quality=55) if live_edge > 0 else final_fr
            return ScreenFrame(
                jpeg_bytes=cf.jpeg_bytes,
                width=cf.width,
                height=cf.height,
                seq=final_fr.seq,
                ts=final_fr.ts,
                mime_type=cf.mime_type,
                saved_path=final_fr.saved_path,
            ), []
        if len(frames) <= max_frames:
            picked = list(frames)
        else:
            indices = [round(i * (len(frames) - 1) / (max_frames - 1)) for i in range(max_frames)]
            seen: set[int] = set()
            picked = []
            for idx in indices:
                if idx not in seen:
                    seen.add(idx)
                    picked.append(frames[idx])
        eff_motion_edge = motion_edge if motion_edge > 0 else 560
        eff_live_edge = live_edge if live_edge > 0 else 800
        compacted: list[ScreenFrame] = []
        for fr in picked[:-1]:
            c = cls._downscale_frame(fr, eff_motion_edge, jpeg_quality=50)
            compacted.append(
                ScreenFrame(
                    jpeg_bytes=c.jpeg_bytes,
                    width=c.width,
                    height=c.height,
                    seq=fr.seq,
                    ts=fr.ts,
                    mime_type=c.mime_type,
                    saved_path=fr.saved_path,
                )
            )
        final_fr = picked[-1]
        cf = cls._downscale_frame(final_fr, eff_live_edge, jpeg_quality=55)
        compacted.append(
            ScreenFrame(
                jpeg_bytes=cf.jpeg_bytes,
                width=cf.width,
                height=cf.height,
                seq=final_fr.seq,
                ts=final_fr.ts,
                mime_type=cf.mime_type,
                saved_path=final_fr.saved_path,
            )
        )
        return compacted[0], compacted[1:]

    def push_live_stream_update(
        self,
        *,
        speech: str | None = None,
        frame: ScreenFrame | None = None,
        change_ratio: float = 0.0,
        wake_speech: bool | None = None,
    ) -> None:
        """Feed live incremental speech or visual screen changes directly into an active inference loop."""
        wake_needed = False
        if speech and speech.strip():
            cleaned_speech = speech.strip()
            self._live_stream_notes.append(f"Live partial speech: {cleaned_speech}")
            eff_wake = _is_urgent_interrupt_partial(cleaned_speech) if wake_speech is None else bool(wake_speech)
            if eff_wake:
                self._live_speech_event.set()
                wake_needed = True
        if frame is not None:
            if not self._live_stream_frames or frame.jpeg_bytes != self._live_stream_frames[-1].jpeg_bytes:
                self._live_stream_frames.append(frame)
                if len(self._live_stream_frames) > 24:
                    self._live_stream_frames = self._live_stream_frames[-24:]
            # Audio-visual attention gating: during active real speech (<12s since transcribed speech),
            # require >=3.0% visual change so subtle waveform/subtitle/progress animations never flood turns
            # or thrash KV cache (`C1 Stop`). On silent visual tasks, 1.5% wakes crisply on subtle reveals (`A1 Cups`).
            in_voice_window = (time.monotonic() - self._last_speech_wall_m) < 12.0
            vis_wake_thresh = 0.030 if in_voice_window else 0.015
            if change_ratio >= vis_wake_thresh:
                self._live_stream_notes.append(f"Live screen changed ({change_ratio * 100:.1f}%, seq={frame.seq})")
                wake_needed = True
        if len(self._live_stream_notes) > 8:
            self._live_stream_notes = self._live_stream_notes[-8:]
        if wake_needed:
            self._live_stream_event.set()

    async def submit_screen_watch(
        self,
        frame: ScreenFrame,
        *,
        change_ratio: float = 0.0,
        wait: bool = False,
    ) -> dict[str, Any]:
        """Proactively inspect a significant screen change ONLY when idle and user is silent."""
        if not self.is_idle or self.vad.in_speech:
            return {"status": "skipped", "reason": "busy_or_speaking"}

        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None

        self._cancel_event.clear()
        self._resume_event.set()
        self._current_goal = "[proactive screen watch]"
        self._state = "watching"
        self._active_task = asyncio.create_task(
            self._run_goal(
                "Observe screen change and assist proactively only if needed",
                source="screen_watch",
                proactive_watch=True,
                watch_frame=frame,
                change_ratio=change_ratio,
            )
        )
        if wait:
            return await self._active_task
        return {"status": "watching", "change_ratio": round(change_ratio, 4)}

    def _schedule_background_prefill(self) -> None:
        """After model output finishes & window rolled over, warm-prefill the new compacted prefix in background."""
        if not self.cfg.context.prefill_on_rollover or not self.memory.needs_prefill:
            return
        if not hasattr(self.llm, "prefill_cache"):
            return
        if self._prefill_task is not None and not self._prefill_task.done():
            return

        async def _run_prefill() -> None:
            try:
                msgs = self.memory.messages()
                elapsed_ms = await self.llm.prefill_cache(msgs)  # type: ignore[attr-defined]
                self.memory.mark_prefilled(elapsed_ms)
                st = self.memory.stats()
                print(
                    f"[PREFILL] Warmed rolled-over prefix ({st['estimated_tokens']} est tokens, "
                    f"epoch={st['prefix_epoch']}) in {elapsed_ms:.1f}ms",
                    flush=True,
                )
                await self._emit("context.prefilled", elapsed_ms=round(elapsed_ms, 1), **st)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[PREFILL WARN] {exc}", flush=True)

        self._prefill_task = asyncio.create_task(_run_prefill())

    def _is_continuous_visual_stream(self) -> bool:
        """True only when the screen is an active continuous animation/video (NOT a static UI or discrete slideshow)
        and no live speech was heard recently. Samples two ~0.35s spans from `_frame_ring` using 100% raw pixels."""
        if self._last_speech_wall_m > 0.0 and (time.monotonic() - self._last_speech_wall_m) < 6.0:
            return False
        if len(self._frame_ring) < 3:
            return False
        newest = self._frame_ring[-1]
        # Pick a mid frame ~0.20..0.75s before newest, and an older frame ~0.20..0.75s before mid
        mid: ScreenFrame | None = None
        for cand in reversed(self._frame_ring):
            dt = newest.ts - cand.ts
            if dt >= 0.20:
                mid = cand
                break
        if mid is None:
            # Fallback for fast unit tests pushing frames ~0.12s apart
            f1, f2, f3 = self._frame_ring[-3], self._frame_ring[-2], self._frame_ring[-1]
            if (f3.ts - f1.ts) > 1.8:
                return False
            return (
                self._visual_diff_ratio(f1.jpeg_bytes, f2.jpeg_bytes) >= 0.025
                and self._visual_diff_ratio(f2.jpeg_bytes, f3.jpeg_bytes) >= 0.025
            )
        older: ScreenFrame | None = None
        for cand in reversed(self._frame_ring):
            if (mid.ts - cand.ts) >= 0.20:
                older = cand
                break
        if older is None or (newest.ts - older.ts) > 2.2:
            return False
        d1 = self._visual_diff_ratio(older.jpeg_bytes, mid.jpeg_bytes)
        d2 = self._visual_diff_ratio(mid.jpeg_bytes, newest.jpeg_bytes)
        return d1 >= 0.025 and d2 >= 0.025

    @staticmethod
    def _visual_diff_ratio(prev_jpg: bytes | None, curr_jpg: bytes) -> float:
        """True changed-tile fraction (0.0..1.0) masking macOS menu bar & bottom Floating Bar."""
        if prev_jpg is None:
            return 1.0
        if prev_jpg == curr_jpg:
            return 0.0
        try:
            import numpy as np
            with Image.open(io.BytesIO(prev_jpg)) as im_a, Image.open(io.BytesIO(curr_jpg)) as im_b:
                a = np.asarray(im_a.convert("L").resize((64, 36), Image.Resampling.BILINEAR), dtype=np.int16)
                b = np.asarray(im_b.convert("L").resize((64, 36), Image.Resampling.BILINEAR), dtype=np.int16)
            diff = np.abs(a - b)
            diff[0, :] = 0  # mask menu-bar clock / network meter
            diff[int(36 * 0.76):, int(64 * 0.22):int(64 * 0.78)] = 0  # mask floating bar
            return float(np.count_nonzero(diff >= 15)) / float(35 * 64)
        except Exception:
            return 1.0

    # ------------------------------------------------------------ core loop
    async def _run_browser_cua_goal(self, goal: str, *, source: str) -> dict[str, Any]:
        """Execute a web or precision `<canvas>` task in-process via unified `RUA v8` Browser-CUA."""
        import base64 as _b64

        from ..browser_cua.service_bridge import run_unified_browser_task

        self._tasks_processed += 1
        self._user_request_count += 1
        self._plan_epoch += 1
        self._browser_cua_active = True
        await self._emit("task.started", goal=goal, source=source, engine="browser_cua")

        loop = asyncio.get_running_loop()
        step_records: list[dict[str, Any]] = []

        async def _push_step_ui(ev_type: str, payload: dict[str, Any]) -> None:
            if ev_type == "observation":
                raw_b64 = str(payload.get("jpeg_b64") or "")
                if raw_b64:
                    try:
                        img_bytes = _b64.b64decode(raw_b64)
                        w = int(payload.get("width") or 1280)
                        h = int(payload.get("height") or 720)
                        st_n = int(payload.get("step") or 0)
                        self.update_frame(img_bytes, w, h, label=f"rua_step_{st_n}")
                    except Exception:
                        pass
            elif ev_type == "step_action":
                st_n = int(payload.get("step") or 1)
                brain = str(payload.get("brain") or "S1")
                act_inline = str(payload.get("action") or "").replace("\n", " ; ")
                thought = str(payload.get("thought") or "")
                raw_desc = f"[{brain}] {act_inline}"
                cmd = ActionCommand(verb="caption", args={"text": f"RUA {brain} · Step {st_n}: {act_inline[:76]}", "ttl": 8000}, raw=raw_desc)
                await self._emit("action.emit", step=st_n, raw=raw_desc, verb="browser_cua", args={"brain": brain, "action": act_inline, "thought": thought})
                try:
                    res_cap = await self.executor.execute(cmd, self._latest_frame)
                    await self._emit("action.result", step=st_n, **res_cap.to_dict())
                except Exception:
                    pass
                step_records.append(
                    {
                        "step": st_n,
                        "brain": brain,
                        "url": payload.get("url", ""),
                        "action": act_inline,
                        "thought": thought,
                        "s2_verdict": payload.get("s2_verdict", ""),
                    }
                )

        def _thread_on_event(ev_type: str, payload: dict[str, Any]) -> None:
            try:
                asyncio.run_coroutine_threadsafe(_push_step_ui(ev_type, payload), loop)
            except Exception:
                pass

        def _is_cancelled() -> bool:
            return self._cancel_event.is_set() or self._live_speech_event.is_set()

        try:
            trace_dir = str(self.history.session_dir / "browser_traces")
            ep = await asyncio.to_thread(
                run_unified_browser_task,
                self.cfg,
                goal=goal,
                trace_dir=trace_dir,
                cancel_check=_is_cancelled,
                on_event=_thread_on_event,
            )
            await asyncio.sleep(0.05)  # flush queued UI frame/action callbacks
            was_stopped = _is_cancelled() or ep.final_result.startswith("Stopped by user")
            final_status = "stopped" if was_stopped else ("error" if ep.error else "completed")
            reply_txt = (ep.final_result or "").strip()
            if reply_txt and not was_stopped:
                say_cmd = ActionCommand(verb="say", args={"text": reply_txt[:600]}, raw=f"say {reply_txt[:200]!r}")
                try:
                    await self.executor.execute(say_cmd, self._latest_frame)
                except Exception:
                    pass
                await self._emit("assistant.reply", step=max(1, ep.num_steps), source="browser_cua", text=reply_txt)

            # Persist outcome into unified session memory so follow-up voice/text queries remember it
            self.memory.append_user(f"[BROWSER_CUA TASK] {goal}", frame=self._latest_frame, tag="browser_cua_user")
            self.memory.append_assistant(
                f"Completed in {ep.num_steps} steps (S2 calls={ep.s2_calls}). Result: {reply_txt[:1200]}",
                tag="browser_cua_done",
            )
            await self._emit("task.completed", status=final_status, goal=goal, total_steps=ep.num_steps, final_result=reply_txt)
            return {
                "status": final_status,
                "engine": "browser_cua",
                "preset": self.cfg.browser.preset,
                "goal": goal,
                "final_result": reply_txt,
                "total_steps": ep.num_steps,
                "s2_calls": ep.s2_calls,
                "duration_seconds": ep.duration_seconds,
                "visited_urls": ep.visited_urls,
                "history_file": str(self.history.history_path),
                "steps": step_records or ep.step_traces,
                "context": self.memory.stats(),
            }
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._emit("error", message=str(exc), goal=goal, step=len(step_records))
            await self._emit("task.completed", status="error", goal=goal, total_steps=len(step_records))
            return {
                "status": "error",
                "engine": "browser_cua",
                "goal": goal,
                "total_steps": len(step_records),
                "error": str(exc),
                "history_file": str(self.history.history_path),
                "steps": step_records,
                "context": self.memory.stats(),
            }
        finally:
            self._browser_cua_active = False
            self.last_action_finished_at = time.monotonic()
            self._state = "idle"
            self._current_goal = None

    async def _run_goal(
        self,
        goal: str,
        *,
        source: str,
        proactive_watch: bool = False,
        watch_frame: ScreenFrame | None = None,
        change_ratio: float = 0.0,
        early_partial: bool = False,
    ) -> dict[str, Any]:
        # Short utterances often reach final ASR without an intermediate partial.
        # Use the same clear grammar without needing a frame or model request.
        instant_clear = None if proactive_watch or early_partial else match_instant_clear(goal)
        if not proactive_watch and not early_partial and instant_clear is None:
            from ..browser_cua.service_bridge import should_auto_route_browser_cua

            if should_auto_route_browser_cua(goal, self.cfg):
                return await self._run_browser_cua_goal(goal, source=source)
        if not instant_clear and not self._server_len_checked:
            self._server_len_checked = True
            if hasattr(self.llm, "detect_max_model_len"):
                srv_len = await self.llm.detect_max_model_len()  # type: ignore[attr-defined]
                eff = self.memory.set_server_max_model_len(srv_len)
                if srv_len is not None:
                    print(
                        f"[CONTEXT] Configured={self.cfg.context.max_tokens}, "
                        f"server_max_model_len={srv_len} -> effective_window={eff}",
                        flush=True,
                    )

        if not proactive_watch and not early_partial:
            self._tasks_processed += 1
            self._user_request_count += 1
            self._plan_epoch += 1
            self._blackboard = None
            self._async_reflect_last_step = 0
            self._async_reflect_dirty = False
            await self._emit("task.started", goal=goal, source=source)

        run_epoch = self._plan_epoch
        recent_action_strs: list[str] = []

        def _maybe_spawn_async_blackboard(
            trigger_reason: str,
            snap_frame: ScreenFrame | None,
            *,
            timeline_utterance: str = "",
            timeline_frames: list[tuple[float, str, ScreenFrame]] | None = None,
            force: bool = False,
        ) -> None:
            if not self.cfg.agent.async_reflect or proactive_watch or early_partial:
                return
            if self._async_reflect_task is not None and not self._async_reflect_task.done():
                if not force:
                    return
                self._async_reflect_task.cancel()
            self._async_reflect_last_step = step
            self._async_reflect_dirty = False
            self._async_reflect_kind = trigger_reason
            snap_seq = snap_frame.seq if snap_frame is not None else self._frame_seq
            snap_compact = self._prepare_model_frame(snap_frame, max_edge=640, jpeg_quality=55)
            prior_bb = self._blackboard
            acts_copy = list(recent_action_strs[-10:])
            voice_copy = list(self._recent_voice_log[-8:])
            tl_copy = list(timeline_frames) if timeline_frames else None

            async def _bg_reflect() -> None:
                try:
                    bb = await self.reflector.evaluate_async_blackboard(
                        goal=goal,
                        step=step,
                        base_frame_seq=snap_seq,
                        plan_epoch=run_epoch,
                        recent_actions=acts_copy,
                        recent_voice=voice_copy,
                        prior_blackboard=prior_bb,
                        snapshot_frame=snap_compact,
                        timeline_utterance=timeline_utterance,
                        timeline_frames=tl_copy,
                    )
                    # Epoch CAS: commit ONLY if this goal is still active!
                    if bb.plan_epoch == self._plan_epoch and not self._cancel_event.is_set():
                        self._blackboard = bb
                        await self._emit(
                            "reflection.json",
                            step=step,
                            async_blackboard=True,
                            trigger=trigger_reason,
                            decision={
                                "task_completed": bb.task_completed,
                                "should_continue": not bb.task_completed,
                                "next_action_plan": bb.active_subgoal or bb.correction,
                                "world_state": bb.world_state,
                                "constraints": bb.constraints,
                            },
                            elapsed_ms=round(bb.elapsed_ms, 1),
                            usage=bb.usage,
                            has_reasoning=False,
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as exc_bb:
                    print(f"[ASYNC-S2 WARN] {exc_bb}", flush=True)

            self._async_reflect_task = asyncio.create_task(_bg_reflect())

        # Capture/prepare initial screenshot for this turn
        if instant_clear:
            initial_frame = None
        elif proactive_watch and watch_frame is not None:
            compact = self._downscale_frame(watch_frame, self.cfg.agent.watch_max_edge)
            self._frame_seq += 1
            compact = ScreenFrame(
                jpeg_bytes=compact.jpeg_bytes,
                width=compact.width,
                height=compact.height,
                seq=self._frame_seq,
                ts=compact.ts,
                mime_type=compact.mime_type,
            )
            initial_frame = self.history.save_frame(compact, label="watch")
            self._latest_frame = initial_frame
        elif early_partial:
            # Reuse the fresh cached frame (< 3.0s old) for zero synchronous capture latency and 100% KV-cache hit!
            # Only refresh when no frame exists yet or the cached frame is stale.
            fresh_needed = (
                self._latest_frame is None
                or (time.time() - self._latest_frame.ts) >= 3.0
            )
            initial_frame = self._latest_frame if not fresh_needed else await asyncio.to_thread(self._capture_if_enabled, "initial")
        elif self._frame_provider is not None or self.cfg.agent.auto_capture_screen or self._latest_frame is None:
            # If the user just had a fresh frame recorded (< 2.0s ago, e.g. from partial speech or live stream)
            # and the screen has NOT visually changed, reuse it to hit 100% KV cache without re-uploading a 200KB JPEG.
            if (
                source == "voice"
                and self._latest_frame is not None
                and self._last_visual_seq_seen == self._latest_frame.seq
                and (time.time() - self._latest_frame.ts) < 2.0
                and self._frame_provider is not None
            ):
                cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                if cand is not None and self._visual_diff_ratio(self._latest_frame.jpeg_bytes, cand.jpeg_bytes) < 0.015:
                    initial_frame = self._latest_frame
                else:
                    initial_frame = await asyncio.to_thread(self._capture_if_enabled, "initial")
            else:
                initial_frame = await asyncio.to_thread(self._capture_if_enabled, "initial")
        else:
            initial_frame = self._latest_frame

        if initial_frame is not None:
            initial_frame = self._prepare_model_frame(initial_frame)
            self._latest_frame = initial_frame

        step = 0
        burst_steps = 0
        all_steps: list[dict[str, Any]] = []
        burst_action_results: list[ActionResult] = []
        any_gui_executed_in_task = False
        any_overlay_executed_in_task = False
        active_plan = ""
        recalled_history = ""
        pending_fast_frame: ScreenFrame | None = None
        pending_fast_summary = ""
        last_action_wall_ts: float = 0.0
        last_injected_bb_ts: float = 0.0
        post_action_stale_note = ""
        recent_signatures: list[str] = []
        stagnant_repeat_count = 0
        last_step_jpg: bytes | None = initial_frame.jpeg_bytes if initial_frame is not None else None
        consecutive_waits = 0
        consecutive_speech_aborts = 0
        last_step_was_press_only = False
        spec_queue: deque[_SpeculativeVisionProbe] = deque()
        from_reflect = False

        async def _clear_spec_queue() -> None:
            while spec_queue:
                pr = spec_queue.popleft()
                if not pr.task.done():
                    pr.task.cancel()
                    await asyncio.gather(pr.task, return_exceptions=True)
        post_think_frames: list[ScreenFrame] = []
        final_status = "max_steps"
        acted_any = (not proactive_watch) and (not early_partial)

        def _detect_cycle(sigs: list[str]) -> int:
            """Return cycle length (1, 2, or 3) if recent actions are repeating/oscillating, else 0."""
            for k in (1, 2, 3):
                if len(sigs) >= 2 * k and sigs[-k:] == sigs[-2 * k : -k]:
                    return k
            return 0

        try:
            while step < self.cfg.agent.max_steps_per_task:
                if self._cancel_event.is_set():
                    final_status = "stopped"
                    break
                step += 1
                burst_steps += 1

                # ============================================================
                # (a) FAST NO-COT ACTION PHASE (Closed Loop):
                #     Appends a user turn onto the shared append-only 128K memory
                #     -> 100% KV-cache prefix hit in the `chat` tree.
                #     Streams tokens & executes actions line-by-line immediately,
                #     then receives the updated screenshot directly until it
                #     stops outputting actions (`done`/`noop`/empty) or hits
                #     `fast_burst_max_steps`!
                # ============================================================
                attach_frame: ScreenFrame | None = None
                attach_extra_frames: list[ScreenFrame] = []
                had_live_motion = False
                pin_turn = False
                step_consumed_notes: list[str] = []
                had_urgent_in_prompt = False
                promoted_probe: _SpeculativeVisionProbe | None = None
                if spec_queue:
                    if (
                        not self._live_speech_event.is_set()
                        and not self._pending_voice_timelines
                        and not self._cancel_event.is_set()
                        and not self._servo.active
                        and not self._hover_servo.is_tracking
                        and not self._hover_servo_completed_note
                        and not self._mouse_button_held
                    ):
                        promoted_probe = spec_queue.popleft()
                    else:
                        await _clear_spec_queue()

                def _res_note(fr: ScreenFrame | None) -> str:
                    if fr is None:
                        return ""
                    if self.cfg.agent.coord_space == "pixel":
                        return f"Screenshot resolution: {fr.width}x{fr.height} pixels (X in 0..{fr.width}, Y in 0..{fr.height}).\n"
                    return "Coordinates: normalized 0..1000.\n"

                if promoted_probe is not None:
                    attach_frame = promoted_probe.frame
                    fast_user_text = promoted_probe.user_text
                    pending_fast_frame = None
                    pending_fast_summary = ""
                    self._live_stream_frames.clear()
                    self._live_stream_notes.clear()
                elif step == 1 and instant_clear:
                    fast_user_text = f"[MODE: FAST_ACTION]\nUser request ({source}): {goal}"
                elif step == 1 and early_partial:
                    attach_frame = initial_frame
                    pin_turn = False
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Trigger: partial_speech (live streaming audio + screen — user is still speaking)\n"
                        f"Partial utterance so far: {goal}\n"
                        f"{_res_note(attach_frame)}"
                        "Evaluate the live partial speech together with the current screen and ongoing conversation. "
                        "If an immediate response is warranted right now, emit ONE safe action (`say \"...\"` for a timely reply, "
                        "or a reversible prep action like `open_app`, `open_url`, `scroll`, `click`). "
                        "Emit `noop` if still incomplete, nothing needs action yet, or the intent is destructive/irreversible."
                    )
                elif step == 1 and proactive_watch:
                    attach_frame = initial_frame
                    pin_turn = False
                    active_watch_block = (
                        "Active pending watches/tasks (keep monitoring these; do NOT repeat already-resolved alerts):\n"
                        + "\n".join(f"- {item}" for item in self._active_watch_items)
                        + "\n"
                        if self._active_watch_items
                        else ""
                    )
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Trigger: proactive_screen_change (changed_area={change_ratio * 100:.1f}%)\n"
                        f"{_res_note(attach_frame)}"
                        f"{active_watch_block}"
                        "The screen visually changed while you are observing live. Compare this new screenshot against the previous screenshot(s) in the conversation.\n"
                        "If the user asked you to monitor, watch, or report/narrate screen changes (or if an active interaction/condition calls for a response), immediately report what changed via `say \"...\"` (plus `done`) or take ONE action; output `noop` ONLY when no watch/narration is active and no proactive assistance is needed."
                    )
                elif step == 1 and not self._initial_frame_recorded:
                    attach_frame = initial_frame
                    pin_turn = True
                    self._initial_frame_recorded = True
                    frame_info = (
                        f"Initial screenshot seq={attach_frame.seq} captured at {attach_frame.ts_str} "
                        f"(archived in {self.history.history_path})."
                        if attach_frame is not None
                        else f"History archived in {self.history.history_path}."
                    )
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"User request ({source}): {goal}\n"
                        f"{frame_info}\n"
                        f"{_res_note(attach_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task}\n"
                        + _FAST_OUTPUT
                    )
                elif step == 1:
                    attach_frame = initial_frame
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"New user request ({source}): {goal}\n"
                        f"{_res_note(attach_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task}\n"
                        + _FAST_OUTPUT
                    )
                elif not from_reflect:
                    # Fast closed-loop continuation: feed the freshly captured post-action screenshot
                    # AND any chronological motion frames + live audio updates that arrived AFTER it!
                    live_frames = self._drain_live_frames(
                        label=f"live_step_{step}",
                        min_ts=pending_fast_frame.ts if pending_fast_frame is not None else None,
                    )
                    if pending_fast_frame is not None:
                        live_frames = [fr for fr in live_frames if fr.seq != pending_fast_frame.seq]
                        live_frames.append(pending_fast_frame)
                        live_frames.sort(key=lambda fr: (fr.ts, fr.seq))
                    pending_fast_frame = None
                    is_cont_video = self._is_continuous_visual_stream()
                    motion_note = ""
                    if len(live_frames) >= 2:
                        had_live_motion = True
                        # Continuous animation/video streams use 1 compact 640px live frame for sub-second RTT;
                        # discrete motion/desktop/photo turns keep crisp 800px (`model_frame_max_edge`)!
                        use_fast_video = is_cont_video and self.cfg.agent.speculative_vision_pipeline
                        eff_max_motion = 1 if use_fast_video else max(1, int(self.cfg.agent.motion_max_frames))
                        eff_live_edge = 640 if use_fast_video else int(self.cfg.agent.model_frame_max_edge or 800)
                        attach_frame, attach_extra_frames = self._sample_motion_frames(
                            live_frames,
                            max_frames=eff_max_motion,
                            motion_edge=int(self.cfg.agent.motion_frame_max_edge),
                            live_edge=eff_live_edge,
                        )
                        shown_frames = ([attach_frame] if attach_frame else []) + attach_extra_frames
                        if len(shown_frames) >= 2:
                            seq_desc = " -> ".join(f"seq={f.seq}@{f.ts_str}" for f in shown_frames)
                            motion_note = (
                                f"Motion sequence attached ({len(shown_frames)} chronological frames: {seq_desc}; "
                                "the last attached image is the current live screen).\n"
                            )
                    elif len(live_frames) == 1:
                        attach_frame = self._prepare_model_frame(live_frames[0])
                    else:
                        attach_frame = None
                    stream_notes = ""
                    step_consumed_notes: list[str] = []
                    if self._live_stream_notes:
                        step_consumed_notes = list(self._live_stream_notes)
                        stream_notes = "Live stream updates:\n- " + "\n- ".join(step_consumed_notes) + "\n"
                        self._live_stream_notes.clear()
                    had_urgent_in_prompt = any(
                        ("FINAL LIVE SPEECH" in n) or _is_urgent_interrupt_partial(n.split(":", 1)[-1])
                        for n in step_consumed_notes
                    )
                    self._live_speech_event.clear()
                    plan_line = f"Active plan from planner: {active_plan}\n" if active_plan else ""
                    rtt_part = f" | RTT~{int(round(self._ema_fast_ttft_ms))}ms" if self._ema_fast_ttft_ms >= 50.0 else ""
                    ago_tag = (
                        f" ({max(0.0, time.monotonic() - last_action_wall_ts):.1f}s ago)"
                        if last_action_wall_ts > 0.0
                        else ""
                    )
                    res_frame = attach_extra_frames[-1] if attach_extra_frames else attach_frame
                    if is_cont_video and self.cfg.agent.speculative_vision_pipeline:
                        res_part = f" | {res_frame.width}x{res_frame.height}" if res_frame is not None else ""
                        fast_user_text = (
                            f"[MODE: FAST_ACTION] {format_ts()} | s={step}/{self.cfg.agent.max_steps_per_task}{res_part}{rtt_part}\n"
                            f"Prev{ago_tag}: {pending_fast_summary}\n"
                            f"{motion_note}"
                            f"{post_action_stale_note}{stream_notes}"
                            f"{plan_line}"
                            "Next command (or `done`). No prose."
                        )
                    else:
                        fast_user_text = (
                            f"[MODE: FAST_ACTION]\n"
                            f"Timestamp: {format_ts()}\n"
                            f"Goal: {goal}\n"
                            f"{_res_note(res_frame)}"
                            f"Step: {step}/{self.cfg.agent.max_steps_per_task} (fast {burst_steps}/{self.cfg.agent.fast_burst_max_steps}){rtt_part}\n"
                            f"Previous action{ago_tag}: {pending_fast_summary}\n"
                            f"{motion_note}"
                            f"{post_action_stale_note}{stream_notes}"
                            f"{plan_line}"
                            "Inspect the latest screenshot and stream updates. If complete, emit `done \"brief summary\"`. "
                            + _FAST_OUTPUT
                        )
                    pending_fast_summary = ""
                else:
                    # Previous reflect turn already appended the pre-think screenshot & JSON plan.
                    # If the screen kept changing in real time while planning, attach up to 3 chronological
                    # post-think frames ending with the freshest live frame!
                    from_reflect = False
                    for fresh in self._drain_live_frames(label=f"after_think_{step}"):
                        if not post_think_frames or fresh.seq != post_think_frames[-1].seq:
                            post_think_frames.append(fresh)
                    think_update_note = ""
                    if post_think_frames:
                        had_live_motion = len(post_think_frames) >= 2
                        eff_think_edge = int(self.cfg.agent.model_frame_max_edge or 0) or max(
                            640, int(self.cfg.agent.watch_max_edge or 1024)
                        )
                        attach_frame, attach_extra_frames = self._sample_motion_frames(
                            post_think_frames,
                            max_frames=5,
                            live_edge=eff_think_edge,
                        )
                        if attach_frame is not None and not attach_extra_frames:
                            attach_frame = self._prepare_model_frame(attach_frame)
                        seq_span = (
                            f"seq={post_think_frames[0].seq}..{post_think_frames[-1].seq}"
                            if len(post_think_frames) > 1
                            else f"seq={post_think_frames[-1].seq}"
                        )
                        think_update_note = (
                            f"Live screen updated while planning ({len(post_think_frames)} frame(s) archived: {seq_span}). "
                            "Verify the latest live screenshot below before acting (re-ground coordinates or adapt if the scene moved).\n"
                        )
                        post_think_frames = []
                    stream_notes = ""
                    if self._live_stream_notes:
                        stream_notes = "Live stream updates during planning:\n- " + "\n- ".join(self._live_stream_notes) + "\n"
                        self._live_stream_notes.clear()
                    self._live_speech_event.clear()
                    recall_block = (
                        f"\nRecalled excerpts from {self.history.history_path}:\n{recalled_history}\n"
                        if recalled_history
                        else "\n"
                    )
                    res_frame = (
                        attach_extra_frames[-1]
                        if attach_extra_frames
                        else (attach_frame or self._prepare_model_frame(self._latest_frame))
                    )
                    fast_user_text = (
                        f"[MODE: FAST_ACTION]\n"
                        f"Timestamp: {format_ts()}\n"
                        f"Goal: {goal}\n"
                        f"{_res_note(res_frame)}"
                        f"Step: {step}/{self.cfg.agent.max_steps_per_task}\n"
                        f"{think_update_note}"
                        f"{post_action_stale_note}{stream_notes}"
                        f"Execute the planner's next_action_plan: {active_plan}"
                        f"{recall_block}"
                        + _FAST_OUTPUT
                    )
                    recalled_history = ""

                # H2: Attach Audio-Onset Deduplicated Visual Timeline whenever voice onset crossed visual changes
                if promoted_probe is not None:
                    pass
                elif self._pending_voice_timelines and not early_partial and not proactive_watch:
                    v_text, v_onset, v_timeline = self._pending_voice_timelines.pop(-1)
                    self._pending_voice_timelines.clear()
                    if v_timeline:
                        live_tail = self._prepare_model_frame(
                            attach_extra_frames[-1] if attach_extra_frames else (attach_frame or self._latest_frame)
                        )
                        tl_frames = [fr for _, _, fr in v_timeline]
                        tl_lines = [
                            f"[AUDIO-VISUAL TIMELINE anchored at VOICE ONSET (t=0.00s) for speech: \"{v_text}\"]"
                        ]
                        for idx_t, (_, lbl, _) in enumerate(v_timeline, 1):
                            tl_lines.append(f"  Image {idx_t}: {lbl}")
                        if live_tail is not None:
                            tl_frames.append(live_tail)
                            tl_lines.append(
                                f"  Image {len(tl_frames)}: CURRENT LIVE SCREEN ({live_tail.width}x{live_tail.height} px — use for clicking)"
                            )
                        attach_frame = tl_frames[0]
                        attach_extra_frames = tl_frames[1:]
                        fast_user_text = "\n".join(tl_lines) + "\n" + fast_user_text
                        # H1+H2 Synergy: immediately dispatch the exact audio-onset timeline to Async System 2
                        # in parallel (0ms stall on System 1!) so S2 locks the visual target description onto the Blackboard!
                        _maybe_spawn_async_blackboard(
                            "audio_onset_timeline",
                            live_tail,
                            timeline_utterance=v_text,
                            timeline_frames=v_timeline,
                            force=True,
                        )
                else:
                    if attach_frame is not None and not attach_extra_frames:
                        attach_frame = self._prepare_model_frame(attach_frame)

                # System-0 Visual Servoing live status injection (hold-drag + multi-object hover)
                if self._hover_servo_completed_note and not early_partial and not proactive_watch:
                    fast_user_text = self._hover_servo_completed_note + fast_user_text
                    self._hover_servo_completed_note = ""
                elif self._hover_servo.is_tracking and not self._mouse_button_held and not early_partial and not proactive_watch:
                    hx_i, hy_i = int(round(self._hover_servo.target_x)), int(round(self._hover_servo.target_y))
                    hover_note = (
                        f"[SYSTEM-0 HOVER SERVO TRACKING: Actively following your locked target at 8 Hz "
                        f"(currently at ({hx_i}, {hy_i}), tracking {self._hover_servo.total_objects} objects). "
                        f"Emit `wait 1500` to keep tracking uninterrupted; you will be woken immediately when motion stops.]\n"
                    )
                    fast_user_text = hover_note + fast_user_text
                elif self._hover_servo.is_armed and not self._mouse_button_held and not early_partial and not proactive_watch:
                    ax_i, ay_i = int(round(self._hover_servo.arm_x)), int(round(self._hover_servo.arm_y))
                    hover_note = (
                        f"[SYSTEM-0 HOVER SERVO ARMED at ({ax_i}, {ay_i}): Watching target at 8 Hz — "
                        f"emit `wait 1500` and do NOT click prematurely; System-0 will lock on as soon as movement starts "
                        f"and wake you with the final resting coordinates when it stops.]\n"
                    )
                    fast_user_text = hover_note + fast_user_text
                if self._servo.active and self._mouse_button_held and not early_partial and not proactive_watch:
                    sx_i, sy_i = int(round(self._servo.x)), int(round(self._servo.y))
                    vx_i, vy_i = int(round(self._servo.vx)), int(round(self._servo.vy))
                    has_new_voice = any("LIVE SPEECH" in n or "partial speech" in n.lower() for n in step_consumed_notes)
                    if has_new_voice:
                        servo_note = (
                            f"[SYSTEM-0 VISUAL SERVO ACTIVE at ({sx_i}, {sy_i}) — NEW VOICE INSTRUCTION ARRIVED! "
                            f"Read the latest speech below IMMEDIATELY: if it names a DIFFERENT target, emit `move X2 Y2` "
                            f"onto the new target's center NOW; if it says to release/show everything, emit `mouse_up {sx_i} {sy_i}` NOW; "
                            f"ONLY emit `wait 1500` if it confirms keeping the exact same target!]\n"
                        )
                    else:
                        servo_note = (
                            f"[SYSTEM-0 VISUAL SERVO ACTIVE: mouse button is HELD DOWN and smoothly tracking the locked "
                            f"moving target at ({sx_i}, {sy_i}) (v=({vx_i}, {vy_i}) px/s, match={self._servo.last_score:.2f}). "
                            f"If the tracked target is STILL the requested target, emit `wait 1500` to keep tracking; "
                            f"if it drifted onto the wrong item or needs switching, emit `move X2 Y2` onto the right target; "
                            f"if you should release, emit `mouse_up {sx_i} {sy_i}`.]\n"
                        )
                    fast_user_text = servo_note + fast_user_text

                # H1: Inject validated Asynchronous System-2 Symbolic Blackboard with Frame-ID / Epoch CAS
                # Deduplicate across steps so unchanged blackboards don't bloat prompt tokens (still in KV cache!).
                if (
                    promoted_probe is None
                    and self._blackboard is not None
                    and self._blackboard.plan_epoch == run_epoch
                    and not early_partial
                    and not proactive_watch
                    and (self._blackboard.updated_at != last_injected_bb_ts or timeline_barrier_retry or from_reflect)
                ):
                    bb_block = self._blackboard.format_for_fast(current_frame_seq=self._frame_seq)
                    if bb_block:
                        fast_user_text = bb_block + fast_user_text
                        last_injected_bb_ts = self._blackboard.updated_at

                latest_attached = attach_extra_frames[-1] if attach_extra_frames else attach_frame
                if latest_attached is not None:
                    self._last_visual_seq_seen = latest_attached.seq
                post_action_stale_note = ""
                ephemeral_probe = step == 1 and (proactive_watch or early_partial)

                # Mid-task hysteresis block image pruning: prevent multi-MB HTTP upload bloat & 1.3s+ TTFT spikes
                max_ctx_imgs = int(self.cfg.agent.max_context_images)
                cur_imgs = self.memory.stats()["attached_images"]
                if (
                    promoted_probe is None
                    and max_ctx_imgs > 0
                    and not ephemeral_probe
                    and not getattr(self.llm, "_dedup_enabled", False)
                    and cur_imgs >= max_ctx_imgs
                ):
                    await _clear_spec_queue()
                    self.memory.prune_old_images(keep_recent_frames=max(2, int(self.cfg.agent.prune_keep_images)))
                    last_injected_bb_ts = 0.0
                elif (
                    promoted_probe is not None
                    and max_ctx_imgs > 0
                    and not getattr(self.llm, "_dedup_enabled", False)
                    and cur_imgs >= max_ctx_imgs + 4
                ):
                    # Discard queued probes ahead of this step so the NEXT step prunes cleanly on a fresh prefix
                    await _clear_spec_queue()

                def _commit_ephemeral_user() -> None:
                    if self.memory.append_user(
                        fast_user_text, frame=attach_frame, extra_frames=attach_extra_frames or None, tag=f"fast_prompt_step_{step}"
                    ):
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])

                if ephemeral_probe:
                    action_messages = self.memory.messages_with_ephemeral_user(
                        fast_user_text, frame=attach_frame, extra_frames=attach_extra_frames or None
                    )
                else:
                    evicted_fast = self.memory.append_user(
                        fast_user_text,
                        frame=attach_frame,
                        extra_frames=attach_extra_frames or None,
                        tag="initial_fast_action" if pin_turn else f"fast_prompt_step_{step}",
                        pinned=pin_turn,
                    )
                    if evicted_fast:
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
                    action_messages = self.memory.messages()

                parser = LineActionParser()
                raw_chunks: list[str] = []
                step_results: list[ActionResult] = []
                cmd_queue: asyncio.Queue[ActionCommand | None] = asyncio.Queue()
                start_speech_seq = self._final_speech_seq
                start_utterance_id = self._speech_utterance_id
                stale_speech_aborted = False
                timeline_barrier_retry = False
                stream_done = asyncio.Event()

                async def executor_worker() -> None:
                    nonlocal timeline_barrier_retry
                    speech_aborted_turn = False
                    while True:
                        cmd = await cmd_queue.get()
                        if cmd is None:
                            return
                        if not self._resume_event.is_set():
                            try:
                                await asyncio.wait_for(self._resume_event.wait(), timeout=6.0)
                            except TimeoutError:
                                self._resume_event.set()
                        if self._cancel_event.is_set():
                            continue
                        # Live pre-execution speech check: if an urgent/final speech arrived right BEFORE
                        # executing a queued non-stop command (while not already responding to that utterance), abort!
                        if (
                            not had_urgent_in_prompt
                            and self._live_speech_event.is_set()
                            and not speech_aborted_turn
                        ):
                            speech_aborted_turn = True
                        if speech_aborted_turn or stale_speech_aborted:
                            # Motor Cancel Barrier: abort ALL remaining commands (including trailing waits!)
                            res = ActionResult(
                                command=cmd,
                                ok=True,
                                error="aborted_by_live_speech",
                                elapsed_ms=0.0,
                                simulated=True,
                            )
                            step_results.append(res)
                            continue
                        # RUA Commit Barrier: if Async System 2 is actively analyzing a freshly arrived
                        # Audio-Onset Timeline and System 1 tries to make an irreversible `click`,
                        # await System 2 briefly (up to 4.5s) and re-ground with its verified Blackboard FIRST!
                        if (
                            cmd.verb.lower() in ("click", "double_click")
                            and self._async_reflect_kind == "audio_onset_timeline"
                            and self._async_reflect_task is not None
                            and not self._async_reflect_task.done()
                        ):
                            try:
                                await asyncio.wait_for(asyncio.shield(self._async_reflect_task), timeout=4.5)
                            except Exception:
                                pass
                            if self._blackboard is not None and self._blackboard.plan_epoch == run_epoch:
                                timeline_barrier_retry = True
                                res = ActionResult(
                                    command=cmd,
                                    ok=True,
                                    error="reground_with_timeline_blackboard",
                                    elapsed_ms=0.0,
                                    simulated=True,
                                )
                                step_results.append(res)
                                continue
                        if early_partial and cmd.verb.lower() not in _EARLY_PARTIAL_SAFE_VERBS:
                            res = ActionResult(
                                command=cmd,
                                ok=True,
                                error="deferred_until_final_speech",
                                elapsed_ms=0.0,
                                simulated=True,
                            )
                            step_results.append(res)
                            continue
                        await self._emit("action.emit", step=step, raw=cmd.raw, verb=cmd.verb, args=cmd.args)
                        if cmd.verb == "wait":
                            # Two-mode interruptible wait:
                            # - Scheduled wait inside a motor chunk (followed by another queued action):
                            #   waits the exact requested cooldown/timing duration, aborting in <1ms ONLY on
                            #   live speech (Motor Cancel Barrier) or task cancellation!
                            # - Standalone observation wait (no queued follow-up): wakes immediately on live
                            #   speech OR visual change (>=3.0%) with ZERO redundant post-wakeup dead sleep!
                            t_w0 = time.perf_counter()
                            wait_ms = max(50, min(int(cmd.args.get("ms", 500)), 2500))
                            if cmd_queue.empty() and not stream_done.is_set() and wait_ms >= 100 and not self._live_speech_event.is_set():
                                try:
                                    await asyncio.wait_for(stream_done.wait(), timeout=0.04)
                                except TimeoutError:
                                    pass
                            has_followup = not cmd_queue.empty()
                            # If System-0 Hover Servo already finished tracking while the LLM was generating `wait`,
                            # return in 0ms so System-1 clicks the final target immediately instead of sleeping!
                            if self._hover_servo_completed_note:
                                res = ActionResult(command=cmd, ok=True, elapsed_ms=0.0)
                                step_results.append(res)
                                await self._emit("action.result", step=step, **res.to_dict())
                                continue
                            # In zero-coalesce real-time reflex mode, skip redundant short trailing `wait <= 300ms`
                            # right after a keypress (post-action capture already yields the fresh frame immediately!)
                            if (
                                not has_followup
                                and self.cfg.agent.wait_coalesce_ms == 0
                                and wait_ms <= 300
                                and step_results
                                and all(r.command.verb.lower() == "press" for r in step_results)
                            ):
                                res = ActionResult(command=cmd, ok=True, elapsed_ms=0.0)
                                step_results.append(res)
                                await self._emit("action.result", step=step, **res.to_dict())
                                continue
                            rem_wait_s = max(0.01, (wait_ms / 1000.0) - (time.perf_counter() - t_w0))
                            if not self._live_speech_event.is_set() and not self._cancel_event.is_set():
                                if has_followup:
                                    try:
                                        await asyncio.wait_for(self._live_speech_event.wait(), timeout=rem_wait_s)
                                    except TimeoutError:
                                        pass
                                else:
                                    # Zero-dead-sleep visual reflex: if a visually distinct frame ALREADY arrived in
                                    # `_frame_ring` while the LLM was thinking (and System-0 isn't actively holding/tracking),
                                    # return in 0ms instead of clearing `_live_stream_event` and sleeping past a brief cue!
                                    already_fresh = False
                                    servo_suppressing = (
                                        (self._servo.active and self._mouse_button_held)
                                        or self._hover_servo.is_tracking
                                        or self._hover_servo.is_armed
                                    )
                                    in_voice_window = (time.monotonic() - self._last_speech_wall_m) < 12.0
                                    if (
                                        self.cfg.agent.wait_coalesce_ms == 0
                                        and not servo_suppressing
                                        and (not in_voice_window or wait_ms <= 300)
                                        and latest_attached is not None
                                        and self._frame_ring
                                    ):
                                        newest_fr = self._frame_ring[-1]
                                        min_diff = 0.03 if (wait_ms <= 300 or in_voice_window) else 0.015
                                        if (
                                            newest_fr.ts > latest_attached.ts + 0.25
                                            and self._visual_diff_ratio(latest_attached.jpeg_bytes, newest_fr.jpeg_bytes) >= min_diff
                                        ):
                                            already_fresh = True
                                    if not already_fresh:
                                        self._live_stream_event.clear()
                                        try:
                                            await asyncio.wait_for(self._live_stream_event.wait(), timeout=rem_wait_s)
                                        except TimeoutError:
                                            pass
                                        coalesce_s = max(0.0, float(self.cfg.agent.wait_coalesce_ms) / 1000.0)
                                        rem_s = (wait_ms / 1000.0) - (time.perf_counter() - t_w0)
                                        if (
                                            coalesce_s > 0.0
                                            and not self._live_speech_event.is_set()
                                            and self._live_stream_frames
                                            and rem_s > 0.04
                                        ):
                                            try:
                                                await asyncio.wait_for(
                                                    self._live_speech_event.wait(),
                                                    timeout=min(coalesce_s, rem_s),
                                                )
                                            except TimeoutError:
                                                pass
                            if self._live_speech_event.is_set():
                                speech_aborted_turn = True
                            res = ActionResult(
                                command=cmd,
                                ok=True,
                                elapsed_ms=(time.perf_counter() - t_w0) * 1000.0,
                            )
                        else:
                            exec_frame = latest_attached or self._latest_frame
                            v_low = cmd.verb.lower()
                            if v_low == "mouse_down" and "x" in cmd.args and "y" in cmd.args:
                                self._servo.disengage()
                                self._hover_servo.disarm()
                                self._hover_servo_completed_note = ""
                                self._mouse_button_held = True
                                ring_snap = list(self._frame_ring)
                                locked, lx, ly = await asyncio.to_thread(
                                    self._try_lock_visual_servo,
                                    float(cmd.args["x"]),
                                    float(cmd.args["y"]),
                                    exec_frame,
                                    ring_snap,
                                )
                                exec_cmd = (
                                    ActionCommand(
                                        verb="mouse_down",
                                        args={"x": int(round(lx)), "y": int(round(ly))},
                                        raw=f"mouse_down {int(round(lx))} {int(round(ly))}",
                                    )
                                    if locked
                                    else cmd
                                )
                                res = await self.executor.execute(exec_cmd, exec_frame)
                            elif v_low == "move" and "x" in cmd.args and "y" in cmd.args and self._mouse_button_held and self.cfg.agent.visual_servo_on_hold:
                                tx, ty = float(cmd.args["x"]), float(cmd.args["y"])
                                if self._servo.active and math.hypot(tx - self._servo.x, ty - self._servo.y) < 55.0:
                                    res = ActionResult(command=cmd, ok=True, elapsed_ms=0.0)
                                else:
                                    self._servo.disengage()
                                    ring_snap = list(self._frame_ring)
                                    locked, lx, ly = await asyncio.to_thread(
                                        self._try_lock_visual_servo,
                                        tx,
                                        ty,
                                        exec_frame,
                                        ring_snap,
                                    )
                                    exec_cmd = (
                                        ActionCommand(
                                            verb="move",
                                            args={"x": int(round(lx)), "y": int(round(ly))},
                                            raw=f"move {int(round(lx))} {int(round(ly))}",
                                        )
                                        if locked
                                        else cmd
                                    )
                                    res = await self.executor.execute(exec_cmd, exec_frame)
                            elif v_low == "move" and "x" in cmd.args and "y" in cmd.args and not self._mouse_button_held and self.cfg.agent.visual_servo_on_hover:
                                tx, ty = float(cmd.args["x"]), float(cmd.args["y"])
                                if self._hover_servo.is_tracking:
                                    # Protect active 8 Hz hover lock from redundant VLM moves mid-shuffle
                                    res = ActionResult(command=cmd, ok=True, elapsed_ms=0.0)
                                elif self._hover_servo.is_armed and math.hypot(tx - self._hover_servo.arm_x, ty - self._hover_servo.arm_y) < 40.0:
                                    res = await self.executor.execute(cmd, exec_frame)
                                else:
                                    self._hover_servo_completed_note = ""
                                    ring_snap = list(self._frame_ring)
                                    h_upd = await asyncio.to_thread(
                                        self._try_arm_hover_servo,
                                        tx,
                                        ty,
                                        exec_frame,
                                        ring_snap,
                                    )
                                    if h_upd is not None and h_upd.state == "tracking":
                                        lx, ly = int(round(h_upd.lead_x)), int(round(h_upd.lead_y))
                                        exec_cmd = ActionCommand(verb="move", args={"x": lx, "y": ly}, raw=f"move {lx} {ly}")
                                        res = await self.executor.execute(exec_cmd, exec_frame)
                                    elif h_upd is not None and h_upd.state == "completed":
                                        fx, fy = int(round(h_upd.x)), int(round(h_upd.y))
                                        exec_cmd = ActionCommand(verb="move", args={"x": fx, "y": fy}, raw=f"move {fx} {fy}")
                                        self._hover_servo_completed_note = self._format_hover_complete_note(h_upd)
                                        self._hover_servo.disarm()
                                        res = await self.executor.execute(exec_cmd, exec_frame)
                                    else:
                                        res = await self.executor.execute(cmd, exec_frame)
                            elif v_low in ("mouse_up", "click", "double_click", "right_click", "drag", "stroke", "done"):
                                self._mouse_button_held = False
                                self._servo.disengage()
                                self._hover_servo.disarm()
                                self._hover_servo_completed_note = ""
                                res = await self.executor.execute(cmd, exec_frame)
                            else:
                                if v_low in ("type", "press", "hotkey", "open_app", "open_url"):
                                    self._hover_servo.disarm()
                                    self._hover_servo_completed_note = ""
                                res = await self.executor.execute(cmd, exec_frame)
                        step_results.append(res)
                        await self._emit("action.result", step=step, **res.to_dict())
                        if cmd.verb == "say" and str(cmd.args.get("text", "")).strip():
                            await self._emit("assistant.reply", step=step, source="fast", text=str(cmd.args["text"]).strip())

                async def _stream_llm_with_speech_cas() -> None:
                    nonlocal stale_speech_aborted
                    try:
                        if promoted_probe is not None:
                            while True:
                                delta = await promoted_probe.queue.get()
                                if delta is None:
                                    break
                                if self._cancel_event.is_set():
                                    break
                                is_same_urgent = had_urgent_in_prompt and (self._speech_utterance_id == start_utterance_id)
                                if (
                                    self._final_speech_seq != start_speech_seq
                                    and not step_results
                                    and not is_same_urgent
                                    and consecutive_speech_aborts == 0
                                ):
                                    stale_speech_aborted = True
                                    break
                                raw_chunks.append(delta)
                                for cmd in parser.feed(delta):
                                    cmd_queue.put_nowait(cmd)
                            if not self._cancel_event.is_set() and not stale_speech_aborted:
                                for cmd in parser.flush():
                                    cmd_queue.put_nowait(cmd)
                            if not promoted_probe.task.done():
                                promoted_probe.task.cancel()
                                await asyncio.gather(promoted_probe.task, return_exceptions=True)
                            return
                        async for delta in self.llm.stream_fast_action(action_messages):
                            if self._cancel_event.is_set():
                                break
                            # Never let the final ASR of the SAME utterance self-abort an urgent-partial turn
                            # that is ALREADY streaming the stop/release response, and never livelock >1 abort!
                            is_same_urgent = had_urgent_in_prompt and (self._speech_utterance_id == start_utterance_id)
                            if (
                                self._final_speech_seq != start_speech_seq
                                and not step_results
                                and not is_same_urgent
                                and consecutive_speech_aborts == 0
                            ):
                                stale_speech_aborted = True
                                break
                            raw_chunks.append(delta)
                            for cmd in parser.feed(delta):
                                cmd_queue.put_nowait(cmd)
                        if not self._cancel_event.is_set() and not stale_speech_aborted:
                            for cmd in parser.flush():
                                cmd_queue.put_nowait(cmd)
                    finally:
                        stream_done.set()

                # Multi-Stage Uniform Speculative Vision Pipeline: keeps up to `speculative_pipeline_depth`
                # read-only visual probes staggered at `speculative_pipeline_delay_ms` (~330ms = 3 Hz!)
                # while observing an actively changing screen. Strictly read-only: ALL queued probes are
                # cancelled in <1ms if the current slot executes ANY real action or live speech arrives!
                spec_feeder: asyncio.Task[None] | None = None
                turn_started_at = promoted_probe.started_at if promoted_probe is not None else time.perf_counter()
                can_pipeline = (
                    self.cfg.agent.speculative_vision_pipeline
                    and not ephemeral_probe
                    and not early_partial
                    and not proactive_watch
                    and self._fresh_frame_provider is not None
                    and not self._servo.active
                    and not self._hover_servo.is_tracking
                    and not self._hover_servo.is_armed
                    and not self._mouse_button_held
                    and not self._live_speech_event.is_set()
                    and not had_urgent_in_prompt
                    and step >= 2
                    and consecutive_waits >= 1
                    and self._is_continuous_visual_stream()
                    and latest_attached is not None
                )
                if can_pipeline:
                    max_ahead = max(1, min(3, int(self.cfg.agent.speculative_pipeline_depth)))
                    stagger_s = max(0.15, float(self.cfg.agent.speculative_pipeline_delay_ms) / 1000.0)
                    base_msgs_for_spec = promoted_probe.messages if promoted_probe is not None else action_messages
                    base_fr_for_spec = latest_attached

                    async def _refill_spec_pipeline() -> None:
                        while len(spec_queue) < max_ahead:
                            last_t = spec_queue[-1].started_at if spec_queue else turn_started_at
                            sleep_s = max(0.02, stagger_s - (time.perf_counter() - last_t))
                            await asyncio.sleep(sleep_s)
                            if (
                                self._cancel_event.is_set()
                                or self._live_speech_event.is_set()
                                or self._pending_voice_timelines
                                or self._servo.active
                                or self._hover_servo.is_tracking
                                or self._hover_servo.is_armed
                                or self._mouse_button_held
                                or any(r.command.verb != "wait" for r in step_results)
                                or not self._frame_ring
                            ):
                                return
                            # Respect image pruning threshold so we don't pipeline over an unpruned large prefix
                            if (
                                max_ctx_imgs > 0
                                and not getattr(self.llm, "_dedup_enabled", False)
                                and (self.memory.stats()["attached_images"] + len(spec_queue)) >= max_ctx_imgs + 3
                            ):
                                return
                            prev_fr = spec_queue[-1].frame if spec_queue else base_fr_for_spec
                            prev_msgs = spec_queue[-1].messages if spec_queue else base_msgs_for_spec
                            cand_fr = self._frame_ring[-1]
                            if cand_fr.ts <= prev_fr.ts + 0.12:
                                continue
                            if self._visual_diff_ratio(prev_fr.jpeg_bytes, cand_fr.jpeg_bytes) < 0.025:
                                return
                            cand_fr = self._prepare_model_frame(cand_fr, max_edge=640, jpeg_quality=50) or cand_fr
                            spec_rtt = f" | RTT~{int(round(self._ema_fast_ttft_ms))}ms" if self._ema_fast_ttft_ms >= 50.0 else ""
                            spec_step_num = step + 1 + len(spec_queue)
                            spec_text = (
                                f"[MODE: FAST_ACTION] {format_ts(cand_fr.ts)} | s={spec_step_num}/{self.cfg.agent.max_steps_per_task} | {cand_fr.width}x{cand_fr.height}{spec_rtt}\n"
                                "Prev: wait 150 -> OK\n"
                                "Next command (or `done`). No prose."
                            )
                            spec_msgs = list(prev_msgs) + [
                                {"role": "assistant", "content": "wait 150"},
                                self.memory._format_message("user", spec_text, [cand_fr]),
                            ]
                            probe_q: asyncio.Queue[str | None] = asyncio.Queue()

                            async def _stream_spec(msgs_ref: list[dict[str, Any]], q_ref: asyncio.Queue[str | None]) -> None:
                                try:
                                    async for d in self.llm.stream_fast_action(msgs_ref):
                                        q_ref.put_nowait(d)
                                except asyncio.CancelledError:
                                    raise
                                except Exception:
                                    pass
                                finally:
                                    q_ref.put_nowait(None)

                            probe_task = asyncio.create_task(_stream_spec(spec_msgs, probe_q))
                            spec_queue.append(
                                _SpeculativeVisionProbe(
                                    user_text=spec_text,
                                    frame=cand_fr,
                                    messages=spec_msgs,
                                    queue=probe_q,
                                    task=probe_task,
                                    started_at=time.perf_counter(),
                                )
                            )

                    spec_feeder = asyncio.create_task(_refill_spec_pipeline())

                async def _stop_spec_feeder(*, clear_queue: bool) -> None:
                    if spec_feeder is not None and not spec_feeder.done():
                        spec_feeder.cancel()
                        await asyncio.gather(spec_feeder, return_exceptions=True)
                    if clear_queue:
                        await _clear_spec_queue()

                worker = asyncio.create_task(executor_worker())
                try:
                    if step == 1 and instant_clear:
                        raw_chunks.append(instant_clear.raw)
                        cmd_queue.put_nowait(instant_clear)
                        stream_done.set()
                    else:
                        # True In-Flight HTTP Speech CAS: race the LLM stream against live speech interrupts
                        # BEFORE any token executes — debounced so a turn ALREADY responding to an urgent partial
                        # of the same utterance is never self-cancelled!
                        stream_task = asyncio.create_task(_stream_llm_with_speech_cas())
                        can_abort_inflight = (
                            self.cfg.agent.non_blocking_live_audio
                            and not ephemeral_probe
                            and not had_urgent_in_prompt
                            and consecutive_speech_aborts == 0
                        )
                        if can_abort_inflight:
                            speech_wait = asyncio.create_task(self._live_speech_event.wait())
                            try:
                                done_set, _ = await asyncio.wait(
                                    {stream_task, speech_wait},
                                    return_when=asyncio.FIRST_COMPLETED,
                                )
                                if speech_wait in done_set and not stream_task.done() and not step_results and not raw_chunks:
                                    stale_speech_aborted = True
                                    stream_task.cancel()
                                    await asyncio.gather(stream_task, return_exceptions=True)
                                else:
                                    speech_wait.cancel()
                                    await asyncio.gather(speech_wait, return_exceptions=True)
                                    await stream_task
                            finally:
                                if not speech_wait.done():
                                    speech_wait.cancel()
                                    await asyncio.gather(speech_wait, return_exceptions=True)
                        else:
                            await stream_task
                    cmd_queue.put_nowait(None)
                    await worker
                except BaseException:
                    await _stop_spec_feeder(clear_queue=True)
                    if promoted_probe is not None and not promoted_probe.task.done():
                        promoted_probe.task.cancel()
                        await asyncio.gather(promoted_probe.task, return_exceptions=True)
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                    # Lossless interrupt commit: record already-executed lines so KV cache & action state stay intact!
                    executed_lines = [r.command.raw for r in step_results if r.command.verb != "noop"]
                    partial_reply = (
                        "\n".join(executed_lines) + "\n# interrupted by user"
                        if executed_lines
                        else "# interrupted by user before any action executed"
                    )
                    self.history.log_actions(step, partial_reply, step_results, ttft_ms=self.llm.last_ttft_ms)
                    if not ephemeral_probe or executed_lines:
                        if ephemeral_probe:
                            _commit_ephemeral_user()
                        self.memory.append_assistant(partial_reply, tag=f"fast_interrupted_step_{step}")
                    raise

                if self._cancel_event.is_set():
                    final_status = "stopped"
                    break

                fast_usage = {} if instant_clear and step == 1 else dict(self.llm.last_usage)
                ttft_ms = 0.0 if instant_clear and step == 1 else self.llm.last_ttft_ms
                if ttft_ms is not None and ttft_ms > 20.0:
                    self._ema_fast_ttft_ms = (
                        float(ttft_ms)
                        if self._ema_fast_ttft_ms <= 0.0
                        else (0.65 * self._ema_fast_ttft_ms + 0.35 * float(ttft_ms))
                    )
                self.memory.record_usage(fast_usage)
                raw_action_text = "".join(raw_chunks).strip() or "noop"
                self.history.log_actions(step, raw_action_text, step_results, ttft_ms=ttft_ms)

                # Early partial-speech speculative step: execute at most 1 safe prep action,
                # capture the updated post-action frame, and return immediately without slow reflection.
                if early_partial:
                    executed_safe = [
                        r for r in step_results
                        if r.command.verb.lower() in _EARLY_PARTIAL_SAFE_VERBS
                        and r.command.verb.lower() != "noop"
                        and not r.error
                    ]
                    if executed_safe:
                        _commit_ephemeral_user()
                        self.memory.append_assistant(raw_action_text, tag=f"fast_reply_step_{step}")
                        acted_any = True
                        if any(r.command.verb not in _OVERLAY_VERBS for r in executed_safe):
                            if self.cfg.agent.post_action_settle_ms > 0 and not self.cfg.agent.dry_run:
                                await asyncio.sleep(self.cfg.agent.post_action_settle_ms / 1000.0)
                            if all(r.command.verb == "wait" for r in executed_safe):
                                self._capture_if_enabled("after_early_action")
                            else:
                                await self._capture_post_action_frame(
                                    "after_early_action",
                                    fresh_after=time.time(),
                                )
                        final_status = "early_acted"
                    else:
                        final_status = "early_noop"
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    break

                # Proactive screen watch returning `noop` keeps rolling memory 100% unpolluted (Design 3):
                # frame is still archived on disk in HistoryStore, while KV-cache prefix stays untouched!
                has_real_action = any(r.command.verb != "noop" for r in step_results)
                if proactive_watch and step == 1 and not has_real_action:
                    final_status = "noop"
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    break

                if ephemeral_probe:
                    _commit_ephemeral_user()
                self.memory.append_assistant(raw_action_text, tag=f"fast_reply_step_{step}")

                if proactive_watch and step == 1 and has_real_action:
                    acted_any = True
                    self._state = "running"
                    self._tasks_processed += 1
                    first_summary = next((r.command.raw for r in step_results if r.command.verb != "noop"), "Proactive assist")
                    await self._emit("task.started", goal=f"[Proactive] {first_summary[:80]}", source="screen_watch")

                if stale_speech_aborted or timeline_barrier_retry:
                    if stale_speech_aborted:
                        consecutive_speech_aborts += 1
                    await _stop_spec_feeder(clear_queue=True)
                    # Preserve speech notes that were consumed by the aborted turn so homophone context is never lost!
                    if stale_speech_aborted and step_consumed_notes:
                        self._live_stream_notes = (step_consumed_notes + self._live_stream_notes)[-8:]
                    pending_fast_frame = latest_attached or self._latest_frame
                    pending_fast_summary = (
                        "Previous speculative action aborted because new live speech arrived — respond to the latest speech NOW."
                        if stale_speech_aborted
                        else "Paused click briefly so Async System-2 finished analyzing the Audio-Onset Timeline — read [ASYNC SYSTEM-2 BLACKBOARD] above and click the exact verified target NOW!"
                    )
                    from_reflect = False
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    continue

                consecutive_speech_aborts = 0
                had_gui_action = any(
                    r.command.verb not in ("say", "done", "noop", "escalate", *_OVERLAY_VERBS) for r in step_results
                )
                had_overlay = any(r.command.verb in _OVERLAY_VERBS for r in step_results)
                any_overlay_executed_in_task |= had_overlay
                is_pure_wait = bool(step_results) and all(r.command.verb == "wait" for r in step_results)
                fast_escalated = any(r.command.verb == "escalate" for r in step_results)
                if had_gui_action:
                    any_gui_executed_in_task = True
                    for r in step_results:
                        if r.command.verb not in ("noop", "wait"):
                            recent_action_strs.append(f"s{step}: {r.command.raw} ({'ok' if r.ok else r.error})")
                    if len(recent_action_strs) > 24:
                        recent_action_strs = recent_action_strs[-24:]
                speech_interrupted_fast = self._live_speech_event.is_set()
                last_step_was_press_only = bool(step_results) and all(
                    r.command.verb.lower() in ("press", "wait") for r in step_results
                ) and any(r.command.verb.lower() == "press" for r in step_results)
                if had_gui_action and not is_pure_wait:
                    last_action_wall_ts = time.monotonic()
                if had_gui_action and not is_pure_wait and not speech_interrupted_fast and self.cfg.agent.post_action_settle_ms > 0 and not self.cfg.agent.dry_run:
                    fast_verbs = {"move", "mouse_down", "mouse_up", "press", "click", "hotkey"}
                    is_key_only = all(r.command.verb.lower() == "press" for r in step_results)
                    is_realtime_verb = all(r.command.verb.lower() in fast_verbs for r in step_results)
                    if is_key_only and self._fresh_frame_provider is not None:
                        eff_settle_ms = min(self.cfg.agent.post_action_settle_ms, 20)
                    elif is_realtime_verb and self._fresh_frame_provider is not None:
                        eff_settle_ms = min(self.cfg.agent.post_action_settle_ms, 45)
                    else:
                        eff_settle_ms = self.cfg.agent.post_action_settle_ms
                    await asyncio.sleep(eff_settle_ms / 1000.0)

                post_frame: ScreenFrame | None = None
                post_frame_fresh = True
                if speech_interrupted_fast:
                    # Live speech arrived during execution: skip post-action capture wait & respond immediately!
                    post_frame = self._latest_frame
                    post_frame_fresh = True
                elif had_gui_action and not (is_pure_wait and self._live_stream_frames):
                    if is_pure_wait:
                        post_frame = self._capture_if_enabled(f"after_step_{step}")
                    else:
                        post_frame, post_frame_fresh = await self._capture_post_action_frame(
                            f"after_step_{step}",
                            fresh_after=time.time(),
                        )
                step_visual_diff = (
                    self._visual_diff_ratio(last_step_jpg, post_frame.jpeg_bytes)
                    if post_frame is not None
                    else (0.05 if self._live_stream_frames else 0.0)
                )
                if post_frame is not None:
                    last_step_jpg = post_frame.jpeg_bytes
                if had_gui_action and not is_pure_wait and not post_frame_fresh:
                    post_action_stale_note = (
                        "IMPORTANT: the post-action screenshot above could NOT be confirmed as fresh "
                        "(screen stream lagged behind your last action). Do NOT blindly repeat a toggle action "
                        "such as pressing space or clicking play/pause; emit `wait 600` and re-check first.\n"
                    )
                marker_pt: tuple[int, int] | None = None
                if post_frame is not None and had_gui_action and not is_pure_wait:
                    post_frame, marker_pt = self._annotate_pointer_marker(
                        post_frame,
                        step_results,
                        coord_space=self.cfg.agent.coord_space,
                    )
                burst_action_results.extend(step_results)

                step_signature = "|".join(r.command.raw.strip().lower() for r in step_results)
                if is_pure_wait:
                    # Consecutive `wait` steps are normal when observing live motion; allow extended fast observation
                    # while frames are actively changing so slow reflection never interrupts mid-animation.
                    consecutive_waits += 1
                    if consecutive_waits >= 2:
                        recent_signatures.clear()
                    stagnant_repeat_count = 0
                    cycle_len = 0
                    active_motion_now = had_live_motion or bool(self._live_stream_frames) or (promoted_probe is not None) or (attach_frame is not None and step > 1)
                    if self.cfg.agent.speculative_vision_pipeline and active_motion_now:
                        wait_cap = 48
                    else:
                        wait_cap = 24 if (had_live_motion or bool(self._live_stream_frames)) else 10
                    repeated_same_action = consecutive_waits >= wait_cap
                    if active_motion_now and burst_steps >= self.cfg.agent.fast_burst_max_steps - 1 and consecutive_waits < wait_cap:
                        burst_steps = max(1, self.cfg.agent.fast_burst_max_steps - 2)
                else:
                    consecutive_waits = 0
                    if had_gui_action and step_signature:
                        recent_signatures.append(step_signature)
                        if len(recent_signatures) > 8:
                            recent_signatures = recent_signatures[-8:]
                    cycle_len = _detect_cycle(recent_signatures) if had_gui_action else 0
                    # H3: Visual-stagnation-aware cycle detection — legitimate 1-step repetitive actions
                    # (e.g. pressing Enter while printing progresses, tracking a moving target) are NOT stuck
                    # when the screen is changing; multi-step oscillations (A->B->A->B) still escalate immediately!
                    if cycle_len >= 2:
                        repeated_same_action = True
                    elif cycle_len == 1 and step_visual_diff < 0.015 and not self._live_stream_frames:
                        stagnant_repeat_count += 1
                        repeated_same_action = stagnant_repeat_count >= 2
                    else:
                        stagnant_repeat_count = 0
                        repeated_same_action = False

                # H1: Trigger non-blocking background System-2 Blackboard updates either periodically OR
                # after a substantial voice instruction/constraint arrives (`_async_reflect_dirty`, >=6 steps apart).
                voice_bb_due = (
                    self._async_reflect_dirty
                    and not self._servo.active
                    and not self._hover_servo.is_tracking
                    and (step - self._async_reflect_last_step) >= 6
                )
                periodic_bb_due = (step - self._async_reflect_last_step) >= max(4, int(self.cfg.agent.async_reflect_every_steps))
                if (
                    self.cfg.agent.async_reflect
                    and not proactive_watch
                    and not early_partial
                    and not speech_interrupted_fast
                    and (voice_bb_due or periodic_bb_due)
                ):
                    _maybe_spawn_async_blackboard(
                        "voice_update" if voice_bb_due else "periodic",
                        post_frame or self._latest_frame,
                    )

                fast_emitted_done = any(r.command.verb == "done" for r in step_results)
                # In async_reflect mode, never freeze for 4s in synchronous reflection on a stray mid-task `noop`:
                # gently keep System 1 rolling with a short 150ms yield so live audio/visual events are never missed!
                if (
                    self.cfg.agent.async_reflect
                    and not proactive_watch
                    and not early_partial
                    and not has_real_action
                    and not fast_emitted_done
                    and not fast_escalated
                    and step < self.cfg.agent.max_steps_per_task
                ):
                    await asyncio.sleep(0.15)
                    pending_fast_frame = post_frame or self._latest_frame
                    pending_fast_summary = "Do not emit `noop` while task is active; act or emit short `wait`."
                    from_reflect = False
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    continue

                hit_burst_without_async = (
                    not self.cfg.agent.async_reflect
                    and (burst_steps >= max(1, self.cfg.agent.fast_burst_max_steps))
                )
                if self.cfg.agent.async_reflect and burst_steps >= max(1, self.cfg.agent.fast_burst_max_steps):
                    burst_steps = 0
                    _maybe_spawn_async_blackboard("burst_rollover", post_frame or self._latest_frame)

                fast_stopped = (
                    (not step_results)
                    or fast_emitted_done
                    or fast_escalated
                    or (not had_gui_action)
                    or repeated_same_action
                    or hit_burst_without_async
                    or (step >= self.cfg.agent.max_steps_per_task)
                )

                if not fast_stopped:
                    # Keep queued speculative probes ONLY if the current slot was a pure `wait` with zero
                    # speech interrupts (strictly zero double-actions!); otherwise cancel & clear ALL in <1ms!
                    keep_spec = (
                        is_pure_wait
                        and not speech_interrupted_fast
                        and not self._pending_voice_timelines
                    )
                    await _stop_spec_feeder(clear_queue=not keep_spec)
                    # Keep running in the ultra-fast no-CoT closed loop until Fast finishes, loops, or hits burst cap!
                    pending_fast_frame = post_frame
                    summary = "; ".join(
                        f"{r.command.raw} -> {'OK' if r.ok else f'ERR({r.error})'}" for r in step_results
                    )
                    if marker_pt is not None:
                        summary += f" (red crosshair marks exact landing point {marker_pt[0]}, {marker_pt[1]})"
                    pending_fast_summary = summary
                    from_reflect = False
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    continue

                await _stop_spec_feeder(clear_queue=True)
                # Smart reflection policy:
                #   - A successful overlay-only turn is complete even in always-reflect mode.
                #   - For ANY task that executed GUI actions (or had errors/loops/empty stop), ALWAYS call
                #     the Slow Planner/Verifier once the fast loop stops so complex tasks never end prematurely!
                had_error = any(not r.ok for r in burst_action_results)
                hit_burst_cap = (burst_steps >= max(1, self.cfg.agent.fast_burst_max_steps)) and not fast_emitted_done
                empty_stop = not step_results
                fast_gave_up_noop = (not has_real_action) and (not proactive_watch)
                needs_reflect = (
                    self.cfg.agent.reflect_mode.lower() == "always"
                    or any_gui_executed_in_task
                    or fast_escalated
                    or fast_gave_up_noop
                    or had_error
                    or repeated_same_action
                    or hit_burst_cap
                    or empty_stop
                )

                # ScreenCaptureKit excludes our HUD, so the reflector cannot verify it visually.
                if (
                    any_overlay_executed_in_task
                    and not any_gui_executed_in_task
                    and not had_error
                    and not fast_escalated
                    and (fast_emitted_done or (not had_gui_action and had_overlay))
                ):
                    needs_reflect = False

                # Proactive screen-watch pure commentary/alert (`say` without GUI clicks/errors/escalate):
                # `say "..."` already streamed immediately to the user (0ms added alert latency).
                # Design 2: when the user has prior active requests in this session, run low-think System 2
                # state cleanup right after speaking to remove ONLY the fulfilled alert while preserving
                # every unfinished outer/nested watch task verbatim!
                if (
                    proactive_watch
                    and has_real_action
                    and not any_gui_executed_in_task
                    and not had_error
                    and not fast_escalated
                ):
                    spoken_lines = [
                        str(r.command.args.get("text", "")).strip()
                        for r in step_results
                        if r.command.verb == "say" and str(r.command.args.get("text", "")).strip()
                    ]
                    if spoken_lines and self._user_request_count > 0 and not self._cancel_event.is_set():
                        cleanup = await self.reflector.cleanup_proactive_state(
                            spoken_summary="\n".join(spoken_lines),
                            current_watches=list(self._active_watch_items),
                            memory=self.memory,
                            step=step,
                        )
                        self._active_watch_items = (
                            list(cleanup.remaining_active_watches) if cleanup.should_keep_watching else []
                        )
                        await self._emit(
                            "reflection.state_cleanup",
                            step=step,
                            resolved_items=cleanup.resolved_items,
                            remaining_active_watches=list(self._active_watch_items),
                            should_keep_watching=cleanup.should_keep_watching,
                            elapsed_ms=round(cleanup.elapsed_ms, 1),
                        )
                    needs_reflect = False

                if not needs_reflect:
                    all_steps.append({
                        "step": step,
                        "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                        "fast_usage": fast_usage,
                        "actions": [r.to_dict() for r in step_results],
                        "reflection": None,
                    })
                    final_status = "completed"
                    break

                # ============================================================
                # (b) POST-BURST LOW-THINK PLANNER & VERIFIER PHASE:
                #     Verifies completion quality and produces an ordered
                #     milestone plan that persists across the next fast burst!
                #     Records changed live frames in background while thinking
                #     so real-time dynamic apps/games have ZERO visual blind spots.
                # ============================================================
                if cycle_len > 0:
                    loop_note = (
                        f"Fast executor entered a {cycle_len}-step repeating loop ({' -> '.join(recent_signatures[-cycle_len:])}). "
                        "Abandon this failing sequence and choose a completely different strategy toward the main goal."
                    )
                elif consecutive_waits >= 6:
                    loop_note = (
                        f"Fast executor waited {consecutive_waits} consecutive steps without acting. "
                        "Check the latest screen state and decide whether to act now or conclude."
                    )
                elif fast_gave_up_noop:
                    loop_note = (
                        "Fast executor emitted `noop` without answering or acting on the user's direct request. "
                        "Do not leave a user request unanswered: set task_completed=false, should_continue=true, and instruct the fast executor to reply via `say \"...\"` + `done` or perform the requested action."
                    )
                else:
                    loop_note = ""

                if post_frame is None and self._live_stream_frames:
                    drained_pre_reflect = self._drain_live_frames(label=f"pre_reflect_{step}")
                    if drained_pre_reflect:
                        post_frame = drained_pre_reflect[-1]
                if post_frame is not None:
                    post_frame = self._prepare_model_frame(post_frame) or post_frame
                    self._latest_frame = post_frame

                think_captured_frames: list[ScreenFrame] = []
                think_stop = asyncio.Event()

                async def _record_frames_during_think() -> None:
                    interval_s = max(0.18, self.cfg.agent.think_frame_interval_ms / 1000.0)
                    last_raw_bytes: bytes | None = self._latest_frame.jpeg_bytes if self._latest_frame is not None else None
                    while not think_stop.is_set() and not self._cancel_event.is_set():
                        if not self._live_stream_frames:
                            self._live_stream_event.clear()
                            try:
                                await asyncio.wait_for(self._live_stream_event.wait(), timeout=interval_s)
                            except TimeoutError:
                                pass
                        if think_stop.is_set() or self._cancel_event.is_set():
                            break
                        candidates: list[ScreenFrame] = []
                        if self._live_stream_frames:
                            candidates.extend(self._live_stream_frames)
                            self._live_stream_frames.clear()
                        elif self._frame_provider is not None:
                            try:
                                cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                                if cand is not None:
                                    candidates.append(cand)
                            except Exception:
                                pass
                        for cand in candidates:
                            if cand.jpeg_bytes == last_raw_bytes:
                                continue
                            ratio = await asyncio.to_thread(self._visual_diff_ratio, last_raw_bytes, cand.jpeg_bytes)
                            if ratio < 0.015:
                                continue
                            last_raw_bytes = cand.jpeg_bytes
                            prev_seq = self._frame_seq
                            saved = self._ingest_live_frame(cand, label="during_think")
                            if saved.seq != prev_seq:
                                think_captured_frames.append(saved)

                think_recorder = asyncio.create_task(_record_frames_during_think())
                try:
                    await self._emit("reflection.started", step=step)
                    report = await self.reflector.evaluate(
                        goal=goal,
                        step=step,
                        action_results=burst_action_results,
                        memory=self.memory,
                        post_action_frame=post_frame,
                        history_path=str(self.history.history_path),
                        loop_note=loop_note,
                        frame_warning=post_action_stale_note,
                        history_bounds=self.history.time_bounds(),
                        session_index=self.history.session_index(),
                    )
                    burst_action_results = []
                    burst_steps = 0
                    recent_signatures.clear()
                    consecutive_waits = 0
                    from_reflect = True
                    if report.evicted_before_call:
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])

                    decision = report.decision
                    self._last_reflection = decision
                    self.history.log_reflection(
                        step,
                        decision,
                        elapsed_ms=report.elapsed_ms,
                        reasoning_preview=report.reasoning_content,
                    )

                    # Slow-model tool loop: supports BOTH interval history recall (actions + screenshots)
                    # AND controlled local bash execution (`run_bash ...`), strictly Append-Only for 100% KV hit.
                    tool_rounds = 0
                    max_tool_rounds = max(1, int(self.cfg.agent.slow_max_tool_rounds))
                    while decision.should_continue and tool_rounds < max_tool_rounds:
                        recall_req = parse_recall_directive(decision.next_action_plan)
                        bash_cmd = (
                            parse_bash_directive(decision.next_action_plan)
                            if (recall_req is None and self.cfg.agent.allow_slow_bash)
                            else None
                        )
                        if recall_req is None and bash_cmd is None:
                            break
                        tool_rounds += 1
                        if recall_req is not None:
                            await self._emit("history.recalling", step=step, request=decision.next_action_plan[:80])
                            recalled = self.history.recall_window(
                                recall_req["start"],
                                recall_req["end"],
                                last_seconds=recall_req["last_seconds"],
                                keyword=recall_req["keyword"],
                                range_kind=recall_req.get("range_kind"),
                                range_start=recall_req.get("range_start"),
                                range_end=recall_req.get("range_end"),
                            )
                            self.history.log_recall(recalled)
                            await self._emit(
                                "history.recalled",
                                step=step,
                                range=recalled.range_desc or f"{recalled.start_ts_str}..{recalled.end_ts_str}",
                                keyword=recalled.keyword,
                                matched_lines=recalled.total_matched_lines,
                                attached_frames=len(recalled.frames),
                            )
                            report = await self.reflector.evaluate_with_recall(
                                goal=goal,
                                step=step,
                                memory=self.memory,
                                recalled=recalled,
                                history_path=str(self.history.history_path),
                                recall_index=tool_rounds,
                            )
                        else:
                            assert bash_cmd is not None
                            await self._emit("bash.started", step=step, command=bash_cmd)
                            bash_res = await run_safe_bash(
                                bash_cmd,
                                cwd=self.history.session_dir,
                                timeout_s=self.cfg.agent.slow_bash_timeout_s,
                            )
                            self.history.log_bash(
                                bash_res.command,
                                exit_code=bash_res.exit_code,
                                elapsed_ms=bash_res.elapsed_ms,
                                stdout=bash_res.stdout,
                                stderr=bash_res.stderr,
                                blocked=bash_res.blocked,
                            )
                            await self._emit(
                                "bash.result",
                                step=step,
                                command=bash_res.command,
                                exit_code=bash_res.exit_code,
                                blocked=bash_res.blocked,
                                timed_out=bash_res.timed_out,
                                elapsed_ms=round(bash_res.elapsed_ms, 1),
                            )
                            report = await self.reflector.evaluate_with_bash(
                                goal=goal,
                                step=step,
                                memory=self.memory,
                                bash_result=bash_res,
                                tool_index=tool_rounds,
                            )
                        if report.evicted_before_call:
                            st = self.memory.stats()
                            self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
                        decision = report.decision
                        self._last_reflection = decision
                        self.history.log_reflection(
                            step,
                            decision,
                            elapsed_ms=report.elapsed_ms,
                            reasoning_preview=report.reasoning_content,
                        )
                finally:
                    think_stop.set()
                    think_recorder.cancel()
                    await asyncio.gather(think_recorder, return_exceptions=True)

                # Grab any final post-think frames if the screen actually changed meaningfully while thinking
                if self._live_stream_frames:
                    for saved_end in self._drain_live_frames(label="during_think"):
                        if not think_captured_frames or saved_end.seq != think_captured_frames[-1].seq:
                            think_captured_frames.append(saved_end)
                elif self._frame_provider is not None and not decision.task_completed and decision.should_continue:
                    try:
                        end_cand = await asyncio.to_thread(self._frame_provider, self._frame_seq + 1)
                    except Exception:
                        end_cand = None
                    if end_cand is not None:
                        prev_b = (think_captured_frames[-1] if think_captured_frames else self._latest_frame)
                        ratio = await asyncio.to_thread(
                            self._visual_diff_ratio,
                            prev_b.jpeg_bytes if prev_b is not None else None,
                            end_cand.jpeg_bytes,
                        )
                        if ratio >= 0.015:
                            prev_seq = self._frame_seq
                            saved_end = self._ingest_live_frame(end_cand, label="during_think")
                            if saved_end.seq != prev_seq:
                                think_captured_frames.append(saved_end)
                post_think_frames = think_captured_frames

                ctx_stats = self.memory.stats()
                await self._emit(
                    "reflection.json",
                    step=step,
                    decision=decision.model_dump(),
                    elapsed_ms=round(report.elapsed_ms, 1),
                    usage=report.usage,
                    has_reasoning=bool(report.reasoning_content),
                )
                await self._emit("context.stats", **ctx_stats)

                all_steps.append({
                    "step": step,
                    "fast_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                    "fast_usage": fast_usage,
                    "actions": [r.to_dict() for r in step_results],
                    "reflection": decision.model_dump(),
                    "reflection_elapsed_ms": round(report.elapsed_ms, 1),
                    "reflection_usage": report.usage,
                })

                if decision.task_completed:
                    # If the slow model returned `task_completed=true` WITH a user-facing `say "..."` in
                    # `next_action_plan` (e.g. right after `run_bash` or `recall_history`), deliver that
                    # bubble directly to the user so the answer is never silently dropped!
                    plan_txt = (decision.next_action_plan or "").strip()
                    if plan_txt:
                        say_cmd = parse_action_line(plan_txt.splitlines()[0])
                        if say_cmd is not None and say_cmd.verb == "say" and say_cmd.args.get("text"):
                            say_text = str(say_cmd.args["text"])
                            await self._emit("assistant.reply", step=step, text=say_text)
                            await self._emit("action.emit", step=step, raw=say_cmd.raw, verb=say_cmd.verb, args=say_cmd.args)
                            say_res = await self.executor.execute(say_cmd, post_frame or initial_frame)
                            await self._emit("action.result", step=step, **say_res.to_dict())
                            self.history.log_actions(step, say_cmd.raw, [say_res])
                    final_status = "completed"
                    break
                if not decision.should_continue:
                    final_status = "paused"
                    break
                active_plan = decision.next_action_plan

            # Once model output stops, proactively rollover if >= idle watermark & warm-prefill KV cache!
            if final_status != "stopped":
                llm_url = getattr(getattr(self.llm, "cfg", None), "base_url", "") or ""
                is_public_wan = bool(llm_url) and not llm_url.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))
                if (
                    is_public_wan
                    and not getattr(self.llm, "_dedup_enabled", False)
                    and not early_partial
                    and not proactive_watch
                    and self.memory.stats()["attached_images"] > 6
                ):
                    self.memory.prune_old_images(keep_recent_frames=3)
                if self.memory.should_idle_rollover():
                    if self.memory.rollover_for_prefill():
                        st = self.memory.stats()
                        self.history.log_eviction(st["evicted_turns"], st["kept_turns"], st["estimated_tokens"])
                self._schedule_background_prefill()

            result = {
                "status": final_status,
                "goal": goal,
                "total_steps": step,
                "history_file": str(self.history.history_path),
                "steps": all_steps,
                "last_reflection": self._last_reflection.model_dump() if self._last_reflection else None,
                "context": self.memory.stats(),
            }
            if acted_any:
                await self._emit("task.completed", status=final_status, goal=goal, total_steps=step)
            return result
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._emit("error", message=str(exc), goal=goal, step=step)
            if acted_any:
                await self._emit("task.completed", status="error", goal=goal, total_steps=step)
            return {
                "status": "error",
                "goal": goal,
                "total_steps": step,
                "error": str(exc),
                "history_file": str(self.history.history_path),
                "steps": all_steps,
                "context": self.memory.stats(),
            }
        finally:
            await _clear_spec_queue()
            if acted_any:
                self.last_action_finished_at = time.monotonic()
            self._state = "idle"
            self._current_goal = None
            queued = self._pending_partial_text
            if early_partial and queued and not self._cancel_event.is_set():
                self._pending_partial_text = None
                self._partial_requeue_task = asyncio.create_task(self.submit_partial_speech(queued, wait=False))

    async def aclose(self) -> None:
        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            await asyncio.gather(self._prefill_task, return_exceptions=True)
            self._prefill_task = None
        await self.stop_current(reason="shutdown")
        if self._owns_llm:
            if hasattr(self.llm, "aclose"):
                await self.llm.aclose()
        elif hasattr(self.llm, "release_remote_session"):
            await self.llm.release_remote_session()  # type: ignore[attr-defined]
        if self._owns_asr and hasattr(self.asr, "aclose"):
            await self.asr.aclose()  # type: ignore[attr-defined]
