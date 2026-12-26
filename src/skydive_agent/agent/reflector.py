"""Post-action low-thinking JSON reflector sharing 100% of the append-only 32K KV-cache prefix."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from ..actions.bash_tool import BashExecResult
from ..context.history_store import HistoryRecallResult
from ..context.memory import SharedKVCacheMemory32K
from ..llm.client import DualModeLLM, LLMCallResult
from ..types import ActionResult, ReflectionDecision, ScreenFrame, format_ts

_JSON_OBJ = re.compile(r"\{.*\}", re.S)


def _extract_json_dict(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_OBJ.search(text)
        if not m:
            raise ValueError(f"reflection did not return JSON: {raw[:200]!r}") from None
        obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("reflection JSON must be an object")
    return obj


def parse_reflection_json(raw: str) -> ReflectionDecision:
    obj = _extract_json_dict(raw)
    if "need_continue" in obj and "should_continue" not in obj:
        obj["should_continue"] = obj.pop("need_continue")
    if "next_step" in obj and "next_action_plan" not in obj:
        obj["next_action_plan"] = obj.pop("next_step")
    return ReflectionDecision.model_validate(obj)


@dataclass
class ProactiveStateCleanup:
    resolved_items: list[str]
    remaining_active_watches: list[str]
    should_keep_watching: bool
    elapsed_ms: float = 0.0


def parse_proactive_cleanup_json(raw: str) -> ProactiveStateCleanup:
    obj = _extract_json_dict(raw)
    as_list = lambda v: [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else ([v.strip()] if isinstance(v, str) and v.strip() else [])
    resolved = as_list(obj.get("resolved_items") or obj.get("completed_items"))
    remaining = as_list(obj.get("remaining_active_watches") or obj.get("remaining_tasks") or obj.get("active_watches"))
    keep = bool(obj["should_keep_watching"]) if "should_keep_watching" in obj else (True if remaining else not bool(obj.get("task_completed", True)))
    return ProactiveStateCleanup(resolved_items=resolved, remaining_active_watches=remaining, should_keep_watching=keep)


@dataclass
class BlackboardState:
    """RUA Symbolic World-State Blackboard written asynchronously by System 2.

    Tagged with `(base_frame_seq, plan_epoch)` so System 1 can apply Frame-ID / Epoch CAS:
    symbolic facts & rules stay valid across fast frame updates, while stale pixel hints are
    flagged for re-grounding on the current live frame.
    """

    world_state: str = ""
    active_subgoal: str = ""
    constraints: list[str] = field(default_factory=list)
    correction: str = ""
    task_completed: bool = False
    base_frame_seq: int = 0
    plan_epoch: int = 0
    updated_at: float = field(default_factory=time.time)
    elapsed_ms: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)

    def format_for_fast(self, *, current_frame_seq: int, stale_delta: int = 8) -> str:
        lines: list[str] = []
        if self.world_state:
            lines.append(f"- World state: {self.world_state}")
        if self.active_subgoal:
            lines.append(f"- Active subgoal: {self.active_subgoal}")
        if self.constraints:
            lines.append("- Active constraints/rules: " + "; ".join(self.constraints[:10]))
        if self.correction:
            stale = (current_frame_seq - self.base_frame_seq) > stale_delta
            if stale:
                lines.append(
                    f"- Strategy hint (captured at seq={self.base_frame_seq}, now seq={current_frame_seq}; "
                    f"re-ground any pixel coordinates on the latest live frame): {self.correction}"
                )
            else:
                lines.append(f"- Immediate course correction: {self.correction}")
        if not lines:
            return ""
        return "[ASYNC SYSTEM-2 BLACKBOARD]\n" + "\n".join(lines) + "\n"


def parse_blackboard_json(raw: str, *, base_frame_seq: int, plan_epoch: int) -> BlackboardState:
    obj = _extract_json_dict(raw)
    raw_c = obj.get("constraints")
    if isinstance(raw_c, list):
        constraints = [str(x).strip() for x in raw_c if str(x).strip()][:10]
    elif isinstance(raw_c, str) and raw_c.strip():
        constraints = [raw_c.strip()]
    else:
        constraints = []
    return BlackboardState(
        world_state=str(obj.get("world_state") or "").strip()[:640],
        active_subgoal=str(obj.get("active_subgoal") or "").strip()[:360],
        constraints=constraints,
        correction=str(obj.get("correction") or "").strip()[:360],
        task_completed=bool(obj.get("task_completed", False)),
        base_frame_seq=base_frame_seq,
        plan_epoch=plan_epoch,
    )


@dataclass
class ReflectionReport:
    decision: ReflectionDecision
    raw_content: str
    reasoning_content: str
    elapsed_ms: float
    usage: dict[str, Any]
    messages_sent: int
    evicted_before_call: bool


class PostActionReflector:
    def __init__(self, llm: DualModeLLM):
        self.llm = llm

    async def evaluate(
        self,
        *,
        goal: str,
        step: int,
        action_results: list[ActionResult],
        memory: SharedKVCacheMemory32K,
        post_action_frame: ScreenFrame | None,
        history_path: str,
        loop_note: str = "",
        history_bounds: tuple[str, str] | None = None,
        session_index: str = "",
        frame_warning: str = "",
    ) -> ReflectionReport:
        executed = "\n".join(
            f"- [{format_ts(r.finished_at)}] {r.command.raw} -> {'ok' if r.ok else 'error: ' + (r.error or 'unknown')}"
            for r in action_results
        ) or "- (no commands executed)"

        frame_note = (
            f"Post-action screenshot seq={post_action_frame.seq} ({post_action_frame.width}x{post_action_frame.height} px; "
            f"use pixel coordinates X in 0..{post_action_frame.width}, Y in 0..{post_action_frame.height}) "
            f"captured at {post_action_frame.ts_str} (saved in {history_path})."
            if post_action_frame is not None
            else f"No new screenshot attached (full history archived in {history_path})."
        )
        if frame_warning:
            frame_note = f"{frame_note}\n{frame_warning.strip()}"
        if session_index:
            bounds_note = (
                f"\n{session_index}\n"
                "(Tools available via next_action_plan: `recall_history HH:MM:SS HH:MM:SS` | `recall_history last 5m` | "
                "`recall_history turns A-B` | `recall_history seq A-B` | `run_bash <cmd>`.)"
            )
        elif history_bounds is not None:
            bounds_note = (
                f"\nArchived history time range: {history_bounds[0]} .. {history_bounds[1]} "
                "(Tools: `recall_history HH:MM:SS HH:MM:SS`, `recall_history last 5m`, `recall_history turns A-B`, `run_bash <cmd>`.)"
            )
        else:
            bounds_note = ""
        loop_block = f"\nWARNING: {loop_note}\n" if loop_note else "\n"
        reflect_prompt = (
            f"[MODE: LOW_THINK_REFLECT]\n"
            f"Timestamp: {format_ts()}\n"
            f"Goal: {goal}\n"
            f"Completed step: {step}\n"
            f"Actions executed:\n{executed}\n"
            f"{frame_note}"
            f"{bounds_note}"
            f"{loop_block}"
            "Critically verify from the screenshot whether the ENTIRE goal (including visual quality and completeness) is truly achieved. "
            "If you need earlier interactions/screenshots or local shell info, invoke `recall_history ...` or `run_bash ...` in next_action_plan. "
            "Otherwise write a clear ordered milestone plan in next_action_plan (with exact pixel coordinates for the immediate next step). "
            "Return strict JSON with exact keys: task_completed, should_continue, next_action_plan."
        )
        return await self._run_reflect_turn(
            prompt=reflect_prompt,
            memory=memory,
            frame=post_action_frame,
            extra_frames=None,
            tag_prefix=f"reflect_step_{step}",
        )

    async def evaluate_with_recall(
        self,
        *,
        goal: str,
        step: int,
        memory: SharedKVCacheMemory32K,
        recalled: HistoryRecallResult,
        history_path: str,
        recall_index: int = 1,
    ) -> ReflectionReport:
        """Feed recalled past actions AND screenshots from a requested interval back to the slow model."""
        recall_prompt = (
            f"[MODE: LOW_THINK_REFLECT]\n"
            f"Timestamp: {format_ts()}\n"
            f"Goal: {goal}\n"
            f"[RECALLED HISTORY FROM {history_path}]\n"
            f"{recalled.format_text()}\n"
            "Use the recalled operations and attached historical screenshots above to decide the actual task status, "
            "run another `recall_history ...` / `run_bash ...` if needed, or emit a concrete next_action_plan. "
            "Keep reasoning concise and emit strict JSON immediately with exact keys: task_completed, should_continue, next_action_plan."
        )
        primary = recalled.frames[0] if recalled.frames else None
        extras = recalled.frames[1:] if len(recalled.frames) > 1 else None
        return await self._run_reflect_turn(
            prompt=recall_prompt,
            memory=memory,
            frame=primary,
            extra_frames=extras,
            tag_prefix=f"reflect_recall_{recall_index}_step_{step}",
        )

    async def evaluate_with_bash(
        self,
        *,
        goal: str,
        step: int,
        memory: SharedKVCacheMemory32K,
        bash_result: BashExecResult,
        tool_index: int = 1,
    ) -> ReflectionReport:
        """Feed slow-model bash stdout/stderr/exit_code back into the shared append-only memory."""
        bash_prompt = (
            f"[MODE: LOW_THINK_REFLECT]\n"
            f"Timestamp: {format_ts()}\n"
            f"Goal: {goal}\n"
            f"[BASH TOOL RESULT]\n"
            f"{bash_result.format_text()}\n"
            "Use the command result above to decide whether the goal is now complete, invoke another `run_bash ...` / `recall_history ...`, "
            "or provide the next concrete action plan (including `say \"...\"` if the user needs the result shown on screen). "
            "Return strict JSON with exact keys: task_completed, should_continue, next_action_plan."
        )
        return await self._run_reflect_turn(
            prompt=bash_prompt,
            memory=memory,
            frame=None,
            extra_frames=None,
            tag_prefix=f"reflect_bash_{tool_index}_step_{step}",
        )

    async def cleanup_proactive_state(
        self,
        *,
        spoken_summary: str,
        current_watches: list[str],
        memory: SharedKVCacheMemory32K,
        step: int = 1,
    ) -> ProactiveStateCleanup:
        """Low-think System 2 cleanup after a proactive alert: drop only resolved items, keep outer watches."""
        watch_block = "\n".join(f"- {w}" for w in current_watches) or "(infer active monitoring/nested tasks from conversation)"
        prompt = (
            f"[MODE: LOW_THINK_STATE_CLEANUP]\nTimestamp: {format_ts()}\n"
            f"Proactive alert just delivered:\n{spoken_summary}\nPreviously tracked watches:\n{watch_block}\n"
            "1. Put ONLY the specific alert/request JUST fulfilled into `resolved_items`.\n"
            "2. Keep EVERY OTHER unfinished outer/nested user request or narration rule verbatim in `remaining_active_watches`.\n"
            "3. Set `should_keep_watching` to true iff at least one unfinished watch remains.\n"
            "Return strict JSON ONLY with keys: resolved_items, remaining_active_watches, should_keep_watching."
        )
        memory.append_user(prompt, frame=None, tag=f"state_cleanup_step_{step}_prompt")
        try:
            res: LLMCallResult = await self.llm.reflect_low_thinking(memory.messages())
        except BaseException:
            fallback = {"resolved_items": [], "remaining_active_watches": list(current_watches), "should_keep_watching": bool(current_watches)}
            memory.append_assistant(json.dumps(fallback, ensure_ascii=False), tag=f"state_cleanup_step_{step}_interrupted")
            raise
        memory.record_usage(res.usage)
        try:
            cleanup = parse_proactive_cleanup_json(res.content)
        except Exception:
            cleanup = ProactiveStateCleanup([], list(current_watches), bool(current_watches))
        cleanup.elapsed_ms = res.elapsed_ms
        reply = res.content.strip() or json.dumps(
            {"resolved_items": cleanup.resolved_items, "remaining_active_watches": cleanup.remaining_active_watches, "should_keep_watching": cleanup.should_keep_watching},
            ensure_ascii=False,
        )
        memory.append_assistant(reply, tag=f"state_cleanup_step_{step}_reply")
        return cleanup

    async def evaluate_async_blackboard(
        self,
        *,
        goal: str,
        step: int,
        base_frame_seq: int,
        plan_epoch: int,
        recent_actions: list[str],
        recent_voice: list[str],
        prior_blackboard: BlackboardState | None,
        snapshot_frame: ScreenFrame | None,
        timeline_utterance: str = "",
        timeline_frames: list[tuple[float, str, ScreenFrame]] | None = None,
    ) -> BlackboardState:
        """Non-blocking System 2 strategic state updater running on an immutable snapshot.

        Never mutates System 1's shared KV-cache prefix while System 1 is streaming!
        When `timeline_frames` (anchored at VAD voice onset) are provided, System 2 visually
        identifies the exact onset / relative-offset target and writes a crisp description onto
        the Symbolic Blackboard before System 1 needs to act on a later selection view.
        """
        prior_txt = (
            f"Prior blackboard:\n{prior_blackboard.format_for_fast(current_frame_seq=base_frame_seq)}"
            if prior_blackboard is not None
            else "Prior blackboard: (none yet)\n"
        )
        act_txt = "\n".join(f"- {a}" for a in recent_actions[-10:]) or "- (none)"
        voice_txt = "\n".join(f"- {v}" for v in recent_voice[-8:]) or "- (none)"

        img_blocks: list[dict[str, Any]] = []
        timeline_desc = ""
        if timeline_frames:
            tl_lines = [
                f"[AUDIO-VISUAL TIMELINE anchored at VOICE ONSET (t=0.00s) for speech: \"{timeline_utterance}\"]"
            ]
            for idx_t, (_, lbl, fr) in enumerate(timeline_frames, 1):
                tl_lines.append(f"  Image {idx_t}: {lbl}")
                img_blocks.append({"type": "image_url", "image_url": {"url": fr.data_url()}})
            timeline_desc = "\n".join(tl_lines) + "\n"

        if snapshot_frame is not None:
            img_blocks.append({"type": "image_url", "image_url": {"url": snapshot_frame.data_url()}})
            res_txt = (
                f"Image {len(img_blocks)}: Current snapshot seq={snapshot_frame.seq} "
                f"({snapshot_frame.width}x{snapshot_frame.height} px) at {snapshot_frame.ts_str}."
            )
        else:
            res_txt = "No current snapshot screenshot attached."

        tl_instruction = (
            "IMPORTANT: An AUDIO-VISUAL TIMELINE is attached! Carefully inspect EACH timeline image, identify the exact "
            "visual subject, object, colors, and distinctive details of the `0.00s AT VOICE ONSET` anchor frame and any "
            "relative-offset frame referenced by the speech (e.g. previous = 1 transition BEFORE onset, two back = 2 transitions "
            "BEFORE onset, next = 1 transition AFTER onset, or mid-sentence correction). Write the EXACT visual description "
            "of the target item into `world_state` and `active_subgoal` so System 1 can pick it accurately!\n"
            if timeline_frames
            else ""
        )

        user_text = (
            f"Timestamp: {format_ts()}\n"
            f"Top-level goal:\n{goal}\n\n"
            f"{prior_txt}"
            f"Recent System-1 actions (up to step {step}):\n{act_txt}\n"
            f"Recent live voice utterances heard:\n{voice_txt}\n"
            f"{timeline_desc}{res_txt}\n\n"
            f"{tl_instruction}"
            "Analyze the live goal, visual state, and voice stream. Maintain an accurate symbolic world state "
            "(tracking rules, entity/target bindings, voice updates, negations/distractors, and progress). "
            "STRUCTURED DATA, CONTROLS & MULTI-CONSTRAINT ALIGNMENT: Always read any visible on-screen control legend "
            "(exact mouse drag vs keyboard bindings — e.g. drag to move, W/S up/down, Space grab/release) and task rules "
            "first and put them in `constraints` so System 1 never wastes turns pressing wrong keys! When the screen contains "
            "a spreadsheet/table, form, schedule grid, or entity-to-target mapping, ALWAYS verify exact row/column headers & "
            "order directly from the screenshot (do NOT assume source list order matches destination sheet order!), preserve "
            "existing row/column labels and pre-filled untouched cells, explicitly solve all active constraints/voice overrides "
            "(swaps, budget edits, formulas, stage/slot conflicts), and write the EXACT resolved mapping (e.g. "
            "`Row2(Name)=B2,C2,D2`, `Slot->Entity`, `Person->Order`) into `world_state` and `constraints` so System 1 never "
            "misaligns a cell or rule! "
            "PHYSICAL LATENCY LAW (~0.9s VLM RTT): Human instructions for timed visual cues often say 'don't press during "
            "preparation/Get-Ready, press on GO/NOW' assuming a 150ms human reflex. Because our vision-to-key pipeline takes "
            "~0.9s, pressing the instant a preparation/Get-Ready cue appears actually lands ~0.9s later right inside the GO/NOW "
            "window (whereas waiting for GO/NOW arrives ~1.5s late!). NEVER write 'wait for NOW/GO/impact' or "
            "'不要提前按键/等落地/等现在配音/动作发生瞬间' — ALWAYS write '看到准备/预备动作就立刻提前按键（不等待现在配音或落地瞬间），且不重复按同一事件'!\n"
            "Return STRICT JSON ONLY (ultra-concise, <=100 words total) with exact keys:\n"
            '{"world_state": string, "active_subgoal": string, "constraints": [string], "correction": string, "task_completed": boolean}'
        )
        user_content: Any = (
            [{"type": "text", "text": user_text}, *img_blocks] if img_blocks else user_text
        )

        snapshot_msgs = [
            {
                "role": "system",
                "content": (
                    "You are the asynchronous System-2 Strategic World-State Tracker for a real-time desktop AI agent. "
                    "You run in parallel with a fast System-1 motor executor (~0.9s vision-to-action RTT) that never pauses. "
                    "Synthesize concise symbolic world state, active target/rule bindings, and high-level course corrections "
                    "without inventing unverified pixel locations. "
                    "IMPORTANT LATENCY RULE (~0.9s VLM RTT): For fast timed visual cues with a preparation/Get-Ready (`准备`) "
                    "countdown bar or anticipation animation, NEVER write 'wait until impact / wait until NOW/GO / 等现在配音 / 等落地 / 动作发生瞬间' "
                    "(that guarantees arriving +1.3s late!). Always write that System 1 must PHASE-LEAD: fire `press KEY` IMMEDIATELY "
                    "when the preparation/anticipation cue first appears, with NO trailing `wait`, and avoid double-pressing the same event. "
                    "Output ONLY one valid JSON object."
                ),
            },
            {"role": "user", "content": user_content},
        ]
        llm_cfg = getattr(self.llm, "cfg", None)
        async_effort = getattr(llm_cfg, "async_reflect_reasoning_effort", None)
        try:
            res: LLMCallResult = await self.llm.reflect_low_thinking(
                snapshot_msgs,
                reasoning_effort_override=async_effort,
                max_tokens_override=384,
            )
        except TypeError:
            res = await self.llm.reflect_low_thinking(snapshot_msgs)
        try:
            bb = parse_blackboard_json(res.content, base_frame_seq=base_frame_seq, plan_epoch=plan_epoch)
        except Exception:
            bb = BlackboardState(
                world_state=prior_blackboard.world_state if prior_blackboard else "",
                active_subgoal=prior_blackboard.active_subgoal if prior_blackboard else "",
                constraints=list(prior_blackboard.constraints) if prior_blackboard else [],
                correction="",
                task_completed=False,
                base_frame_seq=base_frame_seq,
                plan_epoch=plan_epoch,
            )
        bb.elapsed_ms = res.elapsed_ms
        bb.usage = dict(res.usage)
        return bb

    async def _run_reflect_turn(
        self,
        *,
        prompt: str,
        memory: SharedKVCacheMemory32K,
        frame: ScreenFrame | None,
        extra_frames: list[ScreenFrame] | None,
        tag_prefix: str,
    ) -> ReflectionReport:
        # Append directly onto the shared multi-turn memory -> 100% prefix hit with the preceding call!
        evicted = memory.append_user(
            prompt,
            frame=frame,
            extra_frames=extra_frames,
            tag=f"{tag_prefix}_prompt",
        )
        messages = memory.messages()
        try:
            res: LLMCallResult = await self.llm.reflect_low_thinking(messages)
        except BaseException:
            # Preserve strict alternation, JSON protocol consistency, and 100% KV-cache prefix alignment on cancel
            interrupted_json = json.dumps(
                {
                    "task_completed": False,
                    "should_continue": False,
                    "next_action_plan": "interrupted by user",
                }
            )
            memory.append_assistant(interrupted_json, tag=f"{tag_prefix}_interrupted")
            raise
        memory.record_usage(res.usage)

        try:
            decision = parse_reflection_json(res.content)
        except Exception as exc:
            if not res.content.strip() and res.reasoning_content:
                decision = ReflectionDecision(
                    task_completed=False,
                    should_continue=True,
                    next_action_plan="Inspect the latest live screenshot directly and execute the immediate next action now.",
                )
            else:
                decision = ReflectionDecision(
                    task_completed=False,
                    should_continue=False,
                    next_action_plan=f"invalid reflection JSON: {exc}",
                )

        # Append the reflection JSON reply verbatim so the next fast-action call reuses 100% of this KV cache!
        reply_to_store = res.content.strip() or decision.model_dump_json()
        memory.append_assistant(reply_to_store, tag=f"{tag_prefix}_reply")

        return ReflectionReport(
            decision=decision,
            raw_content=reply_to_store,
            reasoning_content=res.reasoning_content,
            elapsed_ms=res.elapsed_ms,
            usage=res.usage,
            messages_sent=len(messages),
            evicted_before_call=evicted,
        )
