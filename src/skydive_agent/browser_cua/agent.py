"""MiniSkydive Browser-CUA Agent Engine (Baseline + RUA Dual-Brain Architecture).

Decoupled from `agisdk` at the core engine level so it runs and unit-tests cleanly
inside MiniSkydive's core `.venv`, while providing `create_real_agent_args()` for
seamless integration with `agisdk.REAL.harness`.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .action_parser import ParsedAgentTurn, parse_agent_response
from .axtree_som import (
    build_element_index,
    extract_page_telemetry,
    format_compact_axtree,
    image_to_data_url,
    render_som_screenshot,
)
from .llm_bridge import BrowserCUAClient, LLMConfigSpec, load_maas_credentials
from .safe_calc import safe_eval_calc

BASIC_ACTION_DOCS = """Available actions (emit exactly ONE valid Python-style call):
- click(bid: str) — click element by bid, e.g. click('42')
- fill(bid: str, value: str) — clear and type text into an input/textarea, e.g. fill('15', 'laptop')
- select_option(bid: str, options: str) — select dropdown option by label or value, e.g. select_option('23', 'Price: Low to High')
- press(bid: str, key_comb: str) — press key on element, e.g. press('15', 'Enter')
- clear(bid: str) — clear input field
- hover(bid: str) — hover mouse over element
- scroll(delta_x: float, delta_y: float) — scroll viewport (positive delta_y scrolls down, e.g. scroll(0, 500); negative scrolls up)
- noop(wait_ms: float = 1000) — wait for loading/animations
- send_msg_to_user(text: str) — FINISH task and send final response to user
- report_infeasible(reason: str) — report if task is truly impossible"""

EXTENDED_ACTION_DOCS = BASIC_ACTION_DOCS + """
- dblclick(bid: str) — double-click element
- focus(bid: str) — focus an element
- drag_and_drop(from_bid: str, to_bid: str) — drag element to target drop zone
- mouse_click(x: float, y: float) — click exact viewport pixel coordinates @(x,y) when bid click fails or targeting a <canvas>/slider position
- mouse_drag(from_x: float, from_y: float, to_x: float, to_y: float) — smooth pointer drag between viewport coordinates
- mouse_stroke(x1: float, y1: float, x2: float, y2: float, ...) — draw a continuous multi-waypoint polyline/freehand stroke across viewport coordinates (presses at (x1,y1), glides smoothly through all intermediate (x,y) waypoints, releases at last point; use 6–14 key vertices for closed polygons/contours and repeat (x1,y1) at the end to close)
- keyboard_press(key: str) — press key globally (e.g. 'Enter', 'Escape', 'Tab', 'ArrowDown', 'Backspace')
- keyboard_type(text: str) — type text into currently focused control (useful for custom comboboxes/date inputs)
- go_back() — browser Back button
- go_forward() — browser Forward button
- goto(url: str) — navigate directly to URL
- tab_focus(index: int) — switch browser tab"""

LIVE_WEB_EXTRA_DOCS = """
- search_web(query: str) — run a web search query directly in the browser (use to find official websites, articles, prices, specs, docs)
- scroll_element(bid: str, delta_y: float) — scroll INSIDE a specific inner scrollable sidebar, dropdown, or virtualized table container
- scroll_to_top() / scroll_to_bottom() — jump to top or bottom of the page
- extract_content() — extract clean structured text & tables from the top of the current page into observation context
- upload_file(bid: str, filename: str) — attach a harmless auto-generated SANDBOX dummy file (e.g. upload_file('9', 'resume.pdf')) to a file input. Give only a plain file NAME; real local/system paths are never accessible.
- new_tab(url: str) / tab_close() — open a URL in a new tab or close the current tab"""

CALC_TOOL_DOC = """
- run_calc(expr: str) — evaluate an exact deterministic Python math/set/date expression (e.g. run_calc("round(sum([2140.5, 3480.25]), 2)"), run_calc("len({7230, 7231} | {7230, 7540})"), or run_calc("days_between('2021-10-04', '2022-10-24')")). Always use run_calc instead of mental arithmetic whenever summing 4+ numbers, converting rates, deduplicating ID sets, or computing calendar day spans."""

FIND_IN_PAGE_DOC = """
- find_in_page(query: str) — search the ENTIRE full-page text (even 500KB+ specs/articles beyond extract_content truncation) for a case-insensitive phrase or '|'-separated terms (e.g. find_in_page('1.4.3|1.4.6|contrast ratio')) and return contextual excerpts."""


@dataclass
class BrowserCUAConfig:
    """Feature-flagged architecture configuration for clean AutoResearch ablations."""

    arch: str = "baseline"  # "baseline" | "rua_dual_brain"
    s1_model: str = "deepseek-v4-flash"
    s1_reasoning_effort: str = "low"
    s2_model: str = "deepseek-v4-flash"
    s2_reasoning_effort: str = "high"
    base_url: str = ""
    api_token: str = ""
    temperature: float = 0.1
    max_tokens: int = 12288
    timeout_s: float = 90.0

    # Observation / Grounding flags
    use_screenshot: bool = True
    use_prev_screenshot: bool = False
    use_axtree: bool = True
    use_compact_axtree: bool = False
    axtree_max_chars: int = 80000
    use_som: bool = False
    use_element_index: bool = False
    element_index_max: int = 250
    include_center_coords: bool = False
    screenshot_max_width: int = 1280
    screenshot_quality: int = 82

    # Action space & RUA Dual-Brain flags
    use_extended_actions: bool = False
    live_web_mode: bool = False
    use_multiaction: bool = False
    max_steps: int = 25
    use_structured_memory: bool = False
    memory_max_chars: int = 4000
    use_stagnation_recovery: bool = False
    stagnation_threshold: int = 2
    use_crop_zoom_recovery: bool = False
    use_s2_verifier: bool = False
    use_zero_trust_verifier: bool = False
    max_verifier_rejections: int = 2
    use_s2_initial_plan: bool = False
    # RUA v6 General Primitives
    use_evidence_ledger: bool = False
    evidence_ledger_max_pages: int = 12
    evidence_ledger_chars_per_page: int = 2400
    use_calc_and_find_tools: bool = False
    # RUA v7 General Primitives
    use_spa_view_ledger: bool = False
    use_modal_safe_multiaction: bool = False
    use_final_step_terminal_guard: bool = False
    # RUA v8 Canvas & Spatial Grounding Primitives
    use_canvas_som_ruler: bool = False
    history_window: int = 40
    trace_dir: str = ""


@dataclass
class StepTrace:
    step: int
    url: str
    action: str
    thought: str = ""
    memory: str = ""
    next_goal: str = ""
    last_action_error: str = ""
    parse_mode: str = ""
    brain: str = "S1"
    s2_verdict: str = ""
    stagnation_count: int = 0
    elapsed_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    axtree_chars: int = 0


def extract_goal_text(obs: dict[str, Any]) -> str:
    goal_obj = obs.get("goal_object")
    if isinstance(goal_obj, list):
        parts = []
        for item in goal_obj:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        joined = "\n".join(p.strip() for p in parts if p and p.strip())
        if joined:
            return joined
    if isinstance(obs.get("goal"), str) and obs["goal"].strip():
        return obs["goal"].strip()
    return str(goal_obj or "")


class MiniSkydiveBrowserCUAAgent:
    """Core browser CUA agent supporting Baseline and RUA Dual-Brain modes."""

    def __init__(
        self,
        cfg: BrowserCUAConfig,
        *,
        s1_client: BrowserCUAClient | None = None,
        s2_client: BrowserCUAClient | None = None,
    ):
        self.cfg = cfg
        base_url, token, default_model = load_maas_credentials()
        resolved_url = cfg.base_url or base_url
        resolved_token = cfg.api_token or token

        self._s1 = s1_client or BrowserCUAClient(
            LLMConfigSpec(
                base_url=resolved_url,
                api_token=resolved_token,
                model=cfg.s1_model or default_model,
                reasoning_effort=cfg.s1_reasoning_effort,
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
                timeout_s=cfg.timeout_s,
            )
        )
        self._s2 = s2_client or BrowserCUAClient(
            LLMConfigSpec(
                base_url=resolved_url,
                api_token=resolved_token,
                model=cfg.s2_model or cfg.s1_model or default_model,
                reasoning_effort=cfg.s2_reasoning_effort,
                temperature=0.1,
                max_tokens=max(cfg.max_tokens, 1600),
                timeout_s=max(cfg.timeout_s, 90.0),
            )
        )
        self.reset()

    def reset(self) -> None:
        self.step_count: int = 0
        self.traces: list[StepTrace] = []
        self.working_memory: str = ""
        self.strategic_plan: str = ""
        self.last_fingerprint: str = ""
        self.prev_screenshot_url: str | None = None
        self.stagnation_streak: int = 0
        self.loop_reason: str = ""
        self.verifier_rejections: int = 0
        self.placeholder_rejections: int = 0
        self.last_verifier_feedback: str = ""
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.s2_calls: int = 0
        self.task_id: str = ""
        self.goal_text: str = ""
        self.evidence_ledger: dict[str, str] = {}
        self.initial_url_ledger: dict[str, str] = {}
        self.tool_evidence_ledger: list[str] = []
        self.current_view_key: str = ""
        self.current_digest_hash: str = ""
        self.calc_ledger: list[str] = []

    def _build_action_docs(self) -> str:
        docs = EXTENDED_ACTION_DOCS if self.cfg.use_extended_actions else BASIC_ACTION_DOCS
        if self.cfg.live_web_mode:
            docs += LIVE_WEB_EXTRA_DOCS
            if self.cfg.use_calc_and_find_tools:
                docs += FIND_IN_PAGE_DOC
        if self.cfg.use_calc_and_find_tools:
            docs += CALC_TOOL_DOC
        return docs

    def _record_page_evidence(self, url: str, raw_ax: str, extra_page_text: str) -> None:
        """Deterministically capture an objective DOM/calculation digest directly from harness observations."""
        if extra_page_text:
            for ln in extra_page_text.splitlines():
                if ln.startswith("[CALC VERIFIED]") and ln not in self.calc_ledger:
                    self.calc_ledger.append(ln)
                    if len(self.calc_ledger) > 16:
                        self.calc_ledger.pop(0)

            if self.cfg.use_spa_view_ledger:
                for chunk in extra_page_text.split("\n\n[FIND_IN_PAGE"):
                    blk = ("[FIND_IN_PAGE" + chunk) if not chunk.startswith("[FIND_IN_PAGE") and "[FIND_IN_PAGE" in extra_page_text and chunk != extra_page_text.split("\n\n[FIND_IN_PAGE")[0] else chunk
                    blk = blk.strip()
                    if blk.startswith("[FIND_IN_PAGE") and "(No matches found" not in blk:
                        entry = f"(Step {self.step_count} @ {url})\n{blk[:1500]}"
                        sig = blk.splitlines()[0]
                        self.tool_evidence_ledger = [e for e in self.tool_evidence_ledger if sig not in e]
                        self.tool_evidence_ledger.append(entry)
                        if len(self.tool_evidence_ledger) > 8:
                            self.tool_evidence_ledger.pop(0)
                if "## Extracted Tables" in extra_page_text:
                    tbl_sec = extra_page_text.split("## Page Text", 1)[0].strip()
                    if tbl_sec:
                        t_entry = f"(Step {self.step_count} @ {url})\n{tbl_sec[:1500]}"
                        t_hash = hashlib.sha1(tbl_sec.encode("utf-8", "ignore")).hexdigest()[:10]
                        if not any(t_hash in e for e in self.tool_evidence_ledger):
                            self.tool_evidence_ledger.append(f"[tbl:{t_hash}] {t_entry}")
                            if len(self.tool_evidence_ledger) > 8:
                                self.tool_evidence_ledger.pop(0)

        if not self.cfg.use_evidence_ledger or not url or url == "about:blank":
            return

        digest_parts: list[str] = []
        if extra_page_text and not self.cfg.use_spa_view_ledger:
            if extra_page_text.startswith("[FIND_IN_PAGE"):
                digest_parts.append(extra_page_text[:1400])
            elif "## Extracted Tables" in extra_page_text:
                tbl_sec = extra_page_text.split("## Page Text", 1)[0].strip()
                if tbl_sec:
                    digest_parts.append(tbl_sec[:1400])

        content_lines: list[str] = []
        for raw_ln in (raw_ax or "").splitlines():
            s = raw_ln.strip()
            if not s:
                continue
            if s.startswith("RootWebArea ") or "StaticText " in s:
                content_lines.append(s)
            elif any(
                tok in s
                for tok in (
                    " heading ",
                    " alert ",
                    " status ",
                    " dialog ",
                    " gridcell ",
                    "value='",
                    "checked=True",
                    "checked=true",
                    "selected=True",
                )
            ):
                content_lines.append(s)
            if sum(len(x) + 1 for x in content_lines) >= self.cfg.evidence_ledger_chars_per_page:
                break

        if content_lines:
            digest_parts.append("\n".join(content_lines))
        digest = "\n".join(digest_parts).strip()
        if not digest:
            return
        capped = digest[: self.cfg.evidence_ledger_chars_per_page]
        if self.cfg.use_spa_view_ledger:
            d_hash = hashlib.sha1(capped.encode("utf-8", "ignore")).hexdigest()[:8]
            self.current_digest_hash = d_hash
            if url not in self.initial_url_ledger:
                self.initial_url_ledger[url] = f"(Initial Baseline at Step {self.step_count} | hash={d_hash})\n{capped[:1400]}"
            view_key = f"{url} [view:{d_hash}]"
            self.current_view_key = view_key
            if view_key in self.evidence_ledger:
                del self.evidence_ledger[view_key]
            self.evidence_ledger[view_key] = f"(Step {self.step_count})\n{capped}"
        else:
            # Maintain MRU order across distinct visited URLs (RUA v6)
            if url in self.evidence_ledger:
                del self.evidence_ledger[url]
            self.evidence_ledger[url] = f"(Step {self.step_count})\n{capped}"
        while len(self.evidence_ledger) > self.cfg.evidence_ledger_max_pages:
            oldest_key = next(iter(self.evidence_ledger))
            del self.evidence_ledger[oldest_key]

    def _format_evidence_ledger(self, *, exclude_url: str = "") -> str:
        if not self.cfg.use_evidence_ledger and not self.calc_ledger and not self.tool_evidence_ledger:
            return ""
        sections: list[str] = []
        if self.calc_ledger:
            sections.append("## Verified Calculations (Exact AST Scratchpad)\n" + "\n".join(self.calc_ledger))
        if self.cfg.use_spa_view_ledger and self.tool_evidence_ledger:
            sections.append(
                "## Harness-Captured Search & Table Excerpts\n" + "\n\n".join(self.tool_evidence_ledger)
            )
        if self.cfg.use_spa_view_ledger and exclude_url and exclude_url in self.initial_url_ledger:
            init_snap = self.initial_url_ledger[exclude_url]
            if f"hash={self.current_digest_hash}" not in init_snap:
                sections.append(
                    "## Initial Baseline State of Current URL (Pre-Action Reference)\n"
                    f"### URL: {exclude_url} {init_snap}"
                )
        if self.cfg.use_evidence_ledger and self.evidence_ledger:
            if self.cfg.use_spa_view_ledger:
                prior_items = [
                    f"### {k} {snap}"
                    for k, snap in self.evidence_ledger.items()
                    if k != self.current_view_key
                ]
            else:
                prior_items = [
                    f"### URL: {u} {snap}"
                    for u, snap in self.evidence_ledger.items()
                    if u != exclude_url
                ]
            if prior_items:
                sections.append(
                    "## Prior Visited Pages & SPA Views (Harness-Recorded DOM Ground Truth)\n"
                    + "\n\n".join(prior_items)
                )
        return "\n\n".join(sections)

    def _enforce_modal_safe_multiaction(self, action: str, ax_str: str) -> str:
        """Truncate risky multi-click batches after any overlay/dialog/navigation trigger click."""
        sub_calls = [c.strip() for c in (action or "").splitlines() if c.strip()]
        if len(sub_calls) <= 1:
            return action
        bid_meta: dict[str, tuple[str, str]] = {}
        for ln in (ax_str or "").splitlines():
            m = re.match(r"^\s*\[([^\]]+)\]\s+(\S+)\s*(.*)$", ln)
            if m and m.group(1) not in bid_meta:
                bid_meta[m.group(1)] = (m.group(2).lower(), m.group(3).lower())

        overlay_roles = {"menuitem", "menuitemcheckbox", "menuitemradio", "option", "gridcell", "tab", "link"}
        lifecycle_kw = re.compile(
            r"\b(close|cancel|discard|delete|trash|remove|save|submit|confirm|create|invite|apply|switch|older|newer|next|prev|previous|search|clear)\b"
        )
        kept: list[str] = []
        for idx, call in enumerate(sub_calls):
            kept.append(call)
            if idx + 1 >= len(sub_calls) or not call.startswith("click("):
                continue
            bid = self._extract_target_bid(call)
            next_bid = self._extract_target_bid(sub_calls[idx + 1])
            if bid and next_bid == bid:
                # Repeated click on the exact same stepper / month-advance button is safe
                continue
            if bid and bid in bid_meta:
                role, rest = bid_meta[bid]
                if role in overlay_roles or "[in-menu]" in rest:
                    break
                if role == "button" and lifecycle_kw.search(rest):
                    break
        return "\n".join(kept)

    @staticmethod
    def _is_placeholder_answer(action: str) -> bool:
        """True if a send_msg_to_user(...) payload carries no real content ("", "...", "<answer>", "TBD")."""
        body = action[len("send_msg_to_user(") :].rstrip()
        if body.endswith(")"):
            body = body[:-1]
        body = body.strip().strip("'\"").strip()
        alnum = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "", body)
        if len(alnum) < 2:
            return True
        return body.lower() in {"<answer>", "answer", "tbd", "todo", "final answer", "<final answer>", "done"}

    @staticmethod
    def _extract_target_bid(action: str) -> str | None:
        m = re.match(r"^[a-z_]+\(\s*['\"]([a-zA-Z0-9_-]+)['\"]", (action or "").strip())
        return m.group(1) if m else None

    def _detect_action_loop(self) -> str:
        """Detect period-1 repeats, period-2 oscillations, go_back() ping-pong, or same-bid thrashing."""
        actions = [t.action for t in self.traces]
        if len(actions) >= 2 and actions[-1] == actions[-2] and not actions[-1].startswith("scroll("):
            return f"Repeated identical action `{actions[-1]}` twice in a row."
        if len(actions) >= 4 and actions[-1] == actions[-3] and actions[-2] == actions[-4]:
            return f"Oscillating period-2 loop between `{actions[-2]}` and `{actions[-1]}`."
        # Catch click -> go_back -> click -> go_back loops even when DOM bids regenerate on navigation
        recent_6 = actions[-6:]
        if actions and actions[-1].startswith("go_back(") and sum(1 for a in recent_6 if a.startswith("go_back(")) >= 2:
            return "Repeated `go_back()` ping-pong loop (2+ back navigations in last 6 steps). Use filters, search, or track visited items by name instead of reopening the same listing."
        if len(actions) >= 4:
            recent_bids = [self._extract_target_bid(a) for a in actions[-4:]]
            if recent_bids[-1] and recent_bids.count(recent_bids[-1]) >= 3:
                return f"Targeted the same element bid `[{recent_bids[-1]}]` {recent_bids.count(recent_bids[-1])} times in the last 4 steps without making progress."
        return ""

    def close(self) -> None:
        self._save_trace_if_configured()
        self._s1.close()
        if self._s2 is not self._s1:
            self._s2.close()

    def _save_trace_if_configured(self) -> None:
        if not self.cfg.trace_dir or not self.traces:
            return
        try:
            out_dir = Path(self.cfg.trace_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            safe_id = (self.task_id or f"task_{int(time.time())}").replace("/", "_")
            payload = {
                "task_id": self.task_id,
                "goal": self.goal_text,
                "arch": self.cfg.arch,
                "s1_model": self.cfg.s1_model,
                "s2_model": self.cfg.s2_model,
                "total_steps": len(self.traces),
                "s2_calls": self.s2_calls,
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_completion_tokens": self.total_completion_tokens,
                "final_memory": self.working_memory,
                "steps": [dataclasses.asdict(t) for t in self.traces],
            }
            (out_dir / f"{safe_id}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _prepare_observation(self, obs: dict[str, Any]) -> tuple[str, str | None, str, str]:
        """Return `(axtree_str, image_data_url, telemetry_header, fingerprint)`."""
        url = str(obs.get("url") or "")
        raw_ax = str(obs.get("axtree_txt") or "")
        ep = obs.get("extra_element_properties") or {}
        focused = obs.get("focused_element_bid")

        telemetry = extract_page_telemetry(
            url=url,
            open_pages_urls=obs.get("open_pages_urls"),
            active_page_index=obs.get("active_page_index", 0),
            focused_element_bid=focused,
            extra_element_properties=ep,
            axtree_txt=raw_ax,
        )

        if self.cfg.use_compact_axtree:
            ax_str = format_compact_axtree(
                raw_ax,
                ep,
                max_chars=self.cfg.axtree_max_chars,
                include_center_coords=self.cfg.include_center_coords,
            )
        else:
            # Simple baseline truncation
            ax_str = raw_ax[: self.cfg.axtree_max_chars]
            if len(raw_ax) > self.cfg.axtree_max_chars:
                ax_str += "\n... [truncated]"

        if self.cfg.use_element_index and ep:
            elem_idx = build_element_index(raw_ax, ep, max_items=self.cfg.element_index_max)
            if elem_idx:
                ax_str = f"# Visible Interactive Controls (bid & center coords)\n{elem_idx}\n\n# Accessibility Tree\n{ax_str}"

        img_url: str | None = None
        prev_compact_url: str | None = None
        if self.cfg.use_screenshot and obs.get("screenshot") is not None:
            raw_shot = obs["screenshot"]
            shot = (
                render_som_screenshot(raw_shot, ep, use_canvas_ruler=self.cfg.use_canvas_som_ruler)
                if (self.cfg.use_som and ep)
                else raw_shot
            )
            img_url = image_to_data_url(
                shot,
                max_width=self.cfg.screenshot_max_width,
                quality=self.cfg.screenshot_quality,
            )
            if self.cfg.use_prev_screenshot:
                # Always store RAW unannotated screenshot for prev-frame diff so stale SoM bids never leak!
                prev_compact_url = image_to_data_url(raw_shot, max_width=800, quality=72)

        return ax_str, img_url, telemetry.to_prompt_header(), telemetry.fingerprint, prev_compact_url

    def _format_history(self) -> str:
        if not self.traces:
            return "(no previous actions yet)"
        recent = self.traces[-self.cfg.history_window :]
        lines = []
        for tr in recent:
            err_note = f" | ERR: {tr.last_action_error[:140]}" if tr.last_action_error else ""
            goal_note = f" ({tr.next_goal[:90]})" if tr.next_goal else ""
            act_inline = tr.action.replace("\n", " ; ")
            lines.append(f"Step {tr.step} [{tr.brain}]: {act_inline}{goal_note}{err_note}")
        return "\n".join(lines)

    def _build_baseline_messages(
        self,
        goal: str,
        url: str,
        ax_str: str,
        img_url: str | None,
        last_error: str,
    ) -> list[dict[str, Any]]:
        action_docs = self._build_action_docs()
        sys_prompt = (
            "You are a web browser assistant. Review the user's goal, the current page accessibility tree, "
            "and screenshot, then output your next single browser action inside a fenced code block like:\n"
            "```click('12')```\n"
            "Only call send_msg_to_user('...') once the entire task is genuinely completed.\n\n"
            + action_docs
        )
        user_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"# Goal\n{goal}\n\n"
                    f"# Current URL\n{url}\n\n"
                    f"# Past Actions\n{self._format_history()}\n"
                    + (f"\n# Last Action Error\n{last_error}\n" if last_error else "")
                    + f"\n# Accessibility Tree\n{ax_str}\n\n"
                    "Think briefly and output ONE valid action inside ```...```."
                ),
            }
        ]
        if img_url:
            user_parts.append({"type": "image_url", "image_url": {"url": img_url, "detail": "auto"}})
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_parts},
        ]

    def _build_crop_zoom_url(self, obs: dict[str, Any], target_bid: str | None) -> str | None:
        """Crop and 2.5x zoom around a stuck element's bounding box for pixel-precise S2 recovery."""
        if not target_bid or obs.get("screenshot") is None:
            return None
        ep = obs.get("extra_element_properties") or {}
        props = ep.get(target_bid)
        if not props or not props.get("bbox"):
            return None
        try:
            from PIL import Image

            raw = obs["screenshot"]
            img = raw if isinstance(raw, Image.Image) else Image.fromarray(raw)
            if img.mode != "RGB":
                img = img.convert("RGB")
            x, y, w, h = [float(v) for v in props["bbox"]]
            cx, cy = x + w / 2.0, y + h / 2.0
            pad_x = max(140.0, w * 1.4)
            pad_y = max(90.0, h * 1.8)
            left = max(0, int(round(cx - pad_x)))
            top = max(0, int(round(cy - pad_y)))
            right = min(img.width, int(round(cx + pad_x)))
            bottom = min(img.height, int(round(cy + pad_y)))
            if right - left < 24 or bottom - top < 24:
                return None
            crop = img.crop((left, top, right, bottom))
            zoomed = crop.resize(
                (min(960, int(crop.width * 2)), min(720, int(crop.height * 2))),
                Image.Resampling.LANCZOS,
            )
            return image_to_data_url(zoomed, max_width=960, quality=85)
        except Exception:
            return None

    def _build_rua_messages(
        self,
        goal: str,
        telemetry_header: str,
        ax_str: str,
        img_url: str | None,
        last_error: str,
        *,
        is_stagnant: bool = False,
        verifier_feedback: str = "",
        crop_zoom_url: str | None = None,
        extra_page_text: str = "",
    ) -> list[dict[str, Any]]:
        action_docs = self._build_action_docs()
        som_note = (
            "The screenshot has color-coded Set-of-Mark `[bid]` badges matching the bids in the Accessibility Tree. "
            if self.cfg.use_som
            else ""
        )
        live_web_rules = (
            "\n8. Live-Web Research, Evidence & Honesty Rules:\n"
            "   - If starting from a blank page or needing an external website, use `search_web('...')` or `goto('https://...')` immediately.\n"
            "   - For information retrieval / comparison / research tasks: use `extract_content()` when reading long articles, tables, specs, or pricing lists; collect ALL requested fields accurately with exact numbers, units, URLs, and dates.\n"
            "   - STRICT CAPTCHA RULE: NEVER attempt to solve, click through, or bypass any CAPTCHA, reCAPTCHA, hCaptcha, or Cloudflare 'Verify you are human' challenge. If blocked by a CAPTCHA/anti-bot gate, immediately call `report_infeasible('Blocked by CAPTCHA / anti-bot verification on <site>')`.\n"
            "   - Use websites through their normal public pages. Do NOT route around a blocked/unavailable site via third-party scraping or reader proxies, scraped private API keys, or other circumvention; if the required site is unavailable, say so honestly in your final answer.\n"
            "   - Final answers must answer EXACTLY the question asked: re-read the goal, give the single specific value/entity/count requested (with every requested field, link, and unit), and do not hedge with over-inclusive alternatives or substitute a related quantity (e.g. number of records vs number of individuals).\n"
            if self.cfg.live_web_mode
            else ""
        )
        sys_prompt = f"""You are MiniSkydive RUA Browser-CUA, an expert autonomous web agent operating a real browser.
{som_note}
# Critical Web Execution Rules
1. Satisfy EVERY single constraint in the user's goal — AND respect scope boundaries:
   - Do NOT over-act! If the user asks to "Find", "Show", or "Search" options (without asking to buy/book/order), stay on the filtered results/listing and report the verified results — NEVER place an unsolicited booking or order!
   - Conversely, for explicit transactional goals (Order, Book, Send, Reply, Create, Delete, Archive, Invite, Hire, Submit), you MUST click the final Confirm/Submit/Send/Place Order button AND verify the confirmation state on screen before calling `send_msg_to_user(...)`.
   - Pre-Commit Check: Before any irreversible action (Place Order, Book, Delete, Archive, Send), double-check that the exact target entity, attributes, quantities, and action workflow match every requirement of the goal.
2. NEVER stop halfway or fabricate facts! Every name, number, price, date, count, or URL reported in `send_msg_to_user(...)` MUST come directly from verified on-screen content.
3. For dropdowns, autocomplete inputs, and composite form controls:
   - After typing into an autocomplete input with `fill`, check if a suggestion list appeared and CLICK the matching suggestion or press `Enter`.
   - On search, filter, modal, and scheduling forms:
     * Before populating fields when multiple creation modes exist, check that the open form mode actually contains controls for EVERY requested attribute (such as recurrence or categories); inside any open modal/dialog, inspect and set ALL relevant dropdowns/radios/toggles rather than leaving project or type bindings on unassigned defaults.
     * Configure ALL requested parameters and breakdowns before executing Search/Save, and verify the rendered filter chips or field values on screen match the goal!
   - NEVER give up with `report_infeasible` unless blocked by a real CAPTCHA/login wall or truly impossible after exhausting search, filters, and pagination.
4. For scrolling, overlays, inner lists, and unlabeled icons:
   - If an option inside an open dropdown/listbox (`[in-menu]`) OR an item inside an off-screen scrollable list/sidebar appears in the AX-tree, you can `click(bid)` it DIRECTLY (Playwright auto-scrolls the inner container!). To scroll an inner sidebar/list manually, use `scroll_element(bid, 500)` or `hover(bid_inside_list)` before `scroll(0, 500)`.
   - If a target button near the bottom/corner is partially covered by a floating chat bar or popup, `scroll(0, 300)` so the target moves into the clear center of the viewport.
   - Visually inspect unlabeled icon buttons (trash can = Delete, envelope = Mark read/unread, checkbox = Select, magnifying glass = Search, three dots `...` = More menu) in the screenshot instead of wasting many steps hovering each icon one by one.
5. Maintain rich, accurate persistent `memory`: record all verified facts, names, visited items (so you never reopen the same listing twice), prices, dates, IDs, and completed vs remaining sub-steps.
6. Multi-surface discovery, strict identity & range pagination:
   - NEVER rationalize a near-homograph, partial name match with a different given/family name, or broader sibling category as "likely the target"! If the exact named entity is not in the default view, inspect secondary navigation tabs, directories, proposals/rosters, and pagination (`>`) AND check the Off-screen section of the AX-tree.
   - When collecting or counting items matching a numeric/date range (`< X`, `<= X`, `>= X`) across sorted pages, continue paginating until the sort column crosses boundary `X` rather than stopping after page 1. If an in-app search query does not filter by status/attribute as expected, inspect the sort/status column directly across pages.
7. If a `click(bid)` failed, toggled back and forth, or had no visible effect, IMMEDIATELY switch strategy: compare Previous vs Current screenshot to see what changed, inspect modals/dropdowns at the bottom of the AX-tree, check for a `...` menu or parent/child control, use `mouse_click(x, y)` on its exact `@(x,y)` coordinate, press `Enter`/`Escape`, or choose a different UI control.{live_web_rules}

{action_docs}

# Output Format (STRICT JSON ONLY)
Return a single JSON object with keys:
- "thought": concise analysis of what changed since last step and current page state vs goal requirements (1-3 sentences)
- "memory": updated persistent scratchpad of verified facts & completed/remaining sub-steps (keep concise, <= 1500 chars)
- "next_goal": immediate purpose of this action (<= 100 chars)
- "action": {"1 to 3 newline-separated valid BrowserGym actions (ONLY batch deterministic steps on ALREADY-VISIBLE controls, e.g. fill + click Submit, fill + press Enter, or clicking '+' twice; NEVER batch clicks on a dropdown/modal that has not opened yet, and NEVER batch with send_msg_to_user!)" if self.cfg.use_multiaction else "exactly ONE valid BrowserGym action string (e.g. \"click('42')\" or \"fill('18', 'neck pillow')\")"}"""

        advisory_blocks: list[str] = []
        remaining_steps = max(0, self.cfg.max_steps - self.step_count)
        if remaining_steps <= 6:
            advisory_blocks.append(
                f"# STEP BUDGET ALERT: Step {self.step_count}/{self.cfg.max_steps} (ONLY {remaining_steps} steps left!)\n"
                "Prioritize completing the primary goal/Submit/Confirm button DECISIVELY now. Avoid redundant checks, backtracking, or low-value hovers."
            )
        if self.strategic_plan:
            advisory_blocks.append(f"# System-2 Strategic Plan\n{self.strategic_plan}")
        if self.working_memory:
            advisory_blocks.append(f"# Persistent Working Memory\n{self.working_memory}")
        if last_error:
            advisory_blocks.append(f"# Last Action Error (MUST FIX)\n{last_error}")
        if is_stagnant:
            loop_detail = f" Trigger: {self.loop_reason}" if self.loop_reason else ""
            advisory_blocks.append(
                f"# STAGNATION / LOOP-BREAKER ALERT (streak={self.stagnation_streak}).{loop_detail}\n"
                "Your previous action(s) are NOT advancing toward the goal. STRICTLY FORBIDDEN to repeat the same action or oscillate on the same bid!\n"
                "Choose a genuinely different strategy right now:\n"
                "- Check if a modal/popover/dropdown is ALREADY open in the screenshot or bottom of the AX-tree.\n"
                "- For autocomplete/search inputs: click a visible suggestion item or press `keyboard_press('Enter')` instead of re-typing/clearing.\n"
                "- Try `mouse_click(x, y)` using the control's `@(x,y)` coordinate, `scroll(0, 500)`, `keyboard_press('Escape')`, or navigate via a different menu/search path."
            )
        if verifier_feedback:
            advisory_blocks.append(
                f"# SYSTEM-2 VERIFIER REJECTED EARLY FINISH (MUST COMPLETE)\n{verifier_feedback}"
            )
        ledger_block = self._format_evidence_ledger(exclude_url=str(telemetry_header.splitlines()[0].replace("URL: ", "").strip()))
        if ledger_block:
            advisory_blocks.append(
                f"# Harness-Verified Prior Page & Calculation Ledger\n{ledger_block}"
            )

        advisory_text = ("\n\n" + "\n\n".join(advisory_blocks)) if advisory_blocks else ""
        extra_text_block = f"\n\n# Extracted Page Text / Content\n{extra_page_text[:20000]}" if extra_page_text else ""
        user_text = (
            f"# Goal\n{goal}\n\n"
            f"# Browser State (Step {self.step_count}/{self.cfg.max_steps})\n{telemetry_header}"
            f"{advisory_text}\n\n"
            f"# Action History\n{self._format_history()}\n\n"
            f"# Page Elements & Accessibility Tree\n{ax_str}{extra_text_block}\n\n"
            "Return ONLY the JSON object with thought, memory, next_goal, and action."
        )
        user_parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        if self.cfg.use_prev_screenshot and self.prev_screenshot_url:
            user_parts.append({"type": "text", "text": "# Previous Step Screenshot (BEFORE your last action)"})
            user_parts.append({"type": "image_url", "image_url": {"url": self.prev_screenshot_url, "detail": "low"}})
        if img_url:
            if self.cfg.use_prev_screenshot and self.prev_screenshot_url:
                user_parts.append({"type": "text", "text": "# Current Step Screenshot (AFTER your last action)"})
            user_parts.append({"type": "image_url", "image_url": {"url": img_url, "detail": "auto"}})
        if crop_zoom_url:
            user_parts.append({"type": "text", "text": "# 2x Crop-Zoom Around Stuck Control (inspect icon/overlay precisely)"})
            user_parts.append({"type": "image_url", "image_url": {"url": crop_zoom_url, "detail": "high"}})

        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_parts},
        ]

    def _run_s2_initial_plan(self, goal: str, telemetry_header: str, ax_str: str, img_url: str | None) -> str:
        """Optional System-2 step-1 decomposition for complex multi-constraint goals."""
        self.s2_calls += 1
        sys_prompt = (
            "You are System-2 Strategic Planner for a web agent. Decompose the user's goal into a crisp, "
            "numbered checklist (3-6 concrete steps) listing every exact constraint (names, dates, quantities, "
            "filters, confirmation/submit requirements) that MUST be satisfied. Be concise (<= 160 words)."
        )
        user_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"# Goal\n{goal}\n\n"
                    f"# Initial Browser State\n{telemetry_header}\n\n"
                    f"# Initial Page Preview\n{ax_str[:5000]}\n\n"
                    "Produce the concise execution checklist."
                ),
            }
        ]
        if img_url:
            user_parts.append({"type": "image_url", "image_url": {"url": img_url, "detail": "low"}})
        try:
            resp = self._s2.complete(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_parts}],
                max_tokens=450,
            )
            self.total_prompt_tokens += resp.prompt_tokens
            self.total_completion_tokens += resp.completion_tokens
            return resp.content.strip()[:800]
        except Exception:
            return ""

    def _run_s2_pre_finish_verifier(
        self,
        *,
        goal: str,
        proposed_action: str,
        telemetry_header: str,
        ax_str: str,
        img_url: str | None,
        extra_page_text: str = "",
    ) -> tuple[bool, str, str | None]:
        """System-2 strict gate before `send_msg_to_user` or `report_infeasible` terminates the episode.

        When `use_zero_trust_verifier=True`, S1's subjective `working_memory` is deliberately
        WITHHELD to prevent correlated self-confirmation bias — S2 must verify every atomic
        goal requirement directly from raw on-screen evidence and the action history.
        """
        self.s2_calls += 1
        action_docs = self._build_action_docs()
        zero_trust_note = (
            "\nZERO-TRUST ADVERSARIAL AUDIT PROTOCOL:\n"
            "- Be SKEPTICAL of the fast agent's claim in `proposed_action`! Treat it as UNVERIFIED until proven by direct on-screen evidence in the Screenshot, Accessibility Tree, and (when present) the Harness-Verified Prior Page & Calculation Ledger.\n"
            "- For multi-page or multi-tab synthesis tasks where earlier pages are no longer on screen, `# Harness-Verified Prior Page & Calculation Ledger` contains objective DOM text/tables and exact calculator outputs recorded directly by the browser harness on prior steps (NOT self-reported by the agent) — use it alongside the current page to verify multi-page sums, joins, and comparisons without forcing redundant page re-visits.\n"
            "- Break the User Goal into atomic requirements and check EACH ONE character-by-character: exact entity/identifier spelling (NEVER approve a near-homograph or similarly named substitute!), exact action type, exact parameters/filters/counts, and whether final submission confirmation is visible on screen.\n"
            "- READ-ONLY ISOLATION: If the current screen (plus Harness-Verified Prior Page Ledger for multi-page tasks) ALREADY satisfies every requirement, APPROVE immediately — do NOT emit a click that opens popups or disrupts the valid final page state!\n"
            if self.cfg.use_zero_trust_verifier
            else ""
        )
        sys_prompt = f"""You are System-2 Strict Completion Verifier for a browser agent.
The fast agent wants to FINISH the task by executing:
`{proposed_action}`
{zero_trust_note}
Audit EVERY SINGLE requirement of the User Goal against the actual current page screenshot, Accessibility Tree, and Action History:
1. For transactional goals (ordering, booking, messaging, emailing, scheduling, updating profile/settings, posting/applying, cancelling): did the agent ACTUALLY click the final Submit/Confirm/Send/Place Order/Save button AND does the current page show confirmation/saved state (NOT still on cart, checkout form, draft modal, or review screen)?
2. Are ALL explicit constraints strictly verified on screen (exact entity/recipient/item spelling — never a similarly named substitute!, exact dates/times, exact counts/quantities/limits, and exact filter state)?
3. If the proposed action is `report_infeasible(...)`: REJECT IT unless blocked by a real CAPTCHA/anti-bot/login wall or truly contradictory after exhausting search/filter/date/time pickers and scrolling!
4. For search/filter/information-extraction goals: verify the rendered filter chips/URL/page state AND the text in `send_msg_to_user(...)` accurately and completely answer EVERY part of the user's request without fabricating or omitting required items.
5. The text inside `send_msg_to_user(...)` is the ONLY thing the user receives. REJECT if it is empty, a placeholder (e.g. '...'), truncated, or omits any requested item/value/link — even if the browsing itself was complete.

{action_docs}

Return STRICT JSON ONLY:
{{
  "approved": true or false,
  "reason": "1-2 sentence evidence-backed audit verdict",
  "missing_steps": "if approved is false, exact remaining action(s) needed; else empty string",
  "override_action": "if approved is false, provide the immediate next valid action to fix/complete it; if approved is true, you may optionally refine send_msg_to_user(...) or leave empty string"
}}"""
        memory_section = (
            ""
            if self.cfg.use_zero_trust_verifier
            else f"# Working Memory\n{self.working_memory or '(none)'}\n\n"
        )
        extra_text_section = (
            f"# Extracted Page Text\n{extra_page_text[:15000]}\n\n" if extra_page_text else ""
        )
        cur_url_hdr = str(telemetry_header.splitlines()[0].replace("URL: ", "").strip()) if telemetry_header else ""
        ledger_txt = self._format_evidence_ledger(exclude_url=cur_url_hdr)
        ledger_section = (
            f"# Harness-Verified Prior Page & Calculation Ledger (Objective DOM Ground Truth — NOT Agent Claims)\n{ledger_txt}\n\n"
            if ledger_txt
            else ""
        )
        user_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"# User Goal\n{goal}\n\n"
                    f"# Proposed Final Action\n{proposed_action}\n\n"
                    f"{memory_section}"
                    f"# Action History\n{self._format_history()}\n\n"
                    f"{ledger_section}"
                    f"# Current Browser State\n{telemetry_header}\n\n"
                    f"{extra_text_section}"
                    f"# Current Page AX-Tree\n{ax_str[:60000]}\n\n"
                    "Audit strictly against direct on-screen + harness-ledger evidence and return JSON."
                ),
            }
        ]
        if img_url:
            user_parts.append({"type": "image_url", "image_url": {"url": img_url, "detail": "auto"}})

        def _attempt(
            parts: list[dict[str, Any]],
            *,
            client: BrowserCUAClient | None = None,
            effort: str | None = None,
        ) -> tuple[bool, str, str | None]:
            target_client = client or self._s2
            kw: dict[str, Any] = {"json_mode": True, "max_tokens": 8192}
            if effort:
                kw["reasoning_effort"] = effort
            resp = target_client.complete(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": parts}],
                **kw,
            )
            self.total_prompt_tokens += resp.prompt_tokens
            self.total_completion_tokens += resp.completion_tokens
            txt = resp.content.strip()
            start, end = txt.find("{"), txt.rfind("}")
            parsed = json.loads(txt[start : end + 1] if start >= 0 and end > start else txt)
            approved = bool(parsed.get("approved", True))
            reason = str(parsed.get("reason", "")).strip()
            missing = str(parsed.get("missing_steps", "")).strip()
            override = str(parsed.get("override_action", "")).strip()
            if override:
                override_turn = parse_agent_response(override)
                override_clean = override_turn.action if override_turn.parse_mode != "fallback" else None
            else:
                override_clean = None
            return approved, f"{reason} {missing}".strip(), override_clean

        s2_err: Exception | None = None
        try:
            return _attempt(user_parts)
        except Exception as exc:
            s2_err = exc

        is_hetero = (self._s2 is not self._s1) and (
            getattr(getattr(self._s2, "spec", None), "model", "s2")
            != getattr(getattr(self._s1, "spec", None), "model", "s1")
        )
        is_upstream_refusal = "upstream_receiving_response" in str(s2_err or "")
        if not is_upstream_refusal:
            try:
                # Retry once with a lighter, text-only payload (gateway 4xx/5xx on large multimodal bodies, JSON glitches)
                light_text = user_parts[0]["text"]
                if len(light_text) > 30000:
                    light_text = light_text[:30000] + "\n... [truncated for retry]"
                return _attempt([{"type": "text", "text": light_text}])
            except Exception:
                pass
        if is_hetero:
            try:
                return _attempt(user_parts, client=self._s1, effort=self.cfg.s2_reasoning_effort)
            except Exception:
                pass
        # Never block completion on repeated verifier failure
        return True, "verifier_fallback_approve", None

    def act(self, obs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Process one BrowserGym observation and return `(action_str, info_dict)`."""
        self.step_count += 1
        if not self.task_id:
            self.task_id = str(obs.get("task_id") or "")
        if not self.goal_text:
            self.goal_text = extract_goal_text(obs)

        url = str(obs.get("url") or "")
        last_error = str(obs.get("last_action_error") or "").strip()

        ax_str, img_url, telemetry_header, fingerprint, next_prev_url = self._prepare_observation(obs)

        # Update stagnation & period-1/2 action-loop tracker
        if self.step_count > 1 and fingerprint == self.last_fingerprint:
            self.stagnation_streak += 1
        else:
            self.stagnation_streak = 0
        self.last_fingerprint = fingerprint
        self.loop_reason = self._detect_action_loop() if self.cfg.use_stagnation_recovery else ""

        # Optional Step-1 S2 Strategic Plan
        if self.cfg.arch == "rua_dual_brain" and self.cfg.use_s2_initial_plan and self.step_count == 1:
            self.strategic_plan = self._run_s2_initial_plan(self.goal_text, telemetry_header, ax_str, img_url)

        is_stagnant = self.cfg.use_stagnation_recovery and (
            self.stagnation_streak >= self.cfg.stagnation_threshold
            or bool(self.loop_reason)
            or bool(last_error)
        )

        # Choose Brain: S2 takes over on stagnation or period-1/2 action loops
        use_s2_for_step = (
            self.cfg.arch == "rua_dual_brain"
            and self.cfg.use_stagnation_recovery
            and (
                self.stagnation_streak >= self.cfg.stagnation_threshold
                or bool(self.loop_reason)
            )
        )
        active_client = self._s2 if use_s2_for_step else self._s1
        brain_label = "S2_recover" if use_s2_for_step else "S1"
        if use_s2_for_step:
            self.s2_calls += 1

        extra_page_text = str(obs.get("page_text") or "").strip()
        self._record_page_evidence(url, str(obs.get("axtree_txt") or ""), extra_page_text)
        crop_zoom_url: str | None = None
        if use_s2_for_step and self.cfg.use_crop_zoom_recovery and self.traces:
            stuck_bid = self._extract_target_bid(self.traces[-1].action)
            crop_zoom_url = self._build_crop_zoom_url(obs, stuck_bid)

        if self.cfg.arch == "baseline":
            messages = self._build_baseline_messages(self.goal_text, url, ax_str, img_url, last_error)
            json_mode = False
        else:
            messages = self._build_rua_messages(
                self.goal_text,
                telemetry_header,
                ax_str,
                img_url,
                last_error,
                is_stagnant=is_stagnant,
                verifier_feedback=self.last_verifier_feedback,
                crop_zoom_url=crop_zoom_url,
                extra_page_text=extra_page_text,
            )
            self.last_verifier_feedback = ""
            json_mode = self.cfg.use_structured_memory

        try:
            resp = active_client.complete(messages, json_mode=json_mode)
        except Exception:
            if active_client is not self._s1:
                # Graceful fallback to S1 (at S2 reasoning effort) if S2 hits a transient provider error or upstream refusal
                brain_label = "S1_fallback"
                resp = self._s1.complete(
                    messages,
                    json_mode=json_mode,
                    reasoning_effort=self.cfg.s2_reasoning_effort,
                )
            else:
                raise
        self.total_prompt_tokens += resp.prompt_tokens
        self.total_completion_tokens += resp.completion_tokens

        turn: ParsedAgentTurn = parse_agent_response(
            resp.content,
            allow_multiaction=(self.cfg.arch == "rua_dual_brain" and self.cfg.use_multiaction),
        )
        if turn.memory:
            self.working_memory = turn.memory[: self.cfg.memory_max_chars]

        # Store current frame as previous frame for next turn's visual diff
        if self.cfg.use_prev_screenshot and next_prev_url:
            self.prev_screenshot_url = next_prev_url

        action = turn.action
        if self.cfg.arch == "rua_dual_brain" and self.cfg.use_multiaction and self.cfg.use_modal_safe_multiaction:
            action = self._enforce_modal_safe_multiaction(action, ax_str)
        s2_verdict = ""

        # Support run_calc(...) and mouse_drag(...) natively inside non-live BrowserGym harnesses (e.g. REAL Bench)
        if not self.cfg.live_web_mode and ("run_calc(" in action or "mouse_drag(" in action):
            remapped_lines: list[str] = []
            for sub_act in [c.strip() for c in action.splitlines() if c.strip()]:
                if sub_act.startswith("run_calc("):
                    try:
                        import ast as _ast

                        call_node = _ast.parse(sub_act, mode="eval").body
                        if isinstance(call_node, _ast.Call) and call_node.args:
                            expr_str = str(_ast.literal_eval(call_node.args[0]))
                            val_str = safe_eval_calc(expr_str)
                            entry = f"[CALC VERIFIED] {expr_str} = {val_str}"
                            if entry not in self.calc_ledger:
                                self.calc_ledger.append(entry)
                    except Exception as calc_exc:
                        self.calc_ledger.append(f"[CALC ERROR] {sub_act}: {calc_exc}")
                elif sub_act.startswith("mouse_drag("):
                    remapped_lines.append("mouse_drag_and_drop(" + sub_act[len("mouse_drag(") :])
                else:
                    remapped_lines.append(sub_act)
            action = "\n".join(remapped_lines) if remapped_lines else "noop(100)"

        # Deterministic guard: a terminal answer that is empty / a placeholder (e.g. send_msg_to_user('...'))
        # can never satisfy the user, regardless of what the page shows.
        if (
            self.cfg.arch == "rua_dual_brain"
            and action.startswith("send_msg_to_user(")
            and self._is_placeholder_answer(action)
            and self.placeholder_rejections < 2
        ):
            self.placeholder_rejections += 1
            self.last_verifier_feedback = (
                "Your send_msg_to_user(...) message was EMPTY or a placeholder (e.g. '...'). The user ONLY receives "
                "that text. Re-issue send_msg_to_user with the COMPLETE final answer, writing out every requested fact, "
                "number, name and URL from your verified memory."
            )
            action = "noop(100)"
            brain_label = "guard_placeholder_answer"
            s2_verdict = "REJECTED: placeholder final answer"

        # System-2 Pre-Completion Strict Verifier Gate (gates BOTH send_msg_to_user and report_infeasible)
        is_terminal_action = action.startswith("send_msg_to_user(") or action.startswith("report_infeasible(")
        at_final_step_answer = (
            self.cfg.use_final_step_terminal_guard
            and self.step_count >= self.cfg.max_steps
            and action.startswith("send_msg_to_user(")
        )
        if (
            self.cfg.arch == "rua_dual_brain"
            and self.cfg.use_s2_verifier
            and is_terminal_action
            and not at_final_step_answer
            and self.verifier_rejections < self.cfg.max_verifier_rejections
        ):
            approved, feedback, override_action = self._run_s2_pre_finish_verifier(
                goal=self.goal_text,
                proposed_action=action,
                telemetry_header=telemetry_header,
                ax_str=ax_str,
                img_url=img_url,
                extra_page_text=extra_page_text,
            )
            if not approved:
                self.verifier_rejections += 1
                self.last_verifier_feedback = feedback
                s2_verdict = f"REJECTED: {feedback[:160]}"
                brain_label = "S2_verify_reject"
                if override_action and not (
                    override_action.startswith("send_msg_to_user(")
                    or override_action.startswith("report_infeasible(")
                ):
                    action = override_action
                else:
                    action = "noop(300)"
            else:
                s2_verdict = f"APPROVED: {feedback[:120]}"
                if override_action and (
                    override_action.startswith("send_msg_to_user(")
                    or override_action.startswith("report_infeasible(")
                ):
                    action = override_action

        trace = StepTrace(
            step=self.step_count,
            url=url,
            action=action,
            thought=turn.thought[:500],
            memory=self.working_memory[:500],
            next_goal=turn.next_goal[:160],
            last_action_error=last_error[:300],
            parse_mode=turn.parse_mode,
            brain=brain_label,
            s2_verdict=s2_verdict,
            stagnation_count=self.stagnation_streak,
            elapsed_ms=round(resp.elapsed_ms, 1),
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            axtree_chars=len(ax_str),
        )
        self.traces.append(trace)
        self._save_trace_if_configured()

        return action, {
            "brain": brain_label,
            "s2_verdict": s2_verdict,
            "elapsed_ms": resp.elapsed_ms,
        }


def create_real_agent_args(cfg: BrowserCUAConfig, *, agent_name: str = "MiniSkydiveBrowserCUA") -> Any:
    """Create a picklable `agisdk.REAL.browsergym.experiments.AbstractAgentArgs` instance lazily."""
    from .real_adapter import create_real_agent_args as _create

    return _create(cfg, agent_name=agent_name)
