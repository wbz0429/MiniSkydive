"""Robust BrowserGym action parser, validator, and syntax sanitizer."""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field

ALLOWED_ACTIONS = frozenset(
    {
        "noop",
        "send_msg_to_user",
        "scroll",
        "fill",
        "select_option",
        "click",
        "dblclick",
        "hover",
        "press",
        "focus",
        "clear",
        "drag_and_drop",
        "upload_file",
        "report_infeasible",
        "mouse_move",
        "mouse_up",
        "mouse_down",
        "mouse_click",
        "mouse_dblclick",
        "mouse_drag",
        "mouse_stroke",
        "mouse_drag_and_drop",
        "mouse_upload_file",
        "keyboard_down",
        "keyboard_up",
        "keyboard_press",
        "keyboard_type",
        "keyboard_insert_text",
        "go_back",
        "go_forward",
        "goto",
        "tab_close",
        "tab_focus",
        "new_tab",
        "search_web",
        "scroll_element",
        "scroll_to_top",
        "scroll_to_bottom",
        "extract_content",
        "find_in_page",
        "run_calc",
    }
)

# Actions whose first argument must be a string bid (quoted)
_BID_FIRST_ARG_ACTIONS = frozenset(
    {
        "click",
        "dblclick",
        "hover",
        "focus",
        "clear",
        "fill",
        "select_option",
        "press",
        "drag_and_drop",
        "upload_file",
        "scroll_element",
    }
)

_ACTION_CALL_RE = re.compile(
    r"\b(" + "|".join(sorted(ALLOWED_ACTIONS, key=len, reverse=True)) + r")\(",
)

_CODE_BLOCK_RE = re.compile(r"```(?:python|action|json|text)?\s*(.*?)```", re.DOTALL)


@dataclass
class ParsedAgentTurn:
    """Structured output parsed from a single LLM turn."""

    action: str
    thought: str = ""
    memory: str = ""
    next_goal: str = ""
    raw_text: str = ""
    parse_mode: str = "fallback"
    warnings: list[str] = field(default_factory=list)


def _extract_balanced_call(text: str, start_idx: int) -> str | None:
    """Extract a balanced `func(...)` call starting at `start_idx`, respecting quoted strings."""
    open_idx = text.find("(", start_idx)
    if open_idx == -1:
        return None
    depth = 0
    in_quote: str | None = None
    escaped = False
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if in_quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
        else:
            if ch in ("'", '"'):
                in_quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return text[start_idx : idx + 1].strip()
    return None


def _replace_smart_quotes(s: str) -> str:
    return (
        s.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )


def _sanitize_single_call(call: str, func_name: str) -> str:
    inner_start = call.find("(") + 1
    inner = call[inner_start:-1].strip()

    # Fix bracketed or unquoted first bid arg: e.g. click([42]), click('[42]'), or click(42) -> click('42')
    if func_name in _BID_FIRST_ARG_ACTIONS and inner:
        bracket_m = re.match(r"^['\"]?\[([a-zA-Z0-9_-]+)\]['\"]?\s*(,.*)?$", inner, re.DOTALL)
        if bracket_m:
            rest = bracket_m.group(2) or ""
            call = f"{func_name}({bracket_m.group(1)!r}{rest})"
        else:
            bare_m = re.match(r"^([a-zA-Z0-9_-]+)\s*(,.*)?$", inner, re.DOTALL)
            if bare_m and bare_m.group(1) not in ("True", "False", "None") and "=" not in bare_m.group(1):
                rest = bare_m.group(2) or ""
                call = f"{func_name}({bare_m.group(1)!r}{rest})"

    # Fix drag_and_drop(12, 34) -> drag_and_drop('12', '34')
    if func_name == "drag_and_drop":
        dd_m = re.match(r"^drag_and_drop\(\s*(['\"]?[a-zA-Z0-9_-]+['\"]?)\s*,\s*([a-zA-Z0-9_-]+)\s*\)$", call)
        if dd_m:
            a1 = dd_m.group(1).strip("'\"")
            a2 = dd_m.group(2).strip("'\"")
            call = f"drag_and_drop({a1!r}, {a2!r})"

    # Sanitize raw unescaped newlines inside send_msg_to_user("...")
    if func_name == "send_msg_to_user":
        inner_msg = call[len("send_msg_to_user(") : -1].strip()
        if (inner_msg.startswith('"') and inner_msg.endswith('"')) or (
            inner_msg.startswith("'") and inner_msg.endswith("'")
        ):
            raw_body = inner_msg[1:-1]
            if "\n" in raw_body:
                raw_body = raw_body.replace("\\n", "\n")
                call = f"send_msg_to_user({raw_body!r})"

    return call


def _is_valid_python_call(call: str) -> bool:
    try:
        tree = ast.parse(call, mode="eval")
        return isinstance(tree.body, ast.Call)
    except SyntaxError:
        return False


def sanitize_browsergym_action(
    action_str: str,
    *,
    allow_multiaction: bool = False,
    max_actions: int = 5,
) -> str:
    """Fix common VLM syntax glitches so BrowserGym's AST parser accepts the action cleanly."""
    s = _replace_smart_quotes((action_str or "").strip())
    s = s.strip("`").strip()
    if s.endswith(";"):
        s = s[:-1].strip()

    if not allow_multiaction:
        for m in _ACTION_CALL_RE.finditer(s):
            call = _extract_balanced_call(s, m.start())
            if not call:
                continue
            cleaned = _sanitize_single_call(call, m.group(1))
            if _is_valid_python_call(cleaned):
                return cleaned
        return "noop(500)"

    # Multi-action extraction: collect up to `max_actions` sequential balanced valid calls
    calls: list[tuple[str, str]] = []
    pos = 0
    while pos < len(s) and len(calls) < max_actions:
        m = _ACTION_CALL_RE.search(s, pos)
        if not m:
            break
        call = _extract_balanced_call(s, m.start())
        if not call:
            pos = m.end()
            continue
        cleaned = _sanitize_single_call(call, m.group(1))
        if _is_valid_python_call(cleaned):
            calls.append((m.group(1), cleaned))
        pos = m.start() + len(call)

    if not calls:
        return "noop(500)"

    # Safety rule: NEVER mix terminal actions (send_msg_to_user / report_infeasible) with mutating actions
    # in one batch; execute mutating actions first so the next step can verify the result!
    non_terminal = [c for fn, c in calls if fn not in ("send_msg_to_user", "report_infeasible")]
    if non_terminal:
        return "\n".join(non_terminal)
    return calls[0][1]


def _try_parse_json_object(text: str) -> dict | None:
    cleaned = (text or "").strip()
    # Try direct JSON first
    if cleaned.startswith("{"):
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # Try inside fenced code block
    for m in _CODE_BLOCK_RE.finditer(cleaned):
        blk = m.group(1).strip()
        if blk.startswith("{"):
            try:
                obj = json.loads(blk)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
    # Fallback: locate outermost {...}
    first = cleaned.find("{")
    last = cleaned.rfind("}")
    if first != -1 and last > first:
        try:
            obj = json.loads(cleaned[first : last + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def parse_agent_response(raw_text: str, *, allow_multiaction: bool = False) -> ParsedAgentTurn:
    """Parse structured JSON or markdown/inline BrowserGym action(s) from LLM output."""
    text = (raw_text or "").strip()
    if not text:
        return ParsedAgentTurn(action="noop(500)", raw_text="", parse_mode="empty", warnings=["empty model response"])

    # 1. Try structured JSON turn: {"thought": ..., "memory": ..., "next_goal": ..., "action": "..."}
    obj = _try_parse_json_object(text)
    if obj and isinstance(obj.get("action"), str) and obj["action"].strip():
        action = sanitize_browsergym_action(obj["action"], allow_multiaction=allow_multiaction)
        return ParsedAgentTurn(
            action=action,
            thought=str(obj.get("thought") or obj.get("evaluation") or "").strip(),
            memory=str(obj.get("memory") or "").strip(),
            next_goal=str(obj.get("next_goal") or obj.get("plan") or "").strip(),
            raw_text=text,
            parse_mode="json",
        )

    # 1b. Regex rescue if JSON had a minor escaping slip (e.g. unescaped newline in thought)
    action_field_m = re.search(r'"action"\s*:\s*"((?:[^"\\]|\\.)+)"', text)
    if action_field_m:
        try:
            unescaped = json.loads(f'"{action_field_m.group(1)}"')
        except json.JSONDecodeError:
            unescaped = action_field_m.group(1).replace("\\n", "\n")
        if _ACTION_CALL_RE.search(unescaped):
            mem_m = re.search(r'"memory"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
            thought_m = re.search(r'"thought"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
            return ParsedAgentTurn(
                action=sanitize_browsergym_action(unescaped, allow_multiaction=allow_multiaction),
                thought=(thought_m.group(1)[:400] if thought_m else text[:400]),
                memory=(mem_m.group(1)[:1000] if mem_m else ""),
                raw_text=text,
                parse_mode="json_regex",
            )

    # 2. Try fenced code blocks (prefer last block containing valid BrowserGym action(s))
    for bm in reversed(list(_CODE_BLOCK_RE.finditer(text))):
        blk = bm.group(1).strip()
        if _ACTION_CALL_RE.search(blk):
            return ParsedAgentTurn(
                action=sanitize_browsergym_action(blk, allow_multiaction=allow_multiaction),
                thought=text[:400],
                raw_text=text,
                parse_mode="codeblock",
            )

    # 3. Try inline action call anywhere in text (prefer last occurrence)
    inline_calls: list[str] = []
    for am in _ACTION_CALL_RE.finditer(text):
        call = _extract_balanced_call(text, am.start())
        if call:
            inline_calls.append(call)
    if inline_calls:
        return ParsedAgentTurn(
            action=sanitize_browsergym_action(inline_calls[-1], allow_multiaction=False),
            thought=text[:400],
            raw_text=text,
            parse_mode="inline",
        )

    return ParsedAgentTurn(
        action="noop(500)",
        thought=text[:400],
        raw_text=text,
        parse_mode="fallback",
        warnings=["no valid BrowserGym action found in output"],
    )
