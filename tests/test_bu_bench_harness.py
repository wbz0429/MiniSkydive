"""Offline unit tests for the MiniSkydive x BU Bench V1 harness (no network, no browser)."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
EVAL_PATH = REPO_ROOT / "autoresearch_bu" / "eval_bu.py"
VENDOR_JUDGE = REPO_ROOT / "autoresearch_bu" / "vendor" / "benchmark" / "judge.py"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_bu_under_test", EVAL_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules["eval_bu_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def _fake_tasks() -> list[dict]:
    cats = ["WebBenchREAD", "OM2W2", "InteractionTests", "GAIA", "BrowseComp"]
    return [
        {"task_id": f"{c}-{i:02d}", "category": c, "confirmed_task": f"task {c} {i}"}
        for c in cats
        for i in range(20)
    ]


def test_dev20_split_is_stratified_deterministic_and_disjoint() -> None:
    ev = _load_eval_module()
    tasks = _fake_tasks()
    dev = ev.dev20_ids(tasks)
    assert len(dev) == 20 and len(set(dev)) == 20
    assert dev == ev.dev20_ids(list(reversed(tasks)))  # order-independent, content-blind
    for cat in ev.CATEGORIES:
        assert sum(1 for d in dev if d.startswith(cat + "-")) == 4
    held = ev.resolve_split(tasks, "heldout80")
    assert len(held) == 80 and not ({t["task_id"] for t in held} & set(dev))
    screen = ev.resolve_split(tasks, "screen10")
    assert len(screen) == 10 and {t["task_id"] for t in screen} <= set(dev)


def test_fix_data_url_relabels_jpeg_only() -> None:
    ev = _load_eval_module()
    assert ev._fix_data_url("data:image/png;base64,/9j/AAAA").startswith("data:image/jpeg;base64,")
    assert ev._fix_data_url("data:image/png;base64,iVBORw0").startswith("data:image/png;base64,")


@pytest.mark.skipif(not VENDOR_JUDGE.exists(), reason="vendored browser-use/benchmark not present")
def test_official_judge_prompt_is_used_and_verdict_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    ev = _load_eval_module()
    captured: dict = {}

    class _FakeResp:
        content = '```json\n{"reasoning": "ok", "verdict": true, "failure_reason": "", "impossible_task": false, "reached_captcha": false}\n```'

    class _FakeClient:
        def __init__(self, spec):
            captured["model"] = spec.model

        def complete(self, messages, json_mode=False):
            captured["messages"] = messages
            return _FakeResp()

        def close(self):
            pass

    monkeypatch.setattr(ev, "BrowserCUAClient", _FakeClient)
    out = ev.judge_trace(
        task={"confirmed_task": "Find X", "answer": "42"},
        final_result="X is 42",
        agent_steps=["Step 1: search_web('X')"],
        screenshots_b64=["/9j/AAAA"],
        judge_model="judge-model-a",
        judge_effort="low",
    )
    assert out["verdict"] is True and out["judge_model"] == "judge-model-a"
    sys_msg, user_msg = captured["messages"]
    assert "expert judge evaluating browser automation agent" in sys_msg["content"]
    assert "GROUND TRUTH VALIDATION" in sys_msg["content"]
    texts = [p["text"] for p in user_msg["content"] if p["type"] == "text"]
    imgs = [p for p in user_msg["content"] if p["type"] == "image_url"]
    assert "<ground_truth>\n42\n</ground_truth>" in texts[0]
    assert len(imgs) == 1 and imgs[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_summarize_counts_unscored_separately() -> None:
    ev = _load_eval_module()
    recs = [
        {"task_id": "a", "category": "GAIA", "score": 1, "steps": 4},
        {"task_id": "b", "category": "GAIA", "score": 0, "steps": 6},
        {"task_id": "c", "category": "OM2W2", "score": None, "status": "judge_error", "steps": 2},
    ]
    s = ev.summarize(recs)
    assert s["passed"] == 1 and s["scored"] == 2 and s["judge_errors"] == 1
    assert json.dumps(s)  # serializable
    assert s["per_category"]["OM2W2"]["unscored"] == 1


def test_bcode_control_config_and_event_formatter() -> None:
    bcode_path = REPO_ROOT / "autoresearch_bu" / "control_bcode.py"
    spec = importlib.util.spec_from_file_location("control_bcode_under_test", bcode_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules["control_bcode_under_test"] = mod
    spec.loader.exec_module(mod)

    cfg = mod.build_bcode_opencode_config(
        base_url="http://221.0.79.251:8088/v1",
        api_token="tok",
        model_id="deepseek-v4-1-flash-1214",
    )
    assert cfg["experimental"]["fetch_use"] is False
    m = cfg["provider"]["maas"]["models"]["deepseek-v4-1-flash-1214"]
    assert m["attachment"] is True and "image" in m["modalities"]["input"]
    assert m["limit"]["output"] == 16384

    ev_tool = {
        "type": "tool_use",
        "part": {"tool": "browser_execute", "state": {"input": {"code": "await session.connect()"}}},
    }
    assert mod.format_bcode_event(ev_tool) == "browser_execute: await session.connect()"
    ev_txt = {"type": "text", "part": {"text": "Final answer: 42"}}
    assert mod.format_bcode_event(ev_txt) == "text: Final answer: 42"

