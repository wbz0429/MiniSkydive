#!/usr/bin/env python3
"""MiniSkydive RUA Browser-CUA x BU Bench V1 (browser-use/benchmark) evaluation harness.

Design principles (anti-overfitting & honesty):
- Tasks are decrypted IN MEMORY from the official `BU_Bench_V1.enc` (never written as plaintext
  to tracked files). Per-task artifacts land in git-ignored `autoresearch_bu/logs/`.
- Fixed, content-blind split: `dev20` = 4 tasks per category chosen by sha256(task_id) rank;
  `heldout80` = the other 80 tasks. Iterate ONLY on dev20; report heldout80 / full100 separately.
- The judge prompt is the OFFICIAL `judge.construct_judge_messages` from the vendored benchmark,
  verbatim. Only the judge MODEL differs from the official run (gemini-2.5-flash is unavailable on
  our MaaS gateway), so the judge model is always recorded next to every score.
- CAPTCHA / anti-bot gates are detected passively and reported; the agent NEVER bypasses them.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import dataclasses
import datetime
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
import types
from collections import defaultdict
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
BU_DIR = REPO_ROOT / "autoresearch_bu"
VENDOR_DIR = BU_DIR / "vendor" / "benchmark"
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR), str(VENDOR_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from skydive_agent.browser_cua.agent import BrowserCUAConfig  # noqa: E402
from skydive_agent.browser_cua.llm_bridge import (  # noqa: E402
    BrowserCUAClient,
    LLMConfigSpec,
    load_maas_credentials,
)

BENCHMARK = "BU_Bench_V1"
CATEGORIES = ["WebBenchREAD", "OM2W2", "InteractionTests", "GAIA", "BrowseComp"]

# Official BU Bench V1 reference scores (official_results/, 100 tasks, judge = gemini-2.5-flash)
OFFICIAL_REFERENCE = {
    "BrowserUseCloudAPI v4 (bu-v4-opus-4-8)": 85,
    "BrowserUseCloudAPI v4 (bu-v4-luna)": 78,
    "BrowserUse 0.13.7 + claude-opus-4-7": 74,
    "BrowserUse 0.13.7 + bu-2-0": 68,
    "BrowserUse 0.13.7 + gpt-5.5": 66,
    "BrowserUse 0.13.7 + gemini-3.5-flash": 65,
    "BrowserUse 0.13.7 + qwen3.6-plus": 45,
    "BrowserUse 0.13.7 + deepseek-v4-flash-0731": 37,
    "BrowserUse 0.13.7 + gpt-5.6-luna": 31,
}


# --------------------------------------------------------------------------------------
# Task loading & content-blind splits
# --------------------------------------------------------------------------------------
def load_tasks() -> list[dict[str, Any]]:
    from cryptography.fernet import Fernet

    task_file = VENDOR_DIR / f"{BENCHMARK}.enc"
    key = base64.urlsafe_b64encode(hashlib.sha256(BENCHMARK.encode()).digest())
    return json.loads(Fernet(key).decrypt(base64.b64decode(task_file.read_text())))


def _rank_key(task_id: str) -> str:
    return hashlib.sha256(f"miniskydive-bu-split-v1:{task_id}".encode()).hexdigest()


def dev20_ids(tasks: list[dict[str, Any]]) -> list[str]:
    by_cat: dict[str, list[str]] = defaultdict(list)
    for t in tasks:
        by_cat[t["category"]].append(t["task_id"])
    picked: list[str] = []
    for cat in CATEGORIES:
        picked.extend(sorted(by_cat.get(cat, []), key=_rank_key)[:4])
    return picked


def resolve_split(tasks: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    by_id = {t["task_id"]: t for t in tasks}
    dev = dev20_ids(tasks)
    if split == "dev20":
        return [by_id[i] for i in dev]
    if split == "screen10":
        # 2 per category: first two of each dev20 category block
        return [by_id[dev[c * 4 + k]] for c in range(len(CATEGORIES)) for k in range(2)]
    if split == "heldout80":
        dev_set = set(dev)
        return [t for t in tasks if t["task_id"] not in dev_set]
    if split == "full100":
        return list(tasks)
    if split.startswith("cat:"):
        cat = split.split(":", 1)[1]
        return [t for t in tasks if t["category"] == cat]
    if split.startswith("idx:"):
        idxs = [int(x) for x in split.split(":", 1)[1].split(",") if x.strip()]
        return [tasks[i] for i in idxs]
    if split.startswith("task:"):
        ids = [x.strip() for x in split.split(":", 1)[1].split(",") if x.strip()]
        return [by_id[i] for i in ids]
    raise ValueError("split must be dev20 | screen10 | heldout80 | full100 | cat:<name> | idx:<i,..> | task:<id,..>")


# --------------------------------------------------------------------------------------
# Official judge prompt (verbatim) + OpenAI-compatible transport
# --------------------------------------------------------------------------------------
def _install_browser_use_message_shim() -> None:
    """Provide minimal `browser_use.llm.messages` types when browser-use is not installed."""
    try:
        import browser_use.llm.messages  # noqa: F401

        return
    except Exception:
        pass

    @dataclasses.dataclass
    class ImageURL:
        url: str
        media_type: str = "image/png"
        detail: str = "auto"

    @dataclasses.dataclass
    class ContentPartTextParam:
        text: str
        type: str = "text"

    @dataclasses.dataclass
    class ContentPartImageParam:
        image_url: ImageURL
        type: str = "image_url"

    @dataclasses.dataclass
    class SystemMessage:
        content: Any
        role: str = "system"

    @dataclasses.dataclass
    class UserMessage:
        content: Any
        role: str = "user"

    mod_root = sys.modules.setdefault("browser_use", types.ModuleType("browser_use"))
    mod_llm = sys.modules.setdefault("browser_use.llm", types.ModuleType("browser_use.llm"))
    mod_msgs = types.ModuleType("browser_use.llm.messages")
    for name, obj in {
        "BaseMessage": object,
        "ContentPartImageParam": ContentPartImageParam,
        "ContentPartTextParam": ContentPartTextParam,
        "ImageURL": ImageURL,
        "SystemMessage": SystemMessage,
        "UserMessage": UserMessage,
    }.items():
        setattr(mod_msgs, name, obj)
    mod_root.llm = mod_llm  # type: ignore[attr-defined]
    mod_llm.messages = mod_msgs  # type: ignore[attr-defined]
    sys.modules["browser_use.llm.messages"] = mod_msgs


def _fix_data_url(url: str) -> str:
    """Official judge labels every image as PNG; relabel JPEG payloads so gateways decode them."""
    prefix = "data:image/png;base64,"
    if url.startswith(prefix) and url[len(prefix):].startswith("/9j/"):
        return "data:image/jpeg;base64," + url[len(prefix):]
    return url


def _to_openai_messages(bu_messages: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in bu_messages:
        role = getattr(m, "role", None) or ("system" if type(m).__name__ == "SystemMessage" else "user")
        content = m.content
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        parts: list[dict[str, Any]] = []
        for part in content:
            if hasattr(part, "text") and not hasattr(part, "image_url"):
                parts.append({"type": "text", "text": part.text})
            elif hasattr(part, "image_url"):
                parts.append(
                    {"type": "image_url", "image_url": {"url": _fix_data_url(part.image_url.url), "detail": "auto"}}
                )
        out.append({"role": role, "content": parts})
    return out


def judge_trace(
    *,
    task: dict[str, Any],
    final_result: str,
    agent_steps: list[str],
    screenshots_b64: list[str],
    judge_model: str,
    judge_effort: str,
) -> dict[str, Any]:
    _install_browser_use_message_shim()
    from judge import construct_judge_messages  # vendored official judge prompt

    bu_msgs = construct_judge_messages(
        task=task["confirmed_task"],
        final_result=final_result,
        agent_steps=agent_steps,
        ground_truth=task.get("answer"),
        screenshots_b64=screenshots_b64,
    )
    messages = _to_openai_messages(bu_msgs)
    base_url, token, _ = load_maas_credentials()
    client = BrowserCUAClient(
        LLMConfigSpec(
            base_url=base_url,
            api_token=token,
            model=judge_model,
            reasoning_effort=judge_effort,
            temperature=0.0,
            max_tokens=8192,
            timeout_s=180.0,
            max_retries=4,
        )
    )
    last_exc: Exception | None = None
    try:
        for _ in range(3):
            try:
                resp = client.complete(messages, json_mode=True)
                txt = resp.content.strip()
                if txt.startswith("```"):
                    txt = txt.strip("`")
                    txt = txt[txt.find("{"):]
                start, end = txt.find("{"), txt.rfind("}")
                data = json.loads(txt[start : end + 1])
                return {
                    "verdict": bool(data.get("verdict", False)),
                    "reasoning": str(data.get("reasoning") or ""),
                    "failure_reason": str(data.get("failure_reason") or ""),
                    "impossible_task": bool(data.get("impossible_task", False)),
                    "reached_captcha": bool(data.get("reached_captcha", False)),
                    "judge_model": judge_model,
                    "judge_effort": judge_effort,
                }
            except Exception as exc:  # parse or transport failure -> retry
                last_exc = exc
                time.sleep(2.0)
    finally:
        client.close()
    raise RuntimeError(f"Judge failed: {last_exc}")


# --------------------------------------------------------------------------------------
# Worker
# --------------------------------------------------------------------------------------
def _run_one(item: tuple[dict[str, Any], dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    task, cfg_dict, opts = item
    from skydive_agent.browser_cua.live_browser import LiveBrowserRunner

    task_id = task["task_id"]
    run_dir = pathlib.Path(opts["run_data_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = BrowserCUAConfig(**cfg_dict)
    runner = LiveBrowserRunner(
        cfg,
        headless=True,
        proxy_url=opts["proxy"],
        record_video_dir=str(run_dir / "videos" / task_id) if opts.get("record_video") else None,
        search_engine=opts["search_engine"],
    )
    rec: dict[str, Any] = {"task_id": task_id, "category": task["category"], "score": None, "status": "setup"}
    t0 = time.perf_counter()
    try:
        res = runner.run_task(
            task_id=task_id,
            goal=task["confirmed_task"],
            max_steps=cfg.max_steps,
            max_wall_seconds=opts["task_timeout"],
        )
    except Exception as exc:  # runner should never raise, but stay defensive
        rec.update(status="execution_error", error=f"{type(exc).__name__}: {exc}", wall_s=round(time.perf_counter() - t0, 1))
        return rec

    rec.update(
        steps=res.num_steps,
        duration=res.duration_seconds,
        s2_calls=res.s2_calls,
        prompt_tokens=res.total_prompt_tokens,
        completion_tokens=res.total_completion_tokens,
        captcha_detected=res.captcha_detected,
        runner_error=res.error,
        final_result_preview=res.final_result[:300],
    )
    artifact = {
        "task_id": task_id,
        "category": task["category"],
        "final_result": res.final_result,
        "agent_steps": res.steps,
        "step_traces": res.step_traces,
        "screenshots_b64": res.screenshots_b64,
        "video_path": res.video_path,
        "metrics": {k: rec.get(k) for k in ("steps", "duration", "s2_calls", "prompt_tokens", "completion_tokens")},
    }
    try:
        jr = judge_trace(
            task=task,
            final_result=res.final_result,
            agent_steps=res.steps,
            screenshots_b64=res.screenshots_b64,
            judge_model=opts["judge_model"],
            judge_effort=opts["judge_effort"],
        )
        rec.update(
            score=1 if jr["verdict"] else 0,
            status="judged",
            judge_captcha=jr["reached_captcha"],
            judge_impossible=jr["impossible_task"],
            failure_reason=jr["failure_reason"][:400],
        )
        artifact["judgement"] = jr
    except Exception as exc:
        rec.update(status="judge_error", error=str(exc)[:400])
    rec["wall_s"] = round(time.perf_counter() - t0, 1)
    artifact["record"] = rec
    (run_dir / f"{task_id}.json").write_text(json.dumps(artifact, ensure_ascii=False), encoding="utf-8")
    return rec


# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------
def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in records if r.get("score") is not None]
    passed = sum(r["score"] for r in scored)
    by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0, "unscored": 0})
    for r in records:
        c = by_cat[r["category"]]
        c["total"] += 1
        if r.get("score") is None:
            c["unscored"] += 1
        else:
            c["passed"] += r["score"]
    return {
        "tasks": len(records),
        "scored": len(scored),
        "passed": passed,
        "pass_rate_pct": round(100.0 * passed / len(records), 2) if records else 0.0,
        "pass_rate_scored_pct": round(100.0 * passed / len(scored), 2) if scored else 0.0,
        "judge_errors": sum(1 for r in records if r.get("status") == "judge_error"),
        "captcha_tasks": sum(1 for r in records if r.get("captcha_detected") or r.get("judge_captcha")),
        "avg_steps": round(sum(r.get("steps", 0) or 0 for r in records) / max(1, len(records)), 2),
        "total_prompt_tokens": sum(r.get("prompt_tokens", 0) or 0 for r in records),
        "total_completion_tokens": sum(r.get("completion_tokens", 0) or 0 for r in records),
        "per_category": dict(sorted(by_cat.items())),
    }


def _append_tsv(row: dict[str, Any]) -> pathlib.Path:
    tsv = BU_DIR / "results.tsv"
    cols = [
        "timestamp", "exp_id", "commit", "split", "passed", "total", "pass_rate_pct", "avg_steps", "wall_s",
        "s1_model", "s2_model", "judge_model", "captcha_tasks", "judge_errors", "status", "notes",
    ]
    if not tsv.exists():
        tsv.write_text("\t".join(cols) + "\n", encoding="utf-8")
    with tsv.open("a", encoding="utf-8") as fh:
        fh.write("\t".join(str(row.get(c, "")) for c in cols) + "\n")
    return tsv


def build_cfg(args: argparse.Namespace) -> BrowserCUAConfig:
    common = dict(
        s1_model=args.s1_model,
        s1_reasoning_effort=args.s1_effort,
        s2_model=args.s2_model,
        s2_reasoning_effort=args.s2_effort,
        max_steps=args.max_steps,
        live_web_mode=True,
        use_extended_actions=True,
    )
    if args.preset == "baseline":
        return BrowserCUAConfig(arch="baseline", axtree_max_chars=args.axtree_max_chars, **common)
    v4 = dict(
        arch="rua_dual_brain",
        use_compact_axtree=True,
        axtree_max_chars=args.axtree_max_chars,
        use_som=True,
        use_element_index=True,
        include_center_coords=True,
        use_multiaction=True,
        use_structured_memory=True,
        use_stagnation_recovery=True,
        use_s2_verifier=True,
        use_prev_screenshot=True,
    )
    if args.preset == "rua_v4":
        return BrowserCUAConfig(**v4, **common)
    if args.preset == "rua_v5":
        return BrowserCUAConfig(**v4, use_zero_trust_verifier=True, use_crop_zoom_recovery=True, **common)
    if args.preset in ("rua_v6", "rua_v7"):
        extra_bu = dict(
            use_zero_trust_verifier=True,
            use_crop_zoom_recovery=True,
            use_evidence_ledger=True,
            use_calc_and_find_tools=True,
        )
        if args.preset == "rua_v7":
            extra_bu.update(
                use_spa_view_ledger=True,
                use_modal_safe_multiaction=True,
                use_final_step_terminal_guard=True,
            )
        return BrowserCUAConfig(**v4, **extra_bu, **common)
    raise ValueError(args.preset)


def main() -> int:
    ap = argparse.ArgumentParser(description="MiniSkydive x BU Bench V1 evaluation")
    ap.add_argument("--exp-id", default="bu_dev")
    ap.add_argument("--split", default="screen10")
    ap.add_argument("--preset", default="rua_v5", choices=["baseline", "rua_v4", "rua_v5", "rua_v6", "rua_v7"])
    ap.add_argument("--s1-model", default="deepseek-v4-flash")
    ap.add_argument("--s1-effort", default="low")
    ap.add_argument("--s2-model", default="deepseek-v4-flash")
    ap.add_argument("--s2-effort", default="high")
    ap.add_argument("--judge-model", default="gpt-6.2-sol")
    ap.add_argument("--judge-effort", default="medium")
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--axtree-max-chars", type=int, default=80000)
    ap.add_argument("--task-timeout", type=int, default=1500, help="Per-task wall-clock budget (s)")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--proxy", default=os.environ.get("BU_PROXY", "http://127.0.0.1:7890"))
    ap.add_argument("--search-engine", default="brave", choices=["brave", "bing", "duckduckgo"])
    ap.add_argument("--record-video", action="store_true")
    ap.add_argument("--rejudge", action="store_true", help="Re-judge saved artifacts of --exp-id (no browsing)")
    ap.add_argument("--append-tsv", action="store_true")
    ap.add_argument("--status", default="CANDIDATE")
    ap.add_argument("--notes", default="")
    ap.add_argument("--list-split", action="store_true", help="Print task ids/categories of the split and exit")
    args = ap.parse_args()

    tasks = load_tasks()
    selected = resolve_split(tasks, args.split)
    if args.list_split:
        for t in selected:
            print(t["task_id"], t["category"])
        return 0

    logs_root = BU_DIR / "logs" / args.exp_id
    run_data_dir = logs_root / "run_data"
    run_data_dir.mkdir(parents=True, exist_ok=True)
    cfg = build_cfg(args)
    cfg.trace_dir = str(logs_root / "traces")
    cfg_dict = dataclasses.asdict(cfg)
    opts = {
        "run_data_dir": str(run_data_dir),
        "proxy": args.proxy,
        "search_engine": args.search_engine,
        "record_video": args.record_video,
        "task_timeout": args.task_timeout,
        "judge_model": args.judge_model,
        "judge_effort": args.judge_effort,
    }

    print(
        f"=== BU Bench V1 [{args.exp_id}] split={args.split} ({len(selected)} tasks) preset={args.preset} "
        f"S1={cfg.s1_model}({cfg.s1_reasoning_effort}) S2={cfg.s2_model}({cfg.s2_reasoning_effort}) "
        f"judge={args.judge_model}({args.judge_effort}) max_steps={cfg.max_steps} workers={args.workers} ===",
        flush=True,
    )
    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []

    if args.rejudge:
        by_id = {t["task_id"]: t for t in selected}
        for f in sorted(run_data_dir.glob("*.json")):
            art = json.loads(f.read_text(encoding="utf-8"))
            task = by_id.get(art["task_id"])
            if task is None:
                continue
            rec = dict(art.get("record") or {"task_id": task["task_id"], "category": task["category"]})
            try:
                jr = judge_trace(
                    task=task,
                    final_result=art["final_result"],
                    agent_steps=art["agent_steps"],
                    screenshots_b64=art["screenshots_b64"],
                    judge_model=args.judge_model,
                    judge_effort=args.judge_effort,
                )
                rec.update(score=1 if jr["verdict"] else 0, status="judged", judge_captcha=jr["reached_captcha"],
                           failure_reason=jr["failure_reason"][:400])
            except Exception as exc:
                rec.update(score=None, status="judge_error", error=str(exc)[:300])
            records.append(rec)
            print(f"  REJUDGE {'PASS' if rec.get('score') else 'FAIL'} {rec['task_id']} [{rec['category']}]", flush=True)
    else:
        work = [(t, cfg_dict, opts) for t in selected]
        with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            fut_map = {pool.submit(_run_one, w): w[0] for w in work}
            for fut in concurrent.futures.as_completed(fut_map):
                t = fut_map[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    rec = {"task_id": t["task_id"], "category": t["category"], "score": None,
                           "status": "worker_crash", "error": str(exc)[:300]}
                records.append(rec)
                icon = {1: "PASS", 0: "FAIL"}.get(rec.get("score"), "UNSCORED")
                print(
                    f"  [{len(records):03d}/{len(selected):03d}] {icon} {rec['task_id'][:12]} [{rec['category']}] "
                    f"steps={rec.get('steps', 0)} wall={rec.get('wall_s', 0)}s"
                    + (" CAPTCHA" if rec.get("captcha_detected") else "")
                    + (f" ERR={str(rec.get('error'))[:80]}" if rec.get("error") else ""),
                    flush=True,
                )

    wall_s = time.perf_counter() - t0
    summ = summarize(records)
    print("\n================ BU BENCH V1 SUMMARY ================", flush=True)
    print(f"Score    : {summ['passed']}/{summ['tasks']} ({summ['pass_rate_pct']:.1f}%) | scored={summ['scored']} "
          f"judge_errors={summ['judge_errors']} captcha_tasks={summ['captcha_tasks']}", flush=True)
    print(f"Avg steps: {summ['avg_steps']} | wall={wall_s:.0f}s | tokens p={summ['total_prompt_tokens']:,} "
          f"c={summ['total_completion_tokens']:,}", flush=True)
    for cat, st in summ["per_category"].items():
        print(f"  {cat:18s}: {st['passed']}/{st['total']}" + (f" (unscored {st['unscored']})" if st["unscored"] else ""), flush=True)

    summary = {
        "exp_id": args.exp_id,
        "commit": _git_short_sha(),
        "benchmark": BENCHMARK,
        "split": args.split,
        "preset": args.preset,
        "judge_model": args.judge_model,
        "judge_effort": args.judge_effort,
        "judge_prompt": "official vendor/benchmark/judge.py construct_judge_messages (verbatim)",
        "official_reference_judge": "gemini-2.5-flash",
        "config": {k: v for k, v in cfg_dict.items() if k not in ("api_token", "base_url")},
        "wall_s": round(wall_s, 1),
        **summ,
        "records": sorted(records, key=lambda r: (r["category"], r["task_id"])),
    }
    out_name = "summary_rejudge_" + args.judge_model + ".json" if args.rejudge else "summary.json"
    (logs_root / out_name).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {logs_root / out_name}", flush=True)

    if args.append_tsv:
        tsv = _append_tsv(
            {
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "exp_id": args.exp_id,
                "commit": _git_short_sha(),
                "split": args.split,
                "passed": summ["passed"],
                "total": summ["tasks"],
                "pass_rate_pct": f"{summ['pass_rate_pct']:.1f}",
                "avg_steps": summ["avg_steps"],
                "wall_s": f"{wall_s:.0f}",
                "s1_model": f"{cfg.s1_model}({cfg.s1_reasoning_effort})",
                "s2_model": f"{cfg.s2_model}({cfg.s2_reasoning_effort})" if cfg.arch == "rua_dual_brain" else "-",
                "judge_model": f"{args.judge_model}({args.judge_effort})",
                "captcha_tasks": summ["captcha_tasks"],
                "judge_errors": summ["judge_errors"],
                "status": args.status,
                "notes": args.notes,
            }
        )
        print(f"Appended row to {tsv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
