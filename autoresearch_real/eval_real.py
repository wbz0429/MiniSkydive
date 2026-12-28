#!/usr/bin/env python3
"""Immutable REAL Bench evaluation harness for MiniSkydive Browser-CUA AutoResearch.

Runs official `agisdk.REAL.harness` tasks in parallel worker processes, retries ONLY
`n_steps == 0` transient cold-boot Playwright page-load timeouts once, summarizes
per-website scores, saves full diagnostic traces to `autoresearch_real/logs/`, and
optionally appends a row to `autoresearch_real/results.tsv`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import datetime
import json
import os
import pathlib
import subprocess
import sys
import time
from collections import defaultdict
from typing import Any

# Standardize browser timezone to UTC (matching Linux cloud CI / official REAL Bench servers)
# so JS Date.toISOString() never shifts calendar dates backwards in UTC+N host timezones.
os.environ.setdefault("TZ", "UTC")
if hasattr(time, "tzset"):
    time.tzset()

# Ensure repo `src/` is importable when invoked via `.venv-real/bin/python`
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from skydive_agent.browser_cua.agent import BrowserCUAConfig, create_real_agent_args  # noqa: E402

# Deterministic stratified Dev-20 split covering ALL 10 live REAL Bench v2 websites
# (index 0 and len//2 of each naturally-sorted site list, plus marrisuite-8 & 3rd gomail).
DEV20_TASKS: list[str] = [
    "v2.dashdish-1",
    "v2.dashdish-10",
    "v2.gocalendar-4",
    "v2.gocalendar-12",
    "v2.gomail-1",
    "v2.gomail-11",
    "v2.gomail-18",
    "v2.marrisuite-8",
    "v2.networkin-1",
    "v2.networkin-13",
    "v2.omnizon-3",
    "v2.omnizon-24",
    "v2.opendining-1",
    "v2.opendining-7",
    "v2.staynb-1",
    "v2.staynb-12",
    "v2.topwork-2",
    "v2.topwork-10",
    "v2.udriver-2",
    "v2.udriver-13",
]

# Sites currently returning HTTP 404/451 upstream on Vercel infrastructure
INFRA_DOWN_SITES = {
    "v1": {"omnizon"},   # HTTP 451 DMCA_TAKEDOWN
    "v2": {"zilloft"},   # HTTP 404 DEPLOYMENT_NOT_FOUND
}


def _site_of(canonical_task: str) -> str:
    bare = canonical_task.split(".", 1)[1] if "." in canonical_task else canonical_task
    return bare.rsplit("-", 1)[0]


def _task_num(canonical_task: str) -> int:
    bare = canonical_task.split(".", 1)[1] if "." in canonical_task else canonical_task
    try:
        return int(bare.rsplit("-", 1)[1])
    except (ValueError, IndexError):
        return 0


def discover_live_tasks(version: str = "v2", *, pure_deterministic_only: bool = False) -> list[str]:
    """List live canonical tasks for `version` (only reading `possible` and eval type)."""
    from agisdk.REAL.browsergym.webclones.task_config import VERSION_DIRS

    tasks_dir = pathlib.Path(VERSION_DIRS[version]) / "tasks"
    down = INFRA_DOWN_SITES.get(version, set())
    tasks: list[str] = []
    for f in sorted(tasks_dir.glob("*.json")):
        site = f.stem.rsplit("-", 1)[0]
        if site in down:
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        if not data.get("possible", True):
            continue
        if pure_deterministic_only:
            eval_types = {ev.get("type") for ev in data.get("evals", [])}
            if "llm_boolean" in eval_types:
                continue
        tasks.append(f"{version}.{f.stem}")
    tasks.sort(key=lambda t: (_site_of(t), _task_num(t)))
    return tasks


def resolve_task_list(split: str) -> tuple[str, list[str]]:
    if split == "dev20":
        return "v2", list(DEV20_TASKS)
    if split == "full111":
        return "v2", discover_live_tasks("v2")
    if split == "v1det47":
        return "v1", discover_live_tasks("v1", pure_deterministic_only=True)
    if split.startswith("site:"):
        site_name = split.split(":", 1)[1].strip()
        all_v2 = discover_live_tasks("v2")
        picked = [t for t in all_v2 if _site_of(t) == site_name]
        if not picked:
            raise ValueError(f"No live v2 tasks found for site '{site_name}'")
        return "v2", picked
    if split.startswith("task:"):
        raw = [x.strip() for x in split.split(":", 1)[1].split(",") if x.strip()]
        ver = raw[0].split(".", 1)[0] if "." in raw[0] else "v2"
        canon = [t if "." in t else f"{ver}.{t}" for t in raw]
        return ver, canon
    raise ValueError(f"Unknown --split '{split}'. Use dev20 | full111 | v1det47 | site:<name> | task:<id,...>")


def _run_one_task_worker(args_tuple: tuple[str, str, dict[str, Any], int, str, int, bool]) -> dict[str, Any]:
    """Subprocess worker executing a single REAL Bench task via official `REAL.harness`."""
    task_name, version, cfg_dict, max_steps, results_dir, boot_retries, record_video = args_tuple
    from agisdk import REAL

    cfg_dict = dict(cfg_dict)
    official_model = str(cfg_dict.pop("_official_demo_model", "") or "")
    cfg = BrowserCUAConfig(**cfg_dict)
    attempt = 0
    last_record: dict[str, Any] = {}
    t_start = time.perf_counter()

    while attempt <= boot_retries:
        attempt += 1
        if official_model:
            from skydive_agent.browser_cua.real_official_baseline import create_official_demo_args

            agent_args = create_official_demo_args(official_model)
        else:
            agent_args = create_real_agent_args(cfg, agent_name=f"MiniSkydive_{cfg.arch}")
        h = REAL.harness(
            agentargs=agent_args,
            task_name=task_name,
            task_version=version,
            headless=True,
            max_steps=max_steps,
            use_axtree=cfg.use_axtree,
            use_screenshot=cfg.use_screenshot,
            num_workers=1,
            use_cache=False,
            force_refresh=True,
            results_dir=results_dir,
        )
        if record_video:
            h.env_args["record_video"] = True
        res = h.run()
        rec = res.get(task_name, {})
        last_record = {
            "task_name": task_name,
            "site": _site_of(task_name),
            "cum_reward": float(rec.get("cum_reward", 0.0) or 0.0),
            "success": float(rec.get("cum_reward", 0.0) or 0.0) >= 1.0,
            "n_steps": int(rec.get("n_steps", 0) or 0),
            "elapsed_time": round(float(rec.get("elapsed_time", 0.0) or 0.0), 2),
            "err_msg": str(rec.get("err_msg") or "")[:400] if rec.get("err_msg") else "",
            "attempts": attempt,
        }
        # Retry ONLY transient infra failures:
        # 1) browser failed cold-boot before Step 1 (`n_steps == 0`), or
        # 2) agisdk's Vercel `/finish` state-fetch endpoint timed out (`Validation endpoint not yet available`).
        is_transient_infra_timeout = (
            last_record["n_steps"] == 0
            and last_record["err_msg"]
            and any(k in last_record["err_msg"] for k in ("Timeout", "ERR_CONNECTION", "ERR_PROXY", "TargetClosed"))
        ) or ("Validation endpoint not yet available" in last_record["err_msg"])
        if not is_transient_infra_timeout:
            break
        time.sleep(3.0)

    last_record["wall_time"] = round(time.perf_counter() - t_start, 2)

    # Merge token/S2 stats from trace file if present
    trace_dir = cfg_dict.get("trace_dir")
    if trace_dir:
        bare_id = task_name.split(".", 1)[1] if "." in task_name else task_name
        tpath = pathlib.Path(trace_dir) / f"{bare_id}.json"
        if tpath.is_file():
            try:
                tdata = json.loads(tpath.read_text(encoding="utf-8"))
                last_record["prompt_tokens"] = int(tdata.get("total_prompt_tokens", 0))
                last_record["completion_tokens"] = int(tdata.get("total_completion_tokens", 0))
                last_record["s2_calls"] = int(tdata.get("s2_calls", 0))
                last_record["goal"] = str(tdata.get("goal", ""))
                steps = tdata.get("steps") or []
                last_record["last_action"] = steps[-1].get("action", "") if steps else ""
                last_record["last_url"] = steps[-1].get("url", "") if steps else ""
            except Exception:
                pass

    return last_record


def _git_short_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _append_tsv(
    tsv_path: pathlib.Path,
    *,
    exp_id: str,
    split: str,
    passed: int,
    total: int,
    avg_steps: float,
    wall_s: float,
    s1_model: str,
    s2_model: str,
    status: str,
    notes: str,
) -> None:
    header = "timestamp\texp_id\tcommit\tsplit\tpassed\ttotal\tpass_rate_pct\tavg_steps\twall_s\ts1_model\ts2_model\tstatus\tnotes\n"
    if not tsv_path.exists():
        tsv_path.write_text(header, encoding="utf-8")
    rate = (passed / total * 100.0) if total else 0.0
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = (
        f"{ts}\t{exp_id}\t{_git_short_sha()}\t{split}\t{passed}\t{total}\t"
        f"{rate:.1f}\t{avg_steps:.2f}\t{wall_s:.1f}\t{s1_model}\t{s2_model}\t{status}\t{notes}\n"
    )
    with tsv_path.open("a", encoding="utf-8") as fh:
        fh.write(row)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate MiniSkydive Browser-CUA on REAL Bench")
    parser.add_argument("--exp-id", default="exp_dev", help="Experiment ID (used for log directory & TSV)")
    parser.add_argument("--split", default="dev20", help="dev20 | full111 | v1det47 | site:<name> | task:<id,...>")
    parser.add_argument("--arch", default="baseline", choices=["baseline", "rua_dual_brain"])
    parser.add_argument(
        "--official-demo-model",
        default="",
        help="Run the stock agisdk REAL DemoAgent (official harness agent) with this MaaS model instead of MiniSkydive",
    )
    parser.add_argument("--s1-model", default="deepseek-v4-flash")
    parser.add_argument("--s1-effort", default="low", choices=["none", "low", "medium", "high"])
    parser.add_argument("--s2-model", default="deepseek-v4-flash")
    parser.add_argument("--s2-effort", default="high", choices=["none", "low", "medium", "high"])
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--boot-retries", type=int, default=2, help="Retries ONLY for n_steps==0 cold-boot network timeouts")
    parser.add_argument(
        "--retry-infra-only",
        action="store_true",
        help="Resume an existing summary.json by re-running ONLY Vercel cold-boot (n_steps==0) or /finish endpoint timeout records",
    )
    parser.add_argument("--record-video", action="store_true", help="Record Playwright browser screen video (.webm) per task")
    # Feature toggles for clean ablation
    parser.add_argument("--compact-axtree", action="store_true")
    parser.add_argument("--axtree-max-chars", type=int, default=80000)
    parser.add_argument("--som", action="store_true")
    parser.add_argument("--prev-screenshot", action="store_true")
    parser.add_argument("--element-index", action="store_true")
    parser.add_argument("--center-coords", action="store_true")
    parser.add_argument("--extended-actions", action="store_true")
    parser.add_argument("--multiaction", action="store_true")
    parser.add_argument("--structured-memory", action="store_true")
    parser.add_argument("--stagnation-recovery", action="store_true")
    parser.add_argument("--crop-zoom", action="store_true")
    parser.add_argument("--s2-verifier", action="store_true")
    parser.add_argument("--zero-trust-verifier", action="store_true")
    parser.add_argument("--evidence-ledger", action="store_true")
    parser.add_argument("--calc-and-find", action="store_true")
    parser.add_argument("--spa-view-ledger", action="store_true")
    parser.add_argument("--modal-safe-multiaction", action="store_true")
    parser.add_argument("--final-step-terminal-guard", action="store_true")
    parser.add_argument("--s2-initial-plan", action="store_true")
    parser.add_argument(
        "--preset",
        default="",
        choices=["", "baseline", "rua_full", "rua_v3", "rua_v4", "rua_v5", "rua_v6", "rua_v7"],
        help="Shorthand preset flags",
    )
    parser.add_argument("--append-tsv", action="store_true")
    parser.add_argument("--status", default="CANDIDATE")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    if args.preset in ("rua_full", "rua_v3", "rua_v4", "rua_v5", "rua_v6", "rua_v7"):
        args.arch = "rua_dual_brain"
        args.compact_axtree = True
        args.som = True
        args.element_index = True
        args.center_coords = True
        args.extended_actions = True
        args.structured_memory = True
        args.stagnation_recovery = True
        args.s2_verifier = True
        if args.preset in ("rua_v3", "rua_v4", "rua_v5", "rua_v6", "rua_v7"):
            args.multiaction = True
        if args.preset in ("rua_v4", "rua_v5", "rua_v6", "rua_v7"):
            args.prev_screenshot = True
            args.axtree_max_chars = max(args.axtree_max_chars, 80000)
        if args.preset in ("rua_v5", "rua_v6", "rua_v7"):
            args.zero_trust_verifier = True
            args.crop_zoom = True
        if args.preset in ("rua_v6", "rua_v7"):
            args.evidence_ledger = True
            args.calc_and_find = True
        if args.preset == "rua_v7":
            args.spa_view_ledger = True
            args.modal_safe_multiaction = True
            args.final_step_terminal_guard = True

    version, tasks = resolve_task_list(args.split)

    logs_root = REPO_ROOT / "autoresearch_real" / "logs" / args.exp_id
    traces_dir = logs_root / "traces"
    results_dir = REPO_ROOT / "autoresearch_real" / "results" / args.exp_id
    logs_root.mkdir(parents=True, exist_ok=True)
    traces_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    cfg = BrowserCUAConfig(
        arch=args.arch,
        s1_model=args.s1_model,
        s1_reasoning_effort=args.s1_effort,
        s2_model=args.s2_model,
        s2_reasoning_effort=args.s2_effort,
        use_compact_axtree=args.compact_axtree,
        axtree_max_chars=args.axtree_max_chars,
        use_som=args.som,
        use_prev_screenshot=args.prev_screenshot,
        use_element_index=args.element_index,
        include_center_coords=args.center_coords,
        use_extended_actions=args.extended_actions,
        use_multiaction=args.multiaction,
        max_steps=args.max_steps,
        use_structured_memory=args.structured_memory,
        use_stagnation_recovery=args.stagnation_recovery,
        use_crop_zoom_recovery=args.crop_zoom,
        use_s2_verifier=args.s2_verifier,
        use_zero_trust_verifier=args.zero_trust_verifier,
        use_evidence_ledger=args.evidence_ledger,
        use_calc_and_find_tools=args.calc_and_find,
        use_spa_view_ledger=args.spa_view_ledger,
        use_modal_safe_multiaction=args.modal_safe_multiaction,
        use_final_step_terminal_guard=args.final_step_terminal_guard,
        use_s2_initial_plan=args.s2_initial_plan,
        trace_dir=str(traces_dir),
    )

    print(
        f"=== REAL Bench Eval [{args.exp_id}] split={args.split} ({len(tasks)} tasks, ver={version}) "
        f"arch={cfg.arch} S1={cfg.s1_model}({cfg.s1_reasoning_effort}) S2={cfg.s2_model}({cfg.s2_reasoning_effort}) "
        f"workers={args.workers} max_steps={args.max_steps} ===",
        flush=True,
    )

    t0 = time.perf_counter()
    cfg_dict = dataclasses.asdict(cfg)
    if args.official_demo_model:
        cfg_dict["_official_demo_model"] = args.official_demo_model
        cfg_dict["use_axtree"] = True
        cfg_dict["use_screenshot"] = True

    prior_wall_s = 0.0
    records: list[dict[str, Any]] = []
    existing_summary = logs_root / "summary.json"
    if args.retry_infra_only and existing_summary.is_file():
        prev_data = json.loads(existing_summary.read_text(encoding="utf-8"))
        prior_wall_s = float(prev_data.get("wall_s", 0.0) or 0.0)
        retry_set: set[str] = set()
        for r in prev_data.get("records", []):
            em = str(r.get("err_msg") or "")
            is_infra = (int(r.get("n_steps", 0) or 0) == 0 and bool(em)) or ("Validation endpoint not yet available" in em)
            if is_infra:
                retry_set.add(r["task_name"])
            else:
                records.append(r)
        tasks_to_run = [t for t in tasks if t in retry_set]
        print(f"  [retry-infra-only] Retaining {len(records)} clean tasks; retrying {len(tasks_to_run)} Vercel infra-timeout tasks: {tasks_to_run}", flush=True)
    else:
        tasks_to_run = list(tasks)

    work_items = [
        (t, version, cfg_dict, args.max_steps, str(results_dir), args.boot_retries, args.record_video)
        for t in tasks_to_run
    ]

    if args.workers <= 1:
        for item in work_items:
            rec = _run_one_task_worker(item)
            records.append(rec)
            icon = "PASS" if rec["success"] else "FAIL"
            print(
                f"  [{len(records):03d}/{len(tasks):03d}] {icon} {rec['task_name']} "
                f"steps={rec['n_steps']} time={rec['wall_time']}s"
                + (f" ERR={rec['err_msg'][:80]}" if rec["err_msg"] else ""),
                flush=True,
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            future_map = {pool.submit(_run_one_task_worker, item): item[0] for item in work_items}
            for fut in concurrent.futures.as_completed(future_map):
                tname = future_map[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    rec = {
                        "task_name": tname,
                        "site": _site_of(tname),
                        "cum_reward": 0.0,
                        "success": False,
                        "n_steps": 0,
                        "elapsed_time": 0.0,
                        "wall_time": 0.0,
                        "err_msg": f"Worker crashed: {exc}"[:300],
                    }
                records.append(rec)
                icon = "PASS" if rec["success"] else "FAIL"
                print(
                    f"  [{len(records):03d}/{len(tasks):03d}] {icon} {rec['task_name']} "
                    f"steps={rec['n_steps']} time={rec['wall_time']}s"
                    + (f" ERR={rec['err_msg'][:80]}" if rec["err_msg"] else ""),
                    flush=True,
                )

    wall_s = prior_wall_s + (time.perf_counter() - t0)
    records.sort(key=lambda r: (_site_of(r["task_name"]), _task_num(r["task_name"])))

    passed = sum(1 for r in records if r["success"])
    total = len(records)
    pass_rate = (passed / total * 100.0) if total else 0.0
    avg_steps = (sum(r["n_steps"] for r in records) / total) if total else 0.0
    infra_errors = sum(1 for r in records if r["n_steps"] == 0 and r["err_msg"])
    total_ptok = sum(r.get("prompt_tokens", 0) for r in records)
    total_ctok = sum(r.get("completion_tokens", 0) for r in records)
    total_s2 = sum(r.get("s2_calls", 0) for r in records)

    by_site: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    for r in records:
        by_site[r["site"]]["total"] += 1
        if r["success"]:
            by_site[r["site"]]["passed"] += 1

    print("\n================ REAL BENCH SUMMARY ================", flush=True)
    print(f"Exp ID      : {args.exp_id} ({args.split})", flush=True)
    print(f"Score       : {passed}/{total} ({pass_rate:.1f}%)", flush=True)
    if args.split == "full111":
        dev_set = set(DEV20_TASKS)
        dev_recs = [r for r in records if r["task_name"] in dev_set]
        ho_recs = [r for r in records if r["task_name"] not in dev_set]
        dp = sum(1 for r in dev_recs if r["success"])
        hp = sum(1 for r in ho_recs if r["success"])
        print(
            f"Split Check : Dev-20 = {dp}/{len(dev_recs)} ({dp/max(1,len(dev_recs))*100:.1f}%) | "
            f"Unseen HeldOut-91 = {hp}/{len(ho_recs)} ({hp/max(1,len(ho_recs))*100:.1f}%)",
            flush=True,
        )
    print(f"Avg Steps   : {avg_steps:.2f} | Wall Time: {wall_s:.1f}s | Boot Errors: {infra_errors}", flush=True)
    print(f"Tokens      : prompt={total_ptok:,} completion={total_ctok:,} | S2 calls={total_s2}", flush=True)
    print("Per-Site Breakdown:", flush=True)
    for site, st in sorted(by_site.items()):
        sr = st["passed"] / st["total"] * 100.0 if st["total"] else 0.0
        print(f"  {site:14s}: {st['passed']:2d}/{st['total']:2d} ({sr:5.1f}%)", flush=True)

    summary = {
        "exp_id": args.exp_id,
        "commit": _git_short_sha(),
        "split": args.split,
        "version": version,
        "passed": passed,
        "total": total,
        "pass_rate_pct": round(pass_rate, 2),
        "avg_steps": round(avg_steps, 2),
        "wall_s": round(wall_s, 1),
        "infra_errors": infra_errors,
        "total_prompt_tokens": total_ptok,
        "total_completion_tokens": total_ctok,
        "total_s2_calls": total_s2,
        "config": {k: v for k, v in cfg_dict.items() if k not in ("api_token", "base_url")},
        "per_site": dict(sorted(by_site.items())),
        "records": records,
    }
    summary_path = logs_root / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved summary: {summary_path}", flush=True)

    if args.append_tsv:
        tsv_path = REPO_ROOT / "autoresearch_real" / "results.tsv"
        _append_tsv(
            tsv_path,
            exp_id=args.exp_id,
            split=args.split,
            passed=passed,
            total=total,
            avg_steps=avg_steps,
            wall_s=wall_s,
            s1_model=(
                f"REAL-DemoAgent:{args.official_demo_model}"
                if args.official_demo_model
                else f"{cfg.s1_model}({cfg.s1_reasoning_effort})"
            ),
            s2_model=f"{cfg.s2_model}({cfg.s2_reasoning_effort})" if (cfg.arch == "rua_dual_brain" and not args.official_demo_model) else "-",
            status=args.status,
            notes=args.notes,
        )
        print(f"Appended row to {tsv_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
