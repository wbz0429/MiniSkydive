#!/usr/bin/env python3
"""Same-environment, same-judge CONTROL: official browser-use 0.13.7 Agent + deepseek-v4-flash.

Runs the exact official `frameworks/browser_use/run_task.py` agent recipe (default `Agent(...)`,
`use_judge=False`, `use_vision=True`) but with:
- the model served by our MaaS gateway (OpenAI-compatible `ChatOpenAI`),
- a LOCAL headless Chromium routed through the same proxy as MiniSkydive,
- the SAME judge model + verbatim official judge prompt as `eval_bu.py`.

This isolates the framework/architecture contribution: identical tasks, browser network path,
wall-clock budget, base model and judge -> only the agent framework differs.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import datetime
import json
import logging
import os
import pathlib
import sys
import time
from typing import Any

os.environ["BROWSER_USE_SETUP_LOGGING"] = "false"
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")
logging.basicConfig(level=logging.CRITICAL)


def _pin_proxy_env() -> None:
    """Avoid macOS *system* SOCKS proxy leaking into CDP websockets / the MaaS HTTP client.

    With explicit env proxies present, urllib/httpx/websockets honor NO_PROXY instead of the macOS
    system configuration, so localhost CDP and the direct-IP MaaS gateway connect directly while
    nothing else changes (Chromium itself gets the proxy via ProxySettings).
    """
    from urllib.parse import urlparse

    proxy = os.environ.get("BU_PROXY", "http://127.0.0.1:7890")
    maas_host = ""
    try:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
        from skydive_agent.browser_cua.llm_bridge import load_maas_credentials

        maas_host = urlparse(load_maas_credentials()[0]).hostname or ""
    except Exception:
        pass
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ[k] = proxy
    for k in ("ALL_PROXY", "all_proxy"):
        os.environ.pop(k, None)
    bypass = ",".join(x for x in ("localhost", "127.0.0.1", "::1", maas_host) if x)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = bypass


_pin_proxy_env()

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_bu as ev  # noqa: E402

from browser_use import Agent, Browser  # noqa: E402
from browser_use.browser.profile import ProxySettings  # noqa: E402
from browser_use.llm import ChatOpenAI  # noqa: E402


def _encode(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        try:
            out.append(base64.b64encode(pathlib.Path(p).read_bytes()).decode())
        except OSError:
            pass
    return out


async def run_one_inproc(task: dict[str, Any], opts: dict[str, Any]) -> dict[str, Any]:
    """Execute and judge a single task inside an isolated worker process."""
    base_url, token, _ = ev.load_maas_credentials()
    rec: dict[str, Any] = {"task_id": task["task_id"], "category": task["category"], "score": None}
    t0 = time.perf_counter()
    browser = Browser(headless=True, proxy=ProxySettings(server=opts["proxy"]) if opts["proxy"] else None)
    llm = ChatOpenAI(
        model=opts["model"],
        base_url=base_url,
        api_key=token,
        max_completion_tokens=16384,
        frequency_penalty=None,
        timeout=180,
        max_retries=5,
    )
    agent = Agent(
        task=task["confirmed_task"],
        llm=llm,
        browser=browser,
        use_judge=False,
        use_vision=True,
        enable_signal_handler=False,
    )
    try:
        try:
            history = await asyncio.wait_for(agent.run(max_steps=opts["max_steps"]), timeout=opts["task_timeout"])
        except asyncio.TimeoutError:
            history = agent.history
            rec["execution_error"] = f"timeout {opts['task_timeout']}s"
        except (Exception, asyncio.CancelledError) as exc:
            history = agent.history
            rec["execution_error"] = f"{type(exc).__name__}: {exc}"[:300]
        final_result = history.final_result() or "Agent did not return a result"
        steps = history.agent_steps()
        shots = _encode([p for p in history.screenshot_paths() if p is not None])
        rec.update(steps=history.number_of_steps())
    finally:
        try:
            await browser.kill()
        except (Exception, asyncio.CancelledError):
            pass
    try:
        jr = await asyncio.to_thread(
            ev.judge_trace,
            task=task,
            final_result=final_result,
            agent_steps=steps,
            screenshots_b64=shots,
            judge_model=opts["judge_model"],
            judge_effort=opts["judge_effort"],
        )
        rec.update(
            score=1 if jr["verdict"] else 0,
            status="judged",
            judge_captcha=jr["reached_captcha"],
            failure_reason=jr["failure_reason"][:400],
        )
    except Exception as exc:
        jr = None
        rec.update(status="judge_error", error=str(exc)[:300])
    rec["wall_s"] = round(time.perf_counter() - t0, 1)
    run_dir = pathlib.Path(opts["run_data_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / f"{task['task_id']}.json").write_text(
        json.dumps(
            {
                "task_id": task["task_id"],
                "category": task["category"],
                "final_result": final_result,
                "agent_steps": steps,
                "screenshots_b64": shots,
                "judgement": jr,
                "record": rec,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    icon = {1: "PASS", 0: "FAIL"}.get(rec["score"], "UNSCORED")
    print(f"  {icon} {task['task_id'][:12]} [{task['category']}] steps={rec.get('steps')} wall={rec['wall_s']}s", flush=True)
    return rec


async def run_one_subproc(task: dict[str, Any], sem: asyncio.Semaphore, opts: dict[str, Any]) -> dict[str, Any]:
    """Run one task in a fresh Python subprocess so bubus CancelledError never aborts sibling tasks."""
    run_dir = pathlib.Path(opts["run_data_dir"])
    art_file = run_dir / f"{task['task_id']}.json"
    if opts.get("resume") and art_file.is_file():
        try:
            saved = json.loads(art_file.read_text(encoding="utf-8"))
            rec = saved.get("record") or {}
            if rec.get("status") == "judged" and int(rec.get("steps") or 0) > 0:
                icon = {1: "PASS", 0: "FAIL"}.get(rec.get("score"), "UNSCORED")
                print(
                    f"  RESUME-{icon} {task['task_id'][:12]} [{task['category']}] steps={rec.get('steps')} wall={rec.get('wall_s')}s",
                    flush=True,
                )
                return rec
        except Exception:
            pass

    async with sem:
        cmd = [
            sys.executable,
            str(pathlib.Path(__file__).resolve()),
            "--exp-id",
            opts["exp_id"],
            "--single-task-id",
            task["task_id"],
            "--model",
            opts["model"],
            "--judge-model",
            opts["judge_model"],
            "--judge-effort",
            opts["judge_effort"],
            "--max-steps",
            str(opts["max_steps"]),
            "--task-timeout",
            str(opts["task_timeout"]),
            "--proxy",
            opts["proxy"],
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=opts["task_timeout"] + 240)
            if stdout:
                for ln in stdout.decode("utf-8", errors="replace").splitlines():
                    if ln.strip().startswith(("PASS", "FAIL", "UNSCORED")):
                        print(f"  {ln.strip()}", flush=True)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()

        if art_file.is_file():
            try:
                return json.loads(art_file.read_text(encoding="utf-8"))["record"]
            except Exception:
                pass
        rec = {
            "task_id": task["task_id"],
            "category": task["category"],
            "score": 0,
            "steps": 0,
            "status": "worker_crash",
            "error": f"Subprocess exited {proc.returncode} without artifact",
            "wall_s": 0.0,
        }
        print(f"  FAIL {task['task_id'][:12]} [{task['category']}] worker_crash rc={proc.returncode}", flush=True)
        return rec


async def amain() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", default="bu_ctrl")
    ap.add_argument("--split", default="dev20")
    ap.add_argument("--single-task-id", default="", help="Internal flag: execute one task in an isolated subprocess")
    ap.add_argument("--resume", action="store_true", help="Reuse already-judged non-zero-step task artifacts")
    ap.add_argument("--model", default="deepseek-v4-flash")
    ap.add_argument("--judge-model", default="gpt-6.2-sol")
    ap.add_argument("--judge-effort", default="medium")
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--task-timeout", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--proxy", default=os.environ.get("BU_PROXY", "http://127.0.0.1:7890"))
    ap.add_argument("--append-tsv", action="store_true")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    all_tasks = ev.load_tasks()
    logs_root = ev.BU_DIR / "logs" / args.exp_id
    run_dir = logs_root / "run_data"
    run_dir.mkdir(parents=True, exist_ok=True)
    opts = vars(args) | {"run_data_dir": str(run_dir)}

    if args.single_task_id:
        by_id = {t["task_id"]: t for t in all_tasks}
        await run_one_inproc(by_id[args.single_task_id], opts)
        return 0

    tasks = ev.resolve_split(all_tasks, args.split)
    print(f"=== CONTROL browser-use 0.13.7 + {args.model} | split={args.split} ({len(tasks)}) judge={args.judge_model} ===", flush=True)
    t0 = time.perf_counter()
    sem = asyncio.Semaphore(args.workers)
    records = await asyncio.gather(*(run_one_subproc(t, sem, opts) for t in tasks))
    wall = time.perf_counter() - t0
    summ = ev.summarize(list(records))
    print(f"\nCONTROL Score: {summ['passed']}/{summ['tasks']} ({summ['pass_rate_pct']:.1f}%) judge_errors={summ['judge_errors']}")
    for cat, st in summ["per_category"].items():
        print(f"  {cat:18s}: {st['passed']}/{st['total']}")
    (logs_root / "summary.json").write_text(json.dumps({"exp_id": args.exp_id, "framework": "browser-use 0.13.7",
        "model": args.model, "judge_model": args.judge_model, "split": args.split, "wall_s": round(wall, 1), **summ,
        "records": list(records)}, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.append_tsv:
        ev._append_tsv({
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "exp_id": args.exp_id,
            "commit": ev._git_short_sha(), "split": args.split, "passed": summ["passed"], "total": summ["tasks"],
            "pass_rate_pct": f"{summ['pass_rate_pct']:.1f}", "avg_steps": summ["avg_steps"], "wall_s": f"{wall:.0f}",
            "s1_model": f"browser-use-0.13.7:{args.model}", "s2_model": "-",
            "judge_model": f"{args.judge_model}({args.judge_effort})", "captcha_tasks": summ["captcha_tasks"],
            "judge_errors": summ["judge_errors"], "status": "CONTROL", "notes": args.notes,
        })
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(amain()))
