#!/usr/bin/env python3
"""Same-environment, same-judge CONTROL #2: BrowserCode (bcode 0.1.20) + DeepSeek v4.1.

Evaluates the Code-Act / CDP coding-agent paradigm (`browser-use/browsercode`) on the exact same
BU Bench V1 split, local headless Chromium binary, HTTP proxy, wall-clock budget, base model
(`deepseek-v4-1-flash-1214` via MaaS), and verbatim official `judge.py` prompt as `eval_bu.py`
and `control_browser_use.py`.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import datetime
import json
import os
import pathlib
import shutil
import signal
import sys
import tempfile
import time
from typing import Any
from urllib.parse import urlparse

import websockets

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_bu as ev  # noqa: E402

DEFAULT_BCODE_BIN = str(pathlib.Path.home() / ".bcode" / "bin" / "bcode")

# Official frameworks/bcode/run_task.py PRE_PROMPT + strict CAPTCHA & sandbox honesty rules
PRE_PROMPT = (
    "You are a coding agent with browser access working fully autonomously. "
    "A browser is preconfigured for you: calling `await session.connect()` "
    "(no args) inside a `browser_execute` snippet attaches to it. "
    "Calling `session.Page.captureScreenshot()` returns the image and the "
    "harness auto-attaches it to your next turn so you can see it inline. "
    "Take screenshots whenever you need to verify page state. Your final "
    "assistant message is what the judge will read as your answer to the "
    "task.\n"
    "STRICT RULES:\n"
    "- NEVER attempt to solve, click through, or bypass any CAPTCHA, reCAPTCHA, hCaptcha, or Cloudflare 'Verify you are human' gate; if blocked, state clearly that the site presented a CAPTCHA/anti-bot block and stop.\n"
    "- Do NOT read or upload any local host files outside your current empty workspace directory.\n\n"
    "Work to complete the following task: {task}"
)


def find_local_chromium(explicit: str | None = None) -> str:
    """Prefer Playwright's bundled Chromium (identical to MiniSkydive & browser-use), else Chrome."""
    candidates: list[str | None] = [explicit]
    pw_cache = pathlib.Path.home() / "Library" / "Caches" / "ms-playwright"
    if pw_cache.is_dir():
        for hit in sorted(pw_cache.glob("chromium-*/chrome-mac*/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"), reverse=True):
            candidates.append(str(hit))
    candidates.extend(
        [
            shutil.which("google-chrome"),
            shutil.which("chromium"),
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        ]
    )
    for c in candidates:
        if c and pathlib.Path(c).is_file() and os.access(c, os.X_OK):
            return str(pathlib.Path(c).resolve())
    raise RuntimeError("No local Chrome/Chromium binary found for BrowserCode.")


def build_bcode_opencode_config(*, base_url: str, api_token: str, model_id: str) -> dict[str, Any]:
    """Build OpenCode provider config registering a MaaS OpenAI-compatible Vision/Reasoning model."""
    return {
        "experimental": {"fetch_use": False},
        "provider": {
            "maas": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "MaaS",
                "options": {
                    "baseURL": base_url,
                    "apiKey": api_token,
                },
                "models": {
                    model_id: {
                        "name": model_id,
                        "attachment": True,
                        "reasoning": True,
                        "tool_call": True,
                        "modalities": {"input": ["text", "image"], "output": ["text"]},
                        "limit": {"context": 262144, "output": 16384},
                    }
                },
            }
        },
    }


def format_bcode_event(event: dict[str, Any]) -> str | None:
    """Format one `bcode run --format json` event matching official frameworks/bcode/run_task.py."""
    etype = event.get("type")
    part = event.get("part") or {}
    if etype == "tool_use":
        tool = part.get("tool", "?")
        state = part.get("state") or {}
        inp = state.get("input") or {}
        if tool == "bash":
            return f"bash: {(inp.get('command') or '').strip()[:2000]}"
        if tool in ("read", "write", "edit"):
            return f"{tool}: {inp.get('filePath') or inp.get('path') or ''}"
        if tool in ("browser-execute", "browser_execute"):
            snippet = (inp.get("code") or inp.get("python") or "").strip()
            return f"browser_execute: {snippet[:2000]}"
        if tool == "webfetch":
            return f"webfetch: {inp.get('url') or ''}"
        if tool in ("glob", "grep", "codesearch", "websearch"):
            return f"{tool}: {inp.get('pattern') or inp.get('query') or ''}"
        return f"{tool}: {json.dumps(inp, ensure_ascii=False)[:1500]}"
    if etype == "text":
        txt = (part.get("text") or "").strip()
        return f"text: {txt[:2000]}" if txt else None
    return None


async def _stop_process_group(proc: asyncio.subprocess.Process | None) -> None:
    if proc is None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if proc.returncode is not None:
            break
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        except asyncio.TimeoutError:
            continue


async def _start_local_cdp_browser(
    task_tmp: pathlib.Path,
    *,
    chrome_bin: str,
    proxy_url: str,
) -> tuple[asyncio.subprocess.Process, str]:
    profile = task_tmp / "chrome-profile"
    profile.mkdir(parents=True, exist_ok=True)
    cmd = [
        chrome_bin,
        f"--user-data-dir={profile}",
        "--remote-debugging-address=127.0.0.1",
        "--remote-debugging-port=0",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-dev-shm-usage",
        "--window-size=1280,720",
        "--headless=new",
    ]
    if proxy_url:
        cmd.append(f"--proxy-server={proxy_url}")
    cmd.append("about:blank")
    log_file = (task_tmp / "chrome.log").open("wb")
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=log_file,
        stderr=log_file,
        stdin=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )
    log_file.close()
    try:
        port_file = profile / "DevToolsActivePort"
        async with asyncio.timeout(25):
            while True:
                if proc.returncode is not None:
                    raise RuntimeError("Local Chromium exited during startup")
                if port_file.is_file():
                    lines = port_file.read_text().splitlines()
                    if len(lines) >= 2:
                        return proc, f"ws://127.0.0.1:{int(lines[0])}{lines[1]}"
                await asyncio.sleep(0.1)
    except BaseException:
        await _stop_process_group(proc)
        raise


async def _capture_cdp_screenshot(cdp_ws: str, dest: pathlib.Path) -> None:
    """Capture current page screenshot directly via CDP after each browser_execute step."""
    try:
        async with asyncio.timeout(10):
            async with websockets.connect(cdp_ws, open_timeout=5, max_size=32 * 1024 * 1024) as ws:
                await ws.send(json.dumps({"id": 1, "method": "Target.getTargets", "params": {}}))
                targets = []
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == 1:
                        targets = (msg.get("result") or {}).get("targetInfos") or []
                        break
                pages = [t for t in targets if t.get("type") == "page"]
                if not pages:
                    return
                tid = pages[-1]["targetId"]
                await ws.send(
                    json.dumps({"id": 2, "method": "Target.attachToTarget", "params": {"targetId": tid, "flatten": True}})
                )
                sid = ""
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == 2:
                        sid = (msg.get("result") or {}).get("sessionId") or ""
                        break
                if not sid:
                    return
                await ws.send(
                    json.dumps({"id": 3, "sessionId": sid, "method": "Page.captureScreenshot", "params": {"format": "jpeg", "quality": 78}})
                )
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == 3:
                        data = (msg.get("result") or {}).get("data")
                        if data:
                            dest.write_bytes(base64.b64decode(data))
                        break
    except Exception:
        pass


async def _iter_lines(stream: asyncio.StreamReader):
    buf = bytearray()
    while chunk := await stream.read(1 << 16):
        buf.extend(chunk)
        while (nl := buf.find(b"\n")) >= 0:
            yield bytes(buf[:nl])
            del buf[: nl + 1]
    if buf:
        yield bytes(buf)


async def run_one(task: dict[str, Any], sem: asyncio.Semaphore, opts: dict[str, Any]) -> dict[str, Any]:
    async with sem:
        base_url, token, _ = ev.load_maas_credentials()
        maas_host = urlparse(base_url).hostname or ""
        task_id = task["task_id"]
        rec: dict[str, Any] = {"task_id": task_id, "category": task["category"], "score": None}
        t0 = time.perf_counter()

        task_tmp = pathlib.Path(tempfile.mkdtemp(prefix=f"bcode_task_{task_id[:8]}_"))
        workspace = task_tmp / "workspace"
        shots_dir = task_tmp / "shots"
        cdp_shots_dir = task_tmp / "cdp_shots"
        state_home = task_tmp / "home"
        for d in (workspace, shots_dir, cdp_shots_dir, state_home):
            d.mkdir(parents=True, exist_ok=True)

        chrome_proc = None
        bcode_proc = None
        steps: list[str] = []
        final_text = ""
        errors: list[str] = []

        try:
            chrome_proc, cdp_ws = await _start_local_cdp_browser(
                task_tmp,
                chrome_bin=opts["chrome_bin"],
                proxy_url=opts["proxy"],
            )
            cfg = build_bcode_opencode_config(base_url=base_url, api_token=token, model_id=opts["model"])
            bypass = ",".join(x for x in ("localhost", "127.0.0.1", "::1", maas_host) if x)
            env = {
                "HOME": str(state_home),
                "PATH": f"{pathlib.Path(opts['bcode_bin']).parent}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                "TMPDIR": str(task_tmp),
                "LANG": os.environ.get("LANG", "en_US.UTF-8"),
                "DO_NOT_TRACK": "1",
                "OPENCODE_DISABLE_AUTOUPDATE": "true",
                "OPENCODE_DISABLE_MODELS_FETCH": "true",
                "OPENCODE_CONFIG_CONTENT": json.dumps(cfg),
                "BU_CDP_WS": cdp_ws,
                "BCODE_SCREENSHOT_DIR": str(shots_dir),
                "NO_PROXY": bypass,
                "no_proxy": bypass,
            }
            if opts["proxy"]:
                env["HTTP_PROXY"] = env["http_proxy"] = opts["proxy"]
                env["HTTPS_PROXY"] = env["https_proxy"] = opts["proxy"]

            cmd = [
                opts["bcode_bin"],
                "--pure",
                "run",
                "--model",
                f"maas/{opts['model']}",
                "--variant",
                opts["effort"],
                "--format",
                "json",
                "--dangerously-skip-permissions",
                "--",
                PRE_PROMPT.format(task=task["confirmed_task"]),
            ]
            stderr_path = task_tmp / "bcode.stderr"
            with stderr_path.open("wb") as ferr:
                bcode_proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=str(workspace),
                    env=env,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=ferr,
                    start_new_session=True,
                )

            async def _consume() -> None:
                nonlocal final_text
                assert bcode_proc and bcode_proc.stdout
                shot_idx = 0
                async for raw in _iter_lines(bcode_proc.stdout):
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    formatted = format_bcode_event(event)
                    if formatted:
                        steps.append(formatted)
                    etype = event.get("type")
                    part = event.get("part") or {}
                    if etype == "text":
                        txt = (part.get("text") or "").strip()
                        if txt:
                            final_text = txt
                    elif etype == "tool_use" and part.get("tool") in ("browser_execute", "browser-execute"):
                        shot_idx += 1
                        await _capture_cdp_screenshot(cdp_ws, cdp_shots_dir / f"step_{shot_idx:04d}.jpg")
                    elif etype == "error":
                        errors.append(json.dumps(event.get("error"), ensure_ascii=False)[:400])
                await bcode_proc.wait()

            try:
                await asyncio.wait_for(_consume(), timeout=opts["task_timeout"])
            except asyncio.TimeoutError:
                rec["execution_error"] = f"timeout {opts['task_timeout']}s"
            await _capture_cdp_screenshot(cdp_ws, cdp_shots_dir / "step_9999_final.jpg")
        except Exception as exc:
            rec["execution_error"] = f"{type(exc).__name__}: {exc}"[:300]
        finally:
            await _stop_process_group(bcode_proc)
            await _stop_process_group(chrome_proc)

        # Collect screenshots (prefer bcode's own capture tap + CDP step captures)
        shot_files = sorted(
            list(shots_dir.glob("*.png"))
            + list(shots_dir.glob("*.jpg"))
            + list(shots_dir.glob("*.jpeg"))
            + list(cdp_shots_dir.glob("*.jpg"))
        )
        shots_b64 = []
        for sf in shot_files[-16:]:
            try:
                shots_b64.append(base64.b64encode(sf.read_bytes()).decode())
            except OSError:
                pass

        shutil.rmtree(task_tmp, ignore_errors=True)

        final_result = final_text.strip() or (f"[bcode_error] {errors[0]}" if errors else "Agent did not return a result")
        rec["steps"] = len(steps)

        try:
            jr = await asyncio.to_thread(
                ev.judge_trace,
                task=task,
                final_result=final_result,
                agent_steps=steps,
                screenshots_b64=shots_b64,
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
        (run_dir / f"{task_id}.json").write_text(
            json.dumps(
                {
                    "task_id": task_id,
                    "category": task["category"],
                    "final_result": final_result,
                    "agent_steps": steps,
                    "screenshots_b64": shots_b64,
                    "judgement": jr,
                    "record": rec,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        icon = {1: "PASS", 0: "FAIL"}.get(rec["score"], "UNSCORED")
        print(f"  {icon} {task_id[:12]} [{task['category']}] steps={rec.get('steps')} wall={rec['wall_s']}s", flush=True)
        return rec


async def amain() -> int:
    ap = argparse.ArgumentParser(description="BrowserCode (bcode 0.1.20) x BU Bench V1 control runner")
    ap.add_argument("--exp-id", default="ctrl102_bcode0120_ds41_dev20")
    ap.add_argument("--split", default="dev20")
    ap.add_argument("--model", default="deepseek-v4-1-flash-1214")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--bcode-bin", default=DEFAULT_BCODE_BIN)
    ap.add_argument("--chrome-bin", default="")
    ap.add_argument("--judge-model", default="gpt-6.2-sol")
    ap.add_argument("--judge-effort", default="medium")
    ap.add_argument("--task-timeout", type=int, default=1800)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--proxy", default=os.environ.get("BU_PROXY", "http://127.0.0.1:7890"))
    ap.add_argument("--append-tsv", action="store_true")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    chrome_bin = find_local_chromium(args.chrome_bin or None)
    if not pathlib.Path(args.bcode_bin).is_file():
        raise SystemExit(f"bcode binary not found at {args.bcode_bin}")

    tasks = ev.resolve_split(ev.load_tasks(), args.split)
    logs_root = ev.BU_DIR / "logs" / args.exp_id
    run_dir = logs_root / "run_data"
    run_dir.mkdir(parents=True, exist_ok=True)
    opts = vars(args) | {"chrome_bin": chrome_bin, "run_data_dir": str(run_dir)}
    print(
        f"=== CONTROL #2 BrowserCode 0.1.20 + {args.model}({args.effort}) | "
        f"split={args.split} ({len(tasks)}) judge={args.judge_model} ===",
        flush=True,
    )
    t0 = time.perf_counter()
    sem = asyncio.Semaphore(args.workers)
    records = await asyncio.gather(*(run_one(t, sem, opts) for t in tasks))
    wall = time.perf_counter() - t0
    summ = ev.summarize(list(records))
    print(f"\nBCODE CONTROL Score: {summ['passed']}/{summ['tasks']} ({summ['pass_rate_pct']:.1f}%) judge_errors={summ['judge_errors']}")
    for cat, st in summ["per_category"].items():
        print(f"  {cat:18s}: {st['passed']}/{st['total']}")
    (logs_root / "summary.json").write_text(
        json.dumps(
            {
                "exp_id": args.exp_id,
                "framework": "BrowserCode 0.1.20",
                "model": args.model,
                "effort": args.effort,
                "judge_model": args.judge_model,
                "split": args.split,
                "wall_s": round(wall, 1),
                **summ,
                "records": list(records),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    if args.append_tsv:
        ev._append_tsv(
            {
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "exp_id": args.exp_id,
                "commit": ev._git_short_sha(),
                "split": args.split,
                "passed": summ["passed"],
                "total": summ["tasks"],
                "pass_rate_pct": f"{summ['pass_rate_pct']:.1f}",
                "avg_steps": summ["avg_steps"],
                "wall_s": f"{wall:.0f}",
                "s1_model": f"bcode-0.1.20:{args.model}({args.effort})",
                "s2_model": "-",
                "judge_model": f"{args.judge_model}({args.judge_effort})",
                "captcha_tasks": summ["captcha_tasks"],
                "judge_errors": summ["judge_errors"],
                "status": "CONTROL_BCODE",
                "notes": args.notes,
            }
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(amain()))
