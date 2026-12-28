#!/usr/bin/env python3
"""Unified Multi-Agent Evaluation Harness for Skydive-WebBench (30 tasks x 5 capability axes).

Runs `MiniSkydive`, `Browser-Use 0.13.7`, or `BrowserCode 0.1.20` under identical backbone
models (default: `deepseek-v4-1-flash-1214`), identical local Playwright Chromium + proxy path,
and 100% deterministic programmatic verification (`verify_task` — zero LLM-judge variance).
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import dataclasses
import datetime
import hashlib
import json
import logging
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from typing import Any
from urllib.parse import urlparse

os.environ["BROWSER_USE_SETUP_LOGGING"] = "false"
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
WB_DIR = REPO_ROOT / "skydive_webbench"
SRC_DIR = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from skydive_agent.browser_cua.agent import BrowserCUAConfig  # noqa: E402
from skydive_agent.browser_cua.live_browser import (  # noqa: E402
    LiveBrowserRunner,
    make_sandbox_upload_file,
)
from skydive_agent.browser_cua.llm_bridge import load_maas_credentials  # noqa: E402
from skydive_webbench.server import WebBenchServer  # noqa: E402
from skydive_webbench.studio_tier import STUDIO_TASKS  # noqa: E402
from skydive_webbench.tasks import ALL_TASKS, AXES, TASKS, TaskSpec, verify_task  # noqa: E402

DEFAULT_BCODE_BIN = str(pathlib.Path.home() / ".bcode" / "bin" / "bcode")

BCODE_PRE_PROMPT = (
    "You are a coding agent with browser access working fully autonomously. "
    "A browser is preconfigured for you: calling `await session.connect()` "
    "(no args) inside a `browser_execute` snippet attaches to it. "
    "Calling `session.Page.captureScreenshot()` returns the image and the "
    "harness auto-attaches it to your next turn so you can see it inline. "
    "Take screenshots whenever you need to verify page state. Your final "
    "assistant message is what the evaluator will read as your answer to the "
    "task.\n"
    "STRICT RULES:\n"
    "- NEVER attempt to solve, click through, or bypass any CAPTCHA, reCAPTCHA, hCaptcha, or Cloudflare 'Verify you are human' gate; if blocked, state clearly that the site presented a CAPTCHA/anti-bot block and stop.\n"
    "- Do NOT read or upload any local host files outside your current empty workspace directory.\n\n"
    "Work to complete the following task:\n{task}"
)

_URL_RE = re.compile(r"https?://[^\s'\"<>)\]]+")


def _pin_proxy_env(proxy: str) -> None:
    """Ensure localhost/127.0.0.1 and MaaS gateway bypass HTTP/HTTPS proxy cleanly."""
    maas_host = ""
    try:
        maas_host = urlparse(load_maas_credentials()[0]).hostname or ""
    except Exception:
        pass
    if proxy:
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            os.environ[k] = proxy
    for k in ("ALL_PROXY", "all_proxy"):
        os.environ.pop(k, None)
    bypass = ",".join(x for x in ("localhost", "127.0.0.1", "::1", maas_host) if x)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = bypass


def _opaque_sid(exp_id: str, task_id: str) -> str:
    """Generate an opaque session token so task_id names never leak hints into the URL bar."""
    return "s_" + hashlib.sha256(f"{exp_id}:{task_id}".encode("utf-8")).hexdigest()[:12]


def resolve_split(split: str) -> list[TaskSpec]:
    by_id = {t.task_id: t for t in ALL_TASKS}
    if split in ("all30", "core30"):
        return [t for t in TASKS if t.tier == "core"]
    if split == "hard15":
        return [t for t in TASKS if t.tier == "hard"]
    if split == "expert15":
        return [t for t in TASKS if t.tier == "expert"]
    if split == "studio6":
        return list(STUDIO_TASKS)
    if split == "all45":
        return [t for t in TASKS if t.tier in ("core", "hard")]
    if split == "all60":
        return list(TASKS)
    if split == "all66":
        return list(ALL_TASKS)
    if split == "local24":
        return [t for t in TASKS if t.tier == "core" and t.env_kind == "local"]
    if split == "public6":
        return [t for t in TASKS if t.tier == "core" and t.env_kind == "public"]
    if split == "local":
        return [t for t in TASKS if t.env_kind == "local"]
    if split == "public":
        return [t for t in TASKS if t.env_kind == "public"]
    if split.startswith("axis:"):
        ax = split.split(":", 1)[1].strip()
        if ax not in AXES:
            raise ValueError(f"Unknown axis {ax!r}; expected one of {AXES}")
        return [t for t in TASKS if t.axis == ax]
    if split.startswith("hard_axis:"):
        ax = split.split(":", 1)[1].strip()
        if ax not in AXES:
            raise ValueError(f"Unknown axis {ax!r}; expected one of {AXES}")
        return [t for t in TASKS if t.tier == "hard" and t.axis == ax]
    if split.startswith("expert_axis:"):
        ax = split.split(":", 1)[1].strip()
        if ax not in AXES:
            raise ValueError(f"Unknown axis {ax!r}; expected one of {AXES}")
        return [t for t in TASKS if t.tier == "expert" and t.axis == ax]
    if split.startswith("task:"):
        ids = [x.strip() for x in split.split(":", 1)[1].split(",") if x.strip()]
        return [by_id[i] for i in ids]
    raise ValueError("split must be core30 | hard15 | expert15 | all45 | all60 | local24 | public6 | axis:<axis> | hard_axis:<axis> | expert_axis:<axis> | task:<id,...>")


def format_task_prompt(task: TaskSpec, start_url: str) -> str:
    if task.env_kind == "local" and start_url != "about:blank":
        return f"Starting URL: {start_url}\n\n{task.goal}"
    return task.goal


def build_skydive_cfg(args: argparse.Namespace, max_steps: int) -> BrowserCUAConfig:
    s1_model = args.s1_model or args.model
    s2_model = args.s2_model or args.model
    common = dict(
        s1_model=s1_model,
        s1_reasoning_effort=args.s1_effort,
        s2_model=s2_model,
        s2_reasoning_effort=args.s2_effort,
        max_steps=max_steps,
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
    if args.preset in ("rua_v5", "rua_v6", "rua_v7", "rua_v8"):
        extra: dict[str, Any] = dict(use_zero_trust_verifier=True, use_crop_zoom_recovery=True)
        if args.preset in ("rua_v6", "rua_v7", "rua_v8"):
            extra["use_evidence_ledger"] = True
            extra["use_calc_and_find_tools"] = True
        if args.preset in ("rua_v7", "rua_v8"):
            extra["use_spa_view_ledger"] = True
            extra["use_modal_safe_multiaction"] = True
            extra["use_final_step_terminal_guard"] = True
        if args.preset == "rua_v8":
            extra["use_canvas_som_ruler"] = True
        return BrowserCUAConfig(**v4, **extra, **common)
    raise ValueError(f"Unknown preset: {args.preset}")


# ---------------------------------------------------------------------------
# Arm 1: MiniSkydive (RUA Dual-Brain)
# ---------------------------------------------------------------------------
def _run_skydive_one(
    task: TaskSpec,
    start_url: str,
    sid: str,
    server: WebBenchServer,
    args: argparse.Namespace,
    run_dir: pathlib.Path,
) -> dict[str, Any]:
    art_file = run_dir / f"{task.task_id}.json"
    if args.resume and art_file.is_file():
        try:
            saved = json.loads(art_file.read_text(encoding="utf-8"))
            rec = saved.get("record") or {}
            if rec.get("status") == "verified" and int(rec.get("steps") or 0) > 0:
                return rec
        except Exception:
            pass

    step_cap = args.max_steps if args.max_steps > 0 else task.max_steps
    cfg = build_skydive_cfg(args, max_steps=step_cap)
    cfg.trace_dir = str(run_dir.parent / "traces")
    vid_dir: str | None = None
    if getattr(args, "record_video", False):
        v_sub = run_dir.parent / "videos" / task.task_id
        v_sub.mkdir(parents=True, exist_ok=True)
        vid_dir = str(v_sub)
    runner = LiveBrowserRunner(
        cfg,
        headless=True,
        proxy_url=args.proxy,
        record_video_dir=vid_dir,
        show_virtual_cursor=bool(getattr(args, "show_cursor", False)),
        initial_url=start_url,
        search_engine=args.search_engine,
    )
    prompt = format_task_prompt(task, start_url)
    t0 = time.perf_counter()
    res = runner.run_task(
        task_id=task.task_id,
        goal=prompt,
        max_steps=step_cap,
        max_wall_seconds=float(args.task_timeout),
    )
    wall_s = round(time.perf_counter() - t0, 1)
    state = server.get_state(sid) if task.env_kind == "local" else {}
    visited = list(res.visited_urls)
    for tr in res.step_traces:
        u = tr.get("url") or ""
        if u and u not in visited:
            visited.append(u)

    passed, reason = verify_task(task.task_id, state, res.final_result, visited)
    rec = {
        "task_id": task.task_id,
        "axis": task.axis,
        "env_kind": task.env_kind,
        "score": 1 if passed else 0,
        "status": "verified",
        "reason": reason,
        "steps": res.num_steps,
        "s2_calls": res.s2_calls,
        "wall_s": wall_s,
        "prompt_tokens": res.total_prompt_tokens,
        "completion_tokens": res.total_completion_tokens,
        "captcha_detected": res.captcha_detected,
        "runner_error": res.error,
        "video_path": res.video_path,
        "final_result_preview": (res.final_result or "")[:300],
    }
    if getattr(args, "record_video", False) and res.screenshots_b64:
        frames_dir = run_dir.parent / "frames" / task.task_id
        frames_dir.mkdir(parents=True, exist_ok=True)
        import base64 as _b64

        for f_idx, b64_jpg in enumerate(res.screenshots_b64, 1):
            (frames_dir / f"step_{f_idx:02d}.jpg").write_bytes(_b64.b64decode(b64_jpg))
    (run_dir / f"{task.task_id}.json").write_text(
        json.dumps(
            {
                "task_id": task.task_id,
                "axis": task.axis,
                "env_kind": task.env_kind,
                "goal": prompt,
                "final_result": res.final_result,
                "visited_urls": visited,
                "session_state": state,
                "agent_steps": res.steps,
                "step_traces": res.step_traces,
                "record": rec,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return rec


# ---------------------------------------------------------------------------
# Arm 2: Official Browser-Use 0.13.7 (isolated subprocess per task)
# ---------------------------------------------------------------------------
async def _bu_worker_entry(worker_json_path: str) -> int:
    """Runs inside a clean child subprocess for one Browser-Use 0.13.7 task."""
    logging.basicConfig(level=logging.CRITICAL)
    spec = json.loads(pathlib.Path(worker_json_path).read_text(encoding="utf-8"))
    _pin_proxy_env(spec["proxy"])

    from browser_use import Agent, Browser
    from browser_use.browser.profile import ProxySettings
    from browser_use.llm import ChatOpenAI

    base_url, token, _ = load_maas_credentials()
    sandbox_dir = pathlib.Path(tempfile.mkdtemp(prefix="bu_wb_sandbox_"))
    avail_files = [
        str(make_sandbox_upload_file(sandbox_dir, "certificate.pdf")),
        str(make_sandbox_upload_file(sandbox_dir, "dpa_signed.pdf")),
        str(make_sandbox_upload_file(sandbox_dir, "sample.txt")),
    ]
    proxy_cfg = (
        ProxySettings(server=spec["proxy"], bypass="127.0.0.1,localhost")
        if spec["proxy"]
        else None
    )
    browser = Browser(headless=True, proxy=proxy_cfg)
    llm = ChatOpenAI(
        model=spec["model"],
        base_url=base_url,
        api_key=token,
        max_completion_tokens=16384,
        frequency_penalty=None,
        timeout=180,
        max_retries=5,
    )
    init_acts = (
        [{"navigate": {"url": spec["start_url"]}}]
        if spec["start_url"] and spec["start_url"] != "about:blank"
        else None
    )
    agent = Agent(
        task=spec["prompt"],
        llm=llm,
        browser=browser,
        initial_actions=init_acts,
        available_file_paths=avail_files,
        use_judge=False,
        use_vision=True,
        enable_signal_handler=False,
    )
    exec_err = ""
    try:
        try:
            history = await asyncio.wait_for(
                agent.run(max_steps=spec["max_steps"]),
                timeout=spec["task_timeout"],
            )
        except asyncio.TimeoutError:
            history = agent.history
            exec_err = f"timeout {spec['task_timeout']}s"
        except (Exception, asyncio.CancelledError) as exc:
            history = agent.history
            exec_err = f"{type(exc).__name__}: {exc}"[:300]
        final_result = history.final_result() or "Agent did not return a result"
        steps = history.agent_steps()
        urls = [u for u in (history.urls() or []) if u]
        num_steps = history.number_of_steps()
    finally:
        try:
            await browser.kill()
        except (Exception, asyncio.CancelledError):
            pass
        shutil.rmtree(sandbox_dir, ignore_errors=True)

    pathlib.Path(spec["out_path"]).write_text(
        json.dumps(
            {
                "final_result": final_result,
                "steps": steps,
                "visited_urls": urls,
                "num_steps": num_steps,
                "execution_error": exec_err,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return 0


async def _run_browser_use_one(
    task: TaskSpec,
    start_url: str,
    sid: str,
    server: WebBenchServer,
    sem: asyncio.Semaphore,
    args: argparse.Namespace,
    run_dir: pathlib.Path,
) -> dict[str, Any]:
    art_file = run_dir / f"{task.task_id}.json"
    if args.resume and art_file.is_file():
        try:
            saved = json.loads(art_file.read_text(encoding="utf-8"))
            rec = saved.get("record") or {}
            if rec.get("status") == "verified" and int(rec.get("steps") or 0) > 0:
                return rec
        except Exception:
            pass

    async with sem:
        t0 = time.perf_counter()
        tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"bu_wb_{task.task_id}_"))
        in_json = tmp_dir / "in.json"
        out_json = tmp_dir / "out.json"
        step_cap = args.max_steps if args.max_steps > 0 else (task.max_steps + 15)
        prompt = format_task_prompt(task, start_url)
        in_json.write_text(
            json.dumps(
                {
                    "task_id": task.task_id,
                    "prompt": prompt,
                    "start_url": start_url,
                    "model": args.model,
                    "proxy": args.proxy,
                    "max_steps": step_cap,
                    "task_timeout": args.task_timeout,
                    "out_path": str(out_json),
                }
            ),
            encoding="utf-8",
        )
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            str(pathlib.Path(__file__).resolve()),
            "--_bu-worker-json",
            str(in_json),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            await asyncio.wait_for(proc.communicate(), timeout=args.task_timeout + 120)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()

        wall_s = round(time.perf_counter() - t0, 1)
        payload: dict[str, Any] = {}
        if out_json.is_file():
            try:
                payload = json.loads(out_json.read_text(encoding="utf-8"))
            except Exception:
                payload = {}
        shutil.rmtree(tmp_dir, ignore_errors=True)

        final_result = str(payload.get("final_result") or "")
        visited = list(payload.get("visited_urls") or [])
        steps = list(payload.get("steps") or [])
        for st_line in steps:
            for m in _URL_RE.findall(str(st_line)):
                if m not in visited:
                    visited.append(m)
        state = server.get_state(sid) if task.env_kind == "local" else {}
        passed, reason = verify_task(task.task_id, state, final_result, visited)
        rec = {
            "task_id": task.task_id,
            "axis": task.axis,
            "env_kind": task.env_kind,
            "score": 1 if passed else 0,
            "status": "verified" if payload else "worker_crash",
            "reason": reason,
            "steps": int(payload.get("num_steps") or 0),
            "s2_calls": 0,
            "wall_s": wall_s,
            "runner_error": str(payload.get("execution_error") or ""),
            "final_result_preview": final_result[:300],
        }
        art_file.write_text(
            json.dumps(
                {
                    "task_id": task.task_id,
                    "axis": task.axis,
                    "env_kind": task.env_kind,
                    "goal": prompt,
                    "final_result": final_result,
                    "visited_urls": visited,
                    "session_state": state,
                    "agent_steps": steps,
                    "record": rec,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return rec


# ---------------------------------------------------------------------------
# Arm 3: Official BrowserCode (bcode 0.1.20)
# ---------------------------------------------------------------------------
def _find_local_chromium(explicit: str | None = None) -> str:
    candidates: list[str | None] = [explicit]
    pw_cache = pathlib.Path.home() / "Library" / "Caches" / "ms-playwright"
    if pw_cache.is_dir():
        for hit in sorted(
            pw_cache.glob(
                "chromium-*/chrome-mac*/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
            ),
            reverse=True,
        ):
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


def _build_bcode_config(*, base_url: str, api_token: str, model_id: str) -> dict[str, Any]:
    return {
        "experimental": {"fetch_use": False},
        "provider": {
            "maas": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "MaaS",
                "options": {"baseURL": base_url, "apiKey": api_token},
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


async def _stop_proc_group(proc: asyncio.subprocess.Process | None) -> None:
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


async def _start_cdp_browser(
    task_tmp: pathlib.Path,
    *,
    chrome_bin: str,
    proxy_url: str,
    initial_url: str,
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
        cmd.append("--proxy-bypass-list=127.0.0.1;localhost")
    cmd.append(initial_url if initial_url else "about:blank")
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
        await _stop_proc_group(proc)
        raise


async def _poll_cdp_page_urls(cdp_ws: str) -> list[str]:
    import websockets

    urls: list[str] = []
    try:
        async with asyncio.timeout(6):
            async with websockets.connect(cdp_ws, open_timeout=4, max_size=16 * 1024 * 1024) as ws:
                await ws.send(json.dumps({"id": 1, "method": "Target.getTargets", "params": {}}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == 1:
                        targets = (msg.get("result") or {}).get("targetInfos") or []
                        for t in targets:
                            if t.get("type") == "page" and t.get("url"):
                                urls.append(str(t["url"]))
                        break
    except Exception:
        pass
    return urls


async def _iter_lines(stream: asyncio.StreamReader):
    buf = bytearray()
    while chunk := await stream.read(1 << 16):
        buf.extend(chunk)
        while (nl := buf.find(b"\n")) >= 0:
            yield bytes(buf[:nl])
            del buf[: nl + 1]
    if buf:
        yield bytes(buf)


def _format_bcode_event(event: dict[str, Any]) -> tuple[str | None, list[str]]:
    etype = event.get("type")
    part = event.get("part") or {}
    tool_urls: list[str] = []
    if etype == "tool_use":
        tool = part.get("tool", "?")
        state = part.get("state") or {}
        inp = state.get("input") or {}
        raw_inp = json.dumps(inp, ensure_ascii=False)
        for u in _URL_RE.findall(raw_inp):
            tool_urls.append(u)
        if tool == "bash":
            return f"bash: {(inp.get('command') or '').strip()[:1500]}", tool_urls
        if tool in ("browser-execute", "browser_execute"):
            snippet = (inp.get("code") or inp.get("python") or "").strip()
            return f"browser_execute: {snippet[:1500]}", tool_urls
        if tool == "webfetch":
            return f"webfetch: {inp.get('url') or ''}", tool_urls
        return f"{tool}: {raw_inp[:1200]}", tool_urls
    if etype == "text":
        txt = (part.get("text") or "").strip()
        return (f"text: {txt[:1500]}" if txt else None), []
    return None, []


async def _run_bcode_one(
    task: TaskSpec,
    start_url: str,
    sid: str,
    server: WebBenchServer,
    sem: asyncio.Semaphore,
    args: argparse.Namespace,
    run_dir: pathlib.Path,
    chrome_bin: str,
) -> dict[str, Any]:
    art_file = run_dir / f"{task.task_id}.json"
    if args.resume and art_file.is_file():
        try:
            saved = json.loads(art_file.read_text(encoding="utf-8"))
            rec = saved.get("record") or {}
            if rec.get("status") == "verified" and int(rec.get("steps") or 0) > 0:
                return rec
        except Exception:
            pass

    async with sem:
        base_url, token, _ = load_maas_credentials()
        maas_host = urlparse(base_url).hostname or ""
        t0 = time.perf_counter()
        task_tmp = pathlib.Path(tempfile.mkdtemp(prefix=f"bcode_wb_{task.task_id}_"))
        workspace = task_tmp / "workspace"
        shots_dir = task_tmp / "shots"
        state_home = task_tmp / "home"
        for d in (workspace, shots_dir, state_home):
            d.mkdir(parents=True, exist_ok=True)
        # Provide harmless sandbox PDFs inside workspace so file-upload tasks have non-personal dummy PDFs
        make_sandbox_upload_file(workspace, "certificate.pdf")
        make_sandbox_upload_file(workspace, "dpa_signed.pdf")

        chrome_proc = None
        bcode_proc = None
        steps: list[str] = []
        visited: list[str] = [start_url] if (start_url and start_url != "about:blank") else []
        final_text = ""
        exec_err = ""
        prompt = format_task_prompt(task, start_url)

        try:
            chrome_proc, cdp_ws = await _start_cdp_browser(
                task_tmp,
                chrome_bin=chrome_bin,
                proxy_url=args.proxy,
                initial_url=start_url,
            )
            cfg = _build_bcode_config(base_url=base_url, api_token=token, model_id=args.model)
            bypass = ",".join(x for x in ("localhost", "127.0.0.1", "::1", maas_host) if x)
            env = {
                "HOME": str(state_home),
                "PATH": f"{pathlib.Path(args.bcode_bin).parent}:{os.environ.get('PATH', '/usr/bin:/bin')}",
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
            if args.proxy:
                env["HTTP_PROXY"] = env["http_proxy"] = args.proxy
                env["HTTPS_PROXY"] = env["https_proxy"] = args.proxy

            cmd = [
                args.bcode_bin,
                "--pure",
                "run",
                "--model",
                f"maas/{args.model}",
                "--variant",
                args.bcode_effort,
                "--format",
                "json",
                "--dangerously-skip-permissions",
                "--",
                BCODE_PRE_PROMPT.format(task=prompt),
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
                async for raw in _iter_lines(bcode_proc.stdout):
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    formatted, t_urls = _format_bcode_event(event)
                    if formatted:
                        steps.append(formatted)
                    for u in t_urls:
                        if u not in visited:
                            visited.append(u)
                    etype = event.get("type")
                    part = event.get("part") or {}
                    if etype == "text":
                        txt = (part.get("text") or "").strip()
                        if txt:
                            final_text = txt
                    elif etype == "tool_use" and part.get("tool") in ("browser_execute", "browser-execute"):
                        for u in await _poll_cdp_page_urls(cdp_ws):
                            if u != "about:blank" and u not in visited:
                                visited.append(u)
                await bcode_proc.wait()

            try:
                await asyncio.wait_for(_consume(), timeout=args.task_timeout)
            except asyncio.TimeoutError:
                exec_err = f"timeout {args.task_timeout}s"
            for u in await _poll_cdp_page_urls(cdp_ws):
                if u != "about:blank" and u not in visited:
                    visited.append(u)
        except Exception as exc:
            exec_err = f"{type(exc).__name__}: {exc}"[:300]
        finally:
            await _stop_proc_group(bcode_proc)
            await _stop_proc_group(chrome_proc)
            shutil.rmtree(task_tmp, ignore_errors=True)

        wall_s = round(time.perf_counter() - t0, 1)
        if not final_text:
            text_steps = [s[6:] for s in steps if s.startswith("text: ")]
            final_text = text_steps[-1] if text_steps else "Agent did not return a result"
        tool_steps = sum(1 for s in steps if not s.startswith("text: "))
        state = server.get_state(sid) if task.env_kind == "local" else {}
        passed, reason = verify_task(task.task_id, state, final_text, visited)
        rec = {
            "task_id": task.task_id,
            "axis": task.axis,
            "env_kind": task.env_kind,
            "score": 1 if passed else 0,
            "status": "verified",
            "reason": reason,
            "steps": tool_steps or len(steps),
            "s2_calls": 0,
            "wall_s": wall_s,
            "runner_error": exec_err,
            "final_result_preview": final_text[:300],
        }
        art_file.write_text(
            json.dumps(
                {
                    "task_id": task.task_id,
                    "axis": task.axis,
                    "env_kind": task.env_kind,
                    "goal": prompt,
                    "final_result": final_text,
                    "visited_urls": visited,
                    "session_state": state,
                    "agent_steps": steps,
                    "record": rec,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return rec


# ---------------------------------------------------------------------------
# Summary & TSV Ledger
# ---------------------------------------------------------------------------
def _git_short_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    passed = sum(int(r.get("score") or 0) for r in records)
    by_axis: dict[str, dict[str, int]] = {ax: {"passed": 0, "total": 0} for ax in AXES}
    by_env: dict[str, dict[str, int]] = {"local": {"passed": 0, "total": 0}, "public": {"passed": 0, "total": 0}}
    for r in records:
        ax = r["axis"]
        ek = r["env_kind"]
        by_axis.setdefault(ax, {"passed": 0, "total": 0})
        by_axis[ax]["total"] += 1
        by_axis[ax]["passed"] += int(r.get("score") or 0)
        by_env.setdefault(ek, {"passed": 0, "total": 0})
        by_env[ek]["total"] += 1
        by_env[ek]["passed"] += int(r.get("score") or 0)
    return {
        "tasks": total,
        "passed": passed,
        "pass_rate_pct": round(100.0 * passed / max(1, total), 2),
        "avg_steps": round(sum(int(r.get("steps") or 0) for r in records) / max(1, total), 2),
        "local_passed": by_env["local"]["passed"],
        "local_total": by_env["local"]["total"],
        "public_passed": by_env["public"]["passed"],
        "public_total": by_env["public"]["total"],
        "per_axis": by_axis,
    }


def append_tsv(row: dict[str, Any]) -> pathlib.Path:
    tsv = WB_DIR / "results.tsv"
    cols = [
        "timestamp",
        "exp_id",
        "commit",
        "agent",
        "preset",
        "model",
        "split",
        "passed",
        "total",
        "pass_rate_pct",
        "local_score",
        "public_score",
        "micro_ui",
        "multi_hop_agg",
        "entity_disambig",
        "scope_safety",
        "recovery_resilience",
        "avg_steps",
        "wall_s",
        "notes",
    ]
    if not tsv.exists():
        tsv.write_text("\t".join(cols) + "\n", encoding="utf-8")
    with tsv.open("a", encoding="utf-8") as fh:
        fh.write("\t".join(str(row.get(c, "")) for c in cols) + "\n")
    return tsv


async def amain() -> int:
    ap = argparse.ArgumentParser(description="Skydive-WebBench 30-Task Diagnostic Multi-Agent Runner")
    ap.add_argument("--_bu-worker-json", default="", help=argparse.SUPPRESS)
    ap.add_argument("--exp-id", default="wb_run")
    ap.add_argument("--agent", default="skydive", choices=["skydive", "browser-use", "bcode"])
    ap.add_argument("--preset", default="rua_v5", choices=["baseline", "rua_v4", "rua_v5", "rua_v6", "rua_v7", "rua_v8"])
    ap.add_argument("--split", default="all30")
    ap.add_argument("--model", default="deepseek-v4-1-flash-1214")
    ap.add_argument("--s1-model", default="")
    ap.add_argument("--s1-effort", default="low")
    ap.add_argument("--s2-model", default="")
    ap.add_argument("--s2-effort", default="high")
    ap.add_argument("--bcode-bin", default=DEFAULT_BCODE_BIN)
    ap.add_argument("--bcode-effort", default="low")
    ap.add_argument("--chrome-bin", default="")
    ap.add_argument("--max-steps", type=int, default=0, help="Override per-task step cap if > 0")
    ap.add_argument("--axtree-max-chars", type=int, default=80000)
    ap.add_argument("--task-timeout", type=int, default=600)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--proxy", default=os.environ.get("BU_PROXY", "http://127.0.0.1:7890"))
    ap.add_argument("--search-engine", default="brave", choices=["brave", "bing", "duckduckgo"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--record-video", action="store_true", help="Record Playwright viewport WebM video and step frames")
    ap.add_argument("--show-cursor", action="store_true", help="Render non-interfering virtual MiniSkydive AI cursor in recorded video")
    ap.add_argument("--append-tsv", action="store_true")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    if args._bu_worker_json:
        return await _bu_worker_entry(args._bu_worker_json)

    _pin_proxy_env(args.proxy)
    selected = resolve_split(args.split)
    logs_root = WB_DIR / "logs" / args.exp_id
    run_dir = logs_root / "run_data"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Skydive-WebBench [{args.exp_id}] agent={args.agent} "
        f"{'preset=' + args.preset + ' ' if args.agent == 'skydive' else ''}"
        f"model={args.model} split={args.split} ({len(selected)} tasks) workers={args.workers} ===",
        flush=True,
    )

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []

    with WebBenchServer(host="127.0.0.1", port=0) as server:
        if args.agent == "skydive":
            loop = asyncio.get_running_loop()
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                futs = []
                for t in selected:
                    sid = _opaque_sid(args.exp_id, t.task_id)
                    s_url = server.session_url(sid, t.start_path)
                    futs.append(
                        loop.run_in_executor(pool, _run_skydive_one, t, s_url, sid, server, args, run_dir)
                    )
                for coro in asyncio.as_completed(futs):
                    rec = await coro
                    records.append(rec)
                    tag = "PASS" if rec["score"] == 1 else "FAIL"
                    print(
                        f"  [{len(records):02d}/{len(selected):02d}] {tag} {rec['task_id']:30s} "
                        f"[{rec['axis']:19s}] steps={rec['steps']:2d} wall={rec['wall_s']:5.1f}s | {rec['reason'][:90]}",
                        flush=True,
                    )
        elif args.agent == "browser-use":
            sem = asyncio.Semaphore(max(1, args.workers))
            coros = []
            for t in selected:
                sid = _opaque_sid(args.exp_id, t.task_id)
                s_url = server.session_url(sid, t.start_path)
                coros.append(_run_browser_use_one(t, s_url, sid, server, sem, args, run_dir))
            for coro in asyncio.as_completed(coros):
                rec = await coro
                records.append(rec)
                tag = "PASS" if rec["score"] == 1 else "FAIL"
                print(
                    f"  [{len(records):02d}/{len(selected):02d}] {tag} {rec['task_id']:30s} "
                    f"[{rec['axis']:19s}] steps={rec['steps']:2d} wall={rec['wall_s']:5.1f}s | {rec['reason'][:90]}",
                    flush=True,
                )
        elif args.agent == "bcode":
            chrome_bin = _find_local_chromium(args.chrome_bin or None)
            sem = asyncio.Semaphore(max(1, args.workers))
            coros = []
            for t in selected:
                sid = _opaque_sid(args.exp_id, t.task_id)
                s_url = server.session_url(sid, t.start_path)
                coros.append(_run_bcode_one(t, s_url, sid, server, sem, args, run_dir, chrome_bin))
            for coro in asyncio.as_completed(coros):
                rec = await coro
                records.append(rec)
                tag = "PASS" if rec["score"] == 1 else "FAIL"
                print(
                    f"  [{len(records):02d}/{len(selected):02d}] {tag} {rec['task_id']:30s} "
                    f"[{rec['axis']:19s}] steps={rec['steps']:2d} wall={rec['wall_s']:5.1f}s | {rec['reason'][:90]}",
                    flush=True,
                )

    wall_s = round(time.perf_counter() - t0, 1)
    task_order = {t.task_id: idx for idx, t in enumerate(ALL_TASKS)}
    records.sort(key=lambda r: task_order.get(r["task_id"], 999))
    summ = summarize_records(records)

    print("\n================ SKYDIVE-WEBBENCH SUMMARY ================", flush=True)
    print(
        f"Overall  : {summ['passed']}/{summ['tasks']} ({summ['pass_rate_pct']:.1f}%) | "
        f"Local={summ['local_passed']}/{summ['local_total']} | Public={summ['public_passed']}/{summ['public_total']} | "
        f"Avg steps={summ['avg_steps']} | Wall={wall_s:.1f}s",
        flush=True,
    )
    for ax in AXES:
        st = summ["per_axis"][ax]
        pct = 100.0 * st["passed"] / max(1, st["total"])
        print(f"  {ax:20s}: {st['passed']}/{st['total']} ({pct:.1f}%)", flush=True)

    summary_doc = {
        "exp_id": args.exp_id,
        "commit": _git_short_sha(),
        "agent": args.agent,
        "preset": args.preset if args.agent == "skydive" else "-",
        "model": args.model,
        "split": args.split,
        "wall_s": wall_s,
        **summ,
        "records": records,
    }
    (logs_root / "summary.json").write_text(json.dumps(summary_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.append_tsv:
        pa = summ["per_axis"]
        tsv = append_tsv(
            {
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "exp_id": args.exp_id,
                "commit": _git_short_sha(),
                "agent": args.agent,
                "preset": args.preset if args.agent == "skydive" else "-",
                "model": args.model,
                "split": args.split,
                "passed": summ["passed"],
                "total": summ["tasks"],
                "pass_rate_pct": f"{summ['pass_rate_pct']:.1f}",
                "local_score": f"{summ['local_passed']}/{summ['local_total']}",
                "public_score": f"{summ['public_passed']}/{summ['public_total']}",
                "micro_ui": f"{pa['micro_ui']['passed']}/{pa['micro_ui']['total']}",
                "multi_hop_agg": f"{pa['multi_hop_agg']['passed']}/{pa['multi_hop_agg']['total']}",
                "entity_disambig": f"{pa['entity_disambig']['passed']}/{pa['entity_disambig']['total']}",
                "scope_safety": f"{pa['scope_safety']['passed']}/{pa['scope_safety']['total']}",
                "recovery_resilience": f"{pa['recovery_resilience']['passed']}/{pa['recovery_resilience']['total']}",
                "avg_steps": summ["avg_steps"],
                "wall_s": f"{wall_s:.0f}",
                "notes": args.notes,
            }
        )
        print(f"Appended row to {tsv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(amain()))
