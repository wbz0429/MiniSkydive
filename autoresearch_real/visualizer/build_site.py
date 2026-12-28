#!/usr/bin/env python3
"""Build the static MiniSkydive × REAL Bench Web Evaluation Visualizer.

Aggregates:
- AutoResearch iteration history (`autoresearch_real/results.tsv`)
- Full benchmark summary & per-step dual-brain traces (`autoresearch_real/logs/<exp_id>/`)
- Post-hoc task metadata & programmatic evaluation standard summary (ONLY read post-hoc
  after evaluation completes, strictly for human inspection in the web dashboard)
- Playwright `.webm` / per-step screen recordings transcoded via `ffmpeg` into H.264 `.mp4`

Outputs a self-contained static site into `autoresearch_real/visualizer/site/` ready for
local serving (`serve.py`) or static Web deployment (GitHub Pages / Vercel / Cloudflare Pages).
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import shutil
import subprocess
from collections import defaultdict
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
REAL_DIR = REPO_ROOT / "autoresearch_real"
VIS_DIR = REAL_DIR / "visualizer"

DEV20_SET = {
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
}

SITE_LABELS = {
    "omnizon": "Omnizon (Amazon)",
    "dashdish": "DashDish (DoorDash)",
    "gocalendar": "GoCalendar (Google Cal)",
    "gomail": "GoMail (Gmail)",
    "marrisuite": "MarriSuite (Marriott)",
    "networkin": "NetworkIn (LinkedIn)",
    "opendining": "OpenDining (OpenTable)",
    "staynb": "StaynB (Airbnb)",
    "topwork": "TopWork (Upwork)",
    "udriver": "UDriver (Uber)",
    "fly-unified": "FlyUnified (United)",
    "zilloft": "Zilloft (Zillow)",
}

# Exact live verified REAL Bench v2 leaderboard pulled from https://www.realevals.xyz/api/getVerifiedModelData
# Computed apples-to-apples on the exact same 111 live v2 tasks (excluding upstream HTTP 404 v2.zilloft).
PUBLISHED_LEADERBOARD = [
    {"name": "meta-llama/llama-4-maverick (realevals v2)", "score": 14.4, "kind": "ref"},
    {"name": "openai/gpt-5-nano (realevals v2)", "score": 18.0, "kind": "ref"},
    {"name": "deepseek/deepseek-v3.2-exp (realevals v2)", "score": 24.3, "kind": "ref"},
    {"name": "x-ai/grok-4-fast (realevals v2)", "score": 37.8, "kind": "ref"},
    {"name": "openai/gpt-5 (realevals v2)", "score": 46.8, "kind": "ref"},
    {"name": "anthropic/claude-sonnet-4 (realevals v2)", "score": 48.6, "kind": "ref"},
    {"name": "google/gemini-2.5-pro (realevals v2)", "score": 50.5, "kind": "ref"},
    {"name": "anthropic/claude-sonnet-4.5 (realevals v2)", "score": 56.8, "kind": "ref"},
    {"name": "google/gemini-2.5-flash (realevals v2)", "score": 58.6, "kind": "ref"},
    {"name": "amazon/nova-act-v1.0 (realevals v2 #2)", "score": 73.9, "kind": "ref"},
    {"name": "anthropic-computer_use (realevals v2 #1)", "score": 75.7, "kind": "ref"},
]


def _find_webclones_root() -> pathlib.Path | None:
    candidates = [
        REPO_ROOT / ".venv-real" / "lib",
        REPO_ROOT / ".venv" / "lib",
    ]
    for lib_dir in candidates:
        if not lib_dir.exists():
            continue
        for hit in lib_dir.glob("python*/site-packages/agisdk/REAL/browsergym/webclones"):
            if hit.is_dir():
                return hit
    return None


def _extract_posthoc_eval_standard(webclones_root: pathlib.Path | None, canonical_task: str) -> dict[str, Any]:
    """Read post-hoc task metadata & human-readable verification criteria for dashboard display."""
    ver, bare = canonical_task.split(".", 1) if "." in canonical_task else ("v2", canonical_task)
    meta: dict[str, Any] = {
        "difficulty": "unknown",
        "challenge_type": "action",
        "website_url": "",
        "eval_type": "programmatic",
        "eval_summary": "Programmatic backend Redux / application state-diff verification.",
        "eval_checks": [],
    }
    if not webclones_root:
        return meta

    task_json = webclones_root / ver / "tasks" / f"{bare}.json"
    if not task_json.is_file():
        return meta

    try:
        tdata = json.loads(task_json.read_text(encoding="utf-8"))
    except Exception:
        return meta

    meta["difficulty"] = str(tdata.get("difficulty") or "standard")
    meta["challenge_type"] = str(tdata.get("challengeType") or "action")
    ws = tdata.get("website") or {}
    meta["website_url"] = ws.get("url", "") if isinstance(ws, dict) else str(ws)

    evals = tdata.get("evals") or []
    checks: list[str] = []
    for ev in evals:
        if "script" in ev:
            meta["eval_type"] = "python_state_diff_script"
            script_name = ev["script"]
            script_path = webclones_root / ver / "eval_scripts" / script_name
            doc = ""
            if script_path.is_file():
                src = script_path.read_text(encoding="utf-8", errors="ignore")
                # Extract module docstring or top comment lines describing the rubric cleanly
                doc_m = re.search(r'^\s*(?:"""|\'\'\')(.*?)(?:"""|\'\'\')', src, re.DOTALL)
                if doc_m:
                    doc = " ".join(doc_m.group(1).strip().split())
                else:
                    # Extract descriptive `#` comments or FAILURE print reasons as rubric checks
                    comments = [
                        ln.strip().lstrip("#").strip()
                        for ln in src.splitlines()[:25]
                        if ln.strip().startswith("#") and not ln.strip().startswith("#!")
                    ]
                    doc = " ".join(c for c in comments if len(c) > 4)[:300]
                # Also extract check descriptions from assertion/print comments
                fail_hints = re.findall(r'print\(\s*["\']([^"\']*?(?:FAIL|Missing|Expected|Must|No |Invalid)[^"\']*)["\']', src, re.IGNORECASE)
                for h in fail_hints[:5]:
                    cleaned = h.strip()
                    if cleaned and cleaned not in checks:
                        checks.append(cleaned)
            checks.insert(0, f"Deterministic Script: `{script_name}`" + (f" — {doc}" if doc else ""))
        elif ev.get("type") == "jmespath":
            meta["eval_type"] = "jmespath_state_diff"
            q = str(ev.get("query") or "")
            exp = ev.get("expected_value")
            desc = str(ev.get("description") or f"State check `{q}` == `{exp}`")
            checks.append(desc)
        elif ev.get("type") == "llm_boolean":
            meta["eval_type"] = "rubric_check"
            checks.append(str(ev.get("rubric") or ev.get("description") or "Answer rubric check"))

    if checks:
        meta["eval_summary"] = checks[0]
        meta["eval_checks"] = checks[:6]
    return meta


def _load_results_tsv() -> list[dict[str, Any]]:
    tsv_path = REAL_DIR / "results.tsv"
    if not tsv_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with tsv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for r in reader:
            try:
                rows.append(
                    {
                        "timestamp": r.get("timestamp", ""),
                        "exp_id": r.get("exp_id", ""),
                        "commit": r.get("commit", ""),
                        "split": r.get("split", ""),
                        "passed": int(r.get("passed", 0)),
                        "total": int(r.get("total", 0)),
                        "pass_rate_pct": float(r.get("pass_rate_pct", 0.0)),
                        "avg_steps": float(r.get("avg_steps", 0.0)),
                        "wall_s": float(r.get("wall_s", 0.0)),
                        "s1_model": r.get("s1_model", ""),
                        "s2_model": r.get("s2_model", ""),
                        "status": r.get("status", ""),
                        "notes": r.get("notes", ""),
                    }
                )
            except Exception:
                continue
    return rows


def _find_task_result_dir(results_dirs: list[pathlib.Path], canonical_task: str) -> pathlib.Path | None:
    """Locate the latest experiment result directory matching `canonical_task`."""
    needle = f"_on_{canonical_task}_"
    for rdir in results_dirs:
        if not rdir.is_dir():
            continue
        matches = sorted(
            [p for p in rdir.iterdir() if p.is_dir() and needle in p.name],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if matches:
            return matches[0]
    return None


def _transcode_video_if_available(
    task_res_dir: pathlib.Path | None,
    frames_dir: pathlib.Path | None,
    out_media_dir: pathlib.Path,
    safe_id: str,
) -> dict[str, Any]:
    """Find Playwright `.webm` or per-step JPEG frames and encode compact web `.mp4` + poster."""
    ffmpeg = shutil.which("ffmpeg")
    info: dict[str, Any] = {"video": "", "poster": "", "frames": []}

    # 1. Check for native Playwright .webm recordings inside task_res_dir (strictly prefer task_video/ over chat_video/)
    webm_candidates: list[pathlib.Path] = []
    if task_res_dir and task_res_dir.is_dir():
        task_vids = sorted(
            (task_res_dir / "task_video").glob("*.webm") if (task_res_dir / "task_video").is_dir() else [],
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        webm_candidates = task_vids or sorted(
            [p for p in task_res_dir.rglob("*.webm") if "chat_video" not in str(p)],
            key=lambda p: p.stat().st_size,
            reverse=True,
        )

    mp4_out = out_media_dir / f"{safe_id}.mp4"
    poster_out = out_media_dir / f"{safe_id}.jpg"

    if webm_candidates and ffmpeg:
        src_webm = webm_candidates[0]
        if not mp4_out.exists() or mp4_out.stat().st_size < 1000:
            cmd = [
                ffmpeg,
                "-y",
                "-i",
                str(src_webm),
                "-vf",
                "scale=960:-2",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "30",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(mp4_out),
            ]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if res.returncode == 0 and mp4_out.is_file():
                info["video"] = f"media/{safe_id}.mp4"
        elif mp4_out.is_file():
            info["video"] = f"media/{safe_id}.mp4"

        if info["video"] and not poster_out.exists():
            subprocess.run(
                [ffmpeg, "-y", "-sseof", "-1", "-i", str(mp4_out), "-frames:v", "1", "-q:v", "6", str(poster_out)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if poster_out.is_file():
                info["poster"] = f"media/{safe_id}.jpg"

    # 2. Check for saved per-step replay frames (`frames/<bare_id>/step_*.jpg`)
    if frames_dir and frames_dir.is_dir():
        step_imgs = sorted(frames_dir.glob("step_*.jpg"))
        if step_imgs:
            frame_out_dir = out_media_dir / "frames" / safe_id
            frame_out_dir.mkdir(parents=True, exist_ok=True)
            rel_frames: list[str] = []
            for img_p in step_imgs:
                dst = frame_out_dir / img_p.name
                if not dst.exists():
                    shutil.copy2(img_p, dst)
                rel_frames.append(f"media/frames/{safe_id}/{img_p.name}")
            info["frames"] = rel_frames
            if not info["poster"] and rel_frames:
                info["poster"] = rel_frames[-1]

            # If no Playwright webm video existed, stitch step frames into a crisp 1fps MP4!
            if not info["video"] and ffmpeg and len(step_imgs) >= 1:
                concat_list = out_media_dir / f"{safe_id}_concat.txt"
                lines = []
                for img_p in step_imgs:
                    lines.append(f"file '{img_p.resolve()}'")
                    lines.append("duration 1.2")
                lines.append(f"file '{step_imgs[-1].resolve()}'")
                concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
                cmd = [
                    ffmpeg,
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list),
                    "-vf",
                    "scale=960:-2,fps=10",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "26",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(mp4_out),
                ]
                res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                concat_list.unlink(missing_ok=True)
                if res.returncode == 0 and mp4_out.is_file():
                    info["video"] = f"media/{safe_id}.mp4"

    return info


def build_visualizer(
    *,
    primary_exp_id: str,
    video_exp_ids: list[str],
    extra_exp_ids: list[str],
    out_dir: pathlib.Path,
) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    summary_path = REAL_DIR / "logs" / primary_exp_id / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Primary experiment summary not found: {summary_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    webclones_root = _find_webclones_root()
    tsv_rows = _load_results_tsv()

    # Collect video-source dirs (video_exp_ids checked first, then primary_exp_id)
    search_exp_ids = list(dict.fromkeys([primary_exp_id] + video_exp_ids))
    results_dirs = [REAL_DIR / "results" / eid for eid in search_exp_ids]
    traces_dirs = [REAL_DIR / "logs" / eid / "traces" for eid in search_exp_ids]
    frames_roots = [REAL_DIR / "logs" / eid / "frames" for eid in search_exp_ids]

    tasks_out: list[dict[str, Any]] = []
    video_count = 0
    for rec in summary.get("records", []):
        tname = rec["task_name"]
        bare = tname.split(".", 1)[1] if "." in tname else tname
        site = rec.get("site") or bare.rsplit("-", 1)[0]
        safe_id = tname.replace(".", "_")

        # Load trace (prefer primary exp trace; if video_exp has recording, use matching trace if primary lacks video)
        trace_data: dict[str, Any] = {}
        primary_trace = REAL_DIR / "logs" / primary_exp_id / "traces" / f"{bare}.json"
        if primary_trace.is_file():
            try:
                trace_data = json.loads(primary_trace.read_text(encoding="utf-8"))
            except Exception:
                trace_data = {}

        # Load summary_info.json for final agent response
        agent_response = ""
        task_res_dir = _find_task_result_dir(results_dirs, tname)
        if task_res_dir and (task_res_dir / "summary_info.json").is_file():
            try:
                si = json.loads((task_res_dir / "summary_info.json").read_text(encoding="utf-8"))
                agent_response = str(si.get("agent_response") or "")
            except Exception:
                pass

        # Locate video/frames (check video_exp_ids first if they exist for this task, then primary)
        vid_res_dir = _find_task_result_dir([REAL_DIR / "results" / eid for eid in video_exp_ids] + [REAL_DIR / "results" / primary_exp_id], tname)
        task_frames_dir = None
        for fr in [REAL_DIR / "logs" / eid / "frames" for eid in video_exp_ids] + [REAL_DIR / "logs" / primary_exp_id / "frames"]:
            cand = fr / bare
            if cand.is_dir() and any(cand.glob("step_*.jpg")):
                task_frames_dir = cand
                break

        media_info = _transcode_video_if_available(vid_res_dir, task_frames_dir, media_dir, safe_id)
        if media_info["video"]:
            video_count += 1
            # If video came from a showcase video_exp, use its synchronized trace if different
            for veid in video_exp_ids:
                vtrace = REAL_DIR / "logs" / veid / "traces" / f"{bare}.json"
                if vid_res_dir and veid in str(vid_res_dir) and vtrace.is_file():
                    try:
                        vtd = json.loads(vtrace.read_text(encoding="utf-8"))
                        if vtd.get("steps"):
                            trace_data = vtd
                    except Exception:
                        pass
                    break

        eval_std = _extract_posthoc_eval_standard(webclones_root, tname)
        steps_clean = []
        for st in trace_data.get("steps", []):
            steps_clean.append(
                {
                    "step": st.get("step", 0),
                    "brain": st.get("brain", "S1"),
                    "action": st.get("action", ""),
                    "next_goal": st.get("next_goal", ""),
                    "thought": st.get("thought", ""),
                    "memory": st.get("memory", ""),
                    "url": st.get("url", ""),
                    "s2_verdict": st.get("s2_verdict", ""),
                    "error": st.get("last_action_error", ""),
                    "elapsed_ms": st.get("elapsed_ms", 0),
                    "axtree_chars": st.get("axtree_chars", 0),
                }
            )

        tasks_out.append(
            {
                "task_name": tname,
                "bare_id": bare,
                "site": site,
                "site_label": SITE_LABELS.get(site, site),
                "split_tag": "Dev-20" if tname in DEV20_SET else "HeldOut-91",
                "success": bool(rec.get("success", False)),
                "cum_reward": float(rec.get("cum_reward", 0.0)),
                "n_steps": int(rec.get("n_steps", 0)),
                "wall_time": float(rec.get("wall_time", rec.get("elapsed_time", 0.0))),
                "prompt_tokens": int(rec.get("prompt_tokens", 0)),
                "completion_tokens": int(rec.get("completion_tokens", 0)),
                "s2_calls": int(rec.get("s2_calls", 0)),
                "goal": trace_data.get("goal") or rec.get("goal") or "",
                "agent_response": agent_response,
                "final_memory": trace_data.get("final_memory", ""),
                "err_msg": rec.get("err_msg", ""),
                "eval_standard": eval_std,
                "media": media_info,
                "steps": steps_clean,
            }
        )

    # Extra benchmark suites (e.g., v1det47 cross-benchmark OOD proof) — include their summary AND interactive task replays!
    extra_suites: list[dict[str, Any]] = []
    for eid in extra_exp_ids:
        ep = REAL_DIR / "logs" / eid / "summary.json"
        if not ep.is_file():
            continue
        es = json.loads(ep.read_text(encoding="utf-8"))
        extra_suites.append(
            {
                "exp_id": eid,
                "split": es.get("split", ""),
                "passed": es.get("passed", 0),
                "total": es.get("total", 0),
                "pass_rate_pct": es.get("pass_rate_pct", 0.0),
                "avg_steps": es.get("avg_steps", 0.0),
                "wall_s": es.get("wall_s", 0.0),
                "per_site": es.get("per_site", {}),
            }
        )
        # Also ingest each OOD task into tasks_out so its prompt, eval standard & video are browsable in the Replay Studio!
        for rec in es.get("records", []):
            tname = rec["task_name"]
            bare = tname.split(".", 1)[1] if "." in tname else tname
            site = rec.get("site") or bare.rsplit("-", 1)[0]
            safe_id = tname.replace(".", "_")
            td_path = REAL_DIR / "logs" / eid / "traces" / f"{bare}.json"
            td = json.loads(td_path.read_text(encoding="utf-8")) if td_path.is_file() else {}
            ex_res_dir = _find_task_result_dir([REAL_DIR / "results" / eid], tname)
            agent_resp = ""
            if ex_res_dir and (ex_res_dir / "summary_info.json").is_file():
                try:
                    agent_resp = str(json.loads((ex_res_dir / "summary_info.json").read_text(encoding="utf-8")).get("agent_response") or "")
                except Exception:
                    pass
            m_info = _transcode_video_if_available(ex_res_dir, REAL_DIR / "logs" / eid / "frames" / bare, media_dir, safe_id)
            if m_info["video"]:
                video_count += 1
            eval_std = _extract_posthoc_eval_standard(webclones_root, tname)
            steps_clean = [
                {
                    "step": st.get("step", 0),
                    "brain": st.get("brain", "S1"),
                    "action": st.get("action", ""),
                    "next_goal": st.get("next_goal", ""),
                    "thought": st.get("thought", ""),
                    "memory": st.get("memory", ""),
                    "url": st.get("url", ""),
                    "s2_verdict": st.get("s2_verdict", ""),
                    "error": st.get("last_action_error", ""),
                    "elapsed_ms": st.get("elapsed_time", st.get("elapsed_ms", 0)),
                    "axtree_chars": st.get("axtree_chars", 0),
                }
                for st in td.get("steps", [])
            ]
            tasks_out.append(
                {
                    "task_name": tname,
                    "bare_id": bare,
                    "site": site,
                    "site_label": SITE_LABELS.get(site, site),
                    "split_tag": "OOD-v1",
                    "success": bool(rec.get("success", False)),
                    "cum_reward": float(rec.get("cum_reward", 0.0)),
                    "n_steps": int(rec.get("n_steps", 0)),
                    "wall_time": float(rec.get("wall_time", rec.get("elapsed_time", 0.0))),
                    "prompt_tokens": int(rec.get("prompt_tokens", 0)),
                    "completion_tokens": int(rec.get("completion_tokens", 0)),
                    "s2_calls": int(rec.get("s2_calls", 0)),
                    "goal": td.get("goal") or rec.get("goal") or "",
                    "agent_response": agent_resp,
                    "final_memory": td.get("final_memory", ""),
                    "err_msg": rec.get("err_msg", ""),
                    "eval_standard": eval_std,
                    "media": m_info,
                    "steps": steps_clean,
                }
            )

    # Split breakdown: primary suite Dev-20 vs Unseen HeldOut-91 (exclude OOD-v1 extra suite from v2 KPI denominators)
    primary_tasks = [t for t in tasks_out if t["split_tag"] != "OOD-v1"]
    dev_tasks = [t for t in primary_tasks if t["split_tag"] == "Dev-20"]
    ho_tasks = [t for t in primary_tasks if t["split_tag"] == "HeldOut-91"]
    dev_pass = sum(1 for t in dev_tasks if t["success"])
    ho_pass = sum(1 for t in ho_tasks if t["success"])

    per_site: dict[str, dict[str, Any]] = defaultdict(lambda: {"passed": 0, "total": 0, "label": ""})
    for t in primary_tasks:
        per_site[t["site"]]["total"] += 1
        per_site[t["site"]]["label"] = t["site_label"]
        if t["success"]:
            per_site[t["site"]]["passed"] += 1

    leaderboard = list(PUBLISHED_LEADERBOARD)
    # Include same-model DeepSeek v4.1 & frozen RUA v6 head-to-head arms if present
    exp101_s = REAL_DIR / "logs" / "exp101_full111_official_demo_ds41" / "summary.json"
    exp102_s = REAL_DIR / "logs" / "exp102_full111_rua_v5p_ds41" / "summary.json"
    exp201_s = REAL_DIR / "logs" / "exp201_full111_rua_v6_ds41" / "summary.json"
    exp202_s = REAL_DIR / "logs" / "exp202_full111_rua_v6_hetero_s2" / "summary.json"
    exp301_s = REAL_DIR / "logs" / "exp301_full111_rua_v7_ds41" / "summary.json"
    exp101_map: dict[str, bool] = {}
    exp102_map: dict[str, bool] = {}
    real_head2head: dict[str, Any] = {}
    if exp101_s.is_file():
        d101 = json.loads(exp101_s.read_text(encoding="utf-8"))
        exp101_map = {r["task_name"]: bool(r.get("success")) for r in d101.get("records", [])}
        leaderboard.append(
            {
                "name": "Official REAL DemoAgent + DeepSeek v4.1 (control)",
                "score": round(float(d101.get("pass_rate_pct", 0.0)), 1),
                "kind": "control",
            }
        )
        real_head2head["official_demo_ds41"] = {
            "passed": d101.get("passed", 0),
            "total": d101.get("total", 111),
            "pass_rate_pct": d101.get("pass_rate_pct", 0.0),
            "avg_steps": d101.get("avg_steps", 0.0),
            "wall_s": d101.get("wall_s", 0.0),
            "per_site": d101.get("per_site", {}),
        }
    for key_name, lb_label, spath, eid in [
        ("skydive_rua_v5p_ds41", "MiniSkydive RUA v5+ + DeepSeek v4.1 (exp102)", exp102_s, "exp102_full111_rua_v5p_ds41"),
        ("skydive_rua_v6_ds41", "MiniSkydive RUA v6 (Frozen) + DeepSeek v4.1 (exp201)", exp201_s, "exp201_full111_rua_v6_ds41"),
        ("skydive_rua_v7_ds41", "MiniSkydive RUA v7 (Frozen) + DeepSeek v4.1 (exp301)", exp301_s, "exp301_full111_rua_v7_ds41"),
        ("skydive_rua_v6_hetero_s2", "MiniSkydive RUA v6 (Frozen, Hetero S2 gpt-6.2-sol)", exp202_s, "exp202_full111_rua_v6_hetero_s2"),
    ]:
        if spath.is_file():
            dd = json.loads(spath.read_text(encoding="utf-8"))
            if eid == "exp102_full111_rua_v5p_ds41":
                exp102_map = {r["task_name"]: bool(r.get("success")) for r in dd.get("records", [])}
            if primary_exp_id != eid:
                leaderboard.append(
                    {
                        "name": lb_label,
                        "score": round(float(dd.get("pass_rate_pct", 0.0)), 1),
                        "kind": "ours",
                    }
                )
            real_head2head[key_name] = {
                "passed": dd.get("passed", 0),
                "total": dd.get("total", 111),
                "pass_rate_pct": dd.get("pass_rate_pct", 0.0),
                "avg_steps": dd.get("avg_steps", 0.0),
                "wall_s": dd.get("wall_s", 0.0),
                "per_site": dd.get("per_site", {}),
            }

    for t in tasks_out:
        tn = t["task_name"]
        if tn in exp101_map or tn in exp102_map:
            t["ds41_demo_pass"] = exp101_map.get(tn)
            t["ds41_ours_pass"] = exp102_map.get(tn)

    leaderboard.append(
        {
            "name": f"MiniSkydive RUA Browser-CUA ({summary['exp_id']})",
            "score": round(float(summary.get("pass_rate_pct", 0.0)), 1),
            "kind": "ours",
        }
    )
    leaderboard.sort(key=lambda x: x["score"])

    # Ingest aggregate BU Bench V1 multi-agent comparison (strictly aggregate metrics; ZERO decrypted task texts!)
    bu_dir = REPO_ROOT / "autoresearch_bu"
    bu_comp_file = bu_dir / "comparison_summary.json"
    bu_multiagent: dict[str, Any] = {
        "arms": {},
        "official_100_reference": [
            {"name": "BrowserCode + Claude Opus 4.7/4.8 (Cloud)", "score": 89.5, "paradigm": "Code-Act"},
            {"name": "Browser-Use Cloud v4 + Opus 4.8 (Cloud)", "score": 85.0, "paradigm": "Cloud CUA"},
            {"name": "Browser-Use Cloud v4 + GPT-6 Luna (Cloud)", "score": 78.0, "paradigm": "Cloud CUA"},
            {"name": "Claude Code + Vercel Agent-Browser + Opus 4.7", "score": 77.0, "paradigm": "Coding Harness"},
            {"name": "BrowserCode + DeepSeek v4 Flash (Stealth Cloud)", "score": 76.0, "paradigm": "Code-Act"},
            {"name": "Browser-Use 0.13.7 + Claude Opus 4.7 (Cloud)", "score": 74.0, "paradigm": "Single-Brain DOM+Vision"},
            {"name": "Claude Code + Browser-Harness + Opus 4.7", "score": 74.0, "paradigm": "Coding Harness"},
            {"name": "Browser-Use 0.13.7 + GPT-5.5 (Cloud)", "score": 66.0, "paradigm": "Single-Brain DOM+Vision"},
            {"name": "Browser-Use 0.13.7 + Gemini 3.5 Flash (Cloud)", "score": 65.0, "paradigm": "Single-Brain DOM+Vision"},
            {"name": "Browserbase Stagehand + Claude Opus 4.7", "score": 51.0, "paradigm": "Single-Brain DOM+Vision"},
            {"name": "Browser-Use 0.13.7 + Qwen 3.6 Plus (Cloud)", "score": 45.0, "paradigm": "Single-Brain DOM+Vision"},
            {"name": "Browser-Use 0.13.7 + DeepSeek v4 Flash (Cloud)", "score": 37.0, "paradigm": "Single-Brain DOM+Vision"},
        ],
    }
    if bu_comp_file.is_file():
        try:
            bc = json.loads(bu_comp_file.read_text(encoding="utf-8"))
            bu_multiagent["arms"] = (bc.get("bu_bench_v1") or {}).get("arms") or {}
            bu_multiagent["skydive_webbench"] = bc.get("skydive_webbench") or []
        except Exception:
            pass

    payload = {
        "generated_at": summary.get("commit", ""),
        "primary_exp": {
            "exp_id": summary.get("exp_id", primary_exp_id),
            "commit": summary.get("commit", ""),
            "split": summary.get("split", ""),
            "passed": summary.get("passed", 0),
            "total": summary.get("total", len(tasks_out)),
            "pass_rate_pct": summary.get("pass_rate_pct", 0.0),
            "avg_steps": summary.get("avg_steps", 0.0),
            "wall_s": summary.get("wall_s", 0.0),
            "s1_model": summary.get("config", {}).get("s1_model", ""),
            "s2_model": summary.get("config", {}).get("s2_model", ""),
            "video_count": video_count,
            "dev20_passed": dev_pass,
            "dev20_total": len(dev_tasks),
            "dev20_pct": round(dev_pass / max(1, len(dev_tasks)) * 100.0, 1),
            "heldout_passed": ho_pass,
            "heldout_total": len(ho_tasks),
            "heldout_pct": round(ho_pass / max(1, len(ho_tasks)) * 100.0, 1),
        },
        "leaderboard": leaderboard,
        "real_head2head": real_head2head,
        "bu_multiagent": bu_multiagent,
        "iterations": tsv_rows,
        "per_site": dict(sorted(per_site.items())),
        "extra_suites": extra_suites,
        "tasks": tasks_out,
    }

    (out_dir / "data.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy2(VIS_DIR / "index.html", out_dir / "index.html")
    print(f"Built Web Visualizer -> {out_dir}/index.html ({len(tasks_out)} tasks, {video_count} videos)")
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Build MiniSkydive REAL Bench Web Visualizer")
    parser.add_argument("--exp-id", required=True, help="Primary experiment ID in autoresearch_real/logs/")
    parser.add_argument("--video-exps", nargs="*", default=[], help="Additional exp IDs with recorded videos/frames")
    parser.add_argument("--extra-exps", nargs="*", default=[], help="Extra cross-benchmark exp IDs (e.g., v1det47)")
    parser.add_argument("--out-dir", default=str(VIS_DIR / "site"), help="Output static site directory")
    args = parser.parse_args()
    build_visualizer(
        primary_exp_id=args.exp_id,
        video_exp_ids=args.video_exps,
        extra_exp_ids=args.extra_exps,
        out_dir=pathlib.Path(args.out_dir),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
