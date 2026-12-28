"""Native A2A (Agent2Agent Protocol v0.2 / v0.3) endpoints for MiniSkydive (`8790`).

Exposes:
- `GET /.well-known/agent.json` & `GET /.well-known/agent-card.json` — Standard A2A Agent Card
- `POST /a2a` — JSON-RPC 2.0 endpoint supporting:
  - `message/send` & `tasks/send` (blocking or non-blocking async submission)
  - `message/stream` & `tasks/sendSubscribe` (real-time SSE `text/event-stream` step updates)
  - `tasks/get` (poll task status, history, and artifacts)
  - `tasks/cancel` (immediate task cancellation mapped to `SkyDiveRuntime.stop_current`)
"""
from __future__ import annotations

import asyncio
import base64
import datetime
import hmac
import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse


def _iso_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def build_agent_card(base_url: str) -> dict[str, Any]:
    """Construct the standard A2A Agent Card advertising MiniSkydive's 4 core skills."""
    root = base_url.rstrip("/")
    return {
        "name": "MiniSkydive",
        "description": (
            "Full-duplex computer-use, high-precision Browser & Canvas CUA (RUA v8), "
            "safe local Bash terminal, and Android ADB action specialist agent."
        ),
        "url": f"{root}/a2a",
        "version": "0.2.2",
        "protocolVersion": "0.3.0",
        "provider": {
            "organization": "MiniSkydive Open-Source Project",
            "url": "https://github.com/MiG-NJU/MiniSkydive",
        },
        "capabilities": {
            "streaming": True,
            "pushNotifications": False,
            "stateTransitionHistory": True,
        },
        "defaultInputModes": ["text", "text/plain", "image/jpeg"],
        "defaultOutputModes": ["text", "text/plain", "image/jpeg", "application/json"],
        "skills": [
            {
                "id": "browser_canvas_rua_v8",
                "name": "High-Precision Web & Canvas CUA (RUA v8)",
                "description": (
                    "Autonomous multi-step browser workflows, HTML5 <canvas>/CAD/diagram drawing "
                    "(continuous mouse_stroke + SoM pixel ruler), cross-page data reconciliation "
                    "(SPA Evidence Ledger + deterministic run_calc), and zero-trust S2 verification."
                ),
                "tags": ["browser", "web", "canvas", "drawing", "cad", "rpa"],
                "examples": [
                    "Open https://excalidraw.com and draw a 3-tier microservice architecture diagram.",
                    "Navigate to the billing portal, reconcile all paginated invoices in USD, and verify total.",
                ],
            },
            {
                "id": "desktop_gui_control",
                "name": "Native Desktop GUI Control (macOS / Windows / Linux)",
                "description": (
                    "Observe and operate native desktop applications via live screenshots, smooth "
                    "virtual pointer actions, keyboard shortcuts, and screen-overlay ink annotations."
                ),
                "tags": ["desktop", "gui", "macos", "windows", "linux"],
                "examples": [
                    "Open Freeform on macOS and sketch a system diagram.",
                    "Watch the open build window and notify when compilation finishes.",
                ],
            },
            {
                "id": "local_terminal_bash",
                "name": "Safe Local Terminal & File Inspection",
                "description": (
                    "Execute local shell/Git/Python inspection commands with destructive-command "
                    "safety guardrails and bounded timeouts."
                ),
                "tags": ["bash", "terminal", "cli", "git", "files"],
                "examples": [
                    "Check which process is listening on port 8080 and summarize its command line.",
                ],
            },
            {
                "id": "android_adb_control",
                "name": "Android Phone Control via ADB",
                "description": "Capture screen and automate taps, swipes, and text input on a connected Android device.",
                "tags": ["android", "mobile", "adb"],
                "examples": ["On the connected Android phone, open Settings and check Wi-Fi status."],
            },
        ],
    }


@dataclass
class A2ATaskRecord:
    task_id: str
    context_id: str
    goal_text: str
    skill_id: str = ""
    state: str = "submitted"  # submitted | working | completed | canceled | failed
    status_text: str = "Task submitted"
    updated_at: str = field(default_factory=_iso_now)
    history: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    bg_task: asyncio.Task[Any] | None = None

    def to_a2a_dict(self) -> dict[str, Any]:
        return {
            "kind": "task",
            "id": self.task_id,
            "contextId": self.context_id,
            "sessionId": self.context_id,
            "status": {
                "state": self.state,
                "timestamp": self.updated_at,
                "message": {
                    "kind": "message",
                    "role": "agent",
                    "messageId": f"msg_{self.task_id}",
                    "parts": [{"kind": "text", "type": "text", "text": self.status_text}],
                },
            },
            "artifacts": self.artifacts,
            "history": self.history,
            "metadata": self.metadata,
        }


def _check_a2a_bearer(req: Request) -> bool:
    expected = (os.environ.get("SKYDIVE_A2A_TOKEN") or "").strip()
    if not expected:
        return True
    auth = (req.headers.get("authorization") or "").strip()
    if not auth.lower().startswith("bearer "):
        return False
    provided = auth[7:].strip()
    return hmac.compare_digest(provided, expected)


def _extract_message_payload(params: dict[str, Any]) -> tuple[str, str, str, str, bytes | None]:
    """Return `(task_id, context_id, skill_id, text_goal, inline_jpeg_bytes)` from A2A v0.2/v0.3 params."""
    msg = params.get("message") if isinstance(params.get("message"), dict) else {}
    meta = params.get("metadata") if isinstance(params.get("metadata"), dict) else {}
    msg_meta = msg.get("metadata") if isinstance(msg.get("metadata"), dict) else {}

    task_id = str(params.get("id") or msg.get("taskId") or f"task_{uuid.uuid4().hex[:12]}").strip()
    context_id = str(
        params.get("contextId")
        or params.get("sessionId")
        or msg.get("contextId")
        or f"a2a_{uuid.uuid4().hex[:10]}"
    ).strip()
    skill_id = str(
        params.get("skillId")
        or meta.get("skill")
        or meta.get("skillId")
        or msg_meta.get("skill")
        or msg_meta.get("skillId")
        or ""
    ).strip()

    parts = msg.get("parts") if isinstance(msg.get("parts"), list) else []
    texts: list[str] = []
    img_bytes: bytes | None = None
    for p in parts:
        if not isinstance(p, dict):
            continue
        p_kind = str(p.get("kind") or p.get("type") or "").lower()
        if p_kind == "text" and isinstance(p.get("text"), str) and p["text"].strip():
            texts.append(p["text"].strip())
        elif p_kind in ("file", "data", "image") and img_bytes is None:
            f_obj = p.get("file") if isinstance(p.get("file"), dict) else p
            b64 = f_obj.get("bytes") or f_obj.get("data")
            if isinstance(b64, str) and b64:
                try:
                    img_bytes = base64.b64decode(b64)
                except Exception:
                    img_bytes = None

    if not texts and isinstance(params.get("text"), str) and params["text"].strip():
        texts.append(params["text"].strip())

    goal = "\n".join(texts).strip()
    url_hint = str(meta.get("url") or msg_meta.get("url") or "").strip()
    if url_hint and url_hint not in goal:
        goal = f"Starting URL: {url_hint}\n\n{goal}"
    if skill_id == "browser_canvas_rua_v8" and goal and not goal.lower().startswith(("[browser]", "starting url:")):
        goal = f"[browser] {goal}"
    return task_id, context_id, skill_id, goal, img_bytes


def _rpc_ok(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_err(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


class A2ADispatcher:
    """Manages A2A task lifecycle and bridges requests onto `SessionManager` (`SkyDiveRuntime`)."""

    def __init__(self, sessions: Any) -> None:
        self.sessions = sessions
        self._tasks: dict[str, A2ATaskRecord] = {}

    def _finalize_record_from_result(self, rec: A2ATaskRecord, rt: Any, res: dict[str, Any]) -> None:
        raw_status = str(res.get("status") or "completed").lower()
        if raw_status in ("stopped", "cancelled", "canceled"):
            rec.state = "canceled"
        elif raw_status == "error":
            rec.state = "failed"
        else:
            rec.state = "completed"
        rec.updated_at = _iso_now()

        final_txt = str(res.get("final_result") or "").strip()
        if not final_txt:
            # Extract last assistant `say` reply from desktop runtime steps if present
            for st in reversed(res.get("steps") or []):
                for act in reversed(st.get("actions") or []):
                    cmd = act.get("command") or {}
                    if cmd.get("verb") == "say" and cmd.get("args", {}).get("text"):
                        final_txt = str(cmd["args"]["text"]).strip()
                        break
                if final_txt:
                    break
        if not final_txt:
            final_txt = str(res.get("error") or f"Task {rec.state} in {res.get('total_steps', 0)} steps.")

        rec.status_text = final_txt
        rec.metadata.update(
            {
                "engine": res.get("engine", "desktop_runtime"),
                "total_steps": res.get("total_steps", 0),
                "visited_urls": res.get("visited_urls", []),
            }
        )
        artifacts: list[dict[str, Any]] = [
            {
                "artifactId": f"art_text_{rec.task_id}",
                "name": "execution_result",
                "parts": [{"kind": "text", "type": "text", "text": final_txt}],
                "metadata": {
                    "engine": res.get("engine", "desktop_runtime"),
                    "total_steps": res.get("total_steps", 0),
                },
            }
        ]
        latest_fr = getattr(rt, "latest_frame", None)
        if latest_fr is not None and getattr(latest_fr, "jpeg_bytes", None):
            artifacts.append(
                {
                    "artifactId": f"art_screen_{rec.task_id}",
                    "name": "final_screenshot",
                    "parts": [
                        {
                            "kind": "file",
                            "type": "file",
                            "file": {
                                "name": "final_screenshot.jpg",
                                "mimeType": "image/jpeg",
                                "bytes": base64.b64encode(latest_fr.jpeg_bytes).decode("ascii"),
                            },
                        }
                    ],
                }
            )
        rec.artifacts = artifacts

    async def handle_agent_card(self, req: Request) -> JSONResponse:
        scheme = req.url.scheme or "http"
        host = req.headers.get("host") or f"{req.url.hostname or '127.0.0.1'}:{req.url.port or 8790}"
        return JSONResponse(build_agent_card(f"{scheme}://{host}"))

    async def handle_rpc(self, req: Request) -> JSONResponse | StreamingResponse:
        if not _check_a2a_bearer(req):
            return JSONResponse(_rpc_err(None, -32001, "Unauthorized: invalid or missing Bearer token"), status_code=401)
        try:
            body = await req.json()
        except Exception:
            return JSONResponse(_rpc_err(None, -32700, "Parse error: invalid JSON"), status_code=400)
        if not isinstance(body, dict):
            return JSONResponse(_rpc_err(None, -32600, "Invalid Request"), status_code=400)

        req_id = body.get("id")
        method = str(body.get("method") or "").strip()
        params = body.get("params") if isinstance(body.get("params"), dict) else {}

        if method in ("agent/authenticatedExtendedCard", "agent/card"):
            scheme = req.url.scheme or "http"
            host = req.headers.get("host") or "127.0.0.1:8790"
            return JSONResponse(_rpc_ok(req_id, build_agent_card(f"{scheme}://{host}")))

        if method == "tasks/get":
            tid = str(params.get("id") or "").strip()
            rec = self._tasks.get(tid)
            if rec is None:
                return JSONResponse(_rpc_err(req_id, -32001, f"Task not found: {tid!r}"))
            return JSONResponse(_rpc_ok(req_id, rec.to_a2a_dict()))

        if method == "tasks/cancel":
            tid = str(params.get("id") or "").strip()
            rec = self._tasks.get(tid)
            if rec is None:
                return JSONResponse(_rpc_err(req_id, -32001, f"Task not found: {tid!r}"))
            rt = self.sessions.get(rec.context_id)
            await rt.stop_current(reason="a2a_cancel")
            rec.state = "canceled"
            rec.status_text = "Task canceled by A2A client."
            rec.updated_at = _iso_now()
            return JSONResponse(_rpc_ok(req_id, rec.to_a2a_dict()))

        if method in ("message/send", "tasks/send"):
            task_id, context_id, skill_id, goal, img_bytes = _extract_message_payload(params)
            if not goal:
                return JSONResponse(_rpc_err(req_id, -32602, "Invalid params: message text is empty"))

            rt = self.sessions.get(context_id)
            if skill_id == "android_adb_control":
                rt.cfg.agent.device_target = "android"
            if isinstance(params.get("metadata"), dict) and isinstance(params["metadata"].get("headless"), bool):
                rt.cfg.browser.headless = params["metadata"]["headless"]
            if img_bytes:
                rt.update_frame(img_bytes, 1280, 720, label="a2a_input")

            rec = A2ATaskRecord(
                task_id=task_id,
                context_id=context_id,
                goal_text=goal,
                skill_id=skill_id,
                state="working",
                status_text="Executing task...",
                history=[
                    {
                        "kind": "message",
                        "role": "user",
                        "messageId": f"u_{task_id}",
                        "parts": [{"kind": "text", "type": "text", "text": goal}],
                    }
                ],
            )
            self._tasks[task_id] = rec

            cfg_block = params.get("configuration") if isinstance(params.get("configuration"), dict) else {}
            blocking = bool(cfg_block.get("blocking", True))

            async def _runner() -> None:
                try:
                    res = await rt.submit_text(goal, source="a2a", wait=True)
                    self._finalize_record_from_result(rec, rt, res)
                except Exception as exc:
                    rec.state = "failed"
                    rec.status_text = f"Execution error: {exc}"
                    rec.updated_at = _iso_now()

            if not blocking:
                rec.bg_task = asyncio.create_task(_runner())
                return JSONResponse(_rpc_ok(req_id, rec.to_a2a_dict()))

            await _runner()
            return JSONResponse(_rpc_ok(req_id, rec.to_a2a_dict()))

        if method in ("message/stream", "tasks/sendSubscribe"):
            task_id, context_id, skill_id, goal, img_bytes = _extract_message_payload(params)
            if not goal:
                return JSONResponse(_rpc_err(req_id, -32602, "Invalid params: message text is empty"))

            rt = self.sessions.get(context_id)
            if isinstance(params.get("metadata"), dict) and isinstance(params["metadata"].get("headless"), bool):
                rt.cfg.browser.headless = params["metadata"]["headless"]
            if img_bytes:
                rt.update_frame(img_bytes, 1280, 720, label="a2a_input")

            rec = A2ATaskRecord(
                task_id=task_id,
                context_id=context_id,
                goal_text=goal,
                skill_id=skill_id,
                state="working",
                status_text="Task started",
                history=[
                    {
                        "kind": "message",
                        "role": "user",
                        "messageId": f"u_{task_id}",
                        "parts": [{"kind": "text", "type": "text", "text": goal}],
                    }
                ],
            )
            self._tasks[task_id] = rec

            async def _event_gen():
                q = rt.subscribe()
                run_task = asyncio.create_task(rt.submit_text(goal, source="a2a_stream", wait=True))
                try:
                    init_ev = {
                        "kind": "status-update",
                        "taskId": task_id,
                        "contextId": context_id,
                        "final": False,
                        "status": {"state": "working", "timestamp": _iso_now(), "message": {"role": "agent", "parts": [{"kind": "text", "type": "text", "text": "Task started"}]}},
                    }
                    yield f"data: {json.dumps(_rpc_ok(req_id, init_ev), ensure_ascii=False)}\n\n"

                    while not run_task.done():
                        try:
                            ev = await asyncio.wait_for(q.get(), timeout=0.25)
                        except TimeoutError:
                            continue
                        if ev.type == "action.emit":
                            step_txt = f"Step {ev.data.get('step')}: {ev.data.get('raw')}"
                            rec.status_text = step_txt
                            rec.updated_at = _iso_now()
                            upd = {
                                "kind": "status-update",
                                "taskId": task_id,
                                "contextId": context_id,
                                "final": False,
                                "status": {
                                    "state": "working",
                                    "timestamp": rec.updated_at,
                                    "message": {"role": "agent", "parts": [{"kind": "text", "type": "text", "text": step_txt}]},
                                },
                            }
                            yield f"data: {json.dumps(_rpc_ok(req_id, upd), ensure_ascii=False)}\n\n"

                    res = await run_task
                    self._finalize_record_from_result(rec, rt, res)
                    for art in rec.artifacts:
                        art_ev = {
                            "kind": "artifact-update",
                            "taskId": task_id,
                            "contextId": context_id,
                            "artifact": art,
                        }
                        yield f"data: {json.dumps(_rpc_ok(req_id, art_ev), ensure_ascii=False)}\n\n"
                    fin_ev = {
                        "kind": "status-update",
                        "taskId": task_id,
                        "contextId": context_id,
                        "final": True,
                        "status": {
                            "state": rec.state,
                            "timestamp": rec.updated_at,
                            "message": {"role": "agent", "parts": [{"kind": "text", "type": "text", "text": rec.status_text}]},
                        },
                    }
                    yield f"data: {json.dumps(_rpc_ok(req_id, fin_ev), ensure_ascii=False)}\n\n"
                finally:
                    rt.unsubscribe(q)
                    if not run_task.done():
                        run_task.cancel()

            return StreamingResponse(_event_gen(), media_type="text/event-stream")

        return JSONResponse(_rpc_err(req_id, -32601, f"Method not found: {method!r}"))
