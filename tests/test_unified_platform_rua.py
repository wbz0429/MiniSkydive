"""Integration tests for Unified 8790 Platform + RUA v8 Browser & Canvas CUA Engine."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

from PIL import Image
from starlette.testclient import TestClient

from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.browser_cua.live_browser import LiveEpisodeResult
from skydive_agent.browser_cua.service_bridge import (
    build_browser_cua_config,
    extract_initial_url_and_goal,
    should_auto_route_browser_cua,
)
from skydive_agent.config import AppConfig, load_config


def test_unified_config_and_rua_v8_bridge() -> None:
    import os

    before_keys = set(os.environ.keys())
    try:
        repo_cfg = Path(__file__).resolve().parents[1] / "config.toml"
        cfg = load_config(repo_cfg)
    finally:
        for added_k in set(os.environ.keys()) - before_keys:
            os.environ.pop(added_k, None)
    assert cfg.browser.enabled is True
    assert cfg.browser.preset == "rua_v8"
    assert cfg.browser.auto_route_web_tasks is True

    cua_cfg = build_browser_cua_config(cfg, max_steps=16)
    assert cua_cfg.arch == "rua_dual_brain"
    assert cua_cfg.use_canvas_som_ruler is True
    assert cua_cfg.use_spa_view_ledger is True
    assert cua_cfg.use_zero_trust_verifier is True
    assert cua_cfg.max_steps == 16

    url, cleaned = extract_initial_url_and_goal("[browser] 打开 https://excalidraw.com 画一个架构图")
    assert url == "https://excalidraw.com"
    assert "excalidraw.com" in cleaned

    cfg.agent.dry_run = False
    assert should_auto_route_browser_cua("Starting URL: http://127.0.0.1:8795/s/demo/app/p1\nRoute PCB", cfg) is True
    assert should_auto_route_browser_cua("去 Excalidraw 画一个三层微服务架构图", cfg) is True
    assert should_auto_route_browser_cua("在浏览器里搜索查一下 Python PEP 664 的发布日期", cfg) is True
    assert should_auto_route_browser_cua("打开微信给张三发消息", cfg) is False
    assert extract_initial_url_and_goal("去 Excalidraw 画一个架构图")[0] == "https://excalidraw.com"
    cfg.agent.device_target = "browser"
    assert should_auto_route_browser_cua("帮我查一下今天最新的 RFC 9114 规范", cfg) is True


def test_8790_server_browser_endpoints_console_and_frame_mirroring(monkeypatch: Any, tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.llm.base_url = "http://127.0.0.1:8088/v1"
    cfg.llm.model = "deepseek-v4-1-flash-1214"
    cfg.llm.api_key_value = "sk-test-token"
    cfg.agent.dry_run = True

    im = Image.new("RGB", (320, 180), (14, 165, 233))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=75)
    sample_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    def _fake_browser_run(app_cfg: AppConfig, **kwargs: Any) -> LiveEpisodeResult:
        cb = kwargs.get("on_event")
        if callable(cb):
            cb("observation", {"step": 1, "url": "http://127.0.0.1/app/p1", "jpeg_b64": sample_b64, "width": 320, "height": 180})
            cb("step_action", {"step": 1, "brain": "S1", "url": "http://127.0.0.1/app/p1", "action": "mouse_stroke(300,200,450,200)", "thought": "Route Top-Cu"})
        return LiveEpisodeResult(
            task_id="test_p1",
            goal=str(kwargs.get("goal") or ""),
            final_result="DRC PASSED: DRC-3NET-CLEAN-904",
            steps=["Step 1 [S1] mouse_stroke"],
            screenshots_b64=[sample_b64],
            num_steps=1,
            duration_seconds=1.2,
            s2_calls=1,
            visited_urls=["http://127.0.0.1/app/p1"],
        )

    monkeypatch.setattr("skydive_agent.browser_cua.service_bridge.run_unified_browser_task", _fake_browser_run)

    rt = SkyDiveRuntime(cfg, asr=MockASR())
    app = create_app(cfg, runtime=rt)
    with TestClient(app) as client:
        # 1. Unified console renders model badge, browser target, and 1-click studio bar
        html_res = client.get("/console")
        assert html_res.status_code == 200
        assert "Web &amp; Canvas (RUA v8)" in html_res.text
        assert "RUA v8 一键高难画布实测" in html_res.text

        # 2. Config exposes unified model + browser block and allows live headless toggle
        c_res = client.get("/v1/config").json()
        assert c_res["model"] == "deepseek-v4-1-flash-1214"
        assert c_res["browser"]["preset"] == "rua_v8"
        u_res = client.post("/v1/config", json={"browser": {"headless": True}}).json()
        assert u_res["browser"]["headless"] is True

        # 3. Studio presets endpoint boots embedded local studio apps cleanly
        p_res = client.get("/v1/browser/presets").json()
        assert p_res["ok"] is True and len(p_res["presets"]) >= 6
        assert any("P1" in p["label"] for p in p_res["presets"])

        # 4. Switching device target to 'browser' and running task mirrors live frame & stores session memory
        d_res = client.post("/v1/device", json={"device_target": "browser"}).json()
        assert d_res["resolved_target"] == "browser"

        run_res = client.post("/v1/browser/run", json={"goal": "Route all 3 PCB nets cleanly", "wait": True}).json()
        assert run_res["status"] == "completed"
        assert run_res["engine"] == "browser_cua"
        assert "DRC-3NET-CLEAN-904" in run_res["final_result"]

        # 5. Live browser frame is immediately served on /v1/device/screenshot.jpg
        shot_res = client.get("/v1/device/screenshot.jpg")
        assert shot_res.status_code == 200
        assert shot_res.headers["content-type"] == "image/jpeg"
        assert len(shot_res.content) > 200

        # 6. Native A2A Agent Card discovery & JSON-RPC message/send + tasks/get + tasks/cancel + SSE stream
        card = client.get("/.well-known/agent.json").json()
        assert card["name"] == "MiniSkydive"
        assert any(s["id"] == "browser_canvas_rua_v8" for s in card["skills"])

        rpc_res = client.post(
            "/a2a",
            json={
                "jsonrpc": "2.0",
                "id": "req-1",
                "method": "message/send",
                "params": {
                    "id": "task-pcb-01",
                    "contextId": "orch-session-1",
                    "skillId": "browser_canvas_rua_v8",
                    "message": {
                        "role": "user",
                        "parts": [{"kind": "text", "text": "Route all 3 PCB nets cleanly"}],
                    },
                },
            },
        ).json()
        assert rpc_res["result"]["status"]["state"] == "completed"
        assert "DRC-3NET-CLEAN-904" in rpc_res["result"]["artifacts"][0]["parts"][0]["text"]

        get_res = client.post(
            "/a2a",
            json={"jsonrpc": "2.0", "id": "req-2", "method": "tasks/get", "params": {"id": "task-pcb-01"}},
        ).json()
        assert get_res["result"]["id"] == "task-pcb-01"

        cancel_res = client.post(
            "/a2a",
            json={"jsonrpc": "2.0", "id": "req-3", "method": "tasks/cancel", "params": {"id": "task-pcb-01"}},
        ).json()
        assert cancel_res["result"]["status"]["state"] == "canceled"

        # 7. Optional SKYDIVE_A2A_TOKEN Bearer auth enforcement
        monkeypatch.setenv("SKYDIVE_A2A_TOKEN", "secret-a2a-99")
        unauth = client.post("/a2a", json={"jsonrpc": "2.0", "id": 1, "method": "tasks/get", "params": {"id": "task-pcb-01"}})
        assert unauth.status_code == 401
        auth_ok = client.post(
            "/a2a",
            headers={"Authorization": "Bearer secret-a2a-99"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tasks/get", "params": {"id": "task-pcb-01"}},
        )
        assert auth_ok.status_code == 200

