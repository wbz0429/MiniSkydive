"""Unified Service Bridge connecting `browser_cua` (`RUA v8`) into MiniSkydive's `8790` daemon.

Shares:
- Unified `[llm]` model / endpoint / API token from `AppConfig` (`.env.local`, `config.toml`, or `POST /v1/config`)
- Unified cancellation (`Esc`, `/v1/control/stop`, or mid-task voice interrupt)
- Live frame mirroring into `SkyDiveRuntime` (`/v1/device/screenshot.jpg` + `runs/<session>/frames/`)
- Optional on-demand embedded Studio Playground server for instant 1-click verification inside `/console`
"""
from __future__ import annotations

import os
import re
import sys
import threading
import uuid
from typing import Any

from ..config import AppConfig
from .agent import BrowserCUAConfig
from .live_browser import LiveBrowserRunner, LiveEpisodeResult
from .llm_bridge import load_maas_credentials

_URL_EXTRACT_RE = re.compile(r"(https?://[^\s'\"<>)\]]+)")
_KNOWN_WEB_APPS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bexcalidraw\b", re.IGNORECASE), "https://excalidraw.com"),
    (re.compile(r"\bdraw\.io\b|\bdiagrams\.net\b", re.IGNORECASE), "https://app.diagrams.net"),
    (re.compile(r"\btldraw\b", re.IGNORECASE), "https://www.tldraw.com"),
)
_VOICE_WEB_INTENT_RE = re.compile(
    r"(在浏览器(里|中|上)|去网页(里|中|上)?|打开网页|搜索网页|上网查|去网站|excalidraw|draw\.io|tldraw)",
    re.IGNORECASE,
)
_BROWSER_INTENT_RE = re.compile(
    r"(excalidraw|draw\.io|figma|tldraw|canvas|画板|白板|网页|浏览器|网站|后台|搜索网页|打开网址|路由布线|病灶勾画|拓扑图)",
    re.IGNORECASE,
)

_PLAYGROUND_LOCK = threading.Lock()
_PLAYGROUND_SERVER: Any = None


def resolve_unified_llm_credentials(app_cfg: AppConfig) -> tuple[str, str, str, str]:
    """Resolve `(base_url, api_token, s1_model, s2_model)` from `AppConfig` with `.env.local` fallback."""
    env_url, env_tok, env_mod = load_maas_credentials()

    cfg_url = (app_cfg.llm.base_url or "").strip().rstrip("/")
    cfg_tok = (app_cfg.llm.api_key() or "").strip()
    cfg_mod = (app_cfg.llm.model or "").strip()

    # Prefer live runtime config unless it is still the unconfigured placeholder
    is_placeholder = cfg_mod in ("", "your-vision-model") and cfg_url in ("", "http://127.0.0.1:8000/v1") and not cfg_tok
    base_url = env_url if (is_placeholder and env_url) else (cfg_url or env_url)
    api_token = cfg_tok or env_tok
    s1_model = env_mod if (cfg_mod in ("", "your-vision-model") and env_mod) else (cfg_mod or env_mod or "deepseek-v4-1-flash-1214")
    s2_model = (app_cfg.llm.reflect_model or "").strip() or s1_model
    return base_url, api_token, s1_model, s2_model


def build_browser_cua_config(
    app_cfg: AppConfig,
    *,
    max_steps: int | None = None,
    trace_dir: str = "",
) -> BrowserCUAConfig:
    """Build a ready-to-run `BrowserCUAConfig` (`rua_v8` by default) from unified `AppConfig`."""
    base_url, api_token, s1_model, s2_model = resolve_unified_llm_credentials(app_cfg)
    b_cfg = app_cfg.browser
    preset = (b_cfg.preset or "rua_v8").strip().lower()
    steps = max_steps or max(4, int(b_cfg.max_steps or 24))

    return BrowserCUAConfig(
        arch="baseline" if preset == "baseline" else "rua_dual_brain",
        base_url=base_url,
        api_token=api_token,
        s1_model=s1_model,
        s1_reasoning_effort=b_cfg.s1_reasoning_effort or "low",
        s2_model=s2_model,
        s2_reasoning_effort=b_cfg.s2_reasoning_effort or "high",
        max_steps=steps,
        live_web_mode=True,
        use_extended_actions=True,
        use_compact_axtree=(preset != "baseline"),
        use_som=(preset != "baseline"),
        use_element_index=(preset != "baseline"),
        include_center_coords=(preset != "baseline"),
        use_multiaction=(preset != "baseline"),
        use_structured_memory=(preset != "baseline"),
        use_stagnation_recovery=(preset != "baseline"),
        use_s2_verifier=(preset != "baseline"),
        use_prev_screenshot=(preset != "baseline"),
        use_zero_trust_verifier=(preset in ("rua_v5", "rua_v6", "rua_v7", "rua_v8")),
        use_crop_zoom_recovery=(preset in ("rua_v5", "rua_v6", "rua_v7", "rua_v8")),
        use_evidence_ledger=(preset in ("rua_v6", "rua_v7", "rua_v8")),
        use_calc_and_find_tools=(preset in ("rua_v6", "rua_v7", "rua_v8")),
        use_spa_view_ledger=(preset in ("rua_v7", "rua_v8")),
        use_modal_safe_multiaction=(preset in ("rua_v7", "rua_v8")),
        use_final_step_terminal_guard=(preset in ("rua_v7", "rua_v8")),
        use_canvas_som_ruler=(preset == "rua_v8"),
        trace_dir=trace_dir,
    )


def extract_initial_url_and_goal(raw_goal: str) -> tuple[str, str]:
    """Extract an optional starting URL or `[browser]` prefix from a natural-language task."""
    goal = (raw_goal or "").strip()
    for prefix in ("[browser]", "[web]", "[rua]"):
        if goal.lower().startswith(prefix):
            goal = goal[len(prefix) :].strip()

    m = _URL_EXTRACT_RE.search(goal)
    if m:
        url = m.group(1).rstrip(".,;，。！")
        return url, goal
    for pat, known_url in _KNOWN_WEB_APPS:
        if pat.search(goal):
            return known_url, goal
    return "about:blank", goal


def is_browser_target(device_target: str | None) -> bool:
    return (device_target or "").strip().lower() in ("browser", "web", "browser_cua", "rua")


def should_auto_route_browser_cua(goal: str, app_cfg: AppConfig) -> bool:
    """Decide whether `SkyDiveRuntime` should execute `goal` via in-process `RUA v8` Browser-CUA."""
    if not app_cfg.browser.enabled:
        return False
    if is_browser_target(app_cfg.agent.device_target):
        return True
    low = (goal or "").strip().lower()
    if low.startswith(("[browser]", "[web]", "[rua]", "starting url:")):
        return True
    if not app_cfg.browser.auto_route_web_tasks or app_cfg.agent.dry_run:
        return False
    has_url = bool(_URL_EXTRACT_RE.search(goal))
    if has_url and len(goal.strip()) >= 28:
        return True
    if has_url and _BROWSER_INTENT_RE.search(goal):
        return True
    if _VOICE_WEB_INTENT_RE.search(goal) and len(goal.strip()) >= 8:
        return True
    return False


def effective_headless_mode(app_cfg: AppConfig, override: bool | None = None) -> bool:
    if override is not None:
        return bool(override)
    if app_cfg.agent.dry_run:
        return True
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        return True
    return bool(app_cfg.browser.headless)


def run_unified_browser_task(
    app_cfg: AppConfig,
    *,
    goal: str,
    initial_url: str | None = None,
    headless: bool | None = None,
    max_steps: int | None = None,
    trace_dir: str = "",
    cancel_check: Any = None,
    on_event: Any = None,
) -> LiveEpisodeResult:
    """Execute one Browser/Canvas CUA task synchronously (designed for `asyncio.to_thread`)."""
    auto_url, cleaned_goal = extract_initial_url_and_goal(goal)
    start_url = (initial_url or "").strip() or auto_url
    cua_cfg = build_browser_cua_config(app_cfg, max_steps=max_steps, trace_dir=trace_dir)
    use_headless = effective_headless_mode(app_cfg, headless)

    profile_dir = (
        app_cfg.browser.profile_dir
        if (app_cfg.browser.persistent_profile and not app_cfg.agent.dry_run and not app_cfg.browser.cdp_url)
        else None
    )
    proxy = app_cfg.browser.proxy_url or None
    runner = LiveBrowserRunner(
        cua_cfg,
        headless=use_headless,
        proxy_url=proxy,
        show_virtual_cursor=bool(app_cfg.browser.show_virtual_cursor),
        user_data_dir=profile_dir,
        cdp_url=app_cfg.browser.cdp_url or None,
        initial_url=start_url,
        search_engine=app_cfg.browser.search_engine or "brave",
    )
    task_id = f"live_{uuid.uuid4().hex[:8]}"
    return runner.run_task(
        task_id=task_id,
        goal=cleaned_goal,
        max_steps=cua_cfg.max_steps,
        max_wall_seconds=float(app_cfg.browser.task_timeout_s or 600.0),
        cancel_check=cancel_check,
        on_event=on_event,
    )


def get_studio_playground_presets() -> list[dict[str, str]]:
    """Lazily boot an embedded local Studio Playground server and return 1-click ready tasks."""
    global _PLAYGROUND_SERVER
    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parents[3])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    with _PLAYGROUND_LOCK:
        if _PLAYGROUND_SERVER is None:
            try:
                from skydive_webbench.server import WebBenchServer

                _PLAYGROUND_SERVER = WebBenchServer(host="127.0.0.1", port=0).start()
            except Exception:
                return [
                    {
                        "id": "excalidraw",
                        "label": "✏️ Excalidraw 在线白板",
                        "prompt": "[browser] 打开 https://excalidraw.com 画一个包含 Gateway、Order Service 和 Postgres 的简单架构框图",
                    }
                ]

        srv = _PLAYGROUND_SERVER
        from skydive_webbench.studio_tier import STUDIO_TASKS

        labels = {
            "P1_eda_pcb_obstacle_router": "⚡ P1: PCB 芯片禁区绕障布线",
            "P2_med_pathology_roi_contour": "🧠 P2: 脑部 MRI 肿瘤多边形勾画",
            "P3_cloud_arch_topology_whiteboard": "☁️ P3: 云原生三层架构白板",
            "P4_cad_floorplan_room_architect": "🏗 P4: 建筑 CAD 平面图+消防流线",
            "P5_math_optics_laser_mirror_cad": "🔬 P5: 激光三反射镜几何光路",
            "P6_freehand_technical_illustration": "🎛 P6: 三图层工业矢量仪表",
        }
        out: list[dict[str, str]] = []
        for t in STUDIO_TASKS:
            sid = f"live_{uuid.uuid4().hex[:8]}"
            url = srv.session_url(sid, t.start_path)
            out.append(
                {
                    "id": t.task_id,
                    "label": labels.get(t.task_id, t.task_id),
                    "url": url,
                    "prompt": f"Starting URL: {url}\n\n{t.goal}",
                }
            )
        out.append(
            {
                "id": "excalidraw_live",
                "label": "✏️ Excalidraw 在线画板",
                "url": "https://excalidraw.com",
                "prompt": "Starting URL: https://excalidraw.com\n\n在 Excalidraw 画布上画一个包含三个矩形节点（API Gateway、Order Service、Postgres DB）并用箭头依次连接起来的微服务示意图。",
            }
        )
        return out
