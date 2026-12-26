"""MiniSkydive RUA Dual-Brain Browser-Use / CUA Engine.

Provides a clean, general-purpose browser computer-use agent architecture combining:
- Smart AX-tree pruning & Set-of-Mark (SoM) visual grounding (`axtree_som.py`)
- Proxy-aware OpenAI-compatible Vision LLM bridge (`llm_bridge.py`)
- Robust BrowserGym action parsing & syntax sanitization (`action_parser.py`)
- RUA Dual-Brain execution: System-1 rapid visual-DOM actor + System-2 working-memory
  planner, stagnation recovery, and pre-completion strict verifier (`agent.py`)
"""
from __future__ import annotations

from .action_parser import ParsedAgentTurn, parse_agent_response, sanitize_browsergym_action
from .axtree_som import (
    PageTelemetry,
    build_element_index,
    compute_page_fingerprint,
    format_compact_axtree,
    render_som_screenshot,
)
from .llm_bridge import BrowserCUAClient, LLMConfigSpec, LLMResponse, load_maas_credentials
from .live_browser import LiveBrowserRunner, LiveEpisodeResult

__all__ = [
    "BrowserCUAClient",
    "LLMConfigSpec",
    "LLMResponse",
    "LiveBrowserRunner",
    "LiveEpisodeResult",
    "PageTelemetry",
    "ParsedAgentTurn",
    "build_element_index",
    "compute_page_fingerprint",
    "format_compact_axtree",
    "load_maas_credentials",
    "parse_agent_response",
    "render_som_screenshot",
    "sanitize_browsergym_action",
]
