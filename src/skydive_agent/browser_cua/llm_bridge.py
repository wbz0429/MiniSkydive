"""Proxy-aware OpenAI-compatible Vision LLM client for MiniSkydive Browser-CUA.

Automatically bypasses local HTTP proxies (e.g., Clash/Surge on 127.0.0.1:7890)
when connecting to direct-IP or localhost MaaS endpoints while leaving Playwright's
external web traffic free to use HTTP_PROXY/HTTPS_PROXY.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx


def _is_direct_ip_or_local(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except Exception:
        return False
    if not host or host in ("localhost", "::1"):
        return True
    parts = host.split(".")
    return len(parts) == 4 and all(p.isdigit() for p in parts)


def _is_openai_like_model(model_name: str) -> bool:
    low = (model_name or "").strip().lower()
    return low.startswith(("gpt-", "o1", "o3", "o4", "claude-", "gemini-"))


def load_maas_credentials(env_file: str | Path | None = None) -> tuple[str, str, str]:
    """Load `(base_url, api_token, default_model)` from env vars or `.env.local`."""
    file_vals: dict[str, str] = {}
    candidates: list[Path] = []
    if env_file:
        candidates.append(Path(env_file))
    else:
        cwd = Path.cwd()
        candidates.extend([cwd / ".env.local", Path(__file__).resolve().parents[3] / ".env.local"])

    for path in candidates:
        if path.is_file():
            try:
                for raw in path.read_text(encoding="utf-8").splitlines():
                    line = raw.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    file_vals[k.strip()] = v.strip().strip('"').strip("'")
                break
            except OSError:
                continue

    base_url = (
        os.environ.get("SKYDIVE_API_BASE_URL")
        or file_vals.get("SKYDIVE_API_BASE_URL")
        or ""
    ).strip().rstrip("/")
    if base_url and not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"

    api_token = (
        os.environ.get("SKYDIVE_API_TOKEN")
        or file_vals.get("SKYDIVE_API_TOKEN")
        or ""
    ).strip()

    default_model = (
        os.environ.get("SKYDIVE_MODEL")
        or file_vals.get("SKYDIVE_MODEL")
        or "deepseek-v4-flash"
    ).strip()

    return base_url, api_token, default_model


@dataclass
class LLMConfigSpec:
    base_url: str
    api_token: str
    model: str
    reasoning_effort: str = "none"  # "none" | "low" | "medium" | "high"
    temperature: float = 0.1
    max_tokens: int = 12288
    timeout_s: float = 90.0
    max_retries: int = 6


@dataclass
class LLMResponse:
    content: str
    reasoning_content: str = ""
    elapsed_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    raw_usage: dict[str, Any] = field(default_factory=dict)


class NonRetryableLLMError(RuntimeError):
    """Raised on deterministic HTTP 4xx errors where further retries cannot succeed."""


class BrowserCUAClient:
    """Synchronous retry-safe Vision LLM client for BrowserGym step execution."""

    def __init__(self, spec: LLMConfigSpec, *, http_client: httpx.Client | None = None):
        self.spec = spec
        self._owns_client = http_client is None
        bypass_proxy = _is_direct_ip_or_local(spec.base_url)
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(spec.timeout_s, connect=10.0),
            trust_env=not bypass_proxy,
        )

    def close(self) -> None:
        if self._owns_client:
            try:
                self._client.close()
            except Exception:
                pass

    def build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        mdl = (model or self.spec.model).strip()
        eff = (reasoning_effort if reasoning_effort is not None else self.spec.reasoning_effort).strip().lower()
        temp = self.spec.temperature if temperature is None else temperature
        mtok = self.spec.max_tokens if max_tokens is None else max_tokens

        # Ensure reasoning models (especially DeepSeek v4.1) have ample budget for reasoning_content + JSON output
        if eff in ("low", "medium", "high") and mtok < 8192:
            mtok = 8192

        payload: dict[str, Any] = {
            "model": mdl,
            "messages": messages,
            "max_tokens": mtok,
        }
        # OpenAI-family reasoning models reject or misbehave with explicit temperature / json_object under reasoning
        is_oai = _is_openai_like_model(mdl)
        if not (is_oai and eff in ("low", "medium", "high")):
            payload["temperature"] = temp
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
        elif json_mode and not is_oai:
            payload["response_format"] = {"type": "json_object"}

        if eff in ("none", "low", "medium", "high"):
            payload["reasoning_effort"] = eff

        # Only attach vLLM-style chat_template_kwargs for non-OpenAI-family models
        if not is_oai:
            if eff == "none":
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            else:
                payload["chat_template_kwargs"] = {"enable_thinking": True}

        return payload

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        if not self.spec.base_url:
            raise RuntimeError("SKYDIVE_API_BASE_URL is not configured")

        endpoint = f"{self.spec.base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.spec.api_token:
            headers["Authorization"] = f"Bearer {self.spec.api_token}"

        payload = self.build_payload(
            messages,
            model=model,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )

        last_err: Exception | None = None
        for attempt in range(max(1, self.spec.max_retries)):
            t0 = time.perf_counter()
            try:
                resp = self._client.post(endpoint, headers=headers, json=payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
                    time.sleep(min(2.5 * (attempt + 1), 10.0))
                    continue
                if resp.status_code in (401, 403, 404):
                    raise NonRetryableLLMError(
                        f"HTTP {resp.status_code} ({payload.get('model')}): {resp.text[:240]}"
                    )
                if resp.status_code == 400:
                    body_snippet = resp.text[:320]
                    raw_txt = resp.text or ""
                    if '"stage":"receiving_response"' in raw_txt or '"stage": "receiving_response"' in raw_txt:
                        # Upstream mid-generation refusal (e.g. OpenAI Responses API invalid_prompt); fail fast so S2->S1 failover is immediate.
                        raise NonRetryableLLMError(
                            f"HTTP 400 upstream_receiving_response ({payload.get('model')}): {body_snippet}"
                        )
                    print(f"[BrowserCUAClient HTTP 400] model={payload.get('model')} body={body_snippet}", flush=True)
                    if "chat_template_kwargs" in payload:
                        payload.pop("chat_template_kwargs", None)
                        last_err = RuntimeError(f"HTTP 400: {body_snippet}")
                        continue
                    if "response_format" in payload:
                        payload.pop("response_format", None)
                        last_err = RuntimeError(f"HTTP 400: {body_snippet}")
                        continue
                    if "reasoning_effort" in payload:
                        payload.pop("reasoning_effort", None)
                        last_err = RuntimeError(f"HTTP 400: {body_snippet}")
                        continue
                    if "temperature" in payload:
                        payload.pop("temperature", None)
                        last_err = RuntimeError(f"HTTP 400: {body_snippet}")
                        continue
                    raise NonRetryableLLMError(f"HTTP 400 ({payload.get('model')}): {body_snippet}")
                resp.raise_for_status()
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = msg.get("content") or ""
                if isinstance(content, list):
                    content = "\n".join(
                        str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"
                    )
                reasoning = msg.get("reasoning_content") or ""
                text_out = str(content).strip()
                if not text_out and reasoning:
                    # Fallback if gateway placed JSON inside reasoning_content under length truncation
                    text_out = str(reasoning).strip()
                usage = data.get("usage") or {}
                return LLMResponse(
                    content=text_out,
                    reasoning_content=str(reasoning).strip(),
                    elapsed_ms=elapsed_ms,
                    prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                    completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                    model=str(data.get("model") or payload["model"]),
                    raw_usage=usage,
                )
            except NonRetryableLLMError:
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = exc
                time.sleep(min(2.0 * (attempt + 1), 6.0))
            except Exception as exc:
                last_err = exc
                if attempt + 1 >= self.spec.max_retries:
                    break
                time.sleep(1.0)

        raise RuntimeError(f"BrowserCUAClient call failed after {self.spec.max_retries} attempts: {last_err}")
