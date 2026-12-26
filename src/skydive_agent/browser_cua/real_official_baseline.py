"""Official REAL Bench `DemoAgent` (agisdk) driven by a MaaS-served model, for same-model baselines.

The agisdk DemoAgent only routes models by name prefix (`gpt-`, `claude-`, `openrouter/`, `local/`).
To evaluate the *official harness agent unchanged* with e.g. `deepseek-v4-1-flash-1214`, we build it
through its OpenAI branch and then point its OpenAI client at our OpenAI-compatible MaaS gateway and
swap the model id. Prompting, observation formatting, action parsing and harness settings are all the
stock agisdk implementation (same defaults as `REAL.harness(model=...)`).
"""
from __future__ import annotations

import dataclasses
from typing import Any

from .llm_bridge import _is_direct_ip_or_local, load_maas_credentials

try:  # agisdk is only installed in the REAL Bench venv
    from agisdk.REAL.demo_agent.basic_agent import DemoAgent, DemoAgentArgs
except Exception:  # pragma: no cover - import guard for non-REAL environments
    DemoAgent = None  # type: ignore[assignment]
    DemoAgentArgs = object  # type: ignore[assignment,misc]


@dataclasses.dataclass
class MaaSDemoAgentArgs(DemoAgentArgs):  # type: ignore[misc,valid-type]
    """Picklable agent args: stock agisdk DemoAgent, MaaS model id."""

    maas_model: str = "deepseek-v4-1-flash-1214"

    def make_agent(self) -> Any:
        import httpx
        from openai import OpenAI

        agent = DemoAgent(
            model_name="gpt-4o",  # selects the stock OpenAI chat.completions branch
            chat_mode=self.chat_mode,
            demo_mode=self.demo_mode,
            use_html=self.use_html,
            use_axtree=self.use_axtree,
            use_screenshot=self.use_screenshot,
            system_message_handling=self.system_message_handling,
            thinking_budget=self.thinking_budget,
            openai_api_key="unused-placeholder",
        )
        base_url, token, _ = load_maas_credentials()
        agent.client = OpenAI(
            base_url=base_url,
            api_key=token,
            http_client=httpx.Client(timeout=180.0, trust_env=not _is_direct_ip_or_local(base_url)),
            max_retries=6,
        )
        # Prevent MaaS default max_tokens=4096 from truncating reasoning models before emitting action text
        orig_create = agent.client.chat.completions.create

        def _create_with_budget(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("max_tokens", 12288)
            return orig_create(*args, **kwargs)

        agent.client.chat.completions.create = _create_with_budget  # type: ignore[method-assign]
        agent.model_name = self.maas_model  # query_model() reads self.client / self.model_name at call time
        return agent


def create_official_demo_args(model: str) -> Any:
    """Same settings as `REAL.harness(model=...)` built-in agent (axtree + screenshot, demo_mode='default')."""
    if DemoAgent is None:
        raise RuntimeError("agisdk is not installed in this environment")
    return MaaSDemoAgentArgs(
        agent_name=f"REAL-DemoAgent_{model}",
        model_name=model,
        chat_mode=False,
        demo_mode="default",
        use_html=False,
        use_axtree=True,
        use_screenshot=True,
        system_message_handling="separate",
        maas_model=model,
    )
