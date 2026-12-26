"""Top-level picklable `agisdk.REAL` adapter for `MiniSkydiveBrowserCUAAgent`.

Kept in a separate module so `skydive_agent.browser_cua` remains importable and
unit-testable inside MiniSkydive's core virtualenv without requiring `agisdk`.
"""
from __future__ import annotations

import dataclasses
from dataclasses import field
from typing import Any

from agisdk.REAL.browsergym.core.action.highlevel import HighLevelActionSet
from agisdk.REAL.browsergym.experiments import AbstractAgentArgs, Agent

from .agent import BrowserCUAConfig, MiniSkydiveBrowserCUAAgent


class REALMiniSkydiveAgent(Agent):
    """BrowserGym / REAL Bench wrapper around `MiniSkydiveBrowserCUAAgent`."""

    def __init__(self, agent_cfg: BrowserCUAConfig) -> None:
        super().__init__()
        subsets = (
            ["chat", "bid", "coord", "nav", "tab", "infeas"]
            if agent_cfg.use_extended_actions
            else ["chat", "bid", "infeas"]
        )
        self.action_set = HighLevelActionSet(
            subsets=subsets,
            strict=False,
            multiaction=agent_cfg.use_multiaction,
            demo_mode="off",
        )
        self.engine = MiniSkydiveBrowserCUAAgent(agent_cfg)

    def get_action(self, obs: dict) -> tuple[str, dict]:
        return self.engine.act(obs)

    def close(self) -> None:
        self.engine.close()
        super().close()


@dataclasses.dataclass
class REALMiniSkydiveAgentArgs(AbstractAgentArgs):
    """Module-level picklable agent args required by `agisdk.REAL.harness`."""

    agent_name: str = "MiniSkydiveBrowserCUA"
    model_name: str = "deepseek-v4-flash"
    cfg_dict: dict[str, Any] = field(default_factory=dict)

    def make_agent(self) -> Agent:
        return REALMiniSkydiveAgent(BrowserCUAConfig(**self.cfg_dict))


def create_real_agent_args(
    cfg: BrowserCUAConfig,
    *,
    agent_name: str = "MiniSkydiveBrowserCUA",
) -> REALMiniSkydiveAgentArgs:
    return REALMiniSkydiveAgentArgs(
        agent_name=agent_name,
        model_name=cfg.s1_model,
        cfg_dict=dataclasses.asdict(cfg),
    )
