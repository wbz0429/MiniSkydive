"""Skydive-WebBench: 30-Task Orthogonal Browser-CUA Diagnostic Suite.

5 orthogonal capability axes x 6 tasks = 30 tasks (24 deterministic self-hosted full-stack
web tasks + 6 live public-web multi-hop tasks), 100% programmatically verified with zero
LLM-judge variance and zero overlap with external benchmarks (REAL Bench / BU Bench).
"""
from .server import WebBenchServer
from .tasks import AXES, TASKS, TaskSpec, verify_task

__all__ = ["AXES", "TASKS", "TaskSpec", "WebBenchServer", "verify_task"]
