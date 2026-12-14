"""Baseline agents and the agent loader."""

from __future__ import annotations

import importlib

from rt3d_bench.agents.baselines import ForwardAgent, NoopAgent, RandomAgent
from rt3d_bench.agents.oracle import OracleAgent

AGENTS = {"random": RandomAgent, "noop": NoopAgent, "forward": ForwardAgent, "oracle": OracleAgent}


def make_agent(spec: str):
    """Build an agent from a built-in name or a `package.module:Class` path."""
    if spec in AGENTS:
        return AGENTS[spec]()
    if ":" in spec:
        mod, cls = spec.split(":", 1)
        return getattr(importlib.import_module(mod), cls)()
    raise ValueError(f"unknown agent {spec!r}; built-ins: {sorted(AGENTS)}")
