"""Environments. Each one implements reset / step / snapshot for a game."""

from __future__ import annotations


def make_env(name: str, **kwargs):
    if name == "vizdoom":
        from rt3d_bench.envs.vizdoom_env import DoomEnv

        return DoomEnv(**kwargs)
    raise ValueError(f"unknown env {name!r}")
