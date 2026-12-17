"""Runs episodes in the two evaluation tracks and writes one JSON line per episode.

Synchronous track: the game waits for the agent. Every action lands on the
step it was computed for.

Real-time track: the game advances at step_hz regardless of the agent. This is
simulated on a virtual clock so runs stay deterministic and need no sleeping:
the time the agent spent in act() is measured, and the game is advanced by the
steps that would have passed meanwhile, repeating the previous action. An
action that took d seconds lands ceil(d * step_hz) - 1 steps late. An agent
that answers within one step period scores the same in both tracks.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from multiprocessing.util import Finalize
from pathlib import Path

import numpy as np

from rt3d_bench import __version__
from rt3d_bench.agents import make_agent
from rt3d_bench.core import NOOP
from rt3d_bench.envs import make_env
from rt3d_bench.tasks import Task

TRACKS = ("sync", "realtime")


@dataclass
class EpisodeResult:
    task: str
    family: str
    env: str
    agent: str
    track: str
    condition: str  # instructed | control
    seed: int
    success: bool
    status: str
    time_s: float  # game time when the episode ended
    steps: int
    decisions: int  # times the agent was asked for an action
    late_steps: int  # real-time track: steps that repeated a stale action
    latency_mean_s: float
    latency_p95_s: float
    agent_stats: dict = field(default_factory=dict)  # e.g. tokens used by a model agent
    version: str = __version__


def run_episode(
    env,
    agent,
    task: Task,
    seed: int,
    instructed: bool = True,
    track: str = "sync",
    latency_s: float | None = None,
    on_frame: Callable[[np.ndarray], None] | None = None,
) -> EpisodeResult:
    """Run one episode. `latency_s` replaces measured thinking time (for tests
    and for what-if analysis of a slower model)."""
    if track not in TRACKS:
        raise ValueError(f"track must be one of {TRACKS}")
    obs = env.reset(task, seed, instructed)
    if getattr(agent, "privileged", False):
        agent.bind(env)
    agent.reset(seed)
    period = 1.0 / env.step_hz
    current, status = NOOP, None
    steps = late = 0
    latencies: list[float] = []

    def advance(action) -> None:
        nonlocal obs, status, steps
        obs, status = env.step(action)
        steps += 1
        if on_frame is not None:
            on_frame(obs.frame)

    if on_frame is not None:
        on_frame(obs.frame)
    while status is None:
        t0 = time.perf_counter()
        action = agent.act(obs)
        took = time.perf_counter() - t0 if latency_s is None else latency_s
        latencies.append(took)
        if action.done:
            # The agent says it has finished: stand still until the episode ends,
            # without asking (or paying for) any more decisions.
            while status is None:
                advance(NOOP)
            break
        if track == "realtime":
            for _ in range(max(0, math.ceil(took / period) - 1)):
                if status is None:
                    advance(current)
                    late += 1
        current = action
        for _ in range(action.repeat):
            if status is None:
                advance(current)
            # `turn` is a one-off rotation at the start of the action, so held and
            # late steps keep the buttons but do not turn again.
            current = replace(current, turn=0.0)

    return EpisodeResult(
        task=task.id, family=task.family, env=task.env, agent=agent.name, track=track,
        condition="instructed" if instructed else "control", seed=seed,
        success=status == "success", status=status, time_s=round(env.time_s, 3),
        steps=steps, decisions=len(latencies), late_steps=late,
        latency_mean_s=float(np.mean(latencies)), latency_p95_s=float(np.percentile(latencies, 95)),
        agent_stats=agent.episode_stats() if hasattr(agent, "episode_stats") else {},
    )  # fmt: skip


# -- batch runs -------------------------------------------------------------

_worker: dict = {}


def _close_worker_env() -> None:
    env = _worker.pop("env", None)
    if env is not None:
        env.close()
    _worker.clear()


def _init_worker() -> None:
    # Pool workers skip atexit handlers, and a game left running outlives the
    # run and holds its output pipe open. Finalize runs when the worker exits.
    Finalize(None, _close_worker_env, exitpriority=10)


def _run_job(job: tuple) -> dict:
    task, seed, instructed, agent_spec, track, latency_s, env_kwargs = job
    key = (task.env, agent_spec, tuple(sorted(env_kwargs.items())))
    if _worker.get("key") != key:  # one env and one agent per worker process
        _close_worker_env()
        _worker.update(key=key, env=make_env(task.env, **env_kwargs), agent=make_agent(agent_spec))
    res = run_episode(_worker["env"], _worker["agent"], task, seed, instructed, track, latency_s)
    return asdict(res)


def run_benchmark(
    tasks: Iterable[Task],
    agent_spec: str,
    seeds: int,
    track: str = "sync",
    out: str | Path | None = None,
    workers: int = 1,
    control: bool = True,
    latency_s: float | None = None,
    progress: Callable[[dict, int, int], None] | None = None,
    **env_kwargs,
) -> list[dict]:
    """Run every task x seed, with the instruction and (if `control`) without it.

    `progress` is called after each episode with (result, episodes done, episodes total).
    """
    jobs = [
        (t, s, inst, agent_spec, track, latency_s, env_kwargs)
        for t in tasks
        for inst in ([True, False] if control else [True])
        for s in range(seeds)
    ]
    results: list[dict] = []

    def collect(stream) -> None:
        for r in stream:
            results.append(r)
            if progress is not None:
                progress(r, len(results), len(jobs))

    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
            # Small chunks when reporting, so lines appear as episodes finish.
            collect(pool.map(_run_job, jobs, chunksize=1 if progress else 8))
    else:
        try:
            collect(_run_job(j) for j in jobs)
        finally:
            _close_worker_env()
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
    return results
