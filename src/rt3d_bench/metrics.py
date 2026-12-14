"""Leaderboard metrics with 95% confidence intervals across seeds."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a success rate of k out of n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _boot_mean(groups: list[np.ndarray], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Bootstrap CI for the mean of per-task means, resampling seeds within each task."""
    rng = np.random.default_rng(seed)
    stats = np.zeros(n_boot)
    for g in groups:
        idx = rng.integers(0, len(g), size=(n_boot, len(g)))
        stats += g[idx].mean(axis=1)
    stats /= len(groups)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(results: list[dict]) -> dict:
    """Per-task and overall scores for one agent in one track.

    Steerability is success with the instruction minus success without it, on
    the same start state. Seeds are paired across the two conditions, so the
    interval is a paired bootstrap over seeds.
    """
    keys = {(r["agent"], r["track"]) for r in results}
    if len(keys) != 1:
        raise ValueError(f"summarize() takes one agent and one track, got {sorted(keys)}")
    by: dict = defaultdict(lambda: defaultdict(dict))
    family = {}
    times: dict = defaultdict(list)
    for r in results:
        by[r["task"]][r["condition"]][r["seed"]] = float(r["success"])
        family[r["task"]] = r["family"]
        if r["success"] and r["condition"] == "instructed":
            times[r["task"]].append(r["time_s"])

    tasks, succ_groups, steer_groups = {}, [], []
    for tid in sorted(by):
        inst, ctrl = by[tid].get("instructed", {}), by[tid].get("control", {})
        s = np.array([inst[k] for k in sorted(inst)])
        row = {
            "family": family[tid],
            "n": len(s),
            "success": float(s.mean()),
            "success_ci": wilson(int(s.sum()), len(s)),
            "time_to_success_s": float(np.median(times[tid])) if times[tid] else None,
        }
        succ_groups.append(s)
        paired = sorted(set(inst) & set(ctrl))
        if paired:
            c = np.array([ctrl[k] for k in paired])
            d = np.array([inst[k] for k in paired]) - c
            row |= {
                "control": float(c.mean()),
                "steerability": float(d.mean()),
                "steerability_ci": _boot_mean([d]),
            }
            steer_groups.append(d)
        tasks[tid] = row

    overall = {
        "tasks": len(tasks),
        "success": float(np.mean([g.mean() for g in succ_groups])),
        "success_ci": _boot_mean(succ_groups),
    }
    if steer_groups:
        overall |= {
            "steerability": float(np.mean([g.mean() for g in steer_groups])),
            "steerability_ci": _boot_mean(steer_groups),
        }
    agent, track = next(iter(keys))
    return {"agent": agent, "track": track, "overall": overall, "tasks": tasks}


def latency_penalty(sync: dict, realtime: dict) -> float | None:
    """Real-time success divided by synchronous success (1.0 = no loss)."""
    s = sync["overall"]["success"]
    return realtime["overall"]["success"] / s if s > 0 else None


def _pct(v: float | None, ci: tuple[float, float] | None = None, signed: bool = False) -> str:
    if v is None:
        return "–"
    f = "{:+.0f}" if signed else "{:.0f}"
    out = f.format(100 * v) + "%"
    if ci is not None:
        out += f" [{f.format(100 * ci[0])}, {f.format(100 * ci[1])}]"
    return out


def to_markdown(summary: dict) -> str:
    o = summary["overall"]
    lines = [
        f"### {summary['agent']} · {summary['track']} track",
        "",
        f"Overall over {o['tasks']} tasks: success {_pct(o['success'], o['success_ci'])}"
        + (
            f", steerability {_pct(o['steerability'], o['steerability_ci'], signed=True)}"
            if "steerability" in o
            else ""
        ),
        "",
        "| Task | Family | Seeds | Success | No instruction | Steerability | Time to success |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for tid, t in summary["tasks"].items():
        tts = f"{t['time_to_success_s']:.1f} s" if t["time_to_success_s"] is not None else "–"
        lines.append(
            f"| {tid} | {t['family']} | {t['n']} | {_pct(t['success'], t['success_ci'])} "
            f"| {_pct(t.get('control'))} "
            f"| {_pct(t.get('steerability'), t.get('steerability_ci'), signed=True)} | {tts} |"
        )
    return "\n".join(lines)
