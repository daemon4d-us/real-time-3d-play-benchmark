"""End-to-end tests against the real game."""

from dataclasses import asdict
from pathlib import Path

import pytest

from rt3d_bench.agents import make_agent
from rt3d_bench.envs import make_env
from rt3d_bench.runner import run_episode
from rt3d_bench.tasks import load_tasks

TASKS = {t.id: t for t in load_tasks(Path(__file__).parent.parent / "tasks")}
DOOR = TASKS["doom.map01.nav.open_door"]


@pytest.fixture(scope="module")
def env():
    e = make_env("vizdoom")
    yield e
    e.close()


def outcome(res):
    d = asdict(res)
    return {k: d[k] for k in ("status", "time_s", "steps", "late_steps")}


def test_episodes_are_deterministic(env):
    a = run_episode(env, make_agent("random"), DOOR, seed=3)
    b = run_episode(env, make_agent("random"), DOOR, seed=3)
    assert outcome(a) == outcome(b)


def test_observation_hides_the_instruction_in_the_control_condition(env):
    assert env.reset(DOOR, 0, instructed=True).instruction == DOOR.instruction
    obs = env.reset(DOOR, 0, instructed=False)
    assert obs.instruction is None and obs.frame.shape == (480, 640, 3)


def test_seeds_jitter_the_start_pose(env):
    poses = set()
    for seed in range(3):
        env.reset(DOOR, seed)
        s = env.snapshot()
        poses.add((round(s.x), round(s.y), round(s.angle)))
        assert abs(s.x - DOOR.start["x"]) <= 25 and abs(s.y - DOOR.start["y"]) <= 25
    assert len(poses) == 3


@pytest.mark.parametrize("task", TASKS.values(), ids=lambda t: t.id)
def test_scripted_bot_solves_every_task(env, task):
    assert run_episode(env, make_agent("oracle"), task, seed=0).success


def test_time_limit_ends_the_episode(env):
    res = run_episode(env, make_agent("noop"), DOOR, seed=0)
    assert res.status == "timeout" and res.time_s == pytest.approx(DOOR.time_limit_s, abs=0.06)
    assert res.steps == pytest.approx(DOOR.time_limit_s * 20, abs=1)  # 20 Hz steps


def test_fast_agent_scores_the_same_in_both_tracks(env):
    sync = run_episode(env, make_agent("oracle"), DOOR, seed=1, track="sync")
    rt = run_episode(env, make_agent("oracle"), DOOR, seed=1, track="realtime", latency_s=0.01)
    assert rt.late_steps == 0 and outcome(sync) == outcome(rt)


def test_slow_agent_acts_on_stale_frames_in_the_realtime_track(env):
    sync = run_episode(env, make_agent("oracle"), DOOR, seed=1, track="sync", latency_s=0.5)
    rt = run_episode(env, make_agent("oracle"), DOOR, seed=1, track="realtime", latency_s=0.5)
    assert sync.success and sync.late_steps == 0  # latency is free in the synchronous track
    assert rt.late_steps == 9 * (rt.decisions - 1) + min(9, rt.steps)  # 0.5 s = 10 steps
    assert not rt.success or rt.time_s > sync.time_s
