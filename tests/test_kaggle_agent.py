"""The Kaggle agent with the SDK call replaced: no network, no credentials."""

import numpy as np

from rt3d_bench.agents.kaggle import KaggleAgent
from rt3d_bench.core import Observation

USAGE = {"input_tokens": 1000, "output_tokens": 50, "cost_nanodollars": 7, "backend_latency_ms": 9}


class FakeAgent(KaggleAgent):
    def __init__(self, *replies):
        super().__init__(llm=None)
        self.replies, self.calls = list(replies), []

    def _ask(self, parts):
        self.calls.append(parts)
        return self.replies.pop(0), USAGE


def obs(instruction="Open the door.", t=0.0):
    return Observation(np.zeros((480, 640, 3), np.uint8), instruction, 0, t)


def frames(call):
    return [p for p in call if not isinstance(p, str)]


def test_fenced_json_reply_becomes_an_action():
    agent = FakeAgent(
        '```json\n{"buttons": ["forward"], "turn": -400, "repeat": 99, "note": "go"}\n```'
    )
    agent.reset(0)
    a = agent.act(obs())
    assert a.buttons == {"forward"} and a.turn == -180 and a.repeat == 20
    assert "Open the door." in agent.calls[0][-1] and "JSON" in agent.calls[0][-1]
    assert agent.episode_stats()["invalid_decisions"] == 0


def test_later_calls_carry_the_previous_frame_and_notes_and_sum_usage():
    step = '{"buttons": [], "turn": 0, "repeat": 1, "note": "watching the door"}'
    agent = FakeAgent(step, step)
    agent.reset(0)
    agent.act(obs())
    agent.act(obs(t=0.1))
    assert len(frames(agent.calls[0])) == 1 and len(frames(agent.calls[1])) == 2
    assert "watching the door" in agent.calls[1][-1]
    stats = agent.episode_stats()
    assert stats["input_tokens"] == 2000 and stats["cost_nanodollars"] == 14


def test_unusable_replies_become_counted_noops():
    agent = FakeAgent(
        "I can't help with that.", '{"buttons": ["jump"], "turn": 0, "repeat": 1, "note": ""}'
    )
    agent.reset(0)
    for _ in range(2):
        assert agent.act(obs(instruction=None)).buttons == frozenset()
    assert "No instruction was given." in agent.calls[0][-1]
    assert agent.episode_stats()["invalid_decisions"] == 2


def test_done_reply_becomes_a_final_stand_still_action():
    agent = FakeAgent(
        '{"buttons": ["forward"], "turn": 9, "repeat": 5, "done": true, "note": "in"}'
    )
    agent.reset(0)
    a = agent.act(obs())
    assert a.done and not a.buttons and a.turn == 0
    assert agent.thought.startswith("Done")
