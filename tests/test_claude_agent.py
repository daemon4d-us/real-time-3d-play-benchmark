"""The Claude agent against a fake client: no network, no credentials."""

import json
from types import SimpleNamespace

import numpy as np

from rt3d_bench.agents.claude import SCHEMA, ClaudeAgent
from rt3d_bench.core import Observation


class FakeClient:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        stop = "end_turn" if isinstance(reply, (dict, str)) else reply[0]
        text = json.dumps(reply) if isinstance(reply, dict) else str(reply)
        return SimpleNamespace(
            stop_reason=stop,
            content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=50),
        )


def obs(instruction="Pick up the green armor.", t=0.0):
    return Observation(np.zeros((480, 640, 3), np.uint8), instruction, 0, t)


def user_text(call):
    return " ".join(b["text"] for b in call["messages"][0]["content"] if b["type"] == "text")


def images(call):
    return [b for b in call["messages"][0]["content"] if b["type"] == "image"]


def test_reply_becomes_an_action():
    client = FakeClient({"buttons": ["forward", "use"], "turn": 400, "repeat": 99, "note": "go"})
    agent = ClaudeAgent(client=client)
    agent.reset(0)
    a = agent.act(obs())
    assert a.buttons == {"forward", "use"}
    assert a.turn == 180 and a.repeat == 20  # clamped to the legal range
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5" and agent.name == "claude-opus-5-5"
    assert call["output_config"]["format"]["schema"] == SCHEMA
    assert "Pick up the green armor." in user_text(call)


def test_control_condition_sends_no_instruction_text():
    client = FakeClient({"buttons": [], "turn": 0, "repeat": 1, "note": "wait"})
    agent = ClaudeAgent(client=client)
    agent.reset(0)
    agent.act(obs(instruction=None))
    assert "No instruction was given." in user_text(client.calls[0])
    assert agent.episode_stats()["invalid_decisions"] == 0  # standing still on purpose is valid


def test_later_calls_carry_the_previous_frame_and_notes():
    step = {"buttons": ["forward"], "turn": 0, "repeat": 4, "note": "heading for the door"}
    client = FakeClient(step, step)
    agent = ClaudeAgent(client=client)
    agent.reset(0)
    agent.act(obs())
    agent.act(obs(t=0.2))
    assert len(images(client.calls[0])) == 1 and len(images(client.calls[1])) == 2
    assert "heading for the door" in user_text(client.calls[1])
    assert agent.episode_stats()["input_tokens"] == 2000


def test_refusal_and_bad_json_become_counted_noops():
    client = FakeClient(
        ("refusal",), "not json", {"buttons": ["jump"], "turn": 0, "repeat": 1, "note": ""}
    )
    agent = ClaudeAgent(client=client)
    agent.reset(0)
    for _ in range(3):
        assert agent.act(obs()).buttons == frozenset()
    assert agent.episode_stats()["invalid_decisions"] == 3


def test_reset_clears_memory_between_episodes():
    step = {"buttons": [], "turn": 0, "repeat": 1, "note": "old note"}
    client = FakeClient(step, step)
    agent = ClaudeAgent(client=client)
    agent.reset(0)
    agent.act(obs())
    agent.reset(1)
    agent.act(obs())
    assert len(images(client.calls[1])) == 1 and "old note" not in user_text(client.calls[1])
