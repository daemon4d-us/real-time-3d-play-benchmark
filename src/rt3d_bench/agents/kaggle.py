"""A model served by Kaggle Benchmarks as an agent under test, for the synchronous track.

Same decision loop as the Claude agent: one model call per decision, with the
previous and current frame, the instruction and the last few notes. The call
goes through the `kaggle_benchmarks` SDK, so the model is whichever one Kaggle
hands to the task.

Every decision runs in its own chat. The SDK keeps a conversation by default,
and an episode's worth of screenshots would otherwise be resent on every call.

The action schema is not enforced by the API here (support varies by model), so
the format is asked for in the prompt. An unparseable reply becomes a counted no-op.
"""

from __future__ import annotations

from collections import deque

from rt3d_bench.agents.decision import (
    JSON_FORMAT,
    SYSTEM,
    log_line,
    parse_decision,
    png_b64,
    thought_text,
    turn_text,
)
from rt3d_bench.core import NOOP, Action, Observation


class KaggleAgent:
    def __init__(self, llm, reasoning: str | None = "low"):
        self.llm = llm
        self.name = getattr(llm, "name", None) or "kaggle-llm"
        self.reasoning = reasoning

    def reset(self, seed: int) -> None:
        self.prev_frame = None
        self.log: deque[str] = deque(maxlen=5)
        self.stats = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_nanodollars": 0,
            "backend_latency_ms": 0,
            "invalid_decisions": 0,
        }

    def episode_stats(self) -> dict:
        return dict(self.stats)

    def _ask(self, parts: list) -> tuple[str, dict]:
        """Send text parts and frames (arrays) as one request; return the reply and its usage."""
        import kaggle_benchmarks as kbench
        from kaggle_benchmarks.content_types import images

        with kbench.chats.new("decision", system_instructions=SYSTEM) as chat:
            for part in parts[:-1]:
                kbench.user.send(
                    part if isinstance(part, str) else images.from_base64(png_b64(part), "png")
                )
            reply = self.llm.prompt(parts[-1], reasoning=self.reasoning)
            u = chat.usage
        usage = {
            "input_tokens": u.input_tokens or 0,
            "output_tokens": u.output_tokens or 0,
            "cost_nanodollars": u.total_cost_nanodollars or 0,
            "backend_latency_ms": u.total_backend_latency_ms or 0,
        }
        return str(reply), usage

    def act(self, obs: Observation) -> Action:
        parts: list = []
        if self.prev_frame is not None:
            parts += ["Previous frame:", self.prev_frame]
        parts += ["Current frame:", obs.frame, f"{turn_text(obs, self.log)}\n\n{JSON_FORMAT}"]
        reply, usage = self._ask(parts)
        for k, v in usage.items():
            self.stats[k] += v
        self.prev_frame = obs.frame

        decision = parse_decision(reply)
        action, note = decision or (NOOP, "(no valid action)")
        self.stats["invalid_decisions"] += decision is None
        self.log.append(log_line(obs, action, note))
        self.thought = thought_text(action, note)
        return action
