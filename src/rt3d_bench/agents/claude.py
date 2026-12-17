"""Claude as an agent under test, for the synchronous track.

Each decision is one API call: the previous and current frame, the instruction,
and a short text log of recent actions. The model answers with one action as
JSON, held for `repeat` steps, so a 20 s episode costs tens of calls, not 400.

Server-side refusal fallbacks are deliberately off: a fallback would let a
different model answer, and the score must belong to the model named on the
leaderboard. A refused or unparseable decision becomes a no-op and is counted.
"""

from __future__ import annotations

from collections import deque

import anthropic

from rt3d_bench.agents.decision import (
    SCHEMA,
    SYSTEM,
    log_line,
    parse_decision,
    png_b64,
    thought_text,
    turn_text,
)
from rt3d_bench.core import NOOP, Action, Observation

__all__ = ["DEFAULT_MODEL", "SCHEMA", "SYSTEM", "ClaudeAgent"]

DEFAULT_MODEL = "claude-opus-5-5"


def _image_block(frame) -> dict:
    source = {"type": "base64", "media_type": "image/png", "data": png_b64(frame)}
    return {"type": "image", "source": source}


class ClaudeAgent:
    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "low", client=None):
        self.model = model
        self.name = model
        self.effort = effort
        # Zero-argument client: reads ANTHROPIC_API_KEY or an `ant auth login` profile.
        self.client = client or anthropic.Anthropic()
        # Recordings set this to get a readable summary of the model's reasoning.
        # It changes what is returned, not how the model thinks or what it costs.
        self.show_thinking = False

    def reset(self, seed: int) -> None:
        self.prev_frame = None
        self.log: deque[str] = deque(maxlen=5)
        self.stats = {"input_tokens": 0, "output_tokens": 0, "invalid_decisions": 0}

    def episode_stats(self) -> dict:
        return dict(self.stats)

    def _prompt(self, obs: Observation) -> list[dict]:
        content: list[dict] = []
        if self.prev_frame is not None:
            content += [{"type": "text", "text": "Previous frame:"}, _image_block(self.prev_frame)]
        content += [{"type": "text", "text": "Current frame:"}, _image_block(obs.frame)]
        content.append({"type": "text", "text": turn_text(obs, self.log)})
        return content

    def act(self, obs: Observation) -> Action:
        extra = {"thinking": {"type": "adaptive", "display": "summarized"}}
        response = self.client.messages.create(
            **(extra if self.show_thinking else {}),
            model=self.model,
            max_tokens=4000,  # includes thinking, which cannot be turned off on this model
            system=SYSTEM,
            messages=[{"role": "user", "content": self._prompt(obs)}],
            output_config={
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": SCHEMA},
            },
        )
        self.stats["input_tokens"] += response.usage.input_tokens
        self.stats["output_tokens"] += response.usage.output_tokens
        self.prev_frame = obs.frame

        action, note, valid = NOOP, f"(no valid action: {response.stop_reason})", False
        if response.stop_reason == "end_turn":
            text = next((b.text for b in response.content if b.type == "text"), "")
            if (decision := parse_decision(text)) is not None:
                (action, note), valid = decision, True
        self.stats["invalid_decisions"] += not valid
        self.log.append(log_line(obs, action, note))
        thinking = ""
        if self.show_thinking:
            thinking = "\n".join(b.thinking for b in response.content if b.type == "thinking")
        self.thought = thought_text(action, note, thinking)
        return action
