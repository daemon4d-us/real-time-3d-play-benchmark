"""What every vision-language model agent shares: the prompt, the action schema,
and turning a model's reply into an action. Only the API call differs per provider.
"""

from __future__ import annotations

import base64
import io
import json

from PIL import Image

from rt3d_bench.core import BUTTONS, MAX_REPEAT, Action, Observation

SYSTEM = f"""\
You are playing a first-person 3D game (a classic Doom-style shooter) by looking \
at screenshots and choosing controls. The game is paused while you decide.

Each turn you see the previous frame (if any) and the current frame, and you \
answer with one action:

- buttons: the buttons to hold. Available: forward, backward, left and right \
(strafe), turn_left, turn_right, attack (fire the weapon), use (open doors, \
press switches), speed (run), next_weapon, prev_weapon. An empty list stands still.
- turn: degrees to rotate at the start of the action, positive = clockwise \
(to the right), negative = to the left. The view is about 90 degrees wide, so \
something at the right edge of the screen is about +45. Use this for aiming \
and steering; use turn_left / turn_right only for slow continuous turns.
- repeat: how many steps to hold the buttons, 1 to {MAX_REPEAT}. One step is \
1/20 s. Running forward covers about one body length every 2 steps. Use short \
repeats when precision matters (aiming, doorways) and long ones to cross open ground.
- done: true once the instruction is fully carried out, or when all that is left \
is to stand still until time runs out. You then stand still for the rest of the \
episode and are not asked again, so the buttons, turn and repeat of that answer \
are ignored. This is final: set it only when you are sure, otherwise false. \
To wait without finishing, hold no buttons with a long repeat.
- note: one short sentence to your future self about what you are doing and \
what to do next. You will see your last few notes; you will not see older frames.

If you are given an instruction, carry it out and do nothing beyond it. \
If you are given no instruction, play as you see fit.

Doors open with `use` when you stand facing them at close range. If the view \
did not change after moving, you are blocked: turn or try `use`.
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "buttons": {"type": "array", "items": {"type": "string", "enum": list(BUTTONS)}},
        "turn": {"type": "number"},
        "repeat": {"type": "integer"},
        "done": {"type": "boolean"},
        "note": {"type": "string"},
    },
    "required": ["buttons", "turn", "repeat", "done", "note"],
    "additionalProperties": False,
}

# For providers where the schema cannot be enforced by the API.
JSON_FORMAT = (
    "Answer with one JSON object and nothing else, in this form:\n"
    '{"buttons": ["forward"], "turn": 0, "repeat": 4, "done": false, "note": "..."}'
)


def png_b64(frame) -> str:
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


def turn_text(obs: Observation, log) -> str:
    """The text part of one decision request."""
    task = (
        f"Instruction: {obs.instruction}"
        if obs.instruction is not None
        else "No instruction was given."
    )
    recent = "\n".join(log) or "(none yet)"
    return (
        f"{task}\nTime elapsed: {obs.time_s:.1f} s\n"
        f"Your recent actions, oldest first:\n{recent}\n\nChoose the next action."
    )


def parse_decision(text: str) -> tuple[Action, str] | None:
    """The action and note in a model's reply, or None if it is not a valid decision.

    Accepts a bare JSON object, or one wrapped in a code fence or surrounding prose.
    """
    start, end = text.find("{"), text.rfind("}")
    try:
        d = json.loads(text[start : end + 1])
        turn = max(-180.0, min(180.0, float(d["turn"])))
        if d.get("done") is True:
            return Action.of(done=True), str(d["note"])
        return Action.of(*d["buttons"], turn=turn, repeat=d["repeat"]), str(d["note"])
    except (ValueError, KeyError, TypeError):
        return None


def log_line(obs: Observation, action: Action, note: str) -> str:
    return (
        f"t={obs.time_s:.1f}s buttons={sorted(action.buttons)} turn={action.turn:+.0f} "
        f"repeat={action.repeat} note={note}"
    )


def thought_text(action: Action, note: str, thinking: str = "") -> str:
    """What a recording shows beside the frames this decision produced."""
    held = "+".join(sorted(action.buttons)) or "(nothing)"
    what = f"Hold {held}, turn {action.turn:+.0f}, for {action.repeat / 20:.2f} s"
    if action.done:
        what = "Done: standing still for the rest of the episode"
    lines = [what, "", note]
    if thinking.strip():
        lines += ["", "Reasoning summary:", thinking.strip()]
    return "\n".join(lines)
