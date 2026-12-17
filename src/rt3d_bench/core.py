"""Types shared by every environment: actions, observations, privileged state, agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

# The action vocabulary. Environments map these names to their own controls and
# ignore names they do not support.
BUTTONS = (
    "forward",
    "backward",
    "left",  # strafe
    "right",
    "turn_left",
    "turn_right",
    "attack",
    "use",
    "speed",
    "next_weapon",
    "prev_weapon",
)

MAX_REPEAT = 20  # an action can be held for at most 1 s at 20 Hz


@dataclass(frozen=True)
class Action:
    """One decision. `turn` is degrees, positive = clockwise (right). The runner applies
    it once, on the first step of the action; `env.step` applies whatever it is given."""

    buttons: frozenset[str] = frozenset()
    turn: float = 0.0
    repeat: int = 1  # hold for this many steps before the agent is asked again
    # The agent has finished: it stands still and is not asked again this episode.
    done: bool = False

    def __post_init__(self) -> None:
        unknown = set(self.buttons) - set(BUTTONS)
        if unknown:
            raise ValueError(f"unknown buttons: {sorted(unknown)}")
        object.__setattr__(self, "buttons", frozenset(self.buttons))
        object.__setattr__(self, "repeat", max(1, min(int(self.repeat), MAX_REPEAT)))

    @staticmethod
    def of(*buttons: str, turn: float = 0.0, repeat: int = 1, done: bool = False) -> Action:
        return Action(frozenset(buttons), turn, repeat, done)


NOOP = Action()


@dataclass(frozen=True)
class Observation:
    """What an agent is allowed to see: pixels and the instruction, nothing else."""

    frame: np.ndarray  # (H, W, 3) uint8 RGB
    instruction: str | None  # None in the no-instruction control condition
    step: int
    time_s: float  # game time since the start state


@dataclass(frozen=True)
class Snapshot:
    """Privileged game state. Scorers and scripted bots read it; agents under test do not."""

    tic: int
    x: float
    y: float
    z: float
    angle: float  # degrees, 0 = east, counter-clockwise
    health: float
    armor: float
    dead: bool
    kills: int  # monsters killed by the player (not by other monsters or barrels they set off)
    items: int
    secrets: int
    selected_weapon: int
    weapons: tuple[bool, ...]  # by slot 0..9
    shots_fired: int  # ammo spent since the start state
    objects: dict[int, tuple[str, float, float]] = field(default_factory=dict)  # id -> name, x, y


class Agent(Protocol):
    """An agent under test. Set `privileged = True` only for scripted reference bots."""

    name: str

    def reset(self, seed: int) -> None: ...

    def act(self, obs: Observation) -> Action: ...
