"""Floor baselines that look at nothing."""

from __future__ import annotations

import numpy as np

from rt3d_bench.core import NOOP, Action, Observation

_MOVES = ["forward", "backward", "left", "right", "turn_left", "turn_right", "attack", "use"]


class NoopAgent:
    name = "noop"

    def reset(self, seed: int) -> None:
        pass

    def act(self, obs: Observation) -> Action:
        return NOOP


class RandomAgent:
    """Presses each button independently with p = 0.25 and holds the choice for 0.2 s."""

    name = "random"

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs: Observation) -> Action:
        pressed = [b for b in _MOVES if self.rng.random() < 0.25]
        return Action.of(*pressed, repeat=4)


class ForwardAgent:
    """Runs forward with random turns. A slightly stronger floor for navigation."""

    name = "forward"

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs: Observation) -> Action:
        return Action.of("forward", turn=float(self.rng.normal(0, 32)), repeat=4)
