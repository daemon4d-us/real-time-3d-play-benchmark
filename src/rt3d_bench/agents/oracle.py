"""Scripted reference bot. It reads privileged game state and follows the
`oracle` script in the task definition, so it shows a task is solvable and
gives a stable score for regression checks. It is not an agent under test.

Script ops:
    goto: [x, y]                          run to a point (presses use when blocked)
    attack: {object: Zombieman, kills: 1} aim at the nearest one and fire
    use: 0.5                              hold use for this many seconds
    wait: 2.0                             stand still
"""

from __future__ import annotations

import math

from rt3d_bench.core import NOOP, Action, Observation


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class OracleAgent:
    name = "oracle"
    privileged = True

    def bind(self, env) -> None:
        self.env = env

    def reset(self, seed: int) -> None:
        self.ops = list(self.env.task.oracle)
        self.i = 0
        self.t0: float | None = None
        self.kills0: int | None = None
        self.dead_ids: set[int] = set()
        self.target: int | None = None
        self.prev: tuple[float, float] | None = None
        self.stuck = 0

    def _aim(self, s, x: float, y: float) -> tuple[float, float]:
        """Clockwise turn (deg, capped) toward a point, and the remaining error."""
        diff = _wrap(math.degrees(math.atan2(y - s.y, x - s.x)) - s.angle)
        return -max(-20.0, min(20.0, diff)), abs(diff)

    def act(self, obs: Observation) -> Action:
        s = self.env.snapshot()
        while self.i < len(self.ops):
            ((op, arg),) = self.ops[self.i].items()
            if op == "goto":
                if math.hypot(arg[0] - s.x, arg[1] - s.y) > 24:
                    turn, err = self._aim(s, *arg)
                    if err >= 35:
                        return Action(turn=turn)
                    # Blocked while running forward usually means a closed door: press use.
                    moved = self.prev is None or math.hypot(s.x - self.prev[0], s.y - self.prev[1])
                    self.stuck = self.stuck + 1 if moved is not True and moved < 1 else 0
                    self.prev = (s.x, s.y)
                    return Action.of(
                        "forward", *(["use"] if self.stuck % 8 == 4 else []), turn=turn
                    )
            elif op == "attack":
                if self.kills0 is None:
                    self.kills0 = s.kills
                if s.kills - self.kills0 - len(self.dead_ids) > 0 and self.target is not None:
                    self.dead_ids.add(self.target)  # the one we were shooting went down
                    self.target = None
                if len(self.dead_ids) < int(arg.get("kills", 1)):
                    cands = [
                        (math.hypot(x - s.x, y - s.y), i, x, y)
                        for i, (n, x, y) in s.objects.items()
                        if n == arg["object"] and i not in self.dead_ids
                    ]
                    if not cands:
                        return NOOP
                    _, self.target, x, y = min(cands)
                    turn, err = self._aim(s, x, y)
                    return Action.of("attack", turn=turn) if err < 4 else Action(turn=turn)
                self.kills0 = None
                self.dead_ids, self.target = set(), None
            elif op in ("use", "wait"):
                if self.t0 is None:
                    self.t0 = obs.time_s
                if obs.time_s - self.t0 < float(arg):
                    return Action.of("use") if op == "use" else NOOP
                self.t0 = None
            else:
                raise ValueError(f"unknown oracle op {op!r}")
            self.i += 1
        return NOOP
