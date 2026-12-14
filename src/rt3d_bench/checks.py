"""Success and failure checks, written against game state.

A check is built fresh for every episode from its YAML spec, bound to the start
state, then updated once per game tic. Checks may latch (a sequence remembers
which steps are done), so they are never shared between episodes.

Spec forms (each is a single-key mapping):

    reach: {box: [x0, y0, x1, y1]}          player is inside the box
    reach: {point: [x, y], radius: 48}      player is within radius of the point
    leave: {box: [...]}                     player is outside the box
    pickup: {object: Shotgun, near: [x, y]} that object no longer exists
    kills: {min: 2}                         kills since the start state
    has_weapon: 3                           weapon slot is owned
    shots_fired: {min: 1}                   ammo spent since the start state
    armor: {min: 100}
    all: [spec, ...] / any: [spec, ...]
    sequence: [spec, ...]                   each becomes true in order
"""

from __future__ import annotations

import math
from typing import Any

from rt3d_bench.core import Snapshot


class Check:
    def bind(self, start: Snapshot) -> None:
        """See the start state once, before the first update."""

    def update(self, s: Snapshot) -> bool:
        raise NotImplementedError


def _in_box(s: Snapshot, box: list[float]) -> bool:
    x0, y0, x1, y1 = box
    return min(x0, x1) <= s.x <= max(x0, x1) and min(y0, y1) <= s.y <= max(y0, y1)


class Reach(Check):
    def __init__(self, spec: dict[str, Any]):
        self.box = spec.get("box")
        self.point = spec.get("point")
        self.radius = float(spec.get("radius", 48))
        if (self.box is None) == (self.point is None):
            raise ValueError("reach needs exactly one of box / point")

    def update(self, s: Snapshot) -> bool:
        if self.box is not None:
            return _in_box(s, self.box)
        return math.hypot(s.x - self.point[0], s.y - self.point[1]) <= self.radius


class Leave(Reach):
    def update(self, s: Snapshot) -> bool:
        return not super().update(s)


class Pickup(Check):
    """True once a specific object from the start state is gone (picked up)."""

    def __init__(self, spec: dict[str, Any]):
        self.name = spec["object"]
        self.near = spec.get("near")
        self.target: int | None = None

    def bind(self, start: Snapshot) -> None:
        cands = [(i, x, y) for i, (n, x, y) in start.objects.items() if n == self.name]
        if not cands:
            raise ValueError(f"pickup: no {self.name} in the start state")
        if self.near is not None:
            cands.sort(key=lambda c: math.hypot(c[1] - self.near[0], c[2] - self.near[1]))
            if math.hypot(cands[0][1] - self.near[0], cands[0][2] - self.near[1]) > 64:
                raise ValueError(f"pickup: no {self.name} within 64 units of {self.near}")
        elif len(cands) > 1:
            raise ValueError(f"pickup: {len(cands)} {self.name} objects; add `near`")
        self.target = cands[0][0]

    def update(self, s: Snapshot) -> bool:
        return self.target not in s.objects


class Kills(Check):
    def __init__(self, spec: dict[str, Any]):
        self.min = int(spec["min"])
        self.base = 0

    def bind(self, start: Snapshot) -> None:
        self.base = start.kills

    def update(self, s: Snapshot) -> bool:
        return s.kills - self.base >= self.min


class HasWeapon(Check):
    def __init__(self, spec: int):
        self.slot = int(spec)

    def update(self, s: Snapshot) -> bool:
        return s.weapons[self.slot]


class ShotsFired(Check):
    def __init__(self, spec: dict[str, Any]):
        self.min = int(spec.get("min", 1))

    def update(self, s: Snapshot) -> bool:
        return s.shots_fired >= self.min


class Armor(Check):
    def __init__(self, spec: dict[str, Any]):
        self.min = float(spec["min"])

    def update(self, s: Snapshot) -> bool:
        return s.armor >= self.min


class _Group(Check):
    def __init__(self, spec: list[Any]):
        self.parts = [build_check(p) for p in spec]

    def bind(self, start: Snapshot) -> None:
        for p in self.parts:
            p.bind(start)


class All(_Group):
    def update(self, s: Snapshot) -> bool:
        # A list, not a generator: every part must see every tic, even after one is false.
        return all([p.update(s) for p in self.parts])  # noqa: C419


class Any_(_Group):
    def update(self, s: Snapshot) -> bool:
        return any([p.update(s) for p in self.parts])  # noqa: C419


class Sequence(_Group):
    def __init__(self, spec: list[Any]):
        super().__init__(spec)
        self.done = 0

    def update(self, s: Snapshot) -> bool:
        while self.done < len(self.parts) and self.parts[self.done].update(s):
            self.done += 1
        return self.done == len(self.parts)


CHECKS: dict[str, type[Check]] = {
    "reach": Reach,
    "leave": Leave,
    "pickup": Pickup,
    "kills": Kills,
    "has_weapon": HasWeapon,
    "shots_fired": ShotsFired,
    "armor": Armor,
    "all": All,
    "any": Any_,
    "sequence": Sequence,
}


def build_check(spec: dict[str, Any]) -> Check:
    if not isinstance(spec, dict) or len(spec) != 1:
        raise ValueError(f"a check is a single-key mapping, got: {spec!r}")
    ((kind, arg),) = spec.items()
    if kind not in CHECKS:
        raise ValueError(f"unknown check {kind!r}; known: {sorted(CHECKS)}")
    return CHECKS[kind](arg)
