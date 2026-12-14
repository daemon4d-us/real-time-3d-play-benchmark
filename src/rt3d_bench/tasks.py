"""Task definitions: a start state, an instruction, a time limit and state checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from rt3d_bench.checks import build_check

FAMILIES = {"navigation", "object", "agent", "restraint", "multi_step"}


@dataclass(frozen=True)
class Task:
    id: str
    env: str
    family: str
    instruction: str
    time_limit_s: float
    start: dict[str, Any]  # env-specific: map, x, y, angle, jitter
    success: dict[str, Any] | None = None
    fail: dict[str, Any] | None = None
    # hold tasks (restraint) succeed when the time limit passes with no failure
    hold: bool = False
    oracle: list[dict[str, Any]] = field(default_factory=list)  # script for the reference bot

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"{self.id}: unknown family {self.family!r}")
        if not self.hold and self.success is None:
            raise ValueError(f"{self.id}: needs `success` unless `hold: true`")
        for spec in (self.success, self.fail):
            if spec is not None:
                build_check(spec)  # fail early on bad specs


def load_tasks(path: str | Path) -> list[Task]:
    """Load every task from a YAML file or a directory of YAML files."""
    path = Path(path)
    files = sorted(path.rglob("*.yaml")) if path.is_dir() else [path]
    tasks: list[Task] = []
    for f in files:
        doc = yaml.safe_load(f.read_text())
        defaults = doc.get("defaults", {})
        for raw in doc["tasks"]:
            merged = {**defaults, **raw}
            merged["start"] = {**defaults.get("start", {}), **raw.get("start", {})}
            tasks.append(Task(**merged))
    ids = [t.id for t in tasks]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate task ids: {sorted(dupes)}")
    return tasks
