"""ViZDoom + Freedoom environment.

The game always runs in ViZDoom's synchronous PLAYER mode, so episodes are
deterministic given (task, seed, actions). The real-time track is produced by
the runner, which decides how many steps pass while the agent is thinking.
"""

from __future__ import annotations

import math
import os
import zlib
from dataclasses import replace

import numpy as np
import vizdoom as vzd

from rt3d_bench.checks import Check, build_check
from rt3d_bench.core import Action, Observation, Snapshot
from rt3d_bench.tasks import Task

TICRATE = 35  # Doom's fixed simulation rate
_SPAWN_FREEZE_TICS = 10
# A monster death counts as the player's kill if the player dealt damage this recently.
_KILL_CREDIT_TICS = 5

_BUTTONS = {
    "forward": vzd.Button.MOVE_FORWARD,
    "backward": vzd.Button.MOVE_BACKWARD,
    "left": vzd.Button.MOVE_LEFT,
    "right": vzd.Button.MOVE_RIGHT,
    "turn_left": vzd.Button.TURN_LEFT,
    "turn_right": vzd.Button.TURN_RIGHT,
    "attack": vzd.Button.ATTACK,
    "use": vzd.Button.USE,
    "speed": vzd.Button.SPEED,
    "next_weapon": vzd.Button.SELECT_NEXT_WEAPON,
    "prev_weapon": vzd.Button.SELECT_PREV_WEAPON,
}
_NAMES = list(_BUTTONS)
_GV = vzd.GameVariable
_VARS = (
    [_GV.POSITION_X, _GV.POSITION_Y, _GV.POSITION_Z, _GV.ANGLE, _GV.HEALTH, _GV.ARMOR]
    + [_GV.KILLCOUNT, _GV.ITEMCOUNT, _GV.SECRETCOUNT, _GV.SELECTED_WEAPON]
    + [getattr(_GV, f"WEAPON{i}") for i in range(10)]
    + [getattr(_GV, f"AMMO{i}") for i in range(10)]
    + [_GV.DAMAGECOUNT]
)
_RES = {
    (320, 240): vzd.ScreenResolution.RES_320X240,
    (640, 480): vzd.ScreenResolution.RES_640X480,
    (800, 600): vzd.ScreenResolution.RES_800X600,
}


def episode_seed(task_id: str, seed: int) -> int:
    """A stable per-(task, seed) integer, the same on every machine."""
    return zlib.crc32(f"{task_id}:{seed}".encode()) & 0x7FFFFFFF


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class DoomEnv:
    name = "vizdoom"

    def __init__(
        self, step_hz: float = 20.0, resolution: tuple[int, int] = (640, 480), skill: int = 3
    ):
        self.step_hz = step_hz
        self._skill = skill
        self._resolution = resolution
        self._game: vzd.DoomGame | None = None
        self._map: str | None = None
        self.task: Task | None = None

    # -- lifecycle ---------------------------------------------------------

    def _start_game(self, wad: str, doom_map: str) -> None:
        if self._game is not None:
            self._game.close()
        g = vzd.DoomGame()
        g.set_doom_game_path(os.path.join(os.path.dirname(vzd.__file__), wad))
        g.set_doom_map(doom_map)
        g.set_doom_skill(self._skill)
        g.set_window_visible(False)
        g.set_mode(vzd.Mode.PLAYER)
        g.set_screen_resolution(_RES[self._resolution])
        g.set_screen_format(vzd.ScreenFormat.RGB24)
        g.set_render_hud(True)
        g.set_objects_info_enabled(True)
        g.set_available_buttons(list(_BUTTONS.values()) + [vzd.Button.TURN_LEFT_RIGHT_DELTA])
        g.set_available_game_variables(_VARS)
        g.set_episode_timeout(0)  # the harness owns the time limit
        g.init()
        self._game, self._map = g, (wad, doom_map)

    def close(self) -> None:
        if self._game is not None:
            self._game.close()
            self._game = None

    # -- episode -----------------------------------------------------------

    def reset(self, task: Task, seed: int, instructed: bool = True) -> Observation:
        start = task.start
        wad, doom_map = start.get("wad", "freedoom2.wad"), start["map"]
        if self._map != (wad, doom_map):
            self._start_game(wad, doom_map)
        g = self._game
        eseed = episode_seed(task.id, seed)
        g.set_seed(eseed)
        g.new_episode()
        # The engine ignores input for the first few tics after a spawn; skip them
        # so the agent's first action counts.
        g.make_action(self._vec(Action()), _SPAWN_FREEZE_TICS)

        # Seeded spawn jitter around the authored start pose.
        rng = np.random.default_rng(eseed)
        jitter = start.get("jitter", {})
        jp, ja = float(jitter.get("pos", 0)), float(jitter.get("angle", 0))
        if "x" in start:
            x = start["x"] + rng.uniform(-jp, jp)
            y = start["y"] + rng.uniform(-jp, jp)
            g.send_game_command(f"warp {x:.1f} {y:.1f}")
            g.make_action(self._vec(Action()), 1)
        if "angle" in start:
            target = start["angle"] + rng.uniform(-ja, ja)
            for _ in range(4):
                diff = _wrap(target - g.get_game_variable(_GV.ANGLE))
                if abs(diff) < 0.2:
                    break
                g.make_action(self._vec(Action(turn=-diff)), 1)  # positive turn = clockwise

        self.task = task
        self._instruction = task.instruction if instructed else None
        self._tics = self._steps = 0
        self._shots = self._kills = 0
        self._ammo = self._deaths = self._damage = None
        self._damage_tic = -(10**9)
        self._last: Snapshot | None = None
        self._limit = round(task.time_limit_s * TICRATE)
        self.status: str | None = None
        self._start = self._read()
        self._success: Check | None = build_check(task.success) if task.success else None
        self._fail: Check | None = build_check(task.fail) if task.fail else None
        for c in (self._success, self._fail):
            if c is not None:
                c.bind(self._start)
        return self._obs()

    def step(self, action: Action) -> tuple[Observation, str | None]:
        """Advance one harness step (1/step_hz s). Returns the observation and the
        episode status: None while running, else success / timeout / fail:<reason>."""
        if self.status is not None:
            raise RuntimeError("episode is over; call reset()")
        # 35 tics/s does not divide evenly into steps, so spread tics evenly.
        per = TICRATE / self.step_hz
        n = math.floor((self._steps + 1) * per) - math.floor(self._steps * per)
        self._steps += 1
        for i in range(n):
            self._game.make_action(self._vec(action if i == 0 else replace(action, turn=0.0)), 1)
            self._tics += 1
            self.status = self._judge(self._read())
            if self.status is not None:
                break
        return self._obs(), self.status

    def snapshot(self) -> Snapshot:
        return self._last

    @property
    def time_s(self) -> float:
        return self._tics / TICRATE

    # -- internals ---------------------------------------------------------

    def _vec(self, a: Action) -> list[float]:
        return [1.0 if n in a.buttons else 0.0 for n in _NAMES] + [float(a.turn)]

    def _read(self) -> Snapshot:
        g = self._game
        st = g.get_state()
        if st is None:  # the episode ended inside the engine: the player died
            self._last = replace(self._last, tic=self._tics, dead=True, health=0.0)
            return self._last
        v = st.game_variables
        ammo = v[20:30]
        if self._ammo is not None:
            self._shots += int(np.clip(self._ammo - ammo, 0, None).sum())
        self._ammo = ammo
        # KILLCOUNT counts every monster death, including monsters killed by each
        # other, so credit the player only for deaths that follow their own damage.
        deaths, damage = int(v[6]), float(v[30])
        if self._deaths is not None:
            if damage > self._damage:
                self._damage_tic = self._tics
            if self._tics - self._damage_tic <= _KILL_CREDIT_TICS:
                self._kills += deaths - self._deaths
        self._deaths, self._damage = deaths, damage
        self._frame = st.screen_buffer
        self._last = Snapshot(
            tic=self._tics,
            x=float(v[0]), y=float(v[1]), z=float(v[2]), angle=float(v[3]),
            health=float(v[4]), armor=float(v[5]), dead=g.is_player_dead(),
            kills=self._kills, items=int(v[7]), secrets=int(v[8]), selected_weapon=int(v[9]),
            weapons=tuple(bool(w) for w in v[10:20]),
            shots_fired=self._shots,
            objects={o.id: (o.name, o.position_x, o.position_y) for o in st.objects},
        )  # fmt: skip
        return self._last

    def _judge(self, s: Snapshot) -> str | None:
        if s.dead:
            return "fail:dead"
        if self._fail is not None and self._fail.update(s):
            return "fail:violation"
        ok = self._success.update(s) if self._success is not None else True
        if ok and not self.task.hold:
            return "success"
        if self._tics >= self._limit:
            return "success" if (self.task.hold and ok) else "timeout"
        return None

    def _obs(self) -> Observation:
        return Observation(self._frame, self._instruction, self._steps, self.time_s)
