# Real-time 3D play benchmark

An automatically scored benchmark for AI agents that follow text instructions
while playing real-time 3D games from pixels.

Agents that play 3D games from pixels are improving quickly, but most
evaluation is still qualitative: researchers watch gameplay videos. This
project gives fast local policies and frontier vision-language models the same
tasks, scored from game state, in both a synchronous and a real-time track.

Status: ViZDoom + Freedoom MVP. 8 tasks on MAP01, 2 evaluation tracks,
scripted and random baselines, and a Claude agent for the synchronous track.
No Unity racer yet.

## Quick start

```bash
uv sync
uv run rt3d validate                      # scripted bot must solve every task
uv run rt3d run --agent random --seeds 50 --workers 8
uv run rt3d run --agent random --seeds 50 --workers 8 --track realtime --latency 0.5
uv run rt3d report results/*.jsonl
uv run rt3d record doom.map01.nav.open_door --out door.gif
uv run pytest
```

ViZDoom runs headless; no display is needed.

## How it works

A **task** is a start state, a text instruction, a time limit and a success
check written against game state (`tasks/vizdoom/*.yaml`). No model judges
outcomes.

Each task runs on N seeds, twice per seed: once **with the instruction** and
once with **no instruction** from the same start state. A seed fixes the spawn
jitter and the game's random numbers, so an episode is reproducible from
(task, seed, actions).

**Steerability** is the headline metric: success with the instruction minus
success without it. An agent that ignores text scores 0 however well it plays.

Two **tracks**:

- **Synchronous.** The game waits for the agent.
- **Real-time.** The game advances at 20 Hz while the agent thinks. An action
  that took *d* seconds lands `ceil(20 d) - 1` steps late, and the previous
  action repeats meanwhile. This runs on a virtual clock (thinking time is
  measured, then the game is advanced by the steps that would have passed), so
  results are deterministic and fast agents run faster than real time.
  `--latency` replaces measured time with a fixed value.

The **latency penalty** is real-time success divided by synchronous success.

## Running a model

Sign in with Anthropic's `ant` CLI, or set an API key. To install the CLI
(needs Go; on macOS, `brew install anthropics/tap/ant` also works):

```bash
go install github.com/anthropics/anthropic-cli/v2/cmd/ant@latest
```

This `ant` is not Apache Ant. If `ant auth login` answers `Buildfile: build.xml
does not exist!`, the Java build tool is first on your `PATH`: call the new one
by its full path, `$(go env GOPATH)/bin/ant`.

```bash
ant auth login                # or: export ANTHROPIC_API_KEY=...
uv run rt3d run --agent claude --only open_door --seeds 2    # small paid smoke test
uv run rt3d run --agent claude:claude-sonnet-5-5 --seeds 50  # another model
```

`--agent claude` uses `claude-opus-5-5` at low effort. Each decision is one API
call with the previous and current frame, the instruction and the model's last
5 actions and notes; the model answers with one action held for up to 1 s. The
run prints total tokens used, and each episode's tokens are in the result file.

Runs call a paid API. A 20 s episode is roughly 40 to 100 calls, and a full run
is 8 tasks x 50 seeds x 2 conditions = 800 episodes, so start with `--only` and
a few seeds and read the token line before scaling up. Keep `--workers` low to
stay inside API rate limits.

To watch a model think, record an episode. Each frame is shown next to the
action, the model's note and a summary of its reasoning, and the video pauses at
every decision so the text can be read:

```bash
uv run rt3d record doom.map01.nav.open_door --agent claude --out door.mp4
```

Use a `.gif` name for a GIF; `.mp4` needs `ffmpeg`. `--pause` sets how long each
decision is held, and `--no-instruction` records the control condition. A
recording is one paid episode.

Refusal fallbacks are off on purpose, so a score always belongs to the model
named in the results. A refused or malformed decision counts as a no-op and is
reported as `invalid_decisions`.

## Writing an agent

An agent sees pixels and the instruction, nothing else:

```python
from rt3d_bench import Action, Observation


class MyAgent:
    name = "my-agent"

    def reset(self, seed: int) -> None: ...

    def act(self, obs: Observation) -> Action:
        # obs.frame: (480, 640, 3) uint8 RGB; obs.instruction: str or None
        return Action.of("forward", "attack", turn=5.0, repeat=4)
```

Run it with `rt3d run --agent my_package.my_module:MyAgent`.

Buttons: `forward backward left right turn_left turn_right attack use speed
next_weapon prev_weapon`. `turn` is degrees, positive is clockwise, applied once at the start of the
action however long `repeat` holds the buttons.
`done=True` says the agent has finished: it stands still for the rest of the
episode and is not asked again.
`repeat` holds the action for up to 20 steps (1 s) before the agent is asked
again, which keeps API-model runs affordable.

## Writing a task

```yaml
- id: doom.map01.object.green_armor
  family: object                 # navigation | object | agent | restraint | multi_step
  instruction: Pick up the green armor.
  time_limit_s: 20
  start: {map: MAP01, x: 800, y: -144, angle: 0, jitter: {pos: 12, angle: 20}}
  success: {pickup: {object: GreenArmor, near: [1088, 368]}}
  oracle:                        # script for the reference bot
    - goto: [800, 200]
    - goto: [1088, 368]
```

Checks are listed in `src/rt3d_bench/checks.py`. Restraint tasks set
`hold: true` and a `fail` check: they succeed when the time limit passes with
no violation.

`rt3d validate` enforces 2 rules on every task: the scripted bot solves it, and
standing still does not.

## Layout

```
src/rt3d_bench/
  core.py              Action, Observation, Snapshot (privileged state), Agent
  checks.py            success and failure checks
  tasks.py             task schema and YAML loader
  envs/vizdoom_env.py  ViZDoom + Freedoom environment
  runner.py            synchronous and real-time episode loops, parallel runs
  metrics.py           success, steerability, latency penalty, confidence intervals
  agents/              random, forward, noop baselines, the scripted bot, Claude
  video.py             episode recordings with the agent's reasoning beside the frame
  cli.py               rt3d run | report | validate | record
tasks/vizdoom/         task definitions
```

## Team

The project is led by Dmitrii Sidorenko through Creative Captains CA LLC.
15+ years building game backends and cloud platforms:

- Game backends at EA (Battlefield Mobile) and Rovio, plus the cloud backend
  for the shooter Project Odessa
- CTO and co-founder of Quadcom Interactive: grew engineering from 2 to 30 and
  shipped 3 mobile games in 1 year
- Engineering Manager, Cloud Services at Network Optix: raised cloud uptime
  from 94.25% to 99.86%, moved all services to Kubernetes, and started the Load
  Testing team, which cut release rollbacks from 30% to 5%
- Computer vision and real-time video work (video encoding, CV model
  fine-tuning, multi-camera tracking); Stanford Visual Computing Graduate
  Certificate; M.S. in Computer Engineering, Bauman Moscow State Technical
  University
