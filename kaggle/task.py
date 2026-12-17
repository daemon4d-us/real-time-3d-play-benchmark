"""Kaggle Benchmarks task: a model plays ViZDoom tasks through the rt3d_bench harness.

Kaggle takes one Python file per task, so `build.py` writes a copy of this file
with the harness and the task definitions embedded in BUNDLE. Run unbuilt, it
uses the harness installed in the current environment and the repo's tasks.

    uv run python kaggle/build.py                      # writes kaggle/dist/rt3d_doom_smoke.py
    kaggle benchmarks tasks push rt3d-doom-smoke -f kaggle/dist/rt3d_doom_smoke.py --wait
"""

import base64
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import asdict
from pathlib import Path

BUNDLE = ""  # base64 zip of src/rt3d_bench and tasks/, filled in by build.py

ONLY = "open_door"  # run tasks whose id contains this; "" runs all
SEEDS = 2
CONTROL = False  # also run each seed without the instruction; the score becomes steerability

if BUNDLE:
    _root = Path(tempfile.mkdtemp(prefix="rt3d_"))
    zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE))).extractall(_root)
    sys.path.insert(0, str(_root / "src"))
    TASKS_DIR = _root / "tasks"
else:
    TASKS_DIR = Path(globals().get("__file__", "kaggle/task.py")).resolve().parent.parent / "tasks"

try:
    import vizdoom  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "vizdoom"])

import kaggle_benchmarks as kbench

from rt3d_bench.agents.kaggle import KaggleAgent
from rt3d_bench.envs import make_env
from rt3d_bench.metrics import summarize, to_markdown
from rt3d_bench.runner import run_episode
from rt3d_bench.tasks import load_tasks


@kbench.task(
    name="rt3d-doom-smoke",
    description="Follow a text instruction in a Doom-style 3D game from screenshots. "
    "Score: share of episodes solved, checked against game state.",
)
def rt3d_doom_smoke(llm) -> float:
    tasks = [t for t in load_tasks(TASKS_DIR) if ONLY in t.id]
    env, agent, results = make_env("vizdoom"), KaggleAgent(llm), []
    try:
        for task in tasks:
            for instructed in [True, False] if CONTROL else [True]:
                for seed in range(SEEDS):
                    r = asdict(run_episode(env, agent, task, seed, instructed))
                    results.append(r)
                    print(json.dumps(r), flush=True)
    finally:
        env.close()
    Path("rt3d_results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    summary = summarize(results)
    print(to_markdown(summary))
    return summary["overall"]["steerability" if CONTROL else "success"]


rt3d_doom_smoke.run(kbench.llm)
