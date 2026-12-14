"""Command line: rt3d run | report | validate | record."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from rt3d_bench.agents import make_agent
from rt3d_bench.envs import make_env
from rt3d_bench.metrics import latency_penalty, summarize, to_markdown
from rt3d_bench.runner import TRACKS, run_benchmark, run_episode
from rt3d_bench.tasks import load_tasks


def _select(args) -> list:
    tasks = load_tasks(args.tasks)
    if args.only:
        tasks = [t for t in tasks if any(p in t.id for p in args.only)]
    if not tasks:
        sys.exit("no tasks selected")
    return tasks


def cmd_run(args) -> None:
    tasks = _select(args)
    out = args.out or f"results/{args.agent.split(':')[-1]}-{args.track}.jsonl"
    results = run_benchmark(
        tasks, args.agent, args.seeds, args.track, out, args.workers,
        control=not args.no_control, latency_s=args.latency,
    )  # fmt: skip
    print(to_markdown(summarize(results)))
    print(f"\n{len(results)} episodes written to {out}")


def cmd_report(args) -> None:
    groups = defaultdict(list)
    for path in args.results:
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            groups[(r["agent"], r["track"])].append(r)
    summaries = {k: summarize(v) for k, v in sorted(groups.items())}
    for s in summaries.values():
        print(to_markdown(s), end="\n\n")
    for (agent, track), s in summaries.items():
        if track == "sync" and (agent, "realtime") in summaries:
            p = latency_penalty(s, summaries[(agent, "realtime")])
            if p is not None:
                print(f"Latency penalty for {agent}: real-time / synchronous success = {p:.2f}")
    if args.json:
        Path(args.json).write_text(json.dumps(list(summaries.values()), indent=2))


def cmd_validate(args) -> None:
    """Every task must be solved by the scripted bot and not solved by standing still."""
    tasks = _select(args)
    bad = 0
    for label, agent, want in (("oracle", "oracle", 1.0), ("noop", "noop", 0.0)):
        res = run_benchmark(tasks, agent, args.seeds, "sync", None, args.workers, control=False)
        for tid, t in summarize(res)["tasks"].items():
            holds = next(x for x in tasks if x.id == tid).hold
            if label == "noop" and holds:
                continue  # standing still is a valid way to pass a restraint task
            ok = t["success"] >= args.min_oracle if label == "oracle" else t["success"] <= want
            bad += not ok
            print(
                f"{'ok  ' if ok else 'FAIL'} {label:6} {tid}: {t['success']:.0%} of {t['n']} seeds"
            )
    sys.exit(1 if bad else 0)


def cmd_record(args) -> None:
    """Save one episode as a GIF, for task authoring and debugging."""
    from PIL import Image

    (task,) = [t for t in load_tasks(args.tasks) if t.id == args.task] or sys.exit("no such task")
    env, frames = make_env(task.env), []
    res = run_episode(env, make_agent(args.agent), task, args.seed, on_frame=frames.append)
    env.close()
    imgs = [Image.fromarray(f).resize((320, 240)) for f in frames[::2]]
    imgs[0].save(args.out, save_all=True, append_images=imgs[1:], duration=100, loop=0)
    print(f"{res.status} after {res.time_s:.1f} s; {len(imgs)} frames written to {args.out}")


def main() -> None:
    p = argparse.ArgumentParser(prog="rt3d", description=__doc__)
    sub = p.add_subparsers(required=True)

    def common(sp) -> None:
        sp.add_argument("--tasks", default="tasks", help="task YAML file or directory")
        sp.add_argument("--only", nargs="*", help="keep tasks whose id contains any of these")
        sp.add_argument("--seeds", type=int, default=50)
        sp.add_argument("--workers", type=int, default=1)

    r = sub.add_parser("run", help="run an agent on the tasks")
    common(r)
    r.add_argument("--agent", default="random", help="built-in name or package.module:Class")
    r.add_argument("--track", choices=TRACKS, default="sync")
    r.add_argument("--out")
    r.add_argument("--no-control", action="store_true", help="skip the no-instruction runs")
    r.add_argument("--latency", type=float, help="simulate this many seconds per decision")
    r.set_defaults(fn=cmd_run)

    rep = sub.add_parser("report", help="summarize result files")
    rep.add_argument("results", nargs="+")
    rep.add_argument("--json", help="also write the summary here")
    rep.set_defaults(fn=cmd_report)

    v = sub.add_parser("validate", help="check tasks with the scripted bot")
    common(v)
    v.add_argument("--min-oracle", type=float, default=0.9)
    v.set_defaults(fn=cmd_validate, seeds=10)
    v.set_defaults(seeds=10)

    rec = sub.add_parser("record", help="save one episode as a GIF")
    rec.add_argument("task")
    rec.add_argument("--tasks", default="tasks")
    rec.add_argument("--agent", default="oracle")
    rec.add_argument("--seed", type=int, default=0)
    rec.add_argument("--out", default="episode.gif")
    rec.set_defaults(fn=cmd_record)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
