# Real-time 3D play benchmark: Kaggle Benchmark Fund proposal

Dec 14, 2026 · @Dmitrii

## Summary

We propose an open, automatically scored benchmark that measures whether AI agents can follow text instructions while playing real-time 3D games. It covers 2 genres at launch: first-person navigation and combat (ViZDoom with Freedoom assets) and racing (a custom Unity racer owned and released by Creative Captains CA LLC).

Every task starts from a fixed save state, success is read directly from game state, and each task runs across 50+ seeds. Models are scored in 2 tracks: a synchronous track where the game waits for the model, and a real-time track at 20 Hz where slow models miss frames. The gap between the 2 tracks is itself a headline result.

The benchmark fills a gap Kaggle Game Arena does not yet cover: real-time, pixel-based 3D play with language steering.

## Problem and motivation

Agents that play 3D games from pixels are improving quickly, but nobody can measure them at scale. Most evaluation is still qualitative: researchers watch gameplay videos.

The clearest recent example is [Learning to play: A Multimodal Agent for 3D Game-Play](https://arxiv.org/abs/2510.16774) (Yue et al., Player2, Oct 2025). The authors train a text-conditioned policy on about 7,000 hours of labeled gameplay plus 16,000 hours of IDM-labeled video, running at 20 Hz on 1 RTX 5090. Their own limitations section names the problem this proposal solves:

- **Instrumenting games is expensive,** so evaluation across many games is mostly qualitative.
- **Their 2 instrumented in-house games gave noisy results,** where small model or data changes swung scores a lot.
- **Text conditioning was tested with 5 trials per condition** from hand-set Doom and Quake save points (for example, "pick up the shotgun" succeeded 5/5 times versus 1/5 with no instruction).
- **Offline metrics misled them.** Models with good validation loss failed in live play because of causal confusion and train/inference mismatches.

Frontier VLMs have the opposite problem. They read instructions well but cannot control games in real time; VideoGameBench reports that none finish the first level of Quake. There is no shared yardstick that compares both families of agents on the same tasks.

## Environments

The benchmark launches with 2 open environments and adds a 3rd with grant funding. All assets are free to redistribute, so anyone can rerun the full benchmark.

| Environment | Genre | Why it is included | Status |
| --- | --- | --- | --- |
| ViZDoom + Freedoom | First-person navigation and combat | Existing Python API, save states, headless Linux; overlaps with the Doom scenes used by Player2 | MVP, weeks 1 to 3 |
| Unity racer (Creative Captains) | Racing | Fully owned and released by us; synchronous stepping, procedural tracks, scripted opponents | Prototype, weeks 2 to 6 |
| LibreQuake | First-person exploration and puzzles | Longer-horizon objectives (buttons, bridges, keys) | Grant phase |

**Unity racer design.** The racer is built to give agents real choices, not just "drive fast":

- **Branching tracks** with forks, shortcuts, a pit lane and pickups
- **Scripted opponents** in distinct colors, for instructions like "overtake the red car"
- **Spline-based procedural generator** with seeds, so a hidden pool of tracks forms the test set
- **Visual randomization** of time of day, weather, textures and camera field of view
- **State API** that exposes checkpoints, lap time, off-track time, collisions and instruction success
- **Agent bridge** through Unity ML-Agents (Python gym-style interface, parallel environments, side channel for instructions)
- **Linux headless builds** with offscreen GPU rendering, packaged as containers

A cross-engine transfer test is optional: the same track layout is rebuilt in both Unity and Roblox to show whether skill carries across engines.

## Tasks, tracks and scoring

Each task is a save state, a text instruction, a time limit and a success check written against game state. No VLM judges outcomes, so scoring is cheap, objective and reproducible.

**Task families.** The launch set targets 100+ tasks; the MVP ships about 30.

| Family | ViZDoom example | Unity racer example |
| --- | --- | --- |
| Navigation | "Go through the red-cross door" | "Take the left fork" |
| Object interaction | "Pick up the shotgun" | "Collect the boost pads" |
| Agent interaction | "Clear the room of enemies" | "Overtake the red car" |
| Restraint | "Stay in this room" | "Stay behind the leader" |
| Multi-step | "Find the key, then open the door" | "Pit this lap, then finish the race" |
| No instruction (control) | Same save state, no text | Same save state, no text |

**2 evaluation tracks:**

1. **Synchronous track.** The game pauses until the agent returns an action. Frontier VLMs are evaluated here through Kaggle's model lineup, with latency removed. This measures decision quality.
2. **Real-time track.** The game runs at 20 Hz regardless of the agent. Late actions are dropped and the previous action repeats. Locally run policies such as Pixels2Play compete here. This measures usable control.

The same model can be run in both tracks, and the score drop from synchronous to real-time is reported as a latency penalty.

**Seeds and splits.** Each task runs on 50+ seeds (spawn jitter, opponent behavior, visual randomization). Public tasks and tracks form the dev split; a hidden pool of procedurally generated levels and tracks forms the test split, refreshed each release to prevent overfitting and data leakage.

## Metrics and baselines

The leaderboard ranks agents on steerability, with success, efficiency and robustness reported beside it. All metrics come with 95% confidence intervals across seeds.

| Metric | Definition | What it catches |
| --- | --- | --- |
| Steerability | Success with the instruction minus success with no instruction, on the same save state | Agents that succeed by default behavior rather than by following text |
| Success rate | Share of seeds where the success check fires within the time limit | Basic task competence |
| Efficiency | Time to success; for racing, lap time and off-track time | Fine-grained differences between agents that both succeed |
| Latency penalty | Real-time score divided by synchronous score | Models too slow for live control |
| Generalization gap | Dev split score minus hidden test split score | Overfitting to public levels |
| Robustness | Score drop under visual randomization and an observation-shuffle test | Policies that copy previous actions instead of reading pixels (causal confusion) |

**Baselines at launch:**

- Random agent and a scripted bot per environment (floor and reference ceiling)
- 3 to 5 frontier VLMs in the synchronous track
- Pixels2Play or another open pixel policy in the real-time track, if a partner provides weights
- Human players on a subset of tasks, recorded with the same harness

## Infrastructure and long-term maintenance

The benchmark runs as a service, not a one-off script: containerized game instances scheduled on Kubernetes, with versioned releases and automated regression checks.

- **Runner.** Each environment ships as a container image (game build, agent bridge, scorer). A Kubernetes job fans out task × seed × model across GPU nodes and writes results to object storage.
- **Harness API.** 1 Python client for all environments: reset to a save state, send an instruction, step with an action, read observations and score events. The same client works locally and on the cluster.
- **Versioning.** Game builds, task definitions and scorers are pinned per release. Scores are only compared within a release; old releases stay runnable.
- **Regression checks.** Scripted bots run on every build. If their scores move, the build is blocked, so physics or rendering changes cannot silently shift the leaderboard.
- **Load tested.** The runner is load tested before each release so that a full leaderboard refresh finishes in a predictable time and cost.
- **Kaggle integration.** Results publish to a public Kaggle leaderboard; new frontier models are added on release.

## Team and partners

The project is led by Dmitrii through Creative Captains CA LLC, which owns and releases the Unity environment.

**Dmitrii, project lead.** 15+ years building game backends and cloud platforms:

- Game backends at EA (Battlefield Mobile) and Rovio, plus the cloud backend for the shooter Project Odessa
- CTO and co-founder of Quadcom Interactive: grew engineering from 2 to 30 and shipped 3 mobile games in 1 year
- Engineering Manager, Cloud Services at Network Optix: raised cloud uptime from 94.25% to 99.86%, moved all services to Kubernetes, and started the Load Testing team, which cut release rollbacks from 30% to 5%
- Computer vision and real-time video work (video encoding, CV model fine-tuning, multi-camera tracking); Stanford Visual Computing Graduate Certificate; M.S. in Computer Engineering, Bauman Moscow State Technical University

**Potential partners** (not yet contacted):

- **Player2** (authors of Pixels2Play): baseline agent for the real-time track, and possible co-applicant. Their paper names cross-game evaluation as open work, and they plan to release their dataset for academic research.
- **Academic co-author** in imitation learning or game AI, to strengthen the metric design and publication

Open question: which additional engineers (Unity developer, ML evaluation engineer) are hired with grant funds versus contracted.

## Timeline and milestones

The application goes in at week 7, with ViZDoom results across about 20 tasks, early Unity racer results and a demo video.

*Chart: The application goes in at week 7 with results from 2 environments (pre-application timeline · 4 workstreams, 7 weeks)*

After the award, the 12-month scale-up adds the procedural track generator and hidden test pool, the real-time track, LibreQuake, human baselines, the Kubernetes runner and the public Kaggle leaderboard.

**Milestone checks before applying:**

- [ ] ViZDoom: 20 tasks with automatic success checks, run on 3 models plus random and scripted baselines
- [ ] Unity racer: 1 track with a fork and pit lane, 2 to 3 opponents, synchronous stepping, about 10 tasks
- [ ] Linux headless build running in a container
- [ ] Cost per full run measured, to size the funding ask
- [ ] Player2 contacted about a baseline or co-application

## What we ask from the fund

We ask for funding, compute and leaderboard engineering support to take the MVP to a maintained public benchmark over 12 months. Amounts are still to be set.

| Item | Use | Amount |
| --- | --- | --- |
| Talent | Unity developer, ML evaluation engineer, part-time project lead | Open |
| Data collection | Human baseline sessions, task authoring and validation | Open |
| Compute | GPU nodes for parallel runs; API credits for frontier models in the synchronous track | Open |
| Engineering support | Kaggle leaderboard integration and model onboarding | In kind |

Open question: target total and split between cash and compute, to be sized after the MVP shows cost per full leaderboard run.

## Release, licensing and risks

Everything except the hidden test split is released publicly: environment builds, harness, task definitions, scorers and baseline results.

**Licensing.** Creative Captains CA LLC keeps copyright on the Unity racer and releases code under Apache 2.0 and original assets under CC-BY 4.0. Only original or CC0 assets are used, so the Unity project source can be published, not just the builds. ViZDoom (MIT) and Freedoom (BSD-style) are already open. Unity license terms for redistributing builds are to be confirmed before release.

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Unity physics is not bit-exact across hardware | Small score differences between runs | Fixed timestep, pinned builds and GPU types, scoring over 50+ seeds with confidence intervals |
| Frontier VLMs score near zero in real time | Real-time track looks empty at launch | Synchronous track gives a meaningful spread; real-time track is reported as the frontier to close |
| Overfitting to public levels | Leaderboard stops reflecting skill | Hidden procedural test pool, refreshed each release |
| Cost of full runs grows with models and seeds | Slower leaderboard refreshes | Load-tested runner, cost per run measured in the MVP, staged rollout of new tasks |
| No partner provides a real-time pixel policy | Real-time track lacks a strong baseline | Train a small behavior-cloning baseline on human runs recorded with the harness |

## Sources

- [Learning to play: A Multimodal Agent for 3D Game-Play](https://arxiv.org/abs/2510.16774), Yue et al., Player2, Oct 2025
- [Kaggle Benchmark Fund coverage](https://emergent.sh/news/kaggle-benchmark-fund-offers-5m-new-ai), Dec 2026
- [Kaggle Game Arena announcement](https://blog.google/technology/ai/kaggle-game-arena/), Google
