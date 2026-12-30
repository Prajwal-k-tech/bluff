# Bluff

**Can an AI tell when you’re bluffing, and does knowing help it win?**

Bluff is a two-player imperfect-information card game and a research project
on the link between opponent forecasts and decisions.

[![Python CI](https://github.com/Prajwal-k-tech/bluff/actions/workflows/ci.yml/badge.svg?branch=recruiter%2Fforecast-and-decision)](https://github.com/Prajwal-k-tech/bluff/actions/workflows/ci.yml)

[Play the hosted demo](https://bluff-study.vercel.app/) · [Would you call?](results/decision_lab.md) · [Can you force a win?](results/m10_puzzle.md) · [Project status](STATUS.md)

**[Replay the same decision with memory on and off](results/memory_replay.md)** · See why Pranjol challenges even when the opponent looks more credible.

[Forecast vs. decision results](results/forecast_and_decision.md) compare two
frozen synthetic studies: the learner improved challenge forecasts, and the
policy that used them had a lower post-switch win rate. The report links
its inputs and reproduction command.

**How fast should a bot forget?** [Try the change detector](analysis/bluff_stream_probe.py) · [Inspect the paired intervals](results/m1_stream_probe.json). The detector adapted faster after a sudden switch but lost accuracy on stable synthetic streams. It failed the advance criterion.

[Follow-up experiment](results/m2_hazard_probe.md) · Averaging over possible change rates improved predictions over fixed decay across steady, abrupt and gradual synthetic schedules.

[Gameplay transfer test](results/m3_arena_probe.md) · Forecast gains after switches did not clear every control. The acting policy stayed fixed.

[Matched memory forks](results/m4_report.md) · Replay the same history against four opponent styles and inspect where adaptation hurts.

[Shared memory experiment](results/m5_report.md) · See how a response in one context updates forecasts in another.

[Learning from a bluff you never challenge](results/opening_overlap.md) · A label-free opening model and its paired gameplay test. [Matched-memory follow-up](results/mixed_memory.md).

## What is in this repository

- **Game engine:** card, hand, turn, challenge, draw, and terminal-state logic in `cards.py` and `game.py`.
- **Agent prototypes:** random, honest, card-counting, Bayesian, neural-policy, and hybrid bots under `bots/`.
- **Training and analysis:** PPO training code in `nn/` and game logging and summary scripts in `analysis/`.
- **Tournament runner:** `test_bots.py` runs bot matchups and can write a game log.
- **Web interface:** a FastAPI/WebSocket server and a Next.js client in `server.py` and `frontend/`.

## Status and scope

This is an active project and research prototype. The public branch contains implementation and experiment tooling, but does not establish that an agent is stronger than human players, solves the full game, or reliably adapts to real people. No peer-reviewed paper is included in this repository snapshot. Results should be accompanied by the code, configuration, and artifacts used to produce them.

## Run a local game

Use Python 3.12. The pinned CPU environment was verified on Linux x86-64.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-ci.txt
python -m pytest -q --ignore=tests/e2e
```

Start a local terminal game:

```bash
python main.py
```

Choose a specific baseline with:

```bash
python main.py --bot bayesian
```

Run a small bot tournament with:

```bash
python test_bots.py --games 20 --seed 20261005
```

The tournament runner is an experiment script; this command is not a benchmark or evidence of agent strength. See [`docs/`](docs/) for the rules, agent descriptions, training notes, and deployment setup.

## Repository map

| Path | Contents |
|---|---|
| `cards.py`, `game.py` | Cards and game state transitions |
| `bots/` | Agent implementations |
| `nn/` | Neural policy and training code |
| `analysis/` | Game logs and evaluation summaries |
| `server.py`, `frontend/` | Web application |
| `docs/` | Project documentation |
