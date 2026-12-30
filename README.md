# Bluff

**Can an AI tell when you’re bluffing, and does knowing help it win?**

Play a two-player card game against Pranjol, then inspect how remembered behavior changes a decision under hidden information.

[![Python CI](https://github.com/Prajwal-k-tech/bluff/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Prajwal-k-tech/bluff/actions/workflows/ci.yml)
[**Play Bluff**](https://bluff-study.vercel.app/) · [**Replay a decision with memory on and off**](results/memory_replay.md) · [**Solve a forced win**](results/m10_puzzle.md)

## The surprising result

In two separate synthetic studies, an opponent model predicted challenges more accurately, yet a policy using its forecasts won less often after opponents switched strategies.

| Endpoint | Identities | Effect (95% CI) | Protocol verdict |
| --- | ---: | ---: | --- |
| Adjusted challenge Brier difference | 81 | -0.1048 [-0.1117, -0.0978] | PASS |
| Post-switch win-rate difference | 81 | -4.63 pp [-7.72, -1.39] | FAIL |

Lower Brier is better. Higher win rate is better. The studies used different panels. These results describe specific research policies and do not measure human performance or the live demo.

[Inspect calibration and methodology](results/forecast_and_decision.md) · [Follow the experiments](results/README.md) · [Project status](STATUS.md)

Reproduce the table from published synthetic summaries with Python 3.12.

```bash
python -m experiments.replay_forecast_and_decision --check
```

**[Run the opponent model](results/latent_calls.md)** · Replay every prediction from synthetic observations with standard-library Python.

## A one-minute tour

1. [Choose whether to challenge](results/decision_lab.md) with the same bluff probability at different stakes.
2. [See a decision flip](results/memory_replay.md) when Pranjol learns how often its own bluff might get called.
3. [Compare equally experienced agents](results/mixed_memory.md) on matched deals against mixed strategies.

## How the research works

```mermaid
flowchart LR
    A[Legal player view] --> B[Card constraints]
    A --> C[Opponent memory]
    B --> D[Bluff and challenge forecasts]
    C --> D
    D --> E[Play, pass or challenge]
    E --> F[Game engine]
    F --> A
    F --> G[Paired evaluation]
```

The public checkout includes the original game implementation and research replays. The hosted game and the newer research engine are versioned separately. The replays verify aggregate inference. They do not regenerate every underlying game.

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

This command checks that the tournament runner works. Neural entries may fall back when a checkpoint is missing. See [`docs/`](docs/) for the rules, agent descriptions, training notes, and deployment setup.

## Repository map

| Path | Contents |
|---|---|
| `cards.py`, `game.py` | Cards and game state transitions |
| `bots/` | Agent implementations |
| `nn/` | Neural policy and training code |
| `analysis/` | Game logs and evaluation summaries |
| `server.py`, `frontend/` | Web application |
| `docs/` | Project documentation |
