# Swarm / Subnet 124 — Research Reports

> ⚠️ Para el estado actual, experimentos, accesos y conclusiones lee primero **[`../../AGENTS.md`](../../AGENTS.md)** (documento maestro). Estos reports son el research de fondo (subnet y campeón).

Research compiled 2026-06-24 from: the local repository, [swarm124.com](https://swarm124.com),
the live benchmark dashboard, and the current champion's downloaded `submission.zip`.

Goal context: evaluating **mining** SN124 (building a competing drone-navigation model).

## Index

| File | What's in it |
|------|--------------|
| [01_subnet_overview.md](01_subnet_overview.md) | What SN124 is, the task, scoring, King-of-the-Hill emissions, epochs |
| [02_champion_model_analysis.md](02_champion_model_analysis.md) | Deep-dive of the current champion's actual code/architecture |
| [03_competitive_state.md](03_competitive_state.md) | Live leaderboard, validators, per-env scores, the incoming threat |
| [04_codebase_architecture.md](04_codebase_architecture.md) | Repo layout, key files, dev/benchmark workflow |
| [05_mining_strategy.md](05_mining_strategy.md) | Concrete plan to beat the champion |

## TL;DR

- SN124 ("Swarm") is an **open benchmark + Bittensor subnet** where miners compete to train the
  best autonomous drone-navigation policy. Depth image + state in → 5D velocity command out.
- **The champion is NOT an end-to-end RL model** — it's a hand-engineered finite-state machine
  wrapping two small perception nets. The repo's PPO reference path is effectively a decoy.
- Current champion: **UID 69, score 0.5108**. A challenger (**UID 48, 0.5759**) is mid-benchmark
  and will likely dethrone it within days.
- Weakest environments (most headroom): **village (0.396)**, warehouse (0.470), forest (0.490).
- **One model per hotkey, lifetime** — submissions are one-shot; benchmark exhaustively first.

> Note: live on-chain market data (TAO price, market cap, metagraph emissions) could not be pulled —
> the bittensor MCP server was missing its module and the taostats API was unauthenticated at the
> time of research. All competitive numbers below come from the public dashboard.
