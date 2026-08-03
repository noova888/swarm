# 04 — Codebase Architecture & Dev Workflow

> Based on `ARCHITECTURE.md`, `docs/`, and the source tree of this repo.

## Purpose

This repo has two responsibilities:
1. **Benchmark** — run drone-navigation evaluation across procedurally generated worlds.
2. **Validator** — evaluate submitted miner models (Docker-sandboxed) and score/weight them.

Design intent: thin public facades over focused `*_parts/` implementation packages; map-family
boundaries; typed runtime config; core sim must not depend on CLI/backend.

## Top-level layout

```
swarm/            main package
  benchmark/      benchmark orchestration (engine.py facade + engine_parts/)
  validator/      validator workflow + scoring
    reward.py     ← THE scoring function (flight_reward)
    forward.py    validator forward loop
    docker/       sandboxed model execution (docker_evaluator_parts/)
    task_gen.py   per-seed task generation
  core/           simulation + map generators
    moving_drone.py   main drone sim environment
    maps/{city,open,village,mountain,forest,warehouse}/   map families
    *_generator_parts/                                    large generators
  config/runtime.py   env-backed runtime settings
  constants.py        ← ALL tunables (physics, scoring weights, distributions, timings)
  protocol.py         MapTask / PolicyRef / PolicySynapse dataclasses
  submission_template/  the miner agent template (drone_agent.py etc.)
  templates/README.md   the hash-locked README miners must copy
neurons/          miner.py (submit), validator.py (run validator)
RL/               train_RL.py (PPO reference), test_RL.py
scripts/          ops + tooling (bench_full_eval, visualize_map, miner/, validator/)
tests/            ~70 test files (pytest; --run-e2e for sim/Docker/forward)
docs/             miner.md, validator.md, king_of_the_hill.md, CLI_readme.md, roadmap.md, pitches/
```

## Files that matter most for a miner

| File | Why |
|------|-----|
| `swarm/submission_template/drone_agent.py` | The interface you implement (`DroneFlightController`: `__init__`, `act`, `reset`) |
| `swarm/validator/reward.py` | Exact scoring math (`flight_reward`, `_calculate_target_time`, `_calculate_safety_term`) |
| `swarm/constants.py` | Every tunable: env distributions, distance/height ranges, safety distances, timing budgets, screening template |
| `swarm/validator/task_gen.py` | How seeds become `MapTask`s (used by `RL/train_RL.py`) |
| `swarm/core/moving_drone.py` + `swarm/core/maps/*` | The simulator and the 6 map families you're scored on |
| `docs/miner.md` | The authoritative miner guide |
| `RL/train_RL.py` | Reference PPO training loop (a starting point — not the winning approach; see report 02) |

## Observation / action interface (from the template + docs)

- **observation** = dict: `depth` `(128,128,1)` normalized [0,1], `state` `(N,)` (pos, rpy, vel, ang
  vel, action history, normalized altitude, search-area vector). Champion observed N=141.
- **action** = `np.array([dir_x, dir_y, dir_z, speed, yaw])`, dir∈[-1,1], speed∈[0,1], yaw∈[-1,1].
- Per-step inference budget is tight: ~0.5 s fallback per `act()` (first step 2 s grace for warmup),
  RPC hard caps and strikes per seed. Keep inference CPU-fast.

## CLI workflow (`pip install -e .`, then `swarm <cmd>`)

```bash
swarm doctor                                              # check env readiness (python, docker, deps)
swarm champion                                            # download the current champion model
swarm model test    --source my_agent/                   # validate source folder
swarm model package --source my_agent/                   # → Submission/submission.zip
swarm model verify  --model Submission/submission.zip    # structure/size/compliance
swarm benchmark     --model Submission/submission.zip --workers 4        # full local benchmark
swarm benchmark     --model Submission/submission.zip --seeds-per-group 1 # quick smoke test
swarm report                                             # view results
```

Validators run 1,000 seeds (200 screening + 800 full); `--seeds-per-group` controls local seeds/env.

## Install (miner)

```bash
git clone https://github.com/swarm-subnet/swarm && cd swarm
./scripts/miner/install_dependencies.sh
./scripts/miner/setup.sh
source miner_env/bin/activate
pip install -e .
```

## Submit (one-shot)

```bash
python neurons/miner.py --netuid 124 --subtensor.network finney \
  --wallet.name my_cold --wallet.hotkey my_hot \
  --github_url "https://github.com/YOUR_USER/YOUR_REPO"
```

Repo must contain the byte-exact `swarm/templates/README.md` + your `submission.zip`. Miner submits
and exits — no need to stay online. One model per hotkey for life.

## Testing

- `pytest` — fast default suite (~70 test files).
- `pytest --run-e2e` (or `SWARM_RUN_E2E=1 pytest`) — sim/Docker/forward-loop e2e.

## Versioning

- `swarm/__init__.py` → `__version__` (local: `4.0.3.2.0`). First 3 components key protocol/spec
  compatibility and define the benchmark version (a new version resets the king window).
