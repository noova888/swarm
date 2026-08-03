# 01 — Subnet 124 (Swarm) Overview

## What it is

**Swarm** is an open benchmark for autonomous drone navigation, run as **Bittensor Subnet 124**.
It is positioned as "Kaggle for drone flight policies": every model competes on equal footing across
1,000 procedurally-generated worlds, with on-chain TAO emissions as the prize and a real-world
deployment story (the open-source **Langostino** drone — ROS2, Raspberry Pi, INAV, 3D-printed).

- Website: https://swarm124.com  ·  Leaderboard: https://swarm124.com/benchmark
- GitHub: https://github.com/swarm-subnet/swarm  ·  Discord: https://discord.gg/8dPqPDw7GC
- Real drone: https://github.com/swarm-subnet/Langostino

## The task each model must solve

| | |
|---|---|
| **Input** | `depth`: 128×128×1 normalized depth image (0.5–20 m) + `state`: vector with position, velocity, orientation, angular rates, action history, normalized altitude, and a **noisy search-area direction** (goal ± 5–20 m horizontal, ± 3 m vertical) |
| **Output** | 5D action `[dir_x, dir_y, dir_z, speed, yaw]` — dir components [-1,1], speed [0,1], yaw [-1,1]→[-π,π] |
| **Objective** | Fly to a landing platform and touch down within **60 s** |
| **Constraints** | Max velocity 3.0 m/s · max yaw rate 3.141 rad/s · 50 Hz sim (dt=1/50) |
| **No** | GPS, prebuilt map, waypoints, or obstacle coordinates |

The drone is given only an *approximate* goal direction and must use its depth sensor to **search**
the area and find the actual pad. The time score budgets this search (see below).

## Environments (6 types, equal 1/6 weight)

| Type | Name | Notes |
|------|------|-------|
| 1 | 🏙️ City | dense streets, buildings, intersections; can have a moving pad (25%) |
| 2 | 🌄 Open | no obstacles, high goals (4–14 m); moving pad common (80%) |
| 3 | ⛰️ Mountain | procedural terrain, long distances (65–100 m); moving pad 25% |
| 4 | 🏘️ Village | snow-roofed buildings / streets; moving pad 25% |
| 5 | 🏭 Warehouse | indoor, racks/cranes, 12 m ceiling; **always static** pad |
| 6 | 🌲 Forest | 4 seasonal modes (normal/autumn/snow/dead) × 3 densities; **always static**, tighter safety (0.6 m) |

Each epoch generates **1,000 unique seeds**. Moving platforms move in circular/linear/figure-8
patterns; contact (no stable hold) counts as success for those.

## Scoring

```
score = 0.45 × success + 0.45 × time + 0.10 × safety        # clamped to [0,1]
```

| Term | Weight | Detail |
|------|--------|--------|
| **Success** | 0.45 | 1.0 on valid landing, else 0.0 |
| **Time** | 0.45 | 1.0 if within a **search-aware target time**, decays linearly to 0.0 at the 60 s horizon |
| **Safety** | 0.10 | 1.0 if min clearance ≥ safe distance (1.0 m default, 0.6 m forest); 0.0 at ≤ 0.2 m; linear between |

- **Collision → 0.01** total (a "grace" floor for legitimate models). A failed/non-landed legit run also floors at 0.01.
- **Target time is per-seed and search-aware**: it budgets travel to the goal **plus** the expected
  time to sweep the GPS search disk **plus** ~2 s to land. So a wider search area does not make a
  perfect time score impossible — but a slow/wandering search loses the time term.
- **Final ranking = average score across all 1,000 seeds.** Consistency beats lucky runs.

### Landing requirements (static pads — hold 0.5 s stable)
- vertical velocity ≤ 0.5 m/s · horizontal velocity ≤ 0.6 m/s (rel. to pad) · tilt ≤ 15°

## How miners earn — King of the Hill

Emissions are **not** winner-take-all-forever. The last **10 champions** of the current code version
share emissions, each weighted by **how much it moved the frontier when crowned**:

```
gain  = log( max(1 − prev, 0.01) / max(1 − score, 0.01) )      # ≥ 0
share = gain / (sum of gains over the 10 kings in the window)
```

- New champion enters at rank 00, everyone shifts down, oldest rotates out (stops earning).
- The first king of a version takes 100% until challenged.
- **Dynamic crowning floor** — a challenger must beat the champion by:
  - `0.015` while champion ≤ 0.35 (anti-noise)
  - decaying to `0.005` as champion → 1.0 (every point near the top is hard-won)
- Pass/fail is always **stake-weighted consensus across validators**, at screening (200 seeds) and
  at full crowning (800 seeds). The log form is "staging-proof" (splitting gains across hotkeys
  yields the same total credit).
- A dead king's repo (deleted/unreachable) is dropped and its share redistributed.
- Burn is currently **OFF** (`BURN_EMISSIONS=False`, `BURN_FRACTION=0.0` since v4.0.3.1.0).

Full spec: `docs/king_of_the_hill.md`. Backend exposes `/kings/active` and `/kings/diagnostics`.

## Epochs

- Seeds rotate every **7 days** (Monday 16:00 UTC). Anchor: 2026-03-30 16:00 UTC.
- Each validator independently generates its own 1,000 seeds via `random.SystemRandom()` — no shared
  secret. Per-epoch seeds are published on swarm124.com for transparency.
- A ~1.5 h freeze (`EPOCH_FREEZE_SECONDS=5400`) before each epoch end pauses new evaluations.
- A **new code release starts a fresh 10-king window** (maps/scoring change); a same-version weekly
  re-eval keeps the window and just refreshes scores.

## Submission mechanics (one-shot)

- **One model per hotkey, lifetime.** Later commitments from the same hotkey are ignored; to try
  again you must register a **new hotkey**.
- You commit a **public GitHub URL** on-chain; validators download `submission.zip` directly.
- Repo README must be a **byte-exact** copy of `swarm/templates/README.md` (SHA-256 enforced).
- Submission ≤ **50 MiB compressed**. `requirements.txt` restricted to a package whitelist
  (torch, stable-baselines3, onnx/onnxruntime, numpy, scipy, opencv, etc.).
- Front-run protection: keep repo private → commit URL on-chain → wait for finalization → make public.
