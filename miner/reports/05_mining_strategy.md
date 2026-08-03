# 05 — Mining Strategy: How to Beat the Champion

> Synthesis of reports 01–04. Goal: build a model that clears the crowning floor and takes a king seat.

## The real target

- Reigning champion: **0.5108** (UID 69).
- But a challenger (**UID 48, 0.5759**) is mid-benchmark and likely to be crowned first.
- **Plan against ≈ 0.58+**, with the dynamic floor (~0.005–0.015) on top.
- It's **one-shot per hotkey** — you commit once, lifetime. Benchmark to convergence locally first.

## Core insight (do not skip)

The winning solution is **not** end-to-end RL. It's a **classical FSM + small perception NNs**
(see report 02). A fresh PPO policy will not reach 0.58 in one shot. The highest-expected-value path:

> **Fork the champion's architecture** (it's MIT-licensed, fully readable in its `submission.zip`)
> and improve its weak spots — rather than training a new policy from scratch.

## Where the points are (flat 1/6 average → weakest envs dominate)

| Env | Champion | Headroom | Priority |
|-----|----------|----------|----------|
| 🏘️ village | 0.396 | **highest** | 1 |
| 🏭 warehouse | 0.470 | high | 2 |
| 🌲 forest | 0.490 | high | 3 |
| ⛰️ mountain | 0.508 | medium | 4 |
| 🌄 open | 0.598 | low | — |
| 🏙️ city | 0.607 | low | — |

Lifting village 0.40→0.60 and warehouse/forest by ~0.07 each adds **~0.05 to the average by itself** —
roughly the size of the entire gap to the current champion.

## Highest-leverage levers (in order)

1. **Time term is 45% and search-aware.** The champion uses a *fixed* 9-vector spiral search. An
   env-aware, faster, less-redundant search directly recovers time score on every seed where it
   currently wanders. Biggest single lever after raw success.
2. **Success in the weak envs.** Village/warehouse failures are almost certainly search + landing in
   tight, cluttered space. Retraining the **goal detector (`model.pt`)** on hard-env depth and tuning
   obstacle-avoidance margins (`_pick_ctx` clearances) for indoor/dense scenes is the core work.
3. **Safety is only 10% but collisions floor the seed to 0.01.** Consistency across 1,000 seeds
   matters far more than peak performance. Tighten avoidance in forest (0.6 m safe distance) so dense
   trees don't zero out runs.
4. **Moving platforms** (open 80%, city/mountain/village 25%). The champion already tracks them; verify
   your changes don't regress the tracking landing path.
5. **Inference must stay CPU-fast** (~0.5 s/step budget, hard caps + strikes). Keep nets small (the
   champion's avoidance ONNX is ~320 KB; goal detector ~19 MB) and ORT/CPU-friendly.

## Suggested plan of attack

**Phase 0 — reproduce.** `swarm doctor`, install, `swarm champion`, run the champion zip locally with
`swarm benchmark` to reproduce ~0.51 and confirm the toolchain. Establish per-env baselines.

**Phase 1 — diagnose.** Run the champion on a batch of **village + warehouse** seeds with video
(`scripts/benchmark_with_videos.py` / `scripts/generate_video.py`) and find the dominant failure mode
(lost-goal re-search loops? collisions? failed stable-hold landings? time-outs?).

**Phase 2 — improve, targeted.** Fork the FSM. Options, cheapest first:
- Tune search pattern + avoidance clearances for indoor/dense envs (no retraining).
- Improve landing tolerances/approach for tight pads.
- **Retrain the goal detector** on hard-env depth (this is the learned piece with the most upside).
- Optionally improve/replace the avoidance ONNX.

**Phase 3 — validate exhaustively.** Full 1,000-seed local benchmark across *all 6 envs*. Confirm you
clear the live king's score + the dynamic floor with margin, with **no env regressions**. Iterate.

**Phase 4 — submit (one-shot).** Private repo with byte-exact template README + `submission.zip` →
`neurons/miner.py` commit on-chain → wait for finalization → make repo public.

## Pitfalls

- **Don't burn your hotkey early.** Any commit is final for that hotkey; a failed screen wastes it.
- **README hash** must match `swarm/templates/README.md` exactly, or you're auto-rejected.
- **Whitelist** — every `requirements.txt` package must be on the approved list.
- **≤ 50 MiB compressed.**
- **Copy-detection** — screening flags clones of the champion (per-seed correlation ≥ 0.995); you must
  genuinely improve, not resubmit the champion.
- **Average, not peak** — a model that's great on city but collides in forest will score poorly.

## Open data gaps to close before committing real resources
- Live TAO/alpha price + emission $ value for SN124 (tooling was down — re-pull from taostats).
- Current registration cost / immunity period / dereg pressure (subnet hyperparameters).
- Whether UID 48 (and the screening queue) have been crowned by the time you start — recheck the
  dashboard for the real bar.
