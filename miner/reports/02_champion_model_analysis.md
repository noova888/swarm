# 02 — Champion Model Analysis

> Source: downloaded and decompiled the live champion's `submission.zip` from
> `github.com/nightmare5831/bs-33` (UID 69, model #420, benchmark score **0.5108**, submitted 14 Jun 2026).

## Headline finding

**The champion is NOT an end-to-end reinforcement-learning model.** Despite the repo shipping a PPO
reference (`RL/train_RL.py` → `PPO("MultiInputPolicy")`), the winning solution is a **hand-engineered
finite-state machine (FSM) written in NumPy**, wrapping two *small* learned perception networks.

The meta on this subnet is **classical control + targeted perception NNs**, not heavy RL.

## Submission contents

| File | Size | Role |
|------|------|------|
| `drone_agent.py` | ~58 KB (~1,335 lines) | The whole controller: FSM, geometry, filters, smoothing |
| `model.pt` | ~18.9 MB | TorchScript **recurrent goal/platform detector** |
| `navigation_model.onnx` | ~328 KB | Tiny ONNX **collision-avoidance refiner** |

Total well under the 50 MiB cap. CPU-only inference (`onnxruntime` CPUExecutionProvider,
`intra_op_num_threads=2`; torch on CPU). State dim observed = **141**.

## The two learned components

### 1. `model.pt` — recurrent goal detector (the important NN)
- TorchScript module, carries a **hidden state `M`** across timesteps (recurrent/stateful tracking).
- Inputs: depth `(1,128,128,1)`, state `(1,141)`, camera position, camera target, FOV, prior `M`.
- Output: `(1,11)` = `[visibility_prob, world_pos(3), position_covariance(3), quaternion(4)]`.
- Used by `_predict_goal()` / `_find_platform()`: decides whether the pad is visible and where it is
  in world coordinates, with an uncertainty estimate. Suppresses detections too close to the start
  (`dist_from_start < 3.5 → visibility=0`) to reject false positives.

### 2. `navigation_model.onnx` — collision-avoidance refiner (small NN)
- Inputs: `depth`, `state`, `action`, `goal_direction` → outputs a refined `avoid_direction`
  plus flags `is_hatt` (high-altitude terrain?) and `is_dense` (dense obstacles?).
- Called in `collipe_avoidance()` only during search/navigation to nudge the geometric waypoint.

## The classical machinery (the bulk of the score)

The FSM has four primary modes plus a moving-platform landing variant:

```
takeoff → search → navigation → landing  (+ landing/"tracking" for moving pads)
```

- **takeoff**: climb to a mode-dependent altitude (1.5 m normal, up to 4.5 m for mountains, scaled by
  spawn altitude), yaw toward the search area, then transition to navigation (if pad already visible)
  or search.
- **search**: fly toward the noisy search center; if not found, execute a **fixed 9-vector spiral**
  (`_get_search_area_position`: center + 8 rotated offsets at 45° increments, 10 m radius) while
  rotating in place to sweep the depth camera. Brakes and re-centers as it nears each search point.
- **navigation**: once the goal detector reports visible, fly to it with adaptive speed (1.0–2.0×),
  yaw-gated braking on sharp turns, vertical-direction amplification, and altitude-floor protection.
- **landing**: two paths — static (descend onto anchored pad with tightening tolerances) and
  **tracking** (for moving pads, uses a P-controller `LandingController` + predicted reverse-direction
  feed-forward to chase circular/linear/figure-8 platforms).

Supporting classical pieces:
- **Alpha-beta filter** (`_ABTracker`, α=0.45 β=0.10): smooths/predicts platform position, with
  innovation gating to reject bad detections (a `_track_score` 0–10 confidence counter).
- **Geometric obstacle avoidance** (`_safe_ctx` / `_pick_ctx`): min-pools the depth map to a small
  grid, casts candidate rays, computes per-direction clearance via cylinder-collision math, and picks
  the max-clearance direction closest to the goal. Run at two scales — a far "preferred 10 m clearance,
  15 m lookahead" pass and a near "2 m clearance, 3.3 m lookahead" pass.
- **Moving-platform detection** (`detect_reverse_direction`): buffers platform positions and detects
  consistent drift (speed 0.012–0.05) to switch into "auto/tracking" mode with a feed-forward velocity.
- **Reference governor** (`_reference_governor`): clamps the velocity-error magnitude (tilt-dependent,
  0.2–2.2) under the 3 m/s speed limit to avoid unstable commands.
- **Smoothing**: SLERP between consecutive direction vectors + a second-order action filter
  (`_getSecondOrderAction`) reading the last 25 actions from the state buffer.
- **Goal-return logic**: if the pad is lost mid-navigation/landing, up to 3 attempts to fly back to
  the last known position before resuming search.

## Per-environment performance (champion)

| Env | Score | Read |
|-----|-------|------|
| 🏙️ city | 0.607 | strongest — structured, predictable |
| 🌄 open | 0.598 | strong despite 80% moving pads (tracking works) |
| ⛰️ mountain | 0.508 | mid — long distances eat the time term |
| 🌲 forest | 0.490 | soft — dense trees, tight 0.6 m safety |
| 🏭 warehouse | 0.470 | soft — indoor, 12 m ceiling, racks |
| 🏘️ **village** | **0.396** | **weakest — biggest headroom** |

## Implications for a challenger
- You can **fork the champion's structure** — it's MIT-licensed and fully readable in the zip.
- The score is gated by the **weakest envs** (flat 1/6 average), so village/warehouse/forest tuning
  is the highest-leverage work, not city/open.
- The fixed 9-vector spiral search is generic — a smarter, env-aware search saves the 45% time term.
- The goal detector (`model.pt`) is the part that would most benefit from retraining for hard envs;
  the avoidance ONNX is tiny and could be improved or replaced with better geometry.
