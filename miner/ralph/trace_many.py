#!/usr/bin/env python3
"""Run compact traces for multiple fixed Swarm seeds.

This is intentionally diagnostic-only: it imports the local agent and simulator
outside the submission sandbox, then emits one JSON row per seed with final and
best-distance metrics.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "subnet"))

from swarm.constants import HORIZON_SEC, SIM_DT  # noqa: E402
from swarm.utils.env_factory import make_env_with_initial_obs  # noqa: E402
from swarm.validator.task_gen import task_for_seed_and_type  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="agent/drone_agent.py")
    ap.add_argument("--pairs", nargs="+", required=True, help="seed:type items, e.g. 562149:2")
    ap.add_argument("--max-steps", type=int, default=int(HORIZON_SEC / SIM_DT))
    ap.add_argument("--wall-timeout-sec", type=int, default=0)
    ap.add_argument("--out", default="")
    return ap.parse_args()


def load_agent(path: Path):
    spec = importlib.util.spec_from_file_location("trace_many_agent", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load agent module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.DroneFlightController


def current_pad(env) -> np.ndarray:
    return np.asarray(getattr(env, "_current_platform_pos", env.GOAL_POS), dtype=np.float32)


class TraceTimeout(Exception):
    pass


def _raise_timeout(_signum, _frame):
    raise TraceTimeout


def run_one(
    agent_cls,
    seed: int,
    challenge_type: int,
    max_steps: int,
    wall_timeout_sec: int = 0,
) -> dict[str, object]:
    agent = agent_cls()
    task = task_for_seed_and_type(sim_dt=SIM_DT, seed=seed, challenge_type=challenge_type)
    env, obs = make_env_with_initial_obs(task, gui=False)
    best_hdist = float("inf")
    best_dist = float("inf")
    best_step = -1
    final_info: dict[str, object] = {}
    old_handler = None
    if wall_timeout_sec > 0:
        old_handler = signal.signal(signal.SIGALRM, _raise_timeout)
        signal.alarm(wall_timeout_sec)
    try:
        for step in range(max_steps):
            state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
            drone_pos = state[:3]
            pad = current_pad(env)
            hdist = float(np.linalg.norm((pad - drone_pos)[:2]))
            dist = float(np.linalg.norm(pad - drone_pos))
            if hdist < best_hdist:
                best_hdist = hdist
                best_dist = dist
                best_step = step
            action = np.asarray(agent.act(obs), dtype=np.float32).reshape(1, 5)
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                final_info = {
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "reward": float(reward),
                    "info": info,
                    "step": step + 1,
                }
                break
        else:
            final_info = {"terminated": False, "truncated": True, "step": max_steps, "info": {}}
    except TraceTimeout:
        final_info = {"terminated": False, "truncated": True, "step": step if "step" in locals() else 0, "info": {"timeout_wall": True}}
    finally:
        if wall_timeout_sec > 0:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)
        final_state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
        final_pad = current_pad(env)
        env.close()

    platform_position = getattr(agent, "platform_position", None)
    platform_err = None
    platform_herr = None
    if platform_position is not None:
        pp = np.asarray(platform_position, dtype=np.float32)
        platform_err = float(np.linalg.norm(pp - final_pad))
        platform_herr = float(np.linalg.norm((pp - final_pad)[:2]))

    info = final_info.get("info") if isinstance(final_info.get("info"), dict) else {}
    return {
        "seed": seed,
        "type": challenge_type,
        "success": bool(info.get("success", False)),
        "collision": bool(info.get("collision", False)),
        "score": float(info.get("score", 0.0) or 0.0),
        "timeout_wall": bool(info.get("timeout_wall", False)),
        "step": int(final_info.get("step", max_steps)),
        "t": round(float(final_info.get("step", max_steps)) * SIM_DT, 3),
        "mode": str(getattr(agent, "_mode", "")),
        "best_step": best_step,
        "best_t": round(best_step * SIM_DT, 3) if best_step >= 0 else None,
        "best_hdist": round(best_hdist, 3),
        "best_dist": round(best_dist, 3),
        "final_hdist": round(float(np.linalg.norm((final_pad - final_state[:3])[:2])), 3),
        "final_alt_delta": round(float(final_state[2] - final_pad[2]), 3),
        "platform_herr": round(platform_herr, 3) if platform_herr is not None else None,
        "platform_err": round(platform_err, 3) if platform_err is not None else None,
        "is_find_P": bool(getattr(agent, "is_find_P", False)),
        "see_P": bool(getattr(agent, "see_P", False)),
        "track_score": int(getattr(agent, "_track_score", 0) or 0),
    }


def parse_pair(item: str) -> tuple[int, int]:
    left, right = item.split(":", 1)
    return int(left), int(right)


def main() -> None:
    args = parse_args()
    os.chdir(ROOT)
    agent_cls = load_agent((ROOT / args.agent).resolve())
    rows = []
    out_path = Path(args.out) if args.out else None
    for pair in args.pairs:
        row = run_one(agent_cls, *parse_pair(pair), args.max_steps, args.wall_timeout_sec)
        rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
        if out_path is not None:
            out_path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
