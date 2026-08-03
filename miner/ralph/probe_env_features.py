#!/usr/bin/env python3
"""Probe observation-only features for the fixed eval seeds.

The goal is to find environment-selection signals available to a submission
agent without using hidden simulator state or challenge_type at runtime.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "subnet"))

from swarm.constants import SIM_DT  # noqa: E402
from swarm.utils.env_factory import make_env_with_initial_obs  # noqa: E402
from swarm.validator.task_gen import task_for_seed_and_type  # noqa: E402


GROUP_TYPE = {
    "type1_city": 1,
    "type2_open": 2,
    "type3_mountain": 3,
    "type4_village": 4,
    "type5_warehouse": 5,
    "type6_forest": 6,
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-file", default="miner/state/eval_seeds.json")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--jsonl-out", default="")
    return ap.parse_args()


def depth_stats(depth: np.ndarray) -> dict[str, float]:
    d = np.asarray(depth, dtype=np.float32).reshape(-1)
    qs = np.quantile(d, [0.001, 0.01, 0.05, 0.1, 0.5, 0.9, 0.99])
    return {
        "d_min": float(np.min(d)),
        "d_mean": float(np.mean(d)),
        "d_std": float(np.std(d)),
        "d_p001": float(qs[0]),
        "d_p01": float(qs[1]),
        "d_p05": float(qs[2]),
        "d_p10": float(qs[3]),
        "d_p50": float(qs[4]),
        "d_p90": float(qs[5]),
        "d_p99": float(qs[6]),
        "d_frac_lt_005": float(np.mean(d < 0.05)),
        "d_frac_lt_010": float(np.mean(d < 0.10)),
        "d_frac_lt_020": float(np.mean(d < 0.20)),
        "d_frac_lt_050": float(np.mean(d < 0.50)),
        "d_frac_gt_095": float(np.mean(d > 0.95)),
    }


def feature_row(group: str, seed: int, obs: dict[str, np.ndarray]) -> dict[str, object]:
    state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
    search = state[-3:]
    row: dict[str, object] = {
        "group": group,
        "type": GROUP_TYPE[group],
        "seed": int(seed),
        "x": float(state[0]),
        "y": float(state[1]),
        "z": float(state[2]),
        "roll": float(state[3]),
        "pitch": float(state[4]),
        "yaw": float(state[5]),
        "search_norm": float(np.linalg.norm(search)),
        "search_xy": float(np.linalg.norm(search[:2])),
        "search_z": float(search[2]),
        "alt_norm": float(state[-4]),
    }
    row.update(depth_stats(obs["depth"]))
    return row


def main() -> None:
    args = parse_args()
    seed_data = json.loads((ROOT / args.seed_file).read_text())
    out_fh = open(args.jsonl_out, "w") if args.jsonl_out else None
    rows = []
    try:
        for group, seeds in seed_data.items():
            typ = GROUP_TYPE[group]
            for seed in seeds:
                task = task_for_seed_and_type(
                    sim_dt=SIM_DT,
                    seed=int(seed),
                    challenge_type=typ,
                )
                env, obs = make_env_with_initial_obs(task, gui=False)
                try:
                    for _ in range(args.steps):
                        obs, _reward, terminated, truncated, _info = env.step(
                            np.zeros((1, 5), dtype=np.float32)
                        )
                        if terminated or truncated:
                            break
                    row = feature_row(group, int(seed), obs)
                    rows.append(row)
                    line = json.dumps(row, sort_keys=True)
                    print(line)
                    if out_fh:
                        out_fh.write(line + "\n")
                finally:
                    env.close()
    finally:
        if out_fh:
            out_fh.close()

    print("SUMMARY")
    keys = [
        "z",
        "search_norm",
        "search_xy",
        "search_z",
        "d_min",
        "d_mean",
        "d_p01",
        "d_p05",
        "d_p10",
        "d_p50",
        "d_frac_lt_020",
        "d_frac_gt_095",
    ]
    for group in GROUP_TYPE:
        group_rows = [r for r in rows if r["group"] == group]
        if not group_rows:
            continue
        print(group)
        for key in keys:
            vals = np.asarray([float(r[key]) for r in group_rows], dtype=np.float32)
            print(
                f"  {key}: min={vals.min():.4f} mean={vals.mean():.4f} "
                f"max={vals.max():.4f}"
            )


if __name__ == "__main__":
    main()
