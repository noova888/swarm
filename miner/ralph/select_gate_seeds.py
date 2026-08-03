#!/usr/bin/env python3
"""Select benchmark seeds whose initial observation matches a gate.

This is for validating gated dual-model submissions without using hidden state
at runtime. It creates a normal benchmark seed-file grouped by challenge type.
"""
from __future__ import annotations

import argparse
import json
import random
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
    ap.add_argument("--rng", type=int, default=20260626)
    ap.add_argument("--pool-per-group", type=int, default=80)
    ap.add_argument("--selected-per-group", type=int, default=8)
    ap.add_argument(
        "--groups",
        default=",".join(GROUP_TYPE),
        help="Comma-separated benchmark groups to sample.",
    )
    ap.add_argument(
        "--prefer-hits",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stop a group as soon as enough gate hits are found.",
    )
    ap.add_argument("--seed-min", type=int, default=100000)
    ap.add_argument("--seed-max", type=int, default=999999)
    ap.add_argument(
        "--gate",
        choices=["city", "mountain", "city_mountain", "warehouse_hold", "warehouse_lowprob_relock"],
        default="city",
        help="Observation-only gate to select.",
    )
    ap.add_argument("--out", default="miner/state/city_ft_gate_v2_selected_seeds.json")
    ap.add_argument("--features-out", default="miner/state/city_ft_gate_v2_selected_features.jsonl")
    return ap.parse_args()


def gate_match(depth: np.ndarray, state: np.ndarray, gate: str) -> bool:
    d = np.asarray(depth, dtype=np.float32).reshape(-1)
    s = np.asarray(state, dtype=np.float32).reshape(-1)
    alt_norm = float(s[-4])
    search_norm = float(np.linalg.norm(s[-3:]))
    search_z = float(s[-1])
    far_frac = float(np.mean(d > 0.95))
    near_frac = float(np.mean(d < 0.50))
    city_gate = (
        alt_norm < 0.005
        and 20.0 <= search_norm <= 36.0
        and 0.50 <= far_frac <= 0.63
    )
    mountain_gate = (
        alt_norm < 0.005
        and 65.0 <= search_norm <= 75.0
        and 0.38 <= far_frac <= 0.44
        and near_frac >= 0.55
        and search_z < 0.0
    )
    warehouse_hold_gate = (
        alt_norm < 0.005
        and 24.0 <= search_norm <= 32.0
        and 0.26 <= far_frac <= 0.31
        and near_frac < 0.38
        and search_z < 0.0
    )
    warehouse_lowprob_relock_gate = (
        alt_norm < 0.005
        and 34.0 <= search_norm <= 39.0
        and search_z > 5.0
        and 0.20 <= far_frac <= 0.26
        and 0.40 <= near_frac <= 0.47
    )
    if gate == "city":
        return bool(city_gate)
    if gate == "mountain":
        return bool(mountain_gate)
    if gate == "warehouse_hold":
        return bool(warehouse_hold_gate)
    if gate == "warehouse_lowprob_relock":
        return bool(warehouse_lowprob_relock_gate)
    return bool(city_gate or mountain_gate)


def feature_row(group: str, seed: int, obs: dict[str, np.ndarray], selected: bool) -> dict[str, object]:
    depth = np.asarray(obs["depth"], dtype=np.float32).reshape(-1)
    state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
    return {
        "group": group,
        "type": GROUP_TYPE[group],
        "seed": int(seed),
        "selected": bool(selected),
        "alt_norm": float(state[-4]),
        "search_norm": float(np.linalg.norm(state[-3:])),
        "search_xy": float(np.linalg.norm(state[-3:-1])),
        "search_z": float(state[-1]),
        "d_mean": float(np.mean(depth)),
        "d_p10": float(np.quantile(depth, 0.10)),
        "d_p50": float(np.quantile(depth, 0.50)),
        "d_frac_gt_095": float(np.mean(depth > 0.95)),
        "d_frac_lt_020": float(np.mean(depth < 0.20)),
        "d_frac_lt_050": float(np.mean(depth < 0.50)),
    }


def initial_obs_for(group: str, seed: int) -> dict[str, np.ndarray]:
    task = task_for_seed_and_type(
        sim_dt=SIM_DT,
        seed=int(seed),
        challenge_type=GROUP_TYPE[group],
    )
    env, obs = make_env_with_initial_obs(task, gui=False)
    try:
        return obs
    finally:
        env.close()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.rng)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    unknown = [g for g in groups if g not in GROUP_TYPE]
    if unknown:
        raise SystemExit(f"unknown groups: {unknown}")

    selected: dict[str, list[int]] = {group: [] for group in groups}
    rows: list[dict[str, object]] = []

    for group in groups:
        pool = rng.sample(range(args.seed_min, args.seed_max + 1), args.pool_per_group)
        hits: list[int] = []
        misses: list[int] = []
        for seed in pool:
            obs = initial_obs_for(group, seed)
            hit = gate_match(obs["depth"], obs["state"], args.gate)
            rows.append(feature_row(group, seed, obs, hit))
            if hit:
                hits.append(seed)
            else:
                misses.append(seed)
            if args.prefer_hits and len(hits) >= args.selected_per_group:
                break

        chosen = hits[: args.selected_per_group]
        if len(chosen) < args.selected_per_group:
            chosen.extend(misses[: args.selected_per_group - len(chosen)])
        selected[group] = chosen
        print(f"{group}: hits={len(hits)}/{len(pool)} chosen={chosen}")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(selected, indent=2) + "\n")

    features_out = ROOT / args.features_out
    with features_out.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"wrote {out}")
    print(f"wrote {features_out}")


if __name__ == "__main__":
    main()
