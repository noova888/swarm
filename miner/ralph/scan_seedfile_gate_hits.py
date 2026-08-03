#!/usr/bin/env python3
"""Scan an existing benchmark seedfile for initial-observation gate hits.

The JSON group labels are kept for reporting, but the actual task semantics are
`random_task(seed)`, matching `swarm benchmark`.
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
from swarm.validator.task_gen import random_task  # noqa: E402


TYPE_TO_ENV = {
    1: "city",
    2: "open",
    3: "mountain",
    4: "village",
    5: "warehouse",
    6: "forest",
}


def _stats(depth: np.ndarray, state: np.ndarray) -> dict[str, float]:
    d = np.asarray(depth, dtype=np.float32).reshape(-1)
    s = np.asarray(state, dtype=np.float32).reshape(-1)
    search = s[-3:]
    return {
        "alt_norm": float(s[-4]),
        "x_pos": float(s[0]),
        "search_norm": float(np.linalg.norm(search)),
        "search_z": float(search[2]),
        "far_frac": float(np.mean(d > 0.95)),
        "near_frac": float(np.mean(d < 0.50)),
        "shallow_frac": float(np.mean(d < 0.20)),
    }


def combo_v3(stats: dict[str, float]) -> bool:
    if stats["alt_norm"] >= 0.005 or stats["x_pos"] >= 0.0:
        return False
    far_city = (
        46.0 <= stats["search_norm"] <= 49.0
        and stats["search_z"] < -8.5
        and 0.63 <= stats["far_frac"] <= 0.66
        and stats["near_frac"] < 0.38
    )
    open_gate = (
        34.0 <= stats["search_norm"] <= 36.0
        and (stats["search_z"] >= -3.5 or stats["search_z"] <= -7.0)
        and 0.63 <= stats["far_frac"] <= 0.66
        and stats["near_frac"] < 0.38
    )
    city_gate = (
        28.0 <= stats["search_norm"] <= 30.0
        and -6.0 <= stats["search_z"] <= -4.5
        and 0.63 <= stats["far_frac"] <= 0.65
        and stats["near_frac"] < 0.38
    )
    return bool(far_city or open_gate or city_gate)


def pt_micro(stats: dict[str, float]) -> bool:
    if stats["alt_norm"] >= 0.005:
        return False
    city_flip = (
        stats["x_pos"] < -50.0
        and 36.0 <= stats["search_norm"] <= 38.5
        and -3.5 <= stats["search_z"] <= -2.0
        and 0.55 <= stats["far_frac"] <= 0.59
        and 0.36 <= stats["near_frac"] <= 0.39
    )
    forest_lowfar_dense = (
        31.0 <= stats["search_norm"] <= 33.5
        and 1.0 <= stats["search_z"] <= 2.6
        and 0.05 <= stats["far_frac"] <= 0.10
        and 0.72 <= stats["near_frac"] <= 0.78
        and 0.35 <= stats["shallow_frac"] <= 0.39
    )
    forest_midfar_open = (
        49.0 <= stats["search_norm"] <= 52.0
        and 1.5 <= stats["search_z"] <= 3.0
        and 0.31 <= stats["far_frac"] <= 0.36
        and 0.35 <= stats["near_frac"] <= 0.40
        and 0.35 <= stats["shallow_frac"] <= 0.38
    )
    forest_far_open = (
        39.0 <= stats["search_norm"] <= 42.0
        and -0.5 <= stats["search_z"] <= 0.5
        and 0.58 <= stats["far_frac"] <= 0.62
        and 0.34 <= stats["near_frac"] <= 0.38
        and 0.35 <= stats["shallow_frac"] <= 0.38
    )
    forest_lowfar_neg = (
        30.0 <= stats["search_norm"] <= 32.5
        and -3.0 <= stats["search_z"] <= -2.0
        and 0.18 <= stats["far_frac"] <= 0.22
        and 0.64 <= stats["near_frac"] <= 0.69
        and 0.39 <= stats["shallow_frac"] <= 0.43
    )
    return bool(
        city_flip
        or forest_lowfar_dense
        or forest_midfar_open
        or forest_far_open
        or forest_lowfar_neg
    )


def iter_seedfile(path: Path):
    data = json.loads(path.read_text())
    for declared_group, seeds in data.items():
        for seed in seeds:
            yield declared_group, int(seed)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("seedfile")
    parser.add_argument("--out")
    args = parser.parse_args()

    rows = []
    for declared_group, seed in iter_seedfile(Path(args.seedfile)):
        task = random_task(sim_dt=SIM_DT, seed=seed)
        env, obs = make_env_with_initial_obs(task, gui=False)
        try:
            stats = _stats(obs["depth"], obs["state"])
            combo_hit = combo_v3(stats)
            micro_hit = pt_micro(stats)
            if combo_hit or micro_hit:
                rows.append(
                    {
                        "seed": seed,
                        "declared_group": declared_group,
                        "actual_type": int(task.challenge_type),
                        "actual_env": TYPE_TO_ENV.get(int(task.challenge_type), str(task.challenge_type)),
                        "combo_v3": combo_hit,
                        "pt_micro": micro_hit,
                        **stats,
                    }
                )
        finally:
            env.close()

    print(f"seedfile={args.seedfile} hits={len(rows)}")
    for row in rows:
        print(json.dumps(row, sort_keys=True))
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
