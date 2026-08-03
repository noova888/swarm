#!/usr/bin/env python3
"""Select seeds using the same task semantics as `swarm benchmark`.

Important: `swarm benchmark --seed-file` calls `random_task(seed)` and does not
force the challenge type from the JSON group name. This scanner mirrors that
behavior, then groups selected seeds by the task's actual challenge type.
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
from swarm.validator.task_gen import random_task  # noqa: E402


GROUP_ORDER = [
    "type1_city",
    "type2_open",
    "type3_mountain",
    "type4_village",
    "type5_warehouse",
    "type6_forest",
]
TYPE_TO_GROUP = {
    1: "type1_city",
    2: "type2_open",
    3: "type3_mountain",
    4: "type4_village",
    5: "type5_warehouse",
    6: "type6_forest",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rng", type=int, default=2026063001)
    ap.add_argument("--pool", type=int, default=1200)
    ap.add_argument("--seed-min", type=int, default=100000)
    ap.add_argument("--seed-max", type=int, default=2**32 - 1)
    ap.add_argument("--target-group", choices=GROUP_ORDER, default="type4_village")
    ap.add_argument("--target-hits", type=int, default=8)
    ap.add_argument("--fillers-per-group", type=int, default=1)
    ap.add_argument(
        "--gate",
        choices=[
            "uid53_village_v6",
            "uid53_village_v7",
            "uid53_village_v8",
            "pt_micro_gates_v1",
            "combo_city_open_pt_v2",
            "combo_city_open_pt_v3",
            "uid94_village_narrow_v1",
        ],
        default="uid53_village_v6",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--features-out", required=True)
    ap.add_argument(
        "--partial-every",
        type=int,
        default=50,
        help="Write a usable partial seedfile every N scanned seeds when possible.",
    )
    return ap.parse_args()


def depth_stats(depth: np.ndarray) -> dict[str, float]:
    d = np.asarray(depth, dtype=np.float32).reshape(-1)
    return {
        "d_mean": float(np.mean(d)),
        "d_p10": float(np.quantile(d, 0.10)),
        "d_p50": float(np.quantile(d, 0.50)),
        "d_frac_gt_095": float(np.mean(d > 0.95)),
        "d_frac_lt_020": float(np.mean(d < 0.20)),
        "d_frac_lt_050": float(np.mean(d < 0.50)),
    }


def gate_match(depth: np.ndarray, state: np.ndarray, gate: str) -> bool:
    d = np.asarray(depth, dtype=np.float32).reshape(-1)
    s = np.asarray(state, dtype=np.float32).reshape(-1)
    search = s[-3:]
    search_norm = float(np.linalg.norm(search))
    far_frac = float(np.mean(d > 0.95))
    near_frac = float(np.mean(d < 0.50))
    shallow_frac = float(np.mean(d < 0.20))
    x_pos = float(s[0])
    search_z = float(search[2])
    alt_norm = float(s[-4])
    if gate == "pt_micro_gates_v1":
        if alt_norm >= 0.005:
            return False
        city_flip_gate = (
            x_pos < -50.0
            and 36.0 <= search_norm <= 38.5
            and -3.5 <= search_z <= -2.0
            and 0.55 <= far_frac <= 0.59
            and 0.36 <= near_frac <= 0.39
        )
        forest_lowfar_dense_gate = (
            31.0 <= search_norm <= 33.5
            and 1.0 <= search_z <= 2.6
            and 0.05 <= far_frac <= 0.10
            and 0.72 <= near_frac <= 0.78
            and 0.35 <= shallow_frac <= 0.39
        )
        forest_midfar_open_gate = (
            49.0 <= search_norm <= 52.0
            and 1.5 <= search_z <= 3.0
            and 0.31 <= far_frac <= 0.36
            and 0.35 <= near_frac <= 0.40
            and 0.35 <= shallow_frac <= 0.38
        )
        forest_far_open_gate = (
            39.0 <= search_norm <= 42.0
            and -0.5 <= search_z <= 0.5
            and 0.58 <= far_frac <= 0.62
            and 0.34 <= near_frac <= 0.38
            and 0.35 <= shallow_frac <= 0.38
        )
        forest_lowfar_neg_gate = (
            30.0 <= search_norm <= 32.5
            and -3.0 <= search_z <= -2.0
            and 0.18 <= far_frac <= 0.22
            and 0.64 <= near_frac <= 0.69
            and 0.39 <= shallow_frac <= 0.43
        )
        return bool(
            city_flip_gate
            or forest_lowfar_dense_gate
            or forest_midfar_open_gate
            or forest_far_open_gate
            or forest_lowfar_neg_gate
        )
    if gate in ("combo_city_open_pt_v2", "combo_city_open_pt_v3"):
        if alt_norm >= 0.005 or x_pos >= 0.0:
            return False
        far_city_pt_gate = (
            46.0 <= search_norm <= 49.0
            and search_z < -8.5
            and 0.63 <= far_frac <= 0.66
            and near_frac < 0.38
        )
        open_fail_pt_gate = (
            34.0 <= search_norm <= 36.0
            and (gate == "combo_city_open_pt_v2" or search_z >= -3.5 or search_z <= -7.0)
            and 0.63 <= far_frac <= 0.66
            and near_frac < 0.38
        )
        city_fail_pt_gate = (
            28.0 <= search_norm <= 30.0
            and -6.0 <= search_z <= -4.5
            and 0.63 <= far_frac <= 0.65
            and near_frac < 0.38
        )
        return bool(far_city_pt_gate or open_fail_pt_gate or city_fail_pt_gate)
    if gate == "uid53_village_v6":
        return bool(
            alt_norm < 0.007
            and 65.0 <= search_norm <= 81.0
            and -0.8 <= search_z <= 1.6
            and 0.40 <= far_frac <= 0.47
            and 0.52 <= near_frac <= 0.60
            and 0.44 <= shallow_frac <= 0.49
        )
    if gate == "uid53_village_v7":
        return bool(
            alt_norm < 0.007
            and 68.4 <= search_norm <= 69.4
            and -0.7 <= search_z <= -0.4
            and 0.438 <= far_frac <= 0.446
            and 0.524 <= near_frac <= 0.536
            and shallow_frac >= 0.482
        )
    if gate == "uid53_village_v8":
        return bool(
            alt_norm < 0.007
            and 65.0 <= search_norm <= 70.5
            and -0.8 <= search_z <= -0.25
            and 0.43 <= far_frac <= 0.465
            and 0.52 <= near_frac <= 0.55
            and shallow_frac >= 0.445
        )
    if gate == "uid94_village_narrow_v1":
        return bool(
            alt_norm < 0.007
            and 68.75 <= search_norm <= 69.25
            and -0.62 <= search_z <= -0.48
            and 0.438 <= far_frac <= 0.448
            and 0.532 <= near_frac <= 0.542
            and 18.0 <= x_pos <= 28.0
        )
    raise ValueError(f"unknown gate: {gate}")


def observe_seed(seed: int) -> tuple[str, dict[str, np.ndarray]]:
    task = random_task(sim_dt=SIM_DT, seed=int(seed))
    group = TYPE_TO_GROUP[int(task.challenge_type)]
    env, obs = make_env_with_initial_obs(task, gui=False)
    try:
        return group, obs
    finally:
        env.close()


def feature_row(seed: int, group: str, obs: dict[str, np.ndarray], hit: bool) -> dict[str, object]:
    state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
    search = state[-3:]
    row: dict[str, object] = {
        "seed": int(seed),
        "group": group,
        "selected": bool(hit),
        "alt_norm": float(state[-4]),
        "search_norm": float(np.linalg.norm(search)),
        "search_xy": float(np.linalg.norm(search[:2])),
        "search_z": float(search[2]),
    }
    row.update(depth_stats(obs["depth"]))
    return row


def seedfile_payload(
    selected: dict[str, list[int]],
    fillers: dict[str, list[int]],
    target_group: str,
    fillers_per_group: int,
    *,
    allow_partial: bool,
) -> dict[str, list[int]] | None:
    payload: dict[str, list[int]] = {}
    for group in GROUP_ORDER:
        if group == target_group:
            vals = list(selected[group])
            vals.extend(fillers[group][:fillers_per_group])
        else:
            vals = fillers[group][:fillers_per_group]
        if not vals:
            return None
        payload[group] = vals

    if allow_partial and not selected[target_group]:
        return None
    return payload


def write_seedfile(path: Path, payload: dict[str, list[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    rng = random.Random(args.rng)
    seeds = rng.sample(range(args.seed_min, args.seed_max + 1), args.pool)

    selected: dict[str, list[int]] = {group: [] for group in GROUP_ORDER}
    fillers: dict[str, list[int]] = {group: [] for group in GROUP_ORDER}
    rows: list[dict[str, object]] = []
    partial_out = ROOT / f"{args.out}.partial.json"

    for i, seed in enumerate(seeds, start=1):
        group, obs = observe_seed(seed)
        hit = group == args.target_group and gate_match(obs["depth"], obs["state"], args.gate)
        rows.append(feature_row(seed, group, obs, hit))
        if hit and len(selected[group]) < args.target_hits:
            selected[group].append(seed)
        elif len(fillers[group]) < args.fillers_per_group:
            fillers[group].append(seed)

        if i % 50 == 0:
            print(
                f"scanned={i} hits={len(selected[args.target_group])}/{args.target_hits} "
                f"fillers={[len(fillers[g]) for g in GROUP_ORDER]}",
                flush=True,
            )
        if args.partial_every > 0 and i % args.partial_every == 0:
            partial_payload = seedfile_payload(
                selected,
                fillers,
                args.target_group,
                args.fillers_per_group,
                allow_partial=True,
            )
            if partial_payload is not None:
                write_seedfile(partial_out, partial_payload)
                print(
                    f"wrote partial {partial_out} "
                    f"target_hits={len(selected[args.target_group])}",
                    flush=True,
                )
        if (
            len(selected[args.target_group]) >= args.target_hits
            and all(len(fillers[g]) >= args.fillers_per_group for g in GROUP_ORDER)
        ):
            break

    payload = seedfile_payload(
        selected,
        fillers,
        args.target_group,
        args.fillers_per_group,
        allow_partial=False,
    )
    if payload is None:
        missing = [
            g
            for g in GROUP_ORDER
            if not (selected[g] if g == args.target_group else fillers[g][: args.fillers_per_group])
        ]
        raise SystemExit(f"not enough fillers for benchmark seedfile groups: {missing}")

    out = ROOT / args.out
    write_seedfile(out, payload)

    features_out = ROOT / args.features_out
    features_out.parent.mkdir(parents=True, exist_ok=True)
    with features_out.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    print(f"wrote {out}")
    print(f"wrote {features_out}")
    for group in GROUP_ORDER:
        print(f"{group:16} {len(payload[group]):2d} {payload[group]}")


if __name__ == "__main__":
    main()
