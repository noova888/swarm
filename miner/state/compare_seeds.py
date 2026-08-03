#!/usr/bin/env python3
"""Compara dos `summary.json` de benchmark por seed.

Ejemplo:
  python miner/ralph/compare_seeds.py miner/state/baseline_summary.json \
    miner/state/ft_mixdist2_cpu_smoke_summary.json --top 20
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


GROUP_TO_ENV = {
    "type1_city": "city",
    "type2_open": "open",
    "type3_mountain": "mountain",
    "type4_village": "village",
    "type5_warehouse": "warehouse",
    "type6_forest": "forest",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline_summary")
    ap.add_argument("variant_summary")
    ap.add_argument("--top", type=int, default=24)
    ap.add_argument("--min-abs-delta", type=float, default=0.05)
    return ap.parse_args()


def load_seed_rows(path: Path) -> dict[int, dict[str, object]]:
    with path.open() as fh:
        data = json.load(fh)
    rows: dict[int, dict[str, object]] = {}
    for group_name, items in data.get("group_results", {}).items():
        env = GROUP_TO_ENV.get(group_name, group_name)
        for item in items:
            seed = int(item["seed"])
            rows[seed] = {
                "seed": seed,
                "env": env,
                "score": float(item.get("score", 0.0)),
                "success": bool(item.get("success", False)),
                "status": str(item.get("execution_status", "")),
                "sim_time": float(item.get("sim_time", 0.0)),
            }
    return rows


def main() -> None:
    args = parse_args()
    base = load_seed_rows(Path(args.baseline_summary))
    variant = load_seed_rows(Path(args.variant_summary))
    common = sorted(set(base) & set(variant))
    if not common:
        raise SystemExit("no common seeds between summaries")

    rows = []
    env_delta = collections.defaultdict(float)
    env_count = collections.Counter()
    flips = collections.Counter()
    for seed in common:
        b = base[seed]
        v = variant[seed]
        delta = float(v["score"]) - float(b["score"])
        env = str(b["env"])
        env_delta[env] += delta
        env_count[env] += 1
        if b["success"] != v["success"]:
            flips[f"{env}:{b['success']}->{v['success']}"] += 1
        rows.append((abs(delta), delta, seed, env, b, v))

    print("Per-env score delta:")
    print(f"{'env':10} {'n':>3} {'sum_delta':>10} {'mean_delta':>11}")
    for env in ["city", "open", "mountain", "village", "warehouse", "forest"]:
        n = env_count[env]
        if not n:
            continue
        total = env_delta[env]
        print(f"{env:10} {n:3d} {total:+10.4f} {total / n:+11.4f}")

    if flips:
        print("\nSuccess flips:")
        for label, count in sorted(flips.items()):
            print(f"{label:24} {count}")

    print(f"\nTop seed deltas (abs >= {args.min_abs_delta:.3f}):")
    print(
        f"{'seed':>8} {'env':10} {'delta':>8} {'base':>8} {'var':>8} "
        f"{'base_ok':>7} {'var_ok':>7} {'base_t':>7} {'var_t':>7}"
    )
    shown = 0
    for abs_delta, delta, seed, env, b, v in sorted(rows, reverse=True):
        if abs_delta < args.min_abs_delta:
            continue
        print(
            f"{seed:8d} {env:10} {delta:+8.4f} {float(b['score']):8.4f} {float(v['score']):8.4f} "
            f"{str(b['success']):>7} {str(v['success']):>7} "
            f"{float(b['sim_time']):7.2f} {float(v['sim_time']):7.2f}"
        )
        shown += 1
        if shown >= args.top:
            break


if __name__ == "__main__":
    main()
