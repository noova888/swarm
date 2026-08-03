#!/usr/bin/env python3
"""Decide whether a small probe is worth escalating.

Exit code 0 means "escalate"; exit code 1 means "do not escalate".
The default policy is conservative: require at least one fail->success flip and
zero success->fail flips on common seeds.
"""
from __future__ import annotations

import argparse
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
    ap.add_argument("--allow-negative-flips", type=int, default=0)
    ap.add_argument("--min-positive-flips", type=int, default=1)
    ap.add_argument("--min-total-delta", type=float, default=0.0)
    return ap.parse_args()


def load_rows(path: Path) -> dict[int, dict[str, object]]:
    data = json.loads(path.read_text())
    rows: dict[int, dict[str, object]] = {}
    for group_name, items in data.get("group_results", {}).items():
        env = GROUP_TO_ENV.get(group_name, group_name)
        for item in items:
            rows[int(item["seed"])] = {
                "env": env,
                "score": float(item.get("score", 0.0)),
                "success": bool(item.get("success", False)),
            }
    return rows


def main() -> None:
    args = parse_args()
    base = load_rows(Path(args.baseline_summary))
    variant = load_rows(Path(args.variant_summary))
    common = sorted(set(base) & set(variant))
    pos_flips = []
    neg_flips = []
    total_delta = 0.0
    for seed in common:
        b = base[seed]
        v = variant[seed]
        delta = float(v["score"]) - float(b["score"])
        total_delta += delta
        if not b["success"] and v["success"]:
            pos_flips.append((seed, b["env"], delta))
        elif b["success"] and not v["success"]:
            neg_flips.append((seed, b["env"], delta))

    decision = (
        len(pos_flips) >= args.min_positive_flips
        and len(neg_flips) <= args.allow_negative_flips
        and total_delta >= args.min_total_delta
    )
    result = {
        "decision": "escalate" if decision else "hold",
        "common_seeds": len(common),
        "positive_flips": pos_flips,
        "negative_flips": neg_flips,
        "total_delta": round(total_delta, 6),
        "mean_delta_common": round(total_delta / max(len(common), 1), 6),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if decision else 1)


if __name__ == "__main__":
    main()
