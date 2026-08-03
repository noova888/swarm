#!/usr/bin/env python3
"""Convierte el `summary.json` de `swarm benchmark` a un resultado compacto.

Salida:
  {
    "overall": 0.4784,
    "per_env": {"city": ..., "open": ..., ...},
    "seed_count": 48,
    "label": "baseline",
    "source": "miner/state/baseline_summary.json"
  }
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
    ap.add_argument("summary_json")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def load_result(path: Path, label: str | None) -> dict[str, object]:
    with path.open() as fh:
        data = json.load(fh)

    group_summary = data.get("group_summary")
    if not isinstance(group_summary, dict):
        raise KeyError(f"{path} missing group_summary")

    per_env: dict[str, float] = {}
    for group_name, env_name in GROUP_TO_ENV.items():
        group = group_summary.get(group_name)
        if not isinstance(group, dict):
            continue
        score = group.get("avg_score")
        if score is None:
            continue
        per_env[env_name] = round(float(score), 6)

    if not per_env:
        raise ValueError(f"{path} did not contain any known env averages")

    overall = round(sum(per_env.values()) / len(per_env), 6)
    return {
        "overall": overall,
        "per_env": per_env,
        "seed_count": int(data.get("total_seeds", 0)),
        "label": label or path.stem.removesuffix("_summary"),
        "source": str(path),
    }


def main() -> None:
    args = parse_args()
    summary_path = Path(args.summary_json)
    result = load_result(summary_path, args.label)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
