#!/usr/bin/env python3
"""Compara resultados compactos `*_result.json` entre sí.

Uso:
  python miner/ralph/compare_results.py miner/state/a.json miner/state/b.json
  python miner/ralph/compare_results.py miner/state/*_result.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


ENV_ORDER = ["city", "open", "mountain", "village", "warehouse", "forest"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--baseline", default=None, help="label o path del baseline para deltas")
    return ap.parse_args()


def load_result(path_str: str) -> dict[str, object]:
    path = Path(path_str)
    with path.open() as fh:
        data = json.load(fh)
    data["_path"] = str(path)
    return data


def resolve_baseline(results: list[dict[str, object]], baseline_arg: str | None) -> dict[str, object]:
    if baseline_arg is None:
        return max(results, key=lambda r: float(r["overall"]))
    for result in results:
        if result.get("label") == baseline_arg or result.get("_path") == baseline_arg:
            return result
    raise KeyError(f"baseline {baseline_arg!r} not found in provided results")


def fmt_delta(delta: float) -> str:
    return f"{delta:+.4f}"


def main() -> None:
    args = parse_args()
    results = [load_result(p) for p in args.results]
    results.sort(key=lambda r: float(r["overall"]), reverse=True)
    baseline = resolve_baseline(results, args.baseline)
    baseline_label = str(baseline["label"])
    baseline_overall = float(baseline["overall"])

    print(f"{'label':22} {'overall':>8} {'delta':>8} {'seed_count':>10}  source")
    for result in results:
        overall = float(result["overall"])
        delta = overall - baseline_overall
        print(
            f"{str(result['label']):22} {overall:8.4f} {fmt_delta(delta):>8} "
            f"{int(result.get('seed_count', 0)):10d}  {result['_path']}"
        )

    print(f"\nPer-env deltas vs {baseline_label}:")
    print(f"{'label':22} " + " ".join(f"{env:>10}" for env in ENV_ORDER))
    baseline_env = baseline.get("per_env", {})
    for result in results:
        per_env = result.get("per_env", {})
        deltas = []
        for env in ENV_ORDER:
            base_value = float(baseline_env.get(env, 0.0))
            cur_value = float(per_env.get(env, 0.0))
            deltas.append(f"{fmt_delta(cur_value - base_value):>10}")
        print(f"{str(result['label']):22} " + " ".join(deltas))


if __name__ == "__main__":
    main()
