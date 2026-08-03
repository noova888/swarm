#!/usr/bin/env python3
"""Check candidate metrics against the current one-shot submit gate.

This script is intentionally conservative. It does not decide to submit; it
only reports whether the evidence in the provided summaries satisfies the
numeric gate requested for this project.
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
ENV_ORDER = ["city", "open", "mountain", "village", "warehouse", "forest"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed-baseline-summary")
    ap.add_argument("--fixed-candidate-summary")
    ap.add_argument("--external-baseline-summary", required=True)
    ap.add_argument("--external-candidate-summary", required=True)
    ap.add_argument("--min-fixed-delta", type=float, default=0.025)
    ap.add_argument("--min-external-delta", type=float, default=0.010)
    ap.add_argument("--max-env-drop", type=float, default=0.020)
    ap.add_argument("--label", default="candidate")
    return ap.parse_args()


def load_summary(path: str | None) -> dict | None:
    if not path:
        return None
    return json.loads(Path(path).read_text())


def rows_by_seed(summary: dict) -> dict[int, dict[str, object]]:
    rows = {}
    for group, items in summary.get("group_results", {}).items():
        env = GROUP_TO_ENV.get(group, group)
        for item in items:
            rows[int(item["seed"])] = {
                "env": env,
                "score": float(item.get("score", 0.0)),
                "success": bool(item.get("success", False)),
            }
    return rows


def env_means(summary: dict) -> dict[str, float]:
    out = {}
    group_summary = summary.get("group_summary", {})
    for group, env in GROUP_TO_ENV.items():
        if group in group_summary:
            out[env] = float(group_summary[group].get("avg_score", 0.0))
    return out


def macro(summary: dict) -> float:
    means = env_means(summary)
    return sum(means.values()) / max(len(means), 1)


def compare(baseline: dict, candidate: dict) -> dict[str, object]:
    base_rows = rows_by_seed(baseline)
    cand_rows = rows_by_seed(candidate)
    common = sorted(set(base_rows) & set(cand_rows))
    pos_flips = []
    neg_flips = []
    seed_deltas = []
    for seed in common:
        b = base_rows[seed]
        c = cand_rows[seed]
        delta = float(c["score"]) - float(b["score"])
        seed_deltas.append((seed, b["env"], delta, b["success"], c["success"]))
        if not b["success"] and c["success"]:
            pos_flips.append((seed, b["env"], round(delta, 6)))
        elif b["success"] and not c["success"]:
            neg_flips.append((seed, b["env"], round(delta, 6)))

    base_env = env_means(baseline)
    cand_env = env_means(candidate)
    env_delta = {
        env: cand_env.get(env, 0.0) - base_env.get(env, 0.0)
        for env in ENV_ORDER
        if env in base_env or env in cand_env
    }
    return {
        "baseline_macro": round(macro(baseline), 6),
        "candidate_macro": round(macro(candidate), 6),
        "macro_delta": round(macro(candidate) - macro(baseline), 6),
        "common_seeds": len(common),
        "positive_flips": pos_flips,
        "negative_flips": neg_flips,
        "env_delta": {k: round(v, 6) for k, v in env_delta.items()},
        "worst_env_delta": round(min(env_delta.values()) if env_delta else 0.0, 6),
    }


def main() -> None:
    args = parse_args()
    fixed = None
    if args.fixed_baseline_summary and args.fixed_candidate_summary:
        fixed = compare(
            load_summary(args.fixed_baseline_summary),
            load_summary(args.fixed_candidate_summary),
        )
    external = compare(
        load_summary(args.external_baseline_summary),
        load_summary(args.external_candidate_summary),
    )

    fixed_ok = fixed is None or (
        fixed["macro_delta"] >= args.min_fixed_delta and not fixed["negative_flips"]
    )
    external_ok = (
        external["macro_delta"] >= args.min_external_delta
        or (len(external["positive_flips"]) > len(external["negative_flips"]) and not external["negative_flips"])
    )
    no_regression_ok = external["worst_env_delta"] >= -args.max_env_drop
    decision = bool(fixed_ok and external_ok and no_regression_ok)
    result = {
        "label": args.label,
        "decision": "PASS_NUMERIC_GATE" if decision else "HOLD",
        "fixed": fixed,
        "external": external,
        "checks": {
            "fixed_ok": fixed_ok,
            "external_ok": external_ok,
            "no_regression_ok": no_regression_ok,
            "reproducibility_ok": False,
        },
        "note": "Reproducibility must be verified with an independent rerun before submit.",
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if decision else 1)


if __name__ == "__main__":
    main()
