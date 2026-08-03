#!/usr/bin/env python3
"""Trace one Swarm benchmark seed with internal agent state.

This is a debugging tool only. It runs outside the submission sandbox and uses
the local simulator to expose true pad distance plus selected agent internals.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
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
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--type", type=int, required=True)
    ap.add_argument("--max-steps", type=int, default=int(HORIZON_SEC / SIM_DT))
    ap.add_argument("--interval", type=int, default=250)
    ap.add_argument("--jsonl-out", default="")
    return ap.parse_args()


def load_agent(path: Path):
    spec = importlib.util.spec_from_file_location("trace_agent", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load agent module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    agent = mod.DroneFlightController()

    def attach_trace(target):
        if not hasattr(target, "_find_platform"):
            return
        original_find_platform = target._find_platform

        def traced_find_platform(depth, state):
            result = original_find_platform(depth, state)
            target._trace_last_predict = result
            return result

        target._find_platform = traced_find_platform
        target._trace_last_predict = None

    attach_trace(agent)
    attach_trace(getattr(agent, "_agent_pt", None))
    attach_trace(getattr(agent, "_agent_onnx", None))
    agent._trace_last_predict = None
    agent.reset()
    return agent


def safe_attr(obj, name, default=None):
    try:
        return getattr(obj, name)
    except Exception:
        return default


def current_pad(env) -> np.ndarray:
    return np.asarray(getattr(env, "_current_platform_pos", env.GOAL_POS), dtype=np.float32)


def active_trace_agent(agent):
    onnx_agent = safe_attr(agent, "_agent_onnx")
    pt_agent = safe_attr(agent, "_agent_pt")
    if onnx_agent is None or pt_agent is None:
        return agent
    label = safe_attr(onnx_agent, "_map_prediction_label")
    pt_labels = tuple(safe_attr(sys.modules.get(agent.__class__.__module__), "_PT_LABELS", ()))
    if label is None or label in pt_labels:
        return pt_agent
    return onnx_agent


def row_for(step: int, obs: dict, env, agent, action=None) -> dict[str, object]:
    trace_agent = active_trace_agent(agent)
    onnx_agent = safe_attr(agent, "_agent_onnx")
    state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
    drone_pos = np.asarray(state[:3], dtype=np.float32)
    pad = current_pad(env)
    platform_position = safe_attr(trace_agent, "platform_position")
    landing_platform = safe_attr(trace_agent, "landing_platform")
    landing_anchor = safe_attr(trace_agent, "_landing_platform_position")
    row = {
        "step": step,
        "t": round(step * SIM_DT, 3),
        "mode": safe_attr(trace_agent, "_mode", ""),
        "router_label": safe_attr(onnx_agent, "_map_prediction_label"),
        "router_prob": round(float(safe_attr(onnx_agent, "_map_prediction_probability", 0.0) or 0.0), 4),
        "active_branch": "pt" if trace_agent is safe_attr(agent, "_agent_pt") else ("onnx" if trace_agent is onnx_agent else "single"),
        "drone_pos": [round(float(x), 3) for x in drone_pos],
        "rpy": [round(float(x), 3) for x in state[3:6]],
        "vel": [round(float(x), 3) for x in state[6:9]],
        "pad": [round(float(x), 3) for x in pad],
        "true_dist": round(float(np.linalg.norm(pad - drone_pos)), 3),
        "true_hdist": round(float(np.linalg.norm((pad - drone_pos)[:2])), 3),
        "search_vec_dist": round(float(np.linalg.norm(state[-3:])), 3),
        "see_P": bool(safe_attr(trace_agent, "see_P", False)),
        "is_find_P": bool(safe_attr(trace_agent, "is_find_P", False)),
        "track_score": int(safe_attr(trace_agent, "_track_score", 0) or 0),
        "lost_step": int(safe_attr(trace_agent, "platform_lost_step", 0) or 0),
        "search_stage": int(safe_attr(trace_agent, "search_stage", 0) or 0),
        "rot_count": int(safe_attr(trace_agent, "search_state_0_rot_count", 0) or 0),
        "goal_return": bool(safe_attr(trace_agent, "_goal_return_mode", False)),
        "blind_steps": int(safe_attr(trace_agent, "_blind_landing_commit_steps", 0) or 0),
        "use_ft": safe_attr(trace_agent, "_use_ft_model", None),
        "use_aux": safe_attr(trace_agent, "_use_aux_fallback", None),
        "aux_used": bool(safe_attr(trace_agent, "_aux_detector_used", False)),
        "warehouse_hold": safe_attr(trace_agent, "_warehouse_anchor_hold_enabled", None),
        "warehouse_hold_steps": int(safe_attr(trace_agent, "_warehouse_anchor_hold_steps", 0) or 0),
        "stable_t": round(float(safe_attr(env, "_landing_stable_time", 0.0) or 0.0), 3),
    }
    if platform_position is not None:
        pp = np.asarray(platform_position, dtype=np.float32)
        row["platform_err"] = round(float(np.linalg.norm(pp - pad)), 3)
        row["platform_herr"] = round(float(np.linalg.norm((pp - pad)[:2])), 3)
    if landing_platform is not None:
        lp = np.asarray(landing_platform, dtype=np.float32)
        row["landing_err"] = round(float(np.linalg.norm(lp - pad)), 3)
    if landing_anchor is not None:
        la = np.asarray(landing_anchor, dtype=np.float32)
        row["anchor_err"] = round(float(np.linalg.norm(la - pad)), 3)
        row["anchor_hdist"] = round(float(np.linalg.norm((la - drone_pos)[:2])), 3)
    if action is not None:
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        row["action"] = [round(float(x), 3) for x in a]
    prediction = safe_attr(trace_agent, "_trace_last_predict")
    if prediction is not None:
        try:
            pr, tr, pv, pq = prediction
            row["pred_prob"] = round(float(pr), 4)
            pred = np.asarray(tr, dtype=np.float32)
            row["pred_err"] = round(float(np.linalg.norm(pred - pad)), 3)
            row["pred_herr"] = round(float(np.linalg.norm((pred - pad)[:2])), 3)
            cov = np.asarray(pv, dtype=np.float32).reshape(-1)
            row["pred_cov_norm"] = round(float(np.linalg.norm(cov)), 3)
        except Exception:
            row["pred_parse_error"] = True
    return row


def main() -> None:
    args = parse_args()
    os.chdir(ROOT)
    agent = load_agent((ROOT / args.agent).resolve())
    task = task_for_seed_and_type(
        sim_dt=SIM_DT,
        seed=int(args.seed),
        challenge_type=int(args.type),
    )
    env, obs = make_env_with_initial_obs(task, gui=False)
    out_fh = open(args.jsonl_out, "w") if args.jsonl_out else None

    best_hdist = float("inf")
    best_dist = float("inf")
    final = {}
    try:
        for step in range(args.max_steps):
            action = np.asarray(agent.act(obs), dtype=np.float32).reshape(1, 5)
            pad = current_pad(env)
            drone_pos = np.asarray(obs["state"], dtype=np.float32).reshape(-1)[:3]
            best_hdist = min(best_hdist, float(np.linalg.norm((pad - drone_pos)[:2])))
            best_dist = min(best_dist, float(np.linalg.norm(pad - drone_pos)))

            if step % args.interval == 0:
                row = row_for(step, obs, env, agent, action)
                print(json.dumps(row, sort_keys=True))
                if out_fh:
                    out_fh.write(json.dumps(row, sort_keys=True) + "\n")

            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                final = {
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "reward": float(reward),
                    "info": info,
                    "step": step + 1,
                    "t": round((step + 1) * SIM_DT, 3),
                    "best_hdist": round(best_hdist, 3),
                    "best_dist": round(best_dist, 3),
                }
                break
        else:
            final = {"terminated": False, "truncated": True, "step": args.max_steps}
    finally:
        if out_fh:
            out_fh.close()
        env.close()

    final.update(row_for(int(final.get("step", 0)), obs, env, agent))
    print("FINAL " + json.dumps(final, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
