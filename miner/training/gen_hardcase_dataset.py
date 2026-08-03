#!/usr/bin/env python3
"""Generate labeled detector data from exact benchmark seeds and an agent policy.

Unlike gen_dataset.py, this uses task_for_seed_and_type so the trajectories are
on the same hard seeds seen in probes. It is intended for targeted perception
training after identifying external failures.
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

from swarm.constants import DEPTH_MAX_M, DEPTH_MIN_M, SIM_DT  # noqa: E402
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
    ap.add_argument("--seed-file", required=True)
    ap.add_argument("--agent", default="agent/drone_agent.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--policy", choices=["agent", "approach"], default="agent")
    ap.add_argument("--keep-successes", action="store_true")
    return ap.parse_args()


def load_agent(path: Path):
    spec = importlib.util.spec_from_file_location("hardcase_agent", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load agent module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.DroneFlightController


def cam_basis(drone_pos, drone_quat):
    import pybullet as p

    rot = np.array(p.getMatrixFromQuaternion(drone_quat), dtype=np.float32).reshape(3, 3)
    fwd = rot @ np.array([1.0, 0.0, 0.0], dtype=np.float32)
    fwd /= np.linalg.norm(fwd) + 1e-9
    up_guess = rot @ np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(fwd, up_guess)
    right /= np.linalg.norm(right) + 1e-9
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up) + 1e-9
    cam_pos = np.asarray(drone_pos, dtype=np.float32) + fwd * 0.13 + up_guess * 0.05
    return cam_pos.astype(np.float32), fwd.astype(np.float32), right.astype(np.float32), up.astype(np.float32)


def label_frame(depth, drone_pos, drone_quat, pad_world, fov_deg: float = 90.0):
    cam_pos, fwd, right, up = cam_basis(drone_pos, drone_quat)
    rel = np.asarray(pad_world, dtype=np.float32) - cam_pos
    xc = float(rel @ right)
    yc = float(rel @ up)
    zc = float(rel @ fwd)
    pad_rel_cam = np.array([xc, yc, zc], dtype=np.float32)
    dist = float(np.linalg.norm(rel))
    visible = 0
    if zc > 0.2 and dist <= DEPTH_MAX_M:
        tan_h = np.tan(np.deg2rad(fov_deg) * 0.5)
        if abs(xc / zc) < tan_h and abs(yc / zc) < tan_h:
            h, w = depth.shape[:2]
            u = int((xc / (zc * tan_h) * 0.5 + 0.5) * (w - 1))
            v = int((-yc / (zc * tan_h) * 0.5 + 0.5) * (h - 1))
            if 0 <= u < w and 0 <= v < h:
                depth_m = DEPTH_MIN_M + float(depth[v, u, 0]) * (DEPTH_MAX_M - DEPTH_MIN_M)
                visible = int(depth_m >= dist - 1.5)
    return pad_rel_cam, np.asarray(pad_world, dtype=np.float32), visible, cam_pos, fwd


def load_pairs(seed_file: Path) -> list[tuple[int, int, str]]:
    data = json.loads(seed_file.read_text())
    pairs: list[tuple[int, int, str]] = []
    for group, seeds in data.items():
        typ = GROUP_TYPE[group]
        for seed in seeds:
            pairs.append((int(seed), typ, group))
    return pairs


def current_pad(env) -> np.ndarray:
    return np.asarray(getattr(env, "_current_platform_pos", env.GOAL_POS), dtype=np.float32)


def approach_action(obs, env, step: int) -> np.ndarray:
    """Cheap exact-env trajectory toward the real pad for high-visibility hardcase data."""
    drone_pos = np.asarray(env.pos[0], dtype=np.float64)
    pad = np.asarray(getattr(env, "_current_platform_pos", env.GOAL_POS), dtype=np.float64)
    rel = pad - drone_pos
    horiz = float(np.linalg.norm(rel[:2]))
    yaw = float(np.arctan2(rel[1], rel[0])) / np.pi
    yaw += 0.15 * np.sin(step * 0.03)
    if horiz > 2.5:
        target = np.array([rel[0], rel[1], (pad[2] + 2.5) - drone_pos[2]], dtype=np.float64)
        target /= np.linalg.norm(target) + 1e-9
        return np.array([[target[0], target[1], target[2], 0.85, yaw]], dtype=np.float32)
    target = np.array([rel[0] * 0.2, rel[1] * 0.2, -1.0], dtype=np.float64)
    target /= np.linalg.norm(target) + 1e-9
    return np.array([[target[0], target[1], target[2], 0.4, yaw]], dtype=np.float32)


def main() -> None:
    args = parse_args()
    os.chdir(ROOT)
    agent_cls = load_agent((ROOT / args.agent).resolve()) if args.policy == "agent" else None
    pairs = load_pairs((ROOT / args.seed_file).resolve())

    depth_rows = []
    state_rows = []
    cam_pos_rows = []
    cam_fwd_rows = []
    rel_rows = []
    pad_rows = []
    visible_rows = []
    meta_rows = []

    for idx, (seed, challenge_type, group) in enumerate(pairs, start=1):
        agent = agent_cls() if agent_cls is not None else None
        if agent is not None and hasattr(agent, "reset"):
            agent.reset()
        task = task_for_seed_and_type(sim_dt=SIM_DT, seed=seed, challenge_type=challenge_type)
        env, obs = make_env_with_initial_obs(task, gui=False)
        success = False
        frames_before_seed = len(depth_rows)
        try:
            for step in range(args.max_steps):
                if step % args.stride == 0:
                    depth = np.asarray(obs["depth"], dtype=np.float32)
                    state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
                    pad = current_pad(env)
                    prc, pw, vis, cam_pos, fwd = label_frame(
                        depth,
                        np.asarray(env.pos[0], dtype=np.float32),
                        np.asarray(env.quat[0], dtype=np.float32),
                        pad,
                    )
                    depth_rows.append(depth.astype(np.float16))
                    state_rows.append(state.astype(np.float16))
                    cam_pos_rows.append(cam_pos)
                    cam_fwd_rows.append(fwd)
                    rel_rows.append(prc)
                    pad_rows.append(pw)
                    visible_rows.append(vis)
                    meta_rows.append((seed, challenge_type, step))

                if args.policy == "agent":
                    action = np.asarray(agent.act(obs), dtype=np.float32).reshape(1, 5)
                else:
                    action = approach_action(obs, env, step)
                obs, _reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    success = bool(info.get("success", False))
                    break
        finally:
            env.close()

        if args.policy == "agent" and success and not args.keep_successes:
            keep = frames_before_seed
            del depth_rows[keep:]
            del state_rows[keep:]
            del cam_pos_rows[keep:]
            del cam_fwd_rows[keep:]
            del rel_rows[keep:]
            del pad_rows[keep:]
            del visible_rows[keep:]
            del meta_rows[keep:]

        print(
            f"{idx}/{len(pairs)} seed={seed} type={challenge_type} "
            f"policy={args.policy} success={success} frames={len(depth_rows)} "
            f"vis_rate={np.mean(visible_rows) if visible_rows else 0.0:.3f}",
            flush=True,
        )

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        depth=np.array(depth_rows, dtype=np.float16),
        state=np.array(state_rows, dtype=np.float16),
        cam_pos=np.array(cam_pos_rows, dtype=np.float32),
        cam_fwd=np.array(cam_fwd_rows, dtype=np.float32),
        pad_rel_cam=np.array(rel_rows, dtype=np.float32),
        pad_world=np.array(pad_rows, dtype=np.float32),
        visible=np.array(visible_rows, dtype=np.int8),
        meta=np.array(meta_rows, dtype=np.int32),
    )
    print(f"saved {out}: frames={len(depth_rows)} vis_rate={np.mean(visible_rows) if visible_rows else 0.0:.3f}")


if __name__ == "__main__":
    main()
