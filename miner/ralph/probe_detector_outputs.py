#!/usr/bin/env python3
"""Probe champion vs fine-tuned detector outputs on initial observations."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "subnet"))
sys.path.insert(0, str(ROOT / "agent"))

from drone_agent import CAMERA_FOV_DEG, _cam_geom  # noqa: E402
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
    ap.add_argument("--seed-file", default="miner/state/eval_seeds.json")
    ap.add_argument("--champion", default="champion/model.pt")
    ap.add_argument("--variant", default="agent/model_ft.pt")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cpu")
    return ap.parse_args()


def run_model(model, depth: np.ndarray, state: np.ndarray, device: torch.device) -> np.ndarray:
    drone_position = state[:3].astype(np.float32)
    drone_rpy = state[3:6].astype(np.float32)
    cam_pos, cam_tgt, _, _, _ = _cam_geom(drone_position, drone_rpy)
    with torch.inference_mode():
        out, _m = model(
            torch.from_numpy(depth[None, ...]).to(device),
            torch.from_numpy(state[None, :]).to(device),
            torch.from_numpy(cam_pos[None, :]).to(device),
            torch.from_numpy(cam_tgt[None, :]).to(device),
            torch.tensor([CAMERA_FOV_DEG], dtype=torch.float32, device=device),
            None,
        )
    return np.asarray(out.detach().cpu().numpy()[0], dtype=np.float32)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    champion = torch.jit.load(str(ROOT / args.champion), map_location=device).eval()
    variant = torch.jit.load(str(ROOT / args.variant), map_location=device).eval()
    seed_data = json.loads((ROOT / args.seed_file).read_text())
    out_fh = open(ROOT / args.out, "w") if args.out else None
    try:
        for group, seeds in seed_data.items():
            typ = GROUP_TYPE[group]
            for seed in seeds:
                task = task_for_seed_and_type(sim_dt=SIM_DT, seed=int(seed), challenge_type=typ)
                env, obs = make_env_with_initial_obs(task, gui=False)
                try:
                    depth = np.asarray(obs["depth"], dtype=np.float32)
                    state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
                    champ_out = run_model(champion, depth, state, device)
                    var_out = run_model(variant, depth, state, device)
                    row = {
                        "group": group,
                        "seed": int(seed),
                        "champ_vis": float(champ_out[0]),
                        "var_vis": float(var_out[0]),
                        "vis_delta": float(var_out[0] - champ_out[0]),
                        "pos_delta": float(np.linalg.norm(var_out[1:4] - champ_out[1:4])),
                        "champ_pos_norm": float(np.linalg.norm(champ_out[1:4] - state[:3])),
                        "var_pos_norm": float(np.linalg.norm(var_out[1:4] - state[:3])),
                    }
                    line = json.dumps(row, sort_keys=True)
                    print(line)
                    if out_fh:
                        out_fh.write(line + "\n")
                finally:
                    env.close()
    finally:
        if out_fh:
            out_fh.close()


if __name__ == "__main__":
    main()
