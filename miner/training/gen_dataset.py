#!/usr/bin/env python3
"""Genera dataset etiquetado para reentrenar el detector de pad de SN124.

Conduce el simulador con el agente campeón (trayectorias realistas) y registra por frame:
  entrada:  depth (128x128x1), state (141), cam_pos(3), cam_fwd(3) (geometría de cámara)
  etiqueta: pad_rel_cam (3)  -> posición del pad en frame cámara (lo que el detector debe regresar)
            pad_world (3), visible (0/1)

Visibilidad = pad dentro del FOV + rango (<=20m) + no ocluido (depth del píxel ~ distancia al pad).
CPU-only. Uso: python gen_dataset.py --seeds 100 --out miner/training/data/shard0.npz
"""
from __future__ import annotations
import argparse, importlib.util, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "subnet"))

from swarm.utils.env_factory import make_env_with_initial_obs
from swarm.validator.task_gen import random_task
from swarm.constants import SIM_DT, HORIZON_SEC, CAMERA_FOV_BASE, DEPTH_MIN_M, DEPTH_MAX_M

def load_champion():
    # campeón ORIGINAL (champion/), no el agent/ modificado, para datos on-distribution
    p = os.path.join(ROOT, "champion", "drone_agent.py")
    spec = importlib.util.spec_from_file_location("champ_agent", p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def cam_basis(drone_pos, drone_quat):
    """Replica la cámara frontal del dron: forward+right+up y posición de cámara."""
    import pybullet as p
    R = np.array(p.getMatrixFromQuaternion(drone_quat)).reshape(3, 3)
    fwd = R @ np.array([1.0, 0, 0]); fwd /= np.linalg.norm(fwd) + 1e-9
    up_guess = R @ np.array([0, 0, 1.0])
    right = np.cross(fwd, up_guess); right /= np.linalg.norm(right) + 1e-9
    up = np.cross(right, fwd); up /= np.linalg.norm(up) + 1e-9
    cam_pos = np.asarray(drone_pos) + fwd * 0.13 + up_guess * 0.05
    return cam_pos.astype(np.float32), fwd.astype(np.float32), right.astype(np.float32), up.astype(np.float32)

def label_frame(depth, drone_pos, drone_quat, pad_world, fov_deg=90.0):
    cam_pos, fwd, right, up = cam_basis(drone_pos, drone_quat)
    rel = np.asarray(pad_world, dtype=np.float32) - cam_pos
    # frame cámara: x=right, y=up, z=forward
    xc = float(rel @ right); yc = float(rel @ up); zc = float(rel @ fwd)
    pad_rel_cam = np.array([xc, yc, zc], dtype=np.float32)
    dist = float(np.linalg.norm(rel))
    visible = 0
    if zc > 0.2 and dist <= DEPTH_MAX_M:
        tan_h = np.tan(np.deg2rad(fov_deg) * 0.5)
        if abs(xc / zc) < tan_h and abs(yc / zc) < tan_h:
            # oclusión: depth en el píxel proyectado ~ dist?
            H, W = depth.shape[:2]
            u = int((xc / (zc * tan_h) * 0.5 + 0.5) * (W - 1))
            v = int((-yc / (zc * tan_h) * 0.5 + 0.5) * (H - 1))
            if 0 <= u < W and 0 <= v < H:
                d_norm = float(depth[v, u, 0])
                d_m = DEPTH_MIN_M + d_norm * (DEPTH_MAX_M - DEPTH_MIN_M)
                if d_m >= dist - 1.5:  # nada más cercano ocluyendo (margen 1.5m)
                    visible = 1
    return pad_rel_cam, np.asarray(pad_world, dtype=np.float32), visible, cam_pos, fwd

def scripted_action(obs, t):
    """Política rápida (sin NN): volar hacia el área de búsqueda + subir + barrer con yaw.
    Genera viewpoints de aproximación/búsqueda para el detector, barato."""
    state = np.asarray(obs["state"], dtype=np.float32).ravel()
    sa = state[-3:].astype(np.float64)            # vector al área (ruidoso)
    d = float(np.linalg.norm(sa))
    yaw = float(np.arctan2(sa[1], sa[0])) / np.pi  # apuntar al área
    if d > 6.0:
        dirv = sa / (d + 1e-9); dirv[2] += 0.3      # avanzar + algo de subida
        dirv = dirv / (np.linalg.norm(dirv) + 1e-9)
        return np.array([[dirv[0], dirv[1], dirv[2], 0.9, yaw]], dtype=np.float32)
    # cerca: barrer girando en sitio (sweep de cámara)
    spin = ((t // 30) % 8) / 8.0 * 2 - 1.0
    return np.array([[0.0, 0.0, 0.0, 0.15, float(spin)]], dtype=np.float32)


def approach_action(obs, env, t):
    """Política rápida que usa la posición REAL del pad (del env): vuela hacia él y desciende.
    Captura vistas de aproximación cercanas (alto vis_rate) sin la inferencia lenta del campeón."""
    dpos = np.asarray(env.pos[0], dtype=np.float64)
    pad = np.asarray(getattr(env, "_current_platform_pos", env.GOAL_POS), dtype=np.float64)
    rel = pad - dpos
    horiz = float(np.linalg.norm(rel[:2]))
    yaw = float(np.arctan2(rel[1], rel[0])) / np.pi
    # pequeña oscilación de yaw para diversidad de vistas
    yaw += 0.15 * np.sin(t * 0.03)
    if horiz > 2.5:
        target_z = pad[2] + 2.5                     # acercarse manteniéndose ~2.5m por encima
        d = np.array([rel[0], rel[1], (target_z - dpos[2])])
        d /= np.linalg.norm(d) + 1e-9
        return np.array([[d[0], d[1], d[2], 0.85, yaw]], dtype=np.float32)
    else:                                           # encima del pad: descender
        d = np.array([rel[0] * 0.2, rel[1] * 0.2, -1.0]); d /= np.linalg.norm(d) + 1e-9
        return np.array([[d[0], d[1], d[2], 0.4, yaw]], dtype=np.float32)


def run(seeds, out, max_steps, stride, policy="scripted"):
    D, S, CP, CF, PRC, PW, VIS = [], [], [], [], [], [], []
    for si, seed in enumerate(seeds):
        try:
            task = random_task(sim_dt=SIM_DT, seed=int(seed))
            env, obs = make_env_with_initial_obs(task, gui=False)
            agent = None
            if policy == "champion":
                agent = load_champion().DroneFlightController(); agent.reset()
            for t in range(max_steps):
                if t % stride == 0:
                    depth = np.asarray(obs["depth"], dtype=np.float32)
                    state = np.asarray(obs["state"], dtype=np.float32).ravel()
                    dpos = np.asarray(env.pos[0], dtype=np.float32)
                    dquat = np.asarray(env.quat[0], dtype=np.float32)
                    pad = np.asarray(getattr(env, "_current_platform_pos", env.GOAL_POS), dtype=np.float32)
                    prc, pw, vis, cam_pos, fwd = label_frame(depth, dpos, dquat, pad)
                    D.append(depth.astype(np.float16)); S.append(state.astype(np.float16))
                    CP.append(cam_pos); CF.append(fwd); PRC.append(prc); PW.append(pw); VIS.append(vis)
                if policy == "champion":
                    action = np.asarray(agent.act(obs), dtype=np.float32).reshape(1, 5)
                elif policy == "approach":
                    action = approach_action(obs, env, t)
                else:
                    action = scripted_action(obs, t)
                obs, r, term, trunc, info = env.step(action)
                if term or trunc:
                    break
            env.close()
        except Exception as e:
            print(f"seed {seed} error: {repr(e)[:160]}")
            continue
        if (si + 1) % 5 == 0:
            print(f"  {si+1}/{len(seeds)} seeds, {len(D)} frames, vis_rate={np.mean(VIS):.2f}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out,
        depth=np.array(D, dtype=np.float16), state=np.array(S, dtype=np.float16),
        cam_pos=np.array(CP, dtype=np.float32), cam_fwd=np.array(CF, dtype=np.float32),
        pad_rel_cam=np.array(PRC, dtype=np.float32), pad_world=np.array(PW, dtype=np.float32),
        visible=np.array(VIS, dtype=np.int8))
    print(f"GUARDADO {out}: {len(D)} frames, vis_rate={np.mean(VIS):.3f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-start", type=int, default=100000)
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--out", default="miner/training/data/shard.npz")
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--stride", type=int, default=5)  # 1 frame cada 5 (10Hz)
    ap.add_argument("--policy", default="scripted", choices=["scripted", "champion", "approach"])
    a = ap.parse_args()
    seeds = list(range(a.seed_start, a.seed_start + a.seeds))
    run(seeds, a.out, a.max_steps, a.stride, a.policy)
