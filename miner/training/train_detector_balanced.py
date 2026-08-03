#!/usr/bin/env python3
"""Train a higher-capacity auxiliary pad detector with balanced visible batches.

This is for the fallback-detector path, not a replacement for champion/model.pt.
It exports a TorchScript net with forward(depth_chw, state) -> (vis_logit, rel_cam_m).
"""
from __future__ import annotations

import argparse
import glob
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride, 1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
        )
        self.skip = (
            nn.Conv2d(in_ch, out_ch, 1, stride)
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class BalancedDepthStateNet(nn.Module):
    def __init__(self, state_dim: int = 141, rel_scale: float = 20.0):
        super().__init__()
        self.rel_scale = float(rel_scale)
        self.cnn = nn.Sequential(
            ConvBlock(1, 32, 2),
            ConvBlock(32, 64, 2),
            ConvBlock(64, 128, 2),
            ConvBlock(128, 128, 2),
            ConvBlock(128, 192, 2),
            nn.AdaptiveAvgPool2d(3),
            nn.Flatten(),
        )
        self.smlp = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(192 * 9 + 128, 384),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(384, 192),
            nn.SiLU(),
            nn.Linear(192, 4),
        )

    def forward(self, depth_chw: torch.Tensor, state: torch.Tensor):
        f = self.cnn(depth_chw)
        s = self.smlp(state)
        o = self.head(torch.cat([f, s], dim=1))
        vis_logit = o[:, 0:1]
        rel = o[:, 1:4] * self.rel_scale
        return vis_logit, rel


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="miner/training/data/*.npz")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batches-per-epoch", type=int, default=300)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--visible-frac", type=float, default=0.65)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--pos-loss-weight", type=float, default=8.0)
    ap.add_argument("--near-power", type=float, default=1.5)
    ap.add_argument("--out", default="miner/training/out/detector_balanced.pt")
    ap.add_argument("--source", default="", help="Optional TorchScript checkpoint to continue from.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=7001)
    return ap.parse_args()


def load_data(pattern: str):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no data matched {pattern}")
    depth, state, rel, vis = [], [], [], []
    for path in files:
        z = np.load(path)
        depth.append(z["depth"])
        state.append(z["state"].astype(np.float32))
        rel.append(z["pad_rel_cam"].astype(np.float32))
        vis.append(z["visible"].astype(np.float32))
    d = np.concatenate(depth).transpose(0, 3, 1, 2)
    s = np.concatenate(state)
    r = np.concatenate(rel)
    v = np.concatenate(vis)
    return d, s, r, v


def batch_indices(rng: np.random.Generator, visible_idx, hidden_idx, bs: int, visible_frac: float):
    n_vis = min(len(visible_idx), int(round(bs * visible_frac)))
    n_hid = bs - n_vis
    vi = rng.choice(visible_idx, size=n_vis, replace=len(visible_idx) < n_vis)
    hi = rng.choice(hidden_idx, size=n_hid, replace=len(hidden_idx) < n_hid)
    idx = np.concatenate([vi, hi])
    rng.shuffle(idx)
    return idx


def to_tensors(d, s, r, v, idx, device):
    return (
        torch.from_numpy(d[idx]).float().to(device, non_blocking=True),
        torch.from_numpy(s[idx]).to(device, non_blocking=True),
        torch.from_numpy(r[idx]).to(device, non_blocking=True),
        torch.from_numpy(v[idx]).to(device, non_blocking=True),
    )


def evaluate(net, d, s, r, v, idx, device, bs: int = 2048):
    net.eval()
    correct = 0
    total = 0
    pos_err_sum = 0.0
    pos_count = 0
    with torch.no_grad():
        for off in range(0, len(idx), bs):
            bidx = idx[off : off + bs]
            bd, bs_, br, bv = to_tensors(d, s, r, v, bidx, device)
            vl, pred = net(bd, bs_)
            prob = torch.sigmoid(vl[:, 0])
            correct += int(((prob > 0.5).float() == bv).sum().item())
            total += int(bv.numel())
            mask = bv > 0.5
            if bool(mask.any()):
                pos_err_sum += float(torch.linalg.norm(pred[mask] - br[mask], dim=1).sum().item())
                pos_count += int(mask.sum().item())
    return correct / max(total, 1), pos_err_sum / max(pos_count, 1), pos_count


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    d, s, r, v = load_data(args.data)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(v))
    n_val = min(max(4000, len(v) // 10), len(v) // 5)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    visible_idx = train_idx[v[train_idx] > 0.5]
    hidden_idx = train_idx[v[train_idx] <= 0.5]
    print(
        f"dataset frames={len(v)} vis_rate={v.mean():.3f} "
        f"train_visible={len(visible_idx)} train_hidden={len(hidden_idx)} "
        f"val={len(val_idx)} device={args.device}",
        flush=True,
    )

    device = torch.device(args.device)
    net = BalancedDepthStateNet(s.shape[1]).to(device)
    if args.source:
        source = torch.jit.load(args.source, map_location="cpu")
        net.load_state_dict(source.state_dict())
        print(f"loaded source checkpoint: {args.source}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_err = float("inf")
    best_state = None
    train_rng = np.random.default_rng(args.seed + 1)

    for ep in range(1, args.epochs + 1):
        net.train()
        loss_sum = 0.0
        vis_sum = 0.0
        pos_sum = 0.0
        for _ in range(args.batches_per_epoch):
            idx = batch_indices(train_rng, visible_idx, hidden_idx, args.bs, args.visible_frac)
            bd, bs_, br, bv = to_tensors(d, s, r, v, idx, device)
            vl, pred = net(bd, bs_)
            loss_v = F.binary_cross_entropy_with_logits(vl[:, 0], bv)
            mask = bv > 0.5
            if bool(mask.any()):
                dist = torch.linalg.norm(br[mask], dim=1)
                weight = torch.pow(1.0 / (dist + 0.75), args.near_power).clamp(0.02, 2.0)
                err = F.smooth_l1_loss(pred[mask], br[mask], reduction="none").mean(dim=1)
                loss_p = (weight * err).mean()
            else:
                loss_p = torch.zeros((), dtype=torch.float32, device=device)
            loss = loss_v + args.pos_loss_weight * loss_p
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            loss_sum += float(loss.detach().cpu())
            vis_sum += float(loss_v.detach().cpu())
            pos_sum += float(loss_p.detach().cpu())

        acc, pos_err, pos_count = evaluate(net, d, s, r, v, val_idx, device)
        print(
            f"ep{ep}/{args.epochs} loss={loss_sum/args.batches_per_epoch:.4f} "
            f"vis={vis_sum/args.batches_per_epoch:.4f} "
            f"pos={pos_sum/args.batches_per_epoch:.4f} "
            f"val_vis_acc={acc:.3f} val_pos_err={pos_err:.3f}m "
            f"val_visible_count={pos_count}",
            flush=True,
        )
        if pos_count > 0 and pos_err < best_err:
            best_err = pos_err
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    if best_state is not None:
        net.load_state_dict(best_state)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    net.eval().cpu()
    torch.jit.save(torch.jit.script(net), out)
    print(f"saved {out} best_val_pos_err={best_err:.3f}m", flush=True)


if __name__ == "__main__":
    main()
