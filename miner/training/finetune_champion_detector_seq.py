#!/usr/bin/env python3
"""Fine-tuning secuencial del detector campeón.

Entrena ventanas cortas manteniendo el estado recurrente `M` dentro de cada
ventana. Esto preserva la ventaja clave del detector campeón: recordar el pad
cuando sale del FOV o queda bajo el dron.
"""
from __future__ import annotations

import argparse
import glob
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


CAMERA_FOV_DEG = 90.0


@dataclass(frozen=True)
class SeqRef:
    file_index: int
    start: int
    length: int


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="miner/training/data/*.npz")
    ap.add_argument("--source", default="champion/model.pt")
    ap.add_argument("--out", default="agent/model_finetuned_seq.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-6)
    ap.add_argument("--train-prefixes", default="gold_detector_2")
    ap.add_argument("--distill-weight", type=float, default=1.0)
    ap.add_argument("--pos-weight", type=float, default=1.0)
    ap.add_argument("--visible-bce-weight", type=float, default=1.0)
    ap.add_argument("--hidden-bce-weight", type=float, default=1.0)
    ap.add_argument("--memory-steps", type=int, default=0)
    ap.add_argument("--memory-pos-weight", type=float, default=0.0)
    ap.add_argument("--memory-visible-target", action="store_true")
    ap.add_argument("--memory-bce-weight", type=float, default=1.0)
    ap.add_argument("--accum-steps", type=int, default=8)
    ap.add_argument("--train-seqs", type=int, default=1024)
    ap.add_argument("--val-seqs", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=8)
    ap.add_argument("--target-visible-seq-frac", type=float, default=0.5)
    ap.add_argument("--log-every", type=int, default=16)
    ap.add_argument("--seed", type=int, default=4321)
    return ap.parse_args()


def discover_files(pattern: str) -> list[Path]:
    files = [Path(p) for p in sorted(glob.glob(pattern))]
    if not files:
        raise FileNotFoundError(f"no training shards found for pattern: {pattern}")
    return files


def build_seq_index(
    files: list[Path],
    *,
    train_seqs: int,
    val_seqs: int,
    seq_len: int,
    target_visible_seq_frac: float,
    seed: int,
) -> tuple[list[SeqRef], list[SeqRef], dict[str, int]]:
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if not 0.0 <= target_visible_seq_frac <= 1.0:
        raise ValueError("target_visible_seq_frac must be in [0,1]")

    rng = random.Random(seed)
    visible: list[SeqRef] = []
    hidden: list[SeqRef] = []
    total_windows = 0
    for file_index, path in enumerate(files):
        with np.load(path) as z:
            vis = z["visible"].astype(bool)
        if len(vis) < seq_len:
            continue
        # Sample starts at seq_len stride to reduce near-duplicates and avoid huge indexes.
        for start in range(0, len(vis) - seq_len + 1, seq_len):
            ref = SeqRef(file_index, start, seq_len)
            if bool(vis[start:start + seq_len].any()):
                visible.append(ref)
            else:
                hidden.append(ref)
            total_windows += 1

    rng.shuffle(visible)
    rng.shuffle(hidden)

    def pick(total: int) -> tuple[list[SeqRef], int, int]:
        want_visible = int(round(total * target_visible_seq_frac))
        visible_count = min(want_visible, len(visible), total)
        hidden_count = min(total - visible_count, len(hidden))
        if visible_count + hidden_count < total:
            extra_visible = min(total - visible_count - hidden_count, len(visible) - visible_count)
            visible_count += max(extra_visible, 0)
        picked = visible[:visible_count] + hidden[:hidden_count]
        del visible[:visible_count]
        del hidden[:hidden_count]
        rng.shuffle(picked)
        return picked, visible_count, hidden_count

    val_refs, val_v, val_h = pick(min(val_seqs, total_windows))
    train_refs, train_v, train_h = pick(min(train_seqs, max(0, total_windows - len(val_refs))))
    counts = {
        "train_visible_seq": train_v,
        "train_hidden_seq": train_h,
        "val_visible_seq": val_v,
        "val_hidden_seq": val_h,
        "total_windows": total_windows,
    }
    return train_refs, val_refs, counts


def load_seq(files: list[Path], ref: SeqRef) -> dict[str, torch.Tensor | np.ndarray]:
    path = files[ref.file_index]
    sl = slice(ref.start, ref.start + ref.length)
    with np.load(path) as z:
        cam_pos = z["cam_pos"][sl].astype(np.float32, copy=False)
        cam_fwd = z["cam_fwd"][sl].astype(np.float32, copy=False)
        return {
            "depth": z["depth"][sl].astype(np.float32, copy=False),
            "state": z["state"][sl].astype(np.float32, copy=False),
            "cam_pos": cam_pos,
            "cam_tgt": (cam_pos + cam_fwd).astype(np.float32, copy=False),
            "pad_world": z["pad_world"][sl].astype(np.float32, copy=False),
            "visible": z["visible"][sl].astype(np.float32, copy=False),
        }


def seq_to_device(seq: dict[str, np.ndarray], device: torch.device, i: int) -> dict[str, torch.Tensor]:
    return {
        "depth": torch.from_numpy(seq["depth"][i:i + 1]).to(device),
        "state": torch.from_numpy(seq["state"][i:i + 1]).to(device),
        "cam_pos": torch.from_numpy(seq["cam_pos"][i:i + 1]).to(device),
        "cam_tgt": torch.from_numpy(seq["cam_tgt"][i:i + 1]).to(device),
        "fov": torch.tensor([CAMERA_FOV_DEG], dtype=torch.float32, device=device),
        "pad_world": torch.from_numpy(seq["pad_world"][i:i + 1]).to(device),
        "visible": torch.tensor([[float(seq["visible"][i])]], dtype=torch.float32, device=device),
    }


def configure_trainable(model: torch.jit.RecursiveScriptModule, prefixes: tuple[str, ...]) -> list[torch.nn.Parameter]:
    trainable: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        should_train = any(name.startswith(prefix) for prefix in prefixes)
        param.requires_grad_(should_train)
        if should_train:
            trainable.append(param)
    if not trainable:
        raise ValueError(f"no parameters matched train prefixes: {prefixes}")
    return trainable


def detach_recurrent_state(state):
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.detach()
    if isinstance(state, tuple):
        return tuple(detach_recurrent_state(item) for item in state)
    if isinstance(state, list):
        return [detach_recurrent_state(item) for item in state]
    return state


def reset_internal_state(model: torch.jit.RecursiveScriptModule) -> None:
    if hasattr(model, "M") and isinstance(model.M, torch.Tensor):
        model.M = model.M.detach().clone()


def detach_internal_state(model: torch.jit.RecursiveScriptModule) -> None:
    if hasattr(model, "M"):
        model.M = detach_recurrent_state(model.M)


def frame_loss(
    student_out: torch.Tensor,
    teacher_out: torch.Tensor,
    pad_world: torch.Tensor,
    visible_target: torch.Tensor,
    cam_pos: torch.Tensor,
    *,
    pos_supervision: bool,
    pos_weight_scale: float,
    distill_weight: float,
    pos_weight: float,
    bce_weight_value: float,
) -> tuple[torch.Tensor, float, float]:
    prob = student_out[:, 0:1].clamp(1e-5, 1.0 - 1e-5)
    bce_weight = torch.full_like(visible_target, float(bce_weight_value))
    vis_loss = F.binary_cross_entropy(prob, visible_target, weight=bce_weight)
    if pos_supervision:
        dist = torch.linalg.norm(pad_world - cam_pos, dim=1, keepdim=True)
        near_weight = 1.0 / (dist + 1.0)
        pos_loss = (
            float(pos_weight_scale)
            * near_weight
            * F.smooth_l1_loss(student_out[:, 1:4], pad_world, reduction="none")
        ).mean()
    else:
        pos_loss = torch.zeros((), dtype=student_out.dtype, device=student_out.device)
    distill_loss = F.mse_loss(student_out, teacher_out)
    loss = vis_loss + pos_weight * pos_loss + distill_weight * distill_loss
    return loss, float(vis_loss.detach().cpu()), float(pos_loss.detach().cpu())


def run_sequence(
    teacher: torch.jit.RecursiveScriptModule,
    student: torch.jit.RecursiveScriptModule,
    seq: dict[str, np.ndarray],
    device: torch.device,
    *,
    train: bool,
    distill_weight: float,
    pos_weight: float,
    visible_bce_weight: float,
    hidden_bce_weight: float,
    memory_steps: int,
    memory_pos_weight: float,
    memory_visible_target: bool,
    memory_bce_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    m_teacher = None
    m_student = None
    total_loss = torch.zeros((), dtype=torch.float32, device=device)
    vis_loss_sum = 0.0
    pos_loss_sum = 0.0
    correct = 0.0
    pos_err = 0.0
    visible_count = 0.0
    memory_count = 0.0
    last_visible_age: int | None = None

    context = torch.enable_grad() if train else torch.no_grad()
    reset_internal_state(teacher)
    reset_internal_state(student)
    with context:
        for i in range(len(seq["visible"])):
            batch = seq_to_device(seq, device, i)
            with torch.no_grad():
                teacher_out, m_teacher = teacher(
                    batch["depth"], batch["state"], batch["cam_pos"], batch["cam_tgt"], batch["fov"], m_teacher
                )
                m_teacher = detach_recurrent_state(m_teacher)
                detach_internal_state(teacher)
            student_out, m_student = student(
                batch["depth"], batch["state"], batch["cam_pos"], batch["cam_tgt"], batch["fov"], m_student
            )
            m_student = detach_recurrent_state(m_student)
            detach_internal_state(student)
            target_vis = float(batch["visible"].detach().cpu().item())
            raw_visible = target_vis > 0.5
            if raw_visible:
                last_visible_age = 0
            elif last_visible_age is not None:
                last_visible_age += 1
            use_memory = (
                (not raw_visible)
                and memory_steps > 0
                and last_visible_age is not None
                and 0 < last_visible_age <= memory_steps
            )
            visible_target = batch["visible"]
            bce_weight_value = visible_bce_weight if raw_visible else hidden_bce_weight
            pos_supervision = raw_visible
            pos_weight_scale = 1.0
            if use_memory:
                memory_count += 1.0
                pos_supervision = memory_pos_weight > 0.0
                pos_weight_scale = float(memory_pos_weight)
                if memory_visible_target:
                    visible_target = torch.ones_like(batch["visible"])
                    bce_weight_value = memory_bce_weight
            loss, vis_loss, pos_loss = frame_loss(
                student_out,
                teacher_out.detach(),
                batch["pad_world"],
                visible_target,
                batch["cam_pos"],
                pos_supervision=pos_supervision,
                pos_weight_scale=pos_weight_scale,
                distill_weight=distill_weight,
                pos_weight=pos_weight,
                bce_weight_value=bce_weight_value,
            )
            total_loss = total_loss + loss
            vis_loss_sum += vis_loss
            pos_loss_sum += pos_loss
            pred_vis = float(student_out[:, 0:1].detach().cpu().item())
            effective_target_vis = float(visible_target.detach().cpu().item())
            correct += float((pred_vis > 0.5) == (effective_target_vis > 0.5))
            if raw_visible:
                err = torch.linalg.norm(student_out[:, 1:4] - batch["pad_world"], dim=1).mean()
                pos_err += float(err.detach().cpu())
                visible_count += 1.0

    denom = max(float(len(seq["visible"])), 1.0)
    stats = {
        "loss": float(total_loss.detach().cpu()) / denom,
        "vis_loss": vis_loss_sum / denom,
        "pos_loss": pos_loss_sum / denom,
        "vis_acc": correct / denom,
        "pos_err_visible": pos_err / max(visible_count, 1.0),
        "visible_count": visible_count,
        "memory_count": memory_count,
    }
    return total_loss / denom, stats


def evaluate(
    teacher: torch.jit.RecursiveScriptModule,
    student: torch.jit.RecursiveScriptModule,
    files: list[Path],
    refs: list[SeqRef],
    device: torch.device,
    *,
    distill_weight: float,
    pos_weight: float,
    visible_bce_weight: float,
    hidden_bce_weight: float,
    memory_steps: int,
    memory_pos_weight: float,
    memory_visible_target: bool,
    memory_bce_weight: float,
) -> dict[str, float]:
    teacher.eval()
    student.eval()
    totals = {"loss": 0.0, "vis_acc": 0.0, "pos_err_visible": 0.0, "visible_count": 0.0}
    for ref in refs:
        _, stats = run_sequence(
            teacher,
            student,
            load_seq(files, ref),
            device,
            train=False,
            distill_weight=distill_weight,
            pos_weight=pos_weight,
            visible_bce_weight=visible_bce_weight,
            hidden_bce_weight=hidden_bce_weight,
            memory_steps=memory_steps,
            memory_pos_weight=memory_pos_weight,
            memory_visible_target=memory_visible_target,
            memory_bce_weight=memory_bce_weight,
        )
        totals["loss"] += stats["loss"]
        totals["vis_acc"] += stats["vis_acc"]
        totals["pos_err_visible"] += stats["pos_err_visible"] if stats["visible_count"] > 0 else 0.0
        totals["visible_count"] += stats["visible_count"]
    denom = max(len(refs), 1)
    return {
        "val_loss": totals["loss"] / denom,
        "val_vis_acc": totals["vis_acc"] / denom,
        "val_pos_err_visible": totals["pos_err_visible"] / max(sum(1 for r in refs if True), 1),
        "val_visible_count": totals["visible_count"],
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    files = discover_files(args.data)
    train_refs, val_refs, counts = build_seq_index(
        files,
        train_seqs=args.train_seqs,
        val_seqs=args.val_seqs,
        seq_len=args.seq_len,
        target_visible_seq_frac=args.target_visible_seq_frac,
        seed=args.seed,
    )
    print(
        f"dataset files={len(files)} windows={counts['total_windows']} "
        f"train_seqs={len(train_refs)} val_seqs={len(val_refs)} seq_len={args.seq_len}"
    , flush=True)
    print(
        "seq_mix "
        f"train_visible={counts['train_visible_seq']} train_hidden={counts['train_hidden_seq']} "
        f"val_visible={counts['val_visible_seq']} val_hidden={counts['val_hidden_seq']}"
    , flush=True)

    device = torch.device(args.device)
    teacher = torch.jit.load(args.source, map_location=device)
    student = torch.jit.load(args.source, map_location=device)
    teacher.eval()
    student.train()
    for param in teacher.parameters():
        param.requires_grad_(False)

    prefixes = tuple(p.strip() for p in args.train_prefixes.split(",") if p.strip())
    trainable = configure_trainable(student, prefixes)
    print(
        f"train_prefixes={prefixes} trainable_tensors={len(trainable)} "
        f"trainable_params={sum(p.numel() for p in trainable)}"
    , flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    best_val = math.inf
    best_state: bytes | None = None

    for epoch in range(args.epochs):
        rng = random.Random(args.seed + epoch)
        refs = train_refs[:]
        rng.shuffle(refs)
        running = {"loss": 0.0, "vis_acc": 0.0, "pos_err_visible": 0.0}
        optimizer.zero_grad(set_to_none=True)
        for idx, ref in enumerate(refs, start=1):
            student.train()
            loss, stats = run_sequence(
                teacher,
                student,
                load_seq(files, ref),
                device,
                train=True,
                distill_weight=args.distill_weight,
                pos_weight=args.pos_weight,
                visible_bce_weight=args.visible_bce_weight,
                hidden_bce_weight=args.hidden_bce_weight,
                memory_steps=args.memory_steps,
                memory_pos_weight=args.memory_pos_weight,
                memory_visible_target=args.memory_visible_target,
                memory_bce_weight=args.memory_bce_weight,
            )
            (loss / args.accum_steps).backward()
            running["loss"] += stats["loss"]
            running["vis_acc"] += stats["vis_acc"]
            running["pos_err_visible"] += stats["pos_err_visible"]
            if idx % args.accum_steps == 0 or idx == len(refs):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if args.log_every > 0 and (idx % args.log_every == 0 or idx == len(refs)):
                denom = max(idx, 1)
                print(
                    f"epoch {epoch + 1}/{args.epochs} seq {idx}/{len(refs)} "
                    f"train_loss={running['loss']/denom:.4f} "
                    f"train_vis_acc={running['vis_acc']/denom:.3f} "
                    f"train_pos_err_visible={running['pos_err_visible']/denom:.3f}m",
                    flush=True,
                )

        metrics = evaluate(
            teacher,
            student,
            files,
            val_refs,
            device,
            distill_weight=args.distill_weight,
            pos_weight=args.pos_weight,
            visible_bce_weight=args.visible_bce_weight,
            hidden_bce_weight=args.hidden_bce_weight,
            memory_steps=args.memory_steps,
            memory_pos_weight=args.memory_pos_weight,
            memory_visible_target=args.memory_visible_target,
            memory_bce_weight=args.memory_bce_weight,
        )
        print(
            f"epoch {epoch + 1}/{args.epochs} "
            f"train_loss={running['loss']/max(len(refs),1):.4f} "
            f"train_vis_acc={running['vis_acc']/max(len(refs),1):.3f} "
            f"train_pos_err_visible={running['pos_err_visible']/max(len(refs),1):.3f}m "
            f"val_loss={metrics['val_loss']:.4f} "
            f"val_vis_acc={metrics['val_vis_acc']:.3f} "
            f"val_pos_err_visible={metrics['val_pos_err_visible']:.3f}m "
            f"val_visible_count={int(metrics['val_visible_count'])}",
            flush=True,
        )
        if metrics["val_loss"] < best_val:
            best_val = metrics["val_loss"]
            best_state = student.save_to_buffer()

    if best_state is None:
        best_state = student.save_to_buffer()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(best_state)
    print(f"saved best sequential finetuned model -> {out}", flush=True)


if __name__ == "__main__":
    main()
