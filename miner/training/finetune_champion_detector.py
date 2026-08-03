#!/usr/bin/env python3
"""Fine-tuning conservador del detector campeón (`champion/model.pt`).

Objetivo:
  ajustar el detector del campeón con labels auto-generadas sin romper el contrato
  del submission ni degradar el resto del modelo más de la cuenta.

Diseño:
  - Carga el TorchScript original y guarda el mismo formato al final.
  - Por defecto solo entrena `gold_detector_2`, que es la rama que sí recibe
    gradiente de forma estable en el path frame-a-frame ya validado.
  - Fuerza batch size efectivo = 1 porque el subgrafo exportado de
    `gold_detector_2` falla con batch > 1; usa acumulación de gradiente para
    simular minibatches.
  - Ancla al teacher original con una pérdida de distillation pequeña.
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
class SampleRef:
    file_index: int
    sample_index: int


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="miner/training/data/*.npz")
    ap.add_argument("--source", default="champion/model.pt")
    ap.add_argument("--out", default="agent/model_finetuned.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-6)
    ap.add_argument("--train-prefixes", default="gold_detector_2")
    ap.add_argument("--distill-weight", type=float, default=0.05)
    ap.add_argument("--pos-weight", type=float, default=1.0)
    ap.add_argument("--accum-steps", type=int, default=32)
    ap.add_argument("--train-samples", type=int, default=4096)
    ap.add_argument("--val-samples", type=int, default=512)
    ap.add_argument("--target-visible-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=1234)
    return ap.parse_args()


def discover_files(pattern: str) -> list[Path]:
    files = [Path(p) for p in sorted(glob.glob(pattern))]
    if not files:
        raise FileNotFoundError(f"no training shards found for pattern: {pattern}")
    return files


def build_index(
    files: list[Path],
    *,
    train_samples: int,
    val_samples: int,
    target_visible_frac: float,
    seed: int,
) -> tuple[list[SampleRef], list[SampleRef], float, dict[str, int]]:
    rng = random.Random(seed)
    if not 0.0 <= target_visible_frac <= 1.0:
        raise ValueError(f"target_visible_frac must be in [0,1], got {target_visible_frac}")
    visible_refs: list[SampleRef] = []
    hidden_refs: list[SampleRef] = []
    visible_total = 0
    frame_total = 0
    for file_index, path in enumerate(files):
        with np.load(path) as z:
            vis = z["visible"]
            count = int(vis.shape[0])
            visible_total += int(vis.sum())
            for i, is_visible in enumerate(vis):
                ref = SampleRef(file_index, i)
                if bool(is_visible):
                    visible_refs.append(ref)
                else:
                    hidden_refs.append(ref)
        frame_total += count
    rng.shuffle(visible_refs)
    rng.shuffle(hidden_refs)

    def pick_refs(total_count: int) -> tuple[list[SampleRef], list[SampleRef], int]:
        if total_count <= 0:
            return [], [], 0
        desired_visible = int(round(total_count * target_visible_frac))
        if desired_visible == 0 and target_visible_frac > 0 and visible_refs:
            desired_visible = 1
        visible_count = min(desired_visible, len(visible_refs), total_count)
        hidden_count = min(total_count - visible_count, len(hidden_refs))
        if visible_count + hidden_count < total_count:
            extra_visible = min(total_count - visible_count - hidden_count, len(visible_refs) - visible_count)
            visible_count += max(extra_visible, 0)
        if visible_count + hidden_count < total_count:
            extra_hidden = min(total_count - visible_count - hidden_count, len(hidden_refs) - hidden_count)
            hidden_count += max(extra_hidden, 0)
        picked_visible = visible_refs[:visible_count]
        del visible_refs[:visible_count]
        picked_hidden = hidden_refs[:hidden_count]
        del hidden_refs[:hidden_count]
        picked = picked_visible + picked_hidden
        rng.shuffle(picked)
        return picked, picked_visible, picked_hidden

    val_refs, val_visible, val_hidden = pick_refs(min(val_samples, frame_total))
    train_budget = min(train_samples, max(0, frame_total - len(val_refs)))
    train_refs, train_visible, train_hidden = pick_refs(train_budget)
    vis_rate = visible_total / max(frame_total, 1)
    counts = {
        "train_visible": len(train_visible),
        "train_hidden": len(train_hidden),
        "val_visible": len(val_visible),
        "val_hidden": len(val_hidden),
    }
    return train_refs, val_refs, vis_rate, counts


def load_shard_sample(path: Path, sample_index: int) -> dict[str, np.ndarray | float]:
    with np.load(path) as z:
        cam_pos = z["cam_pos"][sample_index].astype(np.float32, copy=False)
        cam_fwd = z["cam_fwd"][sample_index].astype(np.float32, copy=False)
        return {
            "depth": z["depth"][sample_index].astype(np.float32, copy=False)[None, ...],
            "state": z["state"][sample_index].astype(np.float32, copy=False)[None, ...],
            "cam_pos": cam_pos[None, ...],
            "cam_tgt": (cam_pos + cam_fwd).astype(np.float32, copy=False)[None, ...],
            "pad_world": z["pad_world"][sample_index].astype(np.float32, copy=False)[None, ...],
            "visible": np.float32(z["visible"][sample_index]),
        }


def to_device(batch: dict[str, np.ndarray | float], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "depth": torch.from_numpy(batch["depth"]).to(device),
        "state": torch.from_numpy(batch["state"]).to(device),
        "cam_pos": torch.from_numpy(batch["cam_pos"]).to(device),
        "cam_tgt": torch.from_numpy(batch["cam_tgt"]).to(device),
        "fov": torch.tensor([CAMERA_FOV_DEG], dtype=torch.float32, device=device),
        "pad_world": torch.from_numpy(batch["pad_world"]).to(device),
        "visible": torch.tensor([[float(batch["visible"])]], dtype=torch.float32, device=device),
    }


def configure_trainable_parameters(
    model: torch.jit.RecursiveScriptModule,
    train_prefixes: tuple[str, ...],
) -> list[torch.nn.Parameter]:
    trainable: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        should_train = any(name.startswith(prefix) for prefix in train_prefixes)
        param.requires_grad_(should_train)
        if should_train:
            trainable.append(param)
    if not trainable:
        raise ValueError(f"no parameters matched train prefixes: {train_prefixes}")
    return trainable


def reset_recurrent_state(
    model: torch.jit.RecursiveScriptModule,
    initial_state: torch.Tensor,
) -> None:
    model.M = initial_state.detach().clone()


def compute_loss(
    student_out: torch.Tensor,
    teacher_out: torch.Tensor,
    pad_world: torch.Tensor,
    visible: torch.Tensor,
    cam_pos: torch.Tensor,
    *,
    distill_weight: float,
    pos_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    prob = student_out[:, 0:1].clamp(1e-5, 1.0 - 1e-5)
    vis_loss = F.binary_cross_entropy(prob, visible)

    if bool(visible.item() > 0.5):
        dist = torch.linalg.norm(pad_world - cam_pos, dim=1, keepdim=True)
        near_weight = 1.0 / (dist + 1.0)
        pos_loss = (near_weight * F.smooth_l1_loss(student_out[:, 1:4], pad_world, reduction="none")).mean()
    else:
        pos_loss = torch.zeros((), dtype=student_out.dtype, device=student_out.device)

    distill_loss = F.mse_loss(student_out, teacher_out)
    loss = vis_loss + pos_weight * pos_loss + distill_weight * distill_loss
    stats = {
        "vis_loss": float(vis_loss.detach().cpu()),
        "pos_loss": float(pos_loss.detach().cpu()),
        "distill_loss": float(distill_loss.detach().cpu()),
        "pred_vis": float(student_out[:, 0:1].detach().cpu().item()),
        "target_vis": float(visible.detach().cpu().item()),
    }
    return loss, stats


def evaluate(
    teacher: torch.jit.RecursiveScriptModule,
    student: torch.jit.RecursiveScriptModule,
    files: list[Path],
    refs: list[SampleRef],
    device: torch.device,
    teacher_init_state: torch.Tensor,
    student_init_state: torch.Tensor,
    *,
    distill_weight: float,
    pos_weight: float,
) -> dict[str, float]:
    teacher.eval()
    student.eval()
    total_loss = 0.0
    total_acc = 0.0
    visible_pos_err = 0.0
    visible_count = 0
    for ref in refs:
        batch = to_device(load_shard_sample(files[ref.file_index], ref.sample_index), device)
        reset_recurrent_state(teacher, teacher_init_state)
        reset_recurrent_state(student, student_init_state)
        with torch.no_grad():
            teacher_out, _ = teacher(
                batch["depth"], batch["state"], batch["cam_pos"], batch["cam_tgt"], batch["fov"], None
            )
            student_out, _ = student(
                batch["depth"], batch["state"], batch["cam_pos"], batch["cam_tgt"], batch["fov"], None
            )
            loss, _ = compute_loss(
                student_out,
                teacher_out.detach(),
                batch["pad_world"],
                batch["visible"],
                batch["cam_pos"],
                distill_weight=distill_weight,
                pos_weight=pos_weight,
            )
            total_loss += float(loss.cpu())
            pred_vis = float(student_out[:, 0:1].cpu().item())
            total_acc += float((pred_vis > 0.5) == (float(batch["visible"].cpu().item()) > 0.5))
            if float(batch["visible"].cpu().item()) > 0.5:
                err = torch.linalg.norm(student_out[:, 1:4] - batch["pad_world"], dim=1).mean()
                visible_pos_err += float(err.cpu())
                visible_count += 1

    denom = max(len(refs), 1)
    return {
        "val_loss": total_loss / denom,
        "val_vis_acc": total_acc / denom,
        "val_pos_err_visible": visible_pos_err / max(visible_count, 1),
        "val_visible_count": float(visible_count),
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    files = discover_files(args.data)
    train_refs, val_refs, vis_rate, counts = build_index(
        files,
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        target_visible_frac=args.target_visible_frac,
        seed=args.seed,
    )
    print(
        f"dataset files={len(files)} train_samples={len(train_refs)} "
        f"val_samples={len(val_refs)} vis_rate={vis_rate:.3f} "
        f"target_visible_frac={args.target_visible_frac:.2f}"
    )
    print(
        "sample_mix "
        f"train_visible={counts['train_visible']} train_hidden={counts['train_hidden']} "
        f"val_visible={counts['val_visible']} val_hidden={counts['val_hidden']}"
    )

    device = torch.device(args.device)
    teacher = torch.jit.load(args.source, map_location=device)
    student = torch.jit.load(args.source, map_location=device)
    teacher.eval()
    student.train()
    teacher_init_state = teacher.M.detach().clone()
    student_init_state = student.M.detach().clone()
    for param in teacher.parameters():
        param.requires_grad_(False)

    train_prefixes = tuple(p.strip() for p in args.train_prefixes.split(",") if p.strip())
    trainable = configure_trainable_parameters(student, train_prefixes)
    print(
        f"train_prefixes={train_prefixes} trainable_tensors={len(trainable)} "
        f"trainable_params={sum(p.numel() for p in trainable)}"
    )
    print("effective_batch=1 via gradient accumulation; batch>1 breaks in gold_detector_2 export")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    best_val = math.inf
    best_state: bytes | None = None

    for epoch in range(args.epochs):
        rng = random.Random(args.seed + epoch)
        epoch_refs = train_refs[:]
        rng.shuffle(epoch_refs)

        running = {"loss": 0.0, "vis_loss": 0.0, "pos_loss": 0.0, "distill_loss": 0.0}
        step_count = 0
        optimizer.zero_grad(set_to_none=True)
        for step_index, ref in enumerate(epoch_refs, start=1):
            batch = to_device(load_shard_sample(files[ref.file_index], ref.sample_index), device)
            reset_recurrent_state(teacher, teacher_init_state)
            reset_recurrent_state(student, student_init_state)
            with torch.no_grad():
                teacher_out, _ = teacher(
                    batch["depth"], batch["state"], batch["cam_pos"], batch["cam_tgt"], batch["fov"], None
                )
            student_out, _ = student(
                batch["depth"], batch["state"], batch["cam_pos"], batch["cam_tgt"], batch["fov"], None
            )
            loss, stats = compute_loss(
                student_out,
                teacher_out.detach(),
                batch["pad_world"],
                batch["visible"],
                batch["cam_pos"],
                distill_weight=args.distill_weight,
                pos_weight=args.pos_weight,
            )
            (loss / args.accum_steps).backward()
            running["loss"] += float(loss.detach().cpu())
            running["vis_loss"] += stats["vis_loss"]
            running["pos_loss"] += stats["pos_loss"]
            running["distill_loss"] += stats["distill_loss"]
            step_count += 1

            if step_index % args.accum_steps == 0 or step_index == len(epoch_refs):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        metrics = evaluate(
            teacher,
            student,
            files,
            val_refs,
            device,
            teacher_init_state,
            student_init_state,
            distill_weight=args.distill_weight,
            pos_weight=args.pos_weight,
        )
        train_loss = running["loss"] / max(step_count, 1)
        print(
            f"epoch {epoch + 1}/{args.epochs} "
            f"train_loss={train_loss:.4f} "
            f"train_vis={running['vis_loss']/max(step_count,1):.4f} "
            f"train_pos={running['pos_loss']/max(step_count,1):.4f} "
            f"train_distill={running['distill_loss']/max(step_count,1):.4f} "
            f"val_loss={metrics['val_loss']:.4f} "
            f"val_vis_acc={metrics['val_vis_acc']:.3f} "
            f"val_pos_err_visible={metrics['val_pos_err_visible']:.3f}m "
            f"val_visible_count={int(metrics['val_visible_count'])}"
        )

        if metrics["val_loss"] < best_val:
            best_val = metrics["val_loss"]
            best_state = student.save_to_buffer()

    if best_state is None:
        best_state = student.save_to_buffer()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(best_state)
    print(f"saved best finetuned model -> {out_path}")


if __name__ == "__main__":
    main()
