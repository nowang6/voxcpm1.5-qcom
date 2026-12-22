"""训练保护基准校准 + 轨迹损失梯度范数（docs/training-P-lr1e-6-degradation.md §5.1 / §5.2 C1）。

在固定 PTQ 批次（与 ptq_replay 的第零步同协议：开发集前 K 批，按批次序号派生 t/z）上，用套了布局、
未训练的学生计算并记录：
- Lv 逐批值；
- 每种轨迹窗口各自的 Ltraj 逐批值（未乘 λ）；
- Lv 与各窗口 Ltraj 对可训练参数的梯度范数（供开跑前固定 λ，损失比不能换算成梯度比）。

train.py 用 --ltraj_bounds 读取：各窗口上限 = bound_mult × 校准最大值，只检查未乘 λ 的 Ltraj；
Lv 上限沿用 10 × max(step0, first)。缺省时 train.py 在 step 0 用同一协议现算并记录。
--act_mode 须与训练一致（文件记录 act_mode，train.py 核对）。

用法：cd dit-qat-distill && python -m dit_qat.calib --layout P --out runs/ptq/P/ltraj_bounds.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from . import env, model
from .apply import apply_layout, trainable_parameters
from .data import BlockConditionDataset, dev_indices, load_batches
from .env import DEFAULT_CKPT, DEV_LMDB, PRETRAINED_DIR, sha256_file
from .fakequant import ACT_MODES
from .layouts import LAYOUTS
from .losses import DEFAULT_WINDOWS, sample_tz, single_step_loss, trajectory_loss, windows_from_spec
from .solver import make_checkpoint_fn, rollout


def key_of(start: int, length: int) -> str:
    return f"{length}:{start}"


def grad_norm(params) -> float:
    grads = [p.grad.detach().norm(2) for p in params if p.grad is not None]
    return float(torch.linalg.vector_norm(torch.stack(grads), 2)) if grads else 0.0


def measure(
    teacher,
    student,
    batches,
    *,
    windows: list[tuple[int, int]],
    seed: int,
    params=None,
    ckpt_fn=None,
    bound_mult: float = 10.0,
    log_prefix: str = "[calib]",
) -> dict:
    """在给定批次上测 Lv 与各窗口 Ltraj（未乘 λ）；params 非空时另测两者对可训练参数的梯度范数。"""
    keys = [key_of(s, ln) for s, ln in windows]
    h = hashlib.sha256()
    lv_vals, lv_grad, traj_vals, traj_grad = [], [], {k: [] for k in keys}, {k: [] for k in keys}
    with env.math_sdpa():
        for i, b in enumerate(batches):
            h.update(b.x1.cpu().numpy().tobytes())
            t, z = sample_tz(b.batch_size, torch.Generator().manual_seed(seed * 1_000_003 + b.index), b.mu.device)
            lv, _, _, _ = single_step_loss(teacher, student, b, t, z)
            lv_vals.append(float(lv.detach()))
            if params is not None:
                lv.backward()
                lv_grad.append(grad_norm(params))
                for p in params:
                    p.grad = None
            with torch.no_grad():
                traj_d = rollout(teacher, b.mu, b.cond, z)
            for s, ln in windows:
                k = key_of(s, ln)
                lt, _, _ = trajectory_loss(traj_d, student, b, s, ln, checkpoint_fn=ckpt_fn)
                traj_vals[k].append(float(lt.detach()))
                if params is not None:
                    lt.backward()
                    traj_grad[k].append(grad_norm(params))
                    for p in params:
                        p.grad = None
            print(
                f"{log_prefix} 批 {i + 1}/{len(batches)} Lv={lv_vals[-1]:.3e} "
                + " ".join(f"{k}={traj_vals[k][-1]:.3e}" for k in keys)
            )
    out = {
        "k_batches": len(batches),
        "batch_size": batches[0].batch_size if batches else 0,
        "seed": seed,
        "batch_sha256": h.hexdigest(),
        "bound_mult": bound_mult,
        "lv": {"per_batch": lv_vals, "mean": float(np.mean(lv_vals)), "max": float(np.max(lv_vals))},
        "ltraj": {
            k: {
                "per_batch": v,
                "mean": float(np.mean(v)),
                "max": float(np.max(v)),
                "bound": bound_mult * float(np.max(v)),
            }
            for k, v in traj_vals.items()
        },
    }
    if params is not None:
        out["grad_norm"] = {
            "lv": {"per_batch": lv_grad, "mean": float(np.mean(lv_grad))},
            **{k: {"per_batch": traj_grad[k], "mean": float(np.mean(traj_grad[k]))} for k in keys},
        }
    return out


def calibrate(args) -> dict:
    device = torch.device(args.device)
    env.setup_determinism(args.num_threads)
    teacher, student = model.build_teacher_and_student(args.pretrained_dir, args.ckpt)
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student.to(device)
    report = apply_layout(student, args.layout, ste=True, act_mode=args.act_mode)
    ds = BlockConditionDataset(args.dev_lmdb_dir, args.pretrained_dir)
    batches = load_batches(ds, dev_indices(len(ds), args.k_batches, args.batch_size), args.batch_size, device)
    out = measure(
        teacher,
        student,
        batches,
        windows=windows_from_spec(args.traj_windows),
        seed=args.seed,
        params=trainable_parameters(student),
        ckpt_fn=make_checkpoint_fn() if args.grad_ckpt else None,
        bound_mult=args.bound_mult,
    )
    out.update(
        {
            "layout": args.layout,
            "act_mode": args.act_mode,
            "ckpt": str(args.ckpt),
            "ckpt_sha256": sha256_file(args.ckpt),
            "trainable_names": report.trainable,
        }
    )
    return out


def summarize(out: dict, lambda_probe: float) -> None:
    g = out["grad_norm"]
    lv_g = max(g["lv"]["mean"], 1e-12)
    print(f"[calib] Lv mean={out['lv']['mean']:.3e} max={out['lv']['max']:.3e} ‖∇Lv‖={g['lv']['mean']:.4f}")
    print("[calib] 窗口     Ltraj_mean         max        上限   ‖∇Ltraj‖  λ·梯度比")
    for k, v in out["ltraj"].items():
        print(
            f"[calib] {k:6s} {v['mean']:13.3e} {v['max']:11.3e} {v['bound']:11.3e} {g[k]['mean']:9.4f}"
            f" {lambda_probe * g[k]['mean'] / lv_g:10.3f}"
        )
    print(f"[calib] λ·梯度比 = {lambda_probe} × ‖∇Ltraj‖ / ‖∇Lv‖，仅作开跑前选 λ 的参考")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", choices=LAYOUTS, required=True)
    p.add_argument("--act_mode", choices=ACT_MODES, default="none", help="须与训练的 --act_mode 一致")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--k_batches", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--seed", type=int, default=20260920, help="与 ptq_replay 第零步基线同种子")
    p.add_argument("--bound_mult", type=float, default=10.0, help="各窗口上限 = 倍数 × 校准最大值")
    p.add_argument("--traj_windows", default=DEFAULT_WINDOWS)
    p.add_argument("--grad_ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lambda_probe", type=float, default=0.05, help="只用于打印梯度比，不写入文件")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_threads", type=int, default=4)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--pretrained_dir", type=Path, default=PRETRAINED_DIR)
    p.add_argument("--dev_lmdb_dir", type=Path, default=DEV_LMDB)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out = calibrate(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    summarize(out, args.lambda_probe)
    print(f"[calib] 已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
