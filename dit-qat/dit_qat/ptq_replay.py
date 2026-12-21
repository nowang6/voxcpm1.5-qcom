"""PTQ 回放 CLI：固定输入下的伪量化学生 vs 冻结教师，建立布局的第零步基线与字节对拍记录。

用法（在 dit-qat/ 下激活 .venv）：
    python -m dit_qat.ptq_replay --layout P --out runs/ptq/P \
        --gguf ../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf

产物（--out 目录）：
    openloop.csv     每帧每步 cos / rel_l2 / max_abs：vs 本进程教师（步 1..10）、vs latent_ref（仅步 10）
    summary.json     恒等检查、终点 cos mean/p1/min、worst_idx、index_13、逐步 vs 教师、首个偏离步
    step0_lv.json    第零步 Lv 基线（固定 dev 批次与种子），供 train.py 预检 ±10%
    byte_parity.json 每张量 {target, ok_gguf_pkg, ok_ggml_0_9_7, ok_ggml_0_22_0, ok_gguf_file}
    latents.npz      x0、traj_student、traj_teacher（[11, F, 64, 4]）、t_span
退出码：0 通过；1 恒等失败 / 非有限值 / 同类型字节不一致 / 参考帧数不符。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import env, ggml_ref, model, parity
from .apply import apply_layout, clear_layout
from .data import BlockConditionDataset, dev_indices, load_batches
from .env import (
    DEFAULT_CKPT,
    DEV_LMDB,
    MOCK_NPZ,
    PRETRAINED_DIR,
    W,
    git_commit,
    sha256_file,
)
from .fakequant import fake_quant
from .layouts import LAYOUTS, build_targets, counts, describe
from .losses import masked_t_bucket_losses, sample_tz, single_step_loss
from .metrics import per_sample_cos, per_sample_max_abs, per_sample_rel_l2
from .model import iter_2d_weights, n_layers
from .solver import make_t_span, rollout

COS_THRESHOLDS = (0.9999, 0.999, 0.99)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", choices=LAYOUTS, required=True)
    p.add_argument("--out", type=Path, default=None, help="默认 runs/ptq/<layout>")
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--pretrained_dir", type=Path, default=PRETRAINED_DIR)
    p.add_argument("--device", default="cpu")
    p.add_argument("--num_threads", type=int, default=4)
    p.add_argument("--frames", default="all", help="all 或前 N 帧")
    p.add_argument("--step0_batches", type=int, default=8)
    p.add_argument("--step0_batch_size", type=int, default=256)
    p.add_argument("--step0_seed", type=int, default=20260920)
    p.add_argument("--dev_lmdb_dir", type=Path, default=DEV_LMDB)
    p.add_argument("--gguf", type=Path, nargs="*", default=[], help="同时核对这些 GGUF 的 dit.* 张量")
    p.add_argument("--skip_byte_parity", action="store_true")
    p.add_argument("--skip_step0", action="store_true")
    return p.parse_args(argv)


def load_mock(npz: Path = MOCK_NPZ, ckpt: Path = DEFAULT_CKPT) -> dict[str, np.ndarray]:
    with np.load(npz) as z:
        data = {k: z[k] for k in z.files}
    n = data["mu"].shape[0]
    for key, shape in (("mu", (n, 1024)), ("cond", (n, 64, 4)), ("x0", (n, 64, 4)), ("latent_ref", (n, 64, 4))):
        if data[key].shape != shape or data[key].dtype != np.float32 or not np.isfinite(data[key]).all():
            raise ValueError(f"{npz} 的 {key} 形状、精度或有限性错误")
    if str(data["checkpoint_sha256"]) != sha256_file(ckpt):
        print(
            f"[ptq] 警告：mock 参考来自 {data['checkpoint_sha256']}，当前检查点不同；latent_ref 仅作对照",
            file=sys.stderr,
        )
    return data


@torch.no_grad()
def identity_check(teacher, student, data, device) -> float:
    """无舍入恒等：未套布局的学生与教师同设备前向逐位相同。"""
    clear_layout(student)
    mu, cond, x0 = (torch.from_numpy(np.ascontiguousarray(data[k][:2])).to(device) for k in ("mu", "cond", "x0"))
    t = torch.full((2,), 0.5, device=device)
    dt, w = torch.zeros_like(t), torch.full_like(t, W)
    return float((student(x0, mu, t, cond, dt, w) - teacher(x0, mu, t, cond, dt, w)).abs().max())


@torch.no_grad()
def openloop(teacher, student, data, device, n_frames: int, *, on_frame=None) -> dict[str, np.ndarray]:
    """逐帧（B=1，与参考录制一致）10 步展开；返回学生与教师轨迹 [11, F, 64, 4]。"""
    traj_s, traj_t = [], []
    for i in range(n_frames):
        mu, cond, x0 = (
            torch.from_numpy(np.ascontiguousarray(data[k][i : i + 1])).to(device) for k in ("mu", "cond", "x0")
        )
        ts = rollout(student, mu, cond, x0)
        tt = rollout(teacher, mu, cond, x0)
        traj_s.append(torch.stack([x[0] for x in ts]).cpu().numpy())
        traj_t.append(torch.stack([x[0] for x in tt]).cpu().numpy())
        if on_frame is not None:
            on_frame(i)
    return {"traj_student": np.stack(traj_s, axis=1), "traj_teacher": np.stack(traj_t, axis=1)}


def openloop_metrics(traj: dict[str, np.ndarray], latent_ref: np.ndarray) -> tuple[list[dict], dict]:
    """每帧每步 cos / rel_l2 / max_abs（vs 本进程教师）；终点另对 latent_ref。"""
    s, t = traj["traj_student"], traj["traj_teacher"]  # [11, F, 64, 4]
    n_frames = s.shape[1]
    ones = torch.ones(n_frames, 1, 4)

    def compare(a, b):
        return (
            per_sample_cos(torch.from_numpy(a), torch.from_numpy(b), ones).numpy(),
            per_sample_rel_l2(torch.from_numpy(a), torch.from_numpy(b), ones).numpy(),
            per_sample_max_abs(torch.from_numpy(a), torch.from_numpy(b), ones).numpy(),
        )

    rows, per_step = [], []
    for k in range(1, s.shape[0]):
        cs, rs, ms = compare(s[k], t[k])
        per_step.append(
            {
                "step": k,
                "cos_mean": float(cs.mean()),
                "cos_min": float(cs.min()),
                "rel_l2_mean": float(rs.mean()),
                "max_abs_max": float(ms.max()),
            }
        )
        ref_metrics = compare(s[k], latent_ref[:n_frames]) if k == s.shape[0] - 1 else (None, None, None)
        for i in range(n_frames):
            rows.append(
                {
                    "frame": i,
                    "step": k,
                    "cos_vs_teacher": f"{cs[i]:.9f}",
                    "rel_l2_vs_teacher": f"{rs[i]:.9g}",
                    "max_abs_vs_teacher": f"{ms[i]:.9g}",
                    "cos_vs_ref": f"{ref_metrics[0][i]:.9f}" if ref_metrics[0] is not None else "",
                    "rel_l2_vs_ref": f"{ref_metrics[1][i]:.9g}" if ref_metrics[1] is not None else "",
                    "max_abs_vs_ref": f"{ref_metrics[2][i]:.9g}" if ref_metrics[2] is not None else "",
                }
            )
    c_ref, r_ref, m_ref = compare(s[-1], latent_ref[:n_frames])
    finite = bool(np.isfinite(s).all() and np.isfinite(t).all())
    last = per_step[-1]
    summary = {
        "n_frames": n_frames,
        "finite": finite,
        "terminal_vs_teacher": {k: v for k, v in last.items() if k != "step"},
        "terminal_vs_ref": {
            "cos_mean": float(c_ref.mean()),
            "cos_p1": float(np.percentile(c_ref, 1)),
            "cos_min": float(c_ref.min()),
            "worst_idx": int(c_ref.argmin()),
            "rel_l2_mean": float(r_ref.mean()),
            "max_abs_max": float(m_ref.max()),
        },
        "index_13": (
            {"cos": float(c_ref[13]), "rel_l2": float(r_ref[13]), "max_abs": float(m_ref[13])}
            if n_frames > 13
            else None
        ),
        "per_step_vs_teacher": per_step,
        "first_step_below": {
            str(th): next((ps["step"] for ps in per_step if ps["cos_min"] < th), None) for th in COS_THRESHOLDS
        },
    }
    return rows, summary


def compute_step0_lv(
    student, teacher, ds: BlockConditionDataset, *, k_batches: int, batch_size: int, seed: int, device
) -> dict:
    """顺序前 k 批 dev 数据、按批次派生固定 t/z，逐批 Lv；记录批次内容摘要供 train.py 核对同一数据。"""
    batches = load_batches(ds, dev_indices(len(ds), k_batches, batch_size), batch_size, device)
    per_batch, buckets, h = [], {}, hashlib.sha256()
    for b in batches:
        h.update(b.x1.cpu().numpy().tobytes())
        t, z = sample_tz(b.batch_size, torch.Generator().manual_seed(seed * 1_000_003 + b.index), device)
        with torch.no_grad():
            lv, _, _, n = single_step_loss(teacher, student, b, t, z)
        per_batch.append(float(lv))
        for key, v in masked_t_bucket_losses(teacher, student, b, t, z).items():
            buckets.setdefault(key, []).append(v)
    out = {
        "lv": float(np.mean(per_batch)),
        "lv_per_batch": per_batch,
        "t_buckets": {k: float(np.mean(v)) for k, v in buckets.items()},
        "k_batches": len(batches),
        "batch_size": batch_size,
        "n_samples": sum(b.batch_size for b in batches),
        "seed": seed,
        "batch_sha256": h.hexdigest(),
    }
    return out


def byte_parity(student, layout: str, gguf_paths, libs) -> dict:
    """每个二维目标按布局类型、每个一维按 F16，对拍 gguf.quants / 两份 ggml / 给定 GGUF 文件。"""
    targets = build_targets(n_layers(student), layout)
    files = {p.name: parity.load_gguf_dit(p) for p in gguf_paths}
    per_tensor, forward_ok = {}, True
    for name, module in iter_2d_weights(student).items():
        key, target = f"{name}.weight", targets[f"{name}.weight"]
        w = module.weight.detach()
        if not torch.equal(module._fq_weight(), fake_quant(w, target)):
            forward_ok = False
            print(f"[ptq] 前向值与反量化值不一致：{name}", file=sys.stderr)
        per_tensor[key] = parity.tensor_parity(w, target, libs, {n: f[key] for n, f in files.items()})
    for pname, p in student.named_parameters():
        if p.ndim == 1:
            per_tensor[pname] = parity.tensor_parity(p.detach(), "f16", libs, {n: f[pname] for n, f in files.items()})
    summary = parity.summarize_parity(per_tensor)
    summary["forward_value_ok"] = bool(forward_ok)
    summary["counts"] = counts(targets)
    return {"summary": summary, "tensors": per_tensor, "gguf_files": [str(p) for p in gguf_paths]}


def run(args: argparse.Namespace) -> int:
    device = torch.device(args.device)
    env.setup_determinism(args.num_threads)
    out = args.out or Path("runs/ptq") / args.layout
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    teacher, student = model.build_teacher_and_student(args.pretrained_dir, args.ckpt)
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student.to(device)
    data = load_mock(ckpt=args.ckpt)
    n_frames = len(data["mu"]) if args.frames == "all" else int(args.frames)
    report = {
        "layout": args.layout,
        "ckpt": str(args.ckpt),
        "ckpt_sha256": sha256_file(args.ckpt),
        "mock": str(MOCK_NPZ),
        "device": str(device),
        "torch": torch.__version__,
        "git": git_commit(),
    }
    with env.math_sdpa():
        ident = identity_check(teacher, student, data, device)
        report["identity_check"] = {"max_abs": ident, "ok": ident == 0.0}
        print(f"[ptq] 无舍入恒等 max|Δ|={ident:.3e}")
        layout_report = apply_layout(student, args.layout, ste=False)
        report["counts"] = layout_report.counts
        print(f"[ptq] 布局 {args.layout}: {describe(layout_report.targets)}")
        if not args.skip_byte_parity:
            libs = ggml_ref.load_both() if ggml_ref.available() else ()
            bp = byte_parity(student, args.layout, args.gguf, libs)
            (out / "byte_parity.json").write_text(json.dumps(bp, indent=2, ensure_ascii=False))
            report["byte_parity"] = bp["summary"]
            print(f"[ptq] 字节对拍: {bp['summary']}")
        def on_frame(i: int) -> None:
            if (i + 1) % 32 == 0 or i + 1 == n_frames:
                print(f"[ptq] 帧 {i + 1}/{n_frames}", end="\r", flush=True)

        traj = openloop(teacher, student, data, device, n_frames, on_frame=on_frame)
        rows, summary = openloop_metrics(traj, data["latent_ref"])
        report["openloop"] = summary
        tt, tr = summary["terminal_vs_teacher"], summary["terminal_vs_ref"]
        print(
            f"\n[ptq] 终点 vs 教师 cos mean={tt['cos_mean']:.6f} min={tt['cos_min']:.6f}"
            f" | vs ref cos mean={tr['cos_mean']:.6f} min={tr['cos_min']:.6f}@{tr['worst_idx']}"
            f" index13={summary['index_13']}"
        )
        if not args.skip_step0:
            ds = BlockConditionDataset(args.dev_lmdb_dir, args.pretrained_dir)
            step0 = compute_step0_lv(
                student,
                teacher,
                ds,
                k_batches=args.step0_batches,
                batch_size=args.step0_batch_size,
                seed=args.step0_seed,
                device=device,
            )
            step0.update(
                {
                    "layout": args.layout,
                    "ckpt_sha256": report["ckpt_sha256"],
                    "dev_lmdb": str(args.dev_lmdb_dir),
                    "batch_size": args.step0_batch_size,
                }
            )
            (out / "step0_lv.json").write_text(json.dumps(step0, indent=2))
            report["step0_lv"] = {"lv": step0["lv"], "t_buckets": step0["t_buckets"]}
            print(f"[ptq] 第零步 Lv={step0['lv']:.6f} 分桶={step0['t_buckets']}")
    with (out / "openloop.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    np.savez(out / "latents.npz", x0=data["x0"][:n_frames], t_span=make_t_span().numpy(), **traj)
    report["elapsed_s"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    ok = report["identity_check"]["ok"] and summary["finite"] and report.get("byte_parity", {}).get("all_ok", True)
    print(f"[ptq] 完成 → {out} ({'通过' if ok else '失败'})")
    return 0 if ok else 1


def main(argv=None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
