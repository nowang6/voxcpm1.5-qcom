"""QAT 训练 CLI：AdamW 只更新布局目标矩阵，前半单步 Lv，后半 Lv + λ·Ltraj，每 val_every 步在开发集评估。

用法（在 dit-qat-distill/ 下激活 .venv）：
    python -m dit_qat.train --layout P --save_path runs/P --step0_baseline runs/ptq/P/step0_lv.json

预检（首次启动）：无舍入恒等（同设备逐位）、冻结参数哈希、第零步 Lv 与同布局 PTQ 基线 ±10%。
续训（--resume auto，存在 latest.pt）：恢复模型/优化器/调度器/采样位置/保护基准与越界计数；t/z/窗口按步派生，
无需恢复 RNG。

训练保护（docs/training-P-lr1e-6-degradation.md §5.1）：损失与梯度在优化器和调度器更新前检查。
非有限值立即停训；Lv 上限只检查 Lv（10 × max(step0, first)）；各轨迹窗口的 Ltraj 上限由 dit_qat.calib
在固定 PTQ 批次上校准（--ltraj_bounds，缺省时 step 0 现算并记录），只查未乘 λ 的值，同一窗口连续
--ltraj_strikes 次越界才判定持续异常。停训时保留更新前的检查点与记录。

激活模式（docs/qat-w8a8-plan.md §3.2）：--act_mode ggml 时学生前向模拟 CPU 后端对矩阵乘输入的处理
（量化权重入口动态 Q8_0，F16 权重入口 F16 舍入，STE）。训练、第零步基线、开发集评估与 Ltraj 校准共用
同一模式；validate 另用另一模式只算轨迹指标存入 alt。latest.pt、step0 基线与 ltraj_bounds 都记录
act_mode，与本次不一致即预检失败（旧检查点无该字段视为 none）。

产物：manifest.json、train.log（JSONL）、latest.pt、ltraj_bounds.json、step_0000000/、best/、final/、
val_history.json、diverged/；--fix_block_scale 另有 block_scale.pt；--snapshot_steps 另存 step_XXXXXXX/。
退出码：0 成功；3 发散/持续越界；4 预检失败。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import calib, encode_stats, env, export, model, scalefix
from .apply import act_mode_override, apply_layout, clear_layout, trainable_parameters
from .data import (
    Batch,
    BlockConditionDataset,
    BlockShuffleSampler,
    batch_to_fp32,
    data_fingerprint,
    dev_indices,
    epoch_indices,
    load_batches,
    make_loader,
)
from .env import DEFAULT_CKPT, DEV_LMDB, PRETRAINED_DIR, TRAIN_LMDB, W, git_commit, sha256_file
from .fakequant import ACT_MODES, fake_quant
from .layouts import LAYOUTS
from .losses import DEFAULT_WINDOWS, sample_tz, single_step_loss, trajectory_loss, windows_from_spec
from .metrics import DevEvaluator, selection_key
from .model import iter_2d_weights
from .ptq_replay import compute_step0_lv
from .solver import make_checkpoint_fn, rollout

EXIT_OK, EXIT_DIVERGED, EXIT_PREFLIGHT = 0, 3, 4
LV_LIMIT_MULT = 10.0
STEP0_SEED = 20260920
MEAN_KEYS = ("loss", "lv", "ltraj", "grad_norm", "clip_ratio")  # train.log 每 log_interval 步取均值


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", choices=LAYOUTS, required=True)
    p.add_argument("--save_path", type=Path, required=True)
    p.add_argument(
        "--act_mode", choices=ACT_MODES, default="none",
        help="none = 只做权重伪量化；ggml = 另模拟 CPU 后端对矩阵乘输入的处理（训练与验证同口径）",
    )
    p.add_argument(
        "--select_path", choices=("train", "alt"), default="train",
        help="best/ 按哪条验证路径选模：train = 训练激活路径（主结果）；alt = 另一条路径（如仅权重训练时按含激活选）",
    )
    p.add_argument("--lambda_traj", type=float, default=1.0, help="Ltraj 权重（开发集比较 0 与 1）")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--micro_batch", type=int, default=0, help=">0 时按微批次梯度累积，有效批量不变")
    p.add_argument("--num_iters", default="auto", help="auto = floor(2·N/batch_size) 或指定步数")
    p.add_argument("--phase1_frac", type=float, default=0.5, help="前多少比例只做单步")
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--traj_windows", default=DEFAULT_WINDOWS, help="start:length 逗号分隔")
    p.add_argument("--traj_mode", choices=("sample", "all"), default="sample")
    p.add_argument("--grad_ckpt", choices=("auto", "on", "off"), default="auto", help="auto：轨迹阶段开")
    p.add_argument("--val_every", type=int, default=500)
    p.add_argument(
        "--snapshot_steps", default="",
        help="逗号分隔的步号，到达时另存 step_XXXXXXX/（含 val.json）；须为 --val_every 的倍数且小于总步数",
    )
    p.add_argument("--log_interval", type=int, default=50)
    p.add_argument("--ckpt_interval", type=int, default=200)
    p.add_argument("--warmup_skip", type=int, default=3, help="吞吐统计排除前几步（冷启动）")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--num_threads", type=int, default=4)
    p.add_argument("--lmdb_dir", type=Path, default=TRAIN_LMDB)
    p.add_argument("--dev_lmdb_dir", type=Path, default=DEV_LMDB)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--pretrained_dir", type=Path, default=PRETRAINED_DIR)
    p.add_argument("--step0_baseline", type=Path, default=None, help="ptq_replay 产出的 step0_lv.json")
    p.add_argument("--step0_tolerance", type=float, default=0.1)
    p.add_argument("--skip_step0_check", action="store_true")
    p.add_argument("--resume", choices=("auto", "none"), default="auto")
    # 训练保护（§5.1）
    p.add_argument(
        "--ltraj_bounds", type=Path, default=None,
        help="dit_qat.calib 产出的各窗口 Ltraj 上限；缺省时在 step 0 按开发集前 --calib_batches 批现算并记录",
    )
    p.add_argument("--ltraj_bound_mult", type=float, default=10.0, help="现算上限 = 倍数 × 校准最大值")
    p.add_argument("--ltraj_strikes", type=int, default=3, help="同一窗口连续越界多少次判定持续异常并停训")
    p.add_argument("--calib_batches", type=int, default=8, help="现算 Ltraj 上限用的开发集批数")
    # F1 固定块尺度（§5.2）
    p.add_argument("--fix_block_scale", action="store_true", help="冻结每个 32 元素块的初始极值元素并夹住其余权重")
    # 冒烟 / 调试覆盖
    p.add_argument("--max_steps", type=int, default=0, help="覆盖 num_iters")
    p.add_argument("--stop_after", type=int, default=0, help="到达该步即保存 latest.pt 并退出（模拟中断，供续训测试）")
    p.add_argument("--traj_start", type=int, default=-1, help="覆盖相位边界步")
    p.add_argument("--val_batches", type=int, default=0, help="开发集只取前 K 批（0=全部）")
    p.add_argument("--step0_batches", type=int, default=0, help="覆盖基线批数（无基线文件时现算用）")
    p.add_argument("--step0_batch_size", type=int, default=256, help="现算基线的批大小（有基线文件时以文件为准）")
    return p.parse_args(argv)


def _lr_lambda(warmup_steps: int, num_iters: int):
    """warmup × 单段 cosine（与 cfg-distill 同式）。"""
    return lambda s: min(1.0, (s + 1) / max(1, warmup_steps)) * (
        0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, num_iters))))
    )


def rng_state() -> dict:
    return {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def log_line(path: Path, record: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_latest(ctx: dict, step: int, epoch: int, batch_in_epoch: int) -> None:
    path = ctx["args"].save_path / "latest.pt"
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model": {k: v.detach().cpu() for k, v in ctx["student"].state_dict().items()},
            "opt": ctx["opt"].state_dict(),
            "sched": ctx["sched"].state_dict(),
            "step": step,
            "epoch": epoch,
            "batch_in_epoch": batch_in_epoch,
            "num_iters": ctx["num_iters"],
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(ctx["args"]).items()},
            "layout": ctx["args"].layout,
            "act_mode": ctx["args"].act_mode,
            "trainable_names": ctx["report"].trainable,
            "frozen_hash": ctx["report"].frozen_hash,
            "ckpt_sha256": ctx["manifest_base"]["ckpt_sha256"],
            "best": ctx["best"],
            "val_history": ctx["val_history"],
            "first_lv": ctx["first_lv"],
            "step0_lv": ctx["step0_lv"],
            "guard": ctx["guard"],
            "fix_block_scale": ctx["scale_constraint"] is not None,
            "rng": rng_state(),
        },
        tmp,
    )
    os.replace(tmp, path)


@torch.no_grad()
def identity_check(teacher, student) -> float:
    """无舍入恒等：未套布局的学生与教师同设备前向逐位相同（须在 apply_layout 之前调用）。"""
    clear_layout(student)
    dev = next(student.parameters()).device
    c, h = student.in_channels, student.config.hidden_size
    torch.manual_seed(0)
    x, mu, cond = torch.randn(2, c, 4, device=dev), torch.randn(2, h, device=dev), torch.randn(2, c, 4, device=dev)
    t = torch.full((2,), 0.5, device=dev)
    dt, w = torch.zeros_like(t), torch.full_like(t, W)
    return float((student(x, mu, t, cond, dt, w) - teacher(x, mu, t, cond, dt, w)).abs().max())


def pre_flight(ctx: dict, args: argparse.Namespace, *, fresh: bool, identity: float | None) -> bool:
    """预检：恒等（仅首次，由 run() 在套布局前测得）、冻结哈希、F1 约束、第零步 Lv 对齐基线。"""
    ok = True
    if fresh:
        assert identity is not None
        print(f"[train] 无舍入恒等 max|Δ|={identity:.3e}")
        ok &= identity == 0.0
    frozen_now = model.frozen_bytes_hash(ctx["student"], ctx["report"].frozen)
    if frozen_now != ctx["report"].frozen_hash:
        print(f"[train] 冻结参数哈希不符：{frozen_now} != {ctx['report'].frozen_hash}", file=sys.stderr)
        ok = False
    if fresh:
        forward_ok = all(
            torch.equal(m._fq_weight(), fake_quant(m.weight, ctx["report"].targets[f"{n}.weight"]))
            for n, m in iter_2d_weights(ctx["student"]).items()
        )
        ok &= forward_ok
        print(f"[train] 前向值 == 反量化值: {forward_ok}")
    if args.fix_block_scale:
        c = ctx["scale_constraint"]
        if c is None:
            print("[train] --fix_block_scale 需要 block_scale 约束", file=sys.stderr)
            ok = False
        elif sorted(c.names) != sorted(ctx["report"].trainable):
            print("[train] 块尺度约束的可训练集合与当前布局不符", file=sys.stderr)
            ok = False
        else:
            rate = scalefix.scale_change_rate(c, ctx["student"])
            print(f"[train] 块尺度约束：{len(c.names)} 个矩阵，当前尺度变化率 {rate['scale_change_rate']:.3e}")
            ok &= rate["scale_change_rate"] == 0.0
    if fresh and ctx["step"] == 0 and not args.skip_step0_check:
        dev_ds = ctx["dev_ds"]
        if args.step0_baseline is not None:
            try:
                base = json.loads(args.step0_baseline.read_text())
                k, bs, seed = base["k_batches"], base["batch_size"], base["seed"]
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"[train] 无法读取第零步基线 {args.step0_baseline}：{exc}", file=sys.stderr)
                return False
            base_mode = base.get("act_mode", "none")
            if base_mode != args.act_mode:
                print(
                    f"[train] 第零步基线 {args.step0_baseline} 的激活模式 {base_mode} != --act_mode {args.act_mode}",
                    file=sys.stderr,
                )
                return False
        else:
            k, bs, seed = args.step0_batches or 8, args.step0_batch_size, STEP0_SEED
            print(f"[train] 警告：未提供第零步基线，按 {k}×{bs} 现算并记录", file=sys.stderr)
        now = compute_step0_lv(
            ctx["student"], ctx["teacher"], dev_ds, k_batches=k, batch_size=bs, seed=seed, device=ctx["device"]
        )
        now["act_mode"] = args.act_mode
        ctx["step0_lv"] = now
        ctx["step0_seed"] = seed
        if args.step0_baseline is not None:
            if base["batch_sha256"] != now["batch_sha256"]:
                print("[train] 第零步数据批次摘要与基线不一致", file=sys.stderr)
                ok = False
            rel = abs(now["lv"] - base["lv"]) / max(abs(base["lv"]), 1e-12)
            print(
                f"[train] 第零步 Lv={now['lv']:.6e} 基线={base['lv']:.6e} 相对偏差={rel:.2%}"
                f"（容差 {args.step0_tolerance:.0%}）"
            )
            ok &= rel <= args.step0_tolerance
        else:
            print(f"[train] 第零步 Lv={now['lv']:.6e}（现算，无基线可比）")
    elif fresh and ctx["step"] == 0:
        print("[train] 已跳过第零步基线检查（--skip_step0_check）")
    if not ok:
        print("[train] 预检失败", file=sys.stderr)
    return ok


def setup_guard(ctx: dict, dev_batches: list[Batch]) -> bool:
    """建立训练保护基准。首次：窗口上限来自 --ltraj_bounds 或 step 0 现算；续训：恢复 latest.pt 中的基准与计数。"""
    args, guard = ctx["args"], ctx["guard"]
    keys = [calib.key_of(s, ln) for s, ln in ctx["windows"]]
    if ctx["state"] is not None:
        saved = ctx["state"].get("guard") or {}
        guard.update(
            {
                "ltraj_bounds": saved.get("ltraj_bounds"),
                "ltraj_mult": saved.get("ltraj_mult", args.ltraj_bound_mult),
                "ltraj_source": saved.get("ltraj_source"),
                "strikes": dict(saved.get("strikes") or {}),
                "lv_hits": saved.get("lv_hits", 0),
                "ltraj_hits": saved.get("ltraj_hits", 0),
            }
        )
        print(f"[train] 已从 latest.pt 恢复越界计数 {guard['strikes']}")
    saved_bounds = guard["ltraj_bounds"]
    if not ctx["needs_traj_bounds"]:
        print("[train] 本次不会进入轨迹阶段，未校准 Ltraj 上限")
        return True
    windows = ctx["windows"]
    if args.ltraj_bounds:
        try:
            cal = json.loads(args.ltraj_bounds.read_text())
            bounds = {k: float(v["bound"]) for k, v in cal["ltraj"].items()}
            mult = float(cal.get("bound_mult", 0.0))
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            print(f"[train] 无法读取 Ltraj 校准结果 {args.ltraj_bounds}：{exc}", file=sys.stderr)
            return False
        if cal.get("layout") != args.layout or cal.get("ckpt_sha256") != ctx["manifest_base"]["ckpt_sha256"]:
            print("[train] Ltraj 校准布局或初始权重不一致", file=sys.stderr)
            return False
        if cal.get("act_mode", "none") != args.act_mode:
            print(
                f"[train] Ltraj 校准的激活模式 {cal.get('act_mode', 'none')} != --act_mode {args.act_mode}",
                file=sys.stderr,
            )
            return False
        if ctx.get("step0_lv") and cal.get("batch_sha256") != ctx["step0_lv"]["batch_sha256"]:
            print(f"[train] {args.ltraj_bounds} 的校准批次与第零步基线数据不一致", file=sys.stderr)
            return False
        if saved_bounds is not None and bounds != saved_bounds:
            print("[train] --ltraj_bounds 与 latest.pt 保存的上限不一致", file=sys.stderr)
            return False
        guard.update(ltraj_bounds=bounds, ltraj_mult=mult, ltraj_source=str(args.ltraj_bounds))
    elif saved_bounds is None:
        if ctx["step"] > 0:
            print("[train] 续训进入轨迹阶段前须用 --ltraj_bounds 提供初始权重的校准结果", file=sys.stderr)
            return False
        k = min(args.calib_batches, len(dev_batches))
        cal = calib.measure(
            ctx["teacher"], ctx["student"], dev_batches[:k], windows=windows, seed=ctx.get("step0_seed", STEP0_SEED),
            bound_mult=args.ltraj_bound_mult, log_prefix="[calib]",
        )
        cal.update(
            {"layout": args.layout, "ckpt_sha256": ctx["manifest_base"]["ckpt_sha256"], "act_mode": args.act_mode}
        )
        path = args.save_path / "ltraj_bounds.json"
        path.write_text(json.dumps(cal, indent=2, ensure_ascii=False))
        bounds = {key: float(v["bound"]) for key, v in cal["ltraj"].items()}
        guard.update({"ltraj_bounds": bounds, "ltraj_mult": args.ltraj_bound_mult, "ltraj_source": str(path)})
        print(f"[train] Ltraj 上限在 step 0 现算（{k} 批，倍数 {args.ltraj_bound_mult:g}）→ {path}")
    bounds = guard["ltraj_bounds"]
    if set(bounds) != set(keys) or not all(math.isfinite(v) and v > 0 for v in bounds.values()):
        print("[train] Ltraj 上限须覆盖所有指定窗口且为有限正数", file=sys.stderr)
        return False
    for key in keys:
        print(f"[train] 窗口 {key}: Ltraj 上限 {guard['ltraj_bounds'][key]:.3e}")
    return True


def check_record(ctx: dict, rec: dict) -> str | None:
    """优化器更新前的保护检查。返回停训原因，None 表示继续。"""
    g = ctx["guard"]
    values = [rec["lv"], rec["ltraj"], rec["grad_norm"], *rec["ltraj_windows"].values()]
    if not all(np.isfinite(v) for v in values):
        return "非有限值"
    # 第一步用本步 Lv 作基准（与原实现一致），之后用首个成功步的 Lv
    first = ctx["first_lv"] if ctx["first_lv"] is not None else rec["lv"]
    base = max((ctx.get("step0_lv") or {}).get("lv") or 0.0, first, 1e-12)
    if rec["lv"] > LV_LIMIT_MULT * base:
        g["lv_hits"] += 1
        return f"Lv={rec['lv']:.3e} 超过 {LV_LIMIT_MULT:g}× 基准 {LV_LIMIT_MULT * base:.3e}"
    if rec["phase"] == "traj":
        if not g["ltraj_bounds"]:
            return "缺少 Ltraj 上限"
        for key, value in rec["ltraj_windows"].items():
            bound = g["ltraj_bounds"][key]
            if value > bound:
                g["strikes"][key] = g["strikes"].get(key, 0) + 1
                g["ltraj_hits"] += 1
                if g["strikes"][key] >= g["strikes_max"]:
                    return f"窗口 {key} 的 Ltraj={value:.3e} 连续 {g['strikes'][key]} 次超过上限 {bound:.3e}"
            else:
                g["strikes"][key] = 0
    return None


def _export_with_val(ctx: dict, sub: str, result: dict) -> None:
    out = ctx["args"].save_path / sub
    export.export_student(
        ctx["student"], out, manifest={"val": result, **ctx["manifest_base"]}, expect_keys=ctx["n_keys"]
    )
    (out / "val.json").write_text(json.dumps(result, indent=2))


def validate(ctx: dict, step: int, *, save_dir: str | None = None) -> dict:
    """开发集评估（训练激活路径，全指标）+ 另一条激活路径的轨迹指标（alt）。选模键只用训练路径。"""
    args = ctx["args"]
    result = ctx["evaluator"].evaluate(ctx["student"], checkpoint_fn=ctx["val_ckpt_fn"])
    result["act_mode"] = args.act_mode
    result["step"] = step
    # 另一条路径只算轨迹：所有组都能在"含激活"路径上配对比较（docs/qat-w8a8-plan.md §4）
    alt_mode = "none" if args.act_mode != "none" else "ggml"
    with act_mode_override(ctx["student"], alt_mode):
        result["alt"] = {"act_mode": alt_mode, **ctx["evaluator"].evaluate_terminal(ctx["student"])}
    result["lv_step0"] = (ctx.get("step0_lv") or {}).get("lv")
    if ctx["init_trainable"]:
        result["encode_change"] = encode_stats.trainable_encode_stats(
            ctx["student"], ctx["init_trainable"], ctx["report"].targets
        )
    if ctx["scale_constraint"] is not None:
        rate = scalefix.scale_change_rate(ctx["scale_constraint"], ctx["student"])
        result["block_scale"] = rate
        if rate["scale_change_rate"] != 0.0:
            raise RuntimeError(f"块尺度约束失效：{rate['scale_change_rate']:.3%} 的块尺度改变")
    ctx["val_history"].append(result)
    # 选模键默认用训练路径；--select_path alt 时用另一条路径的轨迹终点（仅权重训练 + 含激活选模）
    key = selection_key(result["alt"] if args.select_path == "alt" else result)
    result["selected_by"] = args.select_path
    if ctx["best"] is None or key < ctx["best"]["key"]:
        ctx["best"] = {"key": key, "step": step}
        _export_with_val(ctx, "best", result)
    if save_dir:
        _export_with_val(ctx, save_dir, result)
    (args.save_path / "val_history.json").write_text(json.dumps(ctx["val_history"], indent=2))
    t, a = result["terminal"], result["alt"]["terminal"]
    print(
        f"[val] step={step} [{args.act_mode}] 终点 cos p1={t['cos_p1']:.6f} mean={t['cos_mean']:.6f}"
        f" min={t['cos_min']:.6f}@{t['worst_idx']} rel_l2={t['rel_l2_mean']:.3e}"
        f" Lv@0.7={result['lv_on_grid'].get('0.7', float('nan')):.3e}"
        f" | [{alt_mode}] p1={a['cos_p1']:.6f} mean={a['cos_mean']:.6f} min={a['cos_min']:.6f}@{a['worst_idx']}"
        f" best@{ctx['best']['step']}"
    )
    if "encode_change" in result:
        e = result["encode_change"]
        print(
            f"[val]   编码变化 q={e['q_changed']:.2%} d={e['d_changed']:.2%} 值={e['dequant_changed']:.2%}"
            f" 值变/q不变={e['dequant_changed_q_same']:.2%} 块含q变={e['block_any_q_changed']:.2%}"
        )
    if "block_scale" in result:
        print(f"[val]   块尺度变化率 {result['block_scale']['scale_change_rate']:.3%}")
    if "vel_on_traj" in result:
        v = result["vel_on_traj"]
        print("[val]   求解点速度误差 " + " ".join(f"{t:.3f}:{e:.2e}" for t, e in zip(v["t"], v["err"], strict=True)))
    frozen_now = model.frozen_bytes_hash(ctx["student"], ctx["report"].frozen)
    if frozen_now != ctx["report"].frozen_hash:
        raise RuntimeError("冻结参数在训练中发生变化")
    return result


def _save_diverged(ctx: dict, manifest_base: dict, rec: dict, reason: str, n_keys: int) -> None:
    export.export_student(
        ctx["student"],
        ctx["args"].save_path / "diverged",
        manifest={"step": ctx["step"], "reason": reason, **rec, "guard": ctx["guard"], **manifest_base},
        expect_keys=n_keys,
    )


def compute_grads(ctx: dict, batch, step: int, gen: torch.Generator) -> dict:
    """前向与反向，得到裁剪前的梯度；不更新优化器与调度器。"""
    args = ctx["args"]
    use_traj = args.lambda_traj != 0 and step >= ctx["traj_start"]
    t, z = sample_tz(batch.batch_size, gen, ctx["device"])
    chosen = ctx["windows"] if use_traj else []
    if use_traj and args.traj_mode == "sample":
        chosen = [chosen[int(torch.randint(len(chosen), (1,), generator=gen))]]
    micro = args.micro_batch if 0 < args.micro_batch < batch.batch_size else batch.batch_size
    totals = {"lv": 0.0, "ltraj": 0.0, "n_skipped": 0}
    per_window: dict[str, float] = {}
    ctx["opt"].zero_grad(set_to_none=True)
    # field_error 的分母与有效帧总量成正比，空掩码微批仅计入 n_skipped。
    weights = [1.0]
    if micro < batch.batch_size:
        mass = batch.mask.sum(dim=(1, 2)).clamp_min(0)
        counts = torch.stack([chunk.sum() for chunk in mass.split(micro)]).tolist()
        total = sum(counts)
        weights = [count / total if total else 0.0 for count in counts]
    for c, weight in enumerate(weights):
        sl = slice(c * micro, (c + 1) * micro)
        sub = Batch(batch.mu[sl], batch.x1[sl], batch.cond[sl], batch.mask[sl], batch.index)
        lv, _, _, n0 = single_step_loss(ctx["teacher"], ctx["student"], sub, t[sl], z[sl])
        loss = lv
        ltraj_val = 0.0
        if use_traj:
            with torch.no_grad():
                traj_d = rollout(ctx["teacher"], sub.mu, sub.cond, z[sl])
            values = [
                trajectory_loss(traj_d, ctx["student"], sub, s, ln, checkpoint_fn=ctx["ckpt_fn"])[0] for s, ln in chosen
            ]
            ltraj = torch.stack(values).mean()
            loss = loss + args.lambda_traj * ltraj
            ltraj_val = float(ltraj.detach())
            for (s, ln), v in zip(chosen, values, strict=True):
                key = calib.key_of(s, ln)
                per_window[key] = per_window.get(key, 0.0) + float(v.detach()) * weight
        (loss * weight).backward()
        totals["lv"] += float(lv.detach()) * weight
        totals["ltraj"] += ltraj_val * weight
        totals["n_skipped"] += n0
    grads = [p.grad for p in ctx["trainable"] if p.grad is not None]
    pre = float(torch.nn.utils.get_total_norm(grads, norm_type=2.0, error_if_nonfinite=False)) if grads else 0.0
    totals.update(
        {
            "loss": totals["lv"] + (args.lambda_traj * totals["ltraj"] if use_traj else 0.0),
            "grad_norm": pre,
            "clip_ratio": min(1.0, args.max_grad_norm / pre) if pre > 0 else 1.0,
            "clipped": pre > args.max_grad_norm,
            "window": [calib.key_of(s, ln) for s, ln in chosen] if use_traj else [],
            "ltraj_windows": per_window,
            "phase": "traj" if use_traj else "single",
        }
    )
    return totals


def apply_update(ctx: dict, rec: dict) -> None:
    """裁剪梯度、更新优化器与调度器；F1 在更新后投影回固定块尺度的可行域。"""
    args = ctx["args"]
    torch.nn.utils.clip_grad_norm_(ctx["trainable"], args.max_grad_norm)
    ctx["opt"].step()
    ctx["sched"].step()
    if ctx["scale_constraint"] is not None:
        rec["projection"] = scalefix.project(ctx["scale_constraint"], ctx["student"])


def run(args: argparse.Namespace) -> int:
    device = torch.device(args.device)
    env.setup_determinism(args.num_threads)
    torch.manual_seed(args.seed)
    args.save_path.mkdir(parents=True, exist_ok=True)
    log_path = args.save_path / "train.log"
    t_start = time.time()

    # ---- 续训状态
    latest = args.save_path / "latest.pt"
    state = None
    if args.resume == "auto" and latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        print(f"[train] 从 latest.pt 恢复：step={state['step']} epoch={state['epoch']} batch={state['batch_in_epoch']}")
    if state and state["layout"] != args.layout:
        print(f"[train] latest.pt 布局 {state['layout']} != {args.layout}", file=sys.stderr)
        return EXIT_PREFLIGHT
    if state and bool(state.get("fix_block_scale")) != args.fix_block_scale:
        print("[train] latest.pt 的 --fix_block_scale 与本次不一致", file=sys.stderr)
        return EXIT_PREFLIGHT
    if state and state.get("act_mode", "none") != args.act_mode:
        print(
            f"[train] latest.pt 的激活模式 {state.get('act_mode', 'none')} != --act_mode {args.act_mode}",
            file=sys.stderr,
        )
        return EXIT_PREFLIGHT

    if state:
        for name in ("seed", "batch_size"):
            if state.get("args", {}).get(name) != getattr(args, name):
                print(f"[train] latest.pt 的 --{name} 缺失或与本次不一致", file=sys.stderr)
                return EXIT_PREFLIGHT
        if state.get("args", {}).get("select_path", "train") != args.select_path:
            print("[train] latest.pt 的 --select_path 与本次不一致（best 的选模路径须固定）", file=sys.stderr)
            return EXIT_PREFLIGHT

    # ---- 数据与步数
    ds = BlockConditionDataset(args.lmdb_dir, args.pretrained_dir)
    if args.max_steps:
        num_iters = args.max_steps
    else:
        num_iters = math.floor(2 * len(ds) / args.batch_size) if args.num_iters == "auto" else int(args.num_iters)
    traj_start = args.traj_start if args.traj_start >= 0 else int(num_iters * args.phase1_frac)
    try:
        snapshots = {int(s) for s in args.snapshot_steps.split(",") if s.strip()}
    except ValueError:
        print(f"[train] --snapshot_steps 须为逗号分隔的整数：{args.snapshot_steps!r}", file=sys.stderr)
        return EXIT_PREFLIGHT
    bad_snapshots = sorted(s for s in snapshots if s <= 0 or s >= num_iters or s % args.val_every)
    if bad_snapshots:
        print(
            f"[train] --snapshot_steps 须为 --val_every 的倍数且在 1～{num_iters - 1} 之间，非法项：{bad_snapshots}",
            file=sys.stderr,
        )
        return EXIT_PREFLIGHT
    if state and state["num_iters"] != num_iters:
        print(f"[train] latest.pt 的 num_iters={state['num_iters']} 与本次 {num_iters} 不符", file=sys.stderr)
        return EXIT_PREFLIGHT
    step = int(state["step"]) if state else 0
    if step >= num_iters or (args.stop_after and step >= args.stop_after):
        print(f"[train] 已达到目标步数（step={step}）")
        return EXIT_OK

    if step > 0 and (state.get("first_lv") is None or not math.isfinite(state["first_lv"])):
        print("[train] latest.pt 缺少有效的首次更新基准 first_lv，无法安全续训", file=sys.stderr)
        return EXIT_PREFLIGHT

    ckpt_sha256 = sha256_file(args.ckpt)
    if state and state.get("ckpt_sha256") != ckpt_sha256:
        print("[train] latest.pt 缺少初始教师检查点 SHA-256 或与 --ckpt 不一致", file=sys.stderr)
        return EXIT_PREFLIGHT

    # ---- 模型：首次先在未套布局的学生上做无舍入恒等检查，再套布局；续训先套布局再加载主权重
    teacher, student = model.build_teacher_and_student(args.pretrained_dir, args.ckpt)
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student.to(device)
    identity = None
    if state:
        report = apply_layout(student, args.layout, ste=True, act_mode=args.act_mode)
        if report.trainable != state["trainable_names"] or report.frozen_hash != state["frozen_hash"]:
            print("[train] latest.pt 的可训练集合或冻结哈希与当前布局不符", file=sys.stderr)
            return EXIT_PREFLIGHT
        student.load_state_dict({k: v.to(device) for k, v in state["model"].items()}, strict=True)
    else:
        identity = identity_check(teacher, student)
        report = apply_layout(student, args.layout, ste=True, act_mode=args.act_mode)

    dev_ds = BlockConditionDataset(args.dev_lmdb_dir, args.pretrained_dir)
    k_dev = args.val_batches or math.ceil(len(dev_ds) / args.batch_size)
    dev = load_batches(dev_ds, dev_indices(len(dev_ds), k_dev, args.batch_size), args.batch_size, device)
    evaluator = DevEvaluator(teacher, dev, z_seed=args.seed)
    if not evaluator.n_valid:
        print("[train] 开发集没有有效掩码样本，无法选模", file=sys.stderr)
        return EXIT_PREFLIGHT

    trainable = trainable_parameters(student)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        _lr_lambda(args.warmup_steps, num_iters),
    )
    if state:
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])  # 只 load，不 replay：replay 会使 last_epoch 翻倍

    # ---- F1 固定块尺度约束：首次从当前（未更新）主权重记录；续训从文件恢复
    scale_constraint = None
    scale_path = args.save_path / "block_scale.pt"
    if args.fix_block_scale:
        if state:
            if not scale_path.exists():
                print(f"[train] 缺少 {scale_path}", file=sys.stderr)
                return EXIT_PREFLIGHT
            scale_constraint = scalefix.load(scale_path)
        else:
            scale_constraint = scalefix.capture(student, report.trainable, report.targets)
            scalefix.save(scale_constraint, scale_path)
            print(f"[train] 已记录 {len(scale_constraint.names)} 个矩阵的块尺度约束 → {scale_path}")

    # ---- 编码统计的参考权重：首次为当前主权重；续训取 step_0000000 导出
    init_trainable: dict[str, torch.Tensor] = {}
    if state:
        from safetensors.torch import load_file

        ref = load_file(str(args.save_path / "step_0000000" / "model.safetensors"), device="cpu")
        init_trainable = {n: ref[n] for n in report.trainable}  # report.trainable 已是 state_dict 键
    else:
        init_trainable = {
            f"{n}.weight": m.weight.detach().cpu().clone() for n, m in iter_2d_weights(student).items()
            if f"{n}.weight" in report.trainable
        }

    n_keys = len(student.state_dict())
    manifest_base = {
        "model_variant": "cfg-qat",
        "teacher_variant": "cfg",
        "git": git_commit(),
        "torch": torch.__version__,
        "device": str(device),
        "layout": args.layout,
        "act_mode": args.act_mode,
        "ckpt": str(args.ckpt),
        "ckpt_sha256": ckpt_sha256,
    }
    needs_traj_bounds = args.lambda_traj != 0 and traj_start < min(args.stop_after or num_iters, num_iters)
    ctx = {
        "args": args,
        "device": device,
        "teacher": teacher,
        "student": student,
        "opt": opt,
        "sched": sched,
        "trainable": trainable,
        "num_iters": num_iters, "traj_start": traj_start, "windows": windows_from_spec(args.traj_windows),
        "dev_ds": dev_ds, "evaluator": evaluator, "n_keys": n_keys, "manifest_base": manifest_base,
        "best": state["best"] if state else None, "val_history": state["val_history"] if state else [],
        "step": step, "report": report, "step0_seed": STEP0_SEED,
        "step0_lv": state.get("step0_lv") if state else None,
        "first_lv": state.get("first_lv") if state else None,
        "state": state, "needs_traj_bounds": needs_traj_bounds,
        "ckpt_fn": make_checkpoint_fn() if args.grad_ckpt != "off" else None,
        "val_ckpt_fn": None,
        "init_trainable": init_trainable,
        "scale_constraint": scale_constraint,
        "guard": {
            "lv_hits": 0, "ltraj_hits": 0, "strikes": {},
            "strikes_max": max(1, args.ltraj_strikes),
            "ltraj_bounds": None, "ltraj_mult": args.ltraj_bound_mult, "ltraj_source": None,
        },
    }
    if not pre_flight(ctx, args, fresh=state is None, identity=identity):
        return EXIT_PREFLIGHT
    if not setup_guard(ctx, dev):
        return EXIT_PREFLIGHT
    ctx["state"] = None
    (args.save_path / "manifest.json").write_text(
        json.dumps(
            {
                **manifest_base,
                "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                "num_iters": num_iters,
                "traj_start": traj_start,
                "targets": {
                    k: {
                        "target": v,
                        "shape": list(student.state_dict()[k].shape),
                        "trainable": k in ctx["report"].trainable,
                    }
                    for k, v in ctx["report"].targets.items()
                },
                "counts": ctx["report"].counts,
                "trainable_names": ctx["report"].trainable,
                "n_optimizer_params": len(trainable),
                "frozen_hash": ctx["report"].frozen_hash,
                "train_data": data_fingerprint(ds),
                "dev_data": data_fingerprint(dev_ds),
                "dev_batches": len(dev),
                "step0_lv": ctx["step0_lv"],
                "guard": {**ctx["guard"], "lv_limit_mult": LV_LIMIT_MULT},
                "fix_block_scale": scale_constraint is not None,
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    with env.math_sdpa():
        if ctx["step"] == 0:
            validate(ctx, 0, save_dir="step_0000000")
        sampler = BlockShuffleSampler(ds.cum, seed=args.seed)
        epoch = int(state["epoch"]) if state else 0
        batch_in_epoch = int(state["batch_in_epoch"]) if state else 0
        n_batches_epoch = len(ds) // args.batch_size
        if not n_batches_epoch:
            print("[train] 训练集不足一个完整批次", file=sys.stderr)
            return EXIT_PREFLIGHT
        it = None
        log_acc, t_log = [], time.time()
        while ctx["step"] < num_iters:
            if it is None:
                loader = make_loader(
                    ds, epoch_indices(sampler, epoch), args.batch_size,
                    start_batch=batch_in_epoch, num_workers=args.num_workers,
                )
                it = iter(loader)
            tensors = next(it)
            batch = batch_to_fp32(tensors, device, batch_in_epoch)
            gen = torch.Generator().manual_seed(args.seed * 1_000_003 + ctx["step"])
            rec = compute_grads(ctx, batch, ctx["step"], gen)
            # 保护检查在优化器与调度器更新之前；停训时 latest.pt 与 diverged/ 均为最后一次有效更新后的状态
            reason = check_record(ctx, rec)
            if reason is not None:
                _save_diverged(ctx, manifest_base, rec, reason, n_keys)
                save_latest(ctx, ctx["step"], epoch, batch_in_epoch)
                print(
                    f"[train] 停训（{reason}）：step={ctx['step'] + 1} 窗口={rec['window']} lv={rec['lv']:.3e} "
                    f"ltraj={rec['ltraj']:.3e} 裁剪前范数={rec['grad_norm']:.4f}",
                    file=sys.stderr,
                )
                return EXIT_DIVERGED
            apply_update(ctx, rec)
            ctx["step"] += 1
            batch_in_epoch += 1
            if batch_in_epoch >= n_batches_epoch:
                epoch, batch_in_epoch = epoch + 1, 0
                it = None
            if ctx["first_lv"] is None:
                ctx["first_lv"] = rec["lv"]
            if ctx["step"] == args.warmup_skip:  # 冷启动不计入吞吐
                log_acc, t_log = [], time.time()
            log_acc.append(rec)
            if ctx["step"] % args.log_interval == 0:
                windows_seen = sorted({k for r in log_acc for k in r["ltraj_windows"]})
                means = {k: float(np.mean([r[k] for r in log_acc])) for k in MEAN_KEYS}
                rec_log = {
                    "step": ctx["step"], "phase": rec["phase"],
                    **means,
                    "n_clipped": sum(bool(r["clipped"]) for r in log_acc),
                    "n_skipped": sum(r["n_skipped"] for r in log_acc),
                    "strikes": dict(ctx["guard"]["strikes"]),
                    "lr": sched.get_last_lr()[0],
                    "window": rec["window"],
                    "ltraj_windows": {
                        k: float(np.mean([r["ltraj_windows"][k] for r in log_acc if k in r["ltraj_windows"]]))
                        for k in windows_seen
                    },
                    "projection": (
                        {k: int(np.sum([r["projection"][k] for r in log_acc])) for k in ("clamped", "restored")}
                        if "projection" in rec else None
                    ),
                    "ips": (
                        round(len(log_acc) / max(1e-9, time.time() - t_log), 3)
                        if ctx["step"] > args.warmup_skip
                        else None
                    ),
                    "epoch": epoch,
                }
                log_line(log_path, rec_log)
                print(
                    f"[train] step={ctx['step']}/{num_iters} {rec['phase']} loss={rec_log['loss']:.3e}"
                    f" lv={rec_log['lv']:.3e} ltraj={rec_log['ltraj']:.3e} gnorm={rec_log['grad_norm']:.3f}"
                    f" clip={rec_log['n_clipped']}/{len(log_acc)} lr={rec_log['lr']:.2e} ips={rec_log['ips']}"
                )
                log_acc, t_log = [], time.time()
            if ctx["step"] == num_iters:
                break  # 由下方 final 验证后统一保存
            if ctx["step"] % args.val_every == 0:
                validate(ctx, ctx["step"], save_dir=f"step_{ctx['step']:07d}" if ctx["step"] in snapshots else None)
            pause = args.stop_after and ctx["step"] >= args.stop_after
            if pause or ctx["step"] % args.ckpt_interval == 0:
                save_latest(ctx, ctx["step"], epoch, batch_in_epoch)
            if pause:
                print(f"[train] 按 --stop_after 在 step={ctx['step']} 暂停，latest.pt 已保存")
                return EXIT_OK
        validate(ctx, ctx["step"], save_dir="final")
        save_latest(ctx, ctx["step"], epoch, batch_in_epoch)
    elapsed_min = (time.time() - t_start) / 60
    log_line(log_path, {"done": True, "step": ctx["step"], "elapsed_min": round(elapsed_min, 2), "best": ctx["best"]})
    print(f"[train] 完成 {ctx['step']} 步，用时 {elapsed_min:.1f} min，best@{ctx['best']['step']} → {args.save_path}")
    return EXIT_OK


def main(argv=None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
