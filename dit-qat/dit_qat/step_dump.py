"""逐帧逐步转储 10 步轨迹（FP32 教师、按布局伪量化的学生、可选模拟 ggml 激活处理的学生）。

ggml 侧用 `VOXCPM_DIT_STEP_DUMP=<path> voxcpm-dit-replay <GGUF> <dit_distill.npz>` 得到 [N, steps, C·T]；
本工具输出 x_fp32 / x_<layout> [/ x_emul] 均为 [N, steps+1, 64, 4]（索引 0 为 x0），按 dit_distill.npz 的帧序。
用于 docs/training-P-lr1e-6-degradation.md §5.4 的帧 13 归因。

用法：cd dit-qat && python -m dit_qat.step_dump --layout P --out ../assets/qat/frame13/pytorch-steps.npz
"""

from __future__ import annotations

import argparse
import sys
import types
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from . import env, model
from .apply import act_mode_override, apply_layout
from .env import DEFAULT_CKPT, MOCK_NPZ, PRETRAINED_DIR
from .fakequant import fp16_round, q8_0_act_round
from .layouts import LAYOUTS
from .model import iter_2d_weights
from .ptq_replay import load_mock
from .solver import rollout


def _capture(traj: list):
    """返回 rollout 的 on_step 回调：把第 k 步后的 x 存入 traj[k]。"""

    def on_step(k, v, x):
        traj[k] = x.detach().cpu()

    return on_step


def emulate_ggml_act(estimator, targets: dict[str, str]) -> int:
    """诊断参照：把各二维矩阵的前向改为模拟 ggml CPU 对激活的处理（inference 构建下激活为 F32）：
    量化权重（Q8_0/Q4_0）的输入沿最后一维按 32 元素块动态量化到 Q8_0；F16 权重的输入舍入到 F16
    （vec_dot_f16 为 F16 操作数、FP32 乘加）。返回改写的模块数。

    这是帧 13 归因（docs/training-P-lr1e-6-degradation.md §7.4）中对设备转储验证过的路径；
    训练用 apply_layout(act_mode="ggml") 是同一口径的正式实现，tests/test_act_quant.py 核对二者逐位一致。
    本工具的 x_emul 现直接用 act_mode_override。"""
    n = 0
    for name, module in iter_2d_weights(estimator).items():
        act = q8_0_act_round if targets[f"{name}.weight"] != "f16" else fp16_round
        orig = module.forward

        def fwd(self, x, _orig=orig, _act=act):
            return _orig(_act(x))

        module.forward = types.MethodType(fwd, module)
        n += 1
    return n


def _rollout_frames(est, data, idx, device) -> np.ndarray:
    rows = []
    for i in idx:
        mu, cond, x0 = (torch.from_numpy(data[k][i : i + 1]).to(device) for k in ("mu", "cond", "x0"))
        traj = [x0] + [None] * 10
        rollout(est, mu, cond, x0, on_step=_capture(traj))
        rows.append(torch.stack(traj)[:, 0].numpy())  # 去掉 B=1 → [11, 64, 4]
    return np.ascontiguousarray(np.stack(rows))


@torch.no_grad()
def dump(args) -> dict[str, np.ndarray]:
    device = torch.device(args.device)
    env.setup_determinism(args.num_threads)
    teacher, student = model.build_teacher_and_student(args.pretrained_dir, args.ckpt)
    teacher.to(device).eval()
    student.to(device)
    apply_layout(student, args.layout, ste=False)
    data = load_mock(args.mock, args.ckpt)
    n = data["mu"].shape[0]
    idx = np.arange(n) if args.frames in ("", "all") else np.array([int(x) for x in args.frames.split(",")])
    out = {"index": idx}
    jobs = []
    if not args.only_emul:
        jobs += [("x_fp32", teacher), (f"x_{args.layout}", student)]
    if args.emulate_act:
        jobs.append(("x_emul", student))
    with env.math_sdpa():
        for name, est in jobs:
            # x_emul 与训练的 act_mode="ggml" 同一实现；前两项算完后再切换学生前向
            cm = act_mode_override(student, "ggml") if name == "x_emul" else nullcontext()
            with cm:
                out[name] = _rollout_frames(est, data, idx, device)
            print(f"[step-dump] {name}: {out[name].shape}", file=sys.stderr)
    out["latent_ref"] = data["latent_ref"][idx]
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", choices=LAYOUTS, default="P")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frames", default="all", help="all 或逗号分隔的帧索引")
    p.add_argument("--emulate_act", action="store_true", help="另输出模拟 ggml 激活处理的轨迹 x_emul")
    p.add_argument("--only_emul", action="store_true", help="只输出 x_emul（配合 --emulate_act）")
    p.add_argument("--device", default="cpu")
    p.add_argument("--num_threads", type=int, default=4)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--mock", type=Path, default=MOCK_NPZ)
    p.add_argument("--pretrained_dir", type=Path, default=PRETRAINED_DIR)
    args = p.parse_args(argv)
    out = dump(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    print(f"[step-dump] 已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
