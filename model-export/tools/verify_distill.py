"""CFG 蒸馏学生对拍：本仓蒸馏实现（dit/ + weights/cfg/k12_single_v1）vs 训练仓参考实现
（cfg-distill/voxcpm + 蒸馏 safetensors）。

对拍口径与 tools/verify.py 一致：同权重、同输入、CPU fp32、阈值 1e-6（bit 级）。

    腿 1  单步估计器 forward(w=2.0)：随机 x/mu/t/cond/dt，
          本仓 VoxCPMLocDiT(use_distill=True) vs cfg-distill VoxCPMLocDiT
    腿 2  10 步全轨迹：本仓 sample_patch_distill vs 内联复刻的 distill_solver
          （网格/步进/单前向/dt=0/w 烘焙逐项对齐 cfg-distill unified_cfm.py；
          不 import 其 unified_cfm.py——顶层 torch.func.jvp 依赖）

参考实现使用 cfg-distill 的学生权重（DISTILL_DIT_SAFETENSORS，91 键 BF16→fp32，8 层 patch 4）；
导出实现使用 weights/cfg/k12_single_v1/unified.safetensors 的 dit.*（由 export_weights --dit-weights
从同一文件导出，fp32）——两侧权重同源，差异只剩实现。

实验检查点（如 dit-qat-distill 产物）用 --dit-weights 与 --weights-dir 显式指定同一来源的两份权重；
默认路径强制 SHA，其他路径只做结构校验。

用法: cd model-export && python -m tools.verify_distill [--dit-weights PATH] [--weights-dir DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from dit import DitConfig, VoxCPMLocDiT
from dit.sampler import make_t_span, sample_patch_distill

from tools.common import (
    DISTILL_DIT_SAFETENSORS,
    ORIG_CONFIG_JSON,
    PASS_THRESHOLD,
    WEIGHTS_DISTILL_DIR,
    load_distill_locdit_module,
    load_distill_state_dict,
)

SEED = 20260920
W = 2.0          # 训练/推理引导强度（cfg_value 即 w）
N_TIMESTEPS = 10
SWAY = 1.0
CONFIG = DitConfig()
B, C, T, T_COND, H = 1, CONFIG.in_channels, CONFIG.patch_size, CONFIG.patch_size, CONFIG.hidden_size


def build_teacher(ckpt: Path = DISTILL_DIT_SAFETENSORS) -> torch.nn.Module:
    """cfg-distill 参考 VoxCPMLocDiT（含 cfg_mlp），加载蒸馏 safetensors（fp32）。

    默认检查点强制 SHA；显式指定的实验权重（如 dit-qat-distill 产物）只做结构校验。
    """
    mod = load_distill_locdit_module()
    cfg = __import__("json").loads(ORIG_CONFIG_JSON.read_text())
    decoder_config = sys.modules["distx.minicpm4.config"].MiniCPM4Config(**cfg["lm_config"])
    # 对齐 voxcpm.py：lm_config 深拷贝后覆写 DiT 结构字段
    dit_cfg = cfg["dit_config"]
    decoder_config.hidden_size = dit_cfg["hidden_dim"]
    decoder_config.intermediate_size = dit_cfg["ffn_dim"]
    decoder_config.num_attention_heads = dit_cfg["num_heads"]
    decoder_config.num_hidden_layers = dit_cfg["num_layers"]
    decoder_config.kv_channels = dit_cfg.get("kv_channels")
    decoder_config.vocab_size = 0
    teacher = mod.VoxCPMLocDiT(decoder_config, in_channels=cfg["feat_dim"])
    sd = {k: v.to(torch.float32) for k, v in load_distill_state_dict(Path(ckpt)).items()}
    missing, unexpected = teacher.load_state_dict(sd, strict=False)
    assert not unexpected, f"教师权重多余键: {unexpected}"
    assert not missing, f"教师权重缺失键: {missing}"
    teacher.eval()
    return teacher


def build_student(weights_dir: Path = WEIGHTS_DISTILL_DIR) -> VoxCPMLocDiT:
    """本仓蒸馏学生，从统一权重目录加载（fp32；默认 weights/cfg/k12_single_v1）。"""
    return VoxCPMLocDiT.from_weights(
        Path(weights_dir), config=DitConfig(use_distill=True), device="cpu")


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max())


def distill_solver_reference(estimator, mu, cond, patch_size, x0) -> torch.Tensor:
    """内联复刻 cfg-distill UnifiedCFM.distill_solver（use_dt_embed=False）。

    逐行对齐 unified_cfm.py：网格 linspace(1,0,n+1)+sway、每步单前向、
    d_in 恒 0、w 烘焙、x = x - dt*v。
    """
    b, _ = mu.shape
    dtype = mu.dtype
    x = x0.clone()
    t_span = torch.linspace(1, 0, N_TIMESTEPS + 1, dtype=dtype)
    half_pi_t = torch.pi / 2 * t_span
    sway_offset = torch.cos(half_pi_t) - 1 + t_span
    t_span = t_span + SWAY * sway_offset
    w_t = torch.full((b,), float(W), dtype=dtype)
    for step in range(1, len(t_span)):
        t = t_span[step - 1]
        dt = t_span[step - 1] - t_span[step]
        t_in = torch.full((b,), float(t), dtype=dtype)
        d_in = torch.zeros_like(t_in)
        v = estimator(x, mu, t_in, cond, d_in, w_t)
        x = x - dt * v
    return x


def verify(ckpt: Path, weights_dir: Path) -> None:
    torch.manual_seed(SEED)
    print(f"[verify-distill] 教师权重: {ckpt}")
    print(f"[verify-distill] 学生权重: {Path(weights_dir) / 'unified.safetensors'}")

    teacher = build_teacher(ckpt)
    student = build_student(weights_dir)
    # 权重同源自检：同名参数应逐位一致（否则对拍对象错了）
    t_sd = teacher.state_dict()
    s_sd = student.state_dict()
    assert set(t_sd) == set(s_sd), f"键集不一致: {set(t_sd) ^ set(s_sd)}"
    for k in t_sd:
        assert torch.equal(t_sd[k], s_sd[k]), f"权重不同源（{k} 差异）"
    print(f"[verify-distill] 权重同源自检通过（{len(t_sd)} 键逐位一致）")

    # 固定随机输入（fp32；形状对齐真实推理 B=1, T=2, T'=2）
    x = torch.randn(B, C, T)
    mu = torch.randn(B, H)
    t = torch.rand(B)
    cond = torch.randn(B, C, T_COND)
    dt = torch.zeros(B)
    w = torch.full((B,), W)

    # ---- 腿 1：单步 forward(w) ----
    with torch.no_grad():
        v_teacher = teacher(x, mu, t, cond, dt, w)
        v_student = student(x, mu, t, cond, dt, w)
    diff1 = max_abs_diff(v_teacher, v_student)
    print(f"腿 1  单步 forward(w={W}): max|Δ| = {diff1:.3e}")
    assert diff1 <= PASS_THRESHOLD, f"腿 1 超差: {diff1} > {PASS_THRESHOLD}"

    # ---- 腿 2：10 步全轨迹（同 x0 起点） ----
    x0 = torch.randn(B, C, T)
    with torch.no_grad():
        traj_teacher = distill_solver_reference(teacher, mu, cond, T, x0)
        traj_student = sample_patch_distill(
            student, mu=mu, cond=cond, patch_size=T, n_timesteps=N_TIMESTEPS,
            w=W, sway_sampling_coef=SWAY, temperature=1.0, x0=x0,
        )
    diff2 = max_abs_diff(traj_teacher, traj_student)
    print(f"腿 2  10 步全轨迹:      max|Δ| = {diff2:.3e}")
    assert diff2 <= PASS_THRESHOLD, f"腿 2 超差: {diff2} > {PASS_THRESHOLD}"

    # ---- 附带检查：时间网格与 base 采样完全一致（蒸馏不改网格） ----
    grid = make_t_span(N_TIMESTEPS, SWAY, "cpu", torch.float32)
    ref = torch.linspace(1, 0, N_TIMESTEPS + 1)
    ref = ref + SWAY * (torch.cos(torch.pi / 2 * ref) - 1 + ref)
    assert torch.equal(grid, ref), "蒸馏网格与 base make_t_span 不一致"
    print(f"腿 3  时间网格与 base 采样一致（{N_TIMESTEPS}+1 点，sway={SWAY}）")

    print(f"[verify-distill] PASS（阈值 {PASS_THRESHOLD}）")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dit-weights", type=Path, default=DISTILL_DIT_SAFETENSORS,
        help=f"蒸馏 DiT safetensors（91 键裸名）；默认 {DISTILL_DIT_SAFETENSORS}，实验检查点显式给出",
    )
    parser.add_argument(
        "--weights-dir", type=Path, default=WEIGHTS_DISTILL_DIR,
        help=f"统一权重目录（含 dit.*）；默认 {WEIGHTS_DISTILL_DIR}",
    )
    args = parser.parse_args()
    verify(args.dit_weights, args.weights_dir)


if __name__ == "__main__":
    main()
