"""VoxCPMLocDiT 独立实现测试。

不依赖权重文件：结构/shape 测试用随机初始化跑通全链路；
权重与 mock 数据存在时，额外验证加载。
"""

from pathlib import Path

import torch
from dit import DitConfig, VoxCPMLocDiT, sample_patch

ROOT = Path(__file__).resolve().parent.parent.parent  # 仓库根
WEIGHTS_DIR = ROOT / "assets" / "weights/official"
P = DitConfig().patch_size  # patch_size（1.5：4 帧）


def make_model() -> VoxCPMLocDiT:
    torch.manual_seed(0)
    return VoxCPMLocDiT(DitConfig()).eval()


def make_inputs(batch: int = 1) -> dict:
    torch.manual_seed(1)
    return {
        "x": torch.randn(batch, 64, P),
        "mu": torch.randn(batch, 1024),
        "t": torch.full((batch,), 0.5),
        "cond": torch.randn(batch, 64, P),
        "dt": torch.zeros(batch),
    }


def test_config_defaults():
    cfg = DitConfig()
    assert cfg.hidden_size == 1024
    assert cfg.num_hidden_layers == 8
    assert cfg.num_attention_heads == 16
    assert cfg.num_key_value_heads == 2
    assert cfg.head_dim == 64
    assert cfg.patch_size == 4
    assert len(cfg.rope_short_factor) == 32
    # 采样超参对齐参考实现（euler / cfg=2.0 / sway=1.0 / cfg_zero_star）
    assert cfg.n_timesteps == 10
    assert cfg.cfg_value == 2.0
    assert cfg.sway_sampling_coef == 1.0
    assert cfg.use_cfg_zero_star is True


def test_forward_shapes():
    """[B,64,P]×[B,1024]×[B]×[B,64,P]×[B] → v_pred [B,64,P]（P=patch_size）。"""
    dit = make_model()
    for b in (1, 2):  # 2 = CFG 双分支口径
        v = dit(**make_inputs(batch=b))
        assert v.shape == (b, 64, P), f"B={b}: v.shape={v.shape}"


def test_forward_is_deterministic():
    dit = make_model()
    inputs = make_inputs()
    assert torch.equal(dit(**inputs), dit(**inputs))


def test_dt_zero_is_effective_zero_step_embedding():
    """dt 仅经 delta_time_mlp 参与 t 嵌入：dt=0 与显式零张量一致，且与 dt=1 不同。"""
    dit = make_model()
    inputs = make_inputs()
    v_zero = dit(**inputs)
    v_zero_explicit = dit(**{**inputs, "dt": torch.zeros_like(inputs["dt"])})
    assert torch.equal(v_zero, v_zero_explicit)
    v_one = dit(**{**inputs, "dt": torch.ones_like(inputs["dt"])})
    assert not torch.equal(v_zero, v_one)


def test_mu_uncond_branch_changes_output():
    """mu 置零（CFG 无条件分支）应显著改变输出，确认 mu 通路生效。"""
    dit = make_model()
    inputs = make_inputs()
    v_cond = dit(**inputs)
    v_uncond = dit(**{**inputs, "mu": torch.zeros_like(inputs["mu"])})
    assert not torch.allclose(v_cond, v_uncond)


def test_sampler_shapes_and_zero_init():
    """完整 ODE 冒烟：输出 shape 正确；cfg_zero_star 首步不调 estimator。"""
    dit = make_model()
    torch.manual_seed(2)
    mu, cond = torch.randn(1, 1024), torch.randn(1, 64, P)

    steps: list[int] = []
    out = sample_patch(
        dit, mu, cond, patch_size=P, n_timesteps=10,
        on_step=lambda step, io: steps.append(step) if "v_pred" in io else None,
    )
    assert out.shape == (1, 64, P)
    # 11 个时间点 → 10 步；首步置零 → 9 次估计器调用（step 2..10）
    assert steps == list(range(2, 11))


def test_sampler_replay_is_deterministic():
    """同一初始噪声两次采样结果 bit 一致。"""
    dit = make_model()
    torch.manual_seed(3)
    mu, cond = torch.randn(1, 1024), torch.randn(1, 64, P)
    x0 = torch.randn(1, 64, P)
    out1 = sample_patch(dit, mu, cond, patch_size=P, x0=x0)
    out2 = sample_patch(dit, mu, cond, patch_size=P, x0=x0)
    assert torch.equal(out1, out2)


def test_load_exported_weights():
    """有统一权重时：从 unified.safetensors strict 加载并可前向。"""
    from tools.common import UNIFIED_WEIGHTS_PATH

    if not UNIFIED_WEIGHTS_PATH.exists():
        import pytest

        pytest.skip("权重未导出，先运行 `python -m tools.export_weights --official`")

    dit = VoxCPMLocDiT.from_weights(WEIGHTS_DIR)
    assert not dit.training
    for p in dit.parameters():
        assert p.dtype == torch.float32
    v = dit(**make_inputs(batch=2))  # CFG 双分支口径冒烟
    assert v.shape == (2, 64, P)
