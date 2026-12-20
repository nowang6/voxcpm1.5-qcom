"""Base / Residual LM 单步解码（lm.BaseLMStep / lm.ResidualLMStep）结构测试。

不依赖导出权重的结构测试直接跑随机初始化模型（fp32 CPU，
每次前向 < 1s）；权重加载冒烟用 pytest.skip 守卫。
"""

import torch
from lm import BaseLMStep, LmConfig, ResidualLMStep, ScalarQuantizationLayer, StaticKVCache
from tools.common import WEIGHTS_DIR


def _make_step() -> BaseLMStep:
    step = BaseLMStep(LmConfig())
    step.eval()
    step.setup_cache(batch_size=1)
    return step


def test_lm_config_defaults():
    cfg = LmConfig()
    assert cfg.num_hidden_layers == 24
    assert cfg.hidden_size == 1024
    assert cfg.num_attention_heads == 16
    assert cfg.num_key_value_heads == 2
    assert cfg.head_dim == 64
    assert cfg.fsq_latent_dim == 256
    assert cfg.fsq_scale == 9
    assert cfg.max_length == 8192
    assert cfg.residual_num_hidden_layers == 8
    assert len(cfg.rope_short_factor) == 32
    assert len(cfg.rope_long_factor) == 32
    assert not cfg.use_mup
    assert cfg.scale_emb == 12  # use_mup=False 时不生效（prefill 实际乘 1.0）
    assert cfg.audio_start_token == 101
    assert cfg.vocab_size == 73448


def test_forward_step_shapes():
    step = _make_step()
    step.inject_mock_kv(t_past=10, seed=0)
    position_id = torch.tensor([step.base_lm.kv_cache.step()])

    out = step.forward_step(torch.randn(1, 1024), position_id)

    assert out["raw_hidden"].shape == (1, 1024)
    assert out["fsq_hidden"].shape == (1, 1024)
    assert out["stop_logits"].shape == (1, 2)
    assert step.base_lm.kv_cache.current_length == 11


def test_forward_step_t_past_zero():
    """空 cache（prefill 前首步口径）：T_past=0 只 attend 自身。"""
    step = _make_step()
    step.inject_mock_kv(t_past=0, seed=0)
    position_id = torch.tensor([step.base_lm.kv_cache.step()])

    out = step.forward_step(torch.randn(1, 1024), position_id)

    assert out["raw_hidden"].shape == (1, 1024)
    assert step.base_lm.kv_cache.current_length == 1


def test_kv_cache_step_increments():
    cache = StaticKVCache(num_layers=6, num_kv_heads=2, dim_kv_head=64, batch_size=1, max_length=16)
    assert cache.step() == 0
    assert cache.step() == 1
    assert cache.current_length == 2
    assert cache.kv_cache.shape == (2, 6, 1, 2, 16, 64)


def test_fsq_quantization_levels():
    """eval 分支走真实量化：tanh 输出 round(·×9)/9，电平 ∈ {-1, -8/9, …, 1}。"""
    torch.manual_seed(0)
    fsq = ScalarQuantizationLayer(8, 8, latent_dim=4, scale=9)
    fsq.eval()

    # 置 in_proj 为恒等（weight=I, bias=0），此时量化前 hidden = tanh(x)
    with torch.no_grad():
        fsq.in_proj.weight.copy_(torch.eye(4, 8))
        fsq.in_proj.bias.zero_()

    x = torch.randn(16, 8) * 4  # 大输入使 tanh 饱和到多档电平
    out = fsq(x)

    levels = torch.round(torch.tanh(x)[:, :4] * 9) / 9
    expected = torch.nn.functional.linear(levels, fsq.out_proj.weight, fsq.out_proj.bias)
    assert torch.equal(out, expected)

    # 电平集合验证：量化值必须是 k/9（k ∈ {-9..9}）
    unique_levels = torch.unique(levels)
    for lv in unique_levels:
        k = lv * 9
        assert torch.isclose(k, k.round(), atol=1e-6), f"非 k/9 电平: {lv}"


def test_forward_step_determinism():
    """同权重 + 同输入 + 同 mock cache 状态重跑，输出 bit 级一致。"""
    outputs = []
    for _ in range(2):
        torch.manual_seed(42)  # 固定权重初始化，两次构造 bit 级一致
        step = _make_step()
        step.inject_mock_kv(t_past=50, seed=7)
        gen = torch.Generator().manual_seed(123)
        input_embed = torch.randn(1, 1024, generator=gen)
        position_id = torch.tensor([50])
        outputs.append(step.forward_step(input_embed, position_id))

    for key in ("raw_hidden", "fsq_hidden", "stop_logits"):
        assert torch.equal(outputs[0][key], outputs[1][key]), f"{key} 不确定"


def test_from_weights_smoke():
    if not (WEIGHTS_DIR / "unified.safetensors").exists():
        import pytest

        pytest.skip("权重未导出，先运行 `python -m tools.export_weights`")

    step = BaseLMStep.from_weights(WEIGHTS_DIR)
    step.setup_cache(batch_size=1)
    step.inject_mock_kv(t_past=10, seed=0)
    position_id = torch.tensor([step.base_lm.kv_cache.step()])

    out = step.forward_step(torch.randn(1, 1024), position_id)

    assert out["raw_hidden"].shape == (1, 1024)
    assert out["fsq_hidden"].shape == (1, 1024)
    assert out["stop_logits"].shape == (1, 2)
    assert torch.isfinite(out["stop_logits"]).all()


# --------------------------------------------------------------------- 阶段④


def _make_residual_step() -> ResidualLMStep:
    step = ResidualLMStep(LmConfig())
    step.eval()
    step.setup_cache(batch_size=1)
    return step


def test_residual_step_structure():
    """residual_lm 为 8 层（lm_config 深拷贝仅改层数与 vocab_size=0），embed_tokens=Identity。"""
    step = _make_residual_step()
    assert len(step.residual_lm.layers) == 8
    assert step.residual_lm.kv_cache.kv_cache.shape == (2, 8, 1, 2, 8192, 64)
    assert isinstance(step.residual_lm.embed_tokens, torch.nn.Identity)
    # lm_to_dit_proj / res_to_dit_proj：Linear(1024→1024) 带 bias
    assert step.lm_to_dit_proj.weight.shape == (1024, 1024)
    assert step.lm_to_dit_proj.bias.shape == (1024,)
    assert step.res_to_dit_proj.weight.shape == (1024, 1024)
    assert step.res_to_dit_proj.bias.shape == (1024,)


def test_residual_forward_step_shapes():
    step = _make_residual_step()
    step.inject_mock_kv(t_past=10, seed=0)
    position_id = torch.tensor([step.residual_lm.kv_cache.step()])

    out = step.forward_step(torch.randn(1, 1024), torch.randn(1, 1024), position_id)

    assert out["residual_hidden"].shape == (1, 1024)
    assert out["mu"].shape == (1, 1024)
    assert step.residual_lm.kv_cache.current_length == 11


def test_residual_forward_step_t_past_zero():
    """空 cache（prefill 前首步口径）：T_past=0 只 attend 自身。"""
    step = _make_residual_step()
    step.inject_mock_kv(t_past=0, seed=0)
    position_id = torch.tensor([step.residual_lm.kv_cache.step()])

    out = step.forward_step(torch.randn(1, 1024), torch.randn(1, 1024), position_id)

    assert out["residual_hidden"].shape == (1, 1024)
    assert out["mu"].shape == (1, 1024)
    assert step.residual_lm.kv_cache.current_length == 1


def test_residual_forward_step_determinism():
    """同权重 + 同输入 + 同 mock cache 状态重跑，输出 bit 级一致。"""
    outputs = []
    for _ in range(2):
        torch.manual_seed(42)  # 固定权重初始化，两次构造 bit 级一致
        step = _make_residual_step()
        step.inject_mock_kv(t_past=50, seed=7)
        gen = torch.Generator().manual_seed(123)
        fsq_lm_hidden = torch.randn(1, 1024, generator=gen)
        input_embed = torch.randn(1, 1024, generator=gen)
        position_id = torch.tensor([50])
        outputs.append(step.forward_step(fsq_lm_hidden, input_embed, position_id))

    for key in ("residual_hidden", "mu"):
        assert torch.equal(outputs[0][key], outputs[1][key]), f"{key} 不确定"


def test_residual_from_weights_smoke():
    if not (WEIGHTS_DIR / "unified.safetensors").exists():
        import pytest

        pytest.skip("权重未导出，先运行 `python -m tools.export_weights`")

    step = ResidualLMStep.from_weights(WEIGHTS_DIR)
    step.setup_cache(batch_size=1)
    step.inject_mock_kv(t_past=10, seed=0)
    position_id = torch.tensor([step.residual_lm.kv_cache.step()])

    out = step.forward_step(torch.randn(1, 1024), torch.randn(1, 1024), position_id)

    assert out["residual_hidden"].shape == (1, 1024)
    assert out["mu"].shape == (1, 1024)
    assert torch.isfinite(out["mu"]).all()
