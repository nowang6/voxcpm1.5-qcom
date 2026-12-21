"""Base / Residual LM 单步解码（lm.BaseLMStep / lm.ResidualLMStep）结构测试。

不依赖导出权重的结构测试直接跑随机初始化模型（fp32 CPU，
每次前向 < 1s）；权重加载冒烟用 pytest.skip 守卫。
"""

import pytest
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

        pytest.skip("权重未导出，先运行 `python -m tools.export_weights --official`")

    step = BaseLMStep.from_weights(WEIGHTS_DIR)
    step.setup_cache(batch_size=1)
    step.inject_mock_kv(t_past=10, seed=0)
    position_id = torch.tensor([step.base_lm.kv_cache.step()])

    out = step.forward_step(torch.randn(1, 1024), position_id)

    assert out["raw_hidden"].shape == (1, 1024)
    assert out["fsq_hidden"].shape == (1, 1024)
    assert out["stop_logits"].shape == (1, 2)
    assert torch.isfinite(out["stop_logits"]).all()


# --------------------------------------------------------------------- ResidualLM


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

        pytest.skip("权重未导出，先运行 `python -m tools.export_weights --official`")

    step = ResidualLMStep.from_weights(WEIGHTS_DIR)
    step.setup_cache(batch_size=1)
    step.inject_mock_kv(t_past=10, seed=0)
    position_id = torch.tensor([step.residual_lm.kv_cache.step()])

    out = step.forward_step(torch.randn(1, 1024), torch.randn(1, 1024), position_id)

    assert out["residual_hidden"].shape == (1, 1024)
    assert out["mu"].shape == (1, 1024)
    assert torch.isfinite(out["mu"]).all()


# --------------------------------------------------- 整段因果前向 vs 逐步解码（TESTING_GUIDE §6）


def _small_lm_config() -> LmConfig:
    """小配置：2 层、hidden 64、head_dim 16，RoPE factor 长度取 head_dim/2。"""
    return LmConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, rope_short_factor=[1.0] * 8, rope_long_factor=[1.0] * 8,
        max_length=8, residual_num_hidden_layers=2, vocab_size=101,
    )


def _make_small_step(kind: str):
    torch.manual_seed(0)
    step = (BaseLMStep if kind == "base" else ResidualLMStep)(_small_lm_config()).eval()
    lm = step.base_lm if kind == "base" else step.residual_lm
    return step, lm


_HIDDEN_KEY = {"base": "raw_hidden", "residual": "residual_hidden"}


def _step_hidden(step, kind: str, embed: torch.Tensor) -> torch.Tensor:
    """按 AR 循环口径调用包装层的 forward_step，返回末层 norm 后的 hidden。"""
    position_id = torch.tensor([step.base_lm.kv_cache.step() if kind == "base" else step.residual_lm.kv_cache.step()])
    if kind == "base":
        out = step.forward_step(embed, position_id)
    else:
        out = step.forward_step(torch.zeros_like(embed), embed, position_id)
    return out[_HIDDEN_KEY[kind]]


@pytest.mark.parametrize("kind", ["base", "residual"])
def test_full_causal_forward_matches_stepwise_decoding(kind):
    """同权重、同输入：整段因果前向与逐步解码均在末层 norm 之后比较，逐步写入的有效 KV 前缀与整段 KV 一致。"""
    step, lm = _make_small_step(kind)
    hidden_size = lm.config.hidden_size
    T = 5
    gen = torch.Generator().manual_seed(1)
    embeds = torch.randn(1, T, hidden_size, generator=gen)

    hidden_full, kv_list = lm(embeds, is_causal=True)  # 路径 A：整段前向，不经 KV cache

    step.setup_cache(batch_size=1)  # 路径 B：独立初始化的 KV，逐步解码
    assert lm.kv_cache.current_length == 0 and torch.count_nonzero(lm.kv_cache.kv_cache) == 0
    hidden_step = torch.stack([_step_hidden(step, kind, embeds[:, i]) for i in range(T)], dim=1)
    assert hidden_full.shape == hidden_step.shape == (1, T, hidden_size)
    torch.testing.assert_close(hidden_step, hidden_full, rtol=0, atol=1e-6)

    cache = lm.kv_cache
    assert cache.current_length == T
    for layer, (k, v) in enumerate(kv_list):
        torch.testing.assert_close(cache.kv_cache[0, layer, :, :, :T, :], k, rtol=0, atol=1e-6)
        torch.testing.assert_close(cache.kv_cache[1, layer, :, :, :T, :], v, rtol=0, atol=1e-6)
    assert torch.count_nonzero(cache.kv_cache[:, :, :, :, T:, :]) == 0, "有效前缀之外保持清零"

    stepwise = cache.kv_cache.clone()  # fill_caches 灌装整段 KV 与逐步写入一致
    cache.fill_caches(kv_list)
    torch.testing.assert_close(cache.kv_cache[:, :, :, :, :T, :], stepwise[:, :, :, :, :T, :], rtol=0, atol=1e-6)
    assert cache.current_length == T and torch.count_nonzero(cache.kv_cache[:, :, :, :, T:, :]) == 0


@pytest.mark.parametrize("kind", ["base", "residual"])
def test_kv_capacity_exact_fill_and_overflow(kind):
    """恰好写满（T == max_length）可用；超容量时整段前向断言失败、逐步 step() 抛 ValueError。"""
    step, lm = _make_small_step(kind)
    max_length = lm.config.max_length
    gen = torch.Generator().manual_seed(2)
    embeds = torch.randn(1, max_length + 1, lm.config.hidden_size, generator=gen)

    hidden, _ = lm(embeds[:, :max_length], is_causal=True)
    assert hidden.shape == (1, max_length, lm.config.hidden_size)
    with pytest.raises(AssertionError, match="超过 KV cache 容量"):
        lm(embeds, is_causal=True)

    step.setup_cache(batch_size=1)
    for i in range(max_length):
        assert torch.isfinite(_step_hidden(step, kind, embeds[:, i])).all()
    assert lm.kv_cache.current_length == max_length
    with pytest.raises(ValueError, match="KV cache is full"):
        lm.kv_cache.step()
