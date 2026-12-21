"""Feature Encoder（feat.FeatureEncoderStep / feat.VoxCPMLocEnc）结构测试。

不依赖导出权重的结构测试直接跑随机初始化模型（fp32 CPU，
每次前向 < 1s）；权重加载冒烟用 pytest.skip 守卫。
"""

import torch
from dit import DitConfig
from feat import EncConfig, FeatureEncoderStep, VoxCPMLocEnc
from tools.common import WEIGHTS_DIR

P = DitConfig().patch_size  # patch_size（1.5：4 帧）


def _make_step() -> FeatureEncoderStep:
    torch.manual_seed(0)
    step = FeatureEncoderStep(EncConfig())
    step.eval()
    return step


def test_enc_config_defaults():
    cfg = EncConfig()
    assert cfg.num_hidden_layers == 8
    assert cfg.hidden_size == 1024
    assert cfg.intermediate_size == 4096
    assert cfg.num_attention_heads == 16
    assert cfg.num_key_value_heads == 2
    assert cfg.head_dim == 64
    assert cfg.in_dim == 64
    assert len(cfg.rope_short_factor) == 32


def test_feat_encoder_structure():
    """feat_encoder = in_proj + special_token + 8 层非因果 MiniCPMModel（无 KV cache）。"""
    enc = VoxCPMLocEnc(EncConfig())
    assert len(enc.encoder.layers) == 8
    assert enc.special_token.shape == (1, 1, 1, 1024)
    assert enc.in_proj.weight.shape == (1024, 64)
    assert enc.in_proj.bias.shape == (1024,)
    assert not any(n.startswith("embed_tokens") for n, _ in enc.named_modules())
    # 除 in_proj 外各 Linear 无 bias（与 dit 口径一致）
    attn = enc.encoder.layers[0].self_attn
    assert attn.q_proj.bias is None
    assert attn.k_proj.weight.shape == (128, 1024)
    assert enc.encoder.layers[0].mlp.gate_proj.weight.shape == (4096, 1024)


def test_forward_shapes_single_step():
    """AR 单步口径：[B,1,P,64] → [B,1,1024]。"""
    enc = _make_step().feat_encoder
    out = enc(torch.randn(1, 1, P, 64))
    assert out.shape == (1, 1, 1024)
    assert torch.isfinite(out).all()


def test_forward_shapes_prompt_mode():
    """Prompt 预填口径：[B,T,P,64] → [B,T,1024]（T 个 patch 各自编码）。"""
    enc = _make_step().feat_encoder
    out = enc(torch.randn(1, 7, P, 64))
    assert out.shape == (1, 7, 1024)
    assert torch.isfinite(out).all()


def test_special_token_shared_across_patches():
    """special_token 沿 T 维 expand 共享：手工展开两个 patch 独立编码，
    与 [1,2,P,64] 一次前向的结果一致（batch 维不同的 GEMM 分块可能带来
    末位浮点差，用 tight allclose 而非 torch.equal）。"""
    enc = _make_step().feat_encoder
    x = torch.randn(1, 2, P, 64)
    out_both = enc(x)
    out_p0 = enc(x[:, :1])
    out_p1 = enc(x[:, 1:])
    torch.testing.assert_close(out_both[:, 0:1], out_p0, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out_both[:, 1:2], out_p1, rtol=1e-5, atol=1e-6)


def test_forward_step_shapes():
    """FeatureEncoderStep.forward_step：[B,P,64] → curr_embed [B,1024]。"""
    step = _make_step()
    curr_embed = step.forward_step(torch.randn(1, P, 64))
    assert curr_embed.shape == (1, 1024)
    assert torch.isfinite(curr_embed).all()


def test_forward_step_matches_full_forward():
    """forward_step 与「unsqueeze(1) 全量前向 + enc_to_lm_proj + [:,0,:]」口径一致。"""
    step = _make_step()
    pred_feat = torch.randn(1, P, 64)
    via_step = step.forward_step(pred_feat)
    via_full = step.enc_to_lm_proj(step.feat_encoder(pred_feat.unsqueeze(1)))[:, 0, :]
    assert torch.equal(via_step, via_full)


def test_forward_determinism():
    """同权重 + 同输入重跑，输出 bit 级一致。"""
    outputs = []
    for _ in range(2):
        torch.manual_seed(42)  # 固定权重初始化，两次构造 bit 级一致
        step = FeatureEncoderStep(EncConfig())
        step.eval()
        gen = torch.Generator().manual_seed(123)
        outputs.append(step.forward_step(torch.randn(1, P, 64, generator=gen)))
    assert torch.equal(outputs[0], outputs[1])


def test_from_weights_smoke():
    if not (WEIGHTS_DIR / "unified.safetensors").exists():
        import pytest

        pytest.skip("权重未导出，先运行 `python -m tools.export_weights --official`")

    step = FeatureEncoderStep.from_weights(WEIGHTS_DIR)
    curr_embed = step.forward_step(torch.randn(1, P, 64))
    assert curr_embed.shape == (1, 1024)
    assert torch.isfinite(curr_embed).all()
