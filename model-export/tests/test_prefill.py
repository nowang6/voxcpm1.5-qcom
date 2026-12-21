"""Prompt Prefill（lm.PromptPrefill / build_prefill_inputs）结构测试。

结构测试用小配置（2+1 层、vocab=101、max_length=64）跑随机初始化模型，
避免 287 MiB 的真实 embed_tokens 拖慢测试；真实权重加载用 pytest.skip 守卫。
"""

import pytest
import torch
from dit import DitConfig
from feat import FeatureEncoderStep
from lm import BaseLMStep, LmConfig, PromptPrefill, ResidualLMStep, build_prefill_inputs
from tools.common import WEIGHTS_DIR

VOCAB = 101
MAX_LEN = 64
P = DitConfig().patch_size  # patch_size（1.5：4 帧）


def _make_config() -> LmConfig:
    return LmConfig(
        num_hidden_layers=2,
        residual_num_hidden_layers=1,
        vocab_size=VOCAB,
        max_length=MAX_LEN,
    )


def _make_prefill() -> PromptPrefill:
    torch.manual_seed(0)  # 固定初始化，确定性用例依赖
    config = _make_config()
    model = PromptPrefill(
        base=BaseLMStep(config),
        residual=ResidualLMStep(config),
        feat=FeatureEncoderStep(),
        config=config,
    )
    model.eval()
    model.setup_caches(batch_size=1)
    return model


def _mock_inputs(n_text: int, n_audio: int, seed: int = 0) -> dict:
    """小配置 mock：audio_start 用 VOCAB-1（真实 101 会超出 vocab=101 的 embed 范围）。"""
    gen = torch.Generator().manual_seed(seed)
    text_ids = torch.randint(0, VOCAB, (n_text,), generator=gen)
    if n_audio > 0:
        feat_all = torch.randn(1, n_text + 1 + n_audio, P, 64, generator=gen)
        feat_all[:, : n_text + 1] = 0
        prompt_feat = feat_all[0, n_text + 1 :]
    else:
        prompt_feat = torch.zeros(0, P, 64)
    return build_prefill_inputs(text_ids.tolist(), prompt_feat, audio_start_token=VOCAB - 1)


def test_build_prefill_inputs_layout():
    """拼接口径：text_token=ids+[audio_start]+zeros；feat 文本位全零；mask 互斥。"""
    n_text, n_audio = 5, 3
    inputs = _mock_inputs(n_text, n_audio, seed=3)

    assert inputs["t_prefill"] == n_text + 1 + n_audio
    assert inputs["text_length"] == n_text + 1  # 含 audio_start 位
    assert inputs["audio_length"] == n_audio
    assert inputs["text_token"].shape == (1, n_text + 1 + n_audio)
    assert int(inputs["text_token"][0, n_text]) == VOCAB - 1  # audio_start
    assert torch.equal(inputs["text_token"][0, n_text + 1 :], torch.zeros(n_audio, dtype=torch.long))
    assert torch.equal(inputs["feat"][0, : n_text + 1], torch.zeros(n_text + 1, P, 64))
    assert torch.equal(
        inputs["text_mask"] + inputs["feat_mask"], torch.ones(1, n_text + 1 + n_audio, dtype=torch.int32)
    )
    assert torch.equal(inputs["text_mask"][0, : n_text + 1], torch.ones(n_text + 1, dtype=torch.int32))
    assert torch.equal(inputs["feat_mask"][0, n_text + 1 :], torch.ones(n_audio, dtype=torch.int32))


def test_build_prefill_inputs_no_prompt():
    """T_a=0（无参考音频）：feat 全零、feat_mask 全零、t_prefill=L+1。"""
    inputs = _mock_inputs(4, 0, seed=4)
    assert inputs["t_prefill"] == 5
    assert inputs["feat"].shape == (1, 5, P, 64)
    assert int(inputs["feat_mask"].sum()) == 0


def test_prefill_forward_shapes_and_kv():
    """全序列前向：输出形状、KV 灌装长度、context_patches 有/无 prompt 两口径。"""
    prefill = _make_prefill()
    for n_audio, has_ctx in ((3, True), (0, False)):
        inputs = _mock_inputs(6, n_audio, seed=5 + n_audio)
        r = prefill.forward(**{k: inputs[k] for k in ("text_token", "text_mask", "feat", "feat_mask")})

        t = inputs["t_prefill"]
        assert r.t_prefill == t
        assert r.text_length == inputs["text_length"]
        assert r.audio_length == inputs["audio_length"]
        assert r.scale_emb == 1.0  # use_mup=False
        for name in ("feat_embed", "combined_embed", "enc_outputs_raw", "enc_outputs",
                     "residual_inputs", "residual_outputs"):
            assert getattr(r, name).shape == (1, t, 1024), name
        assert r.lm_hidden.shape == (1, 1024)
        assert r.residual_hidden.shape == (1, 1024)
        assert r.prefix_feat_cond.shape == (1, P, 64)
        # 末位为音频位（T_a>0）时 lm_hidden 应为 fsq 值，与 enc_outputs 末位一致
        assert torch.equal(r.lm_hidden, r.enc_outputs[:, -1, :])
        # 双 KV cache 已灌装到 T
        assert prefill.t_prefill == t
        assert prefill.base.base_lm.kv_cache.current_length == t
        assert prefill.residual.residual_lm.kv_cache.current_length == t
        assert torch.count_nonzero(prefill.base.base_lm.kv_cache.kv_cache[0, 0, :, :, :t, :]) > 0
        # context_patches：有 prompt 时取尾 min(2, T_a) 个 patch；无 prompt 时 None
        if has_ctx:
            assert r.context_patches is not None
            assert r.context_patches.shape == (1, min(2, n_audio), P, 64)
            assert torch.equal(r.context_patches[0, -1], inputs["feat"][0, -1])
        else:
            assert r.context_patches is None


def test_prefill_determinism():
    """同权重 + 同输入重跑 bit 级一致（含 KV 灌装）。"""
    outputs = []
    for _ in range(2):
        prefill = _make_prefill()
        inputs = _mock_inputs(6, 3, seed=7)
        outputs.append(prefill.forward(**{k: inputs[k] for k in ("text_token", "text_mask", "feat", "feat_mask")}))

    for name in ("feat_embed", "enc_outputs_raw", "enc_outputs", "lm_hidden",
                 "residual_outputs", "residual_hidden"):
        assert torch.equal(getattr(outputs[0], name), getattr(outputs[1], name)), name


def test_prefill_seam_to_forward_step():
    """prefill→单步缝合：step() 返回 T，单步前向正常续写两套 cache。"""
    prefill = _make_prefill()
    inputs = _mock_inputs(6, 3, seed=8)
    prefill.forward(**{k: inputs[k] for k in ("text_token", "text_mask", "feat", "feat_mask")})
    t = inputs["t_prefill"]

    pos_b = prefill.base.base_lm.kv_cache.step()
    pos_r = prefill.residual.residual_lm.kv_cache.step()
    assert pos_b == pos_r == t

    curr_embed = torch.randn(1, 1024)
    out3 = prefill.base.forward_step(curr_embed, torch.tensor([pos_b]))
    out4 = prefill.residual.forward_step(out3["fsq_hidden"], curr_embed, torch.tensor([pos_r]))
    assert out3["raw_hidden"].shape == (1, 1024)
    assert out4["residual_hidden"].shape == (1, 1024)
    assert prefill.base.base_lm.kv_cache.current_length == t + 1
    assert prefill.residual.residual_lm.kv_cache.current_length == t + 1


def test_prefill_exceeds_capacity():
    """prefill 序列长超过 max_length 时断言报错。"""
    prefill = _make_prefill()
    inputs = build_prefill_inputs([1] * MAX_LEN, torch.zeros(1, P, 64))  # T = MAX_LEN + 1
    with pytest.raises(AssertionError):
        prefill.forward(**{k: inputs[k] for k in ("text_token", "text_mask", "feat", "feat_mask")})


def test_prefill_from_weights_smoke():
    if not (WEIGHTS_DIR / "unified.safetensors").exists():
        pytest.skip("权重未导出，先运行 `python -m tools.export_weights --official`")

    prefill = PromptPrefill.from_weights(WEIGHTS_DIR)
    prefill.setup_caches(batch_size=1)
    assert prefill.base.base_lm.embed_tokens.weight.shape == (73448, 1024)
    assert isinstance(prefill.residual.residual_lm.embed_tokens, torch.nn.Identity)

    inputs = _mock_inputs(6, 3, seed=9)
    r = prefill.forward(**{k: inputs[k] for k in ("text_token", "text_mask", "feat", "feat_mask")})
    assert torch.isfinite(r.lm_hidden).all()
    assert torch.isfinite(r.residual_hidden).all()


# ------------------------------- 整段 prefill vs 前缀 prefill + 单步续写（TESTING_GUIDE §6）

PREFILL_KEYS = ("text_token", "text_mask", "feat", "feat_mask")


def test_prefill_full_sequence_equals_prefix_plus_step():
    """路径 A：含末尾音频 patch 的完整序列 prefill；
    路径 B：去掉该 patch 的前缀 prefill，再用同一 patch 的编码续写两套 LM。末位 hidden、FSQ、mu 与位置须一致。"""
    prefill = _make_prefill()
    full, prefix = _mock_inputs(6, 3, seed=11), _mock_inputs(6, 2, seed=11)
    assert full["t_prefill"] == 10 and prefix["t_prefill"] == 9
    for key in PREFILL_KEYS:  # 同种子顺序填充：前缀输入与完整输入的前 9 位逐位相同
        assert torch.equal(prefix[key], full[key][:, :9]), key

    r_full = prefill.forward(**{k: full[k] for k in PREFILL_KEYS})
    r_prefix = prefill.forward(**{k: prefix[k] for k in PREFILL_KEYS})  # 同一模型，forward 重灌两套 KV
    for name in ("combined_embed", "enc_outputs_raw", "enc_outputs", "residual_outputs"):
        # 序列长度变化会改变 GEMM 分块，允许 FP32 舍入误差。
        torch.testing.assert_close(getattr(r_full, name)[:, :9], getattr(r_prefix, name), rtol=1e-5, atol=1e-6)
    assert r_prefix.audio_length == 2 and int(prefix["feat_mask"].sum()) == 2, "前缀仍有音频"
    assert int(prefix["feat_mask"][0, -1]) == 1, "前缀末位仍为音频位"
    assert torch.equal(r_prefix.lm_hidden, r_prefix.enc_outputs[:, -1])
    assert torch.equal(prefix["feat_mask"] + prefix["text_mask"], torch.ones(1, 9, dtype=torch.int32))

    pos_base = prefill.base.base_lm.kv_cache.step()
    pos_res = prefill.residual.residual_lm.kv_cache.step()
    assert pos_base == pos_res == r_prefix.t_prefill == 9
    curr_embed = r_full.feat_embed[:, -1]  # 第 9 位音频 patch 的编码，与整段 prefill 所用完全相同
    out_base = prefill.base.forward_step(curr_embed, torch.tensor([pos_base]))
    out_res = prefill.residual.forward_step(out_base["fsq_hidden"], curr_embed, torch.tensor([pos_res]))

    torch.testing.assert_close(out_base["raw_hidden"], r_full.enc_outputs_raw[:, -1], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out_base["fsq_hidden"], r_full.lm_hidden, rtol=0, atol=1e-6)
    torch.testing.assert_close(out_res["residual_hidden"], r_full.residual_hidden, rtol=0, atol=1e-6)
    lm_proj, res_proj = prefill.residual.lm_to_dit_proj, prefill.residual.res_to_dit_proj
    mu_full = lm_proj(r_full.lm_hidden) + res_proj(r_full.residual_hidden)
    torch.testing.assert_close(out_res["mu"], mu_full, rtol=0, atol=1e-6)
    assert prefill.base.base_lm.kv_cache.current_length == r_full.t_prefill == 10
    assert prefill.residual.residual_lm.kv_cache.current_length == 10
    # 掩码与音频位置一致：A 的音频位 [7,10)，B 的音频位 [7,9)，续写的恰是第 9 位
    assert full["feat_mask"][0].tolist() == [0] * 7 + [1] * 3
    assert prefix["feat_mask"][0].tolist() == [0] * 7 + [1, 1]
    # AR 循环实际用 T=1 的 forward_step 取 embedding：与整段 T=10 批编码只差 GEMM 分块末位
    #（口径同 test_feat_encoder.py::test_special_token_shared_across_patches）
    step_embed = prefill.feat.forward_step(full["feat"][:, -1])
    torch.testing.assert_close(step_embed, curr_embed, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("shape", [(44, 2, 64), (1, 4, 64), (0, 4, 64), (4, 64), (22, 4, 63)])
def test_streaming_rejects_incompatible_prompt(shape):
    from tools.common import validate_prompt

    with pytest.raises(ValueError, match="prompt_feat"):
        validate_prompt(torch.zeros(shape))


def test_streaming_prompt_validation():
    from tools.common import validate_prompt

    manifest = {"patch_size": P, "patch_len_samples": 7056, "sample_rate": 44100}
    feat = torch.zeros(2, P, 64)
    validate_prompt(feat, manifest)
    for key in manifest:
        with pytest.raises(ValueError, match="manifest"):
            validate_prompt(feat, {**manifest, key: 2})
    feat[0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="非有限值"):
        validate_prompt(feat)
