"""统一权重文件（unified.safetensors）结构测试。"""

from safetensors import safe_open
from tools.common import UNIFIED_WEIGHTS_PATH

EXPECTED_DECODER = 150  # weight_norm 的 weight_g/weight_v 成对保留（38 对）
EXPECTED_DIT = 87
# base_lm 218（含 embed_tokens [73448,1024]）+ fsq_layer 4 + stop 3
# + residual_lm 73（无 embed_tokens）+ lm_to_dit_proj 2 + res_to_dit_proj 2
EXPECTED_LM = 302
# feat_encoder 76（special_token + in_proj 2 + 8 层 encoder 72 + encoder.norm）
# + enc_to_lm_proj 2
EXPECTED_ENC = 78
LM_PREFIXES = (
    "base_lm.", "fsq_layer.", "stop_proj.", "stop_head.",
    "residual_lm.", "lm_to_dit_proj.", "res_to_dit_proj.",
)
FEAT_PREFIXES = ("feat_encoder.", "enc_to_lm_proj.")


def test_unified_contains_all_prefixes():
    """统一权重 = audio_vae.decoder.*（150）+ dit.*（87）+ lm 系（302）+ feat 系（78），无其他键。"""
    if not UNIFIED_WEIGHTS_PATH.exists():
        import pytest

        pytest.skip("权重未导出，先运行 `python -m tools.export_weights --official`")

    with safe_open(str(UNIFIED_WEIGHTS_PATH), framework="pt", device="cpu") as f:
        keys = list(f.keys())

    decoder = [k for k in keys if k.startswith("audio_vae.decoder.")]
    dit = [k for k in keys if k.startswith("dit.")]
    lm = [k for k in keys if k.startswith(LM_PREFIXES)]
    enc = [k for k in keys if k.startswith(FEAT_PREFIXES)]
    other = [
        k
        for k in keys
        if not (
            k.startswith("audio_vae.decoder.")
            or k.startswith("dit.")
            or k.startswith(LM_PREFIXES)
            or k.startswith(FEAT_PREFIXES)
        )
    ]

    assert len(decoder) == EXPECTED_DECODER
    assert len(dit) == EXPECTED_DIT
    assert len(lm) == EXPECTED_LM
    assert len(enc) == EXPECTED_ENC
    assert other == [], f"统一权重混入未知键: {other[:3]}"
    assert len(keys) == EXPECTED_DECODER + EXPECTED_DIT + EXPECTED_LM + EXPECTED_ENC


def test_unified_includes_embed_tokens():
    """纳入 base_lm.embed_tokens（[73448,1024]，Prefill 文本嵌入）；
    residual_lm 的 embed_tokens 仍为 Identity（checkpoint 中本无该键）。"""
    if not UNIFIED_WEIGHTS_PATH.exists():
        import pytest

        pytest.skip("权重未导出，先运行 `python -m tools.export_weights --official`")

    with safe_open(str(UNIFIED_WEIGHTS_PATH), framework="pt", device="cpu") as f:
        assert set(f.keys()) >= {"base_lm.embed_tokens.weight"}
        assert tuple(f.get_slice("base_lm.embed_tokens.weight").get_shape()) == (73448, 1024)
        keys = list(f.keys())

    assert not any(k.startswith("residual_lm.embed_tokens.") for k in keys)
