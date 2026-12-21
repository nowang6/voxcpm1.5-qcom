"""生成微型 FP16 GGUF（真实张量名、缩小维度），并给出逐张量手写预期，供 CLI 集成测试。

覆盖双 LM（base_lm / residual_lm 各 2 层）、FeatEncoder（2 层）、DiT 第 0/1/7 层、FSQ、
stop、词嵌入、各 *_proj、norm/bias、special_token（写成 [1,1,1,N] 以覆盖尾部单例维折叠）、
普通卷积 [3,32,64]（折叠 Q4_0）、转置卷积 [16,64,32]（折叠 Q8_0）、深度卷积 [7,1,128]、
行宽不对齐的普通/转置卷积（回退 F16）与一个 I32 元数据张量。
KV 含字符串 / uint32 / float32 / array 的架构字段，用于核对"原始字段保留"。

预期类型按 README「在役量化策略」表手写（三种模式：默认 q4_0、q8_0、--keep-f16 dit,fsq），
不由被测量化器生成；numpy 形状为 PyTorch 权重习惯 [out, in, ...]，GGUF ne 为其反转。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as QT
from gguf import GGUFWriter

TINY_SEED = 20260920
HIDDEN = 64  # 行宽须为 32 的倍数
INTER = 128
VOCAB = 96
MODES = ("q4_0", "q8_0", "keep")


@dataclass
class TinyTensor:
    name: str
    array: np.ndarray  # numpy 形状；ggml ne 为反转
    expected_q4: str  # 默认策略输出类型
    expected_shape: tuple[int, ...] | None = None  # 折叠后的 numpy 形状；None 表示不变
    expected: dict[str, str] = field(init=False)

    def __post_init__(self) -> None:
        # q8_0 基底：普通卷积由 Q4_0 升 Q8_0，其余不变
        q8 = "Q8_0" if self.expected_q4 == "Q4_0" else self.expected_q4
        # --keep-f16 dit,fsq（q4_0 基底）：只把 dit 组（层 1～7 MLP）与 fsq_layer.{in,out}_proj.weight
        # 原本的 Q8_0 恢复为 F16，其余同默认策略
        keep = "F16" if self.expected_q4 == "Q8_0" and self.name in keep_f16_names(self.name) else self.expected_q4
        self.expected = {"q4_0": self.expected_q4, "q8_0": q8, "keep": keep}

    def out_shape(self, mode: str) -> tuple[int, ...]:
        """折叠规则与基底无关：有 expected_shape 用之，否则沿用输入形状。"""
        del mode
        return self.expected_shape if self.expected_shape else tuple(self.array.shape)


def keep_f16_names(name: str) -> set[str]:
    """该名字是否落在 dit / fsq 两个分组的前缀内（层 0 不在 dit 组）。"""
    in_dit = name.startswith("dit.") and not name.startswith("dit.decoder.layers.0.")
    in_fsq = name.startswith("fsq_layer.")
    return {name} if (in_dit or in_fsq) else set()


class Rng:
    def __init__(self) -> None:
        self.rng = np.random.default_rng(TINY_SEED)

    def f16(self, *shape: int) -> np.ndarray:
        return self.rng.standard_normal(shape).astype(np.float16)


def lm_stack(prefix: str, layers: tuple[int, ...], r: Rng) -> list[TinyTensor]:
    out = []
    for layer in layers:
        p = f"{prefix}.{layer}"
        out += [
            TinyTensor(f"{p}.input_layernorm.weight", r.f16(HIDDEN), "F16"),
            TinyTensor(f"{p}.post_attention_layernorm.weight", r.f16(HIDDEN), "F16"),
            TinyTensor(f"{p}.self_attn.q_proj.bias", r.f16(HIDDEN), "F16"),
        ]
        for proj in ("q", "k", "v", "o"):
            out.append(TinyTensor(f"{p}.self_attn.{proj}_proj.weight", r.f16(HIDDEN, HIDDEN), "Q8_0"))
        for proj in ("gate", "up"):
            out.append(TinyTensor(f"{p}.mlp.{proj}_proj.weight", r.f16(INTER, HIDDEN), "Q8_0"))
        out.append(TinyTensor(f"{p}.mlp.down_proj.weight", r.f16(HIDDEN, INTER), "Q8_0"))
    return out


def build_spec() -> list[TinyTensor]:
    r = Rng()
    t: list[TinyTensor] = []
    # 词嵌入与 Base LM / Residual LM
    t += [
        TinyTensor("base_lm.embed_tokens.weight", r.f16(VOCAB, HIDDEN), "Q8_0"),
    ]
    t += lm_stack("base_lm.layers", (0, 1), r)
    t.append(TinyTensor("base_lm.norm.weight", r.f16(HIDDEN), "F16"))
    t += lm_stack("residual_lm.layers", (0, 1), r)
    t.append(TinyTensor("residual_lm.norm.weight", r.f16(HIDDEN), "F16"))
    for proj in ("lm_to_dit_proj", "res_to_dit_proj"):
        t += [
            TinyTensor(f"{proj}.weight", r.f16(HIDDEN, HIDDEN), "Q8_0"),
            TinyTensor(f"{proj}.bias", r.f16(HIDDEN), "F16"),
        ]
    # FeatEncoder + FSQ + stop
    t += lm_stack("feat_encoder.encoder.layers", (0, 1), r)
    t += [
        TinyTensor("feat_encoder.encoder.norm.weight", r.f16(HIDDEN), "F16"),
        TinyTensor("feat_encoder.in_proj.weight", r.f16(HIDDEN, HIDDEN), "Q8_0"),
        # 写成 [1,1,1,N]：ggml 重写 GGUF 时折叠尾部单例维 → 输出 [N]（L0 允许，只比字节）
        TinyTensor("feat_encoder.special_token", r.f16(1, 1, 1, HIDDEN), "F16", (HIDDEN,)),
        TinyTensor("enc_to_lm_proj.weight", r.f16(HIDDEN, HIDDEN), "Q8_0"),
        TinyTensor("enc_to_lm_proj.bias", r.f16(HIDDEN), "F16"),
        TinyTensor("fsq_layer.in_proj.weight", r.f16(HIDDEN, HIDDEN), "Q8_0"),
        TinyTensor("fsq_layer.in_proj.bias", r.f16(HIDDEN), "F16"),
        TinyTensor("fsq_layer.out_proj.weight", r.f16(HIDDEN, HIDDEN), "Q8_0"),
        TinyTensor("fsq_layer.out_proj.bias", r.f16(HIDDEN), "F16"),
        TinyTensor("stop_proj.weight", r.f16(HIDDEN, HIDDEN), "F16"),
        TinyTensor("stop_proj.bias", r.f16(HIDDEN), "F16"),
        TinyTensor("stop_head.weight", r.f16(2, HIDDEN), "F16"),
    ]
    # 蒸馏 DiT：层 0 全 F16，层 1/7 的 MLP Q8_0（--keep-f16 dit 时恢复 F16），其余 F16
    for layer in (0, 1, 7):
        p = f"dit.decoder.layers.{layer}"
        for proj in ("q", "k", "v", "o"):
            t.append(TinyTensor(f"{p}.self_attn.{proj}_proj.weight", r.f16(HIDDEN, HIDDEN), "F16"))
        mlp_type = "F16" if layer == 0 else "Q8_0"
        t.append(TinyTensor(f"{p}.mlp.gate_proj.weight", r.f16(INTER, HIDDEN), mlp_type))
        t.append(TinyTensor(f"{p}.mlp.up_proj.weight", r.f16(INTER, HIDDEN), mlp_type))
        t.append(TinyTensor(f"{p}.mlp.down_proj.weight", r.f16(HIDDEN, INTER), mlp_type))
        t += [TinyTensor(f"{p}.input_layernorm.weight", r.f16(HIDDEN), "F16"),
              TinyTensor(f"{p}.post_attention_layernorm.weight", r.f16(HIDDEN), "F16")]
    t.append(TinyTensor("dit.decoder.norm.weight", r.f16(HIDDEN), "F16"))
    for proj in ("in_proj", "cond_proj", "out_proj"):
        t += [
            TinyTensor(f"dit.{proj}.weight", r.f16(HIDDEN, HIDDEN), "F16"),
            TinyTensor(f"dit.{proj}.bias", r.f16(HIDDEN), "F16"),
        ]
    for mlp in ("time_mlp", "delta_time_mlp", "cfg_mlp"):
        for lin in ("linear_1", "linear_2"):
            t += [TinyTensor(f"dit.{mlp}.{lin}.weight", r.f16(HIDDEN, HIDDEN), "F16"),
                  TinyTensor(f"dit.{mlp}.{lin}.bias", r.f16(HIDDEN), "F16")]
    # AudioVAE：深度卷积 / 普通卷积 / 转置卷积 / 不对齐回退
    t += [
        TinyTensor("audio_vae.decoder.model.0.bias", r.f16(HIDDEN), "F16"),
        TinyTensor("audio_vae.decoder.model.0.weight", r.f16(HIDDEN, 1, 7), "F16"),  # depthwise [7,1,64]
        TinyTensor("audio_vae.decoder.model.1.bias", r.f16(HIDDEN), "F16"),
        TinyTensor("audio_vae.decoder.model.1.weight", r.f16(HIDDEN, 32, 3), "Q4_0", (HIDDEN, 96)),  # [3,32,64]→[96,64]
        TinyTensor("audio_vae.decoder.model.2.block.0.alpha", r.f16(HIDDEN, 1), "F16"),
        TinyTensor("audio_vae.decoder.model.2.block.1.bias", r.f16(32), "F16"),
        TinyTensor("audio_vae.decoder.model.2.block.1.weight", r.f16(32, HIDDEN, 16), "Q8_0", (32, 1024)),  # 转置卷积
        TinyTensor("audio_vae.decoder.model.2.block.2.block.1.bias", r.f16(128), "F16"),
        TinyTensor("audio_vae.decoder.model.2.block.2.block.1.weight", r.f16(128, 1, 7), "F16"),  # depthwise
        # k=1 普通卷积 [1,32,64] → 折叠 [32,64] Q4_0
        TinyTensor("audio_vae.decoder.model.2.block.2.block.3.weight", r.f16(HIDDEN, 32, 1), "Q4_0", (HIDDEN, 32)),
        TinyTensor("audio_vae.decoder.model.3.weight", r.f16(HIDDEN, 17, 1), "F16"),  # 折叠行宽 17 不整除 32 → F16
        TinyTensor("audio_vae.decoder.model.3.block.1.weight", r.f16(32, 17, 10), "F16"),  # 折叠 170 不整除 → 原样保留
        TinyTensor("metadata.int_tensor", np.arange(4, dtype=np.int32) + 1, "I32"),
    ]
    return t


def write_tiny_gguf(path: Path) -> list[TinyTensor]:
    """写出微型 FP16 GGUF（含可识别 KV），返回逐张量预期清单。"""
    spec = build_spec()
    names = [t.name for t in spec]
    if len(set(names)) != len(names):
        raise ValueError("微型模型张量名不唯一")
    w = GGUFWriter(path=str(path), arch="voxcpm-unified")
    w.add_name("tiny-quantize-cli-test")
    w.add_file_type(1)  # MOSTLY_F16
    w.add_uint32("voxcpm_lm_config_hidden_size", HIDDEN)
    w.add_uint32("voxcpm_lm_config_num_hidden_layers", 2)
    w.add_float32("voxcpm_dit_config_rms_norm_eps", 1.0e-5)
    w.add_string("test.origin", "make_tiny_gguf.py")
    # add_array 按首元素类型推断子类型：int → INT32，float → FLOAT32
    w.add_array("voxcpm_audio_vae_config_decoder_rates", [2, 3, 6])
    w.add_array("voxcpm_dit_config_rope_short_factor", [1.0, 1.0668443, 1.1631426])
    for t in spec:
        dtype = QT.I32 if t.array.dtype == np.int32 else QT.F16
        w.add_tensor(t.name, t.array, raw_dtype=dtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return spec


TINY_EXPECTED_TOTAL = len(build_spec())  # 模块级常量，供测试断言总数

if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "tiny-fp16.gguf")
    spec = write_tiny_gguf(out)
    print(f"wrote {out} ({len(spec)} tensors)")
