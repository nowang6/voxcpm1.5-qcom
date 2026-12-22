"""构建 VoxCPMLocDiT、加载 91 张量检查点、枚举二维矩阵与冻结参数哈希。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .env import (
    DEFAULT_CKPT,
    DEFAULT_CKPT_SHA256,
    DISTILL_DIT_TOTAL,
    PRETRAINED_DIR,
    locdit_module,
    minicpm4_config_cls,
    rope_scaling_config_cls,
    sha256_file,
)


def make_decoder_config(
    *,
    hidden: int,
    ffn: int,
    layers: int,
    heads: int,
    kv_heads: int,
    max_pos: int = 32768,
    rope_theta: float = 10000.0,
    rms_norm_eps: float = 1e-6,
    scale_depth: float = 1.4,
) -> Any:  # MiniCPM4Config：合成包类，仅运行时存在，无法静态注解
    """按 VoxCPM1.5 的 lm_config 形状构造 DiT decoder 配置（vocab_size=0，不用 muP）。

    真实模型为 hidden 1024 / ffn 4096 / 8 层 / 16 头 / 2 KV 头；测试用 tiny 配置只需保证所有
    二维矩阵的内积维是 32 的倍数（Q8_0/Q4_0 分块条件）。
    """
    config_cls = minicpm4_config_cls()
    rope_cls = rope_scaling_config_cls()
    head_dim = hidden // heads
    return config_cls(
        bos_token_id=0,
        eos_token_id=0,
        hidden_size=hidden,
        intermediate_size=ffn,
        max_position_embeddings=max_pos,
        num_attention_heads=heads,
        num_hidden_layers=layers,
        num_key_value_heads=kv_heads,
        rms_norm_eps=rms_norm_eps,
        rope_scaling=rope_cls(
            type="longrope",
            long_factor=[1.0] * (head_dim // 2),
            short_factor=[1.0] * (head_dim // 2),
            original_max_position_embeddings=max_pos,
        ),
        vocab_size=0,
        use_mup=False,
        scale_emb=1.0,
        dim_model_base=hidden,
        scale_depth=scale_depth,
        rope_theta=rope_theta,
        # kv_channels 字段声明为 int、默认 None；pydantic 只在省略时接受 None，故不显式传。
    )


def _read_config(pretrained_dir: Path) -> dict:
    return json.loads((pretrained_dir / "config.json").read_text(encoding="utf-8"))


def feat_dim(pretrained_dir: Path = PRETRAINED_DIR) -> int:
    return int(_read_config(pretrained_dir)["feat_dim"])


def decoder_config(pretrained_dir: Path = PRETRAINED_DIR) -> Any:  # MiniCPM4Config，见 make_decoder_config
    """复制 cfg-distill/scripts/train_voxcpm_distill.py:200-221 的配置构造。"""
    cfg = _read_config(pretrained_dir)
    dit_cfg = cfg["dit_config"]
    config_cls = minicpm4_config_cls()
    config = config_cls(**cfg["lm_config"])
    config.hidden_size = dit_cfg["hidden_dim"]
    config.intermediate_size = dit_cfg["ffn_dim"]
    config.num_attention_heads = dit_cfg["num_heads"]
    config.num_hidden_layers = dit_cfg["num_layers"]
    config.kv_channels = dit_cfg.get("kv_channels")
    config.vocab_size = 0
    return config


def build_locdit(pretrained_dir: Path = PRETRAINED_DIR) -> nn.Module:
    """真实形状的 VoxCPMLocDiT（CPU FP32，权重为随机初始化，需再 load_checkpoint）。"""
    estimator = locdit_module().VoxCPMLocDiT(decoder_config(pretrained_dir), in_channels=feat_dim(pretrained_dir))
    return estimator.to(torch.float32)


def build_tiny_locdit(
    *, hidden: int = 64, ffn: int = 128, layers: int = 2, heads: int = 4, kv_heads: int = 2
) -> nn.Module:
    """测试用小模型：in_channels=64 使 in/cond/out 投影为 [64,64]，k/v 投影 [32,64]，均满足 %32。"""
    config = make_decoder_config(hidden=hidden, ffn=ffn, layers=layers, heads=heads, kv_heads=kv_heads, max_pos=64)
    estimator = locdit_module().VoxCPMLocDiT(config, in_channels=64)
    return estimator.to(torch.float32)


def load_checkpoint(
    estimator: nn.Module, path: Path = DEFAULT_CKPT, *, enforce_default_sha: bool = True
) -> dict[str, torch.Tensor]:
    """严格加载 91 键检查点（BF16 → FP32）。默认路径强制核对 SHA256；实验权重另做结构校验。"""
    from safetensors.torch import load_file

    path = Path(path)
    if enforce_default_sha and path.resolve() == DEFAULT_CKPT.resolve():
        digest = sha256_file(path)
        if digest != DEFAULT_CKPT_SHA256:
            raise ValueError(f"{path} SHA256 不匹配：{digest}，预期 {DEFAULT_CKPT_SHA256}")
    raw = load_file(str(path), device="cpu")
    sd = {k: v.to(torch.float32) for k, v in raw.items()}
    estimator.load_state_dict(sd, strict=True)
    return sd


def n_layers(estimator: nn.Module) -> int:
    return int(estimator.config.num_hidden_layers)


def iter_2d_weights(estimator: nn.Module) -> dict[str, nn.Linear]:
    """{state_dict 键（去掉 .weight）: nn.Linear}，按 named_modules 顺序。

    本模型 vocab_size=0，所有二维权重都是 nn.Linear；真实 8 层模型共 65 个。
    """
    out: dict[str, nn.Linear] = {}
    for name, module in estimator.named_modules():
        if isinstance(module, nn.Linear):
            out[name] = module
    return out


def frozen_bytes_hash(estimator: nn.Module, names) -> str:
    """对指定参数的字节做 SHA256（名字排序后逐一喂入），用于断言冻结参数在训练中不变。"""
    sd = estimator.state_dict()
    h = hashlib.sha256()
    for name in sorted(names):
        t = sd[name].detach().cpu().contiguous()
        if t.dtype != torch.float32:
            raise TypeError(f"{name} 非FP32：{t.dtype}")
        h.update(name.encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def build_teacher_and_student(
    pretrained_dir: Path = PRETRAINED_DIR, ckpt: Path = DEFAULT_CKPT
) -> tuple[nn.Module, nn.Module]:
    """两份独立实例（不 deepcopy），同一检查点。教师由调用方冻结。"""
    teacher = build_locdit(pretrained_dir)
    load_checkpoint(teacher, ckpt)
    student = build_locdit(pretrained_dir)
    load_checkpoint(student, ckpt)
    return teacher, student


__all__ = [
    "DISTILL_DIT_TOTAL",
    "build_locdit",
    "build_teacher_and_student",
    "build_tiny_locdit",
    "decoder_config",
    "feat_dim",
    "frozen_bytes_hash",
    "iter_2d_weights",
    "load_checkpoint",
    "make_decoder_config",
    "n_layers",
]
