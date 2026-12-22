"""导出统一模型（AudioVAE Decoder + UnifiedCFM/DiT + Base LM + Residual LM + Feature Encoder）权重到 GGUF 格式。

只依赖本仓代码，零 voxcpm 依赖：
    1. 用 vae.AudioVAEConfig() / dit.DitConfig() / lm.LmConfig() / feat.EncConfig()
       构建模型（结构与原仓对齐）；
    2. from_weights 加载 assets/weights/official/unified.safetensors
       （由 `python -m tools.export_weights --official` 导出）；
    3. 提取权重写入单个 GGUF：
       - audio_vae.decoder.*（112 张量）：旧式 weight_norm（hook 机制）的
         weight_g/weight_v 经 torch 原生 compute_weight 合并为 weight；
         Snake alpha 形状 [1,C,1] 调整为 [C,1] 适配 GGML 广播；
       - dit.*（87 张量）：Linear/RMSNorm 参数原样导出（无 weight_norm/Snake；
         LongRoPE cos/sin 为非持久 buffer，不在 state_dict 中，端侧由 KV 的
         rope_theta + rope_short_factor 重算）；
       - base_lm.*（218 张量，含 embed_tokens [73448,1024]）+
         fsq_layer.*（4）+ stop_proj.*/stop_head.*（3）：Linear/RMSNorm 参数
         原样导出；LongRoPE cos/sin 同为非持久 buffer，端侧按 rope_theta +
         rope_short_factor/long_factor 重算；
       - residual_lm.*（73 张量，无 embed_tokens/Identity）+
         lm_to_dit_proj.*/res_to_dit_proj.*（4，mu 投影相加用，带 bias）：
         Linear/RMSNorm 参数原样导出；
       - feat_encoder.*（76，含 4D special_token [1,1,1,1024]，GGML 支持
         4D 张量，端侧按 expand+cat 语义使用）+ enc_to_lm_proj.*（2）：
          Feature Encoder，Linear 无 bias（in_proj/enc_to_lm_proj 除外）；
    4. 写入后读回逐字节自检（防静默丢张量/数据损坏）。

用法:
    source .venv/bin/activate && python -m tools.export_gguf
    python -m tools.export_gguf --output models/custom.gguf --model-name my-model --skip-info
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import torch
from dit import DitConfig, VoxCPMLocDiT
from feat import EncConfig, FeatureEncoderStep
from gguf import GGUFReader
from lm import BaseLMStep, LmConfig, ResidualLMStep
from torch.nn.utils.weight_norm import WeightNorm
from vae import AudioVAE, AudioVAEConfig

from tools.common import (
    DEFAULT_GGUF_CFG,
    DEFAULT_GGUF_OFFICIAL,
    WEIGHTS_DIR,
    WEIGHTS_DISTILL_DIR,
    OutputConflict,
    detect_use_distill,
    guard_output,
)

# GGUF 架构标识与张量名前缀（audio_vae.decoder.* / dit.* / lm 系 7 个前缀 / feat 系 2 个前缀）
GGUF_ARCH = "voxcpm-unified"
VAE_TENSOR_PREFIX = "audio_vae.decoder"
DIT_TENSOR_PREFIX = "dit"
LM_TENSOR_PREFIXES = (
    "base_lm.", "fsq_layer.", "stop_proj.", "stop_head.",
    "residual_lm.", "lm_to_dit_proj.", "res_to_dit_proj.",
)
FEAT_TENSOR_PREFIXES = ("feat_encoder.", "enc_to_lm_proj.")

# GGML ftype：GGML_FTYPE_MOSTLY_F16 = 1。本环境 gguf-py 0.19 没有 GGMLFtype
# 枚举，不能用 GGMLQuantizationType.F16 冒充（值恰好相同但语义错误）。
GGML_FTYPE_MOSTLY_F16 = 1

EXPECTED_TOTAL = 579  # 112(audio_vae.decoder，weight_norm 已合并) + 87(dit)
                      # + 302(base_lm 218 含 embed_tokens + fsq 4 + stop 3
                      #        + residual_lm 73 + dit_proj 4)
                      # + 78(feat_encoder 76 + enc_to_lm_proj 2)
                      # CFG 蒸馏版（dit 含 cfg_mlp 4 键）：579 + 4 = 583


def get_tensor_dtype(tensor: np.ndarray) -> gguf.GGMLQuantizationType:
    """强制要求张量数据类型为 float16，否则抛出异常。"""
    if tensor.dtype != np.float16:
        raise ValueError(f"Expected float16 tensor, but got {tensor.dtype}")
    return gguf.GGMLQuantizationType.F16


def get_weight_norm_hook(module: torch.nn.Module) -> WeightNorm | None:
    """取模块上注册的旧式 weight_norm hook（无则返回 None）。"""
    for hook in module._forward_pre_hooks.values():
        if isinstance(hook, WeightNorm):
            return hook
    return None


def extract_decoder_weights(vae: AudioVAE) -> dict[str, torch.Tensor]:
    """
    从 AudioVAE 实例提取 decoder 推理用权重，键名加 audio_vae.decoder. 前缀。

    本仓 vae/layers.py 用旧式 weight_norm（hook 机制）：weight_g/weight_v 是
    参数，weight 只是每次 forward 前由 hook 重算的普通属性。因此导出时跳过
    g/v，改用 hook.compute_weight（即 ATen _weight_norm，与 forward 逐位
    一致）得到合并后的 weight。
    """
    merged: dict[str, torch.Tensor] = {}
    for name, module in vae.decoder.named_modules():
        if not name:  # 跳过根模块（无直接参数）
            continue
        prefix = f"{VAE_TENSOR_PREFIX}.{name}"
        wn_hook = get_weight_norm_hook(module)
        # 常规参数（Snake1d.alpha、bias 等；weight_norm 模块跳过 g/v）
        for pname, param in module.named_parameters(recurse=False):
            if wn_hook is not None and pname in ("weight_g", "weight_v"):
                continue
            merged[f"{prefix}.{pname}"] = param.detach()
        # weight_norm 合并权重
        if wn_hook is not None:
            merged[f"{prefix}.weight"] = wn_hook.compute_weight(module).detach()
    return merged


def extract_dit_weights(dit: VoxCPMLocDiT) -> dict[str, torch.Tensor]:
    """从 VoxCPMLocDiT 提取权重，键名加 dit. 前缀（state_dict 原样；base 87 张量，
    蒸馏版含 cfg_mlp 4 键共 91）。"""
    return {f"{DIT_TENSOR_PREFIX}.{k}": v.detach() for k, v in dit.state_dict().items()}


def extract_lm_weights(step: BaseLMStep, residual_step: ResidualLMStep) -> dict[str, torch.Tensor]:
    """从 BaseLMStep + ResidualLMStep 提取权重（state_dict 原样，共 302 张量）。

    含 base_lm.*（218，含 embed_tokens [73448,1024]；LongRoPE cos/sin 非持久
    buffer 不导出）+ fsq_layer.*（4）+ stop_proj.*/stop_head.*（3，stop_actn
    无参数）+ residual_lm.*（73，无 embed_tokens/Identity）+
    lm_to_dit_proj.*/res_to_dit_proj.*（4）。
    """
    weights = {
        k: v.detach()
        for k, v in step.state_dict().items()
        if k.startswith(LM_TENSOR_PREFIXES)
    }
    weights.update(
        {
            k: v.detach()
            for k, v in residual_step.state_dict().items()
            if k.startswith(LM_TENSOR_PREFIXES)
        }
    )
    return weights


def extract_feat_weights(feat_step: "FeatureEncoderStep") -> dict[str, torch.Tensor]:
    """从 FeatureEncoderStep 提取权重（state_dict 原样，共 78 张量）。

    含 feat_encoder.*（76：special_token [1,1,1,1024] + in_proj 2 +
    8 层 encoder 72 + encoder.norm 1；LongRoPE cos/sin 非持久 buffer 不导出，
    端侧按 voxcpm_enc_config 的 rope_theta + rope_short_factor 重算）+
    enc_to_lm_proj.*（2）。
    """
    return {k: v.detach() for k, v in feat_step.state_dict().items()}


def process_audiovae_weights(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """处理 AudioVAE decoder 权重：Snake alpha 形状 [1,C,1] → [C,1]（GGML 广播）。"""
    processed = {}
    for name, tensor in weights.items():
        if name.endswith(".alpha"):
            if tensor.ndim == 3 and tensor.shape[0] == 1 and tensor.shape[2] == 1:
                # [1, C, 1] -> [C] -> [C, 1]
                tensor = tensor.squeeze()[:, np.newaxis]
            elif tensor.ndim == 2 and tensor.shape[0] == 1:
                # 已经是 [1, C] -> 转换为 [C, 1]
                tensor = tensor.T
        processed[name] = tensor
    return processed


def flatten_config(config: dict, prefix: str) -> dict[str, Any]:
    """将嵌套的配置字典展平为 GGUF 可存储的键值对（bool→int、list 保留、None 跳过）。"""
    result = {}
    for key, value in config.items():
        if value is None:
            continue
        flat_key = f"{prefix}_{key}"
        if isinstance(value, dict):
            result.update(flatten_config(value, flat_key))
        elif isinstance(value, list | tuple):
            result[flat_key] = list(value)
        elif isinstance(value, bool):
            result[flat_key] = 1 if value else 0
        elif isinstance(value, int | float | str):
            result[flat_key] = value
    return result


def build_flat_config(
    vae_cfg: AudioVAEConfig, dit_cfg: DitConfig, lm_cfg: LmConfig, enc_cfg: EncConfig
) -> dict[str, Any]:
    """四组配置展平为 GGUF 元数据键值对（附加派生 hop_length / head_dim）。"""
    flat = flatten_config(vae_cfg.model_dump(), "voxcpm_audio_vae_config")
    flat["voxcpm_audio_vae_config_hop_length"] = int(vae_cfg.hop_length)
    flat.update(flatten_config(dit_cfg.model_dump(), "voxcpm_dit_config"))
    flat["voxcpm_dit_config_head_dim"] = int(dit_cfg.head_dim)
    flat.update(flatten_config(lm_cfg.model_dump(), "voxcpm_lm_config"))
    flat["voxcpm_lm_config_head_dim"] = int(lm_cfg.head_dim)
    flat.update(flatten_config(enc_cfg.model_dump(), "voxcpm_enc_config"))
    flat["voxcpm_enc_config_head_dim"] = int(enc_cfg.head_dim)
    return flat


def write_gguf(
    output_path: str,
    weights: dict[str, np.ndarray],
    vae_cfg: AudioVAEConfig,
    dit_cfg: DitConfig,
    lm_cfg: LmConfig,
    enc_cfg: EncConfig,
    model_name: str,
):
    """将权重与四组配置写入 GGUF 文件。"""
    print(f"正在写入 GGUF 到 {output_path}...")

    gguf_writer = gguf.GGUFWriter(path=output_path, arch=GGUF_ARCH)

    gguf_writer.add_name(model_name)
    gguf_writer.add_file_type(GGML_FTYPE_MOSTLY_F16)

    for key, value in sorted(build_flat_config(vae_cfg, dit_cfg, lm_cfg, enc_cfg).items()):
        if isinstance(value, int):
            gguf_writer.add_uint32(key, value)
        elif isinstance(value, float):
            gguf_writer.add_float32(key, value)
        elif isinstance(value, str):
            gguf_writer.add_string(key, value)
        elif isinstance(value, list):
            if not value:
                continue
            if isinstance(value[0], int):
                gguf_writer.add_array(key, [int(v) for v in value])
            elif isinstance(value[0], float):
                gguf_writer.add_array(key, [float(v) for v in value])
            elif isinstance(value[0], str):
                gguf_writer.add_array(key, [str(v) for v in value])

    print("正在添加张量...")
    tensor_count = 0
    for name, tensor in weights.items():
        gguf_writer.add_tensor(name=name, tensor=tensor, raw_dtype=get_tensor_dtype(tensor))
        tensor_count += 1
        if tensor_count % 50 == 0:
            print(f"  已添加 {tensor_count}/{len(weights)} 个张量...")
    print(f"  总共 {tensor_count} 个张量")

    gguf_writer.write_header_to_file()
    gguf_writer.write_kv_data_to_file()
    gguf_writer.write_tensors_to_file()
    gguf_writer.close()

    print(f"GGUF 文件已写入 {output_path}")


def extract_gguf_info(gguf_path: str) -> dict[str, Any]:
    """从 GGUF 文件提取元数据与张量信息（numpy 类型转原生类型以便 JSON 序列化）。"""
    print(f"\n正在读取 GGUF 文件进行验证: {gguf_path}...")
    reader = GGUFReader(gguf_path)

    metadata = {}
    for key, field in reader.fields.items():
        try:
            value = field.contents()
            if isinstance(value, np.ndarray):
                value = value.tolist()
            elif isinstance(value, np.integer | np.floating):
                value = value.item()
            metadata[key] = value
        except Exception as e:  # noqa: BLE001 —— 元数据字段读取失败降级为占位串，不阻断导出
            metadata[key] = f"<error: {e}>"

    weights_info = []
    total_params = 0
    total_bytes = 0
    for tensor in reader.tensors:
        weights_info.append(
            {
                "name": tensor.name,
                "shape": tensor.shape.tolist(),
                "dtype": str(tensor.tensor_type),
                "n_elements": tensor.n_elements,
                "n_bytes": tensor.n_bytes,
            }
        )
        total_params += tensor.n_elements
        total_bytes += tensor.n_bytes

    return {
        "file_info": {
            "path": gguf_path,
            "size_mb": os.path.getsize(gguf_path) / 1024 / 1024,
            "gguf_version": metadata.get("GGUF.version"),
            "tensor_count": len(reader.tensors),
            "kv_count": len(reader.fields),
        },
        "model_info": {
            "name": metadata.get("general.name"),
            "architecture": metadata.get("general.architecture"),
            "quantization_type": str(metadata.get("general.file_type")),
            "total_parameters": total_params,
            "total_parameters_billions": round(total_params / 1e9, 3),
            "total_bytes": total_bytes,
            "total_size_mb": total_bytes / 1024 / 1024,
        },
        "metadata": metadata,
        "weights_summary": {
            "total_tensors": len(weights_info),
            "tensors": weights_info,
        },
    }


def write_gguf_info_json(gguf_path: str, output_dir: str | None = None) -> str:
    """从 GGUF 文件提取信息保存为 JSON，并打印摘要。"""
    info = extract_gguf_info(gguf_path)

    gguf_path = Path(gguf_path)
    output_dir = Path(output_dir) if output_dir else gguf_path.parent
    json_path = output_dir / f"{gguf_path.stem}_info.json"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False, default=str)
    print(f"GGUF 信息已写入 {json_path}")

    print("\n" + "=" * 60)
    print("GGUF 文件摘要")
    print("=" * 60)
    print(f"文件: {info['file_info']['path']}")
    print(f"大小: {info['file_info']['size_mb']:.2f} MB")
    print(f"GGUF 版本: {info['file_info']['gguf_version']}")
    print(f"张量数量: {info['file_info']['tensor_count']}")
    print(f"KV 对数量: {info['file_info']['kv_count']}")
    print(f"\n模型: {info['model_info']['name']}")
    print(f"架构: {info['model_info']['architecture']}")
    print(f"参数量: {info['model_info']['total_parameters_billions']}B")
    print("=" * 60)

    return str(json_path)


def build_parser() -> argparse.ArgumentParser:
    """解析命令行参数（均有默认值，零参数即可按默认路径导出）。"""
    parser = argparse.ArgumentParser(
        description=(
            "导出统一模型（AudioVAE Decoder + UnifiedCFM/DiT + Base/Residual LM + Feature Encoder）"
            "权重到 GGUF 格式"
        )
    )
    parser.add_argument(
        "--weights-dir", type=Path, default=None,
        help=f"统一权重目录（默认 {WEIGHTS_DIR}；蒸馏版为 {WEIGHTS_DISTILL_DIR}，自动探测）",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help=f"输出 GGUF 路径（官方默认 {DEFAULT_GGUF_OFFICIAL}，CFG 默认 {DEFAULT_GGUF_CFG}）",
    )
    parser.add_argument(
        "--model-name", default=None,
        help="写入 general.name 的模型名（默认按模式选择）",
    )
    parser.add_argument(
        "--skip-info", action="store_true",
        help="跳过生成 <output>_info.json 验证信息",
    )
    return parser


def export_unified(
    output_path: Path,
    model_name: str,
    skip_info: bool = False,
    weights_dir: Path = WEIGHTS_DIR,
):
    """加载统一权重并写出 GGUF。

    weights_dir 含 dit.cfg_mlp.* 键（CFG 蒸馏版）时自动切蒸馏口径：
    DiT 结构带 cfg_mlp（91 张量），元数据写 use_distill=true。
    """
    weights_dir = Path(weights_dir)
    distill = detect_use_distill(weights_dir)
    expected_total = EXPECTED_TOTAL + (4 if distill else 0)
    if not (weights_dir / "unified.safetensors").exists():
        hint = "python -m tools.export_weights" if distill else "python -m tools.export_weights --official"
        raise FileNotFoundError(f"缺少 {weights_dir / 'unified.safetensors'}，请先运行 `{hint}`")

    # 用本仓代码构建模型并加载统一权重（fp32，weight_norm 合并由 torch 完成）
    print(f"加载独立 AudioVAE + VoxCPMLocDiT + BaseLMStep + ResidualLMStep + FeatureEncoderStep（{weights_dir}"
          f"{'，CFG 蒸馏版' if distill else ''}）...")
    vae = AudioVAE.from_weights(weights_dir, device="cpu")
    dit = VoxCPMLocDiT.from_weights(
        weights_dir,
        config=DitConfig(use_distill=True) if distill else DitConfig(),
        device="cpu",
    )
    lm_step = BaseLMStep.from_weights(weights_dir, device="cpu")
    res_step = ResidualLMStep.from_weights(weights_dir, device="cpu")
    feat_step = FeatureEncoderStep.from_weights(weights_dir, device="cpu")

    print("提取 weight_norm 合并后的 decoder 权重 + dit 权重 + base_lm/residual_lm 权重 + feat_encoder 权重...")
    weights = {
        **extract_decoder_weights(vae),
        **extract_dit_weights(dit),
        **extract_lm_weights(lm_step, res_step),
        **extract_feat_weights(feat_step),
    }
    n_decoder = sum(1 for k in weights if k.startswith(f"{VAE_TENSOR_PREFIX}."))
    n_dit = sum(1 for k in weights if k.startswith(f"{DIT_TENSOR_PREFIX}."))
    n_lm = sum(1 for k in weights if k.startswith(LM_TENSOR_PREFIXES))
    n_feat = sum(1 for k in weights if k.startswith(FEAT_TENSOR_PREFIXES))
    print(
        f"  audio_vae.decoder.*: {n_decoder} 个张量；dit.*: {n_dit} 个张量；"
        f"lm 系: {n_lm} 个张量；feat 系: {n_feat} 个张量"
    )
    assert len(weights) == expected_total, f"张量总数 {len(weights)} != {expected_total}"

    # 转 fp16（检查有限性，防 NaN/Inf 进入产物）
    weights_np: dict[str, np.ndarray] = {}
    for name, tensor in weights.items():
        tensor_fp16 = tensor.float().half().numpy()
        if not np.isfinite(tensor_fp16).all():
            raise ValueError(f"{name} 在 fp16 转换后含非有限值（NaN/Inf）")
        weights_np[name] = tensor_fp16

    # 只拿 audio_vae.decoder.*
    vae_np = {k: v for k, v in weights_np.items() if k.startswith(f"{VAE_TENSOR_PREFIX}.")}
    # 其余模块原样保留
    rest_np = {k: v for k, v in weights_np.items() if not k.startswith(f"{VAE_TENSOR_PREFIX}.")}
    # weights_np 里混着 audio_vae.decoder.*、dit.*、lm.*、feat.*。
    # process_audiovae_weights 会把名以 .alpha 结尾的张量从 PyTorch 的 [1, C, 1]（或 [1, C]）改成 [C, 1]，
    # 好让 GGML 侧广播正确
    weights_np = {**process_audiovae_weights(vae_np), **rest_np}

    os.makedirs(output_path.parent, exist_ok=True)
    write_gguf(str(output_path), weights_np, vae.config, dit.config, lm_step.config, feat_step.config, model_name)

    # 写出后自检：读回校验张量数量与名称集合（防静默丢张量），
    # 并逐字节比对 fp16 数据与写入值 bit 级一致
    reader = GGUFReader(str(output_path))
    written_names = {tensor.name for tensor in reader.tensors}
    if len(reader.tensors) != len(weights_np) or written_names != set(weights_np):
        raise ValueError(
            f"GGUF 读回校验失败: 张量数 {len(reader.tensors)}（期望 {len(weights_np)}）"
            "或名称集合不一致"
        )
    written = {tensor.name: tensor for tensor in reader.tensors}
    for name, arr in weights_np.items():
        data = written[name].data
        if data.nbytes != arr.nbytes or data.tobytes() != arr.tobytes():
            raise ValueError(f"GGUF 读回校验失败: {name} 数据与写入值不一致")
    print(f"读回校验通过: {len(reader.tensors)} 个张量（fp16 数据逐字节一致）")

    file_size = output_path.stat().st_size
    print(f"\n输出文件大小: {file_size / 1024 / 1024:.2f} MB")

    if not skip_info:
        write_gguf_info_json(str(output_path))


def main():
    """主函数：加载统一权重，提取各子模块张量写入 GGUF，并生成验证信息。"""
    parser = build_parser()
    args = parser.parse_args()
    weights_dir = args.weights_dir or WEIGHTS_DIR
    distill = detect_use_distill(weights_dir)
    if distill:
        default, other = DEFAULT_GGUF_CFG, DEFAULT_GGUF_OFFICIAL
        expected = WEIGHTS_DISTILL_DIR
        name = "VoxCPM1.5-0.5B-Distill-Unified-fp16"
        if weights_dir.resolve().parent.name == "cfg-qat":
            name = f"VoxCPM1.5-0.5B-Distill-QAT-{weights_dir.resolve().name}-fp16"
    else:
        default, other = DEFAULT_GGUF_OFFICIAL, DEFAULT_GGUF_CFG
        expected = WEIGHTS_DIR
        name = "VoxCPM1.5-0.5B-Unified-fp16"
    sources = ((weights_dir / "unified.safetensors", expected / "unified.safetensors"),)
    try:
        output_path = guard_output(args.output or default, default, sources, reserved=(other,))
    except OutputConflict as exc:
        parser.error(str(exc))
    export_unified(
        output_path,
        args.model_name or name,
        skip_info=args.skip_info,
        weights_dir=weights_dir,
    )


if __name__ == "__main__":
    main()
