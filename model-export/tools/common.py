from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import torch
from weights import detect_use_distill as detect_use_distill

if TYPE_CHECKING:
    from vae import AudioVAE

ROOT = Path(__file__).resolve().parent.parent.parent  # 仓库根 voxcpm1.5-qcom/
ASSETS = ROOT / "assets"
MODEL_NAMES = dict(
    map(str.strip, line.split("=", 1))
    for line in (ROOT / "config/model-defaults.env").read_text().splitlines()
    if line.strip() and not line.lstrip().startswith("#")
)
DEFAULT_GGUF_CFG = ROOT / "models" / MODEL_NAMES["CFG_FP16"]
DEFAULT_GGUF_OFFICIAL = ROOT / "models" / MODEL_NAMES["OFFICIAL_FP16"]
WEIGHTS_DIR = ASSETS / "weights/official"
UNIFIED_WEIGHTS_PATH = WEIGHTS_DIR / "unified.safetensors"
# CFG 蒸馏权重目录（dit.* 91 张量，含 cfg_mlp 4 键；其余 8 组仍取官方 checkpoint）。
# 独立于 base 的 weights/，verify/test_unified/test_dit/e2e 的 base 链不受影响。
WEIGHTS_DISTILL_DIR = ASSETS / "weights/cfg/k12_single_v1"
UNIFIED_DISTILL_WEIGHTS_PATH = WEIGHTS_DISTILL_DIR / "unified.safetensors"
# CFG 蒸馏权重（cfg-distill 训练产物：estimator 裸键名 safetensors，8 层 patch 4）。
# k12_single_v1/final 为 cfg-distill/README 的默认检查点；换检查点时同步更新摘要并重录参考。
DISTILL_DIT_SAFETENSORS = Path(
    "/data/models/voxcpm1.5-0.5b-distill/k12_single_v1/final/model.safetensors"
)

DISTILL_DIT_TOTAL = 91
DISTILL_DIT_SHA256 = "0b5c9f2ebc1cc2e46363e3209ee3b0ab7acca04e2203dd9b52a5dee6de1b464e"

# 蒸馏 DiT 参考实现（cfg-distill 包源码）
DISTILL_LOCDIT_PY = ROOT / "cfg-distill" / "voxcpm" / "modules" / "locdit" / "local_dit.py"
DISTILL_MINICPM4_DIR = ROOT / "cfg-distill" / "voxcpm" / "modules" / "minicpm4"

FIXTURE_SEED = 20260920
MOCK_DIR = ASSETS / "mock"
MANIFEST_PATH = MOCK_DIR / "manifest.json"
CAPTURES_DIR = MOCK_DIR / "captures"

# 原仓库与官方 checkpoint
VOXCPM_REPO = Path(os.environ.get("VOXCPM_REPO", Path.home() / "code/voxcpm1.5-0.5b")).expanduser()
MODEL_DIR = Path("/data/models/VoxCPM1.5")
AUDIOVAE_PTH = MODEL_DIR / "audiovae.pth"
MODEL_SAFETENSORS = MODEL_DIR / "model.safetensors"  # BF16，467 张量，无 state_dict 包装
ORIG_CONFIG_JSON = MODEL_DIR / "config.json"
ORIG_AUDIO_VAE_PY = VOXCPM_REPO / "voxcpm" / "modules" / "audiovae" / "audio_vae.py"
ORIG_MINICPM4_DIR = VOXCPM_REPO / "voxcpm" / "modules" / "minicpm4"
ORIG_LOCDIT_PY = VOXCPM_REPO / "voxcpm" / "modules" / "locdit" / "local_dit.py"
ORIG_LOCENC_PY = VOXCPM_REPO / "voxcpm" / "modules" / "locenc" / "local_encoder.py"

PASS_THRESHOLD = 1e-6  # 同权重同 dtype 复算，预期 bit 级一致


class OutputConflict(ValueError):
    """输出路径指向其他来源的在役产物。"""


def guard_output(
    output: Path, default: Path, sources: tuple[tuple[Path, Path], ...],
    *, reserved: tuple[Path, ...] = (), option: str = "--output",
) -> Path:
    """默认产物只接受同源输入。通过兼容链接写入时保留链接。"""
    target = output.resolve()
    for path in (default, *reserved):
        if target == path.resolve() or (target.exists() and path.exists() and target.samefile(path)):
            if path != default or any(src.resolve() != expected.resolve() for src, expected in sources):
                raise OutputConflict(f"请用 {option} 指定独立输出路径，不能覆盖 {path}")
            return default
    return output


def validate_prompt(feat: torch.Tensor, manifest: dict | None = None) -> None:
    """检查流式参考特征，并在提供录制清单时核对模型参数。"""
    from dit import DitConfig
    from lm.prefill import STREAMING_PREFIX_LEN
    from vae import AudioVAEConfig

    config = DitConfig()
    vae = AudioVAEConfig()
    if manifest is not None and (
            manifest["patch_size"] != config.patch_size
            or manifest["patch_len_samples"] != config.patch_size * vae.hop_length
            or manifest["sample_rate"] != vae.sample_rate):
        raise ValueError("manifest 的 patch_size、采样点数或采样率与模型不符，请重新录制")
    shape = (config.patch_size, config.in_channels)
    if feat.ndim != 3 or feat.shape[1:] != shape or feat.shape[0] < STREAMING_PREFIX_LEN - 1:
        raise ValueError(f"prompt_feat 形状 {tuple(feat.shape)}，预期 [T_a,{shape[0]},{shape[1]}]，"
                         f"T_a 至少为 {STREAMING_PREFIX_LEN - 1}，请按 inference/README.md 重新提取")
    if not torch.isfinite(feat).all():
        raise ValueError("prompt_feat 含非有限值")


def decode_window(vae: AudioVAE, z: torch.Tensor, patch_len: int) -> torch.Tensor:
    """解码单条流式窗口，只保留本步新增的一个 patch。"""
    from lm.prefill import STREAMING_PREFIX_LEN

    if (z.ndim != 3 or z.shape[:2] != (1, vae.latent_dim) or patch_len <= 0
            or z.shape[-1] * vae.hop_length != STREAMING_PREFIX_LEN * patch_len):
        raise ValueError(f"流式窗口 {tuple(z.shape)} 与 patch 长度 {patch_len} 不符")
    return vae.decode(z.float()).reshape(-1)[-patch_len:]


def sha256_file(path: Path) -> str:
    """文件 SHA256（分块读取，用于实验检查点的追溯记录）。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_distill_state_dict(path: Path) -> dict:
    """默认检查点须与已验收的摘要一致。显式指定的其他实验权重另做结构校验。"""
    from safetensors.torch import load, load_file

    if path.resolve() != DISTILL_DIT_SAFETENSORS.resolve():
        return load_file(str(path), device="cpu")
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != DISTILL_DIT_SHA256:
        raise ValueError(f"{path} SHA256 不匹配：{digest}，预期 {DISTILL_DIT_SHA256}")
    return load(payload)


@cache
def load_orig_state_dict() -> dict:
    """原仓主权重 model.safetensors（BF16）→ CPU 张量字典，进程内只加载一次。

    verify 各腿均按前缀从中取子集；load_state_dict 把 bf16 copy_ 进 fp32 参数（无损）。
    """
    from safetensors.torch import load_file

    return load_file(str(MODEL_SAFETENSORS), device="cpu")


def load_orig_audio_vae_module():
    """按文件路径直接加载原仓库 audio_vae.py，绕过 voxcpm/__init__.py 的重依赖链。

    原文件仅依赖 torch/numpy/pydantic，无需 transformers 等。
    """
    return _load_file_module("orig_audio_vae", ORIG_AUDIO_VAE_PY)


def _load_file_module(fullname: str, path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(fullname, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[fullname] = module
    spec.loader.exec_module(module)
    return module


def _package(name: str) -> ModuleType:
    """为参考实现的相对导入注册包，避开原仓顶层依赖。"""
    if name not in sys.modules:
        package = ModuleType(name)
        package.__path__ = []
        sys.modules[name] = package
    return sys.modules[name]


@cache
def _load_minicpm(namespace: str, directory: Path) -> ModuleType:
    _package(namespace)
    name = f"{namespace}.minicpm4"
    package = _package(name)
    config = _load_file_module(f"{name}.config", directory / "config.py")
    kv = _load_file_module(f"{name}.cache", directory / "cache.py")
    model = _load_file_module(f"{name}.model", directory / "model.py")
    package.MiniCPM4Config = config.MiniCPM4Config
    package.StaticKVCache = kv.StaticKVCache
    package.MiniCPMModel = model.MiniCPMModel
    return package


@cache
def _load_reference(namespace: str, minicpm_dir: Path, path: Path) -> ModuleType:
    """官方和蒸馏模块各自绑定同源的 MiniCPM，避免同名类互相覆盖。"""
    _load_minicpm(namespace, minicpm_dir)
    package = f"{namespace}.{path.parent.name}"
    _package(package)
    return _load_file_module(f"{package}.{path.stem}", path)


def load_orig_locdit_module():
    return _load_reference("origx", ORIG_MINICPM4_DIR, ORIG_LOCDIT_PY)


def load_orig_locenc_module():
    return _load_reference("origx", ORIG_MINICPM4_DIR, ORIG_LOCENC_PY)


def load_distill_locdit_module():
    return _load_reference("distx", DISTILL_MINICPM4_DIR, DISTILL_LOCDIT_PY)


def write_manifest(manifest: dict) -> None:
    MOCK_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"created": datetime.now().isoformat(timespec="seconds"), **manifest}
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def read_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"未找到 {MANIFEST_PATH}，请先在本仓 venv 下运行录制：\n"
            "  cd model-export && python -m tools.record_mock"
        )
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
