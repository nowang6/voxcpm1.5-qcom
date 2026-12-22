"""路径常量、cfg-distill 模型源码加载与精度设置。

模型定义不 vendoring、不装 pip 副本，直接从 cfg-distill 的 voxcpm 包源码按文件加载，
镜像 model-export/tools/common.py:103-211 的合成包手法：只加载 local_dit.py 与
minicpm4/{config,cache,model}.py（仅依赖 torch + pydantic），绕过
voxcpm/__init__.py（导入 .tts → transformers）和 modules/locdit/__init__.py
（导入 unified_cfm → torch.func）。合成包名用 ditq_voxcpm，避免与真实 voxcpm 包冲突。
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]  # 仓库根 voxcpm1.5-qcom/
CFG_DISTILL_MODULES = ROOT / "cfg-distill" / "voxcpm" / "modules"
DISTILL_LOCDIT_PY = CFG_DISTILL_MODULES / "locdit" / "local_dit.py"
DISTILL_MINICPM4_DIR = CFG_DISTILL_MODULES / "minicpm4"

PRETRAINED_DIR = Path("/data/models/VoxCPM1.5")  # 只用其 config.json 构造 DiT 配置
# cfg-distill 训练产物：estimator 裸键名 safetensors，91 张量（含 cfg_mlp 4 键），BF16。
DEFAULT_CKPT = Path("/data/models/voxcpm1.5-0.5b-distill/k12_single_v1/final/model.safetensors")
DEFAULT_CKPT_SHA256 = "0b5c9f2ebc1cc2e46363e3209ee3b0ab7acca04e2203dd9b52a5dee6de1b464e"
DISTILL_DIT_TOTAL = 91

MOCK_NPZ = ROOT / "assets" / "mock" / "references/cfg/k12_single_v1/dit.npz"
TRAIN_LMDB = Path("/data/datasets/cfg-distill/voxcpm1.5/lmdb-v2-k12")
DEV_LMDB = Path("/data/datasets/cfg-distill/voxcpm1.5/lmdb-v2-k12-val")

# 两份 vendored ggml 的构建产物（AGENTS.md：禁止互换或单向同步）。libggml-base 导出
# quantize_row_q{4,8}_0_ref / dequantize_row_* / ggml_fp32_to_fp16，ctypes 调用无需 ggml_init。
GGML_QUANT_LIB = ROOT / "quantization" / "build" / "ggml" / "src" / "libggml-base.so"  # 0.9.7
GGML_INFER_LIB = ROOT / "inference" / "build-host" / "ggml" / "src" / "libggml-base.so"  # 0.22.0

# 蒸馏求解器常量，与 model-export/tools/verify_distill.py:36-41 和 assets/mock 一致。
W = 2.0  # 训练 w = 推理 cfg_value
N_TIMESTEPS = 10
SWAY = 1.0

_SYNTH_PKG = "ditq_voxcpm"


def _load_file_module(fullname: str, path: Path) -> ModuleType:
    spec = spec_from_file_location(fullname, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 {path}")
    module = module_from_spec(spec)
    sys.modules[fullname] = module
    spec.loader.exec_module(module)
    return module


def _ensure_pkg(name: str) -> ModuleType:
    if name not in sys.modules:
        pkg = ModuleType(name)
        pkg.__path__ = []  # 标记为包，使相对导入可解析
        sys.modules[name] = pkg
    return sys.modules[name]


@cache
def locdit_module() -> ModuleType:
    """返回 cfg-distill 的 locdit/local_dit.py 模块（含 VoxCPMLocDiT）。

    合成包结构：
        ditq_voxcpm                占位
        ditq_voxcpm.minicpm4       占位，手工挂 config/cache/model 的三个类
        ditq_voxcpm.locdit         占位
        ditq_voxcpm.locdit.local_dit  ← 返回值
    """
    for pkg_name in (_SYNTH_PKG, f"{_SYNTH_PKG}.minicpm4", f"{_SYNTH_PKG}.locdit"):
        _ensure_pkg(pkg_name)
    cfg = _load_file_module(f"{_SYNTH_PKG}.minicpm4.config", DISTILL_MINICPM4_DIR / "config.py")
    cache_mod = _load_file_module(f"{_SYNTH_PKG}.minicpm4.cache", DISTILL_MINICPM4_DIR / "cache.py")
    model = _load_file_module(f"{_SYNTH_PKG}.minicpm4.model", DISTILL_MINICPM4_DIR / "model.py")
    minicpm4 = sys.modules[f"{_SYNTH_PKG}.minicpm4"]
    minicpm4.MiniCPM4Config = cfg.MiniCPM4Config
    minicpm4.MiniCPMModel = model.MiniCPMModel
    minicpm4.StaticKVCache = cache_mod.StaticKVCache
    return _load_file_module(f"{_SYNTH_PKG}.locdit.local_dit", DISTILL_LOCDIT_PY)


@cache
def minicpm4_config_cls():
    """cfg-distill 的 MiniCPM4Config（pydantic BaseModel）。"""
    locdit_module()
    return sys.modules[f"{_SYNTH_PKG}.minicpm4.config"].MiniCPM4Config


@cache
def rope_scaling_config_cls():
    """cfg-distill 的 RopeScalingConfig（与 MiniCPM4Config 同文件）。"""
    locdit_module()
    return sys.modules[f"{_SYNTH_PKG}.minicpm4.config"].RopeScalingConfig


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> dict:
    """当前提交与 dit-qat-distill 工作区是否干净；记录到 manifest 便于追溯。"""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", "dit-qat-distill"],
            cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit or None, "dirty": bool(status)}


def setup_determinism(num_threads: int = 4) -> None:
    """FP32 最高精度：关 TF32、matmul 精度最高。调用方在 GPU 上用 math_sdpa() 固定注意力后端。"""
    import torch

    torch.set_num_threads(num_threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def math_sdpa():
    """fp32 SDPA 显式走 MATH 后端的上下文管理器。

    默认选择器会依次尝试后端并打印多条 "kernel not used" 警告；FLASH 不支持 fp32。
    9 列序列下注意力矩阵只有 9×9，MATH 后端没有显存顾虑，且跨运行确定。
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel(SDPBackend.MATH)
