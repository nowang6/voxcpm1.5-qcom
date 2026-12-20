from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from vae import AudioVAE

ROOT = Path(__file__).resolve().parent.parent.parent  # 仓库根 voxcpm1.5-qcom/
ASSETS = ROOT / "assets"
WEIGHTS_DIR = ASSETS / "weights"
UNIFIED_WEIGHTS_PATH = WEIGHTS_DIR / "unified.safetensors"
# CFG 蒸馏权重目录（dit.* 91 张量，含 cfg_mlp 4 键；其余 8 组仍取官方 checkpoint）。
# 独立于 base 的 weights/，verify/test_unified/test_dit/e2e 的 base 链不受影响。
WEIGHTS_DISTILL_DIR = ASSETS / "weights-distill"
UNIFIED_DISTILL_WEIGHTS_PATH = WEIGHTS_DISTILL_DIR / "unified.safetensors"
# CFG 蒸馏权重（cfg-distill 训练产物：estimator 裸键名 safetensors，8 层 patch 4）。
# k12_single_v1/final 为 cfg-distill/README 的默认检查点；换检查点时同步更新摘要并重录参考。
DISTILL_DIT_SAFETENSORS = Path(
    "/data/models/voxcpm1.5-0.5b-distill/k12_single_v1/final/model.safetensors"
)

DISTILL_DIT_TOTAL = 91
DISTILL_DIT_SHA256 = "0b5c9f2ebc1cc2e46363e3209ee3b0ab7acca04e2203dd9b52a5dee6de1b464e"

# 蒸馏 DiT 参考实现（cfg-distill 包源码，仅 verify_distill 对拍使用）
DISTILL_LOCDIT_PY = ROOT / "cfg-distill" / "voxcpm" / "modules" / "locdit" / "local_dit.py"
DISTILL_MINICPM4_DIR = ROOT / "cfg-distill" / "voxcpm" / "modules" / "minicpm4"

MOCK_DIR = ASSETS / "mock"
MANIFEST_PATH = MOCK_DIR / "manifest.json"
CAPTURES_DIR = MOCK_DIR / "captures"

# 原仓库与官方 checkpoint（仅 verify 对拍使用，record 路径零依赖）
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


def decode_window(vae: AudioVAE, z: torch.Tensor, patch_len: int) -> torch.Tensor:
    """解码单条流式窗口，只保留本步新增的一个 patch。"""
    from lm.prefill import STREAMING_PREFIX_LEN

    if (z.ndim != 3 or z.shape[:2] != (1, vae.latent_dim) or patch_len <= 0
            or z.shape[-1] * vae.hop_length != STREAMING_PREFIX_LEN * patch_len):
        raise ValueError(f"流式窗口 {tuple(z.shape)} 与 patch 长度 {patch_len} 不符")
    return vae.decode(z.float()).reshape(-1)[-patch_len:]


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
    import importlib.util

    spec = importlib.util.spec_from_file_location("orig_audio_vae", ORIG_AUDIO_VAE_PY)
    module = importlib.util.module_from_spec(spec)
    sys.modules["orig_audio_vae"] = module
    spec.loader.exec_module(module)
    return module


def _load_file_module(fullname: str, path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(fullname, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[fullname] = module
    spec.loader.exec_module(module)
    return module


def load_orig_locdit_module():
    """按文件路径加载原仓库 locdit/local_dit.py，绕过 voxcpm 包的重依赖链。

    local_dit.py 含相对导入 `from ..minicpm4 import ...`，故在 sys.modules 中
    合成包结构（各源文件仅依赖 torch/pydantic，跳过真实 __init__.py）：

        origx                       包占位
        origx.minicpm4              包占位，手工挂 config/cache/model 的属性
        origx.minicpm4.{config,cache,model}
        origx.locdit                包占位
        origx.locdit.local_dit      ← 返回值
    """
    from types import ModuleType

    for pkg_name in ("origx", "origx.minicpm4", "origx.locdit"):
        if pkg_name not in sys.modules:
            pkg = ModuleType(pkg_name)
            pkg.__path__ = []  # 标记为包，使相对导入可解析
            sys.modules[pkg_name] = pkg

    cfg = _load_file_module("origx.minicpm4.config", ORIG_MINICPM4_DIR / "config.py")
    cache = _load_file_module("origx.minicpm4.cache", ORIG_MINICPM4_DIR / "cache.py")
    model = _load_file_module("origx.minicpm4.model", ORIG_MINICPM4_DIR / "model.py")

    minicpm4 = sys.modules["origx.minicpm4"]
    minicpm4.MiniCPM4Config = cfg.MiniCPM4Config
    minicpm4.MiniCPMModel = model.MiniCPMModel
    minicpm4.StaticKVCache = cache.StaticKVCache

    return _load_file_module("origx.locdit.local_dit", ORIG_LOCDIT_PY)


def load_orig_locenc_module():
    """按文件路径加载原仓库 locenc/local_encoder.py，绕过 voxcpm 包的重依赖链。

    local_encoder.py 含相对导入 `from ..minicpm4 import ...` 且依赖 einops，
    在 sys.modules 中合成包结构（复用 load_orig_locdit_module 已载入的
    origx.minicpm4）：

        origx                       包占位
        origx.minicpm4              包占位（已载入）
        origx.locenc                包占位
        origx.locenc.local_encoder  ← 返回值
    """
    from types import ModuleType

    load_orig_locdit_module()  # 确保 origx.minicpm4 已载入 sys.modules
    if "origx.locenc" not in sys.modules:
        pkg = ModuleType("origx.locenc")
        pkg.__path__ = []  # 标记为包，使相对导入可解析
        sys.modules["origx.locenc"] = pkg

    return _load_file_module("origx.locenc.local_encoder", ORIG_LOCENC_PY)


def detect_use_distill(weights_dir: Path) -> bool:
    """探测统一权重文件是否为 CFG 蒸馏版（含 dit.cfg_mlp.* 键）。

    safe_open 只读 header，不加载张量数据。
    """
    from safetensors import safe_open

    path = Path(weights_dir) / "unified.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return "dit.cfg_mlp.linear_1.weight" in f.keys()  # noqa: SIM118 —— safe_open 未实现 __contains__，不能用 in


def load_distill_locdit_module():
    """按文件路径加载 cfg-distill 蒸馏参考实现 locdit/local_dit.py。

    与 load_orig_locdit_module 同一合成包手法（教师对拍用，仅依赖 torch）：

        distx                        包占位
        distx.minicpm4               包占位，手工挂 config/model 属性
        distx.locdit                 包占位
        distx.locdit.local_dit       ← 返回值（VoxCPMLocDiT 含 cfg_mlp/w）

    注意：不要用此手法加载 cfg-distill 的 unified_cfm.py（顶层 `from torch.func
    import jvp` 依赖与训练专用逻辑都不适合对拍环境）；蒸馏采样在 verify_distill
    中按 distill_solver 语义内联复刻。
    """
    from types import ModuleType

    for pkg_name in ("distx", "distx.minicpm4", "distx.locdit"):
        if pkg_name not in sys.modules:
            pkg = ModuleType(pkg_name)
            pkg.__path__ = []  # 标记为包，使相对导入可解析
            sys.modules[pkg_name] = pkg

    cfg = _load_file_module("distx.minicpm4.config", DISTILL_MINICPM4_DIR / "config.py")
    cache = _load_file_module("distx.minicpm4.cache", DISTILL_MINICPM4_DIR / "cache.py")
    model = _load_file_module("distx.minicpm4.model", DISTILL_MINICPM4_DIR / "model.py")

    minicpm4 = sys.modules["distx.minicpm4"]
    minicpm4.MiniCPM4Config = cfg.MiniCPM4Config
    minicpm4.MiniCPMModel = model.MiniCPMModel
    minicpm4.StaticKVCache = cache.StaticKVCache

    return _load_file_module("distx.locdit.local_dit", DISTILL_LOCDIT_PY)


def tensor_stats(t) -> dict:
    """张量统计摘要，写入 manifest 便于不加载大文件即可检查 mock 数据。"""

    arr = t.detach().cpu().float().numpy()
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
    }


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
