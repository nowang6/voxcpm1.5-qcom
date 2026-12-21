"""CLI 集成测试公共工具：定位 quantize 可执行文件、运行并断言、读取产物。"""
from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as QT
from gguf import GGUFReader
from gguf.quants import dequantize

QUANT_DIR = Path(__file__).resolve().parents[2]
QUANTIZE_BIN = Path(os.environ.get("QUANTIZE_BIN", QUANT_DIR / "build" / "quantize"))

# L0 块级上界（validate_block_level.REL_GATES 同口径）
L0_REL_GATES = {"Q8_0": (1.0 / 254.0 + 2.0**-11) * 1.01, "Q4_0": (1.0 / 8.0 + 2.0**-11) * 1.01}
GGML_FTYPE = {"q4_0": 2, "q8_0": 7}  # GGML_FTYPE_MOSTLY_Q4_0 / MOSTLY_Q8_0


def run_cli(args: Sequence[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    """运行 build/quantize；进程被信号终止时 returncode 为负数。"""
    return subprocess.run([str(QUANTIZE_BIN), *args], capture_output=True, text=True, timeout=timeout, check=False)


def stats_block(stdout: str) -> list[str]:
    """提取与数值相关的统计行（tensors / audio_vae / preserved / size / 类型直方图），不含路径与耗时。"""
    lines = stdout.splitlines()
    keep: list[str] = []
    in_types = False
    for line in lines:
        if line.startswith(("tensors:", "audio_vae detail:", "preserved detail:", "size:")):
            keep.append(line)
        elif line.startswith("output tensor types:"):
            in_types = True
        elif in_types and line.startswith("  "):
            keep.append(line)
        else:
            in_types = False
    return keep


def reader_tensors(path: Path) -> dict[str, object]:
    return {t.name: t for t in GGUFReader(str(path)).tensors}


def numpy_shape(tensor) -> tuple[int, ...]:
    """GGUFReader 的 shape 为 ggml ne，反转回 numpy 形状。"""
    return tuple(int(d) for d in tensor.shape[::-1])


def dequant_flat(tensor) -> np.ndarray:
    type_name = tensor.tensor_type.name
    if type_name in ("F16", "F32"):
        return tensor.data.reshape(-1).astype(np.float32)
    return dequantize(tensor.data, QT[type_name]).astype(np.float32).reshape(-1)
