"""ctypes 封装两份 vendored ggml 的参考量化实现，供单测与 PTQ 回放做字节对拍。

符号来自 libggml-base.so（quantization 0.9.7 与 inference 0.22.0 各一份）：
quantize_row_q4_0_ref / quantize_row_q8_0_ref / dequantize_row_{q4,q8}_0 /
ggml_fp32_to_fp16{,_row} / ggml_version。均为纯函数，无需 ggml_init。
两份 .so 同名 SONAME，须用各自的绝对路径独立 dlopen；load_both() 以 ggml_version() 自检。
"""

from __future__ import annotations

import ctypes
from ctypes import POINTER, c_char_p, c_float, c_int64, c_uint16, c_void_p
from pathlib import Path

import numpy as np

from .env import GGML_INFER_LIB, GGML_QUANT_LIB

EXPECT_VERSIONS = ("0.9.7", "0.22.0")
_BLOCK_BYTES = {"q8_0": 34, "q4_0": 18}


class GgmlRef:
    def __init__(self, lib_path: Path):
        self.path = Path(lib_path)
        if not self.path.exists():
            raise FileNotFoundError(f"未找到 {self.path}，请先构建对应子工程")
        self.lib = ctypes.CDLL(str(self.path))  # 默认 RTLD_LOCAL，避免两份同名符号互相干扰
        self.lib.ggml_version.restype = c_char_p
        self.version = self.lib.ggml_version().decode()
        for name in ("quantize_row_q4_0_ref", "quantize_row_q8_0_ref"):
            getattr(self.lib, name).argtypes = [POINTER(c_float), c_void_p, c_int64]
            getattr(self.lib, name).restype = None
        for name in ("dequantize_row_q4_0", "dequantize_row_q8_0"):
            getattr(self.lib, name).argtypes = [c_void_p, POINTER(c_float), c_int64]
            getattr(self.lib, name).restype = None
        self.lib.ggml_fp32_to_fp16_row.argtypes = [POINTER(c_float), POINTER(c_uint16), c_int64]
        self.lib.ggml_fp32_to_fp16_row.restype = None
        self.lib.ggml_fp32_to_fp16.argtypes = [c_float]
        self.lib.ggml_fp32_to_fp16.restype = c_uint16

    def _fn(self, kind: str, name: str):
        """name 为完整符号名模板，如 quantize_row_q{n}_0_ref。"""
        if kind not in _BLOCK_BYTES:
            raise ValueError(f"kind 须为 q8_0 / q4_0，实得 {kind!r}")
        return getattr(self.lib, name.format(n=kind[1]))

    def quantize(self, w: np.ndarray, kind: str) -> bytes:
        """整矩阵按行主序展平后调用 _ref；块不跨行（in % 32 == 0），结果与逐行调用相同。"""
        x = np.ascontiguousarray(w, dtype=np.float32).reshape(-1)
        if x.size % 32 or not np.isfinite(x).all():
            raise ValueError("元素数须为 32 的倍数且全部有限")
        buf = ctypes.create_string_buffer(x.size // 32 * _BLOCK_BYTES[kind])
        self._fn(kind, "quantize_row_q{n}_0_ref")(x.ctypes.data_as(POINTER(c_float)), buf, x.size)
        return buf.raw

    def dequantize(self, data: bytes, kind: str, n_elems: int) -> np.ndarray:
        buf = ctypes.create_string_buffer(bytes(data), len(data))
        out = np.empty(n_elems, dtype=np.float32)
        self._fn(kind, "dequantize_row_q{n}_0")(buf, out.ctypes.data_as(POINTER(c_float)), n_elems)
        return out

    def fp32_to_fp16(self, w: np.ndarray) -> np.ndarray:
        """返回 uint16 位模式数组（与输入同形状）。"""
        x = np.ascontiguousarray(w, dtype=np.float32).reshape(-1)
        out = np.empty(x.size, dtype=np.uint16)
        self.lib.ggml_fp32_to_fp16_row(
            x.ctypes.data_as(POINTER(c_float)), out.ctypes.data_as(POINTER(c_uint16)), x.size
        )
        return out.reshape(np.shape(w))


def available() -> bool:
    return GGML_QUANT_LIB.exists() and GGML_INFER_LIB.exists()


def load_both() -> tuple[GgmlRef, GgmlRef]:
    quant, infer = GgmlRef(GGML_QUANT_LIB), GgmlRef(GGML_INFER_LIB)
    got = (quant.version, infer.version)
    if got != EXPECT_VERSIONS:
        got = dict(zip(("quantization", "inference"), got, strict=True))
        raise RuntimeError(f"ggml 版本不符：{got}，预期 {EXPECT_VERSIONS}")
    return quant, infer
