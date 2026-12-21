"""GGUF 往返：线程数不改变产物字节；架构字段原样保留，量化相关字段按策略更新。"""
from __future__ import annotations

import filecmp
import sys
import tempfile
import unittest
from pathlib import Path

from gguf import GGUFReader

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make_tiny_gguf / cli_common

from cli_common import GGML_FTYPE, QUANTIZE_BIN, numpy_shape, run_cli  # E402 由 ruff.toml 豁免
from make_tiny_gguf import write_tiny_gguf

GGML_QNT_VERSION = 2  # quantization/third_party/ggml 的 GGML_QNT_VERSION


def kv_fields(path: Path) -> dict[str, tuple[str, object]]:
    """{key: (类型描述, 值)}，跳过 GGUF.* 头部计数。"""
    out = {}
    for key, field in GGUFReader(str(path)).fields.items():
        if key.startswith("GGUF."):
            continue
        types = ",".join(t.name for t in field.types)
        out[key] = (types, field.contents())
    return out


class TestGgufRoundtrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not QUANTIZE_BIN.is_file():
            raise unittest.SkipTest(f"缺少 {QUANTIZE_BIN}；先按 quantization/README.md 构建（须 -DGGML_OPENMP=OFF）")
        cls.tmp = tempfile.TemporaryDirectory(prefix="voxcpm-gguf-roundtrip-")
        cls.addClassCleanup(cls.tmp.cleanup)
        root = Path(cls.tmp.name)
        cls.tiny = root / "tiny-fp16.gguf"
        write_tiny_gguf(cls.tiny)
        cls.by_threads = {}
        for threads in (1, 8):
            out = root / f"tiny-t{threads}.gguf"
            proc = run_cli(["--input", str(cls.tiny), "--output", str(out), "--threads", str(threads)])
            if proc.returncode != 0:
                raise AssertionError(f"--threads {threads} 失败\n{proc.stderr}")
            cls.by_threads[threads] = out
        cls.keep = root / "tiny-keep.gguf"
        proc = run_cli(["--input", str(cls.tiny), "--output", str(cls.keep), "--keep-f16", "dit,fsq,base-1"])
        if proc.returncode != 0:
            raise AssertionError(proc.stderr)
        cls.q8 = root / "tiny-q8.gguf"
        proc = run_cli(["--input", str(cls.tiny), "--output", str(cls.q8), "--type", "q8_0"])
        if proc.returncode != 0:
            raise AssertionError(proc.stderr)

    def test_threads_do_not_change_bytes(self):
        one, eight = self.by_threads[1], self.by_threads[8]
        if not filecmp.cmp(one, eight, shallow=False):
            # 定位首个差异张量与偏移，便于归因
            a = {t.name: t for t in GGUFReader(str(one)).tensors}
            b = {t.name: t for t in GGUFReader(str(eight)).tensors}
            self.assertEqual(set(a), set(b))
            for name in sorted(a):
                da, db = a[name].data.reshape(-1), b[name].data.reshape(-1)
                if a[name].tensor_type != b[name].tensor_type or numpy_shape(a[name]) != numpy_shape(b[name]):
                    self.fail(f"{name}: 元数据不一致")
                if da.tobytes() != db.tobytes():
                    offset = next(i for i, (x, y) in enumerate(zip(da, db, strict=True)) if x != y)
                    self.fail(f"{name}: 首个差异字节偏移 {offset}")
            self.fail("文件字节不同但所有张量数据一致（元数据/对齐差异）")

    def test_architecture_fields_preserved(self):
        src = kv_fields(self.tiny)
        dst = kv_fields(self.by_threads[1])
        for key, (types, value) in src.items():
            if key == "general.file_type":
                continue  # 唯一被策略改写的原始字段
            with self.subTest(key):
                self.assertIn(key, dst, "原始字段缺失")
                self.assertEqual(dst[key], (types, value), "类型与值须原样保留")
        self.assertEqual(dst["general.file_type"], ("UINT32", GGML_FTYPE["q4_0"]))
        self.assertEqual(dst["general.quantization_version"], ("UINT32", GGML_QNT_VERSION))
        self.assertNotIn("quantize.keep_f16", dst, "未指定 --keep-f16 时不写该字段")

    def test_file_type_follows_mode(self):
        self.assertEqual(kv_fields(self.q8)["general.file_type"], ("UINT32", GGML_FTYPE["q8_0"]))
        self.assertEqual(kv_fields(self.keep)["general.file_type"], ("UINT32", GGML_FTYPE["q4_0"]))

    def test_keep_f16_metadata_is_raw_cli_value(self):
        self.assertEqual(kv_fields(self.keep)["quantize.keep_f16"], ("STRING", "dit,fsq,base-1"))


if __name__ == "__main__":
    unittest.main()
