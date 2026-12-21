"""蒸馏 DiT 开环参考与布局校验测试（TESTING_GUIDE §5，R1～R8）。

目标：tools/record_distill_dit.py 的 load_inputs / verify / generate / detect_layout。
布局期望表与键名由测试侧独立列出，不调用生产侧的 expected_type / LAYOUTS；
量化数据用 gguf 库生成，不另写量化算法。
"""

import hashlib
import re
from collections import Counter
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType as QT
from gguf import quantize
from tools import record_distill_dit as rdd
from tools.record_distill_dit import detect_layout, generate, load_inputs, type_counts, verify

B, C, T, H = 1, 64, 4, 1024
# 布局期望表：(第 0 层 MLP, 第 1～7 层 MLP, 全部注意力矩阵) → 二维 (F16, Q8_0, Q4_0) 计数
LAYOUT_RULES = {
    "F": ("F16", "F16", "F16"),
    "P": ("F16", "Q8_0", "F16"),
    "M": ("Q8_0", "Q8_0", "F16"),
    "A": ("Q8_0", "Q8_0", "Q8_0"),
    "B": ("Q8_0", "Q4_0", "Q8_0"),
    "C": ("Q4_0", "Q4_0", "Q8_0"),
}
LAYOUT_COUNTS = {
    "F": (65, 0, 0),
    "P": (44, 21, 0),
    "M": (41, 24, 0),
    "A": (9, 56, 0),
    "B": (9, 35, 21),
    "C": (9, 32, 24),
}


# ----------------------------------------------------------------- mock 工具


def _frame(value: float) -> dict:
    """一帧常量输入：mu [1,H]、cond / x0 [1,C,T]，均为 FP32。"""
    return {
        "mu": np.full((B, H), value, dtype=np.float32),
        "cond": np.full((B, C, T), value, dtype=np.float32),
        "x0": np.full((B, C, T), -value, dtype=np.float32),
    }


def _install_mock(monkeypatch, tmp_path, frames) -> dict:
    """替换本模块的 MOCK_DIR / read_manifest，按帧字典写 captures；返回可改动的 manifest。"""
    captures = tmp_path / "captures"
    captures.mkdir()
    for i, arrays in enumerate(frames):
        np.savez(captures / f"frame_{i:04d}.npz", **arrays)
    manifest = {
        "num_frames": len(frames),
        "frames": [{"index": i, "file": f"captures/frame_{i:04d}.npz"} for i in range(len(frames))],
    }
    monkeypatch.setattr(rdd, "MOCK_DIR", tmp_path)
    monkeypatch.setattr(rdd, "read_manifest", lambda: manifest)
    return manifest


def _sway_grid() -> np.ndarray:
    u = np.linspace(1, 0, 11, dtype=np.float32)
    return u + (np.cos(np.pi / 2 * u) - 1 + u)


def _reference(value: float = 0.25) -> dict:
    """与 generate() 输出字段一致的参考数据（1 帧）。"""
    return {
        "mu": np.full((1, H), value, dtype=np.float32),
        "cond": np.full((1, C, T), value, dtype=np.float32),
        "x0": np.full((1, C, T), -value, dtype=np.float32),
        "latent_ref": np.full((1, C, T), value / 2, dtype=np.float32),
        "t_span": _sway_grid(),
        "cfg_value": np.array([2.0], dtype=np.float32),
        "sway_sampling_coef": np.array([1.0], dtype=np.float32),
        "distill_use_dt": np.array([0], dtype=np.int32),
        "checkpoint_sha256": np.array("0" * 64),
    }


class _FakeModule:
    """带 state_dict 的伪估计器。"""

    def __init__(self, state_dict):
        self._state_dict = state_dict

    def state_dict(self):
        return self._state_dict

    def __call__(self, x, mu, t, cond, dt, w):
        return x


def _state_dict(dit_keys, seed=0) -> dict:
    """91 个小张量：二维 [2,32]（Q8_0 / Q4_0 恰为整块行）、一维 [3]。"""
    gen = torch.Generator().manual_seed(seed)
    return {
        name: torch.randn((2, 32) if name in dit_keys.matrices else (3,), generator=gen)
        for name in dit_keys.base + dit_keys.cfg
    }


def _expected_types(dit_keys, layout) -> dict:
    """独立按期望表列出 91 个键的 GGUF 类型名：顶层矩阵与全部一维张量恒 F16。"""
    mlp0, mlpn, attn = LAYOUT_RULES[layout]
    types = {}
    for name in dit_keys.matrices:
        parts = name.split(".")  # decoder.layers.{i}.{self_attn|mlp}.{proj}.weight 或顶层.{...}
        if parts[0] == "decoder":
            types[name] = attn if parts[3] == "self_attn" else (mlp0 if parts[2] == "0" else mlpn)
        else:
            types[name] = "F16"
    for name in dit_keys.vectors:
        types[name] = "F16"
    return types


def _fake_tensors(dit_keys, types) -> dict:
    return {
        name: SimpleNamespace(shape=list((2, 32) if name in dit_keys.matrices else (3,)), tensor_type=QT[t])
        for name, t in types.items()
    }


def _write_dit_gguf(path, state_dict, types, skip=()):
    """用 gguf 库按类型写只含 dit.* 的小 GGUF：F16 直接写，Q8_0 / Q4_0 用 quantize。"""
    writer = gguf.GGUFWriter(path=str(path), arch="voxcpm-unified")
    writer.add_name("fake")
    for name, type_name in types.items():
        if name in skip:
            continue
        arr = state_dict[name].half().numpy()
        if type_name == "F16":
            writer.add_tensor(f"dit.{name}", arr, raw_dtype=QT.F16)
        else:
            writer.add_tensor(f"dit.{name}", quantize(arr, QT[type_name]), raw_dtype=QT[type_name])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _install_generate(monkeypatch, tmp_path, teacher_sd, student_sd, frames=None):
    """替换 load_inputs 的数据源与两个构建函数；返回 (显式 ckpt, weights_dir)。"""
    _install_mock(monkeypatch, tmp_path, frames if frames is not None else [_frame(1.0), _frame(2.0)])
    checkpoint = tmp_path / "ckpt.safetensors"
    checkpoint.write_bytes(b"fake-checkpoint")
    export_dir = tmp_path / "weights"
    export_dir.mkdir()

    def build_teacher(ckpt):
        assert ckpt == checkpoint, "教师须加载指定的实验检查点"
        return _FakeModule(teacher_sd)

    def build_student(weights_dir):
        assert weights_dir == export_dir, "学生须加载指定的导出目录"
        return _FakeModule(student_sd)

    monkeypatch.setattr(rdd, "build_teacher", build_teacher)
    monkeypatch.setattr(rdd, "build_student", build_student)
    return checkpoint, export_dir


# ---------------------------------------------------------------------- R1 / R2 / R3


def test_load_inputs_concatenates_frames_in_order(tmp_path, monkeypatch):
    _install_mock(monkeypatch, tmp_path, [_frame(1.0), _frame(2.0)])
    data = load_inputs()
    assert set(data) == {"mu", "cond", "x0"}
    for key, shape in (("mu", (2, H)), ("cond", (2, C, T)), ("x0", (2, C, T))):
        assert data[key].shape == shape and data[key].dtype == np.float32
        assert data[key].flags["C_CONTIGUOUS"]
    assert np.all(data["mu"][0] == 1) and np.all(data["mu"][1] == 2)
    assert np.all(data["cond"][0] == 1) and np.all(data["cond"][1] == 2)
    assert np.all(data["x0"][0] == -1) and np.all(data["x0"][1] == -2)


@pytest.mark.parametrize(
    "case, message",
    [
        ("empty", "帧数不一致"),
        ("count_mismatch", "帧数不一致"),
        ("reordered", "录制帧顺序错误，预期索引 1"),
        ("wrong_file", "录制帧顺序错误，预期索引 0"),
    ],
)
def test_load_inputs_rejects_manifest_drift(tmp_path, monkeypatch, case, message):
    frames = [] if case == "empty" else [_frame(1.0), _frame(2.0)]
    manifest = _install_mock(monkeypatch, tmp_path, frames)
    if case == "count_mismatch":
        manifest["num_frames"] = 3
    elif case == "reordered":
        manifest["frames"][1]["index"] = 0
    elif case == "wrong_file":
        manifest["frames"][0]["file"] = "captures/frame_0001.npz"
    with pytest.raises(ValueError, match=message):
        load_inputs()


@pytest.mark.parametrize(
    "key, corrupt, frame, message",
    [
        ("x0", lambda a: np.zeros((B, C, 2), dtype=np.float32), 0, "帧 0 的 x0"),  # 旧版 patch_size=2
        ("cond", lambda a: a.astype(np.float16), 1, "帧 1 的 cond"),
        ("mu", lambda a: np.full_like(a, np.nan), 0, "帧 0 的 mu"),
        ("x0", lambda a: np.full_like(a, np.inf), 1, "帧 1 的 x0"),
    ],
    ids=["old_patch_size", "float16", "nan", "inf"],
)
def test_load_inputs_rejects_bad_frame_arrays(tmp_path, monkeypatch, key, corrupt, frame, message):
    frames = [_frame(1.0), _frame(2.0)]
    frames[frame][key] = corrupt(frames[frame][key])
    _install_mock(monkeypatch, tmp_path, frames)
    with pytest.raises(ValueError, match=message):
        load_inputs()


# ---------------------------------------------------------------------- R4 / R5


def _saved_reference(tmp_path):
    path = tmp_path / "ref.npz"
    np.savez(path, **_reference())
    return path


def test_verify_accepts_unchanged_reference(tmp_path):
    verify(_saved_reference(tmp_path), _reference())


@pytest.mark.parametrize(
    "case, message",
    [
        ("missing", "参考数据字段不一致"),
        ("extra", "参考数据字段不一致"),
        ("shape", "cond 形状或精度不一致"),
        ("dtype", "mu 形状或精度不一致"),
        ("digest", "checkpoint_sha256 与当前录制"),
        ("cfg", "cfg_value 与当前录制"),
        ("t_span_ulp", "t_span 与当前录制"),
    ],
)
def test_verify_rejects_reference_drift(tmp_path, case, message):
    path = _saved_reference(tmp_path)
    data = _reference()
    if case == "missing":
        data.pop("x0")
    elif case == "extra":
        data["extra"] = np.zeros(1)
    elif case == "shape":
        data["cond"] = np.zeros((2, C, T), dtype=np.float32)
    elif case == "dtype":
        data["mu"] = data["mu"].astype(np.float64)
    elif case == "digest":
        data["checkpoint_sha256"] = np.array("f" * 64)
    elif case == "cfg":
        data["cfg_value"] = np.array([3.0], dtype=np.float32)
    elif case == "t_span_ulp":
        data["t_span"] = data["t_span"].copy()  # 非latent 字段要求精确一致：1 ulp 也拒绝
        data["t_span"][0] = np.nextafter(np.float32(1), np.float32(2))
    with pytest.raises(ValueError, match=message):
        verify(path, data)


@pytest.mark.parametrize(
    "baseline, delta, accepted",
    [
        (0.0, 0.0, True),
        (0.0, 1e-6, True),
        (0.0, 1.1e-6, False),
        (10.0, 1e-5, False),  # 非零基准可发现误启用相对容差
        (0.0, np.nan, False),
        (0.0, np.inf, False),
    ],
)
def test_latent_error_limit(tmp_path, baseline, delta, accepted):
    """latent 误差边界：atol=1e-6、rtol=0，NaN / Inf 拒绝。"""
    path = tmp_path / "ref.npz"
    ref = np.full((1, C, T), baseline, dtype=np.float32)
    np.savez(path, latent_ref=ref)
    changed = ref.copy()
    changed[0, 0, 0] += delta
    if accepted:
        verify(path, {"latent_ref": changed})
    else:
        with pytest.raises(AssertionError):
            verify(path, {"latent_ref": changed})


# ---------------------------------------------------------------------- R6


def _same_source(dit_keys):
    teacher = _state_dict(dit_keys)
    return teacher, {k: v.clone() for k, v in teacher.items()}  # 各自 clone，不共享存储


def test_generate_accepts_same_source_weights_and_gguf(tmp_path, monkeypatch, dit_keys):
    teacher, student = _same_source(dit_keys)
    ckpt, weights_dir = _install_generate(monkeypatch, tmp_path, teacher, student)
    types = _expected_types(dit_keys, "P")
    gguf_path = _write_dit_gguf(tmp_path / "p.gguf", teacher, types)

    data = generate([gguf_path], ckpt=ckpt, weights_dir=weights_dir, layout="P")

    assert data["latent_ref"].shape == (2, C, T) and np.isfinite(data["latent_ref"]).all()


@pytest.mark.parametrize("case", ["one_value", "renamed_key", "tensor_count"])
def test_generate_rejects_weight_drift(tmp_path, monkeypatch, dit_keys, case):
    teacher, student = _same_source(dit_keys)
    if case == "one_value":
        student["in_proj.weight"][0, 0] += 1.0  # 只差一个权重值
    elif case == "renamed_key":
        student = {("renamed.weight" if k == "in_proj.weight" else k): v for k, v in student.items()}
    else:
        teacher.pop("decoder.norm.weight")  # 90 键
        student.pop("decoder.norm.weight")
    ckpt, weights_dir = _install_generate(monkeypatch, tmp_path, teacher, student)

    with pytest.raises(ValueError, match="权重不同源"):
        generate([], ckpt=ckpt, weights_dir=weights_dir)


@pytest.mark.parametrize("case", ["missing_key", "layout_mismatch", "tampered_value"])
def test_generate_rejects_gguf_drift(tmp_path, monkeypatch, dit_keys, case):
    teacher, student = _same_source(dit_keys)
    ckpt, weights_dir = _install_generate(monkeypatch, tmp_path, teacher, student)
    types = _expected_types(dit_keys, "P")
    if case == "missing_key":
        gguf_path = _write_dit_gguf(tmp_path / "g.gguf", teacher, types, skip=("in_proj.bias",))
        message = "DiT 键集不一致"
    elif case == "layout_mismatch":
        gguf_path = _write_dit_gguf(tmp_path / "g.gguf", teacher, _expected_types(dit_keys, "F"))
        message = re.escape("布局为 F，预期 P")
    else:
        tampered = {k: v.clone() for k, v in teacher.items()}
        name = "decoder.layers.2.mlp.up_proj.weight"
        tampered[name][0, 0] += 0.5
        gguf_path = _write_dit_gguf(tmp_path / "g.gguf", tampered, types)
        message = re.escape(f"dit.{name} 与检查点不匹配")

    with pytest.raises(ValueError, match=message):
        generate([gguf_path], ckpt=ckpt, weights_dir=weights_dir, layout="P")


# ---------------------------------------------------------------------- R7


def _install_solvers(monkeypatch, student_velocity):
    """替换两个求解器，记录各自收到的输入；student_velocity(frame_index, x0) 给出学生输出。"""
    reference_calls, student_calls = [], []

    def fake_reference(estimator, mu, cond, patch_size, x0):
        reference_calls.append((mu.clone(), cond.clone(), x0.clone(), patch_size))
        return x0 * 0.5

    def fake_sample(estimator, mu, cond, patch_size, *args, x0=None, **kwargs):
        student_calls.append((mu.clone(), cond.clone(), x0.clone(), patch_size, args))
        return student_velocity(len(student_calls) - 1, x0)

    monkeypatch.setattr(rdd, "distill_solver_reference", fake_reference)
    monkeypatch.setattr(rdd, "sample_patch_distill", fake_sample)
    return reference_calls, student_calls


def test_generate_resets_inputs_per_frame_and_records_explicit_digest(tmp_path, monkeypatch, dit_keys):
    teacher, student = _same_source(dit_keys)
    ckpt, weights_dir = _install_generate(monkeypatch, tmp_path, teacher, student)
    reference_calls, student_calls = _install_solvers(monkeypatch, lambda i, x0: x0 * 0.5)

    data = generate([], ckpt=ckpt, weights_dir=weights_dir)

    inputs = load_inputs()
    assert len(reference_calls) == len(student_calls) == 2
    for i, (ref, stu) in enumerate(zip(reference_calls, student_calls, strict=True)):
        for got, key in zip(ref[:3], ("mu", "cond", "x0"), strict=True):
            assert torch.equal(got, torch.from_numpy(inputs[key][i:i + 1])), "每帧复位：输入来自 captures 第 i 帧"
        assert all(torch.equal(stu[j], ref[j]) for j in range(3)), "两个求解器收到相同输入"
        assert stu[3] == T and stu[4] == (10, 2.0, 1.0), "patch 4、10 步、w=2、sway=1"
    assert not torch.equal(reference_calls[0][2], reference_calls[1][2]), "两帧 x0 不同"
    np.testing.assert_array_equal(data["latent_ref"], np.concatenate([inputs["x0"][i:i + 1] * 0.5 for i in range(2)]))
    for key in ("mu", "cond", "x0"):
        np.testing.assert_array_equal(data[key], inputs[key])
    assert data["checkpoint_sha256"].item() == hashlib.sha256(b"fake-checkpoint").hexdigest(), "摘要来自显式传入的 ckpt"
    assert data["cfg_value"].item() == 2.0 and data["sway_sampling_coef"].item() == 1.0
    assert data["distill_use_dt"].item() == 0 and data["distill_use_dt"].dtype == np.int32
    np.testing.assert_allclose(data["t_span"], _sway_grid(), rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "velocity, message",
    [
        (lambda i, x0: x0 * 0.5 + 2e-6, "帧 1 的蒸馏实现对拍失败"),
        (lambda i, x0: torch.full_like(x0, float("nan")), "帧 1 的蒸馏实现对拍失败"),
    ],
    ids=["over_threshold", "non_finite"],
)
def test_generate_reports_failing_frame(tmp_path, monkeypatch, dit_keys, velocity, message):
    teacher, student = _same_source(dit_keys)
    ckpt, weights_dir = _install_generate(monkeypatch, tmp_path, teacher, student)
    reference_calls, student_calls = _install_solvers(
        monkeypatch, lambda i, x0: x0 * 0.5 if i == 0 else velocity(i, x0)
    )

    with pytest.raises(ValueError, match=re.escape(message)):
        generate([], ckpt=ckpt, weights_dir=weights_dir)
    assert len(reference_calls) == len(student_calls) == 2, "第 0 帧通过后才在第 1 帧失败"


# ---------------------------------------------------------------------- R8


def _matrix_histogram(dit_keys, types) -> tuple:
    histogram = Counter(t for n, t in types.items() if n in dit_keys.matrices)
    return tuple(histogram.get(k, 0) for k in ("F16", "Q8_0", "Q4_0"))


@pytest.mark.parametrize("layout", sorted(LAYOUT_RULES))
def test_detect_layout_accepts_independent_layouts(dit_keys, layout):
    types = _expected_types(dit_keys, layout)
    assert set(types) == set(dit_keys.base) | set(dit_keys.cfg)
    assert _matrix_histogram(dit_keys, types) == LAYOUT_COUNTS[layout], "期望表自洽"

    tensors = _fake_tensors(dit_keys, types)
    assert type_counts(tensors) == LAYOUT_COUNTS[layout]
    assert detect_layout(tensors) == layout


@pytest.mark.parametrize(
    "layout, a, b",
    [
        ("B", "decoder.layers.0.mlp.gate_proj.weight", "decoder.layers.7.mlp.gate_proj.weight"),
        ("P", "decoder.layers.0.mlp.up_proj.weight", "decoder.layers.3.mlp.up_proj.weight"),
        # C 的第 0 层与 1～7 层 MLP 同为 Q4_0，须换成 attn 与 mlp 交换
        ("C", "decoder.layers.3.self_attn.v_proj.weight", "decoder.layers.3.mlp.up_proj.weight"),
        ("A", "in_proj.weight", "decoder.layers.4.mlp.down_proj.weight"),
    ],
)
def test_detect_layout_rejects_same_count_swaps(dit_keys, layout, a, b):
    """同计数交换位置：直方图仍匹配，但逐张量类型与布局规则不符。"""
    types = _expected_types(dit_keys, layout)
    types[a], types[b] = types[b], types[a]
    assert _matrix_histogram(dit_keys, types) == LAYOUT_COUNTS[layout]
    with pytest.raises(ValueError, match=re.escape(f"{layout} 布局下类型不符")):
        detect_layout(_fake_tensors(dit_keys, types))
