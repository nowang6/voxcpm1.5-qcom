"""从原始录制输入生成蒸馏 DiT 开环 FP32 对拍数据，不修改官方 captures。

默认用在役检查点与 assets/mock/references/cfg/k12_single_v1/dit.npz。实验检查点（如 dit-qat-distill 产物）用
--dit-weights / --weights-dir / --out 显式指定，生成独立参考，不覆盖在役文件。
"""

import argparse
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from dit.sampler import make_t_span, sample_patch_distill

from tools.common import (
    DISTILL_DIT_SAFETENSORS,
    DISTILL_DIT_TOTAL,
    MOCK_DIR,
    PASS_THRESHOLD,
    WEIGHTS_DISTILL_DIR,
    OutputConflict,
    guard_output,
    read_manifest,
    sha256_file,
)
from tools.verify_distill import (
    N_TIMESTEPS,
    SWAY,
    B,
    C,
    H,
    T,
    W,
    build_student,
    build_teacher,
    distill_solver_reference,
)

REFERENCE = MOCK_DIR / "references/cfg/k12_single_v1/dit.npz"

# 与 dit-qat-distill 共用规则数据，三列依次为第 0 层 MLP、后续层 MLP、全部注意力矩阵。
LAYOUTS = json.loads((Path(__file__).resolve().parents[2] / "config/dit_layouts.json").read_text())
TYPE_ORDER = ("F16", "Q8_0", "Q4_0")
TOP_LEVEL = (
    "in_proj", "cond_proj", "out_proj",
    "time_mlp.linear_1", "time_mlp.linear_2",
    "delta_time_mlp.linear_1", "delta_time_mlp.linear_2",
    "cfg_mlp.linear_1", "cfg_mlp.linear_2",
)


def _layout_counts(mlp0: str, mlpn: str, attn: str) -> tuple[int, ...]:
    histogram = Counter({"F16": len(TOP_LEVEL)})
    histogram[mlp0] += 3
    histogram[mlpn] += 7 * 3
    histogram[attn] += 8 * 4
    return tuple(histogram[t] for t in TYPE_ORDER)


LAYOUT_COUNTS = {layout: _layout_counts(*rule) for layout, rule in LAYOUTS.items()}
_LAYER_RE = re.compile(r"^decoder\.layers\.(\d+)\.(self_attn|mlp)\.[a-z]+_proj$")


def expected_type(name: str, layout: str) -> str:
    """二维权重键名（GGUF / state_dict 键，可带或不带 .weight）在布局下的 GGUF 类型名；顶层矩阵恒 F16。"""
    m = _LAYER_RE.match(name.removesuffix(".weight"))
    if m is None:
        if name.removesuffix(".weight") in TOP_LEVEL:
            return "F16"
        raise ValueError(f"非二维目标张量名 {name!r}")
    layer, group = m.groups()
    mlp0, mlpn, attn = LAYOUTS[layout]
    if group == "self_attn":
        return attn
    return mlp0 if int(layer) == 0 else mlpn


def type_counts(tensors: dict) -> tuple[int, int, int]:
    """dit.* 二维张量的 (F16, Q8_0, Q4_0) 计数。"""
    hist = Counter(t.tensor_type.name for t in tensors.values() if len(t.shape) == 2)
    return tuple(hist.get(k, 0) for k in TYPE_ORDER)


def detect_layout(tensors: dict) -> str:
    """按 dit.* 张量的实际类型识别布局。

    一维须全 F16；二维直方图须恰好匹配一种布局，且每个二维张量的类型符合该布局的逐层规则
    （防止总数正确但位置错误的文件蒙混过关）。
    """
    bad_1d = [n for n, t in tensors.items() if len(t.shape) == 1 and t.tensor_type.name != "F16"]
    if bad_1d:
        raise ValueError(f"一维张量非 F16: {bad_1d[:5]}")
    other = [n for n, t in tensors.items() if len(t.shape) not in (1, 2)]
    if other:
        raise ValueError(f"DiT 张量维度异常: {other[:5]}")
    counts = type_counts(tensors)
    matches = [lay for lay, c in LAYOUT_COUNTS.items() if c == counts]
    if len(matches) != 1:
        raise ValueError(f"DiT 二维类型直方图 F16/Q8_0/Q4_0={counts} 不匹配任何布局")
    layout = matches[0]
    wrong = [n for n, t in tensors.items() if len(t.shape) == 2 and t.tensor_type.name != expected_type(n, layout)]
    if wrong:
        raise ValueError(f"{layout} 布局下类型不符: {wrong[:5]}")
    return layout


def load_inputs() -> dict[str, np.ndarray]:
    manifest = read_manifest()
    frames = manifest["frames"]
    if not frames or len(frames) != manifest["num_frames"]:
        raise ValueError("manifest 帧数不一致")
    shapes = {"mu": (B, H), "cond": (B, C, T), "x0": (B, C, T)}  # patch_size=4
    inputs = {key: [] for key in shapes}
    for i, frame in enumerate(frames):
        if frame["index"] != i or frame["file"] != f"captures/frame_{i:04d}.npz":
            raise ValueError(f"录制帧顺序错误，预期索引 {i}")
        with np.load(MOCK_DIR / frame["file"]) as cap:
            for key, shape in shapes.items():
                x = cap[key]
                if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
                    raise ValueError(f"帧 {i} 的 {key} 形状、精度或有限性错误")
                inputs[key].append(x)
    return {k: np.ascontiguousarray(np.concatenate(v)) for k, v in inputs.items()}


@torch.inference_mode()
def generate(
    gguf_paths: list[Path],
    *,
    ckpt: Path = DISTILL_DIT_SAFETENSORS,
    weights_dir: Path = WEIGHTS_DISTILL_DIR,
    layout: str | None = None,
) -> dict[str, np.ndarray]:
    data = load_inputs()
    reference = build_teacher(ckpt)
    student = build_student(weights_dir)
    src, dst = reference.state_dict(), student.state_dict()
    if len(src) != DISTILL_DIT_TOTAL or src.keys() != dst.keys() or any(not torch.equal(src[k], dst[k]) for k in src):
        raise ValueError("蒸馏检查点与导出的 dit.* 权重不同源")
    # GGUF 先导出 F16，再按文件中各张量的类型复算，排除同名异源的模型；
    # 类型分布须符合六种布局之一，--layout 进一步断言识别结果。
    for path in gguf_paths:
        from gguf import GGUFReader, quantize

        tensors = {t.name[4:]: t for t in GGUFReader(str(path)).tensors if t.name.startswith("dit.")}
        if tensors.keys() != src.keys():
            raise ValueError(f"{path} 的 DiT 键集不一致")
        detected = detect_layout(tensors)
        if layout is not None and detected != layout:
            raise ValueError(f"{path} 的 DiT 布局为 {detected}，预期 {layout}")
        print(f"{path} 的 DiT 布局 {detected}（F16/Q8_0/Q4_0 = {type_counts(tensors)}）")
        for name, tensor in tensors.items():
            expected = quantize(src[name].half().float().numpy(), tensor.tensor_type)
            if not np.array_equal(expected, tensor.data):
                raise ValueError(f"{path} 的 dit.{name} 与检查点不匹配")
        print(f"{path} 的 {len(tensors)} 个 DiT 张量同源")
    latents = []
    worst = 0.0
    for i in range(len(data["mu"])):
        mu, cond, x0 = (torch.from_numpy(data[k][i:i + 1]) for k in ("mu", "cond", "x0"))
        # 每帧独立复位全部输入，避免把上一帧误差传入下一帧。
        ref = distill_solver_reference(reference, mu, cond, x0.shape[-1], x0)
        actual = sample_patch_distill(student, mu, cond, x0.shape[-1], N_TIMESTEPS, W, SWAY, x0=x0)
        diff = (actual - ref).abs().max().item()
        if not np.isfinite(diff) or diff > PASS_THRESHOLD:
            raise ValueError(f"帧 {i} 的蒸馏实现对拍失败，max|Δ|={diff}")
        worst = max(worst, diff)
        latents.append(ref.numpy())
    print(f"蒸馏实现对拍通过，{len(latents)} 帧，最大绝对误差 {worst:.3e}")
    data.update(
        latent_ref=np.ascontiguousarray(np.concatenate(latents)),
        t_span=make_t_span(N_TIMESTEPS, SWAY, "cpu", torch.float32).numpy(),
        cfg_value=np.array([W], dtype=np.float32),
        sway_sampling_coef=np.array([SWAY], dtype=np.float32),
        distill_use_dt=np.array([0], dtype=np.int32),
        checkpoint_sha256=np.array(sha256_file(Path(ckpt))),
    )
    return data


def verify(path: Path, data: dict[str, np.ndarray]) -> None:
    with np.load(path) as saved:
        if set(saved.files) != set(data):
            raise ValueError("参考数据字段不一致")
        for key, expected in data.items():
            actual = saved[key]
            if actual.dtype != expected.dtype or actual.shape != expected.shape:
                raise ValueError(f"{key} 形状或精度不一致")
            if key == "latent_ref":
                np.testing.assert_allclose(actual, expected, atol=PASS_THRESHOLD, rtol=0, equal_nan=False)
            elif not np.array_equal(actual, expected):
                raise ValueError(f"{key} 与当前录制输入、权重或求解配置不一致")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="只复算核对已有文件")
    parser.add_argument("--gguf", type=Path, nargs="+", default=[], help="同时验证这些 GGUF 的 DiT 布局与同源")
    parser.add_argument(
        "--layout", choices=LAYOUTS, default=None,
        help="断言 --gguf 识别出的 DiT 布局（fp16 文件为 F，默认量化产物为 P）",
    )
    parser.add_argument(
        "--dit-weights", type=Path, default=DISTILL_DIT_SAFETENSORS,
        help=f"蒸馏 DiT safetensors（91 键裸名）；默认 {DISTILL_DIT_SAFETENSORS}，实验检查点显式给出",
    )
    parser.add_argument(
        "--weights-dir", type=Path, default=WEIGHTS_DISTILL_DIR,
        help=f"统一权重目录（含 dit.*，须与 --dit-weights 同源）；默认 {WEIGHTS_DISTILL_DIR}",
    )
    parser.add_argument(
        "--out", type=Path, default=REFERENCE,
        help=f"参考文件路径；默认 {REFERENCE}，实验检查点须另给路径以免覆盖在役参考",
    )
    args = parser.parse_args()
    if not args.check:
        sources = (
            (args.dit_weights, DISTILL_DIT_SAFETENSORS),
            (args.weights_dir / "unified.safetensors", WEIGHTS_DISTILL_DIR / "unified.safetensors"),
        )
        try:
            args.out = guard_output(
                args.out, REFERENCE, sources, reserved=(MOCK_DIR / "dit_distill.npz",), option="--out",
            )
        except OutputConflict as exc:
            parser.error(str(exc))
    torch.set_num_threads(4)
    data = generate(args.gguf, ckpt=args.dit_weights, weights_dir=args.weights_dir, layout=args.layout)
    if args.check:
        verify(args.out, data)
    else:
        args.out = args.out.resolve()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            path = Path(tmp) / "reference.npz"
            np.savez(path, **data)
            verify(path, data)
            path.replace(args.out)
    print(f"参考数据校验通过 {args.out}，检查点 SHA256={data['checkpoint_sha256']}")


if __name__ == "__main__":
    main()
