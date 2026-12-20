"""从原始录制输入生成蒸馏 DiT 开环 FP32 对拍数据，不修改官方 captures。"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
from dit.sampler import make_t_span, sample_patch_distill

from tools.common import DISTILL_DIT_SHA256, DISTILL_DIT_TOTAL, MOCK_DIR, PASS_THRESHOLD, read_manifest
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

REFERENCE = MOCK_DIR / "dit_distill.npz"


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
def generate(gguf_paths: list[Path]) -> dict[str, np.ndarray]:
    data = load_inputs()
    reference = build_teacher()
    student = build_student()
    src, dst = reference.state_dict(), student.state_dict()
    if len(src) != DISTILL_DIT_TOTAL or src.keys() != dst.keys() or any(not torch.equal(src[k], dst[k]) for k in src):
        raise ValueError("蒸馏检查点与导出的 dit.* 权重不同源")
    # GGUF 先导出 F16，再按文件中各张量的类型复算，排除同名异源的模型。
    for path in gguf_paths:
        from gguf import GGUFReader, quantize

        tensors = {t.name[4:]: t for t in GGUFReader(str(path)).tensors if t.name.startswith("dit.")}
        if tensors.keys() != src.keys():
            raise ValueError(f"{path} 的 DiT 键集不一致")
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
        checkpoint_sha256=np.array(DISTILL_DIT_SHA256),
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只复算核对已有文件")
    parser.add_argument("--gguf", type=Path, nargs="+", default=[], help="同时验证这些 GGUF 的 DiT 张量同源")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = generate(args.gguf)
    if args.check:
        verify(REFERENCE, data)
    else:
        with tempfile.TemporaryDirectory(dir=MOCK_DIR) as tmp:
            path = Path(tmp) / REFERENCE.name
            np.savez(path, **data)
            verify(path, data)
            path.replace(REFERENCE)
    print(f"参考数据校验通过 {REFERENCE}，检查点 SHA256={data['checkpoint_sha256']}")


if __name__ == "__main__":
    main()
