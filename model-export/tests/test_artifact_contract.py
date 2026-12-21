"""本机真实产物的只读契约检查（TESTING_GUIDE §7 集成检查表）。

依赖 assets/weights*/unified.safetensors 与 models/*.gguf，缺失时跳过；
只用 safe_open / GGUFReader 读 header 与张量，不写任何文件。
"""

from pathlib import Path

import gguf
import pytest
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_SD = ROOT / "assets" / "weights" / "unified.safetensors"
DISTILL_SD = ROOT / "assets" / "weights-distill" / "unified.safetensors"
OFFICIAL_GGUF = ROOT / "models" / "voxcpm1.5-0.5b-unified-fp16.gguf"
DISTILL_GGUF = ROOT / "models" / "voxcpm1.5-0.5b-distill-unified-fp16.gguf"
CFG_KEYS = {f"dit.cfg_mlp.linear_{i}.{p}" for i in (1, 2) for p in ("weight", "bias")}


def _keys(path: Path) -> list[str]:
    if not path.exists():
        pytest.skip(f"{path} 不存在")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return list(f.keys())


@pytest.mark.parametrize(
    "path, total, dit, cfg",
    [(OFFICIAL_SD, 617, 87, 0), (DISTILL_SD, 621, 91, 4)],
    ids=["official", "distill"],
)
def test_unified_safetensors_counts(path, total, dit, cfg):
    keys = _keys(path)
    assert len(keys) == len(set(keys)) == total
    assert sum(k.startswith("dit.") for k in keys) == dit
    assert {k for k in keys if k.startswith("dit.cfg_mlp.")} == (CFG_KEYS if cfg else set())
    assert sum(k.startswith("audio_vae.decoder.") for k in keys) == 150, "VAE decoder 合并前 150"
    assert sum(k.endswith(".weight_g") for k in keys) == 38 and sum(k.endswith(".weight_v") for k in keys) == 38


def test_distill_replaces_only_dit_and_keeps_other_modules():
    """蒸馏版仅替换 dit.*：排除 dit.* 后按名称逐张量比较其余权重，须逐位一致。"""
    official, distill = _keys(OFFICIAL_SD), _keys(DISTILL_SD)
    assert set(distill) - set(official) == CFG_KEYS, "蒸馏版新增的只有 4 个 cfg_mlp 键"
    assert not set(official) - set(distill)
    shared = [k for k in official if not k.startswith("dit.")]
    assert len(shared) == 530
    with (
        safe_open(str(OFFICIAL_SD), framework="pt", device="cpu") as fo,
        safe_open(str(DISTILL_SD), framework="pt", device="cpu") as fd,
    ):
        for key in shared:
            a, b = fo.get_tensor(key), fd.get_tensor(key)
            assert a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b), key


@pytest.mark.parametrize(
    "path, total, dit, use_distill",
    [(OFFICIAL_GGUF, 579, 87, 0), (DISTILL_GGUF, 583, 91, 1)],
    ids=["official", "distill"],
)
def test_fp16_gguf_counts(path, total, dit, use_distill):
    if not path.exists():
        pytest.skip(f"{path.name} 不存在")
    reader = gguf.GGUFReader(str(path))
    names = [t.name for t in reader.tensors]
    assert len(names) == len(set(names)) == total
    assert sum(n.startswith("dit.") for n in names) == dit
    assert {n for n in names if n.startswith("dit.cfg_mlp.")} == (CFG_KEYS if use_distill else set())
    assert sum(n.startswith("audio_vae.decoder.") for n in names) == 112, "VAE decoder 合并后 112"
    assert not any(n.endswith((".weight_g", ".weight_v")) for n in names), "weight_norm 已合并"
    for tensor in reader.tensors:
        assert tensor.tensor_type == gguf.GGMLQuantizationType.F16, tensor.name
    alphas = [t for t in reader.tensors if t.name.endswith(".alpha")]
    assert len(alphas) == 36, "5 个上采样块各 7 个 Snake，末端另有 1 个"
    for alpha in alphas:
        assert alpha.data.ndim == 2 and alpha.data.shape[1] == 1, (alpha.name, alpha.data.shape)
    assert reader.fields["general.architecture"].contents() == "voxcpm-unified"
    assert reader.fields["general.file_type"].contents() == 1
    assert reader.fields["voxcpm_dit_config_use_distill"].contents() == use_distill
