"""测试用 tiny 工作区：与真实 VoxCPM1.5 config.json 同字段集的小模型配置、随机检查点、块打包 LMDB。

tiny 模型 hidden 64 / ffn 128 / 2 层 / 4 头 / 2 KV 头，所有二维矩阵内积维是 32 的倍数；
LMDB 的 mu 为 [hidden]，与 config.json 的 dit_config.hidden_dim 一致，使 train.py 无需任何测试专用开关。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

TINY = {"hidden": 64, "ffn": 128, "heads": 4, "layers": 2, "kv_heads": 2, "max_pos": 64}
SUFFIXES = ("mu", "x1", "cond", "mask")


def tiny_config(hidden=64, ffn=128, heads=4, layers=2, kv_heads=2, max_pos=64) -> dict:
    head_dim = hidden // heads
    return {
        "feat_dim": 64,
        "patch_size": 4,
        "audio_vae_config": {"sample_rate": 44100},
        "dit_config": {
            "hidden_dim": hidden,
            "ffn_dim": ffn,
            "num_heads": heads,
            "num_layers": layers,
            "cfm_config": {},
        },
        "lm_config": {
            "bos_token_id": 1,
            "eos_token_id": 2,
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "max_position_embeddings": max_pos,
            "num_attention_heads": 16,
            "num_hidden_layers": 24,
            "num_key_value_heads": kv_heads,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000,
            "rope_scaling": {
                "type": "longrope",
                "long_factor": [1.0] * (head_dim // 2),
                "short_factor": [1.0] * (head_dim // 2),
                "original_max_position_embeddings": max_pos,
            },
            "use_mup": False,
            "scale_emb": 1.0,
            "dim_model_base": 1024,
            "scale_depth": 1.4,
            "vocab_size": 0,
        },
    }


def _bf16_bytes(t: torch.Tensor) -> bytes:
    return t.to(torch.bfloat16).view(torch.uint8).numpy().tobytes()


def write_tiny_lmdb(
    root: Path, pretrained_dir: Path, *, n_patches: int, block: int, hidden: int = 64, seed: int = 0
) -> dict[str, torch.Tensor]:
    """按 precompute_dit_conditions.py 的布局写一个 v2 LMDB；返回用于校验的 FP32 原值。"""
    g = torch.Generator().manual_seed(seed)
    shapes = {"mu": (hidden,), "x1": (64, 4), "cond": (64, 4), "mask": (1, 4)}
    vals = {
        "mu": torch.randn(n_patches, *shapes["mu"], generator=g),
        "x1": torch.randn(n_patches, *shapes["x1"], generator=g),
        "cond": torch.randn(n_patches, *shapes["cond"], generator=g),
        "mask": torch.ones(n_patches, *shapes["mask"]),
    }
    vals["mask"][-1, 0, 2:] = 0  # 末 patch 含填充
    (root / "__meta__.json").write_text(
        json.dumps(
            {
                "total_patches": n_patches,
                "block": block,
                "dtype": "bfloat16",
                "shapes": {k: list(v) for k, v in shapes.items()},
                "patch_size": 4,
                "sample_rate": 44100,
                "pretrained_path": str(pretrained_dir),
            }
        )
    )
    import lmdb

    part = root / "part_00"
    part.mkdir(parents=True)
    env = lmdb.open(str(part), map_size=1 << 26)
    with env.begin(write=True) as txn:
        txn.put(b"__part_lo__", b"0")
        txn.put(b"__part_hi__", str(n_patches).encode())
        txn.put(b"__done__", b"1")
        for b in range(math.ceil(n_patches / block)):
            take = {k: v[b * block : (b + 1) * block] for k, v in vals.items()}
            txn.put(f"blk_{b:08d}".encode(), b"".join(_bf16_bytes(take[k]) for k in SUFFIXES))
            txn.put(f"blk_{b:08d}_n".encode(), str(len(take["mu"])).encode())
    env.sync()
    env.close()
    return vals


def make_tiny_workspace(
    tmp_path: Path, *, train_patches: int = 40, dev_patches: int = 16, block: int = 8, seed: int = 0
) -> SimpleNamespace:
    from dit_qat.model import build_tiny_locdit
    from safetensors.torch import save_file

    pretrained = tmp_path / "pretrained"
    pretrained.mkdir()
    (pretrained / "config.json").write_text(json.dumps(tiny_config()))
    torch.manual_seed(seed)
    est = build_tiny_locdit(**{k: v for k, v in TINY.items() if k in ("hidden", "ffn", "layers", "heads", "kv_heads")})
    ckpt = tmp_path / "model.safetensors"
    save_file({k: v.contiguous() for k, v in est.state_dict().items()}, str(ckpt))
    lmdb_dir, dev_dir = tmp_path / "lmdb", tmp_path / "lmdb-dev"
    lmdb_dir.mkdir()
    dev_dir.mkdir()
    write_tiny_lmdb(lmdb_dir, pretrained, n_patches=train_patches, block=block, seed=seed)
    write_tiny_lmdb(dev_dir, pretrained, n_patches=dev_patches, block=block, seed=seed + 1)
    return SimpleNamespace(
        pretrained=pretrained, ckpt=ckpt, lmdb=lmdb_dir, dev_lmdb=dev_dir, n_keys=len(est.state_dict())
    )
