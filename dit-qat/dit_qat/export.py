"""导出学生：91 键 FP32 裸名 model.safetensors + manifest；可选对拍现有 GGUF 的 dit.* 张量。

导出 FP32 主权重（不是反量化值）：下游 model-export 做 .to(float32) → F16 GGUF，再由 quantize.cpp
按布局量化，结果与本工程伪量化前向逐字节一致（record_distill_dit.py:63 的 .half().float() 即同一输入）。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch

from . import env, model, parity
from .env import DEFAULT_CKPT, DISTILL_DIT_TOTAL, PRETRAINED_DIR, git_commit, sha256_file
from .layouts import LAYOUTS, build_targets, counts

_LAYER_RE = re.compile(r"^decoder\.layers\.(\d+)\.")


def export_student(estimator, out_dir: Path, *, manifest: dict, expect_keys: int | None = None) -> Path:
    """state_dict → FP32 contiguous → model.safetensors（原子写）+ manifest.json。"""
    from safetensors.torch import save_file

    sd = {k: v.detach().cpu().to(torch.float32).contiguous() for k, v in estimator.state_dict().items()}
    check_state_dict(sd, expect_keys)
    out_dir.mkdir(parents=True, exist_ok=True)
    path, tmp = out_dir / "model.safetensors", out_dir / "model.safetensors.tmp"
    save_file(sd, str(tmp))
    os.replace(tmp, path)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return path


def check_state_dict(sd: dict[str, torch.Tensor], expect_keys: int | None = None) -> None:
    if expect_keys is not None and len(sd) != expect_keys:
        raise ValueError(f"键数 {len(sd)} != {expect_keys}")
    for k, v in sd.items():
        if v.dtype != torch.float32:
            raise TypeError(f"{k} 非 FP32：{v.dtype}")
        if not torch.isfinite(v).all():
            raise ValueError(f"{k} 含非有限值")


def n_layers_from_keys(sd: dict[str, torch.Tensor]) -> int:
    layers = [int(m.group(1)) for k in sd if (m := _LAYER_RE.match(k))]
    return max(layers) + 1 if layers else 0


def verify_export(path: Path, *, expect_keys: int | None = None) -> dict:
    from safetensors.torch import load_file

    sd = load_file(str(path), device="cpu")
    check_state_dict(sd, expect_keys)
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "n_keys": len(sd),
        "n_params": sum(v.numel() for v in sd.values()),
        "dtypes": sorted({str(v.dtype) for v in sd.values()}),
    }


def gguf_parity(sd: dict[str, torch.Tensor], layout: str, gguf_paths) -> dict:
    """按布局对 GGUF 文件的 dit.* 张量做字节对拍：二维按布局类型、一维按 F16。"""
    targets = build_targets(n_layers_from_keys(sd), layout)
    files = {Path(p).name: parity.load_gguf_dit(Path(p)) for p in gguf_paths}
    per_tensor = {}
    for key, w in sd.items():
        target = targets.get(key, "f16")
        per_tensor[key] = parity.tensor_parity(w, target, (), {n: f[key] for n, f in files.items()})
    return {"summary": parity.summarize_parity(per_tensor), "counts": counts(targets), "tensors": per_tensor}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True, help="train.py 产出的 model.safetensors")
    p.add_argument("--out_dir", type=Path, default=None, help="默认 <ckpt 所在目录>/export")
    p.add_argument("--layout", choices=LAYOUTS, default=None, help="配合 --gguf 做字节对拍")
    p.add_argument(
        "--gguf",
        type=Path,
        nargs="*",
        default=[],
        help="按布局对拍这些 GGUF 的 dit.* 字节（训练后权重自然不同，只记录）",
    )
    p.add_argument(
        "--require_parity", action="store_true", help="字节对拍不一致时退出 1（用于 PTQ 等价的 step_0000000）"
    )
    p.add_argument("--pretrained_dir", type=Path, default=PRETRAINED_DIR)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    env.setup_determinism(4)
    est = model.build_locdit(args.pretrained_dir)
    sd = model.load_checkpoint(est, args.ckpt, enforce_default_sha=args.ckpt.resolve() == DEFAULT_CKPT.resolve())
    out_dir = args.out_dir or args.ckpt.parent / "export"
    manifest = {
        "source": str(args.ckpt),
        "source_sha256": sha256_file(args.ckpt),
        "layout": args.layout,
        "git": git_commit(),
        "torch": torch.__version__,
        "note": "FP32 主权重，裸键名；下游 F16 导出后与本工程伪量化前向逐字节一致",
    }
    if args.layout and args.gguf:
        manifest["gguf_parity"] = gguf_parity(sd, args.layout, args.gguf)
        print(f"[export] GGUF 字节对拍: {manifest['gguf_parity']['summary']}")
    path = export_student(est, out_dir, manifest=manifest, expect_keys=DISTILL_DIT_TOTAL)
    manifest["verify"] = verify_export(path, expect_keys=DISTILL_DIT_TOTAL)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[export] {path}: {manifest['verify']['n_keys']} 键 FP32，sha256={manifest['verify']['sha256'][:16]}…")
    parity_ok = manifest.get("gguf_parity", {}).get("summary", {}).get("all_ok", True)
    return 0 if (parity_ok or not args.require_parity) else 1


if __name__ == "__main__":
    sys.exit(main())
