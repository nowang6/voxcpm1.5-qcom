"""从 k12_single_v1 的 CFG 学生 FP16 GGUF 构建已验收的 A12 部署模型。"""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import q8_gptq_refine as refine
import q8_scale_experiment as scale
import torch
from gguf import GGUFReader

KEEP = (
    "dit,fsq,base-13-down,base-13-o,base-13-v,base-16-o,base-18-v,base-19-down,base-19-up,base-19-v,"
    "base-20-v,base-21-up,base-21-v,base-23-down,base-23-v,base-7-down,base-7-v,base-9-gate,base-9-k,"
    "base-9-up,base-9-v"
)
A12_SHA256 = "5e8c791c01ed6a56ccc0fad235d17f2d930f0baa6f526e04ed03c6a624bce010"


@torch.inference_mode()
def build(fp16, output, *, cache=None, device="auto", manifest=scale.MANIFEST, audiovae=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    scale.check_weight(fp16, scale.FP16_SHA256)
    if cache and cache.is_file() and scale.sha256(cache) == A12_SHA256:
        os.link(cache.resolve(), output)
        print("复用已验收 A12", cache, output)
        return
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if not (manifest / "train.jsonl").is_file():
        raise FileNotFoundError(f"缺少 {manifest}/train.jsonl，请指定 --manifest 或提供已验收 A12 缓存")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        baseline = Path(tmp) / "mat19.gguf"
        quantizer = Path(__file__).resolve().parent / "build/quantize"
        subprocess.run(
            [
                quantizer,
                "--input",
                fp16,
                "--output",
                baseline,
                "--type",
                "q4_0",
                "--keep-f16",
                KEEP,
                "--threads",
                "8",
            ],
            check=True,
        )
        scale.check_weight(baseline, scale.MAT19_SHA256)
        names = scale.mat19_q8_names(GGUFReader(baseline))
        data = scale.samples(manifest, device, validation_count=0, audiovae=audiovae)
        model = scale.load_model(fp16, device)
        grams = refine.rounding.collect_gram(model, data["train"], names)
        del model
        candidate = Path(tmp) / "model.gguf"
        refine.encode(baseline, fp16, grams, candidate, refine.ORDERED_LAYERS)
        digest = scale.sha256(candidate)
        if digest != A12_SHA256:
            raise ValueError(f"产物与已验收 A12 不一致，请独立验收新实验。SHA-256 {digest}")
        os.link(candidate, output)
        print(digest, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="同一文件系统中的 A12，摘要匹配时硬链接复用")
    parser.add_argument("--device", default="auto", help="auto、cpu、cuda 或 cuda:N")
    parser.add_argument("--manifest", type=Path, default=scale.MANIFEST, help="包含 train.jsonl 的目录")
    parser.add_argument("--audiovae", type=Path, help="AudioVAE 权重路径")
    args = parser.parse_args()
    build(args.input, args.output, cache=args.cache, device=args.device, manifest=args.manifest, audiovae=args.audiovae)
