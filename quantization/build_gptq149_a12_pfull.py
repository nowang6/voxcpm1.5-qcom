"""从 P-full QAT 检查点构建 GPTQ149-A12 上游 + P 布局 QAT DiT 的部署模型。

Base LM 与原版 A12 同源：149 个 Q8_0 投影的 GPTQ 编码须与 A12 逐字节一致，
只有 DiT 换成 P-full 的量化感知蒸馏权重（P 布局：第 1～7 层 SwiGLU 21 个 Q8_0）。
最终文件的 SHA-256 钉住了这一结果，核对摘要即等价于逐张量比对原版 A12。
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import q8_gptq_refine as refine
import q8_scale_experiment as scale
import torch
from gguf import GGUFReader

# mat19 保留组去掉 dit：DiT 走默认 P 布局，其余分组与原版 A12 一致。
KEEP = (
    "fsq,base-13-down,base-13-o,base-13-v,base-16-o,base-18-v,base-19-down,base-19-up,base-19-v,"
    "base-20-v,base-21-up,base-21-v,base-23-down,base-23-v,base-7-down,base-7-v,base-9-gate,base-9-k,"
    "base-9-up,base-9-v"
)
FP16_SHA256 = "673fa66049cbfbffe038cba0613561debcc1ad35304f1543eea1976bd1e54748"
BASELINE_SHA256 = "b5bcaaf5a0cae00e47fe17040b0f082f610cd5ff5932b189f34bf999a04192a6"
OUTPUT_SHA256 = "ba2be68cf4c3db760de8796b68d6764decf6b097517a55d680bdedd470ddbab9"
DIT_Q8 = {f"dit.decoder.layers.{i}.mlp.{proj}_proj.weight" for i in range(1, 8) for proj in ("gate", "up", "down")}


def check_layout(reader):
    """DiT 须为 P 布局：91 个张量，仅第 1～7 层 SwiGLU 的 21 个矩阵为 Q8_0。"""
    dit = {t.name: t.tensor_type.name for t in reader.tensors if t.name.startswith("dit.")}
    if len(dit) != 91 or {name for name, kind in dit.items() if kind != "F16"} != DIT_Q8:
        raise ValueError("DiT 须为 P 布局：仅第 1～7 层 SwiGLU 的 21 个矩阵为 Q8_0")
    if any(dit[name] != "Q8_0" for name in DIT_Q8):
        raise ValueError("DiT 的 21 个 SwiGLU 矩阵须为 Q8_0")


@torch.inference_mode()
def build(fp16, output, *, cache=None, device="auto", manifest=scale.MANIFEST, audiovae=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    # 缓存只认产物的钉住摘要：命中时结果与输入无关，不必先读完 1.6 GB 的 FP16。
    if cache and cache.is_file():
        if scale.sha256(cache) == OUTPUT_SHA256:
            os.link(cache.resolve(), output)
            print("复用已验收 P-full + A12", cache, output)
            return
        print(f"缓存 {cache} 与钉住摘要不符，重新构建", file=sys.stderr)
    scale.check_weight(fp16, FP16_SHA256)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if not (manifest / "train.jsonl").is_file():
        raise FileNotFoundError(f"缺少 {manifest}/train.jsonl，请指定 --manifest 或提供已验收 P-full + A12 缓存")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        baseline = Path(tmp) / "baseline.gguf"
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
        scale.check_weight(baseline, BASELINE_SHA256)
        reader = GGUFReader(baseline)
        check_layout(reader)
        names = scale.mat19_q8_names(reader)
        data = scale.samples(manifest, device, validation_count=0, audiovae=audiovae)
        model = scale.load_model(fp16, device)
        grams = refine.rounding.collect_gram(model, data["train"], names)
        del model
        candidate = Path(tmp) / "model.gguf"
        refine.encode(baseline, fp16, grams, candidate, refine.ORDERED_LAYERS)
        del grams
        scale.check_weight(candidate, OUTPUT_SHA256)
        os.link(candidate, output)
    # 候选已与钉住摘要逐字节一致，不再整文件重算。
    print(OUTPUT_SHA256, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="同一文件系统中的 P-full + A12，摘要匹配时硬链接复用")
    parser.add_argument("--device", default="auto", help="auto、cpu、cuda 或 cuda:N")
    parser.add_argument("--manifest", type=Path, default=scale.MANIFEST, help="包含 train.jsonl 的目录")
    parser.add_argument("--audiovae", type=Path, help="AudioVAE 权重路径")
    args = parser.parse_args()
    build(
        args.input,
        args.output,
        cache=args.cache,
        device=args.device,
        manifest=args.manifest,
        audiovae=args.audiovae,
    )
