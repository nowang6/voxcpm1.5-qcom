"""从 P-full QAT 检查点构建 GPTQ149-A12 上游 + P 布局 QAT DiT 的部署模型。

Base LM 与在役 A12 同源：149 个 Q8_0 投影的 GPTQ 编码须与 A12 逐字节一致，
只有 DiT 换成 P-full 的量化感知蒸馏权重（P 布局：第 1～7 层 SwiGLU 21 个 Q8_0）。
"""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import q8_gptq_refine as refine
import q8_scale_experiment as scale
import torch
from gguf import GGUFReader

# mat19 保留组去掉 dit：DiT 走默认 P 布局，其余分组与在役 A12 一致。
KEEP = (
    "fsq,base-13-down,base-13-o,base-13-v,base-16-o,base-18-v,base-19-down,base-19-up,base-19-v,"
    "base-20-v,base-21-up,base-21-v,base-23-down,base-23-v,base-7-down,base-7-v,base-9-gate,base-9-k,"
    "base-9-up,base-9-v"
)
FP16_SHA256 = "673fa66049cbfbffe038cba0613561debcc1ad35304f1543eea1976bd1e54748"
BASE_SHA256 = "b5bcaaf5a0cae00e47fe17040b0f082f610cd5ff5932b189f34bf999a04192a6"
A12_SHA256 = "5e8c791c01ed6a56ccc0fad235d17f2d930f0baa6f526e04ed03c6a624bce010"
A12 = Path(__file__).resolve().parent.parent / "models/voxcpm1.5-0.5b-cfg-k12_single_v1-dit_fsq_mat19_gptq149_a12.gguf"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tensors(path):
    return {t.name: t for t in GGUFReader(path).tensors}


@torch.inference_mode()
def build(fp16, baseline, a12, output):
    if output.exists():
        raise FileExistsError(output)
    for path, expected in ((fp16, FP16_SHA256), (baseline, BASE_SHA256), (a12, A12_SHA256)):
        if digest(path) != expected:
            raise ValueError(f"实验权重不匹配 {path}")
    reader = GGUFReader(baseline)
    names = [t.name for t in reader.tensors if t.name.startswith("base_lm.layers.") and t.tensor_type.name == "Q8_0"]
    if len(names) != 149:
        raise ValueError("需要 mat19 布局的 149 个 Q8_0 投影")
    dit = {t.name: t.tensor_type.name for t in reader.tensors if t.name.startswith("dit.")}
    expected = {
        f"dit.decoder.layers.{i}.mlp.{proj}_proj.weight"
        for i in range(1, 8)
        for proj in ("gate", "up", "down")
    }
    if len(dit) != 91 or {n for n, t in dit.items() if t != "F16"} != expected:
        raise ValueError("DiT 须为 P 布局：仅第 1～7 层 SwiGLU 的 21 个矩阵为 Q8_0")
    if any(dit[name] != "Q8_0" for name in expected):
        raise ValueError("DiT 的 21 个 SwiGLU 矩阵须为 Q8_0")
    data = scale.samples(scale.MANIFEST, "cuda", validation_count=0)
    model = scale.load_model(fp16, "cuda")
    grams = refine.rounding.collect_gram(model, data["train"], names)
    del model
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        candidate = Path(tmp) / "model.gguf"
        refine.encode(baseline, fp16, grams, candidate, refine.ORDERED_LAYERS)
        del grams
        got, want, base = tensors(candidate), tensors(a12), tensors(baseline)
        for name in names:
            if not np.array_equal(got[name].data, want[name].data):
                raise ValueError(f"GPTQ 编码与在役 A12 不一致：{name}")
        for name, t in base.items():
            if t.tensor_type.name == "F16" and not np.array_equal(got[name].data, t.data):
                raise ValueError(f"F16 张量被改写：{name}")
        for name, t in base.items():
            if t.tensor_type.name == "Q8_0" and name.startswith("dit.") and not np.array_equal(got[name].data, t.data):
                raise ValueError(f"DiT Q8_0 张量被改写：{name}")
        os.link(candidate, output)
        print(digest(output), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp16", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--a12", type=Path, default=A12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.fp16, args.baseline, args.a12, args.output)
