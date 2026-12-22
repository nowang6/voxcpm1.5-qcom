"""以激活二阶矩确定 GPTQ 分块反馈顺序，保持 Q8_0 原始存储顺序。"""

import argparse
import json
import shutil
from pathlib import Path

import q8_rounding_experiment as rounding
import q8_scale_experiment as scale
import torch
from gguf import GGUFReader


def ordered_gptq(w, raw, gram):
    """按输入能量降序处理完整的 32 列块，等能量时保留原序。"""
    rows, n = w.shape
    if n % 32 or gram.shape != (n, n) or raw.numel() != rows * n // 32 * 34:
        raise ValueError("Q8_0 形状不符")
    order = gram.diagonal().reshape(-1, 32).mean(1).argsort(descending=True, stable=True)
    idx = (order[:, None] * 32 + torch.arange(32, device=w.device)).flatten()
    blocks = raw.reshape(rows, -1, 34)
    encoded, _ = rounding.compensate(w[:, idx], blocks[:, order], gram[idx][:, idx])
    return encoded.reshape_as(blocks)[:, order.argsort()].reshape_as(raw)


def encode(baseline, fp16, grams, path, layers):
    with baseline.open("rb") as src, path.open("xb") as dst:
        shutil.copyfileobj(src, dst, 4 << 20)
    writer = GGUFReader(path, mode="r+")
    refs = {t.name: t for t in GGUFReader(fp16).tensors}
    for t in writer.tensors:
        if t.name not in grams:
            continue
        gram = grams[t.name]
        w = torch.tensor(refs[t.name].data, device=gram.device, dtype=torch.float32)
        raw = torch.tensor(t.data, device=gram.device)
        if int(t.name.split(".")[2]) in layers:
            encoded = ordered_gptq(w, raw, gram)
        else:
            encoded, _ = rounding.compensate(w, raw, gram)
        t.data[:] = encoded.cpu().numpy()
    writer.data.flush()


def evaluate(model, val):
    hidden = []

    def capture(module, inputs, result):
        hidden.append(result.lm_hidden[0].clone())

    with model.register_forward_hook(capture):
        _, cells, _ = scale.evaluate(model, val)
    return torch.stack(hidden), cells


def compare(ref, candidate, lengths):
    h, cells = candidate
    err = (h - ref[0]).abs().amax(1) / ref[0].abs().amax(1).clamp_min(1e-12)
    flips = (cells != ref[1]).sum(1)
    return {"flips": [int(x.sum()) for x in flips.split(lengths)], "err": err.tolist()}


# 选层使用过 prefill.npz。只用于复现，独立比较见留出集。
ORDERED_LAYERS = frozenset({1, 2, 3, 4, 7, 9, 12, 13, 14, 18, 19, 22})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--variant", choices=("a11", "a12"), required=True)
    args = parser.parse_args()
    baseline, fp16 = scale.mat19_inputs()
    reader = GGUFReader(baseline)
    names = scale.mat19_q8_names(reader)
    args.out.mkdir(parents=True, exist_ok=False)
    data = scale.samples(scale.MANIFEST, args.device, validation_count=256)
    ids = {k: [i for i, _ in v] for k, v in data.items()}
    (args.out / "samples.json").write_text(json.dumps(ids, indent=2))
    model = scale.load_model(fp16, args.device)
    grams = rounding.collect_gram(model, data["train"], names)
    val = data["val"]
    ref = evaluate(model, val)
    del model
    path = args.out / "model.gguf"
    layers = ORDERED_LAYERS if args.variant == "a12" else ORDERED_LAYERS - {13}
    encode(baseline, fp16, grams, path, layers)
    del grams
    lengths = [int(kw["feat_mask"].sum()) for _, kw in val]
    result = compare(ref, evaluate(scale.load_model(path, args.device), val), lengths)
    (args.out / "val.json").write_text(json.dumps(result, indent=2))
    for label, idx in (("original128", slice(128)), ("extra128", slice(128, None))):
        err = torch.tensor(result["err"][idx])
        print(
            label,
            "flips",
            sum(result["flips"][idx]),
            "positions",
            sum(lengths[idx]),
            "lm_hidden mean",
            float(err.mean()),
            "p95",
            float(err.quantile(0.95)),
            "max",
            float(err.max()),
        )


if __name__ == "__main__":
    main()
