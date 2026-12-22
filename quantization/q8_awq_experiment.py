"""在 mat19 上搜索 AWQ 通道缩放，折叠进 RMSNorm 和共享输入的投影。"""

import argparse
import json
import shutil
import subprocess
from functools import partial
from pathlib import Path

import q8_scale_experiment as scale
import torch
from gguf import GGUFReader

GROUPS = {
    "attn": ("input_layernorm", "self_attn", ("q", "k", "v")),
    "mlp": ("post_attention_layernorm", "mlp", ("gate", "up")),
}


def simulate_q8(w):
    blocks = w.reshape(-1, 32)
    d = blocks.abs().amax(1, keepdim=True) / 127
    x = blocks * d.clamp_min(1e-30).reciprocal()
    # ggml 在写入半精度尺度前使用 roundf，半整数向远离零方向取整。
    floor = x.abs().floor()
    codes = x.sign() * (floor + (x.abs() - floor >= 0.5))
    return (codes * d.half().float()).reshape_as(w)


def fold(norm, weights, s):
    return (norm / s).half().float(), [(w * s).half().float() for w in weights]


class ActivationStats:
    def __init__(self):
        self.count = 0
        self.total = 0
        self.samples = []

    def add(self, x):
        self.total = self.total + x.abs().sum(0)
        # 与拼接全部录音后再取 [::8] 对齐。复制切片，释放原始激活存储。
        self.samples.append(x[-self.count % 8 :: 8].clone())
        self.count += len(x)


def search(x, norm, weights, quantized, *, activity=None):
    if activity is None:
        activity = x.abs().mean(0)
        x = x[::8]
    activity = activity.clamp_min(1e-6)
    energies = [(x @ w.T).square().mean().clamp_min(1e-20) for w in weights]
    losses = []
    candidates = []
    for i in range(11):
        s = activity.pow(i / 10)
        s = s / (s.min() * s.max()).sqrt()
        new_norm, scaled = fold(norm, weights, s)
        ratio = torch.where(norm != 0, new_norm / norm, 0)
        loss = 0
        for w, v, q, energy in zip(weights, scaled, quantized, energies, strict=True):
            folded = (simulate_q8(v) if q else v) * ratio
            loss += (x @ (folded - w).T).square().mean() / energy
        losses.append(loss / len(weights))
        candidates.append(s)
    scores = torch.stack(losses).tolist()
    best = min(range(len(scores)), key=scores.__getitem__)
    return candidates[best], {"alpha": best / 10, "losses": scores}


def calibrate(model, train, names):
    inputs = {}

    def observe(key, module, args):
        inputs.setdefault(key, ActivationStats()).add(args[0].flatten(0, -2))

    groups = {}
    handles = []
    for i, layer in enumerate(model.base.base_lm.layers):
        prefix = f"base_lm.layers.{i}."
        for kind, (norm, branch, projs) in GROUPS.items():
            keys = [prefix + f"{branch}.{p}_proj.weight" for p in projs]
            if not names.intersection(keys):
                continue
            key = prefix + norm + ".weight"
            groups[key] = (kind, keys)
            module = layer.get_submodule(f"{branch}.{projs[0]}_proj")
            handles.append(module.register_forward_pre_hook(partial(observe, key)))
    try:
        for _, kw in train:
            model(**kw)
    finally:
        for handle in handles:
            handle.remove()
    changes = {k: {} for k in GROUPS}
    report = {}
    for key, (kind, keys) in groups.items():
        norm = model.base.get_parameter(key)
        weights = [model.base.get_parameter(k) for k in keys]
        stats = inputs.pop(key)
        s, report[key] = search(
            torch.cat(stats.samples), norm, weights, [k in names for k in keys], activity=stats.total / stats.count
        )
        if report[key]["alpha"]:
            n, ws = fold(norm, weights, s)
            for name, value in zip([key, *keys], [n, *ws], strict=True):
                if not value.isfinite().all():
                    raise ValueError(name)
                changes[kind][name] = value.cpu().half().numpy()
    return changes, report


def export(out, fp16, changes, keep):
    out.mkdir()
    folded = out / "folded.gguf"
    shutil.copyfile(fp16, folded)
    reader = GGUFReader(folded, mode="r+")
    tensors = {t.name: t for t in reader.tensors}
    for key, value in changes.items():
        tensors[key].data[:] = value
    reader.data.flush()
    quantizer = Path(__file__).resolve().parent / "build/quantize"
    with (out / "quantize.log").open("w") as log:
        subprocess.run(
            [
                quantizer,
                "--input",
                folded,
                "--output",
                out / "model.gguf",
                "--type",
                "q4_0",
                "--keep-f16",
                keep,
                "--threads",
                "8",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any((out / k).exists() for k in (*GROUPS, "both", "samples.json")):
        raise FileExistsError("请指定新的实验目录")
    baseline, fp16 = scale.mat19_inputs()
    reader = GGUFReader(baseline)
    names = set(scale.mat19_q8_names(reader))
    keep = reader.fields["quantize.keep_f16"].contents()
    data = scale.samples(scale.MANIFEST, args.device, 128)
    ids = {k: [i for i, _ in v] for k, v in data.items()}
    (out / "samples.json").write_text(json.dumps(ids, indent=2))
    model = scale.load_model(fp16, args.device)
    changes, report = calibrate(model, data["train"], names)
    (out / "search.json").write_text(json.dumps(report, indent=2))
    print("modified tensors", {k: len(v) for k, v in changes.items()})
    ref = scale.evaluate(model, data["val"])
    del model
    lengths = [int(kw["feat_mask"].sum()) for _, kw in data["val"]]
    changes["both"] = changes["attn"] | changes["mlp"]
    for kind, updates in changes.items():
        export(out / kind, fp16, updates, keep)
        for stem in ("model", "folded"):
            path = out / kind / f"{stem}.gguf"
            raw, cells, res = scale.evaluate(scale.load_model(path, args.device), data["val"])
            flips = (ref[1] != cells).sum(dim=1)
            result = {
                "flips": [int(x.sum()) for x in flips.split(lengths)],
                "raw_mse": float((ref[0] - raw).square().mean()),
                "res_mse": float((ref[2] - res).square().mean()),
            }
            path.with_suffix(".json").write_text(json.dumps(result, indent=2))
            print(path, cells.numel(), int(flips.sum()), result["raw_mse"], result["res_mse"])


if __name__ == "__main__":
    main()
