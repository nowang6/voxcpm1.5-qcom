"""mat19 Base LM Q8_0 尺度对照。只写独立实验副本，不修改 ggml 和默认量化器。"""

import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

import torch
import validate_prefill_q4_0 as qa
from gguf import GGUFReader

# 实验固定在 k12_single_v1，独立于部署默认值。
PREFIX = Path(__file__).resolve().parents[1] / "models/voxcpm1.5-0.5b-cfg-k12_single_v1"
MANIFEST = Path("/data/datasets/cfg-distill/voxcpm1.5/k12-manifest/manifests")


def samples(directory, device, validation_count=32, *, audiovae=None):
    """固定种子抽取互斥的文本和录音，音频部分使用已知真实特征做因果前向。"""
    from lm.tokenizer import build_text_tokenizer
    from tools.extract_prompt_feat import build_vae, extract_prompt_feat

    vae = build_vae(device) if audiovae is None else build_vae(device, audiovae)
    tokenize = build_text_tokenizer()
    rng = random.Random(42)
    seen_text, seen_audio = set(), set()
    result = {}
    for split, count in (("train", 64), ("val", validation_count)):
        if count == 0:
            continue
        rows = (directory / f"{split}.jsonl").read_text().splitlines()
        rng.shuffle(rows)
        items = []
        for line in rows:
            row = json.loads(line)
            text, audio = row["text"].strip(), row["audio"]
            if not 3 <= row["duration"] <= 12 or text in seen_text or audio in seen_audio or not text:
                continue
            seen_text.add(text)
            seen_audio.add(audio)
            feat = extract_prompt_feat(vae, audio, device)
            kw = qa.build_prefill_inputs(tokenize(text), feat, device=device)
            inputs = {k: kw[k] for k in ("text_token", "text_mask", "feat_mask", "feat")}
            items.append((row["uttid"], inputs))
            if len(items) == count:
                break
        if len(items) != count:
            raise ValueError(f"{split} 样本不足")
        result[split] = items
    return result


def load_model(path, device):
    sd, _, _, reader = qa.load_prefill_state_dict(str(path))
    model = qa.build_prefill(sd, qa.lm_config_from_gguf(reader), device, qa.enc_config_from_gguf(reader))
    model.setup_caches(batch_size=1, device=device)
    return model


def collect(model, train, names):
    from functools import partial

    stats = {}

    def observe(key, module, inputs):
        x = inputs[0].flatten(0, -2)
        energy = x.square().sum(0)
        stats[key] = stats.get(key, 0) + energy

    handles = [
        model.base.get_submodule(k.removesuffix(".weight")).register_forward_pre_hook(partial(observe, k))
        for k in names
    ]
    try:
        for _, kw in train:
            model(**kw)
    finally:
        for h in handles:
            h.remove()
    if stats.keys() != set(names):
        raise ValueError("投影激活采集不完整")
    count = sum(kw["feat"].shape[1] for _, kw in train)
    print("calibration positions", count)
    return {k: x / count for k, x in stats.items()}


def search(w, raw, energy):
    """逐块搜索原 scale 左右各 16 个相邻 FP16 值，两组共享同一候选集和误差约束。"""
    if w.ndim != 2 or w.shape[1] % 32 or raw.numel() != w.numel() // 32 * 34 or energy.shape != (w.shape[1],):
        raise ValueError("Q8_0 形状不符")
    if not (torch.isfinite(w).all() and torch.isfinite(energy).all() and (energy >= 0).all()):
        raise ValueError("权重或激活统计非法")
    limit = w.abs().max() * (1 / 254 + 2**-11)
    blocks = w.reshape(len(w), -1, 32)
    importance = energy.reshape(1, -1, 32)
    data = raw.reshape(len(w), -1, 34).contiguous()
    bits = data[..., :2].contiguous().view(torch.int16).int()
    scale = bits.short().view(torch.float16).float()
    codes = data[..., 2:].view(torch.int8).float()
    if not (torch.isfinite(scale).all() and (scale >= 0).all()):
        raise ValueError("原始 Q8_0 尺度非法")

    def scores(err):
        square = err.square()
        return square.sum(-1, keepdim=True), (square * importance).sum(-1, keepdim=True)

    original = scores(blocks - codes * scale)
    best = list(original)
    chosen = [(scale, codes), (scale, codes)]
    for offset in range(-16, 17):
        trial = (bits + offset).clamp(1, 0x7BFF).short().view(torch.float16).float()
        quant = (blocks / trial).round().clamp(-127, 127)
        err = blocks - trial * quant
        ok = err.abs().amax(-1, keepdim=True) <= limit
        for i, cost in enumerate(scores(err)):
            take = ok & (cost < best[i])
            best[i] = torch.where(take, cost, best[i])
            s, q = chosen[i]
            chosen[i] = torch.where(take, trial, s), torch.where(take, quant, q)

    outputs, metrics = [], []
    for s, q in [(scale, codes), *chosen]:
        costs = scores(blocks - s * q)
        metrics.append(torch.stack([c.double().sum() for c in costs]))
        packed = torch.cat((s.half().view(torch.uint8), q.to(torch.int8).view(torch.uint8)), -1)
        outputs.append(packed.reshape(raw.shape))
    return outputs[1:], torch.stack(metrics)


def rewrite(baseline, fp16, stats, out, device):
    paths = [out / x / "model.gguf" for x in ("mse", "activation")]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        with baseline.open("rb") as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst, 4 << 20)
    writers = [GGUFReader(path, mode="r+") for path in paths]
    refs = {t.name: t for t in GGUFReader(fp16).tensors}
    total = torch.zeros((3, 2), dtype=torch.float64, device=device)
    counts = [0, 0]
    elements = 0
    for index, tensor in enumerate(GGUFReader(baseline).tensors):
        key = tensor.name
        if key not in stats:
            continue
        w = torch.tensor(refs[key].data, dtype=torch.float32, device=device)
        raw = torch.tensor(tensor.data, device=device)
        packed, metrics = search(w, raw, stats[key])
        total += metrics
        elements += w.numel()
        for i, writer in enumerate(writers):
            dst = writer.tensors[index]
            if dst.name != key:
                raise ValueError("GGUF 张量顺序不一致")
            arr = packed[i].cpu().numpy()
            counts[i] += int((arr.reshape(-1, 34) != tensor.data.reshape(-1, 34)).any(1).sum())
            dst.data[:] = arr
    for writer in writers:
        writer.data.flush()
    print("weights", elements, "changed blocks", counts, "losses", (total / elements).tolist())
    return paths


def evaluate(model, val):
    cells = []

    def capture(module, inputs):
        cells.append(inputs[0].detach())

    outputs = []
    with model.base.fsq_layer.out_proj.register_forward_pre_hook(capture):
        for _, kw in val:
            result = model(**kw)
            audio = kw["feat_mask"].bool()
            outputs.append((result.enc_outputs_raw[audio], cells.pop()[audio], result.residual_outputs[audio]))
    return tuple(torch.cat(x) for x in zip(*outputs, strict=True))


FP16_SHA256 = "be7eaff41a40445d2967d32544237626a1c15ab7dd41b15be84bccf5a397fbc8"
MAT19_SHA256 = "9ae80f0c9847485b12e7aec86f14483d63c9c2a54893a461a941b3c9c4c9419a"


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_weight(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"实验权重不匹配 {path}")


def mat19_inputs():
    baseline = Path(f"{PREFIX}-dit_fsq_mat19.gguf")
    fp16 = Path(f"{PREFIX}-fp16.gguf")
    check_weight(fp16, FP16_SHA256)
    check_weight(baseline, MAT19_SHA256)
    return baseline, fp16


def mat19_q8_names(reader):
    qa.checked_f16_groups(reader)
    names = [t.name for t in reader.tensors if t.name.startswith("base_lm.layers.") and t.tensor_type.name == "Q8_0"]
    if len(set(names)) != 149 or len(names) != 149:
        raise ValueError("需要 mat19 的 149 个 Q8_0 投影")
    return names


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    baseline, fp16 = mat19_inputs()
    if any((args.out / name).exists() for name in ("samples.json", "mse/model.gguf", "activation/model.gguf")):
        raise FileExistsError("请指定新的实验目录")
    reader = GGUFReader(baseline)
    names = mat19_q8_names(reader)
    data = samples(args.manifest, args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    ids = {k: [i for i, _ in v] for k, v in data.items()}
    (args.out / "samples.json").write_text(json.dumps(ids, indent=2))
    model = load_model(fp16, args.device)
    stats = collect(model, data["train"], names)
    ref = evaluate(model, data["val"])
    del model
    paths = rewrite(baseline, fp16, stats, args.out, args.device)
    per_sample = {}
    lengths = [int(kw["feat_mask"].sum()) for _, kw in data["val"]]
    for label, path in zip(("absmax", "mse", "activation"), [baseline, *paths], strict=True):
        raw, cells, res = evaluate(load_model(path, args.device), data["val"])
        flips = (ref[1] != cells).sum(dim=1)
        per_sample[label] = [int(x.sum()) for x in flips.split(lengths)]
        print(path, "val", cells.numel(), "flips", (ref[1] != cells).sum().item(),
              "raw_mse", (ref[0] - raw).square().mean().item(), "res_mse", (ref[2] - res).square().mean().item())
    (args.out / "val_flips.json").write_text(json.dumps(per_sample, indent=2))


if __name__ == "__main__":
    main()
