"""固定 mat19 的 Q8_0 尺度，对比 GPTQ 误差反馈与逐列坐标下降。"""
import argparse
import json
import shutil
from functools import partial
from pathlib import Path

import q8_scale_experiment as scale
import torch
from gguf import GGUFReader

# 两轮按层初筛的结果，仅供复现实验。筛选用过主验收录制，不能视为独立验证。
HYBRID_LAYERS = frozenset({0, 3, 6, 7, 8, 9, 10, 13, 15, 17, 20, 21, 23})


def collect_gram(model, train, names):
    """计算每个投影输入的未中心化二阶矩。"""
    grams = {}

    def observe(key, module, inputs):
        x = inputs[0].flatten(0, -2)
        if key not in grams:
            grams[key] = x.T @ x
        else:
            grams[key].addmm_(x.T, x)

    handles = [
        model.base.get_submodule(k.removesuffix(".weight")).register_forward_pre_hook(partial(observe, k))
        for k in names
    ]
    try:
        for _, kw in train:
            model(**kw)
    finally:
        for handle in handles:
            handle.remove()
    if set(grams) != set(names):
        raise ValueError("投影激活采集不完整")
    count = sum(kw["feat"].shape[1] for _, kw in train)
    for gram in grams.values():
        gram.div_(count)
    return grams


def compensate(w, raw, gram, tile=128):
    """原始列序，阻尼为平均对角线的 1%。不满足 L0 上界的元素保留原编码。"""
    rows, n = w.shape
    if n % 32 or gram.shape != (n, n) or raw.numel() != rows * n // 32 * 34 or tile <= 0:
        raise ValueError("Q8_0 形状不符")
    data = raw.reshape(rows, -1, 34)
    scales = data[..., :2].contiguous().view(torch.float16).float().expand(-1, -1, 32).reshape_as(w)
    codes = data[..., 2:].view(torch.int8).reshape_as(w).float()
    if not (torch.isfinite(gram).all() and torch.isfinite(w).all() and torch.isfinite(scales).all()):
        raise ValueError("权重、尺度或二阶矩非有限")
    if (scales < 0).any() or raw.dtype != torch.uint8:
        raise ValueError("需要非负尺度和原始 Q8_0 字节")
    h = gram.clone()
    h.diagonal().add_(h.diagonal().mean().clamp_min(1e-12) * 0.01)
    upper = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    limit = w.abs().max() * (1 / 254 + 2**-11)
    orig = codes * scales
    work = w.clone()
    grad = (orig - w) @ h
    gptq, cd = codes.clone(), codes.clone()

    def choose(value, j):
        s = scales[:, j]
        q = (value / s.clamp_min(1e-12)).round().clamp(-127, 127)
        valid = (s > 0) & ((w[:, j] - q * s).abs() <= limit)
        return torch.where(valid, q, codes[:, j])

    for start in range(0, n, tile):
        end = min(n, start + tile)
        err = torch.empty_like(w[:, start:end])
        delta = torch.empty_like(err)
        for j in range(start, end):
            k = j - start
            s = scales[:, j]
            gptq[:, j] = choose(work[:, j], j)
            err[:, k] = (work[:, j] - gptq[:, j] * s) / upper[j, j]
            # 一轮坐标下降：固定其他列，求连续最优值后投到原整数网格。
            cd[:, j] = choose(orig[:, j] - grad[:, j] / h[j, j], j)
            delta[:, k] = (cd[:, j] - codes[:, j]) * s
            if j + 1 < end:
                work[:, j + 1:end].addr_(err[:, k], upper[j, j + 1:end], alpha=-1)
                grad[:, j + 1:end].addr_(delta[:, k], h[j, j + 1:end])
        if end < n:
            work[:, end:].addmm_(err, upper[start:end, end:], alpha=-1)
            grad[:, end:].addmm_(delta, h[start:end, end:])

    outputs = []
    for q in (gptq, cd):
        packed = data.clone()
        packed[..., 2:] = q.to(torch.int8).view(torch.uint8).reshape(rows, -1, 32)
        outputs.append(packed.reshape_as(raw))
    return outputs


def destinations(key):
    labels = ["gptq", "cd"]
    if key.endswith(".mlp.down_proj.weight"):
        labels.append("down")
    if int(key.split(".")[2]) in HYBRID_LAYERS:
        labels.append("hybrid")
    return labels


def rewrite(baseline, fp16, grams, out, device):
    paths = {key: out / key / "model.gguf" for key in ("gptq", "cd", "down", "hybrid")}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        with baseline.open("rb") as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst, 4 << 20)
    writers = {key: GGUFReader(path, mode="r+") for key, path in paths.items()}
    refs = {t.name: t for t in GGUFReader(fp16).tensors}
    for i, tensor in enumerate(GGUFReader(baseline).tensors):
        key = tensor.name
        if key not in grams:
            continue
        w = torch.tensor(refs[key].data, dtype=torch.float32, device=device)
        raw = torch.tensor(tensor.data, device=device)
        gptq, cd = compensate(w, raw, grams[key])
        for label in destinations(key):
            encoded = cd if label == "cd" else gptq
            dst = writers[label].tensors[i]
            if dst.name != key:
                raise ValueError("GGUF 张量顺序不一致")
            dst.data[:] = encoded.cpu().numpy()
        if key.endswith("down_proj.weight"):
            print("encoded", key, flush=True)
    for writer in writers.values():
        writer.data.flush()
    return paths


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    baseline, fp16 = scale.mat19_inputs()
    reader = GGUFReader(baseline)
    scale.qa.checked_f16_groups(reader)
    names = [t.name for t in reader.tensors if t.name.startswith("base_lm.layers.") and t.tensor_type.name == "Q8_0"]
    if len(names) != 149:
        raise ValueError("需要 mat19 布局")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "samples.json").exists():
        raise FileExistsError("请用空实验目录")
    data = scale.samples(scale.MANIFEST, args.device, validation_count=128)
    ids = {k: [i for i, _ in v] for k, v in data.items()}
    (args.out / "samples.json").write_text(json.dumps(ids, indent=2))
    model = scale.load_model(fp16, args.device)
    grams = collect_gram(model, data["train"], names)
    val = data["val"]
    ref = scale.evaluate(model, val)
    del model
    paths = rewrite(baseline, fp16, grams, args.out, args.device)
    del grams
    paths.update(absmax=baseline, lm10=Path(f"{scale.PREFIX}-dit_fsq_lm10.gguf"))
    lengths = [int(kw["feat_mask"].sum()) for _, kw in val]
    split = sum(lengths[:32])
    per_sample = {}
    for label, path in paths.items():
        raw, cells, res = scale.evaluate(scale.load_model(path, args.device), val)
        flips = (ref[1] != cells).sum(dim=1)
        per_sample[label] = [int(x.sum()) for x in flips.split(lengths)]
        for name, idx in (("val32", slice(split)), ("extra96", slice(split, None))):
            print(label, name, cells[idx].numel(), "flips", flips[idx].sum().item(),
                  "raw_mse", (ref[0][idx] - raw[idx]).square().mean().item(),
                  "res_mse", (ref[2][idx] - res[idx]).square().mean().item())
    (args.out / "val_flips.json").write_text(json.dumps(per_sample, indent=2))


if __name__ == "__main__":
    main()
