#!/usr/bin/env python3
"""Pre-compute DiT conditions for CLONE-scenario distillation, writing the
block-packed v2 format directly (no intermediate per-patch LMDB).

Input manifest rows carry an optional ``ref_audio`` (same-speaker prompt);
packed sequences are then [103, ref, 104, text, 101, target, 102] with loss
mask = target only. Patches whose loss mask is all zero (the ref segment)
are NOT stored -- training only samples loss-carrying patches.

Tensor shapes in ``__meta__.json`` are derived from the teacher config:
``mu (dit_hidden,)``, ``x1`` / ``cond`` ``(feat_dim, patch_size)``, ``mask (1, patch_size)``
(VoxCPM1.5-0.5B: 1024 / (64, 4) / (1, 4)). Input wav must already be at the
AudioVAE sample rate (44.1 kHz for VoxCPM1.5) -- nothing is resampled here,
a mismatch raises instead of silently producing wrong conditions.

Output: <out_dir>/part_00 (block-packed LMDB, one key per 1024-patch block) + __meta__.json.
Resume: estimates complete rows from committed patches and may replay some rows.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from tqdm import tqdm

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DT = torch.bfloat16
SUFFIXES = ("mu", "x1", "cond", "mask")


def pack_block(patches):
    out = []
    for si in range(4):
        stacked = torch.stack([p[si] for p in patches]).detach().cpu().contiguous().to(DT)
        out.append(stacked.view(torch.uint8).numpy().tobytes())
    return b"".join(out)


def resume_prefix(rows, start_patch, vae_fps, patch_size):
    # 只写目标段。清单时长四舍五入到毫秒，按舍入区间上界估算。
    # 宁可高估而重复，也不能低估而跳过尚未写完的行。
    cum = 0
    for i, row in enumerate(rows):
        duration = float(row.get("duration", 0.0))
        if not math.isfinite(duration) or duration <= 0:
            return i, cum
        need = math.ceil((duration + 0.0005) * vae_fps / patch_size)
        if cum + need > start_patch:
            return i, cum
        cum += need
    return len(rows), cum


def check_resume_inputs(args):
    with open(args.manifest, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    inputs = {
        "manifest_sha256": digest,
        "max_samples": args.max_samples,
        "compute_dtype": args.dtype,
        "block": args.block,
        "pretrained_path": str(Path(args.pretrained_path).resolve()),
    }
    root = Path(args.out_dir)
    path = root / "__meta__.json"
    if path.exists():
        old = json.loads(path.read_text())
        for key, value in inputs.items():
            if old.get(key) != value:
                raise SystemExit(f"{path}: {key} 缺失或已变更，请换 --out_dir 重新预计算")
    elif any(root.glob("part_*/data.mdb")):
        raise SystemExit(f"缺少 {path}，请换 --out_dir 重新预计算")
    return inputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained_path", default="/data/models/VoxCPM1.5")
    p.add_argument(
        "--manifest",
        default="/data/datasets/cfg-distill/voxcpm1.5/processed-full-44k/manifests/train.jsonl",
    )
    p.add_argument("--out_dir", required=True, help="LMDB 输出目录（建议放 /data，全集约 130 GB）")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--block", type=int, default=1024)
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    args = p.parse_args()
    inputs = check_resume_inputs(args)

    import lmdb
    import soundfile as sf
    from voxcpm.model import VoxCPMModel
    from voxcpm.training import BatchProcessor
    from voxcpm.training.data import HFVoxCPMDataset

    model = VoxCPMModel.from_local(args.pretrained_path, optimize=False, training=True, device="cuda")
    model.eval()
    if args.dtype == "bfloat16":
        model = model.to(torch.bfloat16)
    model.audio_vae = model.audio_vae.to(torch.float32)
    model = model.to(model.device)
    model.config.dtype = args.dtype

    patch_size = model.patch_size
    feat_dim = model.config.feat_dim
    dit_hidden = model.config.dit_config.hidden_dim
    vae_sr = model.audio_vae.sample_rate
    vae_fps = model.audio_vae.sample_rate / model.audio_vae.hop_length  # 隐变量帧率（VoxCPM1.5 与 0.5B 均为 25 Hz）
    print(
        f"teacher: patch_size={patch_size} feat_dim={feat_dim} dit_hidden={dit_hidden} "
        f"vae_sample_rate={vae_sr} vae_fps={vae_fps}",
        flush=True,
    )

    rows = []
    with open(args.manifest, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if args.max_samples and i >= args.max_samples:
                break
            rows.append(json.loads(line))
    rows.sort(key=lambda r: float(r.get("duration", 0.0)))
    print(f"manifest rows: {len(rows)} (with ref: {sum(1 for r in rows if r.get('ref_audio'))})", flush=True)

    def _read_wav(path):
        # 预计算不重采样：wav 必须已是 AudioVAE 采样率（由 prepare_tts_data.py 保证），
        # 否则 AudioVAE.encode 的断言形同虚设（packer 传入的就是 vae.sample_rate），会静默产出错误条件
        wav, sr = sf.read(path, dtype="float32")
        if sr != vae_sr:
            raise ValueError(f"{path}: {sr} Hz != AudioVAE {vae_sr} Hz, rerun scripts/prepare_tts_data.py")
        return wav, sr

    class _LazyWavDataset(torch.utils.data.Dataset):
        def __init__(self, rows, tokenizer):
            self.rows = rows
            self.text_ids = [tokenizer(r["text"]) for r in rows]

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, idx):
            r = self.rows[idx]
            wav, sr = _read_wav(r["audio"])
            sample = {
                "text_ids": self.text_ids[idx],
                "audio_array": wav,
                "audio_sampling_rate": sr,
                "dataset_id": 0,
                "is_prompt": False,
                "ref_audio_array": HFVoxCPMDataset._SENTINEL,
            }
            if r.get("ref_audio"):
                rwav, rsr = _read_wav(r["ref_audio"])
                if rwav.ndim > 1:
                    rwav = rwav.mean(axis=1)
                sample["ref_audio_array"] = rwav
                sample["ref_audio_sampling_rate"] = rsr
            return sample

        @staticmethod
        def collate_fn(batch):
            return HFVoxCPMDataset.collate_fn(batch)

    out_dir = Path(args.out_dir)
    part_dir = out_dir / "part_00"
    part_dir.mkdir(parents=True, exist_ok=True)

    block = args.block
    # resume: find the highest written block; its end patch index = (gb+1)*block
    start_patch = 0
    env = lmdb.open(str(part_dir), map_size=500 << 30, writemap=False)
    with env.begin() as txn:
        if txn.get(b"__done__"):
            print("already done", flush=True)
            return
        cur = txn.cursor()
        if cur.last():
            k = cur.key()
            if k.startswith(b"blk_"):
                start_patch = (int(k[4:12]) + 1) * block
    if start_patch:
        print(f"resuming from patch {start_patch}", flush=True)
    skipped_rows, cum = resume_prefix(rows, start_patch, vae_fps, patch_size)
    if skipped_rows:
        rows = rows[skipped_rows:]
        print(f"skipped {skipped_rows} rows (~{cum} patches)", flush=True)

    shapes = {
        "mu": [dit_hidden],
        "x1": [feat_dim, patch_size],
        "cond": [feat_dim, patch_size],
        "mask": [1, patch_size],
    }
    with open(out_dir / "__meta__.json", "w") as f:
        json.dump({
            "total_patches": None,  # filled on completion
            **inputs,
            "dtype": "bfloat16",  # 块内存储精度（pack_block 固定 bf16，与 --dtype 的计算精度无关）
            "shapes": shapes,
            "layout": (
                f"[mu(P,{dit_hidden}) | x1(P,{feat_dim},{patch_size}) | "
                f"cond(P,{feat_dim},{patch_size}) | mask(P,1,{patch_size})] bf16 raw bytes"
            ),
            "patch_size": patch_size,
            "sample_rate": vae_sr,
            "source_manifest": args.manifest,
        }, f, indent=2)

    dataset = _LazyWavDataset(rows, model.text_tokenizer)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=_LazyWavDataset.collate_fn,
        drop_last=False,
    )

    batch_processor = BatchProcessor(
        config=model.config, audio_vae=model.audio_vae, dataset_cnt=1, device=model.device,
    )

    txn = env.begin(write=True)
    buffer = []
    n_blocks = 0
    total_patches = start_patch
    n_written = 0
    gb = start_patch // block
    commit_every = 32  # blocks

    def flush(force=False):
        nonlocal buffer, n_blocks, txn, gb, total_patches
        while len(buffer) >= block or (force and buffer):
            take = buffer[:block]
            del buffer[:block]
            blob = pack_block(take)
            txn.put(f"blk_{gb:08d}".encode(), blob)
            txn.put(f"blk_{gb:08d}_n".encode(), str(len(take)).encode())
            gb += 1
            n_blocks += 1
            # 末尾不足一块时与 __done__ 一起提交，续跑时才能按整块计数。
            if n_blocks % commit_every == 0 and not force:
                txn.commit()
                txn = env.begin(write=True)

    pbar = tqdm(loader, desc="precompute/prompt_v2", dynamic_ncols=True)
    for batch in pbar:
        processed = batch_processor(batch)
        with torch.no_grad():
            out = model.compute_dit_conditions(
                processed["text_tokens"], processed["text_mask"],
                processed["audio_feats"], processed["audio_mask"],
                processed["loss_mask"],
            )
        # keep only loss-carrying patches (drops the ref segment, mask all-zero)
        keep = out["mask"].float().sum(dim=(1, 2)) > 0
        for j in torch.nonzero(keep).flatten().tolist():
            buffer.append((out["mu"][j], out["x1"][j], out["cond"][j], out["mask"][j]))
            total_patches += 1
            n_written += 1
        flush()
        if pbar.n % 50 == 0:
            pbar.set_postfix(written=n_written, blocks=gb)

    flush(force=True)
    txn.put(b"__done__", b"1")
    txn.put(b"__part_lo__", b"0")
    txn.put(b"__part_hi__", str(total_patches).encode())
    txn.commit()
    env.sync()
    env.close()

    meta = json.loads((out_dir / "__meta__.json").read_text())
    meta["total_patches"] = total_patches
    (out_dir / "__meta__.json").write_text(json.dumps(meta, indent=2))
    print(f"done: {total_patches} patches in {gb} blocks -> {part_dir}", flush=True)


if __name__ == "__main__":
    main()
