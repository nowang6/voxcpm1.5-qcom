"""LMDB 条件数据读取（移植自 cfg-distill/scripts/train_voxcpm_distill.py:41-194）与确定性索引。

块打包 v2 LMDB 由 cfg-distill/scripts/precompute_dit_conditions.py 产出：每 1024 个连续 patch 打成
一个 key 的裸 bf16 字节 [mu(P,1024) | x1(P,64,4) | cond(P,64,4) | mask(P,1,4)]。
本文件保持 BlockConditionDataset / BlockShuffleSampler / collate_fn 与来源逐行同义，只增加：
Batch（FP32、已在设备上）、epoch_indices（确定性全局索引序列，用于 O(1) 恢复采样位置）、
make_loader(start_batch)、dev_batches（顺序前 k 批，供第零步基线与开发集评估）、data_fingerprint。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .env import PRETRAINED_DIR, sha256_file

SUFFIXES = ("mu", "x1", "cond", "mask")


def validate_lmdb_meta(root: Path, pretrained_path: Path = PRETRAINED_DIR) -> dict:
    path = root / "__meta__.json"
    if not path.is_file():
        raise SystemExit(f"缺少 {path}，请重新预计算")
    meta = json.loads(path.read_text())
    cfg = json.loads((pretrained_path / "config.json").read_text())
    patch, feat = cfg["patch_size"], cfg["feat_dim"]
    expected = {
        "patch_size": patch,
        "sample_rate": cfg["audio_vae_config"]["sample_rate"],
        "dtype": "bfloat16",
        "shapes": {
            "mu": [cfg["dit_config"]["hidden_dim"]],
            "x1": [feat, patch],
            "cond": [feat, patch],
            "mask": [1, patch],
        },
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise SystemExit(f"{path}: {key}={meta.get(key)!r}，预期 {value!r}，请重新预计算")
    teacher = meta.get("pretrained_path")
    if not teacher or Path(teacher).resolve() != pretrained_path.resolve():
        raise SystemExit(f"{path}: pretrained_path={teacher!r} 与 {pretrained_path} 不符")
    if not meta.get("total_patches") or not meta.get("block"):
        raise SystemExit(f"{path}: 预计算未完成或为空")
    return meta


class BlockConditionDataset(Dataset):
    """每读一个块服务 block 个样本；每个 worker 缓存最近一个块。"""

    def __init__(self, root: str | Path, pretrained_path: Path = PRETRAINED_DIR):
        import lmdb

        root = Path(root)
        self.root = root
        self.meta = validate_lmdb_meta(root, pretrained_path)
        self.block = self.meta["block"]
        self.total = self.meta["total_patches"]
        self.shapes = {k: tuple(self.meta["shapes"][k]) for k in SUFFIXES}

        self.parts = []
        for part_dir in sorted(root.glob("part_*")):
            env = lmdb.open(str(part_dir), readonly=True, lock=False, readahead=False)
            with env.begin() as txn:
                lo = int(txn.get(b"__part_lo__").decode())
                hi = int(txn.get(b"__part_hi__").decode())
                assert txn.get(b"__done__") == b"1", f"{part_dir} incomplete"
                raw = txn.get(b"__key_off__")
                key_off = int(raw.decode()) if raw else 0
            self.parts.append((lo, hi, env, key_off))

        self.n_blocks = (self.total + self.block - 1) // self.block
        self._env_of_block = []
        for b in range(self.n_blocks):
            pid = b * self.block
            for lo, hi, env, key_off in self.parts:
                if lo <= pid < hi:
                    self._env_of_block.append((env, key_off))
                    break
        # 每块实际 patch 数（_n sidecar）→ 前缀和；只有各 part 末块可能不满。
        counts = [self.block] * self.n_blocks
        for lo, hi, env, key_off in self.parts:
            n_local = (hi - lo + self.block - 1) // self.block
            with env.begin() as txn:
                last_n = int(txn.get(f"blk_{n_local - 1:08d}_n".encode()).decode())
            assert (n_local - 1) * self.block + last_n == hi - lo, (key_off, n_local, last_n, hi - lo)
            counts[key_off + n_local - 1] = last_n
        self.cum = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        assert int(self.cum[-1]) <= self.total, (int(self.cum[-1]), self.total)
        self.n_valid = int(self.cum[-1])  # 真实数据量；meta total 因末块对齐可能虚高
        self._cache_key = None
        self._cache = None

    def __len__(self) -> int:
        return self.n_valid

    def _load_block(self, b: int) -> dict[str, torch.Tensor]:
        if self._cache_key == b:
            return self._cache
        env, key_off = self._env_of_block[b]
        key = f"blk_{b - key_off:08d}".encode()
        with env.begin() as txn:
            blob = txn.get(key)
            n = int(txn.get(key + b"_n").decode())
        segs, off = {}, 0
        for name, shape in self.shapes.items():
            cnt = n * math.prod(shape)
            seg = torch.frombuffer(bytearray(blob[off : off + cnt * 2]), dtype=torch.bfloat16)
            segs[name] = seg.reshape(n, *shape)
            off += cnt * 2
        self._cache_key = b
        self._cache = segs
        return segs

    def __getitem__(self, idx: int):
        b = int(np.searchsorted(self.cum, idx, side="right")) - 1
        off = int(idx - self.cum[b])
        segs = self._load_block(b)
        return segs["mu"][off], segs["x1"][off], segs["cond"][off], segs["mask"][off]


class BlockShuffleSampler(Sampler):
    """块间乱序 + 块内乱序：全局随机性的同时保持按块聚集的局部访问。"""

    def __init__(self, cum, seed: int):
        self.cum = np.asarray(cum, dtype=np.int64)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        for b in torch.randperm(len(self.cum) - 1, generator=g).tolist():
            lo, hi = int(self.cum[b]), int(self.cum[b + 1])
            offs = torch.randperm(hi - lo, generator=g).tolist()
            for o in offs:
                yield lo + o

    def __len__(self) -> int:
        return int(self.cum[-1])


def collate_fn(batch):
    mu, x1, cond, mask = zip(*batch, strict=False)
    return torch.stack(mu), torch.stack(x1), torch.stack(cond), torch.stack(mask)


@dataclass(frozen=True)
class Batch:
    mu: torch.Tensor  # (B, 1024)
    x1: torch.Tensor  # (B, 64, T)
    cond: torch.Tensor  # (B, 64, T)
    mask: torch.Tensor  # (B, 1, T)
    index: int  # 批次序号（训练：本 epoch 内；开发集：全局顺序）

    @property
    def batch_size(self) -> int:
        return self.mu.shape[0]

    def to(self, device) -> Batch:
        return Batch(*(t.to(device, non_blocking=True) for t in (self.mu, self.x1, self.cond, self.mask)), self.index)


def batch_to_fp32(tensors, device, index: int = 0) -> Batch:
    """BF16 → FP32 并搬到设备（QAT 全程 FP32，不用 autocast）。"""
    mu, x1, cond, mask = (t.to(device, dtype=torch.float32, non_blocking=True) for t in tensors)
    return Batch(mu, x1, cond, mask, index)


def epoch_indices(sampler: BlockShuffleSampler, epoch: int) -> np.ndarray:
    """该 epoch 的确定性全局索引序列（约 1～2 s 生成 366 万项），供 O(1) 跳到任意批次。"""
    sampler.set_epoch(epoch)
    return np.fromiter(iter(sampler), dtype=np.int64, count=len(sampler))


def make_loader(
    ds: Dataset, indices: np.ndarray, batch_size: int, *,
    start_batch: int = 0, num_workers: int = 4, drop_last: bool = True,
) -> DataLoader:
    use_cuda = torch.cuda.is_available()
    return DataLoader(
        ds,
        batch_size=batch_size,
        sampler=indices[start_batch * batch_size :].tolist(),
        drop_last=drop_last,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=num_workers > 0,
    )


def dev_indices(n_patches: int, k_batches: int, batch_size: int) -> np.ndarray:
    return np.arange(min(n_patches, k_batches * batch_size), dtype=np.int64)


def load_batches(ds: Dataset, indices: np.ndarray, batch_size: int, device, *, num_workers: int = 0) -> list[Batch]:
    """按给定顺序切批并全部读到设备（开发集 20,152 patch 约 60 MB，可常驻）。"""
    loader = make_loader(ds, indices, batch_size, num_workers=num_workers, drop_last=False)
    return [batch_to_fp32(t, device, i) for i, t in enumerate(loader)]


def data_fingerprint(ds: BlockConditionDataset) -> dict:
    return {
        "root": str(ds.root),
        "total": int(ds.total),
        "n_valid": int(ds.n_valid),
        "n_blocks": int(ds.n_blocks),
        "block": int(ds.block),
        "meta_sha256": sha256_file(ds.root / "__meta__.json"),
    }
