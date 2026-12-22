"""LMDB 读取：tmp 内构造的 tiny 块打包 LMDB（含不满末块）、元数据校验、确定性索引与批次切片；
真实 LMDB 存在时核对长度。"""

import json

import numpy as np
import pytest
import torch
from dit_qat import data as D
from dit_qat.env import DEV_LMDB, PRETRAINED_DIR, TRAIN_LMDB
from tiny_workspace import tiny_config, write_tiny_lmdb


@pytest.fixture
def tiny_lmdb(tmp_path):
    root, pretrained = tmp_path / "lmdb", tmp_path / "pretrained"
    root.mkdir()
    pretrained.mkdir()
    (pretrained / "config.json").write_text(json.dumps(tiny_config()))
    vals = write_tiny_lmdb(root, pretrained, n_patches=19, block=8)  # 2 满块 + 1 不满块(3)
    return root, pretrained, vals


def test_meta_and_decode(tiny_lmdb):
    root, pretrained, vals = tiny_lmdb
    ds = D.BlockConditionDataset(root, pretrained)
    assert len(ds) == ds.n_valid == 19 and ds.n_blocks == 3 and ds.total == 19
    assert ds.cum.tolist() == [0, 8, 16, 19]
    mu, x1, cond, mask = ds[18]  # 不满末块
    assert mu.dtype == torch.bfloat16 and mu.shape == (64,) and x1.shape == (64, 4) and mask.shape == (1, 4)
    assert torch.equal(x1.float(), vals["x1"][18].to(torch.bfloat16).float())
    assert torch.equal(mask.float(), vals["mask"][18])
    fp = D.data_fingerprint(ds)
    assert fp["n_valid"] == 19 and len(fp["meta_sha256"]) == 64


def test_meta_errors(tmp_path, tiny_lmdb):
    root, pretrained, _ = tiny_lmdb
    meta = json.loads((root / "__meta__.json").read_text())
    for key, bad in (("dtype", "float16"), ("patch_size", 2), ("total_patches", 0), ("pretrained_path", "/nope")):
        m = dict(meta)
        m[key] = bad
        (root / "__meta__.json").write_text(json.dumps(m))
        with pytest.raises(SystemExit):
            D.BlockConditionDataset(root, pretrained)
    (root / "__meta__.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit):
        D.BlockConditionDataset(tmp_path / "empty", pretrained)


def test_epoch_indices_deterministic_and_loader_slice(tiny_lmdb):
    root, pretrained, vals = tiny_lmdb
    ds = D.BlockConditionDataset(root, pretrained)
    sampler = D.BlockShuffleSampler(ds.cum, seed=42)
    idx0 = D.epoch_indices(sampler, 0)
    idx0b = D.epoch_indices(sampler, 0)
    idx1 = D.epoch_indices(sampler, 1)
    assert np.array_equal(idx0, idx0b) and sorted(idx0.tolist()) == list(range(19)) and not np.array_equal(idx0, idx1)
    # 块聚集：块顺序被打乱，但每块的索引连续出现（分段数 == 块数）
    blocks = idx0 // 8
    assert int((blocks[1:] != blocks[:-1]).sum()) + 1 == 3
    loader = D.make_loader(ds, idx0, batch_size=4, start_batch=2, num_workers=0)
    batches = list(loader)
    assert len(batches) == 2  # 19 → floor(19/4)=4 批，从第 2 批起剩 2 批
    assert torch.equal(batches[0][1].float(), vals["x1"][idx0[8:12]].to(torch.bfloat16).float())
    got = D.load_batches(ds, D.dev_indices(19, 3, 4), 4, "cpu")
    assert len(got) == 3 and got[0].batch_size == 4 and got[2].index == 2
    assert got[0].x1.dtype == torch.float32 and torch.equal(got[0].mask, vals["mask"][:4])
    assert got[0].mask.shape == (4, 1, 4) and got[0].mu.shape == (4, 64)


@pytest.mark.skipif(not (TRAIN_LMDB.exists() and DEV_LMDB.exists()), reason="真实 LMDB 不存在")
def test_real_lmdb_lengths():
    train = D.BlockConditionDataset(TRAIN_LMDB, PRETRAINED_DIR)
    dev = D.BlockConditionDataset(DEV_LMDB, PRETRAINED_DIR)
    assert len(train) == 3_663_405 and train.n_blocks == 3578
    assert len(dev) == 20_152 and dev.n_blocks == 20
    mu, x1, cond, mask = train[123]
    assert mu.shape == (1024,) and x1.shape == (64, 4) and mask.shape == (1, 4)


@pytest.mark.parametrize(("size", "sizes"), [(4, [4, 4, 4, 4, 3]), (32, [19])])
def test_dev_keeps_partial_batch(tiny_lmdb, size, sizes):
    root, pretrained, vals = tiny_lmdb
    ds = D.BlockConditionDataset(root, pretrained)
    batches = D.load_batches(ds, np.arange(len(ds)), size, "cpu")
    assert [b.batch_size for b in batches] == sizes
    assert torch.equal(torch.cat([b.x1 for b in batches]), vals["x1"].bfloat16().float())
