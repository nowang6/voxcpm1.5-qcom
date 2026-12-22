"""tiny 模型 + tiny LMDB 上走通 train.py 全流程：产物、相位切换、预检退出码、续训逐位一致、幂等续训。"""

import json

import pytest
import torch
from dit_qat import export, model, train
from dit_qat.fakequant import fp16_round
from dit_qat.model import build_locdit
from safetensors.torch import load_file, save_file
from tiny_workspace import make_tiny_workspace


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    return make_tiny_workspace(tmp_path_factory.mktemp("tiny_ws"))


def base_args(ws) -> list[str]:
    return [
        "--layout", "P", "--device", "cpu", "--num_workers", "0", "--num_threads", "2",
        "--batch_size", "4", "--num_iters", "8", "--traj_start", "4",
        "--val_every", "4", "--val_batches", "2", "--step0_batches", "2", "--step0_batch_size", "4",
        "--warmup_steps", "2", "--log_interval", "2", "--ckpt_interval", "3", "--warmup_skip", "1",
        "--pretrained_dir", str(ws.pretrained), "--ckpt", str(ws.ckpt),
        "--lmdb_dir", str(ws.lmdb), "--dev_lmdb_dir", str(ws.dev_lmdb),
    ]


def test_train_smoke_run_and_resume_bitwise(ws, tmp_path):
    save_a = tmp_path / "run_a"
    assert train.main(base_args(ws) + ["--save_path", str(save_a)]) == 0
    expected_files = (
        "manifest.json",
        "train.log",
        "latest.pt",
        "val_history.json",
        "step_0000000/model.safetensors",
        "best/val.json",
        "final/model.safetensors",
        "final/val.json",
    )
    for rel in expected_files:
        assert (save_a / rel).exists(), rel
    info = export.verify_export(save_a / "final/model.safetensors", expect_keys=ws.n_keys)
    assert info["dtypes"] == ["torch.float32"]
    log = [json.loads(line) for line in (save_a / "train.log").read_text().splitlines()]
    phases = [r["phase"] for r in log if "phase" in r]
    single_zeros = all(r["ltraj"] == 0.0 for r in log if r.get("phase") == "single")
    assert phases[:2] == ["single", "single"] and "traj" in phases and single_zeros
    assert all(r["ltraj"] > 0 for r in log if r.get("phase") == "traj")
    history = json.loads((save_a / "val_history.json").read_text())
    assert [h["step"] for h in history] == [0, 4, 8] and all("cos_p1" in h["terminal"] for h in history)
    latest = torch.load(save_a / "latest.pt", weights_only=False)
    # tiny 2 层布局 P：只有第 1 层 MLP ×3 为 Q8 目标
    assert latest["step"] == 8 and latest["layout"] == "P" and len(latest["trainable_names"]) == 3
    manifest = json.loads((save_a / "manifest.json").read_text())
    assert manifest["frozen_hash"] == latest["frozen_hash"]
    assert manifest["counts"]["q8_0"] == len(latest["trainable_names"])

    # 冻结参数在训练前后不变：一维为 F16 舍入后的值（随机 FP32 初值非 BF16 来源，舍入非恒等），
    # 冻结的二维 F16 组主权重保持 FP32 原值（前向走缓存，不改 .data）
    est = build_locdit(ws.pretrained)
    ckpt = model.load_checkpoint(est, ws.ckpt, enforce_default_sha=False)
    final = load_file(str(save_a / "final/model.safetensors"))
    frozen = [n for n in final if n not in latest["trainable_names"]]
    assert all(torch.equal(final[n], fp16_round(ckpt[n])) for n in frozen if final[n].ndim == 1)
    assert all(torch.equal(final[n], ckpt[n].float()) for n in frozen if final[n].ndim == 2)
    changed = [n for n in latest["trainable_names"] if not torch.equal(final[n], ckpt[n].float())]
    assert changed, "可训练目标应被更新"

    # 续训逐位一致：5 步暂停 → 恢复到 8 步 == 不中断的 8 步
    save_b = tmp_path / "run_b"
    assert train.main(base_args(ws) + ["--save_path", str(save_b), "--stop_after", "5"]) == 0
    assert not (save_b / "final").exists()
    assert train.main(base_args(ws) + ["--save_path", str(save_b), "--resume", "auto"]) == 0
    fb = load_file(str(save_b / "final/model.safetensors"))
    assert all(torch.equal(final[k], fb[k]) for k in final), "续训结果须与不中断逐位相同"
    hb = json.loads((save_b / "val_history.json").read_text())
    assert [h["step"] for h in hb] == [0, 4, 8] and hb[-1]["terminal"] == history[-1]["terminal"]
    # 幂等续训
    assert train.main(base_args(ws) + ["--save_path", str(save_b), "--resume", "auto"]) == 0
    assert torch.load(save_b / "latest.pt", weights_only=False)["step"] == 8


def test_train_step0_baseline_gate(ws, tmp_path):
    save_c = tmp_path / "run_c"
    assert train.main(base_args(ws) + ["--save_path", str(save_c), "--max_steps", "2", "--traj_start", "1"]) == 0
    manifest = json.loads((save_c / "manifest.json").read_text())
    lv0 = manifest["step0_lv"]["lv"]
    assert lv0 > 0  # 布局 P 的 Q8 目标 ≠ 教师
    # 伪造同数据基线：通过
    good = tmp_path / "step0_good.json"
    good.write_text(json.dumps({**manifest["step0_lv"], "k_batches": 2, "batch_size": 4, "seed": 20260920}))
    save_d = tmp_path / "run_d"
    gate = ["--max_steps", "2", "--traj_start", "1"]
    assert train.main(base_args(ws) + ["--save_path", str(save_d), *gate, "--step0_baseline", str(good)]) == 0
    # 篡改基线 ×2 → 预检失败退出 4；跳过检查 → 0
    bad = tmp_path / "step0_bad.json"
    tampered = {**manifest["step0_lv"], "lv": lv0 * 2, "k_batches": 2, "batch_size": 4, "seed": 20260920}
    bad.write_text(json.dumps(tampered))
    run_e = base_args(ws) + ["--save_path", str(tmp_path / "run_e"), *gate, "--step0_baseline", str(bad)]
    assert train.main(run_e) == train.EXIT_PREFLIGHT
    run_f = base_args(ws) + [
        "--save_path", str(tmp_path / "run_f"), *gate, "--step0_baseline", str(bad), "--skip_step0_check"
    ]
    assert train.main(run_f) == 0


def test_epoch_boundary_and_validation_checkpoint(tmp_path, monkeypatch):
    tiny = make_tiny_workspace(tmp_path, train_patches=19, dev_patches=7)
    args = base_args(tiny) + ["--traj_start", "8", "--ckpt_interval", "4", "--val_batches", "0"]
    full = tmp_path / "full"
    assert train.main(args + ["--save_path", str(full)]) == 0
    expected = torch.load(full / "latest.pt", weights_only=False)
    assert (expected["epoch"], expected["batch_in_epoch"]) == (2, 0)
    assert expected["val_history"][0]["n_valid"] == 7

    run = tmp_path / "interrupted"
    args += ["--save_path", str(run)]
    save = train.save_latest

    def interrupt(*params):
        save(*params)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(train, "save_latest", interrupt)
        with pytest.raises(InterruptedError):
            train.main(args)
    state = torch.load(run / "latest.pt", weights_only=False)
    assert (state["epoch"], state["batch_in_epoch"]) == (1, 0)
    assert state["val_history"] == expected["val_history"][:2]
    assert state["best"]["step"] == json.loads((run / "best/val.json").read_text())["step"]
    assert train.main(args) == 0
    resumed = torch.load(run / "latest.pt", weights_only=False)
    assert resumed["val_history"] == expected["val_history"]
    assert all(torch.equal(v, resumed["model"][k]) for k, v in expected["model"].items())


def test_micro_batch_mask_weighting(ws, tmp_path, monkeypatch):
    compute = train.compute_grads

    def compare(ctx, batch, step, gen):
        batch.mask[:2].zero_()
        batch.mask[2, :, 1:] = 0
        full = compute(ctx, batch, step, gen.clone_state())
        grads = [p.grad.clone() for p in ctx["trainable"]]
        for size in (2, 3):
            ctx["args"].micro_batch = size
            rec = compute(ctx, batch, step, gen.clone_state())
            assert rec["n_skipped"] == full["n_skipped"] == 2
            for key in ("lv", "ltraj", "loss", "ltraj_windows", "grad_norm"):
                assert rec[key] == pytest.approx(full[key], rel=2e-3, abs=1e-10)
            for param, grad in zip(ctx["trainable"], grads, strict=True):
                torch.testing.assert_close(param.grad, grad, atol=1e-7, rtol=2e-3)
        return rec

    monkeypatch.setattr(train, "compute_grads", compare)
    args = base_args(ws) + ["--save_path", str(tmp_path), "--traj_start", "0", "--stop_after", "1"]
    assert train.main(args) == 0


def test_resume_rejects_changed_teacher_or_sampler(ws, tmp_path):
    args = base_args(ws) + ["--save_path", str(tmp_path), "--traj_start", "8"]
    assert train.main(args + ["--stop_after", "2"]) == 0
    path = tmp_path / "latest.pt"
    state = torch.load(path, weights_only=False)
    assert state["ckpt_sha256"] == train.sha256_file(ws.ckpt)
    for option, value in [("--seed", "43"), ("--batch_size", "8")]:
        assert train.main(args + [option, value]) == train.EXIT_PREFLIGHT

    weights = load_file(str(ws.ckpt))
    weights[state["trainable_names"][0]].add_(1)
    other = tmp_path / "other.safetensors"
    save_file(weights, str(other))
    assert train.main(args + ["--ckpt", str(other)]) == train.EXIT_PREFLIGHT
    del state["ckpt_sha256"]
    torch.save(state, path)
    assert train.main(args) == train.EXIT_PREFLIGHT


def test_missing_step0_baseline_fails_preflight(ws, tmp_path):
    args = base_args(ws) + ["--save_path", str(tmp_path), "--step0_baseline", str(tmp_path / "missing.json")]
    assert train.main(args) == train.EXIT_PREFLIGHT
    assert not (tmp_path / "latest.pt").exists()


def test_snapshot_steps(ws, tmp_path):
    run = tmp_path / "run"
    assert train.main(base_args(ws) + ["--save_path", str(run), "--snapshot_steps", "4"]) == 0
    snap = json.loads((run / "step_0000004/val.json").read_text())
    history = json.loads((run / "val_history.json").read_text())
    assert snap["step"] == 4 and snap == history[1]
    export.verify_export(run / "step_0000004/model.safetensors", expect_keys=ws.n_keys)
    assert not (run / "step_0000008").exists()  # 终点只存 final/
    # 须为 --val_every 的倍数、小于总步数（8）且为整数，否则预检失败且不产生 latest.pt
    bad = tmp_path / "bad"
    for spec in ("3", "8", "12", "0", "4,x"):
        assert train.main(base_args(ws) + ["--save_path", str(bad), "--snapshot_steps", spec]) == train.EXIT_PREFLIGHT
    assert not (bad / "latest.pt").exists()
