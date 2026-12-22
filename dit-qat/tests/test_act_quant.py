"""激活伪量化（docs/qat-w8a8-plan.md §3.2）：fake_quant_act / STE / FakeQuantLinear 接入 / 训练与验证共用模式。

覆盖：零块、半整数、极值、九列形状与块不跨行、非法输入、STE 梯度、训练前向与诊断模拟逐位一致（tiny 与
真实模型）、冻结 F16 矩阵仍传输入梯度、clear_layout / act_mode_override、train.py 的 act_mode 记录与
基线 / 续训 / 校准兼容检查、ptq_replay 的 --act_mode 与 --dev_eval。
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from dit_qat import apply as A
from dit_qat import ptq_replay, train
from dit_qat.env import W, sha256_file
from dit_qat.fakequant import fake_quant, fake_quant_act, fake_quant_act_ste, fp16_round, q8_0_act_round
from dit_qat.model import build_tiny_locdit, iter_2d_weights
from dit_qat.step_dump import emulate_ggml_act
from tiny_workspace import make_tiny_workspace


def _inputs(bs: int = 3, seed: int = 0):
    torch.manual_seed(seed)
    x, mu, cond = torch.randn(bs, 64, 4), torch.randn(bs, 64), torch.randn(bs, 64, 4)
    t, dt, w = torch.rand(bs), torch.zeros(bs), torch.full((bs,), W)
    return x, mu, t, cond, dt, w


# ---------------- fake_quant_act 单元 ----------------


def test_q8_act_zero_block_outputs_zero():
    x = torch.zeros(2, 9, 128)
    x[0, 0, :32] = -0.0  # 全 −0.0 块：amax = 0 → 倒数按 0，输出零（符号无关，数值相等）
    out = fake_quant_act(x, "q8_0")
    assert out.shape == x.shape and torch.equal(out, torch.zeros_like(out))


def test_q8_act_half_integer_rounds_to_even():
    x = torch.zeros(1, 32)
    x[0, :6] = torch.tensor([0.5, 1.5, 2.5, -0.5, -2.5, 127.0])  # amax = 127 → d = 1，q = round(x)
    x[0, 6] = 63.5
    out = fake_quant_act(x, "q8_0")
    assert out[0, :7].tolist() == [0.0, 2.0, 2.0, -0.0, -2.0, 127.0, 64.0]
    assert torch.equal(out, q8_0_act_round(x))


def test_q8_act_extremes_match_device_behaviour():
    big = torch.full((1, 32), 1e8)
    big[0, 0] = 2e8  # amax = 2e8：d = fp16(2e8/127) 溢出为 inf，与设备 F16 尺度溢出一致
    out = fake_quant_act(big, "q8_0")
    assert not torch.isfinite(out).all()
    tiny = torch.full((1, 32), 1e-10)  # d = fp16(7.9e-13) 落入 F16 次正规区以下 → 0，输出全零
    assert torch.equal(fake_quant_act(tiny, "q8_0"), torch.zeros_like(tiny))
    assert fp16_round(torch.tensor([2e8 / 127])).isinf() and fp16_round(torch.tensor([1e-10 / 127])) == 0


def test_q8_act_blocks_along_last_dim_only():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 9, 128, generator=g) * 0.1
    x[0, 0, 0] = 100.0  # 只有 [0, 0, :32] 这一块受尖峰影响
    out = fake_quant_act(x, "q8_0")
    assert torch.equal(out[1], fake_quant_act(x[1], "q8_0")), "尖峰不得影响其他行"
    assert torch.equal(out[0, 1:], fake_quant_act(x[0, 1:], "q8_0")), "尖峰不得影响同行的其他位置"
    assert torch.equal(out[0, 0, 32:], fake_quant_act(x[0, 0, 32:], "q8_0")), "块沿最后一维切分，不跨块"
    assert not torch.equal(out[0, 0, :32], x[0, 0, :32]), "尖峰所在块的其余元素被压到不足一格，输出须改变"


@pytest.mark.parametrize("inner", [128, 256, 1024, 4096])
def test_q8_act_nine_column_shapes(inner):
    x = torch.randn(256, 9, inner)
    out = fake_quant_act(x, "q8_0")
    assert out.shape == x.shape and torch.isfinite(out).all()
    assert torch.equal(out, fake_quant_act(x.reshape(-1, inner), "q8_0").reshape(x.shape)), "分块只看最后一维"


def test_f16_target_only_rounds_no_block_constraint():
    x = torch.randn(2, 9, 33)
    assert torch.equal(fake_quant_act(x, "f16"), fp16_round(x))


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError, match="激活最后一维"):
        fake_quant_act(torch.randn(2, 33), "q8_0")
    with pytest.raises(ValueError, match="激活最后一维"):
        fake_quant_act(torch.tensor(1.0), "q8_0")
    with pytest.raises(ValueError, match="未知目标类型"):
        fake_quant_act(torch.randn(2, 32), "int8")
    with pytest.raises(TypeError, match="float32"):
        fake_quant_act(torch.randn(2, 32, dtype=torch.float64), "q8_0")
    with pytest.raises(TypeError, match="float32"):
        fake_quant_act(np.zeros((2, 32), dtype=np.float32), "q8_0")
    bad = torch.randn(2, 32)
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="非有限值"):
        fake_quant_act(bad, "q8_0", validate=True)
    with pytest.raises(ValueError, match="非有限值"):
        fake_quant_act(bad, "f16", validate=True)
    assert not torch.isfinite(fake_quant_act(bad, "q8_0")).all(), "validate=False 时热路径不检查，由损失有限性兜底"


@pytest.mark.parametrize("target", ["q8_0", "f16"])
def test_act_ste_forward_bitwise_and_identity_grad(target):
    x = torch.randn(4, 9, 128, requires_grad=True)
    y = fake_quant_act_ste(x, target)
    assert torch.equal(y.detach(), fake_quant_act(x.detach(), target))
    assert y.requires_grad and y.grad_fn is not None
    (y * torch.arange(y.numel(), dtype=torch.float32).reshape(y.shape)).sum().backward()
    assert torch.equal(x.grad, torch.arange(y.numel(), dtype=torch.float32).reshape(y.shape)), "反向须对输入恒等"


# ---------------- 模块级：FakeQuantLinear 接入 ----------------


def _pair(layout: str):
    torch.manual_seed(1)
    base = build_tiny_locdit()
    return copy.deepcopy(base), base


def test_act_mode_forward_equals_diagnostic_emulation():
    """训练前向（act_mode="ggml"）须与帧 13 归因用的诊断模拟 emulate_ggml_act 逐位一致。"""
    for layout in ("A", "P", "M"):
        trained, ref = _pair(layout)
        A.apply_layout(trained, layout, ste=True, act_mode="ggml")
        report = A.apply_layout(ref, layout, ste=False)
        assert report.act_mode == "none"
        emulate_ggml_act(ref, report.targets)
        with torch.no_grad():
            assert torch.equal(trained(*_inputs()), ref(*_inputs())), layout


def test_act_mode_none_unchanged_and_ggml_differs():
    est, _ = _pair("A")
    A.apply_layout(est, "A", ste=False, act_mode="none")
    x, mu, t, cond, dt, w = _inputs()
    with torch.no_grad():
        y_none = est(x, mu, t, cond, dt, w)
        for name in ("in_proj", "decoder.layers.1.self_attn.q_proj", "decoder.layers.0.mlp.down_proj"):
            m = dict(est.named_modules())[name]
            xx = torch.randn(5, 64) if name == "in_proj" else torch.randn(5, m.in_features)
            assert torch.equal(m(xx), F.linear(xx, fake_quant(m.weight, m._fq_target), m.bias)), name
    with A.act_mode_override(est, "ggml"), torch.no_grad():
        y_ggml = est(x, mu, t, cond, dt, w)
    with torch.no_grad():
        assert torch.equal(est(x, mu, t, cond, dt, w), y_none), "override 退出后须恢复"
    assert not torch.equal(y_ggml, y_none), "含激活伪量化的前向须与仅权重不同"
    direct, _ = _pair("A")
    A.apply_layout(direct, "A", ste=False, act_mode="ggml")
    with torch.no_grad():
        assert torch.equal(direct(x, mu, t, cond, dt, w), y_ggml)


def test_act_mode_grads_flow_to_trainable_and_through_frozen_f16():
    est, _ = _pair("A")
    report = A.apply_layout(est, "A", ste=True, act_mode="ggml")
    x, mu, t, cond, dt, w = _inputs()
    x.requires_grad_(True)
    out = est(x, mu, t, cond, dt, w)
    out.square().mean().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0, "输入梯度须穿过冻结的 F16 in_proj"
    for n, p in est.named_parameters():
        if n in report.trainable:
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, n
        else:
            assert p.grad is None, n


def test_clear_layout_and_invalid_mode():
    est, _ = _pair("P")
    A.apply_layout(est, "P", ste=True, act_mode="ggml")
    assert all(m._fq_act == "ggml" for m in iter_2d_weights(est).values())
    A.clear_layout(est)
    assert all(type(m) is torch.nn.Linear and "_fq_act" not in m.__dict__ for m in iter_2d_weights(est).values())
    with pytest.raises(ValueError, match="未知激活模式"):
        A.apply_layout(est, "P", ste=True, act_mode="int8")
    with pytest.raises(ValueError, match="未知激活模式"), A.act_mode_override(est, "bogus"):
        pass


# ---------------- 训练集成（tiny） ----------------


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    return make_tiny_workspace(tmp_path_factory.mktemp("tiny_act"))


def base_args(ws) -> list[str]:
    return [
        "--layout", "A", "--device", "cpu", "--num_workers", "0", "--num_threads", "2",
        "--batch_size", "4", "--num_iters", "6", "--traj_start", "3", "--lambda_traj", "0.05",
        "--val_every", "3", "--val_batches", "2", "--step0_batches", "2", "--step0_batch_size", "4",
        "--warmup_steps", "2", "--log_interval", "1", "--ckpt_interval", "1", "--warmup_skip", "1",
        "--pretrained_dir", str(ws.pretrained), "--ckpt", str(ws.ckpt),
        "--lmdb_dir", str(ws.lmdb), "--dev_lmdb_dir", str(ws.dev_lmdb),
    ]


def _run(ws, path, *extra: str) -> int:
    return train.main([*base_args(ws), "--save_path", str(path), *extra])


def test_train_act_mode_records_and_alt(ws, tmp_path):
    run = tmp_path / "ggml"
    assert _run(ws, run, "--act_mode", "ggml") == train.EXIT_OK
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["act_mode"] == "ggml" and manifest["step0_lv"]["act_mode"] == "ggml"
    latest = torch.load(run / "latest.pt", weights_only=False)
    assert latest["act_mode"] == "ggml" and latest["step0_lv"]["act_mode"] == "ggml"
    assert json.loads((run / "ltraj_bounds.json").read_text())["act_mode"] == "ggml"
    history = json.loads((run / "val_history.json").read_text())
    assert [h["step"] for h in history] == [0, 3, 6]
    for h in history:
        assert h["act_mode"] == "ggml" and set(h) >= {"terminal", "per_step", "lv_on_grid", "vel_on_traj", "alt"}
        alt = h["alt"]
        assert alt["act_mode"] == "none" and alt["n_valid"] == h["n_valid"] and len(alt["per_step"]) == 10
        assert set(alt["terminal"]) == set(h["terminal"]) and "lv_on_grid" not in alt
        assert 0 < alt["terminal"]["cos_p1"] <= 1 and alt["terminal"]["cos_p1"] != h["terminal"]["cos_p1"]
    best = json.loads((run / "best" / "val.json").read_text())
    assert best["act_mode"] == "ggml" and "alt" in best
    # 含激活路径的终点误差整体大于仅权重路径（tiny 随机权重亦应如此）
    assert history[0]["terminal"]["cos_p1"] < history[0]["alt"]["terminal"]["cos_p1"]


def test_train_weight_only_alt_is_ggml(ws, tmp_path):
    run = tmp_path / "none"
    assert _run(ws, run) == train.EXIT_OK
    history = json.loads((run / "val_history.json").read_text())
    assert all(h["act_mode"] == "none" and h["alt"]["act_mode"] == "ggml" for h in history)
    assert json.loads((run / "manifest.json").read_text())["act_mode"] == "none"


def test_select_by_alt_path(ws, tmp_path):
    """--select_path alt：best/ 按另一条激活路径（含激活）的终点 p1 选模，键值取自 alt；续训改路径须拒绝。"""
    from dit_qat.metrics import selection_key

    run = tmp_path / "sel"
    assert _run(ws, run, "--select_path", "alt", "--traj_start", "6", "--stop_after", "3") == train.EXIT_OK
    history = json.loads((run / "val_history.json").read_text())
    assert [h["step"] for h in history] == [0, 3] and all(h["selected_by"] == "alt" for h in history)
    best_alt = min(history, key=lambda h: selection_key(h["alt"]))
    latest = torch.load(run / "latest.pt", weights_only=False)
    assert latest["best"]["step"] == best_alt["step"]
    assert latest["best"]["key"] == selection_key(best_alt["alt"])
    assert latest["best"]["key"] != selection_key(best_alt), "键须来自 alt 而非训练路径"
    assert json.loads((run / "best" / "val.json").read_text())["step"] == best_alt["step"]
    ref = tmp_path / "ref_train"
    assert _run(ws, ref, "--traj_start", "6", "--stop_after", "3") == train.EXIT_OK
    ref_hist = json.loads((ref / "val_history.json").read_text())
    assert all(h["selected_by"] == "train" for h in ref_hist)
    assert torch.load(ref / "latest.pt", weights_only=False)["best"]["key"] == selection_key(
        min(ref_hist, key=selection_key)
    )
    assert _run(ws, run, "--traj_start", "6", "--select_path", "train") == train.EXIT_PREFLIGHT
    assert _run(ws, run, "--traj_start", "6", "--select_path", "alt") == train.EXIT_OK  # 幂等续训到 6 步


def test_step0_baseline_act_mode_mismatch(ws, tmp_path):
    """基线的激活模式须与训练一致：none ↔ ggml 交叉使用都在预检退出 4，一致时通过；
    无 act_mode 字段的旧基线视为 none（只能配 none 训练）。"""
    common = ("--max_steps", "2", "--traj_start", "1", "--stop_after", "1")
    bases = {}
    for mode in ("ggml", "none"):
        ref = tmp_path / f"ref_{mode}"
        assert _run(ws, ref, "--act_mode", mode, *common) == 0
        bases[mode] = json.loads((ref / "manifest.json").read_text())["step0_lv"]
        assert bases[mode]["act_mode"] == mode
    assert bases["ggml"]["lv"] > bases["none"]["lv"] > 0
    assert bases["ggml"]["batch_sha256"] == bases["none"]["batch_sha256"]

    def path(name, d):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(d))
        return str(p)

    gate = ("--max_steps", "2", "--traj_start", "1")
    assert _run(ws, tmp_path / "ok_g", *gate, "--act_mode", "ggml", "--step0_baseline", path("g", bases["ggml"])) == 0
    assert _run(ws, tmp_path / "ok_n", *gate, "--step0_baseline", path("n", bases["none"])) == 0
    # 交叉：字段不符 → 退出 4（即使 Lv 恰好接近也拦）
    assert _run(ws, tmp_path / "bad_n", *gate, "--step0_baseline", path("g2", bases["ggml"])) == (
        train.EXIT_PREFLIGHT
    )
    assert _run(ws, tmp_path / "bad_g", *gate, "--act_mode", "ggml", "--step0_baseline", path("n2", bases["none"])) == (
        train.EXIT_PREFLIGHT
    )
    legacy = {k: v for k, v in bases["none"].items() if k != "act_mode"}
    assert _run(ws, tmp_path / "ok_legacy", *gate, "--step0_baseline", path("legacy", legacy)) == 0
    legacy_ggml = ["--act_mode", "ggml", "--step0_baseline", path("legacy2", legacy)]
    assert _run(ws, tmp_path / "bad_legacy", *gate, *legacy_ggml) == train.EXIT_PREFLIGHT


def test_resume_act_mode_mismatch_and_legacy_checkpoint(ws, tmp_path):
    run = tmp_path / "main"
    assert _run(ws, run, "--act_mode", "ggml", "--traj_start", "6", "--stop_after", "2") == train.EXIT_OK
    assert _run(ws, run, "--act_mode", "ggml", "--traj_start", "6", "--stop_after", "2") == train.EXIT_OK  # 幂等
    assert _run(ws, run, "--act_mode", "ggml", "--traj_start", "6", "--stop_after", "0") == train.EXIT_OK
    paused = tmp_path / "paused"
    assert _run(ws, paused, "--act_mode", "ggml", "--traj_start", "6", "--stop_after", "2") == train.EXIT_OK
    assert _run(ws, paused, "--traj_start", "6") == train.EXIT_PREFLIGHT, "续训改 act_mode 须拒绝"
    path = paused / "latest.pt"
    state = torch.load(path, weights_only=False)
    del state["act_mode"]  # 旧检查点：无字段视为 none，只能以 none 续训
    torch.save(state, path)
    assert _run(ws, paused, "--traj_start", "6", "--act_mode", "ggml") == train.EXIT_PREFLIGHT
    assert _run(ws, paused, "--traj_start", "6") == train.EXIT_OK
    assert torch.load(path, weights_only=False)["act_mode"] == "none"


def test_ltraj_bounds_act_mode_mismatch(ws, tmp_path):
    ref = tmp_path / "ref"
    assert _run(ws, ref, "--act_mode", "ggml", "--traj_start", "0", "--stop_after", "1") == train.EXIT_OK
    cal = json.loads((ref / "ltraj_bounds.json").read_text())
    assert cal["act_mode"] == "ggml"
    for v in cal["ltraj"].values():
        v["bound"] = 1e-30

    def path(name, d):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(d))
        return str(p)

    common = ("--traj_start", "0", "--traj_mode", "all")
    assert _run(ws, tmp_path / "w", *common, "--ltraj_bounds", path("bounds_ggml", cal)) == train.EXIT_PREFLIGHT
    # 模式一致 → 上限生效，全窗口 1e-30 连续 3 次越界 → 停训
    assert _run(ws, tmp_path / "g", *common, "--ltraj_bounds", path("bounds_ggml2", cal), "--act_mode", "ggml") == (
        train.EXIT_DIVERGED
    )
    legacy = {k: v for k, v in cal.items() if k != "act_mode"}  # 无字段视为 none
    assert _run(ws, tmp_path / "l", *common, "--ltraj_bounds", path("bounds_legacy", legacy)) == train.EXIT_DIVERGED
    assert _run(
        ws, tmp_path / "lg", *common, "--ltraj_bounds", path("bounds_legacy2", legacy), "--act_mode", "ggml"
    ) == train.EXIT_PREFLIGHT


def test_calib_cli_records_act_mode(ws, tmp_path):
    from dit_qat import calib

    out = tmp_path / "calib.json"
    assert calib.main([
        "--layout", "A", "--act_mode", "ggml", "--out", str(out), "--k_batches", "2", "--batch_size", "4",
        "--device", "cpu", "--num_threads", "2", "--pretrained_dir", str(ws.pretrained), "--ckpt", str(ws.ckpt),
        "--dev_lmdb_dir", str(ws.dev_lmdb),
    ]) == 0
    assert json.loads(out.read_text())["act_mode"] == "ggml"


# ---------------- ptq_replay：--act_mode 与 --dev_eval ----------------


def tiny_mock(ws, tmp_path):
    g = torch.Generator().manual_seed(3)
    n = 4
    np.savez(
        tmp_path / "mock.npz",
        mu=torch.randn(n, 64, generator=g).numpy(),
        cond=torch.randn(n, 64, 4, generator=g).numpy(),
        x0=torch.randn(n, 64, 4, generator=g).numpy(),
        latent_ref=torch.randn(n, 64, 4, generator=g).numpy(),
        checkpoint_sha256=np.array(sha256_file(ws.ckpt)),
    )
    return tmp_path / "mock.npz"


def test_ptq_replay_act_mode_and_dev_eval(ws, tmp_path, monkeypatch):
    mock = tiny_mock(ws, tmp_path)
    monkeypatch.chdir(tmp_path)
    common = [
        "--layout", "A", "--device", "cpu", "--num_threads", "2", "--mock", str(mock), "--skip_byte_parity",
        "--pretrained_dir", str(ws.pretrained), "--ckpt", str(ws.ckpt), "--dev_lmdb_dir", str(ws.dev_lmdb),
        "--step0_batches", "2", "--step0_batch_size", "4", "--dev_eval_batches", "2",
    ]
    assert ptq_replay.main([*common, "--act_mode", "ggml", "--dev_eval"]) == 0
    assert ptq_replay.main([*common, "--dev_eval"]) == 0
    act, plain = tmp_path / "runs/ptq/A-act", tmp_path / "runs/ptq/A"
    assert (act / "step0_lv.json").exists() and (plain / "step0_lv.json").exists()
    s_act = json.loads((act / "step0_lv.json").read_text())
    s_plain = json.loads((plain / "step0_lv.json").read_text())
    assert s_act["act_mode"] == "ggml" and s_plain["act_mode"] == "none"
    assert s_act["batch_sha256"] == s_plain["batch_sha256"] and s_act["lv"] > s_plain["lv"] > 0
    for d, mode in ((act, "ggml"), (plain, "none")):
        summary = json.loads((d / "summary.json").read_text())
        assert summary["act_mode"] == mode and summary["mock"] == str(mock)
        assert set(summary["dev_eval"]) == {"none", "ggml"}
        dev = json.loads((d / "dev_eval.json").read_text())
        assert set(dev) == {"none", "ggml"} and all(v["act_mode"] == k for k, v in dev.items())
        assert dev["ggml"]["terminal"]["cos_p1"] < dev["none"]["terminal"]["cos_p1"]
        assert "vel_on_traj" in dev["ggml"] and dev["ggml"]["n_valid"] > 0
        assert summary["openloop"]["finite"]
    assert json.loads((act / "summary.json").read_text())["openloop"]["terminal_vs_teacher"]["cos_mean"] < json.loads(
        (plain / "summary.json").read_text()
    )["openloop"]["terminal_vs_teacher"]["cos_mean"]


# ---------------- 真实模型（slow） ----------------


@pytest.mark.slow
@torch.no_grad()
def test_real_model_act_mode_equals_emulation_all_layouts():
    from dit_qat import model

    _, student = model.build_teacher_and_student()
    for layout in ("A", "M", "P"):
        a, b = copy.deepcopy(student), copy.deepcopy(student)
        A.apply_layout(a, layout, ste=False, act_mode="ggml")
        report = A.apply_layout(b, layout, ste=False)
        emulate_ggml_act(b, report.targets)
        torch.manual_seed(0)
        x, mu, cond = torch.randn(2, 64, 4), torch.randn(2, 1024), torch.randn(2, 64, 4)
        t = torch.full((2,), 0.707)
        dt, w = torch.zeros_like(t), torch.full_like(t, W)
        assert torch.equal(a(x, mu, t, cond, dt, w), b(x, mu, t, cond, dt, w)), layout
