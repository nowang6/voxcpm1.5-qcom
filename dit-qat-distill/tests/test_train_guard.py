"""训练保护（docs/training-P-lr1e-6-degradation.md §5.1）、F1 块尺度约束（§5.2）与编码统计（§3.5）的测试。"""

import json
import math

import pytest
import torch
from dit_qat import calib, encode_stats, scalefix, train
from dit_qat.apply import apply_layout
from dit_qat.fakequant import fp16_round, quantize_q8_0
from dit_qat.model import build_locdit, iter_2d_weights, load_checkpoint
from dit_qat.train import EXIT_DIVERGED, EXIT_OK, EXIT_PREFLIGHT, check_record
from tiny_workspace import make_tiny_workspace


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    return make_tiny_workspace(tmp_path_factory.mktemp("tiny_guard"))


def base_args(ws) -> list[str]:
    return [
        "--layout", "P", "--device", "cpu", "--num_workers", "0", "--num_threads", "2",
        "--batch_size", "4", "--num_iters", "8", "--traj_start", "4",
        "--val_every", "4", "--val_batches", "2", "--step0_batches", "2", "--step0_batch_size", "4",
        "--warmup_steps", "2", "--log_interval", "1", "--ckpt_interval", "1", "--warmup_skip", "1",
        "--pretrained_dir", str(ws.pretrained), "--ckpt", str(ws.ckpt),
        "--lmdb_dir", str(ws.lmdb), "--dev_lmdb_dir", str(ws.dev_lmdb),
    ]


def _ctx(strikes_max=3, bounds=None):
    return {
        "guard": {
            "lv_hits": 0, "ltraj_hits": 0, "strikes": {}, "strikes_max": strikes_max,
            "ltraj_bounds": bounds, "ltraj_mult": 10.0, "ltraj_source": None,
        },
        "step0_lv": {"lv": 8.22e-5},
        "first_lv": 6.857e-5,
    }


def _rec(lv, ltraj=0.0, windows=None, gnorm=0.05):
    windows = windows or {}
    return {
        "lv": lv, "ltraj": ltraj, "grad_norm": gnorm, "loss": lv + ltraj,
        "ltraj_windows": windows, "phase": "traj" if windows else "single",
    }


# ---------------- check_record 单元 ----------------


def test_exit_batch_no_longer_trips():
    """runs/P 退出批次：Lv=6.857e-5、Ltraj=1.194e-3（10:0 窗口），联合损失 1.263e-3 曾超过单步上限 9.346e-4。"""
    ctx = _ctx(bounds={"10:0": 1.2e-2})  # 校准上限 ≈ 10 × PTQ 该窗口最大值
    assert check_record(ctx, _rec(6.857e-5, 1.194e-3, {"10:0": 1.194e-3})) is None
    assert ctx["guard"]["strikes"] == {"10:0": 0} and ctx["guard"]["ltraj_hits"] == 0
    assert ctx["guard"]["lv_hits"] == 0
    assert 10 * max(8.22e-5, 6.857e-5) < 6.857e-5 + 1.194e-3, "旧口径下该批确实会误报"


def test_lv_limit_checks_lv_only():
    ctx = _ctx(bounds={"10:0": 1.0})
    reason = check_record(ctx, _rec(2.0, 50.0, {"10:0": 50.0}))  # Ltraj 在上限内，Lv 越界
    assert reason is not None and reason.startswith("Lv=")
    assert ctx["guard"]["lv_hits"] == 1 and ctx["guard"]["strikes"] == {}


def test_nonfinite_stops_immediately():
    bad_records = (_rec(float("nan")), _rec(1e-4, gnorm=float("inf")), _rec(1e-4, 1e-3, {"2:0": float("nan")}))
    for bad in bad_records:
        assert check_record(_ctx(bounds={"2:0": 1.0}), bad) == "非有限值"


def test_strikes_consecutive_reset_and_interleaved():
    ctx = _ctx(strikes_max=3, bounds={"2:0": 1.0, "4:0": 1.0})
    assert check_record(ctx, _rec(1e-4, 2.0, {"2:0": 2.0})) is None  # 2:0 计 1
    assert check_record(ctx, _rec(1e-4, 2.0, {"2:0": 2.0})) is None  # 2:0 计 2
    assert ctx["guard"]["strikes"] == {"2:0": 2}
    assert check_record(ctx, _rec(1e-4, 0.5, {"2:0": 0.5})) is None  # 回到上限内 → 复位
    assert ctx["guard"]["strikes"] == {"2:0": 0}
    assert check_record(ctx, _rec(1e-4, 2.0, {"2:0": 2.0})) is None  # 1
    assert check_record(ctx, _rec(1e-4, 0.5, {"4:0": 0.5})) is None  # 其他窗口不影响 2:0 的连续计数
    assert check_record(ctx, _rec(1e-4, 2.0, {"2:0": 2.0})) is None  # 2
    assert ctx["guard"]["strikes"] == {"2:0": 2, "4:0": 0}
    reason = check_record(ctx, _rec(1e-4, 2.0, {"2:0": 2.0}))  # 3 → 停
    assert reason is not None and "连续 3 次" in reason and "2:0" in reason
    assert ctx["guard"]["ltraj_hits"] == 5


def test_single_phase_ignores_ltraj_bounds():
    rec = _rec(1e-4, 1e-3, {"10:0": 1e-3})
    rec["phase"] = "single"
    assert check_record(_ctx(bounds={"10:0": 1e-9}), rec) is None


# ---------------- 非有限梯度：更新前停训，保留最后有效检查点 ----------------


def test_nonfinite_gradient_stops_before_update(ws, tmp_path, monkeypatch):
    """损失有限但梯度为 NaN（自定义反向），须在更新前停训并保留最后有效状态。"""
    ref = tmp_path / "ref"
    assert train.main(base_args(ws) + ["--save_path", str(ref), "--stop_after", "2"]) == EXIT_OK
    expected = torch.load(ref / "latest.pt", weights_only=False)

    class NanGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, v):
            return v

        @staticmethod
        def backward(ctx, g):
            return g * float("nan")

    calls = {"n": 0}
    orig = train.single_step_loss

    def poisoned(*a, **k):
        calls["n"] += 1
        out = orig(*a, **k)
        return (NanGrad.apply(out[0]), *out[1:]) if calls["n"] == 3 else out  # 第 3 步（0 起）梯度 NaN

    monkeypatch.setattr(train, "single_step_loss", poisoned)
    bad = tmp_path / "bad"
    assert train.main(base_args(ws) + ["--save_path", str(bad)]) == EXIT_DIVERGED
    latest = torch.load(bad / "latest.pt", weights_only=False)
    assert latest["step"] == 2, "失败步的更新不得写入"
    assert all(torch.equal(latest["model"][k], expected["model"][k]) for k in latest["model"]), "须为最后有效状态"
    manifest = json.loads((bad / "diverged" / "manifest.json").read_text())
    assert manifest["reason"] == "非有限值" and manifest["step"] == 2
    assert math.isfinite(manifest["lv"]) and not math.isfinite(manifest["grad_norm"]), "grad_norm 须为梯度范数"
    log = [json.loads(line) for line in (bad / "train.log").read_text().splitlines()]
    assert all(math.isfinite(r["lv"]) for r in log if "lv" in r), "失败步不进 train.log"


# ---------------- 连续越界停训与断点恢复计数 ----------------


def tiny_bounds(ws, tmp_path):
    """把上限压到 1e-30，使轨迹阶段每步每个窗口都越界。"""
    ref = tmp_path / "ref"
    assert train.main(base_args(ws) + ["--save_path", str(ref), "--traj_start", "0", "--stop_after", "1"]) == EXIT_OK
    cal = json.loads((ref / "ltraj_bounds.json").read_text())
    for v in cal["ltraj"].values():
        v["bound"] = 1e-30
    path = tmp_path / "bounds_tiny.json"
    path.write_text(json.dumps(cal))
    return path


def test_strikes_stop_and_resume_keeps_counters(ws, tmp_path):
    bounds = tiny_bounds(ws, tmp_path)
    common = base_args(ws) + ["--traj_start", "0", "--traj_mode", "all", "--ltraj_bounds", str(bounds)]
    run_a = tmp_path / "run_a"
    assert train.main(common + ["--save_path", str(run_a), "--ltraj_strikes", "4"]) == EXIT_DIVERGED
    latest = torch.load(run_a / "latest.pt", weights_only=False)
    assert latest["step"] == 3, "第 4 步的更新不得写入"
    strikes = latest["guard"]["strikes"]
    assert len(strikes) == 6 and max(strikes.values()) == 4 and min(strikes.values()) == 3, strikes
    assert "连续 4 次" in json.loads((run_a / "diverged" / "manifest.json").read_text())["reason"]
    # 计数延续：2 步暂停（各窗口计 2）→ 续训到 5 步（计 5）
    run_b = tmp_path / "run_b"
    assert train.main(common + ["--save_path", str(run_b), "--ltraj_strikes", "99", "--stop_after", "2"]) == EXIT_OK
    assert set(torch.load(run_b / "latest.pt", weights_only=False)["guard"]["strikes"].values()) == {2}
    assert train.main(common + ["--save_path", str(run_b), "--ltraj_strikes", "99", "--stop_after", "5"]) == EXIT_OK
    assert set(torch.load(run_b / "latest.pt", weights_only=False)["guard"]["strikes"].values()) == {5}
    # 续训时上限文件与 latest.pt 不一致，或窗口集合不同 → 预检失败
    cal = json.loads(bounds.read_text())
    cal["ltraj"]["2:0"]["bound"] = 1e-29
    other = tmp_path / "bounds_other.json"
    other.write_text(json.dumps(cal))
    run_c = tmp_path / "run_c"
    run_c_first = common + ["--save_path", str(run_c), "--ltraj_bounds", str(other), "--stop_after", "2"]
    assert train.main(run_c_first) == EXIT_OK
    run_c_resume = common + ["--save_path", str(run_c), "--ltraj_strikes", "99"]
    assert train.main(run_c_resume + ["--ltraj_bounds", str(bounds)]) == EXIT_PREFLIGHT  # 换了上限文件
    assert train.main(run_c_resume + ["--ltraj_bounds", str(other), "--stop_after", "3"]) == EXIT_OK  # 同一文件可续
    cal = json.loads(bounds.read_text())
    cal["ltraj"].pop("2:0")
    bad = tmp_path / "bounds_bad.json"
    bad.write_text(json.dumps(cal))
    run_d = tmp_path / "run_d"
    assert train.main(common + ["--save_path", str(run_d), "--ltraj_bounds", str(bad)]) == EXIT_PREFLIGHT


def test_bounds_file_from_calib_cli(ws, tmp_path):
    out = tmp_path / "calib.json"
    assert calib.main([
        "--layout", "P", "--out", str(out), "--k_batches", "2", "--batch_size", "4", "--device", "cpu",
        "--num_threads", "2", "--pretrained_dir", str(ws.pretrained), "--ckpt", str(ws.ckpt),
        "--dev_lmdb_dir", str(ws.dev_lmdb),
    ]) == 0
    cal = json.loads(out.read_text())
    assert set(cal["ltraj"]) == {"2:0", "2:4", "2:8", "4:0", "4:6", "10:0"}
    assert set(cal["grad_norm"]) == {"lv", *cal["ltraj"]} and cal["grad_norm"]["lv"]["mean"] > 0
    for v in cal["ltraj"].values():
        assert v["bound"] == pytest.approx(10.0 * v["max"]) and len(v["per_batch"]) == 2
    run = tmp_path / "run"
    assert train.main(base_args(ws) + ["--save_path", str(run), "--ltraj_bounds", str(out)]) == EXIT_OK
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["guard"]["ltraj_source"] == str(out) and manifest["guard"]["lv_limit_mult"] == 10.0


def test_no_traj_phase_skips_bounds(ws, tmp_path):
    run = tmp_path / "run"
    args = base_args(ws) + ["--save_path", str(run), "--traj_start", "100", "--stop_after", "2"]
    assert train.main(args) == EXIT_OK
    assert not (run / "ltraj_bounds.json").exists()
    assert torch.load(run / "latest.pt", weights_only=False)["guard"]["ltraj_bounds"] is None
    # grad_norm 须是裁剪前的梯度范数（远小于权重范数），tiny 模型正常步不触发裁剪
    log = [json.loads(line) for line in (run / "train.log").read_text().splitlines() if '"step"' in line]
    assert all(r["n_clipped"] == 0 and 0 < r["grad_norm"] < 1.0 and r["clip_ratio"] == 1.0 for r in log)


# ---------------- F1 固定块尺度 ----------------


def test_scalefix_project_keeps_d_bits():
    g = torch.Generator().manual_seed(0)
    est = torch.nn.Sequential(torch.nn.Linear(64, 8, bias=False))
    with torch.no_grad():
        est[0].weight.copy_(torch.randn(8, 64, generator=g) * 0.01)
    key = "0.weight"
    c = scalefix.capture(est, [key], {key: "q8_0"})
    assert c.names == [key]
    before = quantize_q8_0(est[0].weight.detach()).d_bits.clone()
    version = est[0].weight._version
    with torch.no_grad():
        est[0].weight.add_(torch.randn(8, 64, generator=g) * 0.05)
    assert scalefix.scale_change_rate(c, est)["scale_change_rate"] > 0, "未投影时尺度应改变"
    changed = scalefix.project(c, est)
    assert changed["clamped"] > 0 and changed["restored"] > 0
    assert est[0].weight._version > version, "投影须使伪量化缓存失效"
    assert torch.equal(quantize_q8_0(est[0].weight.detach()).d_bits, before)
    assert scalefix.scale_change_rate(c, est)["scale_change_rate"] == 0.0
    blk = scalefix._blocks(est[0].weight.detach())
    # 不变量：每块 F16 最大绝对值 == 初始 amax（冻结位置保持初始 FP32 主权重，可与 F16 极值差半个 ulp）
    assert torch.equal(fp16_round(blk).abs().amax(-1, keepdim=True), c.amax[key])
    others = torch.ones_like(blk, dtype=torch.bool).scatter_(-1, c.idx[key], False)
    assert torch.all(blk.abs()[others] <= c.amax[key].expand_as(blk)[others])
    assert torch.equal(blk.gather(-1, c.idx[key]), c.frozen[key])


def test_fix_block_scale_run(ws, tmp_path):
    run = tmp_path / "run"
    args = base_args(ws) + ["--save_path", str(run), "--lr", "1e-4"]  # 大 lr 让投影真正起作用（1e-3 会触发 Lv 上限）
    assert train.main(args + ["--fix_block_scale"]) == EXIT_OK
    assert (run / "block_scale.pt").exists()
    history = json.loads((run / "val_history.json").read_text())
    assert all(h["block_scale"]["scale_change_rate"] == 0.0 for h in history)
    log = [json.loads(line) for line in (run / "train.log").read_text().splitlines()]
    assert any(r["projection"]["clamped"] > 0 or r["projection"]["restored"] > 0 for r in log)
    # 独立复核：最终权重按原始规则量化，尺度与初始检查点逐块相同；冻结元素等于初始值
    est = build_locdit(ws.pretrained)
    init = load_checkpoint(est, ws.ckpt, enforce_default_sha=False)
    report = apply_layout(est, "P", ste=False)
    final = torch.load(run / "latest.pt", weights_only=False)["model"]
    with torch.no_grad():
        for n, m in iter_2d_weights(est).items():
            m.weight.copy_(final[f"{n}.weight"])
    c = scalefix.load(run / "block_scale.pt")
    assert scalefix.scale_change_rate(c, est)["scale_change_rate"] == 0.0
    for key in c.names:  # state_dict 键（含 .weight）
        blk = scalefix._blocks(iter_2d_weights(est)[key.removesuffix(".weight")].weight.detach())
        assert torch.equal(fp16_round(blk).abs().amax(-1, keepdim=True), c.amax[key]), "每块 F16 极值须不变"
        assert torch.equal(blk.gather(-1, c.idx[key]), c.frozen[key]), "冻结元素须等于初始值"
        assert torch.equal(c.frozen[key], scalefix._blocks(init[key]).gather(-1, c.idx[key]))
    assert sorted(c.names) == sorted(report.trainable)
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["fix_block_scale"] is True
    # 续训时开关与 latest.pt 不一致 → 预检失败
    run2 = tmp_path / "run2"
    assert train.main(base_args(ws) + ["--save_path", str(run2), "--stop_after", "2"]) == EXIT_OK
    assert train.main(base_args(ws) + ["--save_path", str(run2), "--fix_block_scale"]) == EXIT_PREFLIGHT


# ---------------- 编码统计 ----------------


def test_encode_change_stats():
    g = torch.Generator().manual_seed(0)
    w0 = torch.randn(16, 128, generator=g) * 0.02
    same = encode_stats.encode_change(w0, w0.clone(), "q8_0")
    assert all(same[k] == 0.0 for k in encode_stats.STAT_KEYS)
    scaled = encode_stats.encode_change(w0, w0 * 1.5, "q8_0")  # 整体缩放：尺度全变，q 仅因尺度 F16 舍入少量变化
    assert scaled["q_changed"] < 0.05 and scaled["d_changed"] > 0.99
    assert scaled["dequant_changed"] > 0.99 and scaled["dequant_changed_q_same"] > 0.95
    w1 = w0.clone()
    w1[0, :32] += 0.03  # 一个块整体移动：该块 q 大量变化
    moved = encode_stats.encode_change(w0, w1, "q8_0")
    assert 0 < moved["q_changed"] < 1 and moved["block_any_q_changed"] == pytest.approx(1 / 64)
    with pytest.raises(ValueError, match="只支持"):
        encode_stats.encode_change(w0, w0, "f16")


def test_trainable_encode_stats_on_tiny(ws):
    est = build_locdit(ws.pretrained)
    report = apply_layout(est, "P", ste=True)
    ref = {f"{n}.weight": m.weight.detach().clone() for n, m in iter_2d_weights(est).items()}
    s = encode_stats.trainable_encode_stats(est, ref, report.targets)
    assert s["n_elements"] > 0 and all(s[k] == 0.0 for k in encode_stats.STAT_KEYS)
    assert set(s["per_matrix"]) == {n.removesuffix(".weight") for n in report.trainable}


def test_calib_grad_ckpt_switch():
    from dit_qat.calib import parse_args

    args = ["--layout", "P", "--out", "bounds.json"]
    assert parse_args(args).grad_ckpt
    assert parse_args([*args, "--grad_ckpt"]).grad_ckpt
    assert not parse_args([*args, "--no-grad_ckpt"]).grad_ckpt


def test_resume_into_traj_requires_initial_bounds(ws, tmp_path):
    bounds = tiny_bounds(ws, tmp_path)
    run = tmp_path / "pause"
    args = base_args(ws) + ["--save_path", str(run), "--ltraj_strikes", "1"]
    assert train.main(args + ["--stop_after", "4"]) == EXIT_OK
    assert train.main(args) == EXIT_PREFLIGHT
    bad = tmp_path / "bad.json"
    cal = json.loads(bounds.read_text())
    bad.write_text(json.dumps({**cal, "batch_sha256": "wrong"}))
    assert train.main(args + ["--ltraj_bounds", str(bad)]) == EXIT_PREFLIGHT
    assert train.main(args + ["--ltraj_bounds", str(bounds)]) == EXIT_DIVERGED
    latest = torch.load(run / "latest.pt", weights_only=False)
    assert latest["step"] == 4 and latest["guard"]["ltraj_hits"] == 1


def test_resume_cannot_reset_lv_after_divergence(ws, tmp_path, monkeypatch):
    args = base_args(ws) + ["--save_path", str(tmp_path), "--traj_start", "8"]
    compute = train.compute_grads

    def spike(ctx, batch, step, gen):
        rec = compute(ctx, batch, step, gen)
        if step == 1:
            rec["lv"] = 1e6
        return rec

    monkeypatch.setattr(train, "compute_grads", spike)
    for hits in (1, 2):
        assert train.main(args) == EXIT_DIVERGED
        state = torch.load(tmp_path / "latest.pt", weights_only=False)
        assert state["step"] == 1 and state["guard"]["lv_hits"] == hits
        assert state["first_lv"] == json.loads((tmp_path / "train.log").read_text())["lv"]
    del state["first_lv"]
    torch.save(state, tmp_path / "latest.pt")
    assert train.main(args) == EXIT_PREFLIGHT


@torch.no_grad()
def test_q4_scale_preserves_first_signed_f16_extremum():
    est = torch.nn.Linear(32, 3, bias=False)
    w = est.weight.zero_()
    w[:2, 2] = torch.tensor([-1.0001, 1.0001])
    c = scalefix.capture(est, ["weight"], {"weight": "q4_0"})
    w[:2, :4] = torch.tensor([[2, 0.9999, 0, 1], [-2, -0.9999, 0, -1]])
    w[2].fill_(1)
    scalefix.project(c, est)
    assert scalefix.scale_change_rate(c, est)["scale_change_rate"] == 0
    assert (fp16_round(w[:2, :2]).abs() < 1).all()
    assert w[:2, 3].tolist() == [1, -1]
    assert not w[2].any()


def test_zero_lambda_skips_training_rollout_and_bounds(ws, tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("单步训练不应展开轨迹")

    monkeypatch.setattr(train, "rollout", unexpected)
    monkeypatch.setattr(train, "trajectory_loss", unexpected)
    args = base_args(ws) + [
        "--save_path", str(tmp_path), "--lambda_traj", "0", "--traj_start", "1",
        "--max_steps", "2", "--ltraj_bounds", str(tmp_path / "missing.json"),
    ]
    assert train.main(args) == EXIT_OK
    latest = torch.load(tmp_path / "latest.pt", weights_only=False)
    assert latest["guard"]["ltraj_bounds"] is None
    assert latest["val_history"][-1]["terminal"]["cos_p1"] > 0
    log = [json.loads(line) for line in (tmp_path / "train.log").read_text().splitlines()]
    assert [r["phase"] for r in log if "phase" in r] == ["single", "single"]
