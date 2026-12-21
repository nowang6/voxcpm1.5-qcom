"""把布局套到 tiny 估计器：类替换、缓存、冻结、STE 一致性与恢复。"""

import copy

import pytest
import torch
import torch.nn.functional as F
from dit_qat import apply as A
from dit_qat import layouts as L
from dit_qat.env import W
from dit_qat.fakequant import fake_quant, fp16_round
from dit_qat.model import build_tiny_locdit, frozen_bytes_hash, iter_2d_weights


def _forward(est, x=None):
    torch.manual_seed(0)
    x = torch.randn(3, 64, 4) if x is None else x
    mu, cond = torch.randn(3, 64), torch.randn(3, 64, 4)
    t, dt, w = torch.rand(3), torch.zeros(3), torch.full((3,), W)
    return est(x, mu, t, cond, dt, w)


@pytest.fixture
def tiny():
    torch.manual_seed(1)
    return build_tiny_locdit()


def test_state_dict_keys_unchanged_and_restore(tiny):
    before, keys = _forward(tiny), list(tiny.state_dict())
    sd_before = {k: v.clone() for k, v in tiny.state_dict().items()}
    report = A.apply_layout(tiny, "C", ste=False)
    assert list(tiny.state_dict()) == keys and report.counts["q4_0"] == 6, "tiny 2 层布局 C：L0 与 L1 各 3 个 MLP 为 Q4"
    assert not torch.equal(_forward(tiny), before)
    A.clear_layout(tiny)
    assert all(type(m) is torch.nn.Linear for m in iter_2d_weights(tiny).values())
    assert all(torch.equal(tiny.state_dict()[k], sd_before[k]) for k in keys), "一维张量须还原原值"
    assert torch.equal(_forward(tiny), before)


def test_patched_forward_equals_fake_quant_linear(tiny):
    A.apply_layout(tiny, "C", ste=False)
    x = torch.randn(5, 64)
    cases = (
        ("in_proj", "f16"),
        ("decoder.layers.1.self_attn.q_proj", "q8_0"),
        ("decoder.layers.0.mlp.gate_proj", "q4_0"),
    )
    for name, expect in cases:
        m = dict(tiny.named_modules())[name]
        assert A.is_applied(m) and m._fq_target == expect
        assert torch.equal(m(x), F.linear(x, fake_quant(m.weight, expect), m.bias)), name


def test_ste_true_and_false_forward_identical(tiny):
    A.apply_layout(tiny, "B", ste=True)
    y_ste = _forward(tiny)
    A.apply_layout(tiny, "B", ste=False)
    assert torch.equal(_forward(tiny), y_ste), "第零步须对齐同布局 PTQ 模拟"


def test_trainable_set_and_frozen_grads(tiny):
    report = A.apply_layout(tiny, "A", ste=True)
    expected_trainable = sorted(k for k, v in report.targets.items() if v == "q8_0")
    assert report.trainable == L.trainable_names(L.build_targets(2, "A")) == expected_trainable
    assert all(v == "q8_0" for k, v in report.targets.items() if k in report.trainable)
    assert sorted(n for n, p in tiny.named_parameters() if p.requires_grad) == report.trainable
    assert sorted(n for n, p in tiny.named_parameters() if not p.requires_grad) == report.frozen
    _forward(tiny).square().mean().backward()
    for n, p in tiny.named_parameters():
        assert (p.grad is not None) == (n in report.trainable), n
    got_ids = sorted(id(p) for p in A.trainable_parameters(tiny))
    assert got_ids == sorted(id(tiny.get_parameter(n)) for n in report.trainable)
    assert frozen_bytes_hash(tiny, report.frozen) == report.frozen_hash


def test_one_dim_snapped_frozen(tiny):
    orig = {k: v.clone() for k, v in tiny.state_dict().items() if v.ndim == 1}
    A.apply_layout(tiny, "F", ste=True)
    for k, v in tiny.state_dict().items():
        if v.ndim == 1:
            assert torch.equal(v, fp16_round(orig[k])) and not tiny.get_parameter(k).requires_grad
    assert all(not m._fq_trainable for m in iter_2d_weights(tiny).values())


def test_deepcopy_keeps_patch(tiny):
    A.apply_layout(tiny, "P", ste=True)
    cp = copy.deepcopy(tiny)
    assert torch.equal(_forward(tiny), _forward(cp))
    assert all(A.is_applied(m) for m in iter_2d_weights(cp).values())


def test_cache_invalidated_by_inplace_update_and_adamw(tiny):
    report = A.apply_layout(tiny, "P", ste=True)
    frozen_mod = dict(tiny.named_modules())["in_proj"]  # f16 目标：_fq_weight() 直接返回缓存本体
    assert frozen_mod._fq_weight() is frozen_mod.__dict__["_fq_cache"]
    m = dict(tiny.named_modules())["decoder.layers.1.mlp.gate_proj"]  # 可训练：返回 STE 包装，值等于缓存
    w0 = m._fq_weight().detach().clone()
    assert torch.equal(w0, m.__dict__["_fq_cache"]) and m.__dict__["_fq_cache"] is m.__dict__["_fq_cache"]
    with torch.no_grad():
        m.weight.add_(1.0)
    assert not torch.equal(m._fq_weight().detach(), w0), "原地更新后缓存失效"
    A.apply_layout(tiny, "P", ste=True)
    opt = torch.optim.AdamW(A.trainable_parameters(tiny), lr=1e-3)
    before = {k: v.clone() for k, v in tiny.state_dict().items()}
    snap = {k: dict(tiny.named_modules())[k[:-7]]._fq_weight().detach().clone() for k in report.trainable}
    _forward(tiny).square().mean().backward()
    opt.step()
    for k in report.trainable:
        mod = dict(tiny.named_modules())[k[:-7]]
        assert not torch.equal(tiny.state_dict()[k], before[k])
        assert not torch.equal(mod._fq_weight().detach(), snap[k]), "AdamW 原地更新后伪量化须重算"
    for k in report.frozen:
        assert torch.equal(tiny.state_dict()[k], before[k]), k


def test_load_state_dict_reflected(tiny):
    A.apply_layout(tiny, "P", ste=True)
    sd = {k: v.clone() for k, v in tiny.state_dict().items()}
    y0 = _forward(tiny)
    with torch.no_grad():
        sd["in_proj.weight"] *= 0.5
    tiny.load_state_dict(sd)
    assert not torch.equal(_forward(tiny), y0)


def test_layout_report_hash_and_counts(tiny):
    r = A.apply_layout(tiny, "M", ste=True)
    # tiny 2 层布局 M：顶层 9 + attn 8 为 f16，MLP 6 为 q8
    assert (r.counts["f16"], r.counts["q8_0"], r.counts["q4_0"]) == (9 + 8, 6, 0)
    assert r.ste and r.layout == "M" and len(r.frozen_hash) == 64
