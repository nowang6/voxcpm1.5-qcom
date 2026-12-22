"""把布局套到估计器：目标 nn.Linear 换成带伪量量的子类，一维张量 F16 舍入并冻结。

实现要点：
- 类替换 `module.__class__ = FakeQuantLinear`（而非 parametrize 或实例级 forward 覆盖）：
  state_dict 键不变、deepcopy 保留类、isinstance(nn.Linear) 仍成立、恢复只需换回。
- 伪量化结果按 `weight._version` 缓存：AdamW 的原地更新和 load_state_dict 的 copy_ 都会递增版本号，
  每次优化器更新只做一次量化；STE 节点仍每次前向重新包一层（需在当前计算图中）。
- 一维张量（26 个）始终 F16：原地舍入到 param.data 并冻结；clear_layout 恢复原值。
- 二维 F16 组冻结但主权重保持 FP32，与 Q8/Q4 目标走同一替换 forward；导出 FP32 后下游
  F16 舍入即等于前向值。
- 激活模式 act_mode（docs/qat-w8a8-plan.md §3.2）："none" 不处理输入；"ggml" 在 F.linear 前对输入做
  与权重目标同口径的伪量化（量化权重 → 动态 Q8_0 分块，F16 权重 → F16 舍入），STE 对输入恒等。
  激活随输入变化，不缓存；冻结矩阵仍经 F.linear 传递输入梯度。教师不套布局，故无激活伪量化。
  训练与验证共用同一 act_mode，验证的另一条路径用 act_mode_override 临时切换。
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fakequant import TARGETS, check_act_mode, fake_quant, fake_quant_act_ste, fake_quant_ste, fp16_round
from .layouts import build_targets, check_against_model, trainable_names
from .model import frozen_bytes_hash, iter_2d_weights, n_layers

_FQ_ATTRS = ("_fq_target", "_fq_trainable", "_fq_cache", "_fq_cache_version", "_fq_act")
_1D_BACKUP = "_fq_1d_backup"


class FakeQuantLinear(nn.Linear):
    """forward 用伪量化权重做 F.linear；act_mode != "none" 时先对输入做激活伪量化。
    _fq_target / _fq_trainable / _fq_act 由 apply_layout 设置。"""

    def _fq_weight(self) -> torch.Tensor:
        version = self.weight._version
        cache = self.__dict__.get("_fq_cache")
        if cache is None or self.__dict__.get("_fq_cache_version") != version:
            with torch.no_grad():
                cache = fake_quant(self.weight.detach(), self._fq_target)
            self.__dict__["_fq_cache"] = cache
            self.__dict__["_fq_cache_version"] = version
        if self._fq_trainable:
            return fake_quant_ste(self.weight, self._fq_target, cache)
        return cache

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._fq_act != "none":
            x = fake_quant_act_ste(x, self._fq_target)
        return F.linear(x, self._fq_weight(), self.bias)


@dataclass(frozen=True)
class LayoutReport:
    layout: str
    targets: dict[str, str]
    trainable: list[str]  # state_dict 键
    frozen: list[str]  # state_dict 键（含一维）
    frozen_hash: str
    ste: bool
    act_mode: str = "none"

    @property
    def counts(self) -> dict[str, int]:
        out = dict.fromkeys(TARGETS, 0)
        for v in self.targets.values():
            out[v] += 1
        return out


def apply_layout(
    estimator: nn.Module, layout: str, *, ste: bool, act_mode: str = "none"
) -> LayoutReport:
    """套用布局。ste=True 时 Q8/Q4 目标可训练（梯度经 STE 流回 FP32 主权重），其余全部冻结。
    act_mode 决定 forward 是否模拟 CPU 后端对矩阵乘输入的处理（见模块说明）。"""
    check_act_mode(act_mode)
    targets = build_targets(n_layers(estimator), layout)
    check_against_model(estimator, targets)
    clear_layout(estimator)
    for name, module in iter_2d_weights(estimator).items():
        target = targets[f"{name}.weight"]
        module.__class__ = FakeQuantLinear
        module._fq_target = target
        module._fq_trainable = ste and target != "f16"
        module._fq_act = act_mode
        module.weight.requires_grad_(module._fq_trainable)
    backup: dict[str, torch.Tensor] = {}
    for pname, param in estimator.named_parameters():
        if param.ndim == 1:
            backup[pname] = param.detach().clone()
            with torch.no_grad():
                param.copy_(fp16_round(param))
            param.requires_grad_(False)
    estimator.__dict__[_1D_BACKUP] = backup
    frozen = sorted(name for name, p in estimator.named_parameters() if not p.requires_grad)
    report = LayoutReport(
        layout, targets, trainable_names(targets), frozen, frozen_bytes_hash(estimator, frozen), ste, act_mode
    )
    return report


@contextmanager
def act_mode_override(estimator: nn.Module, act_mode: str) -> Iterator[None]:
    """临时把已套布局估计器的全部二维矩阵切到另一激活模式，退出时恢复原值。
    用于在验证里用同一学生评估另一条路径（docs/qat-w8a8-plan.md §4 "另存仅权重指标"）。"""
    check_act_mode(act_mode)
    saved = [(m, m._fq_act) for m in iter_2d_weights(estimator).values() if isinstance(m, FakeQuantLinear)]
    for m, _ in saved:
        m._fq_act = act_mode
    try:
        yield
    finally:
        for m, old in saved:
            m._fq_act = old


def clear_layout(estimator: nn.Module) -> None:
    """恢复 nn.Linear、删除缓存、还原一维张量原值、全部参数重新可训练。"""
    for module in iter_2d_weights(estimator).values():
        if isinstance(module, FakeQuantLinear):
            module.__class__ = nn.Linear
        for attr in _FQ_ATTRS:
            module.__dict__.pop(attr, None)
    backup = estimator.__dict__.pop(_1D_BACKUP, None)
    if backup:
        with torch.no_grad():
            for pname, param in estimator.named_parameters():
                if pname in backup:
                    param.copy_(backup[pname])
    for param in estimator.parameters():
        param.requires_grad_(True)


def is_applied(module: nn.Module) -> bool:
    return isinstance(module, FakeQuantLinear)


def trainable_parameters(estimator: nn.Module) -> list[nn.Parameter]:
    """按 named_parameters 顺序，供优化器与梯度裁剪使用。"""
    return [p for p in estimator.parameters() if p.requires_grad]
