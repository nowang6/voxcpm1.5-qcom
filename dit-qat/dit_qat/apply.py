"""把布局套到估计器：目标 nn.Linear 换成带伪量量的子类，一维张量 F16 舍入并冻结。

实现要点：
- 类替换 `module.__class__ = FakeQuantLinear`（而非 parametrize 或实例级 forward 覆盖）：
  state_dict 键不变、deepcopy 保留类、isinstance(nn.Linear) 仍成立、恢复只需换回。
- 伪量化结果按 `weight._version` 缓存：AdamW 的原地更新和 load_state_dict 的 copy_ 都会递增版本号，
  每次优化器更新只做一次量化；STE 节点仍每次前向重新包一层（需在当前计算图中）。
- 一维张量（26 个）始终 F16：原地舍入到 param.data 并冻结；clear_layout 恢复原值。
- 二维 F16 组冻结但主权重保持 FP32，与 Q8/Q4 目标走同一替换 forward；导出 FP32 后下游
  F16 舍入即等于前向值。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fakequant import TARGETS, fake_quant, fake_quant_ste, fp16_round
from .layouts import build_targets, check_against_model, trainable_names
from .model import frozen_bytes_hash, iter_2d_weights, n_layers

_FQ_ATTRS = ("_fq_target", "_fq_trainable", "_fq_cache", "_fq_cache_version")
_1D_BACKUP = "_fq_1d_backup"


class FakeQuantLinear(nn.Linear):
    """forward 用伪量化权重做 F.linear。_fq_target / _fq_trainable 由 apply_layout 设置。"""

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
        return F.linear(x, self._fq_weight(), self.bias)


@dataclass(frozen=True)
class LayoutReport:
    layout: str
    targets: dict[str, str]
    trainable: list[str]  # state_dict 键
    frozen: list[str]  # state_dict 键（含一维）
    frozen_hash: str
    ste: bool

    @property
    def counts(self) -> dict[str, int]:
        out = dict.fromkeys(TARGETS, 0)
        for v in self.targets.values():
            out[v] += 1
        return out


def apply_layout(estimator: nn.Module, layout: str, *, ste: bool) -> LayoutReport:
    """套用布局。ste=True 时 Q8/Q4 目标可训练（梯度经 STE 流回 FP32 主权重），其余全部冻结。"""
    targets = build_targets(n_layers(estimator), layout)
    check_against_model(estimator, targets)
    clear_layout(estimator)
    for name, module in iter_2d_weights(estimator).items():
        target = targets[f"{name}.weight"]
        module.__class__ = FakeQuantLinear
        module._fq_target = target
        module._fq_trainable = ste and target != "f16"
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
    return LayoutReport(layout, targets, trainable_names(targets), frozen, frozen_bytes_hash(estimator, frozen), ste)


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
