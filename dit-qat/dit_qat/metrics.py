"""开发集逐步指标：学生与教师 10 步轨迹的 cos / 相对 L2 / 最大绝对误差，按掩码加权。"""

from __future__ import annotations

import numpy as np
import torch

from .env import W
from .losses import field_error, interpolate, velocity
from .solver import make_t_span, rollout


def _flatten(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask).reshape(x.shape[0], -1)


def per_sample_cos(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    fa, fb = _flatten(a, mask), _flatten(b, mask)
    return (fa * fb).sum(-1) / (fa.norm(dim=-1) * fb.norm(dim=-1)).clamp(min=1e-12)


def per_sample_rel_l2(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    fa, fb = _flatten(a - b, mask), _flatten(b, mask)
    return fa.norm(dim=-1) / fb.norm(dim=-1).clamp(min=1e-12)


def per_sample_max_abs(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return ((a - b).abs() * mask).reshape(a.shape[0], -1).amax(dim=-1)


def compare_trajectories(
    student_traj: list[torch.Tensor], teacher_traj: list[torch.Tensor], mask: torch.Tensor
) -> list[dict[str, np.ndarray]]:
    """返回每步逐样本数组，跳过起点，跨批汇总后再计算分位数。"""
    raw = []
    for k in range(1, len(student_traj)):
        s, d = student_traj[k], teacher_traj[k]
        cos, rel, mx = per_sample_cos(s, d, mask), per_sample_rel_l2(s, d, mask), per_sample_max_abs(s, d, mask)
        raw.append({"cos": cos.cpu().numpy(), "rel_l2": rel.cpu().numpy(), "max_abs": mx.cpu().numpy()})
    return raw


class DevEvaluator:
    """开发集评估：固定每批 z（按批次序号派生），教师 10 步轨迹首次计算后缓存。

    batches 为按固定顺序读入设备的开发集批次；teacher_traj_cache 由首次评估填充（list[list[Tensor]]）。
    lv_on_grid 为固定插值输入 x(t)=(1−t)x1+t·z 上的单步 Lv；vel_on_traj 为教师轨迹各求解点
    (x_D(t_k), t_k) 上的速度误差，两者分开报告（docs/training-P-lr1e-6-degradation.md §5.3）。
    evaluate 只做学生轨迹部分（terminal / per_step）时用 evaluate_terminal（约 1/4 耗时）。学生的
    激活模式由 apply_layout 决定，同一学生换路径评估用 apply.act_mode_override。
    """

    def __init__(self, teacher, batches, *, z_seed: int, t_grid=(0.1, 0.3, 0.5, 0.7, 0.9), w: float = W):
        self.teacher = teacher
        self.batches = batches
        self.z_seed = z_seed
        self.t_grid = tuple(t_grid)
        self.w = w
        self.t_span = make_t_span(device="cpu")
        self.teacher_traj: list[list[torch.Tensor]] | None = None
        # 教师在自身轨迹各求解点 (x_D(t_k), t_k) 与 t 网格插值点上的速度与学生无关，首次评估时一并缓存
        self.teacher_vel: list[list[torch.Tensor]] | None = None
        self.teacher_grid: list[dict[float, torch.Tensor]] | None = None
        # 尾批可能更短。场误差按有效帧数汇总，逐样本 cos 按样本数汇总。
        self.valid = [(b.mask.sum(dim=(1, 2)) > 0).cpu().numpy() for b in batches]
        self.valid_indices = np.flatnonzero(np.concatenate(self.valid)) if self.valid else np.array([], dtype=int)
        self.n_valid = len(self.valid_indices)
        self.mask_weights = [float(b.mask.sum()) for b in batches]

    def z_for(self, batch_idx: int, batch_size: int, device) -> torch.Tensor:
        g = torch.Generator().manual_seed(self.z_seed * 1_000_003 + batch_idx)
        return torch.randn(batch_size, 64, 4, generator=g).to(device)

    def _ensure_teacher(self) -> None:
        if self.teacher_traj is not None:
            return
        trajectories, velocities, grids = [], [], []
        with torch.no_grad():
            for i, b in enumerate(self.batches):
                z = self.z_for(i, b.batch_size, b.mu.device)
                traj = rollout(self.teacher, b.mu, b.cond, z, w=self.w)
                trajectories.append([x.detach() for x in traj])
                vels = []
                for k in range(len(self.t_span) - 1):
                    t_k = torch.full((b.batch_size,), float(self.t_span[k]), device=b.mu.device)
                    vels.append(velocity(self.teacher, traj[k], b.mu, t_k, b.cond, w=self.w))
                velocities.append(vels)
                grids.append({t: self._grid_velocity(b, z, t) for t in self.t_grid})
        self.teacher_traj, self.teacher_vel, self.teacher_grid = trajectories, velocities, grids

    def _grid_velocity(self, b, z: torch.Tensor, t: float) -> torch.Tensor:
        """固定插值输入 x(t)=(1−t)x1+t·z 上的教师速度（与 losses.t_grid_losses 同序）。"""
        t_in = torch.full((b.batch_size,), float(t), device=b.mu.device)
        return velocity(self.teacher, interpolate(b.x1, t_in, z), b.mu, t_in, b.cond, w=self.w)

    def _grid_loss(self, student, i: int, b, z: torch.Tensor, t: float) -> float:
        t_in = torch.full((b.batch_size,), float(t), device=b.mu.device)
        x_t = interpolate(b.x1, t_in, z)
        v_s = velocity(student, x_t, b.mu, t_in, b.cond, w=self.w)
        return float(field_error(v_s - self.teacher_grid[i][t], b.mask)[0])

    def _rollout_metrics(
        self, student, checkpoint_fn
    ) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]], list[np.ndarray]]:
        """学生 10 步轨迹对教师轨迹的逐步 cos / rel_l2（每步各批有效样本）与终点 max_abs。"""
        per_step_cos = [[] for _ in self.t_span[:-1]]
        per_step_rel = [[] for _ in self.t_span[:-1]]
        all_mx = []
        for i, b in enumerate(self.batches):
            z = self.z_for(i, b.batch_size, b.mu.device)
            traj_s = rollout(student, b.mu, b.cond, z, w=self.w, checkpoint_fn=checkpoint_fn)
            raw = compare_trajectories(traj_s, self.teacher_traj[i], b.mask)
            valid = self.valid[i]
            for k, r in enumerate(raw):
                per_step_cos[k].append(r["cos"][valid])
                per_step_rel[k].append(r["rel_l2"][valid])
            all_mx.append(raw[-1]["max_abs"][valid])
        return per_step_cos, per_step_rel, all_mx

    def _pack_terminal(
        self, per_step_cos: list[list[np.ndarray]], per_step_rel: list[list[np.ndarray]], all_mx: list[np.ndarray]
    ) -> dict:
        terminal = _aggregate_terminal(
            np.concatenate(per_step_cos[-1]), np.concatenate(per_step_rel[-1]), np.concatenate(all_mx),
            self.valid_indices,
        )
        return {
            "terminal": terminal,
            "per_step": [
                {"step": k + 1, "cos_mean": float(np.concatenate(c).mean()), "cos_min": float(np.concatenate(c).min()),
                 "rel_l2_mean": float(np.concatenate(r).mean())}
                for k, (c, r) in enumerate(zip(per_step_cos, per_step_rel, strict=True))
            ],
            "n_valid": self.n_valid,
        }

    @torch.no_grad()
    def evaluate_terminal(self, student, *, checkpoint_fn=None) -> dict:
        """只做学生 10 步轨迹：terminal 与 per_step，不含 lv_on_grid / vel_on_traj（约 1/4 耗时）。
        供验证的另一条激活路径使用（train.validate 的 alt）。"""
        if not self.n_valid:
            raise ValueError("开发集没有有效掩码样本，无法选模")
        self._ensure_teacher()
        return self._pack_terminal(*self._rollout_metrics(student, checkpoint_fn))

    @torch.no_grad()
    def evaluate(self, student, *, checkpoint_fn=None) -> dict:
        if not self.n_valid:
            raise ValueError("开发集没有有效掩码样本，无法选模")
        self._ensure_teacher()
        per_step_cos, per_step_rel, all_mx = self._rollout_metrics(student, checkpoint_fn)
        lv_grid: dict[float, list[float]] = {}
        vel_err: list[list[float]] = [[] for _ in range(len(self.t_span) - 1)]
        vel_cos: list[list[np.ndarray]] = [[] for _ in range(len(self.t_span) - 1)]
        for i, b in enumerate(self.batches):
            z = self.z_for(i, b.batch_size, b.mu.device)
            traj_d = self.teacher_traj[i]
            valid = self.valid[i]
            for t in self.t_grid:
                lv_grid.setdefault(t, []).append(self._grid_loss(student, i, b, z, t))
            # 教师轨迹各求解点上的速度误差：学生在教师状态 x_D(t_k) 上算速度，与缓存的教师速度比较
            for k in range(len(self.t_span) - 1):
                t_k = torch.full((b.batch_size,), float(self.t_span[k]), device=b.mu.device)
                v_d = self.teacher_vel[i][k]
                v_s = velocity(student, traj_d[k], b.mu, t_k, b.cond, w=self.w)
                vel_err[k].append(float(field_error(v_s - v_d, b.mask)[0]))
                vel_cos[k].append(per_sample_cos(v_s, v_d, b.mask).cpu().numpy()[valid])
        return {
            **self._pack_terminal(per_step_cos, per_step_rel, all_mx),
            "lv_on_grid": {str(t): float(np.average(v, weights=self.mask_weights)) for t, v in lv_grid.items()},
            "vel_on_traj": {
                "t": [float(t) for t in self.t_span[:-1]],
                "err": [float(np.average(v, weights=self.mask_weights)) for v in vel_err],
                "cos": [float(np.concatenate(v).mean()) for v in vel_cos],
            },
        }


def _aggregate_terminal(cos: np.ndarray, rel: np.ndarray, mx: np.ndarray, indices: np.ndarray) -> dict:
    return {
        "cos_mean": float(cos.mean()),
        "cos_p1": float(np.percentile(cos, 1)),
        "cos_min": float(cos.min()),
        "worst_idx": int(indices[cos.argmin()]),
        "rel_l2_mean": float(rel.mean()),
        "max_abs_max": float(mx.max()),
    }


def selection_key(result: dict) -> tuple[float, float]:
    """按 10 步终点 cos 的第 1 百分位从高到低选模，同分取相对 L2 更低者。"""
    t = result["terminal"]
    return (-t["cos_p1"], t["rel_l2_mean"])
