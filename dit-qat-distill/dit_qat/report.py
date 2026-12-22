"""对照多个训练目录的开发集评估史，输出 Markdown 表（docs/training-P-lr1e-6-degradation.md §5.3 选模口径）。

每个目录取 val_history.json 与 train.log；以 step 0（PTQ）为配对基线，主指标为终点 cos p1，
辅看 mean / min / rel_l2 / 第 6～10 步 rel_l2 / Lv@0.7 / 求解点 t≈0.707 的速度误差 / §3.5 五项编码统计 / 块尺度变化率。
主列取训练激活路径；有 alt（validate 另算的另一条路径，docs/qat-w8a8-plan.md §4）时加一列 `<mode>:<p1>`。

用法：python -m dit_qat.report runs/P-W runs/P-ACT runs/A-W runs/A-QAT-1 [--last]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from .metrics import selection_key

STAT_KEYS = ("q_changed", "d_changed", "dequant_changed", "dequant_changed_q_same", "block_any_q_changed")


def alt_p1(v: dict) -> str:
    """另一条激活路径的终点 p1（"ggml:0.9848" / "none:0.9957"），没有 alt 时为空。"""
    a = v.get("alt")
    return f"{a['act_mode']}:{a['terminal']['cos_p1']:.4f}" if a else ""


def load_run(run: Path) -> dict:
    history = json.loads((run / "val_history.json").read_text())
    log = [json.loads(line) for line in (run / "train.log").read_text().splitlines() if '"step"' in line]
    latest = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
    return {"name": run.name, "history": {int(h["step"]): h for h in history}, "log": log, "guard": latest["guard"]}


def t707(v: dict) -> float:
    vel = v.get("vel_on_traj")
    if not vel:
        return float("nan")
    i = min(range(len(vel["t"])), key=lambda i: abs(vel["t"][i] - 0.7071))
    return vel["err"][i]


def tail_rel_l2(v: dict, lo: int = 6) -> float:
    ps = v["per_step"]
    return sum(p["rel_l2_mean"] for p in ps[lo - 1 :]) / len(ps[lo - 1 :])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--last", action="store_true", help="只输出各组的末次评估")
    args = p.parse_args(argv)
    runs = [load_run(r) for r in args.runs]
    base = runs[0]["history"][0]

    def row(r: dict, step: int, v: dict) -> str:
        t = v["terminal"]
        e = v.get("encode_change") or {}
        bs = v.get("block_scale") or {}
        cells = [
            r["name"],
            str(step),
            f"{t['cos_p1']:.4f}",
            alt_p1(v),
            f"{t['cos_mean']:.5f}",
            f"{t['cos_min']:.3f}@{t['worst_idx']}",
            f"{t['rel_l2_mean']:.3e}",
            f"{tail_rel_l2(v):.3e}",
            f"{v['lv_on_grid'].get('0.7', float('nan')):.2e}",
            f"{t707(v):.2e}",
        ]
        if e:
            cells.append(" / ".join(f"{e[k]:.1%}" for k in STAT_KEYS))
        if bs:
            cells.append(f"{bs['scale_change_rate']:.1%}")
        return "| " + " | ".join(cells) + " |"

    header = ["组", "step", "p1", "alt p1", "mean", "min", "rel_l2", "第6～10步 rel_l2", "Lv@0.7", "求解点0.707 误差"]
    any_enc = any("encode_change" in h for r in runs for h in r["history"].values())
    any_bs = any("block_scale" in h for r in runs for h in r["history"].values())
    if any_enc:
        header.append("q 变 / d 变 / 值变 / q不变值变 / 块含q变")
    if any_bs:
        header.append("尺度变化率")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    print(row({**runs[0], "name": "PTQ(step 0)"}, 0, base))
    for r in runs:
        steps = [s for s in sorted(r["history"]) if s > 0]
        if args.last:
            steps = steps[-1:]
        for s in steps:
            print(row(r, s, r["history"][s]))
        best_step = min(r["history"], key=lambda s: selection_key(r["history"][s]))
        bt = r["history"][best_step]["terminal"]
        pad = " |" * (len(header) - 6)
        print(
            f"| **{r['name']} best** | **{best_step}** | **{bt['cos_p1']:.4f}** | **{bt['cos_mean']:.5f}**"
            f" | {bt['cos_min']:.3f} |{pad}"
        )

    print("\n| 组 | 步区间 | lr 区间末 | 训练 Lv 均值 | 裁剪步数 | 越界次数(lv/ltraj) |")
    print("|---|---|---:|---:|---:|---|")
    for r in runs:
        log = r["log"]
        if not log:
            continue
        guard = r["guard"]
        for i in range(0, len(log), 10):
            w = log[i : i + 10]
            print(
                f"| {r['name']} | {w[0]['step']}～{w[-1]['step']} | {w[-1]['lr']:.2e} | "
                f"{sum(x['lv'] for x in w) / len(w):.3e} | {sum(x.get('n_clipped', 0) for x in w)} | "
                f"{guard.get('lv_hits', 0)}/{guard.get('ltraj_hits', 0)} |"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
