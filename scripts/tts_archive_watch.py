#!/usr/bin/env python3
"""监视批量上板推理进度：每完成 10 条成功推理，归档一次增量快照到 <out-dir>/archive/。

- 快照内容：本批次新增 synth-<id>.wav + 全量 batch_result.jsonl + tts_batch_report.csv
- 命名：snap-<起:03d>-<止:03d>-<HHMMSS>.tar.gz（起止为本次归档覆盖的 id 区间）
- 终止条件：ok 数 ≥ 145（全部完成）或 jsonl 连续 10 分钟无更新（批量进程已停）
- 收尾：尾部不足 10 条的部分同样归档一包，保证 145 条全覆盖

用法: python3 scripts/tts_archive_watch.py [--out-dir tts_eval_10step_prompt] [--total 145]
"""

import argparse
import json
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def ok_ids(jsonl: Path) -> list[int]:
    """成功条目 id 列表（同 id 取最后一条 ok 记录，与汇总口径一致）。"""
    best: dict[int, bool] = {}
    for line in jsonl.read_text().splitlines():
        try:
            rec = json.loads(line)
        except Exception:  # noqa: BLE001 —— jsonl 半行/损坏行跳过
            continue
        if rec.get("ok"):
            best[rec["id"]] = True
    return sorted(best)


def archive(out_dir: Path, lo: int, hi: int) -> Path:
    """把 id [lo, hi] 的 wav + 全量 jsonl/CSV 快照打进一个 tar.gz，返回包路径。"""
    arch = out_dir / "archive"
    arch.mkdir(exist_ok=True)
    ts = time.strftime("%H%M%S")
    pkg = arch / f"snap-{lo:03d}-{hi:03d}-{ts}.tar.gz"
    with tarfile.open(pkg, "w:gz") as tf:
        for tid in range(lo, hi + 1):
            wav = out_dir / f"synth-{tid:03d}.wav"
            if wav.exists():
                tf.add(wav, arcname=wav.name)
        tf.add(out_dir / "batch_result.jsonl", arcname="batch_result.jsonl")
        csv = out_dir / "tts_batch_report.csv"
        if csv.exists():
            tf.add(csv, arcname="tts_batch_report.csv")
    return pkg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="tts_eval_10step_prompt")
    ap.add_argument("--total", type=int, default=145)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--stale-min", type=int, default=10, help="jsonl 无更新 N 分钟视为批量已停")
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    jsonl = out_dir / "batch_result.jsonl"
    done = set(ok_ids(jsonl))
    print(f"[归档监视] 起点已完成 {len(done)} 条，目标 {args.total}，档位每 {args.every} 条", flush=True)

    archived_to = 0  # 已归档覆盖到的 id 上界（连续区间）
    while True:
        cur = ok_ids(jsonl)
        n = len(cur)
        # 档位：跨过 every 的整数倍即归档新增连续区间
        mtime = jsonl.stat().st_mtime
        stale_s = time.time() - mtime
        if n >= args.total:
            if archived_to < n:
                pkg = archive(out_dir, archived_to + 1, max(cur))
                print(f"[归档监视] 收尾 {pkg.name}（{len(cur) - archived_to} 条）——全部完成", flush=True)
            print(f"[归档监视] 全部 {n} 条完成，退出", flush=True)
            return
        if stale_s > args.stale_min * 60:
            if archived_to < n:
                pkg = archive(out_dir, archived_to + 1, max(cur))
                print(
                    f"[归档监视] jsonl {stale_s / 60:.0f} 分钟无更新，收尾 {pkg.name}（{len(cur) - archived_to} 条）",
                    flush=True,
                )
            print(f"[归档监视] 批量已停止（完成 {n}/{args.total}，含失败待重试条目），退出", flush=True)
            return
        if n >= archived_to + args.every:
            lo, hi = archived_to + 1, max(cur)
            pkg = archive(out_dir, lo, hi)
            print(f"[归档监视] 已完成 {n}/{args.total} → {pkg.name}（新增 {hi - lo + 1} 条）", flush=True)
            archived_to = hi
        time.sleep(20)


if __name__ == "__main__":
    main()
