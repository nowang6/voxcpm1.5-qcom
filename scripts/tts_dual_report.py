#!/usr/bin/env python3
"""双音色批量推理汇总：batch_result.jsonl（tts_batch_device_dual.py 产物）→ 7 列 CSV。

列（用户指定口径）：原始文本 / tts前端处理后的文本 / 女声推理耗时(ms) /
    女声音频时长(s) / 女声RTF / 女声音频 / 男声音频

- 推理耗时 = total_ms（prefill + decode，不含模型加载）
- 音频时长 = output_s（变速后输出时长）
- RTF = (prefill + decode) / 变速后时长

用法: python3 scripts/tts_dual_report.py [--result-dir tts_eval_10step_dual]
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FIELDS = ["原始文本", "tts前端处理后的文本", "女声推理耗时(ms)", "女声音频时长(s)",
          "女声RTF", "女声音频", "男声音频"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result-dir", default="tts_eval_10step_dual")
    args = ap.parse_args()

    res_dir = ROOT / args.result_dir
    batch_path = res_dir / "batch_result.jsonl"
    out_path = res_dir / "tts_dual_report.csv"

    recs: dict[tuple[str, int], dict] = {}
    n_fail = 0
    for line in batch_path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except Exception:  # noqa: BLE001 —— jsonl 半行/损坏行跳过
            continue
        if rec.get("ok") and "rtf" not in rec:
            continue  # 跳过旧版仅记录流水线耗时的结果
        if not rec.get("ok"):
            n_fail += 1
            print(f"[警告] {rec.get('voice')} id={rec.get('id')} 推理失败: "
                  f"{rec.get('error', '')[:120]}", file=sys.stderr)
            continue
        recs[(rec["voice"], rec["id"])] = rec

    rows = []
    ids = sorted({tid for (_, tid) in recs})
    for tid in ids:
        w = recs.get(("woman", tid))
        m = recs.get(("man", tid))
        if not w:
            continue
        rows.append({
            "原始文本": w["original"],
            "tts前端处理后的文本": w["final"],
            "女声推理耗时(ms)": w.get("total_ms"),
            "女声音频时长(s)": w.get("output_s"),
            "女声RTF": w.get("rtf"),
            "女声音频": w["wav"],
            "男声音频": m["wav"] if m else "",
        })

    if not recs:
        raise SystemExit("没有包含新版 RTF 的成功记录，请重新运行批量推理")
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV: {out_path}")
    print(f"行数={len(rows)}（失败 {n_fail}）")
    for voice in ("woman", "man"):
        rs = [r for (v, _), r in recs.items() if v == voice]
        if not rs:
            continue
        rtf = statistics.median(r["rtf"] for r in rs)
        wall = statistics.median(r["total_ms"] for r in rs)
        audio = sum(r["output_s"] for r in rs)
        print(f"{voice:5s}: 条数={len(rs)} RTF中位={rtf:.3f} 耗时中位={wall:.0f}ms 音频合计={audio:.1f}s")


if __name__ == "__main__":
    main()
