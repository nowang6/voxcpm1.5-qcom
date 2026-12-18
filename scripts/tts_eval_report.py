#!/usr/bin/env python3
"""tts_eval 报告生成：final 文本 vs ASR 转录一致性判定，写回 CSV。

判定口径（归一化 = 去标点/空白，英文小写，仅保留汉字/字母/数字）：
- 正确（一致）：归一化后完全相等
- 正确（近似）：SequenceMatcher 相似度 ≥ 阈值（默认 0.85），差异源于 ASR
  转写习惯（同音字/复数 s/①②③符号/字母转汉字），发音内容一致
- 错误：相似度 < 阈值

用法: python3 scripts/tts_eval_report.py [--threshold 0.85]
"""

import argparse
import csv
import re
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "tts_eval" / "tts_batch_report.csv"
COL_FINAL = "tts前端处理后的文本"
COL_ASR = "ASR文本"
COL_VERDICT = "一致性判定"
COL_RATIO = "相似度"


def norm(s: str) -> str:
    return re.sub(r"[^\w一-鿿]+", "", s, flags=re.UNICODE).lower().replace("_", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.85)
    args = ap.parse_args()

    with CSV_PATH.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    for col in (COL_VERDICT, COL_RATIO):
        if col not in fields:
            fields.insert(fields.index(COL_ASR) + 1, col)

    stat = {"正确（一致）": 0, "正确（近似）": 0, "错误": 0}
    for r in rows:
        a, b = norm(r[COL_FINAL]), norm(r[COL_ASR])
        if not a or not b:
            ratio = 0.0
        else:
            ratio = SequenceMatcher(None, a, b).ratio()
        if a == b:
            verdict = "正确（一致）"
        elif ratio >= args.threshold:
            verdict = "正确（近似）"
        else:
            verdict = "错误"
        r[COL_VERDICT] = verdict
        r[COL_RATIO] = f"{ratio:.3f}"
        stat[verdict] += 1

    with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    print(f"CSV 已更新: {CSV_PATH}（共 {total} 行，阈值 {args.threshold}）")
    for k, v in stat.items():
        print(f"  {k}: {v} ({v / total:.1%})")


if __name__ == "__main__":
    main()
