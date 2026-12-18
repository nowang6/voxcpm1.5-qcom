#!/usr/bin/env python3
"""tts_eval 最终报告：batch_result.jsonl + asr_result.jsonl → 用户口径 CSV。

列：编号 / 原始文本 / tts前端处理后的文本 / 生成的语音文件名称 /
    语音时长(s，本地 wave 实测) / 生成耗时(s，prefill + decode) / RTF / ASR文本 /
    相似度 / 是否正确

判定口径与 tts_eval_report.py 一致（归一化 = 去标点/空白，英文小写）：
- 正确（一致）：归一化后完全相等
- 正确（近似）：SequenceMatcher ≥ 阈值（默认 0.85），同音字/符号转写差异
- 错误：低于阈值

用法: python3 scripts/tts_final_report.py [--threshold 0.85]
"""

import argparse
import csv
import json
import re
import wave
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "tts_eval"
BATCH_JSONL = EVAL_DIR / "batch_result.jsonl"
ASR_JSONL = EVAL_DIR / "asr_result.jsonl"
CSV_PATH = EVAL_DIR / "tts_batch_report.csv"

FIELDS = [
    "编号",
    "原始文本",
    "tts前端处理后的文本",
    "生成的语音文件名称",
    "语音时长(s)",
    "生成耗时(s)",
    "RTF",
    "ASR文本",
    "相似度",
    "是否正确",
]


def norm(s: str) -> str:
    return re.sub(r"[^\w一-鿿]+", "", s, flags=re.UNICODE).lower().replace("_", "")


def wav_duration(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def verdict(a_norm: str, b_norm: str, ratio: float, threshold: float) -> str:
    if a_norm == b_norm:
        return "正确（一致）"
    return "正确（近似）" if ratio >= threshold else "错误"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.85)
    args = ap.parse_args()

    batch = {}
    for line in BATCH_JSONL.read_text().splitlines():
        rec = json.loads(line)
        if rec.get("ok") and "rtf" in rec:
            batch[rec["id"]] = rec
    asr = {}
    for line in ASR_JSONL.read_text().splitlines():
        rec = json.loads(line)
        asr[rec["key"]] = rec.get("text", "")

    rows, stat = [], {"正确（一致）": 0, "正确（近似）": 0, "错误": 0}
    for tid in sorted(batch):
        rec = batch[tid]
        wav_name = rec["wav"]
        final, asr_text = rec["final"], asr.get(wav_name, "")
        a_norm, b_norm = norm(final), norm(asr_text)
        ratio = SequenceMatcher(None, a_norm, b_norm).ratio() if a_norm and b_norm else 0.0
        v = verdict(a_norm, b_norm, ratio, args.threshold)
        stat[v] += 1
        rows.append({
            "编号": tid,
            "原始文本": rec["original"],
            "tts前端处理后的文本": final,
            "生成的语音文件名称": wav_name,
            "语音时长(s)": f"{wav_duration(EVAL_DIR / wav_name):.2f}",
            "生成耗时(s)": f"{rec['total_ms'] / 1000:.2f}",
            "RTF": f"{rec['rtf']:.4f}",
            "ASR文本": asr_text,
            "相似度": f"{ratio:.3f}",
            "是否正确": v,
        })

    if not batch:
        raise SystemExit("没有包含新版 RTF 的成功记录，请重新运行批量推理")
    with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    rtf_vals = [float(r["RTF"]) for r in rows]
    rtf_sorted = sorted(rtf_vals)
    mid = rtf_sorted[len(rtf_sorted) // 2]
    gen_s = sum(r["生成耗时(s)"] != "" for r in rows)
    print(f"CSV 已写入: {CSV_PATH}（{total} 条，阈值 {args.threshold}）")
    for k, v in stat.items():
        print(f"  {k}: {v} ({v / total:.1%})")
    print(
        f"RTF: min={min(rtf_vals):.3f} 中位={mid:.3f} max={max(rtf_vals):.3f} "
        f"| 语音/生成配比有效行={gen_s}"
    )


if __name__ == "__main__":
    main()
