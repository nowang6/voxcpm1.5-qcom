#!/usr/bin/env python3
"""汇总批量推理 + ASR 转录结果，输出 9 列评测 CSV。

输入：--result-dir 下的 batch_result.jsonl（tts_batch_device.py 产物）
      与 asr_result.jsonl（qwen3-asr-demo/transcribe_tts_eval.py 产物）
输出：--result-dir/tts_batch_report.csv

列：编号 / 原始文本 / tts前端处理后的文本 / 语音时长(s) / 生成耗时(ms) / RTF /
    生成的语音文件名称 / ASR文本 / 是否正确

判定口径（与 tts_eval_report.py 一致，归一化 = 去标点/空白，英文小写，仅保留
汉字/字母/数字）：归一化完全相等 → 一致；SequenceMatcher 相似度 ≥ 阈值（默认
0.85）→ 近似（差异源于 ASR 转写习惯，发音内容一致）；否则 → 错误。

用法: python3 scripts/tts_final_csv.py [--result-dir tts_eval_10step_r4] [--threshold 0.85]
"""

import argparse
import csv
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def norm(s: str) -> str:
    return re.sub(r"[^\w一-鿿]+", "", s, flags=re.UNICODE).lower().replace("_", "")


def verdict(final: str, asr: str, threshold: float) -> str:
    a, b = norm(final), norm(asr)
    if not a or not b:
        return "错误"
    if a == b:
        return "是"
    ratio = SequenceMatcher(None, a, b).ratio()
    return "是" if ratio >= threshold else "否"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result-dir", default="tts_eval_10step_r4")
    ap.add_argument("--threshold", type=float, default=0.85)
    args = ap.parse_args()

    res_dir = ROOT / args.result_dir
    batch_path = res_dir / "batch_result.jsonl"
    asr_path = res_dir / "asr_result.jsonl"
    out_path = res_dir / "tts_batch_report.csv"

    asr = {}
    for line in asr_path.read_text().splitlines():
        try:
            rec = json.loads(line)
            asr[rec["key"]] = rec.get("text", "")
        except Exception:  # noqa: BLE001 —— jsonl 半行/损坏行跳过
            pass

    rows, n_ok, n_fail = [], 0, 0
    for line in batch_path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except Exception:  # noqa: BLE001 —— jsonl 半行/损坏行跳过
            continue
        if rec.get("ok") and "rtf" not in rec:
            continue  # 跳过旧版仅记录流水线耗时的结果
        if not rec.get("ok"):
            n_fail += 1
            print(f"[警告] id={rec.get('id')} 推理失败: {rec.get('error', '')[:120]}", file=sys.stderr)
            continue
        n_ok += 1
        v = verdict(rec["final"], asr.get(rec["wav"], ""), args.threshold)
        rows.append({
            "编号": rec["id"],
            "原始文本": rec["original"],
            "tts前端处理后的文本": rec["final"],
            "语音时长(s)": rec.get("output_s", ""),
            "生成耗时(ms)": rec.get("total_ms", ""),
            "RTF": rec.get("rtf", ""),
            "生成的语音文件名称": rec["wav"],
            "ASR文本": asr.get(rec["wav"], ""),
            "是否正确": v,
        })

    rows.sort(key=lambda r: r["编号"])
    if not rows:
        raise SystemExit("没有包含新版 RTF 的成功记录，请重新运行批量推理")
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                                ["编号", "原始文本", "tts前端处理后的文本", "语音时长(s)",
                                 "生成耗时(ms)", "RTF", "生成的语音文件名称", "ASR文本", "是否正确"])
        writer.writeheader()
        writer.writerows(rows)

    n_yes = sum(1 for r in rows if r["是否正确"] == "是")
    rtfs = [r["RTF"] for r in rows if r["RTF"] != ""]
    rtf_med = sorted(rtfs)[len(rtfs) // 2] if rtfs else float("nan")
    print(f"CSV: {out_path}")
    print(f"行数={len(rows)}（成功 {n_ok} / 失败 {n_fail}）")
    print(f"是否正确=是 {n_yes}/{len(rows)}（threshold={args.threshold}）")
    print(f"RTF 中位={rtf_med:.3f}")


if __name__ == "__main__":
    main()
