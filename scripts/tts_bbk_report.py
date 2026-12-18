#!/usr/bin/env python3
"""BBK 口径批量报告：batch_result.jsonl → 6 列 CSV（无 ASR 轨）。

列：编号 / 原始文本 / tts前端处理后的文本 / 推理耗时(ms，prefill + decode，
    不含模型加载) / 音频时长(s，变速后输出，本地 wave 复核) / RTF /
    音频文件

RTF = total_ms / (output_s × 1000)，分母为变速后时长。
每个 id 取 jsonl 中最后一条 ok=true 记录（断点续跑会产生失败+成功两行）。

用法: python3 scripts/tts_bbk_report.py [--result-dir tts_eval_10step_bbk]
"""

import argparse
import csv
import json
import statistics
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FIELDS = [
    "编号",
    "原始文本",
    "tts前端处理后的文本",
    "推理耗时(ms)",
    "音频时长(s)",
    "RTF",
    "音频文件",
]


def wav_duration(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result-dir", default="tts_eval_10step_bbk")
    args = ap.parse_args()

    res_dir = ROOT / args.result_dir
    rows = {}
    n_fail = 0
    for line in (res_dir / "batch_result.jsonl").read_text().splitlines():
        try:
            rec = json.loads(line)
        except Exception:  # noqa: BLE001 —— jsonl 半行/损坏行跳过
            continue
        if rec.get("ok") and "rtf" not in rec:
            continue  # 跳过旧版仅记录流水线耗时的结果
        if not rec.get("ok"):
            n_fail += 1
            print(f"[警告] id={rec.get('id')} 推理失败: {rec.get('error', '')[:120]}")
            continue
        rows[rec["id"]] = rec  # 同 id 取最后一条（断点续跑覆盖）

    out_rows = []
    for tid in sorted(rows):
        rec = rows[tid]
        wav_path = res_dir / rec["wav"]
        wav_s = wav_duration(wav_path) if wav_path.exists() else float("nan")
        out_rows.append({
            "编号": tid,
            "原始文本": rec["original"],
            "tts前端处理后的文本": rec["final"],
            "推理耗时(ms)": f"{rec['total_ms']:.0f}",
            "音频时长(s)": f"{wav_s:.2f}",
            "RTF": f"{rec['rtf']:.4f}",
            "音频文件": rec["wav"],
        })

    out_path = res_dir / "tts_batch_report.csv"
    if not rows:
        raise SystemExit("没有包含新版 RTF 的成功记录，请重新运行批量推理")
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(out_rows)

    rtfs = [float(r["RTF"]) for r in out_rows]
    print(f"CSV: {out_path}")
    print(f"行数={len(out_rows)}（成功 {len(rows)} / 失败 {n_fail}）")
    if rtfs:
        print(
            f"RTF: min={min(rtfs):.3f} 中位={statistics.median(rtfs):.3f} "
            f"max={max(rtfs):.3f} | 均值={statistics.mean(rtfs):.3f}"
        )
    # 按条目起跑大核结温分层（热降频会让 RTF 虚高 ~2×，见 tts_batch_device.py temp_guard）
    bands = [("≤35°C（凉态快口径）", lambda t: t <= 36.0),
             ("36–42°C", lambda t: 36.0 < t <= 42.0),
             (">42°C（热态，RTF 不可比）", lambda t: t > 42.0)]
    temps = [(rec.get("bigcore_c"), float(r["RTF"])) for r, rec in
             zip(out_rows, (rows[i] for i in sorted(rows)), strict=False)]
    for label, cond in bands:
        sel = [rtf for t, rtf in temps if t is not None and cond(t)]
        if sel:
            print(f"  起跑结温 {label}: n={len(sel)} RTF中位={statistics.median(sel):.3f}")


if __name__ == "__main__":
    main()
