#!/usr/bin/env python3
"""batch_texts.json 单音色（zero_shot_prompt_feat.npz）批量上板推理：145 条 → wav + 耗时 jsonl + 增量 CSV。

- 配置：cpu backend / timesteps 10 / tempo 0.85 / DiT_QC=cpu_q4+mlp / PREFILL_QC=cpu_q8
- 音色资产：设备端 zero_shot_prompt_feat.npz（由 e2e.sh 部署），转写取自 assets/zero_shot_prompt.txt
- 文本经 base64 写入设备文件，规避引号/换行的 adb 多层转义问题
- 断点续跑：jsonl 已有的 id 跳过（--force 重跑）；续跑时缺失的本地 wav 先补拉
- 产物节奏：每完成 10 条成功推理，批量 adb pull 取回一次 wav + 重新生成
  tts_batch_report.csv（增量累积快照）；--pull-every 可调
- RTF = (prefill + decode) / 变速后音频时长，与 bench_rtf.sh 一致

用法: python3 scripts/tts_batch_device_prompt.py [--out-dir tts_eval_10step_prompt]
                                                  [--input batch_texts.json] [--limit N]
                                                  [--pull-every 10] [--force]
"""

from __future__ import annotations  # 签名泛型注解（py3.8 直跑兼容）

import argparse
import base64
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from tts_batch_device import MODEL, QC_ENV, adb, lock_freq, parse_log, restore_freq, temp_guard

ROOT = Path(__file__).resolve().parent.parent
DEV_DIR = "/data/local/tmp/voxcpm-mp"
SEED = 42

PROMPT_FEAT = "zero_shot_prompt_feat.npz"
PROMPT_TEXT = (ROOT / "assets/zero_shot_prompt.txt").read_text().rstrip("\n")
REPORT_EVERY = 10

CSV_FIELDS = ["编号", "原始文本", "tts前端处理后的文本", "推理耗时(ms)", "音频时长(s)", "RTF", "音频"]


def pull_wavs(names: list[str], out_dir: Path) -> list[str]:
    """一次 adb pull 批量取回设备端 wav，返回仍缺失/损坏（0 字节）的文件名。"""
    if not names:
        return []
    remote = [f"{DEV_DIR}/out/{n}" for n in names]
    subprocess.run(
        ["adb", "pull", *remote, str(out_dir)],
        capture_output=True, text=True, timeout=600,
    )  # 多源里个别失败会拉低整体 rc，以本地文件实存为准
    return [n for n in names
            if not (out_dir / n).exists() or (out_dir / n).stat().st_size == 0]


def flush_pull(pending: dict[int, str], out_dir: Path) -> list[str]:
    """取回待拉取的 wav，重跑时也要更新同名旧音频。"""
    failed = pull_wavs(sorted(set(pending.values())), out_dir)
    for tid, wav in list(pending.items()):
        if wav not in failed:
            del pending[tid]
    return failed


def write_report(jsonl: Path, out_csv: Path) -> int:
    """从 jsonl 汇总（同 id 取最后一条 ok 记录），生成 7 列评测 CSV，返回行数。

    wav 尚未取回本地（批量 pull 未覆盖）的 id 不计入本次快照。
    """
    out_dir = out_csv.parent
    best: dict[int, dict] = {}
    for line in jsonl.read_text().splitlines():
        try:
            rec = json.loads(line)
        except Exception:  # noqa: BLE001 —— jsonl 半行/损坏行跳过
            continue
        if rec.get("ok") and "rtf" in rec and (out_dir / rec["wav"]).exists():
            best[rec["id"]] = rec
    rows = []
    for tid in sorted(best):
        rec = best[tid]
        rows.append({
            "编号": tid,
            "原始文本": rec["original"],
            "tts前端处理后的文本": rec["final"],
            "推理耗时(ms)": round(rec.get("total_ms", 0)),
            "音频时长(s)": round(rec.get("output_s", 0), 3),
            "RTF": round(rec.get("rtf", 0), 4),
            "音频": rec["wav"],
        })
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="tts_eval_10step_prompt")
    ap.add_argument("--input", default="batch_texts.json", help="输入 json（id/original/final）")
    ap.add_argument("--timesteps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=SEED, help="采样种子（单词条塌缩时换种子重采）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（调试用）")
    ap.add_argument("--pull-every", type=int, default=10,
                    help="每完成 N 条成功推理批量 adb pull 取回一次 wav（默认 10）")
    ap.add_argument("--force", action="store_true", help="忽略断点记录全部重跑")
    ap.add_argument("--governor", choices=("performance", "walt"), default="performance")
    ap.add_argument("--no-temp-guard", dest="temp_guard", action="store_false", default=True,
                    help="关闭条间温度护栏（默认开启）")
    args = ap.parse_args()

    items = json.loads((ROOT / args.input).read_text())
    # 兼容两版字段：旧版 id/final，新版 index/processed（送 TTS 文本取 final/processed）
    for it in items:
        if "id" not in it:
            it["id"] = it["index"]
        if "final" not in it:
            it["final"] = it["processed"]
    if args.limit:
        items = items[: args.limit]

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "batch_result.jsonl"
    out_csv = out_dir / "tts_batch_report.csv"
    done: set[int] = set()
    if jsonl.exists() and not args.force:
        for line in jsonl.read_text().splitlines():
            try:
                rec = json.loads(line)
                if rec.get("ok") and "rtf" in rec:
                    done.add(rec["id"])
            except Exception:  # noqa: BLE001 —— jsonl 半行/损坏行跳过
                pass

    todo = [it for it in items if it["id"] not in done]
    print(f"共 {len(items)} 条，已完成 {len(done)}，待推理 {len(todo)}", flush=True)
    if jsonl.exists():
        n = write_report(jsonl, out_csv)
        print(f"已有产物 CSV：{out_csv.name}（{n} 行）", flush=True)
    # 断点续跑补拉：jsonl 记 ok 但本地 wav 缺失的（上次批量 pull 中断）
    pending: dict[int, str] = {}
    if jsonl.exists():
        for line in jsonl.read_text().splitlines():
            try:
                rec = json.loads(line)
            except Exception:  # noqa: BLE001 —— jsonl 半行/损坏行跳过
                continue
            if rec.get("ok") and "rtf" in rec and rec.get("wav") and (
                not (out_dir / rec["wav"]).exists()
                or (out_dir / rec["wav"]).stat().st_size == 0
            ):
                pending[rec["id"]] = rec["wav"]
    if pending:
        print(f"续跑补拉 {len(pending)} 条缺失 wav …", flush=True)
        failed = flush_pull(pending, out_dir)
        if failed:
            print(f"[补拉失败] {failed}（留待下次 flush 重试）", flush=True)
    if not todo:
        return

    if args.governor == "performance":
        lock_freq()
    temp_start = adb("dumpsys battery | grep -i temperature").strip()
    print(f"起始 {temp_start}", flush=True)
    n_ok = n_fail = 0
    t_all = time.time()
    with jsonl.open("a") as fj:
        for it in todo:
            tid = it["id"]
            text = it["final"]
            wav_name = f"synth-{tid:03d}.wav"
            text_b64 = base64.b64encode(text.encode()).decode()
            pt_b64 = base64.b64encode(PROMPT_TEXT.encode()).decode()
            dev_cmd = (
                f"cd {DEV_DIR} && echo {text_b64} | base64 -d > out/in.txt "
                f"&& echo {pt_b64} | base64 -d > out/prompt.txt && {QC_ENV} taskset e0 "
                f"./bin/tts-bin --model model/{MODEL} --tokenizer model/voxcpm-tokenizer.gguf "
                f"--prompt-feat {PROMPT_FEAT} --prompt-text \"$(cat out/prompt.txt)\" "
                f"--text \"$(cat out/in.txt)\" --seed {args.seed} --out out/{wav_name} "
                f"--threads 3 --timesteps {args.timesteps} --backend cpu "
                f"--enable-time-stretch --tempo 0.85 2>&1"
            )
            rec = {"id": tid, "wav": wav_name,
                   "original": it["original"], "final": text,
                   "prompt_feat": PROMPT_FEAT, "prompt_text": PROMPT_TEXT, "seed": args.seed}
            if args.temp_guard:
                try:
                    rec["bigcore_c"] = temp_guard()
                except Exception as e:  # noqa: BLE001 —— adb 瞬断/重枚举不炸批量
                    print(f"[温度护栏] 测温失败，本条跳过护栏: {e}", flush=True)
            t0 = time.time()
            try:
                log = adb(dev_cmd, timeout=600)
                rec.update(parse_log(log))
                # 不逐条 pull：入 pending，凑满 pull_every 批量取回
                rec["ok"] = True
                n_ok += 1
            except Exception as e:  # noqa: BLE001 —— 单条失败不阻断批量
                rec["ok"] = False
                rec["error"] = str(e)[:500]
                n_fail += 1
            rec["wallclock_s"] = round(time.time() - t0, 1)
            fj.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fj.flush()
            if rec["ok"]:
                pending[tid] = wav_name
                print(
                    f"[{tid:3d}] RTF={rec['rtf']:.3f} 推理={rec['total_ms']:.0f}ms "
                    f"audio={rec['output_s']:.2f}s prefill={rec.get('prefill_ms', -1):.0f}ms "
                    f"total={rec['wallclock_s']}s",
                    flush=True,
                )
                if len(pending) >= args.pull_every:
                    failed = flush_pull(pending, out_dir)
                    if failed:
                        print(f"[取回失败 {len(failed)} 个，下次 flush 重试] {failed}", flush=True)
                    else:
                        print(f"── 已批量取回 {args.pull_every} 条 wav", flush=True)
                if n_ok % REPORT_EVERY == 0:
                    n = write_report(jsonl, out_csv)
                    print(f"── 已完成 {n} 条，产物 CSV 已生成：{out_csv.name}", flush=True)
            else:
                print(f"[{tid:3d}] FAIL: {rec['error'][:120]}", flush=True)

    # 收尾取回：仍失败的 id 追加 ok=false 更正行（汇总/断点均按未完成处理）
    if pending:
        n_backlog = len(pending)
        failed = flush_pull(pending, out_dir)
        if failed:
            print(f"[最终取回失败] {len(failed)} 个: {failed}", flush=True)
            with jsonl.open("a") as fj2:
                for tid, wav in pending.items():
                    if wav in failed:
                        fj2.write(json.dumps({
                            "id": tid, "wav": wav, "ok": False,
                            "error": "wav 批量取回失败（推理日志已 ok，可重跑本脚本补拉）",
                        }, ensure_ascii=False) + "\n")
        else:
            print(f"── 收尾批量取回 {n_backlog} 条 wav", flush=True)
        pending.clear()

    n = write_report(jsonl, out_csv)
    if args.governor == "performance":
        restore_freq()
    bt = adb("dumpsys battery | grep -i temperature").strip()
    print(
        f"\n完成 ok={n_ok} fail={n_fail} 总耗时 {(time.time() - t_all) / 60:.1f} min | "
        f"起始 {temp_start} | 结束 {bt} | 最终 CSV {n} 行: {out_csv}",
        flush=True,
    )


if __name__ == "__main__":
    sys.exit(main())
