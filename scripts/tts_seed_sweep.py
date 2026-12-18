#!/usr/bin/env python3
"""tts_input.json 指定条目 × 多随机种子上板推理：同文本不同 seed 各出一条 wav。

- 配置与在役基准一致：cpu backend / timesteps 10 / tempo 0.85 /
  DiT_QC=cpu_q4+mlp / PREFILL_QC=cpu_q8 / taskset e0 + 3 线程
- 音色资产：设备端 zero_shot_prompt_feat.npz，转写取自 assets/zero_shot_prompt.txt
- 文本经 base64 写入设备文件，规避 adb 多层转义问题
- 每条完成即 pull 回本地，并追加 jsonl 记录 + 生成 CSV 快照
- RTF = (prefill + decode) / 变速后音频时长，与 bench_rtf.sh 一致

用法: python3 scripts/tts_seed_sweep.py [--index 12] [--out-dir tts_seed_sweep_id012]
                                        [--seeds 42,1024,2048,3407,8888] [--force]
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

PROMPT_FEAT = "zero_shot_prompt_feat.npz"
PROMPT_TEXT = (ROOT / "assets/zero_shot_prompt.txt").read_text().rstrip("\n")
TIMESTEPS = 10
TEMPO = 0.85

CSV_FIELDS = ["seed", "文本", "推理耗时(ms)", "音频时长(s)", "RTF", "音频"]


def run_seed(text: str, seed: int, wav_name: str, out_dir: Path) -> dict:
    """单种子上板推理并取回 wav，返回解析后的耗时记录。"""
    text_b64 = base64.b64encode(text.encode()).decode()
    pt_b64 = base64.b64encode(PROMPT_TEXT.encode()).decode()
    dev_cmd = (
        f"cd {DEV_DIR} && echo {text_b64} | base64 -d > out/in.txt "
        f"&& echo {pt_b64} | base64 -d > out/prompt.txt && {QC_ENV} taskset e0 "
        f"./bin/tts-bin --model model/{MODEL} --tokenizer model/voxcpm-tokenizer.gguf "
        f"--prompt-feat {PROMPT_FEAT} --prompt-text \"$(cat out/prompt.txt)\" "
        f"--text \"$(cat out/in.txt)\" --seed {seed} --out out/{wav_name} "
        f"--threads 3 --timesteps {TIMESTEPS} --backend cpu "
        f"--enable-time-stretch --tempo {TEMPO} 2>&1"
    )
    rec = {"seed": seed, "wav": wav_name,
           "prompt_feat": PROMPT_FEAT, "prompt_text": PROMPT_TEXT}
    try:
        log = adb(dev_cmd, timeout=600)
        rec.update(parse_log(log))
        subprocess.run(
            ["adb", "pull", f"{DEV_DIR}/out/{wav_name}", str(out_dir / wav_name)],
            capture_output=True, check=True, timeout=120,
        )
        rec["ok"] = True
    except Exception as e:  # noqa: BLE001 —— 单种子失败不阻断后续
        rec["ok"] = False
        rec["error"] = str(e)[:500]
    return rec


def write_report(jsonl: Path, out_csv: Path, text: str) -> int:
    """从 jsonl 汇总 ok 记录生成 CSV，返回行数。"""
    rows = []
    for line in jsonl.read_text().splitlines():
        try:
            rec = json.loads(line)
        except Exception:  # noqa: BLE001 —— jsonl 半行/损坏行跳过
            continue
        if rec.get("ok") and "rtf" in rec:
            rows.append({
                "seed": rec["seed"],
                "文本": text,
                "推理耗时(ms)": round(rec.get("total_ms", 0)),
                "音频时长(s)": round(rec.get("output_s", 0), 3),
                "RTF": round(rec.get("rtf", 0), 4),
                "音频": rec["wav"],
            })
    rows.sort(key=lambda r: r["seed"])
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=12, help="tts_input.json 的 index")
    ap.add_argument("--out-dir", default=None, help="产物目录（默认 tts_seed_sweep_id%03d）")
    ap.add_argument("--seeds", default="42,1024,2048,3407,8888", help="逗号分隔的种子列表")
    ap.add_argument("--force", action="store_true", help="忽略断点记录全部重跑")
    args = ap.parse_args()

    items = {it["index"]: it for it in json.loads((ROOT / "tts_input.json").read_text())}
    if args.index not in items:
        print(f"tts_input.json 中无 index={args.index}", file=sys.stderr)
        return 1
    text = items[args.index]["processed"]
    seeds = [int(s) for s in args.seeds.split(",")]

    out_dir = ROOT / (args.out_dir or f"tts_seed_sweep_id{args.index:03d}")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "seed_sweep.jsonl"
    out_csv = out_dir / "seed_sweep_report.csv"
    done: set[int] = set()
    if jsonl.exists() and not args.force:
        for line in jsonl.read_text().splitlines():
            try:
                rec = json.loads(line)
                if rec.get("ok") and "rtf" in rec:
                    done.add(rec["seed"])
            except Exception:  # noqa: BLE001 —— jsonl 半行/损坏行跳过
                pass
    todo = [s for s in seeds if s not in done]
    print(f"index={args.index} 文本({len(text)}字): {text}", flush=True)
    print(f"种子 {seeds}，已完成 {len(done)}，待推理 {len(todo)}", flush=True)

    lock_freq()
    temp_start = adb("dumpsys battery | grep -i temperature").strip()
    print(f"起始 {temp_start}", flush=True)
    n_ok = n_fail = 0
    t_all = time.time()
    with jsonl.open("a") as fj:
        for seed in todo:
            wav_name = f"id{args.index:03d}-seed{seed}.wav"
            try:
                bigcore_c = temp_guard()
            except Exception as e:  # noqa: BLE001 —— adb 瞬断不炸批量
                print(f"[温度护栏] 测温失败，本条跳过护栏: {e}", flush=True)
                bigcore_c = None
            t0 = time.time()
            rec = run_seed(text, seed, wav_name, out_dir)
            rec["wallclock_s"] = round(time.time() - t0, 1)
            if bigcore_c is not None:
                rec["bigcore_c"] = bigcore_c
            fj.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fj.flush()
            if rec["ok"]:
                n_ok += 1
                print(
                    f"[seed {seed}] RTF={rec['rtf']:.3f} 推理={rec['total_ms']:.0f}ms "
                    f"audio={rec['output_s']:.2f}s prefill={rec.get('prefill_ms', -1):.0f}ms "
                    f"total={rec['wallclock_s']}s → {wav_name}",
                    flush=True,
                )
            else:
                n_fail += 1
                print(f"[seed {seed}] FAIL: {rec['error'][:120]}", flush=True)

    n = write_report(jsonl, out_csv, text)
    restore_freq()
    bt = adb("dumpsys battery | grep -i temperature").strip()
    print(
        f"\n完成 ok={n_ok} fail={n_fail} 总耗时 {(time.time() - t_all) / 60:.1f} min | "
        f"起始 {temp_start} | 结束 {bt} | CSV {n} 行: {out_csv}",
        flush=True,
    )


if __name__ == "__main__":
    sys.exit(main())
