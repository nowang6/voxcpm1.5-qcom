#!/usr/bin/env python3
"""batch_texts.json 双音色批量上板推理：145 条 × 女/男 → wav + 耗时 jsonl。

- 配置：cpu backend / timesteps 10 / tempo 0.85 / DiT_QC=cpu_q4+mlp / PREFILL_QC=cpu_q8
- 音色资产：mock/prompt_feat_woman.npz（=mock 同源，bf16 bit 级全等自检过）
            mock/prompt_feat_man.npz；prompt_text 各自随音色固定
- 文本经 base64 写入设备文件，规避引号/换行的 adb 多层转义问题
- 断点续跑：jsonl 已有的 (voice,id) 跳过（--force 重跑）
- RTF = (prefill + decode) / 变速后音频时长，与 bench_rtf.sh 一致

用法: python3 scripts/tts_batch_device_dual.py [--out-dir tts_eval_10step_dual]
                                               [--input batch_texts.json] [--voices woman,man]
                                               [--limit N] [--force]
"""

import argparse
import base64
import json
import subprocess
import sys
import time
from pathlib import Path

from tts_batch_device import MODEL, QC_ENV, adb, lock_freq, parse_log, restore_freq, temp_guard

ROOT = Path(__file__).resolve().parent.parent
DEV_DIR = "/data/local/tmp/voxcpm-mp"
SEED = 42

VOICES = {
    "woman": {
        "feat": "mock/prompt_feat_woman.npz",
        "text": "希望你以后能够做得比我还好呦。",
    },
    "man": {
        "feat": "mock/prompt_feat_man.npz",
        "text": "至今为止，元气火箭总共发行了两张专辑。",
    },
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="tts_eval_10step_dual")
    ap.add_argument("--input", default="batch_texts.json", help="输入 json（id/original/final）")
    ap.add_argument("--voices", default="woman,man", help="逗号分隔音色（默认 woman,man）")
    ap.add_argument("--timesteps", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（调试用）")
    ap.add_argument("--force", action="store_true", help="忽略断点记录全部重跑")
    ap.add_argument("--governor", choices=("performance", "walt"), default="performance")
    ap.add_argument("--no-temp-guard", dest="temp_guard", action="store_false", default=True,
                    help="关闭条间温度护栏（默认开启）")
    args = ap.parse_args()

    voices = []
    for v in args.voices.split(","):
        v = v.strip()
        if v not in VOICES:
            ap.error(f"未知音色: {v}（可选: {', '.join(VOICES)}）")
        voices.append(v)

    items = json.loads((ROOT / args.input).read_text())
    if args.limit:
        items = items[: args.limit]

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "batch_result.jsonl"
    done: set[tuple[str, int]] = set()
    if jsonl.exists() and not args.force:
        for line in jsonl.read_text().splitlines():
            try:
                rec = json.loads(line)
                if rec.get("ok") and "rtf" in rec:
                    done.add((rec["voice"], rec["id"]))
            except Exception:  # noqa: BLE001 —— jsonl 半行/损坏行跳过
                pass

    # 文本主序：每条文本按 --voices 顺序推理，再处理下一条（用户口径）
    todo = [(voice, it) for it in items
            for voice in voices if (voice, it["id"]) not in done]
    print(f"共 {len(items) * len(voices)} 条，已完成 {len(done)}，待推理 {len(todo)}", flush=True)
    if not todo:
        return

    if args.governor == "performance":
        lock_freq()
    temp_start = adb("dumpsys battery | grep -i temperature").strip()
    print(f"起始 {temp_start}", flush=True)
    n_ok = n_fail = 0
    t_all = time.time()
    with jsonl.open("a") as fj:
        for voice, it in todo:
            tid = it["id"]
            text = it["final"]
            wav_name = f"{voice}-{tid:03d}.wav"
            text_b64 = base64.b64encode(text.encode()).decode()
            pt_b64 = base64.b64encode(VOICES[voice]["text"].encode()).decode()
            dev_cmd = (
                f"cd {DEV_DIR} && echo {text_b64} | base64 -d > out/in.txt "
                f"&& echo {pt_b64} | base64 -d > out/prompt.txt && {QC_ENV} taskset e0 "
                f"./bin/tts-bin --model model/{MODEL} --tokenizer model/voxcpm-tokenizer.gguf "
                f"--prompt-feat {VOICES[voice]['feat']} --prompt-text \"$(cat out/prompt.txt)\" "
                f"--text \"$(cat out/in.txt)\" --seed {SEED} --out out/{wav_name} "
                f"--threads 3 --timesteps {args.timesteps} --backend cpu "
                f"--enable-time-stretch --tempo 0.85 2>&1"
            )
            rec = {"voice": voice, "id": tid, "wav": wav_name,
                   "original": it["original"], "final": text,
                   "prompt_feat": VOICES[voice]["feat"], "prompt_text": VOICES[voice]["text"]}
            if args.temp_guard:
                rec["bigcore_c"] = temp_guard()
            t0 = time.time()
            try:
                log = adb(dev_cmd, timeout=600)
                rec.update(parse_log(log))
                subprocess.run(
                    ["adb", "pull", f"{DEV_DIR}/out/{wav_name}", str(out_dir / wav_name)],
                    capture_output=True, check=True, timeout=120,
                )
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
                print(
                    f"[{voice:5s} {tid:3d}] RTF={rec['rtf']:.3f} 推理={rec['total_ms']:.0f}ms "
                    f"audio={rec['output_s']:.2f}s prefill={rec.get('prefill_ms', -1):.0f}ms "
                    f"total={rec['wallclock_s']}s",
                    flush=True,
                )
            else:
                print(f"[{voice:5s} {tid:3d}] FAIL: {rec['error'][:120]}", flush=True)

    if args.governor == "performance":
        restore_freq()
    bt = adb("dumpsys battery | grep -i temperature").strip()
    print(
        f"\n完成 ok={n_ok} fail={n_fail} 总耗时 {(time.time() - t_all) / 60:.1f} min | 起始 {temp_start} | 结束 {bt}",
        flush=True,
    )


if __name__ == "__main__":
    sys.exit(main())
