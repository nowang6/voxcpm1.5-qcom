#!/usr/bin/env python3
"""tts_input.json 的 final 字段批量上板推理：145 条逐条 tts-bin → wav + 耗时 jsonl。

- 在役配置：cpu backend / timesteps 10 / tempo 0.85 / DiT_QC=cpu_q4+mlp / PREFILL_QC=cpu_q8
- 文本经 base64 写入设备文件，规避引号/换行的 adb 多层转义问题
- 断点续跑：jsonl 已有的 id 跳过（--force 重跑）
- RTF = (prefill + decode) / 变速后音频时长，与 bench_rtf.sh 一致

用法: python3 scripts/tts_batch_device.py [--out-dir tts_eval] [--limit N] [--force]
"""

import argparse
import base64
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEV_DIR = "/data/local/tmp/voxcpm-mp"
MODEL = "voxcpm1-0.5b-distill-unified-q4_0.gguf"
SEED = 42
QC_ENV = "LD_LIBRARY_PATH=lib OMP_NUM_THREADS=3 VOXCPM_DIT_QC=cpu_q4 VOXCPM_DIT_QC_SCOPE=mlp VOXCPM_PREFILL_QC=cpu_q8"

FIELD_PATTERNS = {
    "load_ms": r"模型加载 ([0-9.]+) ms",
    "prefill_ms": r"\| prefill ([0-9.]+) ms",
    "decode_ms": r"\| decoder\(AR\+VAE\) ([0-9.]+) ms",
    "raw_s": r"raw_s=([0-9.]+)",
    "output_s": r"output_s=([0-9.]+)",
    "frames": r"帧数=([0-9]+)",
}


def adb(*args: str, timeout: int = 600) -> str:
    r = subprocess.run(["adb", "shell", *args], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"adb {args} 失败 rc={r.returncode}: {r.stderr[:300]}")
    return r.stdout


FREQ_LOOP = "for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo {g} > $c; done"
BIGCORE_TEMP_LOOP = (
    "for z in /sys/class/thermal/thermal_zone*; do "
    "case $(cat $z/type) in cpu-1-*) cat $z/temp;; esac; done"
)


def lock_freq() -> None:
    adb(FREQ_LOOP.format(g="performance"))


def restore_freq() -> None:
    adb(FREQ_LOOP.format(g="walt"))


def bigcore_temp() -> float:
    """大核簇（cpu-1-*，A720）当前最高温度，摄氏度；读不到返回 nan。"""
    out = adb(BIGCORE_TEMP_LOOP, timeout=30)
    vals = [float(v) / 1000.0 for v in out.split()]
    return max(vals) if vals else float("nan")


def temp_guard(high: float = 42.0, low: float = 35.0, wait_s: int = 30) -> float:
    """条间温度护栏：大核 ≥ high 暂停至 ≤ low 再继续（热降频会让 RTF 虚高 ~2×）。

    阈值实测依据（SM6650，2026-12-07）：大核 33–36°C 起跑全程快口径（RTF≈0.9）；
    42–48°C 起跑长文本中段自热即进降频区（RTF 虚高至 ~2×），翻转区在 ±3°C 量级。
    """
    t = bigcore_temp()
    if t < high:
        return t
    while t > low:
        print(f"[温度护栏] 大核 {t:.1f}°C ≥ {high}°C，暂停 {wait_s}s …", flush=True)
        time.sleep(wait_s)
        t = bigcore_temp()
    print(f"[温度护栏] 大核 {t:.1f}°C ≤ {low}°C，恢复推理", flush=True)
    return t


def parse_log(log: str) -> dict:
    """与 rtf.awk 一致，合并日志取最后一轮，避免跨轮拼接计时。"""
    start = log.rfind("[tts] 帧数=")
    if start >= 0:
        log = log[start:]
    rec = {}
    for key, pat in FIELD_PATTERNS.items():
        m = re.search(pat, log)
        if m:
            rec[key] = float(m.group(1)) if key != "frames" else int(m.group(1))
    if "prefill_ms" not in rec or "decode_ms" not in rec or rec.get("output_s", 0) <= 0:
        raise ValueError(f"缺少串行 prefill、decoder 或有效输出时长: {log[-300:]}")
    rec["total_ms"] = rec["prefill_ms"] + rec["decode_ms"]
    rec["rtf"] = rec["total_ms"] / (1000 * rec["output_s"])
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="tts_eval")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（调试用）")
    ap.add_argument("--timesteps", type=int, default=10, help="DiT ODE 步数（在役基准 10）")
    ap.add_argument("--force", action="store_true", help="忽略断点记录全部重跑")
    args = ap.parse_args()

    items = json.loads((ROOT / "tts_input.json").read_text())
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
    if not todo:
        return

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
            b64 = base64.b64encode(text.encode()).decode()
            dev_cmd = (
                f"cd {DEV_DIR} && echo {b64} | base64 -d > out/in.txt && {QC_ENV} taskset e0 "
                f"./bin/tts-bin --model model/{MODEL} --tokenizer model/voxcpm-tokenizer.gguf "
                '--prompt-feat zero_shot_prompt_feat.npz --prompt-text "$(cat zero_shot_prompt.txt)" '
                f"--text \"$(cat out/in.txt)\" --seed {SEED} --out out/{wav_name} "
                f"--threads 3 --timesteps {args.timesteps} --backend cpu --enable-time-stretch --tempo 0.85 2>&1"
            )
            rec = {"id": tid, "wav": wav_name, "original": it["original"], "final": text}
            t0 = time.time()
            try:
                log = adb(dev_cmd, timeout=600)
                rec.update(parse_log(log))
                # 变速后 wav 取回（时长与 output_s 一致性由本地 wave 复核）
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
                    f"[{tid:3d}] RTF={rec['rtf']:.3f} 推理={rec['total_ms']:.0f}ms "
                    f"audio={rec['output_s']:.2f}s prefill={rec.get('prefill_ms', -1):.0f}ms "
                    f"total={rec['wallclock_s']}s",
                    flush=True,
                )
            else:
                print(f"[{tid:3d}] FAIL: {rec['error'][:120]}", flush=True)

    restore_freq()
    bt = adb("dumpsys battery | grep -i temperature").strip()
    print(
        f"\n完成 ok={n_ok} fail={n_fail} 总耗时 {(time.time() - t_all) / 60:.1f} min | 起始 {temp_start} | 结束 {bt}",
        flush=True,
    )


if __name__ == "__main__":
    sys.exit(main())
