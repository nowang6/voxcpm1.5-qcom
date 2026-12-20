#!/usr/bin/env python3
"""K12 教材 TTS 音频（k12_tts_out）→ 蒸馏训练清单，音频原地引用、不复制。

数据布局：
    <wav_dir>/NNNNNN.wav                # 6 位序号，44.1kHz mono PCM16（已是 AudioVAE 采样率，不重采样）
    <wav_dir>/k12_tts_input.json        # [{"id", "original", "rebuilt", "tn", "final", ...}, ...]
                                        # id 与文件名序号一致；默认取 ``final``（文本规整后实际送入 TTS 的文本）
    --chunks_jsonl（可选）               # K12textbook/out/k12_tts_chunks_clean.jsonl，按行号补 book_id / 学段

单一音色合成：所有样本记为同一 speaker，ref_audio 在全体内按 3-10s 随机配对（与推理时的克隆场景一致）。
输出标准 manifest（audio / text / duration / ref_audio / dataset / speaker / uttid），可直接交给
scripts/precompute_dit_conditions.py。

用法：
    PYTHONPATH=. python scripts/build_k12_manifest.py \
        --wav_dir /data/datasets/cfg-distill/voxcpm1.5/k12_tts_out \
        --out_dir /data/datasets/cfg-distill/voxcpm1.5/k12-manifest
"""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_tts_data import TARGET_SR, assign_ref_audio, write_manifests  # noqa: E402

DEFAULT_WAV_DIR = "/data/datasets/cfg-distill/voxcpm1.5/k12_tts_out"
DEFAULT_CHUNKS = "/data/datasets/K12textbook/out/k12_tts_chunks_clean.jsonl"
DATASET = "k12tts"


def write_snapshot_meta(out_dir: Path, seed: int):
    manifests = {}
    for path in sorted((out_dir / "manifests").glob("*.jsonl")):
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        with path.open("rb") as f:
            manifests[path.name] = {"rows": sum(1 for _ in f), "sha256": digest}
    (out_dir / "__meta__.json").write_text(json.dumps({"seed": seed, "manifests": manifests}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wav_dir", default=DEFAULT_WAV_DIR)
    p.add_argument("--input_json", default=None, help="默认 <wav_dir>/k12_tts_input.json")
    p.add_argument("--chunks_jsonl", default=DEFAULT_CHUNKS, help="按行号补 book_id / 学段；传空串关闭")
    p.add_argument("--text_field", default="final", choices=["final", "tn", "rebuilt", "original"])
    p.add_argument("--out_dir", default="/data/datasets/cfg-distill/voxcpm1.5/k12-manifest")
    p.add_argument("--speaker", default=DATASET, help="单一音色名，ref_audio 只在同 speaker 内配对")
    p.add_argument("--min_dur", type=float, default=1.0)
    p.add_argument("--max_dur", type=float, default=30.0)
    p.add_argument("--ref_min_dur", type=float, default=3.0)
    p.add_argument("--ref_max_dur", type=float, default=10.0)
    p.add_argument("--val_samples", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} 已有数据，拒绝重划验证集。请换 --out_dir 并生成新的 LMDB")
    wav_dir = Path(args.wav_dir).resolve()
    input_json = Path(args.input_json) if args.input_json else wav_dir / "k12_tts_input.json"
    with open(input_json, encoding="utf-8") as f:
        entries = {int(e["id"]): e for e in json.load(f)}
    print(f"input entries: {len(entries)} from {input_json}", flush=True)

    chunks = {}
    if args.chunks_jsonl:
        with open(args.chunks_jsonl, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                r = json.loads(line)
                chunks[i] = {"book_id": r.get("book_id"), "stage": r.get("subset")}
        print(f"chunks: {len(chunks)} from {args.chunks_jsonl}", flush=True)

    wavs = sorted(wav_dir.glob("*.wav"))
    print(f"wavs: {len(wavs)} in {wav_dir}", flush=True)
    rows, stats = [], Counter()
    for w in wavs:
        uttid = w.stem
        try:
            idx = int(uttid)
        except ValueError:
            stats["bad_name"] += 1
            continue
        e = entries.get(idx)
        if e is None or not str(e.get(args.text_field, "")).strip():
            stats["no_text"] += 1
            continue
        info = sf.info(w)
        if info.samplerate != TARGET_SR or info.channels != 1:
            raise ValueError(f"{w}: {info.samplerate} Hz / {info.channels} ch，预期 {TARGET_SR} Hz mono；请先重采样")
        duration = info.frames / float(info.samplerate)
        if duration < args.min_dur:
            stats["too_short"] += 1
            continue
        if duration > args.max_dur:
            stats["too_long"] += 1
            continue
        row = {
            "audio": str(w),
            "text": " ".join(str(e[args.text_field]).split()),
            "duration": round(duration, 3),
            "ref_audio": "",
            "dataset": DATASET,
            "speaker": args.speaker,
            "uttid": uttid,
        }
        if idx in chunks:
            row.update(chunks[idx])
        rows.append(row)
    print(f"kept {len(rows)} rows, {sum(r['duration'] for r in rows) / 3600:.2f} h, filtered {dict(stats)}", flush=True)

    n_paired = assign_ref_audio(rows, args.ref_min_dur, args.ref_max_dur, args.seed)
    print(f"ref_audio 配对：{n_paired}/{len(rows)}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifests").mkdir()  # 独占此快照，防止并发覆盖
    summary = write_manifests({DATASET: rows}, out_dir, args.val_samples, args.seed)
    summary[DATASET]["filtered"] = dict(stats)
    summary[DATASET]["stage"] = dict(Counter(r.get("stage") for r in rows))
    summary[DATASET]["source"] = {"wav_dir": str(wav_dir), "input_json": str(input_json), "text_field": args.text_field}
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    write_snapshot_meta(out_dir, args.seed)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
