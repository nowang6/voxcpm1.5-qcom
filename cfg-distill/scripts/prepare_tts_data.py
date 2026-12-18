#!/usr/bin/env python3
"""tts-data/raw 五个 TTS 原始数据集 → 统一 16kHz mono wav 散文件 + jsonl manifest。

五个数据集的原始形态各异，本脚本分别流式解析并统一落盘：

- AISHELL-3（zh）：HF parquet 分片（audio bytes 内嵌 44.1kHz wav + text 列）
- LibriTTS（en）：tar.gz（24kHz wav + 同名 .normalized.txt，speaker/chapter 目录）
- VCTK（en）：webdataset 风格 tar（48kHz flac + .txt + .speaker_id sidecar）
- WenetSpeech4TTS Premium（zh）：tar.gz ×10（16kHz wav + txts/ 同名 txt，
  txt 为 3 行结构，取第 1 行 ``uttid\\ttext``）
- emilia_en_hq（en）：train/valid jsonl（自带 text/speaker/duration/dnsmos）+ wavs/ 散文件，
  wav 已是 16kHz mono PCM16，走字节复制快路径；自带官方 valid（speaker 与 train 不重叠）

输出布局：

    <out_dir>/audio/<dataset>/<speaker>/<uttid>.wav   # 16kHz mono PCM16 wav
    <out_dir>/manifests/<dataset>.jsonl               # 分集 manifest
    <out_dir>/manifests/train.jsonl                   # 合并 + shuffle（已剔除 val）
    <out_dir>/manifests/val.jsonl                     # 官方 valid 优先，否则每集随机抽 100 条
    <out_dir>/stats.json                              # 各集条数/时长/过滤计数

manifest 每行字段：audio / text / duration / ref_audio / dataset / speaker / uttid，
带官方 valid 的数据集额外带 ``split``（``train`` / ``valid``），
与 scripts/precompute_dit_conditions.py 及 train.py 的输入约定一致。
ref_audio 为同 (dataset, speaker) 组内随机选取的 3-10s 样本（组内独苗或无候选时为空串）。

用法：
    python scripts/prepare_tts_data.py --raw_dir tts-data/raw --out_dir tts-data/processed --num_workers 8
    # 冒烟：每集只处理前 N 条（务必换 --out_dir，否则 partial checkpoint 会把半量当完成）
    python scripts/prepare_tts_data.py --datasets aishell3 --max_per_dataset 50 --out_dir /tmp/tts-smoke
"""

import argparse
import io
import json
import random
import shutil
import tarfile
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

try:
    import soxr  # 高质量快速重采样（比 torchaudio sinc 插值快一个量级）
except ImportError:  # pragma: no cover - 未安装时回退 torchaudio
    soxr = None

# AudioVAE 编码器采样率（见 conf/finetune_example.yaml），输出 wav 统一为该采样率
TARGET_SR = 16_000

# (数据集名, raw 下的相对 shard 路径 glob)；dev/test 分片不入训练，不列出
DATASET_SHARDS = {
    "aishell3": ("AISHELL-3/data/train-*.parquet", "parquet"),
    "librilts": ("LibriTTS/train-clean-*.tar.gz", "tar_pair"),
    "vctk": ("VCTK/audio/train-*.tar", "tar_group"),
    "wenetspeech4tts": ("WenetSpeech4TTS/Premium/WenetSpeech4TTS_Premium_*.tar.gz", "tar_txt_dict"),
    "emilia": (["emilia_en_hq/emilia_en_hq/train.jsonl",
                "emilia_en_hq/emilia_en_hq/valid.jsonl"], "jsonl_wavs"),
}

# 单个 jsonl 太大（emilia train.jsonl 68MB / 17.7w 行）无法按文件分片，
# 按行号取模切成 N 个「虚拟 shard」交给 Pool 并行；每个 worker 各自顺序读一遍 jsonl。
JSONL_VIRTUAL_SHARDS = 32


def _safe_name(s: str) -> str:
    """把 uttid/speaker 收敛为文件系统安全字符串。"""
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in s)


def _decode_to_16k(src) -> np.ndarray:
    """从 bytes 或文件路径解码音频，混单声道并重采样到 16kHz，返回 (time,) float32 数组。"""
    if isinstance(src, bytes | bytearray):
        wav, sr = sf.read(io.BytesIO(src), dtype="float32", always_2d=True)
    else:
        wav, sr = sf.read(str(src), dtype="float32", always_2d=True)
    if wav.shape[1] > 1:
        wav = wav.mean(axis=1, keepdims=True)  # 多声道取平均，混合为单声道
    pcm = wav[:, 0]
    if sr != TARGET_SR:
        if soxr is not None:
            pcm = soxr.resample(pcm, sr, TARGET_SR, quality="HQ")
        else:
            import torch
            import torchaudio

            pcm = torchaudio.functional.resample(
                torch.from_numpy(pcm), sr, TARGET_SR).numpy()
    return np.ascontiguousarray(pcm, dtype=np.float32)


def _wav_path(out_dir, dataset, speaker, uttid):
    return out_dir / "audio" / dataset / _safe_name(speaker) / f"{_safe_name(uttid)}.wav"


def _emit(rows, stats, *, dataset, uttid, speaker, text, src, out_dir, cfg,
          fast_copy=False, extra=None):
    """解码 + 过滤 + 写 wav + 追加 manifest 行。被各数据集处理器共用。

    目标 wav 已存在时（断点续跑）跳过解码与写盘，只读头取时长；
    ``src=None`` 表示调用方已确认目标存在而跳过了读取音频字节。

    ``fast_copy=True`` 时，src 为已落盘的 16kHz mono PCM16 wav 走 shutil 字节复制，
    省掉「解码成 float32 → 写回 PCM16」这一轮 CPU 与精度往返（emilia 走这条）；
    格式不符则自动回退到通用解码路径。
    """
    text = " ".join(str(text).split())  # 归一化空白字符
    if not text:
        stats["empty_text"] += 1
        return
    wav_path = _wav_path(out_dir, dataset, speaker, uttid)
    if src is None or wav_path.exists():
        try:
            info = sf.info(wav_path)
            duration = info.frames / float(info.samplerate)
            stats["reuse_existing"] += 1
        except Exception:  # noqa: BLE001 —— 截断/损坏的缓存文件回退重解码
            # 上次运行被中断时可能留下截断文件；有源字节则重新解码，否则丢弃
            if src is None:
                stats["corrupt_existing"] += 1
                return
            wav_path.unlink(missing_ok=True)
            src = src
        else:
            src = None
    if src is not None:
        duration = None
        if fast_copy and isinstance(src, Path) and src.exists():
            try:
                info = sf.info(src)
            except Exception:  # noqa: BLE001 —— 损坏音频计入 decode_err 后跳过
                stats["decode_err"] += 1
                return
            if (info.samplerate == TARGET_SR and info.channels == 1
                    and info.subtype == "PCM_16"):
                duration = info.frames / float(info.samplerate)
                if duration < cfg["min_dur"]:
                    stats["too_short"] += 1
                    return
                if duration > cfg["max_dur"]:
                    stats["too_long"] += 1
                    return
                wav_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, wav_path)
                stats["fast_copied"] += 1
        if duration is None:  # 快路径未命中或失败 → 通用解码
            try:
                pcm = _decode_to_16k(src)
            except Exception:  # noqa: BLE001 —— 损坏音频计入 decode_err 后跳过
                stats["decode_err"] += 1
                return
            duration = pcm.size / TARGET_SR
            if duration < cfg["min_dur"]:
                stats["too_short"] += 1
                return
            if duration > cfg["max_dur"]:
                stats["too_long"] += 1
                return
            wav_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(wav_path, pcm, TARGET_SR, subtype="PCM_16")
    row = {
        "audio": str(wav_path),
        "text": text,
        "duration": round(duration, 3),
        "ref_audio": "",  # 稍后统一做同 speaker 配对
        "dataset": dataset,
        "speaker": speaker,
        "uttid": uttid,
    }
    if extra:
        row.update(extra)
    rows.append(row)


# ---------------------------------------------------------------------------
# 各数据集 shard 处理器（multiprocessing worker，输入一个 shard，返回 rows）
# ---------------------------------------------------------------------------

def _aishell3_shard(shard, out_dir, cfg):
    """HF parquet 分片：audio.bytes 内嵌 44.1kHz wav；speaker 取文件名前 7 字符（SSBxxxx）。"""
    rows, stats = [], Counter()
    pf = pq.ParquetFile(shard)
    for batch in pf.iter_batches(batch_size=256, columns=["audio", "text"]):
        d = batch.to_pydict()
        for audio, text in zip(d["audio"], d["text"], strict=False):
            stem = Path(audio["path"]).stem  # 形如 SSB00050001
            _emit(rows, stats, dataset="aishell3", uttid=stem, speaker=stem[:7],
                  text=text, src=audio["bytes"], out_dir=out_dir, cfg=cfg)
            if cfg["max_per_dataset"] and len(rows) >= cfg["max_per_dataset"]:
                return rows, stats
    return rows, stats


def _librilts_shard(shard, out_dir, cfg):
    """LibriTTS tar.gz：utt.wav 与 utt.normalized.txt 同名配对，单遍流式 + dict 缓冲先到半边。"""
    rows, stats = [], Counter()
    pend = {}  # uttid -> {"wav": bytes, "speaker": str} 或 {"text": str, "speaker": str}
    with tarfile.open(shard, "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            # 路径布局：[./]LibriTTS/<split>/<speaker>/<chapter>/<file>
            # 注意 tar 成员可能带 "./" 前缀导致层级偏移，speaker 统一从 uttid
            # 首段解析（LibriTTS 命名惯例 <speaker>_<chapter>_xxxxxx_xxxxxx）
            parts = m.name.split("/")
            if len(parts) < 5:
                continue
            fname = parts[-1]
            if fname.endswith(".normalized.txt"):
                uttid = fname[: -len(".normalized.txt")]
                kind, value = "text", tf.extractfile(m).read().decode("utf-8", "replace")
            elif fname.endswith(".wav"):
                uttid = fname[: -len(".wav")]
                # 目标已存在（断点续跑）时不读字节，gzip 流里这是最大开销
                if _wav_path(out_dir, "librilts", uttid.split("_")[0], uttid).exists():
                    kind, value = "wav", None
                else:
                    kind, value = "wav", tf.extractfile(m).read()
            else:
                continue
            speaker = uttid.split("_")[0]
            if uttid in pend and ("wav" if kind == "text" else "text") in pend[uttid]:
                other = pend.pop(uttid)
                wav_bytes = value if kind == "wav" else other["wav"]
                text = value if kind == "text" else other["text"]
                _emit(rows, stats, dataset="librilts", uttid=uttid, speaker=speaker,
                      text=text, src=wav_bytes, out_dir=out_dir, cfg=cfg)
                if cfg["max_per_dataset"] and len(rows) >= cfg["max_per_dataset"]:
                    return rows, stats
            else:
                pend.setdefault(uttid, {"speaker": speaker})[kind] = value
    stats["no_text"] += sum(1 for v in pend.values() if "wav" in v)
    stats["no_audio"] += sum(1 for v in pend.values() if "text" in v)
    return rows, stats


def _vctk_shard(shard, out_dir, cfg):
    """VCTK webdataset tar：同 basename 的 .flac/.txt/.speaker_id 为一组，组齐即 emit。"""
    rows, stats = [], Counter()
    groups = defaultdict(dict)  # basename -> {"flac": bytes, "txt": str, "speaker": str}
    shard_stem = Path(shard).stem  # basename 跨 shard 重复，uttid 需带 shard 前缀
    with tarfile.open(shard, "r") as tf:
        for m in tf:
            if not m.isfile():
                continue
            stem, dot, ext = m.name.rpartition(".")
            if not dot:
                continue
            g = groups[stem]
            if ext == "flac":
                g["flac"] = tf.extractfile(m).read()
            elif ext == "txt":
                g["txt"] = tf.extractfile(m).read().decode("utf-8", "replace")
            elif ext == "speaker_id":
                g["speaker"] = tf.extractfile(m).read().decode("utf-8", "replace").strip()
            else:
                continue
            if "flac" in g and "txt" in g and "speaker" in g:
                _emit(rows, stats, dataset="vctk", uttid=f"{shard_stem}_{stem}",
                      speaker=g["speaker"], text=g["txt"], src=g["flac"],
                      out_dir=out_dir, cfg=cfg)
                del groups[stem]
                if cfg["max_per_dataset"] and len(rows) >= cfg["max_per_dataset"]:
                    return rows, stats
    stats["incomplete_group"] += len(groups)
    return rows, stats


def _wenetspeech_speaker(uttid: str) -> str:
    """WenetSpeech uttid 形如 ``Y0000001053_1mFkkQf8so4_S00417``，前两段为视频 id，
    同一视频大概率单 speaker，用它作伪 speaker（比首段频道级分组更准确）。"""
    return "_".join(uttid.split("_")[:2])


def _wenetspeech_shard(shard, out_dir, cfg):
    """WenetSpeech4TTS tar.gz：txts/<uttid>.txt（第 1 行 ``uttid\\ttext``）与 wavs/<uttid>.wav 配对。

    tar 内 wavs/ 通常先于 txts/ 出现且 gzip 流不可回退，故 txt 直接入内存 dict，
    先到的 wav 落临时文件，shard 末尾用完整 txt dict 补处理（「尾处理」）。
    """
    rows, stats = [], Counter()
    texts = {}   # uttid -> text
    pending = {}  # uttid -> 临时 wav 路径
    tmp_dir = out_dir / "_tmp" / Path(shard).stem
    with tarfile.open(shard, "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            uttid = Path(m.name).stem
            if "/txts/" in m.name:
                first_line = tf.extractfile(m).read().decode("utf-8", "replace").split("\n", 1)[0]
                parts = first_line.split("\t")
                texts[uttid] = parts[1] if len(parts) >= 2 else ""
            elif "/wavs/" in m.name and m.name.endswith(".wav"):
                # 目标已存在（断点续跑）时不读字节也不落临时文件
                if _wav_path(out_dir, "wenetspeech4tts", _wenetspeech_speaker(uttid), uttid).exists():
                    if uttid in texts:
                        _emit(rows, stats, dataset="wenetspeech4tts", uttid=uttid,
                              speaker=_wenetspeech_speaker(uttid),
                              text=texts[uttid], src=None,
                              out_dir=out_dir, cfg=cfg)
                    else:
                        pending[uttid] = None  # 尾处理时按已存在处理
                elif uttid in texts:
                    _emit(rows, stats, dataset="wenetspeech4tts", uttid=uttid,
                          speaker=_wenetspeech_speaker(uttid),
                          text=texts[uttid], src=tf.extractfile(m).read(),
                          out_dir=out_dir, cfg=cfg)
                else:
                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    tmp_path = tmp_dir / f"{uttid}.wav"
                    tmp_path.write_bytes(tf.extractfile(m).read())
                    pending[uttid] = tmp_path
                if cfg["max_per_dataset"] and len(rows) >= cfg["max_per_dataset"]:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    return rows, stats
    # 尾处理：wav 先于 txt 到达的样本
    for uttid, tmp_path in pending.items():
        text = texts.get(uttid)
        if text is None:
            stats["no_text"] += 1
            continue
        # tmp_path 为 None 表示目标 wav 已存在，直接复用
        _emit(rows, stats, dataset="wenetspeech4tts", uttid=uttid,
              speaker=_wenetspeech_speaker(uttid), text=text, src=tmp_path,
              out_dir=out_dir, cfg=cfg)
        if cfg["max_per_dataset"] and len(rows) >= cfg["max_per_dataset"]:
            break
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return rows, stats


def _emilia_shard(shard, out_dir, cfg):
    """emilia_en_hq：jsonl 元数据 + 同级 ``wavs/`` 散文件（已 16kHz mono PCM16）。

    ``shard`` 形如 ``<jsonl 路径>#p007-of-032``，表示只处理第 007 片
    （行号 % 32 == 7），让单个大 jsonl 也能 shard 级并行。

    jsonl 的 ``audio`` 是数据生产机上的绝对路径（``/data/datasets/...``），本地按
    basename 回落到同级 ``wavs/``；``duration`` 以 wav 头为准（源 jsonl 有轻微偏差）。
    train/valid 的区别体现在行内 ``split`` 字段上，供 write_manifests 分流验证集。
    """
    rows, stats = [], Counter()
    path, _, part = str(shard).partition("#")
    jsonl = Path(path)
    wavs_dir = jsonl.parent / "wavs"
    index, total = (int(x) for x in (part or "p000-of-001").removeprefix("p").split("-of-"))
    split = "valid" if jsonl.stem.startswith("valid") else "train"
    min_dnsmos = cfg.get("min_dnsmos") or 0.0
    with open(jsonl, encoding="utf-8") as f:
        for lineno, line in enumerate(f):
            if lineno % total != index:
                continue
            r = json.loads(line)
            if float(r.get("dnsmos") or 0.0) < min_dnsmos:
                stats["low_dnsmos"] += 1
                continue
            uttid = Path(r["audio"]).stem
            src = wavs_dir / f"{uttid}.wav"
            if not src.exists():
                stats["missing_wav"] += 1
                continue
            _emit(rows, stats, dataset="emilia", uttid=uttid,
                  speaker=str(r["speaker"]).removeprefix("emilia_"),
                  text=r["text"], src=src, out_dir=out_dir, cfg=cfg,
                  fast_copy=True, extra={"split": split})
            if cfg["max_per_dataset"] and len(rows) >= cfg["max_per_dataset"]:
                return rows, stats
    return rows, stats


_SHARD_HANDLERS = {
    "parquet": _aishell3_shard,
    "tar_pair": _librilts_shard,
    "tar_group": _vctk_shard,
    "tar_txt_dict": _wenetspeech_shard,
    "jsonl_wavs": _emilia_shard,
}


def _worker(task):
    """multiprocessing worker：处理一个 shard，异常时返回错误信息而不中断整体任务。"""
    dataset, shard, kind, out_dir, cfg = task
    try:
        rows, stats = _SHARD_HANDLERS[kind](Path(shard), Path(out_dir), cfg)
        return dataset, shard, rows, stats, ""
    except Exception as e:  # noqa: BLE001 - 单 shard 失败不应拖垮整个任务
        return dataset, shard, [], Counter({"worker_error": 1}), f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# ref_audio 配对 / manifest 输出
# ---------------------------------------------------------------------------

def assign_ref_audio(rows, ref_min_dur, ref_max_dur, seed):
    """为每条样本在同 (dataset, speaker) 组内随机配对一条 3-10s 的 ref_audio。"""
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["dataset"], r["speaker"])].append(i)
    rng = random.Random(seed)
    n_paired = 0
    for idxs in groups.values():
        # 组内符合 prompt 时长区间的候选
        cand = [i for i in idxs if ref_min_dur <= rows[i]["duration"] <= ref_max_dur]
        for i in idxs:
            pool = [c for c in cand if c != i]
            if pool:
                rows[i]["ref_audio"] = rows[rng.choice(pool)]["audio"]
                n_paired += 1
    return n_paired


def write_manifests(rows_by_dataset, out_dir, val_per_dataset, seed):
    """写分集 manifest、合并 train.jsonl（shuffle）、val.jsonl 与 stats.json。

    行内带 ``split`` 且存在 valid 的数据集（emilia）用官方 valid 原样作验证集，
    speaker 与 train 不重叠；其余数据集维持「每集随机抽 val_per_dataset 条」。
    """
    man_dir = out_dir / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    train_rows, val_rows = [], []
    stats = {}
    for dataset, rows in sorted(rows_by_dataset.items()):
        rows = list(rows)
        rng.shuffle(rows)
        official = [r for r in rows if r.get("split") == "valid"]
        if official:
            part_val = official
            part_train = [r for r in rows if r.get("split") != "valid"]
        else:
            n_val = min(val_per_dataset, len(rows))
            part_val, part_train = rows[:n_val], rows[n_val:]
        val_rows.extend(part_val)
        train_rows.extend(part_train)
        with open(man_dir / f"{dataset}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[dataset] = {
            "samples": len(rows),
            "hours": round(sum(r["duration"] for r in rows) / 3600, 2),
            "with_ref": sum(1 for r in rows if r["ref_audio"]),
            "speakers": len({r["speaker"] for r in rows}),
        }
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    for name, part in (("train", train_rows), ("val", val_rows)):
        with open(man_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["train"] = {"samples": len(train_rows),
                      "hours": round(sum(r["duration"] for r in train_rows) / 3600, 2)}
    stats["val"] = {"samples": len(val_rows)}
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return stats


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw_dir", default="tts-data/raw")
    p.add_argument("--out_dir", default="tts-data/processed")
    p.add_argument("--datasets", nargs="+", default=list(DATASET_SHARDS), choices=list(DATASET_SHARDS),
                   help="只处理指定数据集（默认全部）")
    p.add_argument("--num_workers", type=int, default=8, help="shard 级并行进程数")
    p.add_argument("--min_dur", type=float, default=1.0)
    p.add_argument("--max_dur", type=float, default=30.0)
    p.add_argument("--ref_min_dur", type=float, default=3.0, help="ref_audio 候选的最小时长")
    p.add_argument("--ref_max_dur", type=float, default=10.0, help="ref_audio 候选的最大时长")
    p.add_argument("--val_per_dataset", type=int, default=100,
                   help="随机抽验证集的每集条数（数据集自带官方 valid 时忽略）")
    p.add_argument("--min_dnsmos", type=float, default=0.0,
                   help="emilia 专用：dnsmos 低于该值的样本丢弃（0=不过滤）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_per_dataset", type=int, default=0, help="冒烟调试：每 shard 最多处理 N 条（0=不限）")
    return p.parse_args()


def main():
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir).resolve()  # manifest 中写绝对路径，训练时与 cwd 无关
    cfg = vars(args)

    # shard 级断点续跑：每个 shard 完成即写 manifests/_partial/<dataset>__<shard>.jsonl；
    # 重启时加载已有 partial 并跳过对应 shard（其 wav 已落盘，_emit 会直接复用）
    partial_dir = out_dir / "manifests" / "_partial"
    partial_dir.mkdir(parents=True, exist_ok=True)

    def _partial_path(dataset, shard):
        # 虚拟 shard 标签带 "#"，转成文件名安全的 "__"
        stem = Path(shard).stem.replace("#", "__")
        return partial_dir / f"{dataset}__{stem}.jsonl"

    # 收集全部 shard 任务（跳过已有 partial 的）
    tasks = []
    rows_by_dataset = defaultdict(list)
    filter_stats = defaultdict(Counter)
    n_resumed = 0
    for dataset in args.datasets:
        pattern, kind = DATASET_SHARDS[dataset]
        patterns = [pattern] if isinstance(pattern, str) else pattern
        shards = sorted({s for pat in patterns for s in raw_dir.glob(pat)})
        if not shards:
            print(f"[warn] {dataset}: 未找到 shard（{raw_dir / patterns}）", flush=True)
        for shard in shards:
            # 单 jsonl 切虚拟 shard 供 Pool 并行；冒烟模式切 1 片即可
            if kind == "jsonl_wavs":
                n = 1 if args.max_per_dataset else JSONL_VIRTUAL_SHARDS
                shards_of_file = [f"{shard}#p{i:03d}-of-{n:03d}" for i in range(n)]
            else:
                shards_of_file = [shard]
            for sub in shards_of_file:
                pp = _partial_path(dataset, sub)
                if pp.exists():
                    with open(pp, encoding="utf-8") as f:
                        rows = [json.loads(line) for line in f]
                    rows_by_dataset[dataset].extend(rows)
                    n_resumed += 1
                    continue
                tasks.append((dataset, str(sub), kind, str(out_dir), cfg))
    print(
        f"共 {len(tasks)} 个 shard 待处理（{n_resumed} 个从 checkpoint 恢复），{args.num_workers} 个 worker",
        flush=True,
    )

    # shard 级并行处理，汇总 rows 与过滤统计
    with Pool(args.num_workers) as pool:
        for dataset, shard, rows, stats, err in pool.imap_unordered(_worker, tasks):
            if err:
                print(f"[error] {shard}: {err}", flush=True)
            rows_by_dataset[dataset].extend(rows)
            filter_stats[dataset].update(stats)
            if not err:
                # 原子写 partial checkpoint，进程被 kill 也不会留下半个文件
                pp = _partial_path(dataset, shard)
                tmp = pp.with_suffix(".jsonl.tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                tmp.rename(pp)
            print(f"[done] {dataset} {Path(shard).name}: +{len(rows)} 条 {dict(stats)}", flush=True)

    # 同 speaker ref_audio 配对 + 写 manifest
    all_rows = [r for rows in rows_by_dataset.values() for r in rows]
    n_paired = assign_ref_audio(all_rows, args.ref_min_dur, args.ref_max_dur, args.seed)
    print(f"ref_audio 配对：{n_paired}/{len(all_rows)}", flush=True)
    stats = write_manifests(rows_by_dataset, out_dir, args.val_per_dataset, args.seed)
    for dataset, c in sorted(filter_stats.items()):
        stats[dataset]["filtered"] = dict(c)
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    print(f"完成。manifest 目录：{out_dir / 'manifests'}", flush=True)


if __name__ == "__main__":
    main()
