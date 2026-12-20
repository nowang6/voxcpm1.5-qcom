#!/usr/bin/env python3
"""raw_dir 下五个 TTS 原始数据集 → 统一 44.1kHz mono wav 散文件 + jsonl manifest。

目标采样率等于 VoxCPM1.5 AudioVAE 的 44100 Hz（VoxCPM-0.5B 为 16000 Hz，两套产物不可混用）。
五个数据集的原始形态各异，本脚本分别流式解析并统一落盘：

- AISHELL-3（zh）：HF parquet 分片（audio bytes 内嵌 44.1kHz wav + text 列，无需重采样）
- LibriTTS（en）：tar.gz（24kHz wav + 同名 .normalized.txt，speaker/chapter 目录）
- VCTK（en）：webdataset 风格 tar（48kHz flac + .txt + .speaker_id sidecar）
- WenetSpeech4TTS Premium（zh）：tar.gz ×10（16kHz wav + txts/ 同名 txt，
  txt 为 3 行结构，取第 1 行 ``uttid\\ttext``）
- emilia_en_hq（en）：train/valid jsonl（自带 text/speaker/duration/dnsmos）+ wavs/ 散文件
  （16kHz mono PCM16，需重采样）；自带官方 valid（speaker 与 train 不重叠）

除 AISHELL-3 外都是重采样：16kHz 源（WenetSpeech、emilia，约占 v2 配方 79% 时长）重采样后
带宽仍限 8kHz，与 1.5 AudioVAE 的全带训练分布不同，是已知的分布偏移风险。

输出布局：

    <out_dir>/audio/<dataset>/<speaker>/<uttid>.wav   # 44.1kHz mono PCM16 wav
    <out_dir>/manifests/<dataset>.jsonl               # 分集 manifest
    <out_dir>/manifests/train.jsonl                   # 合并 + shuffle（已剔除 val）
    <out_dir>/manifests/val.jsonl                     # 官方 valid 优先，否则每集随机抽 100 条
    <out_dir>/manifests/_mode.json                    # 运行模式护栏（全量/子集、源清单、采样率、
                                                      # 每 shard 上限、数据集并集）
    <out_dir>/stats.json                              # 各集条数/时长/过滤计数

manifest 每行字段：audio / text / duration / ref_audio / dataset / speaker / uttid，
带官方 valid 的数据集额外带 ``split``（``train`` / ``valid``），
与 scripts/precompute_dit_conditions.py 及 train.py 的输入约定一致。
ref_audio 为同 (dataset, speaker) 组内随机选取的 3-10s 样本（排除自身 uttid 后无候选时为空串）。

子集模式（``--subset_manifest``）：只整理给定清单（如历史 demo 子集的 train/val.jsonl）中
出现过的 uttid 及其 ref_audio，并把清单逐行重写到新目录（text/duration/配对/划分原样保留）。
tar 型数据集在读取字节前就跳过子集外成员，避免 WenetSpeech 整 shard（约 11 GB）落临时文件。

用法：
    # 全量（约 580 GB wav，务必放 /data）
    python scripts/prepare_tts_data.py --out_dir /data/datasets/cfg-distill/voxcpm1.5/processed-full-44k --num_workers 8
    # 子集：按历史 1/20 demo 清单重建 44.1kHz 版本
    python scripts/prepare_tts_data.py --out_dir /data/datasets/cfg-distill/voxcpm1.5/processed-subset20-44k \\
        --subset_manifest <demo>/manifests/train.jsonl <demo>/manifests/val.jsonl
    # 冒烟：每个 shard 只处理前 N 条（注意是每 shard 而非每集；务必换 --out_dir，_mode.json 会拒绝混用）
    python scripts/prepare_tts_data.py --datasets aishell3 --max_per_dataset 50 --out_dir /tmp/tts-smoke
"""

import argparse
import io
import json
import random
import shutil
import tarfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr  # 高质量快速重采样（与 VoxCPM1.5 原仓的提示音频处理一致）

# VoxCPM1.5 AudioVAE 编码器采样率，输出 wav 统一为该采样率
TARGET_SR = 44_100

# tar.gz 流式读取的文件缓冲：tarfile 默认经 8 KB 的 BufferedReader 读压缩流，配 128 KB 的内核
# readahead 在机械盘上只有约 18 MB/s（~230 IOPS × 128 KB）；16 MB 缓冲让单次 read 变成大块顺序读，
# 实测 WenetSpeech shard 约 200 MB/s。
TAR_STREAM_BUF = 16 << 20


@contextmanager
def _open_tar_stream(shard):
    """流式（``r|gz``）打开 tar.gz，底层文件带大缓冲；退出 with 时一并关闭底层文件。"""
    with open(shard, "rb", buffering=TAR_STREAM_BUF) as f, tarfile.open(fileobj=f, mode="r|gz") as tf:
        yield tf

# (数据集名, raw_dir 下的相对 shard 路径 glob)；dev/test 分片不入训练，不列出
# 默认 raw_dir=/data/datasets，布局与共享存储一致
DATASET_SHARDS = {
    "aishell3": ("AISHELL-3/data/train-*.parquet", "parquet"),
    "librilts": ("LibriTTS/train-clean-*.tar.gz", "tar_pair"),
    "vctk": ("VCTK/audio/train-*.tar", "tar_group"),
    "wenetspeech4tts": ("WenetSpeech4TTS/Premium/WenetSpeech4TTS_Premium_*.tar.gz", "tar_txt_dict"),
    "emilia": (["emilia_en_hq/train.jsonl", "emilia_en_hq/valid.jsonl"], "jsonl_wavs"),
}

# 单个 jsonl 太大（emilia train.jsonl 68MB / 17.7w 行）无法按文件分片，
# 按行号取模切成 N 个「虚拟 shard」交给 Pool 并行；每个 worker 各自顺序读一遍 jsonl。
JSONL_VIRTUAL_SHARDS = 32


def _safe_name(s: str) -> str:
    """把 uttid/speaker 收敛为文件系统安全字符串。"""
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in s)


def _in_subset(cfg: dict, dataset: str, uttid: str) -> bool:
    """子集模式下判断 uttid 是否在整理范围内；非子集模式恒为 True。"""
    subset = cfg.get("subset")
    return subset is None or _safe_name(uttid) in subset.get(dataset, ())


def load_subset_keys(paths):
    """从若干 manifest 收集子集键：``{dataset: {safe_uttid, ...}}``。

    同时收入每行的 ``ref_audio``（路径布局 ``audio/<dataset>/<speaker>/<uttid>.wav``），
    仅作参考音频的文件也必须整理出来。
    """
    keys = defaultdict(set)
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                keys[r["dataset"]].add(_safe_name(r["uttid"]))
                ref = r.get("ref_audio")
                if ref:
                    ref = Path(ref)
                    keys[ref.parent.parent.name].add(ref.stem)  # 目录名即 dataset，文件名已是 safe uttid
    return dict(keys)


def _decode_to_target_sr(src) -> np.ndarray:
    """从 bytes 或文件路径解码音频，混单声道并重采样到 TARGET_SR，返回 (time,) float32 数组。"""
    if isinstance(src, bytes | bytearray):
        wav, sr = sf.read(io.BytesIO(src), dtype="float32", always_2d=True)
    else:
        wav, sr = sf.read(str(src), dtype="float32", always_2d=True)
    if wav.shape[1] > 1:
        wav = wav.mean(axis=1, keepdims=True)  # 多声道取平均，混合为单声道
    pcm = wav[:, 0]
    if sr != TARGET_SR:
        pcm = soxr.resample(pcm, sr, TARGET_SR, quality="HQ")
    return np.ascontiguousarray(pcm, dtype=np.float32)


def _wav_path(out_dir, dataset, speaker, uttid):
    return out_dir / "audio" / dataset / _safe_name(speaker) / f"{_safe_name(uttid)}.wav"


def check_cached_wav(path, info):
    if info.samplerate != TARGET_SR or info.channels != 1 or info.subtype != "PCM_16":
        raise ValueError(f"{path}: {info.samplerate} Hz / {info.channels} ch / {info.subtype}，"
                         f"预期 {TARGET_SR} Hz mono PCM16，请换 --out_dir")


def _emit(rows, stats, *, dataset, uttid, speaker, text, src, out_dir, cfg,
          fast_copy=False, extra=None):
    """解码 + 过滤 + 写 wav + 追加 manifest 行。被各数据集处理器共用。

    目标 wav 已存在时（断点续跑）跳过解码与写盘，只读头取时长；
    ``src=None`` 表示调用方已确认目标存在而跳过了读取音频字节。

    ``fast_copy=True`` 时，src 若已是 TARGET_SR mono PCM16 的落盘 wav 则走 shutil 字节复制，
    省掉「解码成 float32 → 写回 PCM16」这一轮 CPU 与精度往返；格式不符（当前 emilia 为 16kHz，
    在 44.1kHz 目标下不命中）自动回退到通用解码 + 重采样路径。

    子集模式（``cfg["subset"]``）下，不在范围内的 uttid 在解码前即返回，计 ``not_in_subset``。
    """
    if not _in_subset(cfg, dataset, uttid):
        stats["not_in_subset"] += 1
        return
    text = " ".join(str(text).split())  # 归一化空白字符
    if not text:
        stats["empty_text"] += 1
        return
    wav_path = _wav_path(out_dir, dataset, speaker, uttid)
    if src is None or wav_path.exists():
        try:
            info = sf.info(wav_path)
        except Exception:  # noqa: BLE001 —— 截断/损坏的缓存文件回退重解码
            # 上次运行被中断时可能留下截断文件；有源字节则重新解码，否则丢弃
            if src is None:
                stats["corrupt_existing"] += 1
                return
            wav_path.unlink(missing_ok=True)
        else:
            check_cached_wav(wav_path, info)
            duration = info.frames / float(info.samplerate)
            stats["reuse_existing"] += 1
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
                pcm = _decode_to_target_sr(src)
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
    with _open_tar_stream(shard) as tf:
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
                if not _in_subset(cfg, "librilts", uttid):
                    continue
                kind, value = "text", tf.extractfile(m).read().decode("utf-8", "replace")
            elif fname.endswith(".wav"):
                uttid = fname[: -len(".wav")]
                if not _in_subset(cfg, "librilts", uttid):
                    continue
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
            if not _in_subset(cfg, "vctk", f"{shard_stem}_{stem}"):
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
    子集模式在读取成员字节前跳过范围外的 uttid：整 shard 约 11 GB wav 全在 txt 之前，
    不跳过会把它们全部落临时文件。
    """
    rows, stats = [], Counter()
    texts = {}   # uttid -> text
    pending = {}  # uttid -> 临时 wav 路径
    tmp_dir = out_dir / "_tmp" / Path(shard).stem
    with _open_tar_stream(shard) as tf:
        for m in tf:
            if not m.isfile():
                continue
            uttid = Path(m.name).stem
            if "/txts/" in m.name:
                if not _in_subset(cfg, "wenetspeech4tts", uttid):
                    continue
                first_line = tf.extractfile(m).read().decode("utf-8", "replace").split("\n", 1)[0]
                parts = first_line.split("\t")
                texts[uttid] = parts[1] if len(parts) >= 2 else ""
            elif "/wavs/" in m.name and m.name.endswith(".wav"):
                if not _in_subset(cfg, "wenetspeech4tts", uttid):
                    continue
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
    """emilia_en_hq：jsonl 元数据 + 同级 ``wavs/`` 散文件（16kHz mono PCM16，重采样到 TARGET_SR）。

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
    """为每条样本在同 (dataset, speaker) 组内随机配对一条 3-10s 的 ref_audio。

    直接从候选列表随机取，抽到自己时取下一个候选（O(1)）；单一 speaker 的十万级数据集
    若为每条样本重建排除自身的候选列表会是 O(n²)。
    """
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["dataset"], r["speaker"])].append(i)
    rng = random.Random(seed)
    n_paired = 0
    for idxs in groups.values():
        # 组内符合 prompt 时长区间的候选
        cand = list({rows[i]["uttid"]: rows[i]["audio"] for i in idxs
                     if ref_min_dur <= rows[i]["duration"] <= ref_max_dur}.items())
        for i in idxs:
            rows[i]["ref_audio"] = ""
            if not cand or (len(cand) == 1 and cand[0][0] == rows[i]["uttid"]):
                continue
            pos = rng.randrange(len(cand))
            if cand[pos][0] == rows[i]["uttid"]:
                pos = (pos + 1) % len(cand)
            rows[i]["ref_audio"] = cand[pos][1]
            n_paired += 1
    return n_paired


def write_manifests(rows_by_dataset, out_dir, val_per_dataset, seed):
    """写分集 manifest、合并 train.jsonl（shuffle）、val.jsonl 与 stats.json。

    行内带 ``split`` 且存在 valid 的数据集（emilia）用官方 valid 原样作验证集，
    speaker 与 train 不重叠；其余数据集维持「每集随机抽 val_per_dataset 条」。
    仅全量模式使用；子集模式的 train/val 由 ``write_subset_manifests`` 按源清单重写。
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


def check_subset_names(paths):
    counts = Counter(Path(p).stem for p in paths)
    duplicates = [name for name, n in counts.items() if n > 1]
    if duplicates:
        raise SystemExit(f"子集清单输出名重复：{duplicates}，请先重命名源清单")


def write_subset_manifests(subset_paths, out_dir):
    """子集模式：按源清单逐行重写 ``audio`` / ``ref_audio`` 到 ``out_dir``。

    text、duration、ref 配对与 train/val 划分原样保留（与源清单逐行一致），
    任一 wav 未生成即报错列出，避免带缺口的清单进入预计算。
    """
    check_subset_names(subset_paths)
    man_dir = out_dir / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    # 全部清单的目标和参考音频都存在后再替换正式文件。
    with TemporaryDirectory(dir=man_dir) as staging:
        missing = []
        counts = {}
        for src in subset_paths:
            name = Path(src).stem  # train / val
            n = 0
            with open(src, encoding="utf-8") as f, open(Path(staging) / f"{name}.jsonl", "w", encoding="utf-8") as g:
                for line in f:
                    r = json.loads(line)
                    r["audio"] = str(_wav_path(out_dir, r["dataset"], r["speaker"], r["uttid"]))
                    ref = r.get("ref_audio")
                    if ref:
                        ref = Path(ref)
                        r["ref_audio"] = str(out_dir / "audio" / ref.parent.parent.name / ref.parent.name / ref.name)
                    for p in (r["audio"], r.get("ref_audio")):
                        if p and not Path(p).exists():
                            missing.append(p)
                        elif p:
                            check_cached_wav(p, sf.info(p))
                    g.write(json.dumps(r, ensure_ascii=False) + "\n")
                    n += 1
            counts[name] = n
        if missing:
            raise FileNotFoundError(f"{len(missing)} 个子集 wav 未生成，例如：{missing[:5]}")
        for name in counts:
            (Path(staging) / f"{name}.jsonl").replace(man_dir / f"{name}.jsonl")
    return counts


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw_dir", default="/data/datasets", help="五个数据集的根目录（布局见 DATASET_SHARDS）")
    p.add_argument("--out_dir", required=True, help="输出目录（约 330 MB/小时音频，务必放 /data）")
    p.add_argument("--datasets", nargs="+", default=list(DATASET_SHARDS), choices=list(DATASET_SHARDS),
                   help="只处理指定数据集（默认全部）")
    p.add_argument("--subset_manifest", nargs="+", default=None, metavar="JSONL",
                   help="子集模式：只整理这些 manifest（train/val.jsonl）中出现过的 uttid 及其 ref_audio，"
                        "并按源清单逐行重写 train/val.jsonl（text/duration/配对/划分原样保留）")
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

    # 子集模式：收集范围键（目标 uttid ∪ ref_audio），并强制关闭 max_per_dataset（两者语义冲突）
    subset = None
    if args.subset_manifest:
        check_subset_names(args.subset_manifest)
        subset = load_subset_keys(args.subset_manifest)
        missing = sorted(subset.keys() - set(args.datasets))
        if missing:
            raise SystemExit(f"子集模式的 --datasets 须覆盖目标和参考音频，缺少：{', '.join(missing)}")
        args.max_per_dataset = 0
        n_keys = sum(len(v) for v in subset.values())
        print(f"子集模式：{len(args.subset_manifest)} 份源清单，{n_keys} 个 uttid（含 ref_audio），"
              f"范围 {sorted(subset)}", flush=True)
    cfg = vars(args)
    cfg["subset"] = subset

    # 运行模式护栏：同一 out_dir 不得混用全量/子集、不同源清单、冒烟上限或采样率（_partial 会互相污染）。
    # 数据集集合取并集：仅非子集模式允许分批传不同的 --datasets（机械盘上并发 tar 流会互相寻道，分批更稳），
    # 但 train/val.jsonl 只覆盖当次 --datasets，最后一次运行须包含全部数据集（已完成的从 _partial 续跑）。
    man_dir = out_dir / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    mode = {
        "mode": "subset" if subset is not None else "full",
        "subset_manifest": [str(Path(p).resolve()) for p in (args.subset_manifest or [])],
        "target_sr": TARGET_SR,
        "max_per_dataset": args.max_per_dataset,
    }
    mode_path = man_dir / "_mode.json"
    if mode_path.exists():
        old = json.loads(mode_path.read_text(encoding="utf-8"))
        # 旧版子集始终强制不限量。旧版 full 无法区分冒烟与全量，不能推断。
        if old.get("mode") == "subset":
            old.setdefault("max_per_dataset", 0)
        if {k: v for k, v in old.items() if k != "datasets"} != mode:
            raise SystemExit(f"{out_dir} 已按其他模式整理过（{old}），拒绝混用；请换 --out_dir")
        mode["datasets"] = sorted(set(old.get("datasets", [])) | set(args.datasets))
    else:
        if (out_dir / "audio").exists() or any(man_dir.iterdir()):
            raise SystemExit(f"{out_dir} 存在无 _mode.json 的旧数据，无法确认采样率和模式，请换 --out_dir")
        mode["datasets"] = sorted(args.datasets)
    mode_path.write_text(json.dumps(mode, ensure_ascii=False, indent=2), encoding="utf-8")

    # shard 级断点续跑：每个 shard 完成即写 manifests/_partial/<dataset>__<shard>.jsonl；
    # 重启时加载已有 partial 并跳过对应 shard（其 wav 已落盘，_emit 会直接复用）
    partial_dir = man_dir / "_partial"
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
            print(f"[warn] {dataset}: 未找到 shard（{raw_dir} 下的 {patterns}）", flush=True)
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
                    for row in rows:
                        check_cached_wav(row["audio"], sf.info(row["audio"]))
                    rows_by_dataset[dataset].extend(rows)
                    n_resumed += 1
                    continue
                tasks.append((dataset, str(sub), kind, str(out_dir), cfg))
    print(
        f"共 {len(tasks)} 个 shard 待处理（{n_resumed} 个从 checkpoint 恢复），{args.num_workers} 个 worker",
        flush=True,
    )

    # shard 级并行处理，汇总 rows 与过滤统计
    failed = 0
    with Pool(args.num_workers) as pool:
        for dataset, shard, rows, stats, err in pool.imap_unordered(_worker, tasks):
            if err:
                print(f"[error] {shard}: {err}", flush=True)
                failed += 1
                continue
            rows_by_dataset[dataset].extend(rows)
            filter_stats[dataset].update(stats)
            # 原子写 partial checkpoint，进程被 kill 也不会留下半个文件
            pp = _partial_path(dataset, shard)
            tmp = pp.with_suffix(".jsonl.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            tmp.rename(pp)
            print(f"[done] {dataset} {Path(shard).name}: +{len(rows)} 条 {dict(stats)}", flush=True)

    if failed:
        raise SystemExit(f"{failed} 个分片失败，已保留成功分片，未更新清单")

    # 同 speaker ref_audio 配对 + 写 manifest
    all_rows = [r for rows in rows_by_dataset.values() for r in rows]
    if subset is not None:
        # 子集模式：配对与 train/val 划分沿用源清单，不重新随机
        counts = write_subset_manifests(args.subset_manifest, out_dir)
        print(f"子集 manifest 已按源清单重写：{counts}", flush=True)
        stats = {
            ds: {"samples": len(rows), "hours": round(sum(r["duration"] for r in rows) / 3600, 2)}
            for ds, rows in sorted(rows_by_dataset.items())
        }
        stats["subset_manifest"] = counts
    else:
        n_paired = assign_ref_audio(all_rows, args.ref_min_dur, args.ref_max_dur, args.seed)
        print(f"ref_audio 配对：{n_paired}/{len(all_rows)}", flush=True)
        stats = write_manifests(rows_by_dataset, out_dir, args.val_per_dataset, args.seed)
    for dataset, c in sorted(filter_stats.items()):
        stats[dataset]["filtered"] = dict(c)
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    print(f"完成。manifest 目录：{man_dir}", flush=True)


if __name__ == "__main__":
    main()
