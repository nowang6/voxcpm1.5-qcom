"""关联固定 seed 的设备日志、WAV 和三项评分，标记需听审的样本。"""

import csv
import hashlib
import math
import re
import sys
import wave
from pathlib import Path


def records(folder: Path, lang: str):
    manifest = Path(__file__).resolve().parents[1] / "data" / "manifests" / f"{lang}.tsv"
    data = folder / "zero_shot" / lang
    log = (folder / f"{lang}.log").read_text()
    blocks = dict(re.findall(r"^\[\d+:\d+:\d+\] (uttid_\d+) 开始\s*\n(.*?)(?=^\[\d+:\d+:\d+\] |\Z)", log, re.M | re.S))
    with (data / "wav_res_ref_text.wer").open() as f:
        # average_wer 的表头有额外一列，数据行固定为七列。
        errors = {Path(row[0]).stem: row for row in csv.reader(f, delimiter="\t") if len(row) == 7}
    with (data / "mos.csv").open() as f:
        mos = {Path(r["filename"]).stem: r["P808_MOS"] for r in csv.DictReader(f)}
    sim = {r[0]: r[-1] for line in (data / "spk_simi_scores.txt").read_text().splitlines() if (r := line.split())}
    seen = set()
    for line in manifest.read_text().splitlines():
        uid, _, target = line.split("\t")
        if uid in seen:
            raise ValueError(f"重复 ID {lang}/{uid}")
        seen.add(uid)
        wav = data / "wavs" / f"{uid}.wav"
        flags = []
        digest = ""
        match = re.search(r"帧数=(\d+) stop=(\d).*?wav=(\d+) ", blocks.get(uid, ""))
        if not match:
            flags.append("缺生成记录")
        elif match[2] != "1":
            flags.append("超限")
        if wav.exists():
            digest = hashlib.sha256(wav.read_bytes()).hexdigest()
            try:
                with wave.open(str(wav)) as audio:
                    n = audio.getnframes()
                    pcm = audio.readframes(n)
                    if (audio.getframerate(), audio.getsampwidth(), audio.getnchannels()) != (44100, 2, 1):
                        flags.append("格式异常")
                    if not n or len(pcm) != n * 2 or not match or n != int(match[1]) * 7056 or n != int(match[3]):
                        flags.append("长度异常")
                    if not any(pcm):
                        flags.append("全零静音")
            except (EOFError, wave.Error):
                flags.append("损坏")
        else:
            flags.append("缺音频")
        row = errors.get(uid, [""] * 7)
        scores = [row[1], sim.get(uid, ""), mos.get(uid, "")]
        if not all(v and math.isfinite(float(v)) for v in [*scores, *row[4:]]):
            flags.append("评分缺失")
        if row[5] and float(row[5]) > 0:
            flags.append("漏读待听审")
        if row[4] and float(row[4]) > 0:
            flags.append("插入或重复待听审")
        yield [lang, uid, 42, digest, *scores, ",".join(flags) or "完整", target, row[3]]


def main(folder: Path):
    failed = False
    with (folder / "report.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["子集", "ID", "seed", "SHA256", "CER/WER", "SIM", "DNSMOS", "核查", "目标", "识别"])
        for lang, expected in (("hard_zh", 60), ("hard_en", 64)):
            rows = list(records(folder, lang))
            writer.writerows(rows)
            flagged = sum(row[7] != "完整" for row in rows)
            print(f"{lang} 共 {len(rows)} 条，待核查 {flagged} 条")
            failed |= len(rows) != expected or flagged > 0
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
