#!/usr/bin/env python3
"""预计算 CV3-Eval prompt 音频的 ERes2Net speaker embedding 缓存。

用途：SIM 评测（eval_speaker_similarity.py --prompt-embs）读缓存后不再需要
prompt 音频文件，eval/ 数据因此无需入库 225MB 音频。

加载/特征/前向与 eval_speaker_similarity.py 完全同路径：
soundfile 读 wav → sox 重采样 16k → FBank(80, mean_nor) → ERes2Net(192)，
eval 模式确定性输出，缓存与在线计算逐位一致。

输入：--cv3-root（CV3-Eval 仓库根，仅此脚本需要它）+ --lang（zh/en/hard_zh/hard_en）
输出：data/prompt_embs/<lang>.npz，键 = uttid，值 = (1,192) float32

运行（本目录 .venv）：
    python scripts/precompute_prompt_embs.py --cv3-root ~/code/CV3-Eval --lang zh
"""

import argparse
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, 'third_party'))

from speakerlab.models.eres2net.ERes2Net import ERes2Net as NET
from speakerlab.process.processor import FBank


def main():
    parser = argparse.ArgumentParser(description='预计算 prompt speaker embedding')
    parser.add_argument('--cv3-root', required=True, help='CV3-Eval 仓库根目录')
    parser.add_argument('--lang', default='zh', help='子集名 (zh/en/hard_zh/hard_en)')
    parser.add_argument('--scp', default='', help='直接给 prompt_wav.scp 路径（覆盖 --cv3-root/--lang 定位）')
    parser.add_argument('--ckpt', default=os.path.join(
        _PROJECT_ROOT, 'models/eres2net/pretrained_eres2net.ckpt'))
    parser.add_argument('--out', default='', help='输出 npz（默认 data/prompt_embs/<lang>.npz）')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    scp = args.scp or os.path.join(args.cv3_root, 'data/zero_shot', args.lang, 'prompt_wav.scp')
    out_path = args.out or os.path.join(
        _PROJECT_ROOT, 'data/prompt_embs', f'{args.lang}.npz')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    embedding_model = NET(feat_dim=80, embedding_size=192)
    embedding_model.load_state_dict(torch.load(args.ckpt, map_location='cpu'))
    embedding_model.eval().to(args.device)
    feature_extractor = FBank(80, sample_rate=16000, mean_nor=True)

    def load_wav(wav_file, obj_fs=16000):
        audio, fs = sf.read(wav_file)
        if audio.ndim > 1:
            audio = audio[:, 0]
        wav = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
        if fs != obj_fs:
            wav, fs = torchaudio.sox_effects.apply_effects_tensor(
                wav, fs, effects=[['rate', str(obj_fs)]])
        return wav

    entries = []
    for line in open(scp).readlines():
        uttid, wav_path = line.strip().split(maxsplit=1)
        if not os.path.isabs(wav_path):
            wav_path = os.path.join(args.cv3_root, wav_path)
        entries.append((uttid, wav_path))

    embs = {}
    for i, (uttid, wav_path) in enumerate(entries, 1):
        wav = load_wav(wav_path)
        feat = feature_extractor(wav).unsqueeze(0).to(args.device)
        with torch.no_grad():
            emb = embedding_model(feat).detach().cpu().numpy().astype(np.float32)
        embs[uttid] = emb
        if i % 100 == 0 or i == len(entries):
            print(f'[{i}/{len(entries)}] {uttid} {emb.shape}', flush=True)

    np.savez(out_path, **embs)
    print(f'完成：{len(embs)} 条 → {out_path}')


if __name__ == '__main__':
    main()
