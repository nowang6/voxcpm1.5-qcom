#!/usr/bin/env python
"""导出 tokenizer 词表 GGUF（端侧 tts-bin 的词表载体）。

用法（model-export 仓根目录，.venv）:
    python -m tools.export_tokenizer_gguf                     # 生成仓库根 models/voxcpm-tokenizer.gguf
    python -m tools.export_tokenizer_gguf --verify            # 生成 + 分词 parity 自证
    python -m tools.export_tokenizer_gguf --verify --no-export
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gguf
import numpy as np

# 复用 tts.py 的环境约定
from lm.tokenizer import DEFAULT_MODEL_DIR, build_text_tokenizer

from tools.common import MOCK_DIR, read_manifest

TOKENIZER_JSON = Path(DEFAULT_MODEL_DIR) / "tokenizer.json"
CONFIG_JSON = Path(DEFAULT_MODEL_DIR) / "config.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent.parent / "models" / "voxcpm-tokenizer.gguf"

# C++ 读取端（inference/src/tokenizer.cpp）要求的字面值
TOKMODEL = "gpt2"
TOKPRE = "default"


def collect_tokenizer() -> dict:
    """构建 tokens/toktypes/merges/special ids。"""
    from transformers import AutoTokenizer

    with open(CONFIG_JSON, encoding="utf-8") as f:
        config = json.load(f)
    vocab_size = int(config.get("lm_config", {}).get("vocab_size", 0))
    if vocab_size <= 0:
        raise ValueError(f"config.json 缺 lm_config.vocab_size：{CONFIG_JSON}")

    with open(TOKENIZER_JSON, encoding="utf-8") as f:
        tokenizer_json = json.load(f)
    tokenizer_model = tokenizer_json.get("model", {})
    if tokenizer_model.get("type") != "BPE":
        raise ValueError(f"Expected BPE tokenizer, got {tokenizer_model.get('type')!r}")
    merges = tokenizer_model.get("merges", [])
    if not merges:
        raise ValueError("Tokenizer merges are empty; refusing to write incomplete GGUF metadata")

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR, trust_remote_code=True)
    reverse_vocab = {id_: tok for tok, id_ in tokenizer.vocab.items()}
    added_vocab = tokenizer.get_added_vocab()

    tokens: list[str] = []
    toktypes: list[int] = []
    for i in range(vocab_size):
        if i not in reverse_vocab:
            tokens.append(f"[PAD{i}]")
            toktypes.append(int(gguf.TokenType.UNUSED))
        else:
            tok = reverse_vocab[i]
            toktypes.append(
                int(gguf.TokenType.CONTROL if tok in added_vocab else gguf.TokenType.NORMAL)
            )
            tokens.append(tok)

    if len(tokens) != vocab_size:
        raise ValueError(f"Token count mismatch: expected vocab_size={vocab_size}, got {len(tokens)}")

    return {
        "tokens": tokens,
        "toktypes": toktypes,
        "tokpre": TOKPRE,
        "merges": list(merges),
        "bos_token_id": tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 0,
        "eos_token_id": tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0,
        "unk_token_id": tokenizer.unk_token_id if tokenizer.unk_token_id is not None else 0,
    }


def write_tokenizer_gguf(output_path: Path, info: dict) -> None:
    """仅元数据零张量 GGUF（key 名与 C++ load_from_gguf 一一对应）。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(path=str(output_path), arch="voxcpm-tokenizer")
    w.add_name("voxcpm-tokenizer")
    w.add_tokenizer_model(TOKMODEL)                      # tokenizer.ggml.model
    w.add_tokenizer_pre(info["tokpre"])                  # tokenizer.ggml.pre
    w.add_token_list(info["tokens"])                     # tokenizer.ggml.tokens
    # token_type：int 数组经 gguf-py 推断为 I32（与 add_token_types 同路径），
    # C++ 端 get_i32_array 按 int32 原生读取
    w.add_array("tokenizer.ggml.token_type", [int(v) for v in info["toktypes"]])
    w.add_token_merges(info["merges"])                   # tokenizer.ggml.merges
    w.add_uint32("tokenizer.ggml.bos_token_id", int(info["bos_token_id"]))
    w.add_uint32("tokenizer.ggml.eos_token_id", int(info["eos_token_id"]))
    w.add_uint32("tokenizer.ggml.unknown_token_id", int(info["unk_token_id"]))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()  # 零张量
    w.close()
    print(f"GGUF 文件已写入 {output_path}（{output_path.stat().st_size / 1024 / 1024:.2f} MB，"
          f"{len(info['tokens'])} tokens / {len(info['merges'])} merges）")


def verify_parity() -> bool:
    """分词 parity 自证：prompt_text+text 的 ids 须与录制 prefill.npz 逐位一致。"""
    manifest = read_manifest()
    text = manifest["text"]
    prompt_text = manifest["prompt_text"]
    tokenize = build_text_tokenizer(DEFAULT_MODEL_DIR)
    ids = tokenize(prompt_text + text)
    with_audio = np.array(ids + [101], dtype=np.int64)

    prompt_npz = np.load(MOCK_DIR / "prefill.npz")
    rec = prompt_npz["text_token"][: len(with_audio)]
    ok = bool((with_audio == rec).all())
    print(f"[verify] prompt_text+text → {len(ids)} ids（+audio_start 共 {len(with_audio)}）")
    print(f"[verify] ids = {ids}")
    print(f"[verify] vs prefill.npz['text_token'][:{len(with_audio)}]："
          f"{'逐位一致 PASS' if ok else '不一致 FAIL'}")
    if not ok:
        print(f"  录制值 = {[int(v) for v in rec]}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="导出端侧 tokenizer 词表 GGUF")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="输出 GGUF 路径")
    parser.add_argument("--verify", action="store_true", help="生成后跑分词 parity 自证")
    parser.add_argument("--no-export", action="store_true", help="只跑 --verify，不写文件")
    args = parser.parse_args()

    if not args.no_export:
        info = collect_tokenizer()
        write_tokenizer_gguf(Path(args.output), info)
    if args.verify:
        return 0 if verify_parity() else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
