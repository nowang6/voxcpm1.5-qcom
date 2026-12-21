"""VoxCPM 文本分词：LlamaTokenizerFast + 多字中文 token 拆分 wrapper。

复刻 VoxCPM1.5 voxcpm/model/utils.py:40-140 的 mask_multichar_chinese_tokens
（不 import voxcpm，仅依赖 transformers）：

    tokens = tokenizer.tokenize(text)            # 无 BOS、无特殊 token
    逐 token 去 '▁' 前缀；纯中文多字 token 拆成单字
    ids = tokenizer.convert_tokens_to_ids(tokens)

tokenizer 文件（tokenizer.json / tokenizer_config.json / special_tokens_map.json）
来自官方模型目录（默认 /data/models/VoxCPM1.5），本地加载无网络。
词表 73448 与 base_lm.embed_tokens 完全对齐。

parity 校验：对录制文本 tokenize 的结果必须与 tools/record_mock 录制的
prefill.npz["text_token"] 前 len(ids) 位逐位一致（tools.export_tokenizer_gguf --verify），
证明跨环境分词一致。
"""

from collections.abc import Callable
from pathlib import Path

DEFAULT_MODEL_DIR = "/data/models/VoxCPM1.5"


def build_text_tokenizer(model_dir: str | Path = DEFAULT_MODEL_DIR) -> Callable[[str], list[int]]:
    """构建 VoxCPM 文本分词器，返回 tokenize(text) -> list[int]（无 BOS）。"""
    from transformers import LlamaTokenizerFast

    tokenizer = LlamaTokenizerFast.from_pretrained(str(model_dir))
    # 预计算多字中文 token（长度 ≥2 且全部为 CJK 统一表意文字，同原实现）
    multichar_tokens = {
        token
        for token in tokenizer.vocab
        if len(token) >= 2 and all("一" <= c <= "鿿" for c in token)
    }

    def tokenize(text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"Expected string input, got {type(text)}")

        processed: list[str] = []
        for token in tokenizer.tokenize(text):
            clean_token = token.replace("▁", "")
            if clean_token in multichar_tokens:
                processed.extend(list(clean_token))  # 拆成单字
            else:
                processed.append(token)
        return tokenizer.convert_tokens_to_ids(processed)

    return tokenize
