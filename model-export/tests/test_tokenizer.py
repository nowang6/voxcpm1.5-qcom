"""文本分词 wrapper 与分词器 GGUF 导出测试（TESTING_GUIDE §6）。

用小词表伪分词器替换 LlamaTokenizerFast.from_pretrained / AutoTokenizer.from_pretrained，
不加载 transformers 模型文件；GGUF 用真实 gguf 库写入并读回。
"""

import json

import gguf
import pytest
from gguf import TokenType
from lm.tokenizer import build_text_tokenizer
from tools import export_tokenizer_gguf as etg
from tools.export_tokenizer_gguf import collect_tokenizer, write_tokenizer_gguf

VOCAB = {
    "<bos>": 0, "<eos>": 1, "▁": 2,
    "中": 3, "文": 4, "中文": 5, "啊": 6, "中文啊": 7, "中文a": 8, "▁中文": 9,
    "▁Hello": 10, "▁world": 11, "，": 12, ".": 13, "！": 14, "▁the": 15, "あいう": 16,
}


class _FakeTokenizer:
    """tokenize 按预定义表返回 token 序列；convert_tokens_to_ids 查词表。"""

    def __init__(self, vocab, table):
        self.vocab = vocab
        self.table = table

    def tokenize(self, text):
        return list(self.table[text])

    def convert_tokens_to_ids(self, tokens):
        return [self.vocab[t] for t in tokens]


@pytest.fixture
def install_tokenizer(monkeypatch):
    """替换 transformers.LlamaTokenizerFast.from_pretrained；calls 记录加载参数。"""
    import transformers

    calls = []

    def install(table, vocab=None):
        tokenizer = _FakeTokenizer(VOCAB if vocab is None else vocab, table)

        def fake_from_pretrained(model_dir, *args, **kwargs):
            calls.append((model_dir, args, kwargs))
            return tokenizer

        monkeypatch.setattr(transformers.LlamaTokenizerFast, "from_pretrained", staticmethod(fake_from_pretrained))

    install.calls = calls
    return install


def test_splits_multichar_chinese_tokens_without_bos(install_tokenizer):
    install_tokenizer({"中文": ["▁中文"], "中文啊": ["中文啊"], "中文a": ["中文a"], "中": ["中"]})
    tokenize = build_text_tokenizer("/fake/model-dir")

    assert tokenize("中文") == [3, 4], "“▁中文”去前缀后为词表中的纯中文多字 token，拆成单字"
    assert tokenize("中文啊") == [3, 4, 6]
    assert tokenize("中文a") == [8], "含非 CJK 字符的 token 不拆"
    assert tokenize("中") == [3]
    for ids in (tokenize("中文"), tokenize("中文啊"), tokenize("中文a")):
        assert not {0, 1} & set(ids), "无 BOS / EOS"
    assert install_tokenizer.calls[0][0] == "/fake/model-dir", "从指定目录本地加载"


def test_keeps_english_and_punctuation_tokens(install_tokenizer):
    install_tokenizer({
        "Hello world.": ["▁Hello", "▁world", "."],
        "中文，Hello！": ["▁中文", "，", "▁Hello", "！"],
        "the": ["▁the"],
        "あいう": ["あいう"],
    })
    tokenize = build_text_tokenizer("/fake")

    assert tokenize("Hello world.") == [10, 11, 13]
    assert tokenize("中文，Hello！") == [3, 4, 12, 10, 14]
    assert tokenize("the") == [15]
    assert tokenize("あいう") == [16], "平假名不在 CJK 统一表意范围，不拆"


def test_split_rule_depends_on_vocab_membership(install_tokenizer):
    """只拆词表中存在的纯中文多字 token：“中文”不在词表时，“▁中文”原样保留。"""
    vocab = {k: v for k, v in VOCAB.items() if k != "中文"}
    install_tokenizer({"中文": ["▁中文"]}, vocab=vocab)
    assert build_text_tokenizer("/fake")("中文") == [vocab["▁中文"]]


@pytest.mark.parametrize("bad", [123, None, ["中文"], "中文".encode()], ids=["int", "none", "list", "bytes"])
def test_rejects_non_string_input(install_tokenizer, bad):
    install_tokenizer({})
    with pytest.raises(TypeError, match="Expected string input"):
        build_text_tokenizer("/fake")(bad)


# ----------------------------------------------------------------- 分词器 GGUF


def test_tokenizer_gguf_is_metadata_only(tmp_path):
    info = {
        "tokens": ["<bos>", "中", "文"],
        "toktypes": [int(TokenType.CONTROL), int(TokenType.NORMAL), int(TokenType.NORMAL)],
        "tokpre": "default",
        "merges": ["中 文"],
        "bos_token_id": 0,
        "eos_token_id": 1,
        "unk_token_id": 0,
    }
    path = tmp_path / "voxcpm-tokenizer.gguf"
    write_tokenizer_gguf(path, info)

    reader = gguf.GGUFReader(str(path))
    assert reader.tensors == [], "分词器 GGUF 只有元数据"
    fields = {key: field.contents() for key, field in reader.fields.items()}
    assert fields["general.architecture"] == "voxcpm-tokenizer"
    assert fields["general.name"] == "voxcpm-tokenizer"
    assert fields["tokenizer.ggml.model"] == "gpt2"
    assert fields["tokenizer.ggml.pre"] == "default"
    assert fields["tokenizer.ggml.tokens"] == ["<bos>", "中", "文"]
    assert fields["tokenizer.ggml.token_type"] == info["toktypes"]
    assert fields["tokenizer.ggml.merges"] == ["中 文"]
    ids = [fields[f"tokenizer.ggml.{k}_token_id"] for k in ("bos", "eos", "unknown")]
    assert ids == [0, 1, 0]


class _FakeAutoTokenizer:
    """词表 5 个槽位中 id 2、4 缺失（→ [PAD]），<bos> 与 a 为 added token（→ CONTROL）。"""

    vocab = {"<bos>": 0, "a": 1, "b": 3}
    bos_token_id, eos_token_id, unk_token_id = 0, 1, 0

    def get_added_vocab(self):
        return {"<bos>": 0, "a": 1}


def _install_tokenizer_files(tmp_path, monkeypatch, config, tokenizer_json):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (model_dir / "tokenizer.json").write_text(json.dumps(tokenizer_json), encoding="utf-8")
    import transformers

    monkeypatch.setattr(etg, "TOKENIZER_JSON", model_dir / "tokenizer.json")
    monkeypatch.setattr(etg, "CONFIG_JSON", model_dir / "config.json")
    monkeypatch.setattr(etg, "DEFAULT_MODEL_DIR", model_dir)
    fake_auto = staticmethod(lambda *a, **k: _FakeAutoTokenizer())
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_auto)


def test_collect_tokenizer_marks_padding_and_control_tokens(tmp_path, monkeypatch):
    _install_tokenizer_files(
        tmp_path, monkeypatch,
        {"lm_config": {"vocab_size": 5}},
        {"model": {"type": "BPE", "merges": ["a b", "c d"]}},
    )
    info = collect_tokenizer()

    assert info["tokens"] == ["<bos>", "a", "[PAD2]", "b", "[PAD4]"]
    assert info["toktypes"] == [
        int(TokenType.CONTROL),
        int(TokenType.CONTROL),
        int(TokenType.UNUSED),
        int(TokenType.NORMAL),
        int(TokenType.UNUSED),
    ]
    assert info["merges"] == ["a b", "c d"] and info["tokpre"] == "default"
    assert (info["bos_token_id"], info["eos_token_id"], info["unk_token_id"]) == (0, 1, 0)


@pytest.mark.parametrize(
    "config, tokenizer_json, message",
    [
        ({}, {"model": {"type": "BPE", "merges": ["a b"]}}, "vocab_size"),
        ({"lm_config": {"vocab_size": 5}}, {"model": {"type": "Unigram", "merges": ["a b"]}}, "Expected BPE"),
        ({"lm_config": {"vocab_size": 5}}, {"model": {"type": "BPE", "merges": []}}, "merges are empty"),
    ],
    ids=["no_vocab_size", "not_bpe", "no_merges"],
)
def test_collect_tokenizer_rejects_incomplete_sources(tmp_path, monkeypatch, config, tokenizer_json, message):
    _install_tokenizer_files(tmp_path, monkeypatch, config, tokenizer_json)
    with pytest.raises(ValueError, match=message):
        collect_tokenizer()
