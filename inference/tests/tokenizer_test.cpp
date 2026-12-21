/**
 * @file tokenizer_test.cpp
 * @brief GGUF 分词器：中文拆字、中英混排、标点、空串、未知字符、特殊 token、不加 BOS、目标文本单独计数
 *
 * 用临时小词表 GGUF（gpt2 模型，含 byte token 与特殊 token）覆盖 VoxCPMTokenizer 与
 * ChineseCharSplitTokenizer 的生产路径；期望 ids 全部由词表与 merges 手工推出。
 */

#include "voxcpm/tokenizer.h"

#include <string>
#include <vector>

#include "fixtures.h"
#include "test_utils.h"

namespace {

using voxcpm::ChineseCharSplitTokenizer;
using voxcpm::VoxCPMTokenizer;

// token 类型（tokenizer.ggml.token_type）：1 = normal，3 = control，4 = user-defined，6 = byte
constexpr int32_t kNormal = 1, kControl = 3, kByte = 6;

struct Vocab {
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    std::vector<std::string> merges;

    int id(const std::string& t) const {
        for (size_t i = 0; i < tokens.size(); ++i)
            if (tokens[i] == t) return static_cast<int>(i);
        return -1;
    }
    void add(const std::string& t, int32_t type = kNormal) {
        tokens.push_back(t);
        types.push_back(type);
    }
    void merge(const std::string& left, const std::string& right) {
        merges.push_back(left + " " + right);
    }
};

Vocab build_vocab() {
    Vocab v;
    v.add("<unk>", kControl);  // 0
    v.add("<s>", kControl);    // 1
    v.add("</s>", kControl);   // 2
    v.add("▁");                // 3
    v.add("你");               // 4
    v.add("好");               // 5
    v.add("世");               // 6
    v.add("界");               // 7
    v.add("你好");             // 8（纯中文多字 token → 拆字）
    v.add("▁hello");           // 9
    v.add("hello");            // 10
    v.add("h");                // 11
    v.add("e");                // 12
    v.add("l");                // 13
    v.add("o");                // 14
    v.add("▁world");           // 15
    v.add("，");               // 16
    v.add("。");               // 17
    v.add("<0xE2>", kByte);    // 18
    v.add("<0x98>", kByte);    // 19
    v.add("<0xBA>", kByte);    // 20
    v.add("he");               // 21
    v.add("hel");              // 22
    v.add("hell");             // 23
    v.add("▁h");               // 24
    v.add("▁he");              // 25
    v.add("▁hel");             // 26
    v.add("▁hell");            // 27
    v.add("▁w");               // 28
    v.add("▁wo");              // 29
    v.add("▁wor");             // 30
    v.add("▁worl");            // 31
    v.add("w");                // 32
    v.add("r");                // 33
    v.add("d");                // 34
    // merges 按优先级排列："▁ h" 须先于 "h e"，否则 "▁hello" 无法成立
    v.merge("你", "好");
    v.merge("▁", "h");
    v.merge("▁h", "e");
    v.merge("▁he", "l");
    v.merge("▁hel", "l");
    v.merge("▁hell", "o");
    v.merge("h", "e");
    v.merge("he", "l");
    v.merge("hel", "l");
    v.merge("hell", "o");
    v.merge("▁", "w");
    v.merge("▁w", "o");
    v.merge("▁wo", "r");
    v.merge("▁wor", "l");
    v.merge("▁worl", "d");
    return v;
}

std::string write_tokenizer(vt::TempDir& dir, const Vocab& v, const std::string& name = "tok.gguf",
                            const char* model = "gpt2", bool drop_merges = false) {
    vt::GgufWriter w;
    w.str("tokenizer.ggml.model", model);
    w.str("tokenizer.ggml.pre", "gpt2");
    w.str_array("tokenizer.ggml.tokens", v.tokens);
    w.i32_array("tokenizer.ggml.token_type", v.types);
    if (!drop_merges) w.str_array("tokenizer.ggml.merges", v.merges);
    w.u32("tokenizer.ggml.bos_token_id", 1);
    w.u32("tokenizer.ggml.eos_token_id", 2);
    w.u32("tokenizer.ggml.unknown_token_id", 0);
    const std::string path = dir.path(name);
    vt::expect(w.write(path), "写出分词器 GGUF");
    return path;
}

VoxCPMTokenizer load(const std::string& path) {
    VoxCPMTokenizer tok;
    vt::expect(tok.load_from_gguf(path), "加载分词器 GGUF");
    return tok;
}

void ids_of(const ChineseCharSplitTokenizer& split, const std::string& text, bool add_bos,
            const std::vector<int32_t>& want, const std::string& what) {
    vt::expect_vector(split.encode(text, add_bos), want, what);
}

void chinese_char_split_and_mixed_text() {
    vt::TempDir dir("tokenizer-");
    const Vocab v = build_vocab();
    const VoxCPMTokenizer tok = load(write_tokenizer(dir, v));
    vt::expect(tok.is_loaded(), "is_loaded");
    vt::expect_eq(tok.bos_token_id(), 1, "bos id");
    vt::expect_eq(tok.eos_token_id(), 2, "eos id");
    vt::expect_eq(tok.unk_token_id(), 0, "unk id");
    const ChineseCharSplitTokenizer split(tok);

    // 中文多字 token 拆成单字；"▁" 前缀保留
    ids_of(split, "你好", false, {3, 4, 5}, "你好");
    ids_of(split, "你好世界", false, {3, 4, 5, 6, 7}, "你好世界");
    // 中英混排：中文拆字、英文保持 BPE 结果
    ids_of(split, "你好hello", false, {3, 4, 5, 10}, "你好hello");
    ids_of(split, "hello world", false, {9, 15}, "hello world（空格 → ▁ 前缀）");
    // 标点
    ids_of(split, "你好。", false, {3, 4, 5, 17}, "句号");
    ids_of(split, "你好，世界", false, {3, 4, 5, 16, 6, 7}, "逗号");
    // 不加 BOS / 加 BOS
    ids_of(split, "你好", true, {1, 3, 4, 5}, "add_bos=true 前置 <s>");
    // 目标文本单独计数：全文 ids 数 ≠ 目标文本 ids 数（引擎 target_text_length 取后者）
    vt::expect_eq(split.encode("你好hello world", false).size(), static_cast<size_t>(5), "prompt+text ids");
    vt::expect_eq(split.encode("hello world", false).size(), static_cast<size_t>(2), "目标文本单独计数");
    // 基础分词器对多字中文 token 的判定
    vt::expect(tok.is_multichar_chinese_token("你好"), "你好 为多字中文 token");
    vt::expect(!tok.is_multichar_chinese_token("你"), "单字不是多字 token");
    vt::expect(!tok.is_multichar_chinese_token("hello"), "英文不是中文 token");
    vt::expect_eq(tok.token_to_id("你好"), 8, "token_to_id");
    vt::expect_eq(tok.token_to_id("不存在的token"), 0, "未知 token → unk id");
    vt::expect_eq(tok.id_to_token(8), std::string("你好"), "id_to_token");
    vt::expect_eq(tok.id_to_token(999), std::string("<unk>"), "越界 id → <unk>");
}

void empty_unknown_and_special_tokens() {
    vt::TempDir dir("tokenizer-");
    const VoxCPMTokenizer tok = load(write_tokenizer(dir, build_vocab()));
    const ChineseCharSplitTokenizer split(tok);
    // 空串：归一化只加前缀 ▁，产生 1 个 token（引擎在 resolve_texts 拒绝空文本，此处固定当前行为）
    ids_of(split, "", false, {3}, "空串 → 仅前缀");
    vt::expect(tok.tokenize("").size() == 1, "tokenize(\"\")");
    // 未知字符：词表无整字时按 UTF-8 字节回退到 byte token；字节也不在词表则 unk（前缀 ▁ 保留）
    ids_of(split, "☺", false, {3, 18, 19, 20}, "☺ → ▁ + E2 98 BA 字节 token");
    // 😀 = F0 9F 98 80：夹具词表含 <0x98>（id 19），其余三字节回退 unk
    ids_of(split, "你好😀", false, {3, 4, 5, 0, 0, 19, 0}, "😀 部分字节命中词表");
    // © = C2 A9：两字节均不在词表 → unk×2
    ids_of(split, "©", false, {3, 0, 0}, "© 字节均不在词表 → unk×2");
    // decode：byte token 拼回字符；▁ → 空格并去掉行首空格；特殊 token 可跳过
    vt::expect_eq(tok.decode({18, 19, 20}), std::string("☺"), "byte token 解码");
    vt::expect_eq(tok.decode({3, 4, 5}), std::string("你好"), "▁你好 → 你好");
    vt::expect_eq(tok.decode({3, 4, 3, 9, 15}), std::string("你  hello world"), "多段解码");
    vt::expect_eq(tok.decode({1, 4}, /*skip_special_tokens=*/false), std::string("<s>你"), "保留特殊 token");
    vt::expect_eq(tok.decode({1, 4}, /*skip_special_tokens=*/true), std::string("你"), "跳过特殊 token");
    vt::expect_eq(tok.decode({1, 2, 3}, /*skip_special_tokens=*/true), std::string(""), "仅特殊 token 与前缀");
}

void rejects_malformed_gguf() {
    vt::TempDir dir("tokenizer-");
    const Vocab v = build_vocab();
    VoxCPMTokenizer tok;
    vt::expect(!tok.is_loaded(), "加载前 is_loaded=false");
    vt::expect(!tok.load_from_gguf(dir.path("missing.gguf")), "文件不存在须失败");
    vt::expect(!tok.is_loaded(), "失败后 is_loaded=false");
    // 缺少 merges → merge_rules 为空 → 失败
    vt::expect(!tok.load_from_gguf(write_tokenizer(dir, v, "no-merges.gguf", "gpt2", /*drop_merges=*/true)),
               "缺 merges 须失败");
    // 模型名不是 gpt2
    vt::expect(!tok.load_from_gguf(write_tokenizer(dir, v, "llama.gguf", "llama")), "非 gpt2 模型须失败");
    // token_type 与 tokens 长度不一致
    {
        vt::GgufWriter w;
        w.str("tokenizer.ggml.model", "gpt2");
        w.str("tokenizer.ggml.pre", "gpt2");
        w.str_array("tokenizer.ggml.tokens", v.tokens);
        std::vector<int32_t> short_types = v.types;
        short_types.pop_back();
        w.i32_array("tokenizer.ggml.token_type", short_types);
        w.str_array("tokenizer.ggml.merges", v.merges);
        w.u32("tokenizer.ggml.bos_token_id", 1);
        w.u32("tokenizer.ggml.eos_token_id", 2);
        w.u32("tokenizer.ggml.unknown_token_id", 0);
        const std::string path = dir.path("short-types.gguf");
        vt::expect(w.write(path), "写出");
        vt::expect(!tok.load_from_gguf(path), "token_type 长度不符须失败");
    }
    // 失败后重新加载正常文件可恢复
    const VoxCPMTokenizer ok = load(write_tokenizer(dir, v, "ok.gguf"));
    vt::expect(ok.is_loaded(), "重新加载成功");
}

}  // namespace

int main() {
    return vt::run("tokenizer", {{"中文拆字、中英混排、标点、不加 BOS", chinese_char_split_and_mixed_text},
                                 {"空串、未知字符与特殊 token", empty_unknown_and_special_tokens},
                                 {"畸形 GGUF 拒绝加载", rejects_malformed_gguf}});
}
