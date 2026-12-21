/**
 * @file prompt_feat_test.cpp
 * @brief 参考音色布局、Prefill 输入拼接与首帧切片（tts/prompt_layout.h）
 *
 * 人工数据：value(t,p,c) = 10000·t + 100·p + c（整数标记，float 精确表示）。C 序与 F 序
 * 各写一个最小 npz，经 read_npz_array → check_shape → to_rowmajor 逐元素核对；拼接段、
 * mask 交界、首帧 cond 与预热、prefill/KV 上限边界分别断言。不依赖模型，离散数据精确比较。
 */

#include <cstdint>
#include <string>
#include <vector>

#include "fixtures.h"
#include "test_utils.h"
#include "tts/prompt_layout.h"
#include "voxcpm/prefill.h"  // prefill_max_len

namespace {

namespace prompt_layout = voxcpm::prompt_layout;

constexpr int kP = 4;   // VoxCPM1.5 patch_size
constexpr int kC = 64;  // latent 通道
constexpr int kAudioStart = 101;

float value(int t, int p, int c) {
    return 10000.0f * t + 100.0f * p + c;
}

// [T_a, p_dim, c_dim] 的标记缓冲区，按指定存储顺序排列（F 序：t 最快、c 最慢）。
std::vector<float> marker(int t_a, int p_dim, int c_dim, bool fortran) {
    std::vector<float> data(static_cast<size_t>(t_a) * p_dim * c_dim);
    for (int t = 0; t < t_a; ++t)
        for (int p = 0; p < p_dim; ++p)
            for (int c = 0; c < c_dim; ++c) {
                const size_t idx = fortran ? static_cast<size_t>(t) + static_cast<size_t>(t_a) * p +
                                                 static_cast<size_t>(t_a) * p_dim * c
                                           : (static_cast<size_t>(t) * p_dim + p) * c_dim + c;
                data[idx] = value(t, p, c);
            }
    return data;
}

std::string write_prompt_feat(vt::TempDir& dir, const std::string& name, int t_a, int p, int c, bool fortran) {
    const std::string path = dir.path(name);
    vt::write_npz(path, {{"prompt_feat", vt::npy_f32({t_a, p, c}, fortran, marker(t_a, p, c, fortran))}});
    return path;
}

// 逐元素核对行主序结果等于标记值；失败时打印 (t,p,c) 与实际值。
void expect_markers(const std::vector<float>& rm, int t_a, const std::string& what) {
    vt::expect_eq(rm.size(), static_cast<size_t>(t_a) * kP * kC, what + " size");
    for (int t = 0; t < t_a; ++t)
        for (int p = 0; p < kP; ++p)
            for (int c = 0; c < kC; ++c)
                vt::expect_eq(rm[(static_cast<size_t>(t) * kP + p) * kC + c], value(t, p, c),
                              what + " value(t=" + std::to_string(t) + ",p=" + std::to_string(p) +
                                  ",c=" + std::to_string(c) + ")");
}

// ct 布局 [C,P] 的单 patch 应等于 value(t,·,·)：flat[c + p·C]
void expect_patch_ct(const std::vector<float>& patch, int t, const std::string& what) {
    vt::expect_eq(patch.size(), static_cast<size_t>(kC) * kP, what + " size");
    for (int c = 0; c < kC; ++c)
        for (int p = 0; p < kP; ++p)
            vt::expect_eq(patch[static_cast<size_t>(c) + static_cast<size_t>(p) * kC], value(t, p, c),
                          what + " (c=" + std::to_string(c) + ",p=" + std::to_string(p) + ")");
}

vio::NpyArray read_prompt_feat(const std::string& path) {
    return vio::read_npz_array(path, "prompt_feat");
}

// 两种存储顺序的 [3,4,64]：归一化后逐元素相同，且分别符合标记值。
void both_orders_normalize_identically() {
    vt::TempDir dir("prompt-feat-");
    std::vector<float> rm_c, rm_f;
    for (bool fortran : {false, true}) {
        const std::string path = write_prompt_feat(dir, fortran ? "fortran.npz" : "c.npz", 3, kP, kC, fortran);
        const vio::NpyArray a = read_prompt_feat(path);
        vt::expect_eq(a.fortran_order, fortran, "fortran_order 标志与文件一致");
        vt::expect(prompt_layout::check_shape(a, kP, kC, path).empty(), "形状 [3,4,64] 须通过");
        std::vector<float> rm = prompt_layout::to_rowmajor(a, kP, kC);
        expect_markers(rm, 3, fortran ? "F 序" : "C 序");
        (fortran ? rm_f : rm_c) = rm;
    }
    vt::expect_vector(rm_f, rm_c, "C/F 序归一化结果");
}

// [2,4,64]：最短合法输入，两个 patch 均进入预热；[1,4,64] 在切片前拒绝。
void two_patches_enter_warmup() {
    vt::TempDir dir("prompt-feat-");
    const std::string path = write_prompt_feat(dir, "two.npz", 2, kP, kC, false);
    const vio::NpyArray a = read_prompt_feat(path);
    vt::expect(prompt_layout::check_shape(a, kP, kC, path).empty(), "形状 [2,4,64] 须通过");
    vt::expect(prompt_layout::check_min_patches(2).empty(), "2 patch 须通过最短校验");
    vt::expect(!prompt_layout::check_min_patches(1).empty(), "1 patch 须被拒绝");
    vt::expect(!prompt_layout::check_min_patches(0).empty(), "0 patch 须被拒绝");

    const std::vector<float> rm = prompt_layout::to_rowmajor(a, kP, kC);
    expect_markers(rm, 2, "两 patch 行主序");
    const prompt_layout::Layout layout = prompt_layout::layout(/*n_text_ids=*/3, /*prompt_feat_len=*/2);
    vt::expect_eq(layout.text_length, 4, "L = ids + audio_start");
    vt::expect_eq(layout.prompt_feat_len, 2, "A");
    vt::expect_eq(layout.prefill_len, 6, "T = L + A");
    vt::expect(prompt_layout::check_prefill_len(layout, voxcpm::prefill_max_len, 2048).empty(), "短序列须通过");

    const prompt_layout::FirstFrame first = prompt_layout::slice_first_frame(rm, 2, kP, kC, kC);
    expect_patch_ct(first.prefix_cond, 1, "cond 为最后一个 patch");
    expect_patch_ct(first.warmup[0], 0, "预热第一块为 p₋₂");
    expect_patch_ct(first.warmup[1], 1, "预热第二块为 p₋₁");
    vt::expect_vector(first.prefix_cond, first.warmup[1], "cond 与 p₋₁ 同源");
}

// 形状异常在切片前拒绝：[1,4,64]、[3,2,64]、[3,4,32]、二维、四维、缺成员。
void rejects_bad_shapes_before_slicing() {
    vt::TempDir dir("prompt-feat-");
    struct Case {
        const char* name;
        std::vector<int64_t> shape;
        const char* expect;
    };
    const std::vector<Case> cases = {
        {"one.npz", {1, kP, kC}, "不足 2 patch"},           {"patch.npz", {3, 2, kC}, "形状不是 [T_a,4,64]"},
        {"chan.npz", {3, kP, 32}, "形状不是 [T_a,4,64]"},   {"dim2.npz", {kP, kC}, "形状不是 [T_a,4,64]"},
        {"dim4.npz", {2, 2, 2, kC}, "形状不是 [T_a,4,64]"},
    };
    for (const auto& c : cases) {
        size_t n = 1;
        for (int64_t d : c.shape) n *= static_cast<size_t>(d);
        std::vector<float> data(n);
        for (size_t i = 0; i < n; ++i) data[i] = static_cast<float>(i);
        const std::string path = dir.path(c.name);
        vt::write_npz(path, {{"prompt_feat", vt::npy_f32(c.shape, false, data)}});
        const vio::NpyArray a = read_prompt_feat(path);
        const std::string err = !prompt_layout::check_shape(a, kP, kC, path).empty()
                                    ? prompt_layout::check_shape(a, kP, kC, path)
                                    : prompt_layout::check_min_patches(a.dim(0));
        vt::expect(err.find(c.expect) != std::string::npos, std::string("须被拒绝：") + c.name + "，实际：" + err);
    }
    // 缺少数组：read_npz_array 返回空 NpyArray，形状校验拒绝
    const std::string missing = dir.path("missing.npz");
    vt::write_npz(missing, {{"other", vt::npy_f32({2, kP, kC}, false, marker(2, kP, kC, false))}});
    const vio::NpyArray empty = read_prompt_feat(missing);
    vt::expect(empty.empty(), "缺少数组返回空");
    vt::expect(!prompt_layout::check_shape(empty, kP, kC, missing).empty(), "空数组须被拒绝");
}

// 文本段长度 L、音频段长度 A：总长 L+A，文本以 audio_start 结尾，音频段 token 为零、文本段特征为零。
void compose_text_and_audio_segments() {
    constexpr int kA = 3;
    const std::vector<float> rm = [&] {
        vt::TempDir dir("prompt-feat-");
        const std::string path = write_prompt_feat(dir, "compose.npz", kA, kP, kC, true);
        return prompt_layout::to_rowmajor(read_prompt_feat(path), kP, kC);
    }();
    const std::vector<int32_t> ids = {11, 22, 33};
    const prompt_layout::Layout layout = prompt_layout::layout(ids.size(), kA);
    vt::expect_eq(layout.text_length, 4, "L = 3 ids + audio_start");
    vt::expect_eq(layout.prefill_len, 7, "T = L + A");
    std::vector<int32_t> text_ids = ids;
    text_ids.push_back(kAudioStart);
    const prompt_layout::PrefillInputs in = prompt_layout::compose(text_ids, layout, kP, kC, rm);

    vt::expect_vector(in.tok_text, std::vector<int32_t>{11, 22, 33, kAudioStart, 0, 0, 0}, "tok_text");
    vt::expect_vector(in.text_mask, std::vector<float>{1, 1, 1, 1, 0, 0, 0}, "text_mask");
    vt::expect_vector(in.feat_mask, std::vector<float>{0, 0, 0, 0, 1, 1, 1}, "feat_mask");
    for (int i = 0; i < layout.prefill_len; ++i)
        vt::expect_eq(in.text_mask[static_cast<size_t>(i)] + in.feat_mask[static_cast<size_t>(i)], 1.0f,
                      "每个位置的 mask 之和为 1");
    // 交界处：位置 L−1 → L，text mask 1→0，feat mask 0→1
    vt::expect_eq(in.text_mask[3], 1.0f, "交界前 text_mask");
    vt::expect_eq(in.text_mask[4], 0.0f, "交界后 text_mask");
    vt::expect_eq(in.feat_mask[3], 0.0f, "交界前 feat_mask");
    vt::expect_eq(in.feat_mask[4], 1.0f, "交界后 feat_mask");

    vt::expect_eq(in.feat_in.size(), static_cast<size_t>(layout.prefill_len) * kP * kC, "feat_in 大小");
    constexpr size_t kCpl = static_cast<size_t>(kP) * kC;
    for (size_t i = 0; i < 4 * kCpl; ++i) vt::expect_eq(in.feat_in[i], 0.0f, "文本段特征为零");
    vt::expect_vector(std::vector<float>(in.feat_in.begin() + 4 * kCpl, in.feat_in.end()), rm,
                      "音频段直拷 prompt_feat");
}

// 首帧 cond 与预热：cond 为最后一个 patch，预热按时间顺序取最后两个 patch（5 patch）。
void first_frame_cond_and_warmup_order() {
    vt::TempDir dir("prompt-feat-");
    const std::string path = write_prompt_feat(dir, "five.npz", 5, kP, kC, false);
    const std::vector<float> rm = prompt_layout::to_rowmajor(read_prompt_feat(path), kP, kC);
    const prompt_layout::FirstFrame first = prompt_layout::slice_first_frame(rm, 5, kP, kC, kC);
    expect_patch_ct(first.prefix_cond, 4, "cond = 最后一个 patch（t=4）");
    expect_patch_ct(first.warmup[0], 3, "预热 p₋₂ = t=3");
    expect_patch_ct(first.warmup[1], 4, "预热 p₋₁ = t=4");
    vt::expect_vector(first.prefix_cond, first.warmup[1], "cond 与 p₋₁ 相同");
}

// 长度恰好达到、超过 prefill 或 KV 上限：边界可接受、超限拒绝。
void prefill_and_kv_limits() {
    const int kPrefillMax = voxcpm::prefill_max_len;
    vt::expect_eq(kPrefillMax, 512, "kPrefillMaxSeq");
    // 恰好达到 prefill 上限：T = kPrefillMax → 通过；多 1 → 拒绝
    const int n_exact = kPrefillMax - 1 - /*A=*/2;
    vt::expect(prompt_layout::check_prefill_len(prompt_layout::layout(n_exact, 2), kPrefillMax, 4096).empty(),
               "T == kPrefillMaxSeq 可接受");
    const std::string over_prefill =
        prompt_layout::check_prefill_len(prompt_layout::layout(n_exact + 1, 2), kPrefillMax, 4096);
    vt::expect(over_prefill.find("kPrefillMaxSeq") != std::string::npos, "T > kPrefillMaxSeq 须拒绝：" + over_prefill);
    // prefill 上限先于 KV 判定
    vt::expect(prompt_layout::check_prefill_len(prompt_layout::layout(n_exact + 1, 2), kPrefillMax, 8)
                       .find("kPrefillMaxSeq") != std::string::npos,
               "双超限时先报 prefill 上限");
    // 恰好达到 KV 上限：kv_max_length == T → 通过；少 1 → 拒绝
    const prompt_layout::Layout l = prompt_layout::layout(10, 5);  // T = 16
    vt::expect_eq(l.prefill_len, 16, "T = 11 + 5");
    vt::expect(prompt_layout::check_prefill_len(l, kPrefillMax, 16).empty(), "T == KV 容量可接受");
    vt::expect(prompt_layout::check_prefill_len(l, kPrefillMax, 15).find("超过 KV 容量") != std::string::npos,
               "T > KV 容量须拒绝");
}

}  // namespace

int main() {
    return vt::run("prompt-feat", {{"C/F 序 [3,4,64] 归一化一致", both_orders_normalize_identically},
                                   {"[2,4,64] 最短输入进入预热", two_patches_enter_warmup},
                                   {"异常形状在切片前拒绝", rejects_bad_shapes_before_slicing},
                                   {"文本段/音频段拼接与 mask 交界", compose_text_and_audio_segments},
                                   {"首帧 cond 与预热顺序", first_frame_cond_and_warmup_order},
                                   {"prefill / KV 上限边界", prefill_and_kv_limits}});
}
