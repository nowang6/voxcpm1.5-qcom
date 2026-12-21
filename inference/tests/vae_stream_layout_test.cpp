/**
 * @file vae_stream_layout_test.cpp
 * @brief 流式 VAE 的 z 拼装：预热图、稳态整批与尾包布局（tts/vae_stream_layout.h）
 *
 * 默认每批 3 个 patch、每 patch 4 个 latent 帧、每帧 64 通道（VoxCPM1.5）。测试用递增帧号
 * 并编码通道号：frame_value(f, c) = 1000·f + c；参考帧 1～8（两个 patch），生成帧从 9 起。
 * 期望布局按帧号从完整时间序列独立截取，再与 compose_* 的输出逐元素比较。
 * 参数化 vae_decode_every = 1/2/3/4；有效采样数按 patch_len = 1764×4 = 7056 核对。
 */

#include "tts/vae_stream_layout.h"

#include <string>
#include <vector>

#include "test_utils.h"

namespace {

using voxcpm::vae_stream_layout::kLatentHistory;

constexpr int kP = 4;   // patch_size
constexpr int kC = 64;  // 通道
constexpr int kHop = 1764;
constexpr int kPatchLen = kHop * kP;  // 7056

float frame_value(int frame, int c) {
    return 1000.0f * frame + c;
}

// ct 布局 [C, P]：patch[c + p·C] = frame_value(first_frame + p, c)
std::vector<float> make_patch(int first_frame) {
    std::vector<float> patch(static_cast<size_t>(kC) * kP);
    for (int p = 0; p < kP; ++p)
        for (int c = 0; c < kC; ++c)
            patch[static_cast<size_t>(c) + static_cast<size_t>(p) * kC] = frame_value(first_frame + p, c);
    return patch;
}

// n 个 patch 的时间序列，帧号从 1 起
std::vector<std::vector<float>> make_patches(int n_patches) {
    std::vector<std::vector<float>> patches;
    for (int k = 0; k < n_patches; ++k) patches.push_back(make_patch(k * kP + 1));
    return patches;
}

// 期望列 → 帧号（0 = 零列）；逐列逐通道核对 z[c·t_tot + col]
void expect_z(const std::vector<float>& z, const std::vector<int>& col_frames, const std::string& what) {
    const int t_tot = static_cast<int>(col_frames.size());
    vt::expect_eq(z.size(), static_cast<size_t>(kC) * t_tot, what + " 大小");
    for (int col = 0; col < t_tot; ++col)
        for (int c = 0; c < kC; ++c) {
            const int frame = col_frames[static_cast<size_t>(col)];
            const float want = frame > 0 ? frame_value(frame, c) : 0.0f;
            vt::expect_eq(z[static_cast<size_t>(c) * t_tot + col], want,
                          what + " (c=" + std::to_string(c) + ",col=" + std::to_string(col) + ")");
        }
}

// 历史前缀 6 帧紧接新区首帧之前：new_first 之前（含）的 6 个帧号
std::vector<int> history(int new_first) {
    std::vector<int> h;
    for (int f = new_first - kLatentHistory; f < new_first; ++f) h.push_back(f);
    return h;
}

std::vector<int> frames(int first, int count) {
    std::vector<int> v;
    for (int i = 0; i < count; ++i) v.push_back(first + i);
    return v;
}

std::vector<int> concat(std::vector<std::vector<int>> parts) {
    std::vector<int> out;
    for (auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

// 预热：最后两个参考 patch（帧 1～8），历史全零，有效采样数 0
void warmup_layout() {
    const auto patches = make_patches(2);
    std::vector<float> z;
    voxcpm::vae_stream_layout::compose_warmup(patches, kP, kC, z);
    std::vector<int> col_frames(kLatentHistory, 0);
    for (int f = 1; f <= 2 * kP; ++f) col_frames.push_back(f);
    expect_z(z, col_frames, "预热");
    vt::expect_eq(voxcpm::vae_stream_layout::valid_samples(0, kPatchLen), static_cast<size_t>(0), "预热无有效采样");
    // 多于两个 patch 时仍只取前两个（p₋₂, p₋₁）
    const auto more = make_patches(5);
    std::vector<float> z5;
    voxcpm::vae_stream_layout::compose_warmup(more, kP, kC, z5);
    vt::expect_vector(z5, z, "预热只消费前两个 patch");
}

void full_batch_and_tails(int decode_every) {
    const std::string tag = "N=" + std::to_string(decode_every);
    const int t_new = kP * decode_every;
    const int t_tot = kLatentHistory + t_new;
    const int kBatchPatch = decode_every;
    constexpr int kBatches = 3;

    // 整批 ×3：帧 9 起每次新区 4N 帧，历史 6 帧
    std::vector<float> z;
    for (int b = 1; b <= kBatches; ++b) {
        const auto patches = make_patches(2 + kBatchPatch * b);
        voxcpm::vae_stream_layout::compose_steady(patches, kP, kC, kBatchPatch, /*pad_zeros_after=*/false, t_new, z);
        const int new_first = 2 * kP + kBatchPatch * kP * (b - 1) + 1;
        expect_z(z, concat({history(new_first), frames(new_first, t_new)}), tag + " 整批 " + std::to_string(b));
        vt::expect_eq(voxcpm::vae_stream_layout::valid_samples(kBatchPatch, kPatchLen),
                      static_cast<size_t>(kBatchPatch) * kPatchLen, tag + " 整批有效采样");
        // 方案示例：N=3 第一整批 3～20
        if (decode_every == 3 && b == 1) {
            vt::expect_eq(z.size(), static_cast<size_t>(kC) * 18, "N=3 每通道 18 列");
            vt::expect_eq(z[0], frame_value(3, 0), "N=3 首整批历史首列为帧 3");
            vt::expect_eq(z[17], frame_value(20, 0), "N=3 首整批新区末列为帧 20");
        }
    }

    // 尾包 1 个 patch：新区贴头（列 6..），其后补零
    const auto patches = make_patches(2 + kBatchPatch * kBatches + 1);
    voxcpm::vae_stream_layout::compose_steady(patches, kP, kC, 1, /*pad_zeros_after=*/true, t_new, z);
    const int total = 2 * kP + kBatchPatch * kP * kBatches + kP;
    std::vector<int> tail1 =
        concat({history(total - kP + 1), frames(total - kP + 1, kP), std::vector<int>(t_tot - kLatentHistory - kP, 0)});
    expect_z(z, tail1, tag + " 尾包 1 patch");
    vt::expect_eq(voxcpm::vae_stream_layout::valid_samples(1, kPatchLen), static_cast<size_t>(kPatchLen),
                  tag + " 尾包 1 patch 有效采样 7056");

    // 尾包 2 个 patch（N ≥ 2）
    if (decode_every >= 2) {
        const auto patches2 = make_patches(2 + kBatchPatch * kBatches + 2);
        voxcpm::vae_stream_layout::compose_steady(patches2, kP, kC, 2, /*pad_zeros_after=*/true, t_new, z);
        const int total2 = 2 * kP + kBatchPatch * kP * kBatches + 2 * kP;
        std::vector<int> tail2 = concat({history(total2 - 2 * kP + 1), frames(total2 - 2 * kP + 1, 2 * kP),
                                         std::vector<int>(t_tot - kLatentHistory - 2 * kP, 0)});
        expect_z(z, tail2, tag + " 尾包 2 patch");
        vt::expect_eq(voxcpm::vae_stream_layout::valid_samples(2, kPatchLen), static_cast<size_t>(2) * kPatchLen,
                      tag + " 尾包 2 patch 有效采样 14112");
    }
    // 方案示例：N=3 尾包 1 patch → 历史 15～20、新区 21～24、8 个零
    if (decode_every == 3) {
        const auto p = make_patches(2 + 3 + 1);  // 参考 2 + 整批 3 + 尾 1 = 帧 1～24
        voxcpm::vae_stream_layout::compose_steady(p, kP, kC, 1, true, t_new, z);
        expect_z(z, concat({history(21), frames(21, 4), std::vector<int>(8, 0)}), "方案示例 尾包");
        vt::expect_eq(voxcpm::vae_stream_layout::valid_samples(3, kPatchLen), static_cast<size_t>(21168),
                      "整批 21168 采样");
    }
}

// 正常模式（贴尾）下不足 N 个 patch：历史不变，新区落在列尾，中间留零
void partial_batch_tail_sticks_to_end() {
    const auto patches = make_patches(2 + 1);  // 帧 1～12
    std::vector<float> z;
    voxcpm::vae_stream_layout::compose_steady(patches, kP, kC, /*n_real=*/1, /*pad_zeros_after=*/false, /*t_new=*/12,
                                              z);
    expect_z(z, concat({history(9), std::vector<int>(8, 0), frames(9, 4)}), "N=3 贴尾新区");
    // 贴头模式同一输入：历史相同，新区落在列 6..9
    std::vector<float> zh;
    voxcpm::vae_stream_layout::compose_steady(patches, kP, kC, 1, /*pad_zeros_after=*/true, 12, zh);
    expect_z(zh, concat({history(9), frames(9, 4), std::vector<int>(8, 0)}), "N=3 贴头新区");
}

void stream_head_zero_history() {
    // 流首：历史帧号 ≤ 0 时保持零（越界保护），不读取 patches 之外的内存
    const auto patches = make_patches(2);
    std::vector<float> z;
    voxcpm::vae_stream_layout::compose_steady(patches, kP, kC, 2, false, 8, z);
    expect_z(z, concat({std::vector<int>(6, 0), frames(1, 8)}), "流首前置零");
}

}  // namespace

int main() {
    return vt::run("vae-stream-layout", {{"预热：最后两个参考 patch", warmup_layout},
                                         {"N=1 整批与尾包", [] { full_batch_and_tails(1); }},
                                         {"N=2 整批与尾包", [] { full_batch_and_tails(2); }},
                                         {"N=3 整批与尾包", [] { full_batch_and_tails(3); }},
                                         {"N=4 整批与尾包", [] { full_batch_and_tails(4); }},
                                         {"贴尾/贴头新区与历史", partial_batch_tail_sticks_to_end},
                                         {"流首前置零", stream_head_zero_history}});
}
