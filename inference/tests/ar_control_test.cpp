/**
 * @file ar_control_test.cpp
 * @brief AR 生成长度上限、停止判定与流式 VAE 提交节奏（tts/ar_control.h）
 *
 * 上限表按 unit-test-plan §2.2；停止边界以零为起点（last_stop_flag 初值 0）；提交节奏
 * 用 simulate 整段回放，核对整块标记、不足一块的排空路径与"最后一个 patch 恰好输出一次"。
 * 全部为离散判定，不依赖 ggml 与模型。
 */

#include "tts/ar_control.h"

#include <string>
#include <vector>

#include "test_utils.h"

namespace {

using voxcpm::ar_control::Block;
using voxcpm::ar_control::BlockPlan;
using voxcpm::ar_control::Capacity;

// | 目标 token 数 | max_len | 剩余 KV | max_frames | frames_capped | 期望生成上限 |
struct CapacityCase {
    int target;
    int max_len;
    int kv_remaining;
    int max_frames;
    int frames_capped;
    int effective_max;
};

constexpr int kPrefill = 20;  // 前缀占用（参考转写 + audio_start + 音频段）

void capacity_table() {
    const std::vector<CapacityCase> cases = {
        {5, 100, 80, 0, 40, 40}, {5, 32, 80, 0, 32, 32}, {5, 100, 80, 7, 7, 7},
        {5, 100, 1, 7, 7, 1},    {5, 100, 0, 0, 40, 0},
    };
    for (const auto& c : cases) {
        const Capacity cap =
            voxcpm::ar_control::capacity(c.target, c.max_len, c.max_frames, kPrefill, kPrefill + c.kv_remaining);
        vt::expect_eq(cap.frames_capped, c.frames_capped, "max_frames 限制后的帧数上界");
        vt::expect_eq(cap.effective_max, c.effective_max,
                      "上限表 target=" + std::to_string(c.target) + " max_len=" + std::to_string(c.max_len) +
                          " kv=" + std::to_string(c.kv_remaining) + " max_frames=" + std::to_string(c.max_frames));
        // 双 LM 共用同一 kv_capacity（set_kv_capacity 入参 = 前缀 + 帧数上界）：
        // 容纳前缀和允许生成的全部位置；KV 充裕时等于前缀 + 生成上限，KV 紧张时收缩请求超出上限、由 effective_max 截断
        vt::expect_eq(cap.kv_capacity, kPrefill + c.frames_capped, "kv_capacity = 前缀 + 帧数上界");
        vt::expect(cap.kv_capacity >= kPrefill + cap.effective_max, "kv_capacity 覆盖前缀与全部生成位置");
        if (c.frames_capped <= c.kv_remaining)
            vt::expect_eq(cap.effective_max, c.frames_capped, "KV 充裕时上限 = 帧数上界");
    }
    // 目标 token 数 × 6 + 10 为浮点累加，整数目标下须精确
    vt::expect_eq(voxcpm::ar_control::capacity(/*target=*/7, /*max_len=*/2048, /*max_frames=*/0, /*prefill=*/30,
                                               /*kv=*/4096)
                      .effective_max,
                  52, "7×6+10");
    // 参考转写只影响前缀占用：目标 token 数不变时上限不随前缀变化（只要 KV 足够）
    vt::expect_eq(voxcpm::ar_control::capacity(5, 100, 0, 200, 4096).effective_max,
                  voxcpm::ar_control::capacity(5, 100, 0, 50, 4096).effective_max, "前缀长度不影响上限");
}

void stop_boundary_from_zero() {
    // 以零为起点（last_stop_flag 初值 0）：上一轮预测停止时，i == min_len 继续，i == min_len+1 停止
    vt::expect(!voxcpm::ar_control::should_stop(2, /*min_len=*/2, /*last_stop_flag=*/1), "i == min_len 继续");
    vt::expect(voxcpm::ar_control::should_stop(3, 2, 1), "i == min_len + 1 停止");
    vt::expect(!voxcpm::ar_control::should_stop(100, 2, 0), "未预测停止永不停止");
    vt::expect(!voxcpm::ar_control::should_stop(0, 2, 1) && !voxcpm::ar_control::should_stop(1, 2, 1),
               "min_len 内即使预测停止也继续");
    // stop_logits 相等时继续（argmax 取 0）
    const float equal[2] = {0.25f, 0.25f};
    vt::expect_eq(voxcpm::ar_control::stop_flag(equal), 0, "相等 logits → 继续");
    const float stop[2] = {0.3f, 0.5f};
    vt::expect_eq(voxcpm::ar_control::stop_flag(stop), 1, "logits[1] > logits[0] → 停止");
    const float go[2] = {0.5f, 0.3f};
    vt::expect_eq(voxcpm::ar_control::stop_flag(go), 0, "logits[0] ≥ logits[1] → 继续");
}

void step_position_guard() {
    using voxcpm::ar_control::check_step_position;
    vt::expect(check_step_position(0, 8, 16).empty(), "位置 0 合法");
    vt::expect(check_step_position(7, 8, 16).empty(), "n_kv_max − 1 合法");
    vt::expect(!check_step_position(8, 8, 16).empty(), "pos == n_kv_max 越界");
    vt::expect(!check_step_position(16, 16, 16).empty(), "pos == 容量 越界");
    vt::expect(!check_step_position(-1, 8, 16).empty(), "负位置越界");
}

// 核对 simulate 结果：块列表、总 patch 数 == 生成帧数、末块为 tail、每个 patch 恰好输出一次。
void expect_blocks(const std::vector<Block>& got, const std::vector<Block>& want, const std::string& what) {
    vt::expect_eq(got.size(), want.size(), what + " 块数");
    for (size_t i = 0; i < want.size(); ++i) {
        vt::expect_eq(got[i].frames, want[i].frames, what + " 块 " + std::to_string(i) + " 帧数");
        vt::expect_eq(got[i].tail, want[i].tail, what + " 块 " + std::to_string(i) + " tail");
        vt::expect_eq(got[i].frame, want[i].frame, what + " 块 " + std::to_string(i) + " 提交帧");
    }
    size_t total = 0;
    int next = 0;
    for (const auto& b : got) {
        total += static_cast<size_t>(b.frames);
        // 每块覆盖连续的 [next, next + frames)，块内最后一帧即提交帧
        vt::expect_eq(next + b.frames - 1, b.frame, what + " 块覆盖连续帧");
        next += b.frames;
    }
    if (!got.empty()) vt::expect(got.back().tail, what + " 末块须为 tail");
    // 末块之后不再有 pending：最后一帧恰被最后一块覆盖
    vt::expect_eq(total, static_cast<size_t>(next), what + " 每个 patch 恰好输出一次");
}

void commit_before_stop_natural() {
    // 自然停止：帧 10 预测停止（i > min_len），帧 10 的 patch 先计入 pending 再停止 → flush 2 帧
    const auto blocks = voxcpm::ar_control::simulate(/*effective_max=*/40, /*decode_every=*/3, /*min_len=*/2,
                                                     /*first_stop_flag=*/10);
    expect_blocks(blocks, {{3, false, 2}, {3, false, 5}, {3, false, 8}, {2, true, 10}}, "自然停止");
}

void commit_before_stop_limit() {
    // 达到上限 7：帧 6 落在不足一块的排空路径
    const auto blocks = voxcpm::ar_control::simulate(7, 3, 2, -1);
    expect_blocks(blocks, {{3, false, 2}, {3, false, 5}, {1, true, 6}}, "达到上限");
    // 恰好整批达到上限：末块留到出口 flush
    expect_blocks(voxcpm::ar_control::simulate(6, 3, 2, -1), {{3, false, 2}, {3, true, 5}}, "整批达到上限");
    // 上限为 0：不生成、不提交
    vt::expect(voxcpm::ar_control::simulate(0, 3, 2, -1).empty(), "effective_max=0 无块");
}

void commit_before_stop_both() {
    // 两者同时：帧 6 预测停止且 i + 1 == effective_max；帧 6 不足一块 → 先停止再 flush
    expect_blocks(voxcpm::ar_control::simulate(7, 3, 2, 6), {{3, false, 2}, {3, false, 5}, {1, true, 6}}, "同时发生");
    // 停止帧恰为整批末帧：末块留到出口 flush
    expect_blocks(voxcpm::ar_control::simulate(6, 3, 2, 5), {{3, false, 2}, {3, true, 5}}, "停止帧落在整批");
    // 预测停止落在 min_len：该帧继续，下一帧停止
    expect_blocks(voxcpm::ar_control::simulate(40, 3, 2, 2), {{3, false, 2}, {1, true, 3}}, "min_len 边界");
}

void plan_block_matches_simulation() {
    // 逐帧决策与整段模拟一致：N=1 每帧一块；N=3 末帧标 tail
    expect_blocks(voxcpm::ar_control::simulate(4, 1, 2, -1),
                  {{1, false, 0}, {1, false, 1}, {1, false, 2}, {1, true, 3}}, "N=1");
    expect_blocks(voxcpm::ar_control::simulate(2, 3, 2, -1), {{2, true, 1}}, "不足一块整体 flush");
    const BlockPlan none = voxcpm::ar_control::plan_block(/*i=*/1, /*pending=*/2, 3, 6, 2, 0);
    vt::expect(!none.submit && !none.tail, "pending 未满不提交");
    const BlockPlan full = voxcpm::ar_control::plan_block(2, 3, 3, 6, 2, 1);
    vt::expect(full.submit && !full.tail, "i == min_len 时预测停止不标 tail");
    const BlockPlan stop = voxcpm::ar_control::plan_block(5, 3, 3, 9, 2, 1);
    vt::expect(!stop.submit && stop.tail, "预测停止的整块延迟到循环出口");
    const BlockPlan limit = voxcpm::ar_control::plan_block(2, 3, 3, 3, 3, 0);
    vt::expect(!limit.submit && limit.tail, "仅达到上限时，最后一次 LM 计算前不得提交满尾块");
}

}  // namespace

int main() {
    return vt::run("ar-control", {{"生成上限表与双 LM 容量", capacity_table},
                                  {"以零为起点的停止边界", stop_boundary_from_zero},
                                  {"单步位置越界校验", step_position_guard},
                                  {"先提交当前 patch 再停止：自然停止", commit_before_stop_natural},
                                  {"先提交当前 patch 再停止：达到上限", commit_before_stop_limit},
                                  {"先提交当前 patch 再停止：同时发生", commit_before_stop_both},
                                  {"逐帧决策与整段模拟一致", plan_block_matches_simulation}});
}
