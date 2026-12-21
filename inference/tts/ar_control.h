/**
 * @file ar_control.h
 * @brief AR 生成长度上限、停止判定与流式 VAE 提交节奏（TtsEngine §7/§9 的纯判定部分）
 *
 * 自 tts_engine.cpp 的 compute_effective_max / run_ar_loop 提取，生产路径与
 * tests/ar_control_test.cpp 共用同一实现。只含判定逻辑：引擎仍负责 KV 容量收缩、
 * 图执行与音频提交。不依赖 ggml。
 */

#ifndef VOXCPM_AR_CONTROL_H
#define VOXCPM_AR_CONTROL_H

#include <algorithm>
#include <string>
#include <vector>

namespace voxcpm {
namespace ar_control {

// 生成上限（tts.py:164 口径）：min(目标 token 数 × 6 + 10, max_len)，正数 max_frames 进一步
// 限制，再与剩余 KV 容量（kv_max_length − prefill_len）取小。参考转写只占用前缀，不计入
// 目标 token 数。kv_capacity 是双 LM set_kv_capacity 的入参：须容纳前缀和允许生成的全部位置。
struct Capacity {
    int frames_ub = 0;      // min(target × 6 + 10, max_len)
    int frames_capped = 0;  // max_frames 限制后
    int kv_capacity = 0;    // prefill_len + frames_capped
    int effective_max = 0;  // 生成上限
};

inline Capacity capacity(int target_text_length, int max_len, int max_frames, int prefill_len, int kv_max_length) {
    Capacity c;
    c.frames_ub = std::min(static_cast<int>(static_cast<float>(target_text_length) * 6.0f + 10.0f), max_len);
    c.frames_capped = max_frames > 0 ? std::min(c.frames_ub, max_frames) : c.frames_ub;
    c.kv_capacity = prefill_len + c.frames_capped;
    c.effective_max = std::min(c.frames_capped, kv_max_length - prefill_len);
    return c;
}

// stop_logits [2] → argmax（stop_head 无 bias，logits[1] > logits[0] 即预测停止）；相等时为 0。
inline int stop_flag(const float* stop_logits) {
    return stop_logits[1] > stop_logits[0] ? 1 : 0;
}

// 停止判定：用上一帧 ③ 的 stop 预测，i > min_len 时在本帧停止（stop 帧本身仍被解码）。
inline bool should_stop(int i, int min_len, int last_stop_flag) {
    return i > min_len && last_stop_flag == 1;
}

// 单步 KV 槽位越界校验：在 tensor_set / compute 之前拒绝，避免 set_rows 越界写持久 cache。
inline std::string check_step_position(int pos, int n_kv_max, int kv_max_length) {
    if (pos < 0 || pos >= n_kv_max || pos >= kv_max_length)
        return "AR 单步位置 " + std::to_string(pos) + " 超出 KV 范围（n_kv_max=" + std::to_string(n_kv_max) +
               ", 容量 " + std::to_string(kv_max_length) + "）";
    return {};
}

// 流式 VAE 节奏：当前帧推入后 pending 达到 decode_every 即提交整块。末帧（达到上限或
// 本帧将停止）触发的块标 tail，供引擎在 AR 循环退出后借用空闲线程池解码。
struct BlockPlan {
    bool submit = false;
    bool tail = false;
};

inline BlockPlan plan_block(int i, int pending, int decode_every, int effective_max, int min_len, int last_stop_flag) {
    BlockPlan p;
    if (pending != decode_every) return p;
    p.submit = true;
    p.tail = (i + 1 == effective_max) || should_stop(i, min_len, last_stop_flag);
    return p;
}

// 整段模拟（测试与排错用，按 run_ar_loop 的顺序逐步决策）：first_stop_flag 为
// last_stop_flag 首次为 1 的帧号（−1 表示从不预测停止）。返回按提交顺序的块，
// 循环出口不足一块的 pending 走 flush（tail=true）。
struct Block {
    int frames = 0;
    bool tail = false;
    int frame = -1;  // 提交时的 AR 帧号
};

inline std::vector<Block> simulate(int effective_max, int decode_every, int min_len, int first_stop_flag) {
    std::vector<Block> blocks;
    int pending = 0;
    int last = -1;
    for (int i = 0; i < effective_max; ++i) {
        last = i;
        const int flag = (first_stop_flag >= 0 && i >= first_stop_flag) ? 1 : 0;
        ++pending;
        const BlockPlan plan = plan_block(i, pending, decode_every, effective_max, min_len, flag);
        if (plan.submit) {
            blocks.push_back({pending, plan.tail, i});
            pending = 0;
        }
        if (should_stop(i, min_len, flag)) break;
    }
    if (pending > 0) blocks.push_back({pending, true, last});
    return blocks;
}

}  // namespace ar_control
}  // namespace voxcpm

#endif  // VOXCPM_AR_CONTROL_H
