#include "dit-matmul.h"

#include "dit-matmul-split.h"
#include "dit-matmul-trace.h"

#if defined(__aarch64__) && defined(__linux__) && defined(__ARM_FEATURE_FP16_FML)
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(VOXCPM_DIT_THREAD_TRACE)
#include <deque>
#include <string>
#endif
#endif

namespace voxcpm {

#if defined(__aarch64__) && defined(__linux__) && defined(__ARM_FEATURE_FP16_FML)
namespace {

#if defined(VOXCPM_DIT_THREAD_TRACE)
// 图构建期为每个 FMLAL 节点分配稳定元数据；静态图只构建一次，节点编号在
// 整个运行期保持不变。deque 保证已分配元素的地址不因后续 push_back 失效。
// 仅诊断构建编译；生产构建无全局注册表（审查意见 #3）。
// 生命周期：进程级 append-only，条目数等于本进程构建过的 FMLAL 节点数；
// tts-bin/微基准的静态图只构建一次，因此上限固定。图存活期间不得清空，
// 否则 custom op 的 userdata 指针会悬垂。
struct DitMatmulNode {
    DitMatmulNodeInfo info;
    std::string weight_name;
};

std::deque<DitMatmulNode>& node_registry() {
    static std::deque<DitMatmulNode> registry;
    return registry;
}
#endif

inline float16x8_t load_half(const ggml_fp16_t* p) {
    return vreinterpretq_f16_u16(vld1q_u16(p));
}

// 每个线程写互不重叠的输出行。每 16 个权重同时用于 5 个位置，
// FMLAL/FMLAL2 直接用半精度输入做单精度累加，沿用 ggml 的四组归约顺序。
void mul_f16_5(ggml_tensor* dst, int ith, int nth, void* userdata) {
#if defined(VOXCPM_DIT_THREAD_TRACE)
    DitThreadTraceSample* trace = dit_thread_trace_begin_task(ith, nth, dst, userdata);
#else
    (void)userdata;
#endif
    const auto* weights = static_cast<const ggml_fp16_t*>(dst->src[0]->data);
    const auto* input = static_cast<const ggml_fp16_t*>(dst->src[1]->data);
    auto* out = static_cast<float*>(dst->data);
    const int k = dst->src[0]->ne[0];
    const int64_t n = dst->ne[0];
    // 行区间默认均分；线程号与物理核一一绑定且实测有收益时按吞吐加权（P0-2）。
    const DitRowSplitLease lease = dit_row_split_acquire(k, n, ith, nth);
    const int64_t end = lease.end;
    for (int64_t row = lease.begin; row < end; ++row) {
        float32x4_t sum[5][4] = {};
        const auto* w = weights + row * k;
        for (int j = 0; j < k; j += 16) {
            const auto a = load_half(w + j);
            const auto b = load_half(w + j + 8);
#pragma GCC unroll 5
            for (int t = 0; t < 5; ++t) {
                const auto u = load_half(input + t * k + j);
                const auto v = load_half(input + t * k + j + 8);
                sum[t][0] = vfmlalq_low_f16(sum[t][0], a, u);
                sum[t][1] = vfmlalq_high_f16(sum[t][1], a, u);
                sum[t][2] = vfmlalq_low_f16(sum[t][2], b, v);
                sum[t][3] = vfmlalq_high_f16(sum[t][3], b, v);
            }
        }
#pragma GCC unroll 5
        for (int t = 0; t < 5; ++t) {
            auto lo = vaddq_f32(sum[t][0], sum[t][2]);
            auto hi = vaddq_f32(sum[t][1], sum[t][3]);
            out[t * n + row] = vaddvq_f32(vaddq_f32(lo, hi));
        }
    }
    dit_row_split_release(lease);
#if defined(VOXCPM_DIT_THREAD_TRACE)
    dit_thread_trace_end_task(trace, lease.begin, lease.end);
#endif
}
}  // namespace
#endif

bool dit_fmlal_enabled() {
#if defined(__aarch64__) && defined(__linux__) && defined(__ARM_FEATURE_FP16_FML)
    static const bool supported = (getauxval(AT_HWCAP) & HWCAP_ASIMDFHM) != 0;
    if (!supported) return false;
    const char* mode = std::getenv("VOXCPM_DIT_FMLAL");  // 每次建图时读取，测试可动态关闭
    return !mode || std::strcmp(mode, "off") != 0;
#else
    return false;
#endif
}

ggml_tensor* dit_mul_mat(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x) {
#if defined(__aarch64__) && defined(__linux__) && defined(__ARM_FEATURE_FP16_FML)
    if (dit_fmlal_enabled() && w->type == GGML_TYPE_F16 && x->type == GGML_TYPE_F32 && ggml_is_matrix(w) &&
        ggml_is_matrix(x) && x->ne[1] == 5 && w->ne[0] == x->ne[0] && (w->ne[0] == 1024 || w->ne[0] == 4096) &&
        ggml_is_contiguous(w) && ggml_is_contiguous(x)) {
        // 仅在首次实际选中时记录，板端 L4 可据此区分加速与通用回退。
        [[maybe_unused]] static const int logged = std::fprintf(stderr, "[LocDiT] FMLAL=1 F16x5 -> F32\n");
        dit_row_split_register(static_cast<int>(w->ne[0]), static_cast<int>(w->ne[1]));
        ggml_tensor* args[] = {w, ggml_cast(ctx, x, GGML_TYPE_F16)};
#if defined(VOXCPM_DIT_THREAD_TRACE)
        auto& registry = node_registry();
        registry.push_back(DitMatmulNode{});
        DitMatmulNode& node = registry.back();
        node.info.node_id = static_cast<int32_t>(registry.size());
        node.info.k = static_cast<int32_t>(w->ne[0]);
        node.info.m = static_cast<int32_t>(w->ne[1]);
        node.weight_name = w->name;
        ggml_tensor* out =
            ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], 5, 1, 1, args, 2, mul_f16_5, GGML_N_TASKS_MAX, &node.info);
#else
        ggml_tensor* out =
            ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], 5, 1, 1, args, 2, mul_f16_5, GGML_N_TASKS_MAX, nullptr);
#endif
        // 显式实现标识：OpProfiler 据此区分 FMLAL 与其他 CUSTOM/MUL_MAT 节点。
        ggml_set_name(out, "dit_fmlal_f16x5");
        return out;
    }
#endif
    return ggml_mul_mat(ctx, w, x);
}
}  // namespace voxcpm
