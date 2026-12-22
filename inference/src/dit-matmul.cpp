#include "dit-matmul.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "dit-matmul-split.h"
#include "dit-matmul-trace.h"
#include "ggml-cpu.h"
#include "p0-options.h"

#if defined(__aarch64__) && defined(__linux__) && defined(__ARM_FEATURE_FP16_FML)
#include <asm/hwcap.h>
#include <sys/auxv.h>

#include "fmlal-tile.h"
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

// 与 ggml 的 ARM F32 → F16 舍入一致。布局常量与 tile<Packed> 的读偏移同源（fmlal-tile.h）：
// K=kF16x9PackK 时按 5+4 列交错写出，减少长步幅读取；其他 K 按列连续。
void pack_f16(ggml_tensor* dst, int ith, int nth, void*) {
    const int k = dst->ne[0];
    const auto* x = static_cast<const float*>(dst->src[0]->data);
    auto* y = static_cast<ggml_fp16_t*>(dst->data);
    // 按连续输出的 64 个半精度数分配，避免线程交错写缓存行。
    const int chunks = k * 9 / 64;
    for (int i = chunks * ith / nth * 8; i < chunks * (ith + 1) / nth * 8; ++i) {
        int offset = i * kF16x9PackGroup;
        if (f16x9_packed(k)) {
            // 与 f16x9_pack_offset 互逆：输出块 i 对应列 col0 + b % group、K 组 b / group。
            const int head = kF16x9PackCols * k / kF16x9PackGroup;
            const bool tail = i >= head;
            const int group = tail ? 9 - kF16x9PackCols : kF16x9PackCols;
            const int b = tail ? i - head : i;
            offset = ((tail ? kF16x9PackCols : 0) + b % group) * k + b / group * kF16x9PackGroup;
        }
        const float* p = x + offset;
        const auto v = vcvt_high_f16_f32(vcvt_f16_f32(vld1q_f32(p)), vld1q_f32(p + 4));
        vst1q_u16(y + i * kF16x9PackGroup, vreinterpretq_u16_f16(v));
    }
}

// 每个线程写互不重叠的输出行。
// FMLAL/FMLAL2 直接用半精度输入做单精度累加，沿用 ggml 的四组归约顺序。
template <bool Packed>
void mul_f16(ggml_tensor* dst, int ith, int nth, void* userdata) {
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
        tile<5, Packed>(weights, input, out, row, k, n);
        tile<4, Packed>(weights, input + 5 * k, out + 5 * n, row, k, n);
    }
    dit_row_split_release(lease);
#if defined(VOXCPM_DIT_THREAD_TRACE)
    dit_thread_trace_end_task(trace, lease.begin, lease.end);
#endif
}
}  // namespace
#endif

static bool dit_fmlal_enabled() {
#if defined(__aarch64__) && defined(__linux__) && defined(__ARM_FEATURE_FP16_FML)
    static const bool supported = (getauxval(AT_HWCAP) & HWCAP_ASIMDFHM) != 0;
    if (!supported) return false;
    const char* mode = std::getenv("VOXCPM_DIT_FMLAL");  // 每次建图时读取，测试可动态关闭
    return !mode || std::strcmp(mode, "off") != 0;
#else
    return false;
#endif
}

const char* dit9_mode() {
    if (const char* mode = std::getenv("VOXCPM_DIT_MATMUL9"); mode && *mode) return mode;
#if defined(__aarch64__) && defined(__linux__) && !defined(__ANDROID__)
    // 默认只对已经逐位验收的 QCS8550 板型启用。sysfs 不可读时保持通用路径。
    static const bool validated = [] {
        auto* fp = std::fopen("/sys/devices/soc0/machine", "r");
        if (!fp) return false;
        char name[64] = {};
        const bool match = std::fscanf(fp, "%63s", name) == 1 && !std::strcmp(name, "QCS_KALAMAP");
        std::fclose(fp);
        return match;
    }();
    if (validated) return "all";
#endif
    return "off";
}

namespace {
bool requested(const char* path) {
    const char* mode = dit9_mode();
    return !std::strcmp(mode, "all") || !std::strcmp(mode, path);
}
}  // namespace
bool dit9_f16_enabled() {
    return requested("f16") && dit_fmlal_enabled();
}
bool dit9_q8_enabled() {
#if defined(__aarch64__) && defined(__linux__) && defined(HWCAP2_I8MM)
    return requested("q8") && ggml_cpu_has_matmul_int8() && (getauxval(AT_HWCAP2) & HWCAP2_I8MM) &&
           (getauxval(AT_HWCAP) & HWCAP_ASIMDDP);
#else
    return false;
#endif
}

Dit9Kernel dit9_kernel(const ggml_tensor* w, bool protected_q8) {
    if (!w || !ggml_is_matrix(w) || !ggml_is_contiguous(w)) return Dit9Kernel::kGgml;
    const auto k = w->ne[0], m = w->ne[1];
    const bool mlp = (k == 1024 && m == 4096) || (k == 4096 && m == 1024);
    if (w->type == GGML_TYPE_F16 && (mlp || (k == 1024 && (m == 128 || m == 1024))) && dit9_f16_enabled())
        return Dit9Kernel::kF16;
    // 与当前 ggml_repack_get_optimal_repack_type 的 ARM Q8_0 4x8 选择条件一致。
    if (protected_q8 && mlp && w->type == GGML_TYPE_Q8_0 && dit9_q8_enabled() && w->buffer && w->extra &&
        !std::strcmp(ggml_backend_buffer_name(w->buffer), "CPU_REPACK"))
        return Dit9Kernel::kQ8;
    return Dit9Kernel::kGgml;
}

ggml_tensor* dit9_q8_graph(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x);

ggml_tensor* dit_mul_mat(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x, bool student9, bool protected_q8,
                         DitF16Input* shared) {
#if defined(__aarch64__) && defined(__linux__) && defined(__ARM_FEATURE_FP16_FML)
    const auto k = w->ne[0];
    const bool dense = x->type == GGML_TYPE_F32 && ggml_is_matrix(w) && ggml_is_matrix(x) && k == x->ne[0] &&
                       ggml_is_contiguous(w) && ggml_is_contiguous(x);
    const auto nine = student9 && dense && x->ne[1] == 9 ? dit9_kernel(w, protected_q8) : Dit9Kernel::kGgml;
    if (nine == Dit9Kernel::kQ8) return dit9_q8_graph(ctx, w, x);
    if (nine == Dit9Kernel::kF16) {
        [[maybe_unused]] static const int logged = std::fprintf(stderr, "[LocDiT] FMLAL=1 F16x9 -> F32\n");
        dit_row_split_register(static_cast<int>(w->ne[0]), static_cast<int>(w->ne[1]));
        const bool optimize = p0_enabled("VOXCPM_DIT_F16_PACK9");
        ggml_tensor* half = nullptr;
        if (optimize) {
            [[maybe_unused]] static const int logged_pack = std::fprintf(stderr, "[LocDiT] F16x9 pack9=on\n");
            if (shared && shared->half && shared->half->src[0] == x)
                half = shared->half;
            else {
                half = ggml_set_name(
                    ggml_custom_4d(ctx, GGML_TYPE_F16, k, 9, 1, 1, &x, 1, pack_f16, GGML_N_TASKS_MAX, nullptr),
                    "dit_pack_f16x9");
                if (shared) shared->half = half;
            }
        } else
            half = ggml_cast(ctx, x, GGML_TYPE_F16);
        auto compute = optimize && f16x9_packed(k) ? mul_f16<true> : mul_f16<false>;
        ggml_tensor* args[] = {w, half};
#if defined(VOXCPM_DIT_THREAD_TRACE)
        auto& registry = node_registry();
        registry.push_back(DitMatmulNode{});
        DitMatmulNode& node = registry.back();
        node.info.node_id = static_cast<int32_t>(registry.size());
        node.info.k = static_cast<int32_t>(w->ne[0]);
        node.info.m = static_cast<int32_t>(w->ne[1]);
        node.weight_name = w->name;
        ggml_tensor* out = ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], x->ne[1], 1, 1, args, 2, compute,
                                          GGML_N_TASKS_MAX, &node.info);
#else
        ggml_tensor* out =
            ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], x->ne[1], 1, 1, args, 2, compute, GGML_N_TASKS_MAX, nullptr);
#endif
        // 显式实现标识：OpProfiler 据此区分 FMLAL 与其他 CUSTOM/MUL_MAT 节点。
        ggml_set_name(out, "dit_fmlal_f16x9");
        return out;
    }
#else
    (void)student9;
    (void)protected_q8;
    (void)shared;
#endif
    return ggml_mul_mat(ctx, w, x);
}
}  // namespace voxcpm
