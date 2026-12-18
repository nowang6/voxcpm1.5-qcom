/**
 * @file dit_matmul_test.cpp
 * @brief DiT 五列内核与 ggml_mul_mat 的逐字节一致性，以及行分配在真实多线程图中的路径验证
 *
 * 行分配纯函数、开关解析和状态机的确定性测试见 dit_row_split_test.cpp（不依赖 ggml）。
 * 本文件在真实线程池上验证内核走的是哪条路径，三段都要求 ref 与 fast 逐字节一致
 * （仅支持 FP16FML 的 aarch64 Linux）：
 *   (a) 默认均分；
 *   (b) 强制加权：在 kAuto + pin_requested 下发布末线程重载、首线程重载两种边界，
 *       通过 lease 观测钩子核对内核工作线程实际拿到的区间等于指定边界且不参与测量，
 *       并内置反向自检（均分区间、错位期望、关闭加权都必须被判为不一致）；
 *   (c) auto：真实线程跑完两个测量窗直到定稿或回退，断言状态、原因以及定稿后停止采样。
 *
 * 负向演示：设 VOXCPM_DIT_ROW_SPLIT_TEST_BREAK=off 时，强制段沿用旧测试的 kOff 配置
 * （旧测试的 forced 比较因此只验证了均分），测试必须在“内核实际区间与指定边界不一致”
 * 处以退出码 16 失败。正常配置退出码 0。
 */

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "../src/dit-matmul-split.h"
#include "../src/dit-matmul.h"
#include "voxcpm/backend.h"
#include "voxcpm/context.h"

using namespace voxcpm;

namespace {

constexpr int kMax = kDitRowSplitMaxThreads;

// lease 观测：工作线程在每次 acquire 末尾回调，记录各线程最近一次拿到的区间。
std::atomic<int64_t> g_seen_begin[kMax];
std::atomic<int64_t> g_seen_end[kMax];
std::atomic<int> g_seen_measuring[kMax];

void on_lease(void*, int ith, int nth, int64_t begin, int64_t end, int measuring) {
    (void)nth;
    if (ith < 0 || ith >= kMax) return;
    g_seen_begin[ith].store(begin, std::memory_order_relaxed);
    g_seen_end[ith].store(end, std::memory_order_relaxed);
    g_seen_measuring[ith].store(measuring, std::memory_order_relaxed);
}

void install_probe() {
    for (int i = 0; i < kMax; ++i) {
        g_seen_begin[i].store(-1, std::memory_order_relaxed);
        g_seen_end[i].store(-1, std::memory_order_relaxed);
        g_seen_measuring[i].store(-1, std::memory_order_relaxed);
    }
    DitRowSplitProbe probe;
    probe.lease = &on_lease;
    dit_row_split_set_probe_for_test(&probe);
}

std::vector<int64_t> even_bounds(int64_t n, int nth) {
    std::vector<int64_t> bounds(static_cast<size_t>(nth) + 1);
    for (int i = 0; i <= nth; ++i) bounds[static_cast<size_t>(i)] = n * i / nth;
    return bounds;
}

// 核对各线程最近一次 lease 是否等于 expected（共 nth + 1 个边界）且 measuring 一致。
// 不一致时打印线程号与实际值并返回 false；反向自检传 verbose=false，不打印预期中的不一致。
bool seen_matches(int nth, const std::vector<int64_t>& expected, int measuring, bool verbose = true) {
    bool ok = true;
    for (int i = 0; i < nth; ++i) {
        const int64_t begin = g_seen_begin[i].load(std::memory_order_relaxed);
        const int64_t end = g_seen_end[i].load(std::memory_order_relaxed);
        const int seen_measuring = g_seen_measuring[i].load(std::memory_order_relaxed);
        if (begin == expected[static_cast<size_t>(i)] && end == expected[static_cast<size_t>(i) + 1] &&
            seen_measuring == measuring)
            continue;
        if (verbose)
            std::fprintf(stderr,
                         "lease mismatch: ith=%d expect=[%" PRId64 ",%" PRId64 ") measuring=%d, actual=[%" PRId64
                         ",%" PRId64 ") measuring=%d\n",
                         i, expected[static_cast<size_t>(i)], expected[static_cast<size_t>(i) + 1], measuring, begin,
                         end, seen_measuring);
        ok = false;
    }
    return ok;
}

bool status_bounds_equal(const DitRowSplitStatus& s, const std::vector<int64_t>& bounds) {
    if (s.state != DitRowSplitState::kWeighted || s.nth + 1 != static_cast<int>(bounds.size())) return false;
    return std::equal(bounds.begin(), bounds.end(), s.bounds);
}

struct Case {
    int k = 0;
    int rows = 0;
    VoxCPMContext ctx{ContextType::Graph, 64, 64};
    ggml_tensor* w = nullptr;
    ggml_tensor* x = nullptr;
    ggml_tensor* ref = nullptr;
    ggml_tensor* fast = nullptr;
    ggml_cgraph* graph = nullptr;
    std::vector<ggml_fp16_t> weights;
    std::vector<float> input, a, b;
};

}  // namespace

int main() {
    unsetenv("VOXCPM_DIT_FMLAL");
    VoxCPMBackend backend(3);
    const int nth = backend.n_threads();
    if (nth <= 1 || nth > kMax) {
        std::fprintf(stderr, "SKIP dit-matmul: 需要 2～8 个线程，当前 %d\n", nth);
        return 0;
    }
    const bool supported = dit_fmlal_enabled();
    const char* negative = std::getenv("VOXCPM_DIT_ROW_SPLIT_TEST_BREAK");
    const bool break_mode = negative && std::strcmp(negative, "off") == 0;
    dit_row_split_reset_for_test();
    dit_row_split_configure(DitRowSplitMode::kOff, false);
    install_probe();

    std::vector<std::unique_ptr<Case>> cases;
    for (int k : {1024, 4096}) {
        for (int rows : {1, 17, 128, 1024}) {
            auto c = std::make_unique<Case>();
            c->k = k;
            c->rows = rows;
            auto* raw = c->ctx.raw_context();
            c->w = c->ctx.new_tensor_2d(GGML_TYPE_F16, k, rows);
            c->x = c->ctx.new_tensor_2d(GGML_TYPE_F32, k, 5);
            ggml_set_input(c->w);
            ggml_set_input(c->x);
            c->ref = ggml_mul_mat(raw, c->w, c->x);
            c->fast = dit_mul_mat(raw, c->w, c->x);
            if (c->fast->op != (supported ? GGML_OP_CUSTOM : GGML_OP_MUL_MAT)) return 1;
            // 4 列、跨行步幅和关闭开关都必须走通用实现。
            if (dit_mul_mat(raw, c->w, ggml_view_2d(raw, c->x, k, 4, c->x->nb[1], 0))->op != GGML_OP_MUL_MAT) return 2;
            auto* padded = c->ctx.new_tensor_2d(GGML_TYPE_F32, k + 16, 5);
            if (dit_mul_mat(raw, c->w, ggml_view_2d(raw, padded, k, 5, padded->nb[1], 0))->op != GGML_OP_MUL_MAT)
                return 3;
            setenv("VOXCPM_DIT_FMLAL", "off", 1);
            if (dit_mul_mat(raw, c->w, c->x)->op != GGML_OP_MUL_MAT) return 4;
            unsetenv("VOXCPM_DIT_FMLAL");
            ggml_set_output(c->ref);
            ggml_set_output(c->fast);
            c->graph = c->ctx.new_graph();
            c->ctx.build_forward(c->graph, c->ref);
            c->ctx.build_forward(c->graph, c->fast);
            backend.reserve_compute_memory(c->graph, "dit-matmul-test");
            c->weights.resize(static_cast<size_t>(k) * rows);
            c->input.resize(static_cast<size_t>(k) * 5);
            c->a.resize(static_cast<size_t>(rows) * 5);
            c->b.resize(static_cast<size_t>(rows) * 5);
            unsigned state = 42u + static_cast<unsigned>(k) * 31u + static_cast<unsigned>(rows);
            auto sample = [&]() {
                state = state * 1664525u + 1013904223u;
                return (int(state >> 8) - 8388608) / 8388608.f;
            };
            for (auto& v : c->weights) v = ggml_fp32_to_fp16(sample());
            cases.push_back(std::move(c));
        }
    }

    const float scales[] = {1.f, 0.f, 0.003f, 200.f};
    int checks = 0;
    unsigned seed = 7u;
    // 一次调用：灌入输入，计算 ref 与 fast，要求逐字节一致。失败返回非零。
    auto run_case = [&](Case& c, float scale) -> int {
        auto next = [&]() {
            seed = seed * 1664525u + 1013904223u;
            return (int(seed >> 8) - 8388608) / 8388608.f;
        };
        for (float& v : c.input) v = scale * next();
        backend.alloc_graph(c.graph, "dit-matmul-test");
        backend.tensor_set(c.w, c.weights.data(), 0, ggml_nbytes(c.w));
        backend.tensor_set(c.x, c.input.data(), 0, ggml_nbytes(c.x));
        if (backend.compute(c.graph) != GGML_STATUS_SUCCESS) return 20;
        backend.tensor_get(c.ref, c.a.data(), 0, ggml_nbytes(c.ref));
        backend.tensor_get(c.fast, c.b.data(), 0, ggml_nbytes(c.fast));
        for (float v : c.a)
            if (!std::isfinite(v)) return 21;
        if (std::memcmp(c.a.data(), c.b.data(), ggml_nbytes(c.ref))) {
            std::fprintf(stderr, "mismatch: k=%d rows=%d scale=%g\n", c.k, c.rows, scale);
            return 22;
        }
        return 0;
    };
    auto run_scales = [&](Case& c) -> int {
        for (float scale : scales) {
            if (const int rc = run_case(c, scale)) return rc;
            ++checks;
        }
        return 0;
    };
    auto shape_status = [&](const Case& c) {
        DitRowSplitStatus s;
        if (!dit_row_split_status(c.k, c.rows, &s)) {
            std::fprintf(stderr, "shape k=%d rows=%d 未登记\n", c.k, c.rows);
            std::exit(90);
        }
        return s;
    };

    // (a) 默认均分。
    for (auto& c : cases)
        if (const int rc = run_scales(*c)) return rc;

    int forced_checks = 0, auto_checks = 0;
    if (supported) {
        // (b) 强制加权分配。正常在 kAuto + pin_requested 下进行；负向演示沿用旧测试的 kOff。
        dit_row_split_configure(break_mode ? DitRowSplitMode::kOff : DitRowSplitMode::kAuto, !break_mode);
        for (auto& c : cases) {
            if (c->rows < nth) continue;
            for (int variant = 0; variant < 2; ++variant) {
                std::vector<int64_t> bounds(static_cast<size_t>(nth) + 1);
                if (variant == 0) {
                    for (int i = 0; i < nth; ++i) bounds[static_cast<size_t>(i)] = i;  // 末线程拿 rows-2 行
                    bounds[static_cast<size_t>(nth)] = c->rows;
                } else {
                    bounds[0] = 0;
                    for (int i = 1; i <= nth; ++i)
                        bounds[static_cast<size_t>(i)] = c->rows - (nth - i);  // 首线程拿 rows-2 行
                }
                if (!dit_row_split_force_for_test(c->k, c->rows, nth, bounds.data())) return 8;
                if (!status_bounds_equal(shape_status(*c), bounds)) return 10;
                if (!break_mode) {
                    // 运行前由测试线程直接 acquire：拿到的就是指定区间，且不参与测量。
                    for (int i = 0; i < nth; ++i) dit_row_split_acquire(c->k, c->rows, i, nth);
                    if (!seen_matches(nth, bounds, 0)) return 11;
                    // 反向自检：均分区间与错位期望必须被判为不一致。
                    if (seen_matches(nth, even_bounds(c->rows, nth), 0, false)) return 12;
                    std::vector<int64_t> wrong = bounds;
                    wrong[static_cast<size_t>(nth - 1)] -= 1;
                    if (seen_matches(nth, wrong, 0, false)) return 13;
                    // 反向自检：临时关闭加权后 acquire 返回均分，检查器必须报告不一致。
                    dit_row_split_configure(DitRowSplitMode::kOff, false);
                    for (int i = 0; i < nth; ++i) dit_row_split_acquire(c->k, c->rows, i, nth);
                    if (seen_matches(nth, bounds, 0, false)) return 14;
                    dit_row_split_configure(DitRowSplitMode::kAuto, true);
                    if (!dit_row_split_force_for_test(c->k, c->rows, nth, bounds.data())) return 15;
                }
                if (const int rc = run_scales(*c)) return rc;
                // 内核工作线程实际拿到的区间：等于指定边界且不测量。
                if (!seen_matches(nth, bounds, 0)) return 16;
                forced_checks += 4;
            }
        }
        // (c) auto 测量路径：每种形状跑到定稿或回退，再跑 8 次确认不再采样。
        dit_row_split_configure(DitRowSplitMode::kAuto, true);
        for (auto& c : cases) {
            DitRowSplitStatus s = shape_status(*c);
            int calls = 0;
            while (s.state == DitRowSplitState::kMeasuringEven || s.state == DitRowSplitState::kMeasuringWeighted) {
                if (calls >= 160) {
                    std::fprintf(stderr, "k=%d rows=%d 在 %d 次调用内未定稿\n", c->k, c->rows, calls);
                    return 17;
                }
                if (const int rc = run_scales(*c)) return rc;
                calls += 4;
                s = shape_status(*c);
            }
            const int window = s.window_calls[0] + s.window_calls[1];
            for (int round = 0; round < 2; ++round)
                if (const int rc = run_scales(*c)) return rc;
            calls += 8;
            const DitRowSplitStatus after = shape_status(*c);
            if (after.state != s.state || after.reason != s.reason ||
                after.window_calls[0] + after.window_calls[1] != window)
                return 22;  // 定稿后仍在采样或状态变化
            if (after.state == DitRowSplitState::kWeighted) {
                const std::vector<int64_t> bounds(after.bounds, after.bounds + nth + 1);
                if (!seen_matches(nth, bounds, 0)) return 18;
            } else {
                if (!seen_matches(nth, even_bounds(c->rows, nth), 0)) return 19;
                // 回退必须带有确定的原因；行数不足优先于线程迁移。
                const bool known = after.reason == DitRowSplitReason::kCpuUnstable ||
                                   after.reason == DitRowSplitReason::kFewSamples ||
                                   after.reason == DitRowSplitReason::kFewRows ||
                                   after.reason == DitRowSplitReason::kGainBelowThreshold;
                if (!known) return 20;
                if (c->rows < nth && after.reason != DitRowSplitReason::kFewRows) return 21;
            }
            auto_checks += calls;
        }
        const std::string report = dit_row_split_report();
        size_t begin = 0;
        while (begin < report.size()) {
            const size_t end = report.find('\n', begin);
            std::fprintf(stderr, "[dit-split] %.*s\n", static_cast<int>(std::min(end, report.size()) - begin),
                         report.data() + begin);
            if (end == std::string::npos) break;
            begin = end + 1;
        }
        dit_row_split_configure(DitRowSplitMode::kOff, false);
    }
    dit_row_split_set_probe_for_test(nullptr);
    std::printf("PASS dit-matmul: FMLAL=%d, %d bit-equal checks (even=%d forced=%d auto=%d)\n", supported, checks,
                checks - forced_checks - auto_checks, forced_checks, auto_checks);
    return 0;
}
