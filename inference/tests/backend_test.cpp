/**
 * @file backend_test.cpp
 * @brief CPU gallocr arena：一次预留后交替执行大小不同的静态图，持久数据不被覆盖
 *
 * 对应架构文档 §6.1：图 arena 只存激活，KV / 派生常量放在模型持久缓冲区。
 * 先按较大图 reserve，再交替 alloc + compute 小图与大图；持久权重在独立 buffer，
 * 每次执行后逐位核对。静态图在循环外构建，输入写入后立即执行本图。
 */

#include "voxcpm/backend.h"

#include <cstdint>
#include <string>
#include <vector>

#include "test_utils.h"
#include "voxcpm/context.h"

namespace {

using voxcpm::ContextType;
using voxcpm::VoxCPMBackend;
using voxcpm::VoxCPMContext;

constexpr int kK = 32;
constexpr int kM = 16;
constexpr int kSmallCols = 4;
constexpr int kLargeCols = 24;

std::vector<float> lcg(size_t n, unsigned seed) {
    std::vector<float> out(n);
    uint32_t state = seed * 2654435761u + 17u;
    for (auto& v : out) {
        state = state * 1664525u + 1013904223u;
        v = (int(state >> 8) - 8388608) / 8388608.0f;
    }
    return out;
}

struct Persistent {
    VoxCPMContext ctx{ContextType::Weights, 8, 0};
    ggml_tensor* weight = nullptr;
    ggml_tensor* sentinel = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<float> weight_host;
    std::vector<float> sentinel_host;

    explicit Persistent(VoxCPMBackend& backend) {
        weight = ctx.new_tensor_2d(GGML_TYPE_F32, kK, kM);
        sentinel = ctx.new_tensor_1d(GGML_TYPE_F32, 64);
        buffer = ggml_backend_alloc_ctx_tensors(ctx.raw_context(), backend.raw_backend());
        vt::expect(buffer != nullptr, "持久 buffer 分配");
        ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        weight_host = lcg(static_cast<size_t>(kK) * kM, 3u);
        sentinel_host.assign(64, 0.0f);
        for (int i = 0; i < 64; ++i) sentinel_host[static_cast<size_t>(i)] = 1000.0f + static_cast<float>(i);
        backend.tensor_set(weight, weight_host.data(), 0, weight_host.size() * sizeof(float));
        backend.tensor_set(sentinel, sentinel_host.data(), 0, sentinel_host.size() * sizeof(float));
    }
    ~Persistent() {
        if (buffer) ggml_backend_buffer_free(buffer);
    }
    Persistent(const Persistent&) = delete;
    Persistent& operator=(const Persistent&) = delete;

    void expect_intact(VoxCPMBackend& backend, const std::string& what) const {
        std::vector<float> w(weight_host.size()), s(sentinel_host.size());
        backend.tensor_get(weight, w.data(), 0, w.size() * sizeof(float));
        backend.tensor_get(sentinel, s.data(), 0, s.size() * sizeof(float));
        vt::expect_vector(w, weight_host, what + " 权重");
        vt::expect_vector(s, sentinel_host, what + " 哨兵");
    }
};

struct Graph {
    VoxCPMContext ctx;
    ggml_tensor* in = nullptr;
    ggml_tensor* out = nullptr;
    ggml_cgraph* graph = nullptr;
    int cols = 0;

    Graph(ggml_tensor* weight, int n_cols, bool extra_ops)
        : ctx(ContextType::Graph, extra_ops ? 64 : 16, extra_ops ? 128 : 32), cols(n_cols) {
        in = ctx.new_tensor_2d(GGML_TYPE_F32, kK, n_cols);
        ggml_set_input(in);
        ggml_tensor* y = ggml_mul_mat(ctx.raw_context(), weight, in);
        if (extra_ops) {
            // 大图多几个中间节点，迫使 arena 大于小图
            y = ggml_add(ctx.raw_context(), y, y);
            y = ggml_scale(ctx.raw_context(), y, 0.5f);
            y = ggml_relu(ctx.raw_context(), y);
        }
        out = y;
        ggml_set_output(out);
        graph = ctx.new_graph();
        ctx.build_forward(graph, out);
    }

    std::vector<float> run(VoxCPMBackend& backend, const std::vector<float>& x, const char* stage) {
        vt::expect_eq(x.size(), static_cast<size_t>(kK) * cols, std::string(stage) + " 输入大小");
        backend.alloc_graph(graph, stage);
        backend.tensor_set(in, x.data(), 0, x.size() * sizeof(float));
        vt::expect(backend.compute(graph) == GGML_STATUS_SUCCESS, std::string(stage) + " compute");
        std::vector<float> y(static_cast<size_t>(ggml_nelements(out)));
        backend.tensor_get(out, y.data(), 0, y.size() * sizeof(float));
        for (float v : y) vt::expect(std::isfinite(v), std::string(stage) + " 输出有限");
        return y;
    }
};

void reserve_once_then_alternate() {
    VoxCPMBackend backend(2);
    Persistent persist(backend);
    Graph small(persist.weight, kSmallCols, false);
    Graph large(persist.weight, kLargeCols, true);

    backend.reserve_compute_memory(large.graph, "backend-test.large");
    const size_t arena = backend.compute_buffer_size();
    vt::expect(arena > 0, "reserve 后 arena 非空");
    backend.reserve_compute_memory(small.graph, "backend-test.small");
    vt::expect_eq(backend.compute_buffer_size(), arena, "较小图再次 reserve 不缩小也不应无故扩张");

    const std::vector<float> x_small = lcg(static_cast<size_t>(kK) * kSmallCols, 5u);
    const std::vector<float> x_large = lcg(static_cast<size_t>(kK) * kLargeCols, 7u);

    const std::vector<float> y_small_1 = small.run(backend, x_small, "small-1");
    persist.expect_intact(backend, "小图首次执行后");
    vt::expect_eq(backend.compute_buffer_size(), arena, "小图 alloc 后 arena 不变");

    const std::vector<float> y_large_1 = large.run(backend, x_large, "large-1");
    persist.expect_intact(backend, "大图首次执行后");

    const std::vector<float> y_small_2 = small.run(backend, x_small, "small-2");
    persist.expect_intact(backend, "再次小图后");
    vt::expect_vector(y_small_2, y_small_1, "小图重复执行逐位一致");

    const std::vector<float> y_large_2 = large.run(backend, x_large, "large-2");
    persist.expect_intact(backend, "再次大图后");
    vt::expect_vector(y_large_2, y_large_1, "大图重复执行逐位一致");

    // 换一组输入再交替，确认 arena 复用不会把上一张图的激活泄漏到持久区
    const std::vector<float> x_small_b = lcg(static_cast<size_t>(kK) * kSmallCols, 11u);
    const std::vector<float> y_small_b = small.run(backend, x_small_b, "small-b");
    persist.expect_intact(backend, "换输入后");
    vt::expect(y_small_b != y_small_1, "不同输入须产生不同输出");
    vt::expect_eq(backend.compute_buffer_size(), arena, "交替结束后 arena 仍为一次预留大小");
}

void tensor_set_rejects_overflow_before_ggml() {
    VoxCPMBackend backend(1);
    Persistent persist(backend);
    bool caught = false;
    try {
        backend.tensor_set(persist.sentinel, persist.sentinel_host.data(), 0,
                           persist.sentinel_host.size() * sizeof(float) + 4);
    } catch (const voxcpm::Error&) {
        caught = true;
    }
    vt::expect(caught, "越界 tensor_set 须在调用 ggml 前拒绝");
    persist.expect_intact(backend, "越界写入被拒绝后");
}

}  // namespace

int main() {
    return vt::run("backend", {{"一次预留后交替执行大小图且持久数据完整", reserve_once_then_alternate},
                               {"越界写入在 ggml 前拒绝", tensor_set_rejects_overflow_before_ggml}});
}
