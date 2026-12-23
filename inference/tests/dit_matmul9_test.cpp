#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "../src/dit-matmul-split.h"
#include "../src/dit-matmul.h"
#include "../src/p0-options.h"
#include "voxcpm/backend.h"
#include "voxcpm/context.h"

using namespace voxcpm;
namespace {
using Shape = std::pair<int, int>;
// 端到端比较 Gate/Up、SwiGLU 和 Down，同时验证共享节点与回退条件。
bool check_mlp(int threads) {
    VoxCPMBackend backend(threads);
    VoxCPMContext weights(ContextType::Graph, 64, 64), graph(ContextType::Graph, 128, 128);
    auto* ctx = graph.raw_context();
    auto* x = graph.new_tensor_2d(GGML_TYPE_F32, 1024, 9);
    ggml_set_input(x);
    auto* gate = weights.new_tensor_2d(GGML_TYPE_Q8_0, 1024, 4096);
    auto* up = weights.new_tensor_2d(GGML_TYPE_Q8_0, 1024, 4096);
    auto* down = weights.new_tensor_2d(GGML_TYPE_Q8_0, 4096, 1024);
    auto fused = [&](ggml_tensor* input, bool student = true, bool protect = true) {
        return dit9_q8_mlp(ctx, gate, up, down, input, student, protect);
    };
    setenv("VOXCPM_DIT_Q8_FUSE9", "on", 1);
    if (fused(x)) return false;
    if (!dit9_q8_enabled()) return true;
    auto* buft = backend.cpu_repack_buffer_type();
    if (!buft) return false;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(weights.raw_context(), buft), ggml_backend_buffer_free);
    if (!buffer) return false;
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(123);
    auto sample = [&]() { return (int(rng() >> 8) - 8388608) / 8388608.f; };
    for (auto* w : {gate, up, down}) {
        std::vector<float> values(ggml_nelements(w));
        for (auto& v : values) v = sample() / 32;
        std::vector<uint8_t> bytes(ggml_nbytes(w));
        ggml_quantize_chunk(w->type, values.data(), bytes.data(), 0, w->ne[1], w->ne[0], nullptr);
        backend.tensor_set(w, bytes.data(), 0, bytes.size());
    }
    dit_row_split_reset_for_test();
    dit_row_split_configure(DitRowSplitMode::kAuto, true);
    if (fused(x, false) || fused(x, true, false) || fused(graph.new_tensor_2d(GGML_TYPE_F32, 1024, 8))) return false;
    unsetenv("VOXCPM_DIT_Q8_FUSE9");
    if (fused(x)) return false;
    setenv("VOXCPM_DIT_Q8_FUSE9", "on", 1);
    auto* fast = fused(x);
    if (!fast || fast->src[0]->src[0]->src[0] != fast->src[0]->src[1]->src[0]) return false;
    auto* ref = ggml_mul_mat(ctx, down, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, gate, x), ggml_mul_mat(ctx, up, x)));
    ggml_set_output(ref);
    ggml_set_output(fast);
    auto* g = graph.new_graph();
    graph.build_forward(g, ref);
    graph.build_forward(g, fast);
    backend.reserve_compute_memory(g, "mlp9");
    std::vector<float> input(1024 * 9), a(input.size()), b(input.size());
    for (int test = 0; test < 4; test++) {
        if (test == 2 && threads == 3) {
            for (int nb : {32, 128}) {
                int rows = 32768 / nb;
                int64_t bounds[] = {0, rows / 4, rows / 2, rows};
                if (!dit_row_split_force_for_test(nb, rows, threads, bounds)) return false;
            }
        }
        for (auto& v : input) v = test == 0 ? 0.f : sample();
        if (test == 2) input[8 * 1024 + 31] = 200.f;
        if (test == 3)
            for (size_t i = 0; i < input.size(); ++i) input[i] = i % 32 == 0 ? 127.f : float(i % 31) - 15.5f;
        backend.alloc_graph(g, "mlp9");
        backend.tensor_set(x, input.data(), 0, ggml_nbytes(x));
        if (backend.compute(g) != GGML_STATUS_SUCCESS) return false;
        backend.tensor_get(ref, a.data(), 0, ggml_nbytes(ref));
        backend.tensor_get(fast, b.data(), 0, ggml_nbytes(fast));
        for (size_t i = 0; i < a.size(); ++i)
            if (!std::isfinite(a[i]) || std::memcmp(&a[i], &b[i], 4)) {
                std::fprintf(stderr, "mlp9 threads=%d case=%d i=%zu ref=%a actual=%a\n", threads, test, i, a[i], b[i]);
                return false;
            }
    }
    return true;
}
// 蒸馏 DiT 的四种 F16 九列形状；Q8 内核只在其中两种 MLP 形状上启用。
constexpr Shape kShapes[] = {{1024, 128}, {1024, 1024}, {1024, 4096}, {4096, 1024}};
// 回退判定与 m 无关，省掉重复的 1024x1024。
constexpr Shape kFallbackShapes[] = {{1024, 128}, {1024, 4096}, {4096, 1024}};

bool check(int k, int m, bool q8, int threads) {
    VoxCPMBackend backend(threads);
    VoxCPMContext weights(ContextType::Graph, 64, 64), graph(ContextType::Graph, 128, 128);
    auto* ctx = graph.raw_context();
    auto* x = graph.new_tensor_2d(GGML_TYPE_F32, k, 9);
    ggml_set_input(x);
    const auto type = q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    auto* w = weights.new_tensor_2d(type, k, m);
    auto* buft = q8 && dit9_q8_enabled() ? backend.cpu_repack_buffer_type() : ggml_backend_cpu_buffer_type();
    if (!buft) return false;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(weights.raw_context(), buft), ggml_backend_buffer_free);
    if (!buffer) return false;
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(42);
    auto sample = [&]() { return (int(rng() >> 8) - 8388608) / 8388608.f; };
    std::vector<float> values(k * m);
    for (float& v : values) v = sample();
    std::vector<uint8_t> bytes(ggml_nbytes(w));
    ggml_quantize_chunk(type, values.data(), bytes.data(), 0, m, k, nullptr);
    backend.tensor_set(w, bytes.data(), 0, bytes.size());
    dit_row_split_reset_for_test();
    dit_row_split_configure(DitRowSplitMode::kAuto, true);
    const bool supported = q8 ? dit9_q8_enabled() : dit9_f16_enabled();
    if (dit_mul_mat(ctx, w, x, false)->op != GGML_OP_MUL_MAT) return false;
    if (q8 && dit_mul_mat(ctx, w, x, true, false)->op != GGML_OP_MUL_MAT) return false;
    if (dit_mul_mat(ctx, graph.new_tensor_2d(type, k, 64), x, true, true)->op != GGML_OP_MUL_MAT) return false;
    if (q8 && dit_mul_mat(ctx, graph.new_tensor_2d(type, k, m), x, true, true)->op != GGML_OP_MUL_MAT) return false;
    setenv("VOXCPM_DIT_FMLAL", "off", 1);
    if (!q8 && dit_mul_mat(ctx, w, x, true, true)->op != GGML_OP_MUL_MAT) return false;
    unsetenv("VOXCPM_DIT_FMLAL");
    auto* padded = graph.new_tensor_2d(GGML_TYPE_F32, k + 16, 9);
    if (dit_mul_mat(ctx, w, ggml_view_2d(ctx, padded, k, 9, padded->nb[1], 0), true, true)->op != GGML_OP_MUL_MAT)
        return false;
    if (dit_mul_mat(ctx, w, graph.new_tensor_3d(GGML_TYPE_F32, k, 9, 2), true, true)->op != GGML_OP_MUL_MAT)
        return false;
    for (const char* mode : {"off", "invalid", "f16", "q8", "all"}) {
        setenv("VOXCPM_DIT_MATMUL9", mode, 1);
        const bool use = supported && (!std::strcmp(mode, "all") || !std::strcmp(mode, q8 ? "q8" : "f16"));
        if (dit_mul_mat(ctx, w, x, true, true)->op != (use ? GGML_OP_CUSTOM : GGML_OP_MUL_MAT)) return false;
    }
    auto* ref = ggml_mul_mat(ctx, w, x);
    DitF16Input shared;
    auto* fast = dit_mul_mat(ctx, w, x, true, true, &shared);
    if (!q8 && supported && p0_enabled("VOXCPM_DIT_F16_PACK9")) {
        auto* other = dit_mul_mat(ctx, w, x, true, true, &shared);
        if (!shared.half || shared.half != fast->src[1] || shared.half != other->src[1] ||
            shared.half->op != GGML_OP_CUSTOM)
            return false;
    }
    ggml_set_output(ref);
    ggml_set_output(fast);
    auto* g = graph.new_graph();
    graph.build_forward(g, ref);
    graph.build_forward(g, fast);
    backend.reserve_compute_memory(g, "dit9");
    std::vector<float> input(k * 9), a(m * 9), b(m * 9);
    for (int test = 0; test < 4; test++) {
        if (test == 2 && threads == 3 && supported) {
            int rows = q8 ? m / 4 : m;
            int64_t bounds[] = {0, rows / 4, rows / 2, rows};
            if (!dit_row_split_force_for_test(q8 ? k / 32 : k, rows, threads, bounds)) return false;
        }
        for (auto& v : input) v = test == 0 ? 0.f : sample();
        if (test == 2) input[8 * k + 31] = 200.f;
        if (test == 3) {
            for (int i = 0; i < 9 * k; i++) input[i] = i % 32 == 0 ? 127.f : float(i % 31) - 15.5f;
        }
        backend.alloc_graph(g, "dit9");
        backend.tensor_set(x, input.data(), 0, ggml_nbytes(x));
        if (backend.compute(g) != GGML_STATUS_SUCCESS) return false;
        backend.tensor_get(ref, a.data(), 0, ggml_nbytes(ref));
        backend.tensor_get(fast, b.data(), 0, ggml_nbytes(fast));
        for (int i = 0; i < m * 9; i++)
            if (!std::isfinite(a[i]) || std::memcmp(&a[i], &b[i], sizeof(float))) {
                std::fprintf(stderr, "case=%d col=%d row=%d ref=%a actual=%a\n", test, i / m, i % m, a[i], b[i]);
                return false;
            }
    }
    return true;
}

// 生产图回退路径：官方双分支 2×9（3D）、student9=false、不连续 9 列、未进 REPACK 的 Q8_0。
// dit_mul_mat 在这些形状上须回到 ggml_mul_mat，输出与独立 ggml 基线逐字节一致。
bool check_ggml_fallback(int k, int m, bool q8) {
    VoxCPMBackend backend(2);
    VoxCPMContext weights(ContextType::Graph, 64, 64), graph(ContextType::Graph, 256, 256);
    auto* ctx = graph.raw_context();
    const auto type = q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    auto* w = weights.new_tensor_2d(type, k, m);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(weights.raw_context(), ggml_backend_cpu_buffer_type()),
        ggml_backend_buffer_free);
    if (!buffer) return false;
    std::mt19937 rng(7);
    auto sample = [&]() { return (int(rng() >> 8) - 8388608) / 8388608.f; };
    std::vector<float> values(static_cast<size_t>(k) * m);
    for (float& v : values) v = sample();
    std::vector<uint8_t> bytes(ggml_nbytes(w));
    ggml_quantize_chunk(type, values.data(), bytes.data(), 0, m, k, nullptr);
    backend.tensor_set(w, bytes.data(), 0, bytes.size());

    auto fill = [&](size_t n) {
        std::vector<float> input(n);
        for (float& v : input) v = sample();
        return input;
    };

    // 同一张静态图放入全部回退形状，避免跨图复用已分配输入张量。
    auto* x9 = graph.new_tensor_2d(GGML_TYPE_F32, k, 9);
    auto* x2x9 = graph.new_tensor_3d(GGML_TYPE_F32, k, 9, 2);
    auto* padded = graph.new_tensor_2d(GGML_TYPE_F32, k + 16, 9);
    ggml_set_input(x9);
    ggml_set_input(x2x9);
    ggml_set_input(padded);
    auto* view = ggml_view_2d(ctx, padded, k, 9, padded->nb[1], 0);

    auto* ref9 = ggml_mul_mat(ctx, w, x9);
    auto* fast9 = dit_mul_mat(ctx, w, x9, false, false);
    auto* ref2 = ggml_mul_mat(ctx, w, x2x9);
    auto* fast2 = dit_mul_mat(ctx, w, x2x9, true, false);
    auto* ref2b = ggml_mul_mat(ctx, w, x2x9);
    auto* fast2b = dit_mul_mat(ctx, w, x2x9, false, false);
    auto* refv = ggml_mul_mat(ctx, w, view);
    auto* fastv = dit_mul_mat(ctx, w, view, true, true);
    for (ggml_tensor* t : {ref9, fast9, ref2, fast2, ref2b, fast2b, refv, fastv}) ggml_set_output(t);
    if (fast9->op != GGML_OP_MUL_MAT || fast2->op != GGML_OP_MUL_MAT || fast2b->op != GGML_OP_MUL_MAT ||
        fastv->op != GGML_OP_MUL_MAT)
        return false;

    auto* g = graph.new_graph();
    for (ggml_tensor* t : {ref9, fast9, ref2, fast2, ref2b, fast2b, refv, fastv}) graph.build_forward(g, t);
    backend.reserve_compute_memory(g, "dit9-fallback");
    backend.alloc_graph(g, "dit9-fallback");
    const auto in9 = fill(static_cast<size_t>(ggml_nelements(x9)));
    const auto in2 = fill(static_cast<size_t>(ggml_nelements(x2x9)));
    const auto inp = fill(static_cast<size_t>(ggml_nelements(padded)));
    backend.tensor_set(x9, in9.data(), 0, ggml_nbytes(x9));
    backend.tensor_set(x2x9, in2.data(), 0, ggml_nbytes(x2x9));
    backend.tensor_set(padded, inp.data(), 0, ggml_nbytes(padded));
    if (backend.compute(g) != GGML_STATUS_SUCCESS) return false;

    auto same = [&](ggml_tensor* ref, ggml_tensor* fast, const char* tag) {
        std::vector<float> a(static_cast<size_t>(ggml_nelements(ref))), b(a.size());
        backend.tensor_get(ref, a.data(), 0, ggml_nbytes(ref));
        backend.tensor_get(fast, b.data(), 0, ggml_nbytes(fast));
        for (size_t i = 0; i < a.size(); ++i)
            if (!std::isfinite(a[i]) || std::memcmp(&a[i], &b[i], sizeof(float))) {
                std::fprintf(stderr, "fallback %s mismatch i=%zu ref=%a actual=%a\n", tag, i, a[i], b[i]);
                return false;
            }
        return true;
    };
    return same(ref9, fast9, "official-student9-off") && same(ref2, fast2, "official-2x9") &&
           same(ref2b, fast2b, "official-2x9-student9-off") && same(refv, fastv, "discontiguous-view");
}
}  // namespace
int main() {
    setenv("VOXCPM_DIT_MATMUL9", "all", 1);
    unsetenv("VOXCPM_DIT_FMLAL");
    std::fprintf(stderr, "FMLAL=%d I8MM=%d\n", dit9_f16_enabled(), dit9_q8_enabled());
    unsetenv("VOXCPM_DIT_F16_PACK9");
    for (int threads : {1, 2, 3})
        if (!check_mlp(threads)) return 1;
    if (dit9_q8_enabled()) std::fprintf(stderr, "mlp9: 12 fused cases bitwise equal\n");
    unsetenv("VOXCPM_DIT_Q8_FUSE9");
    for (int threads : {1, 2, 3})
        for (auto [k, m] : kShapes)
            for (bool q8 : {false, true}) {
                if (q8 && k != 4096 && m != 4096) continue;
                if (!check(k, m, q8, threads)) {
                    std::fprintf(stderr, "FAIL k=%d m=%d q8=%d threads=%d\n", k, m, q8, threads);
                    return 1;
                }
            }
    setenv("VOXCPM_DIT_F16_PACK9", "on", 1);
    for (int threads : {1, 2, 3})
        for (auto [k, m] : kShapes)
            if (!check(k, m, false, threads)) {
                std::fprintf(stderr, "FAIL pack9 k=%d m=%d threads=%d\n", k, m, threads);
                return 1;
            }
    for (auto [k, m] : kFallbackShapes)
        for (bool q8 : {false, true}) {
            if (q8 && k != 4096 && m != 4096) continue;
            if (!check_ggml_fallback(k, m, q8)) {
                std::fprintf(stderr, "FAIL fallback k=%d m=%d q8=%d\n", k, m, q8);
                return 1;
            }
        }
    // 每个 check() 跑 4 组输入：基线 3 线程 × (4 F16 + 2 Q8) × 4 = 72，pack9 3 × 4 × 4 = 48。
    std::fprintf(stderr, "dit9: 72 baseline + 48 pack9 cases bitwise equal, ggml fallback shapes checked\n");
}
