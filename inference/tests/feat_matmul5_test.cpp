#if defined(__aarch64__) && defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "../src/dit-matmul-split.h"
#include "../src/feat-matmul.h"
#include "voxcpm/backend.h"
#include "voxcpm/context.h"

using namespace voxcpm;
namespace {
bool check(int k, int m, int threads) {
    VoxCPMBackend backend(threads);
    VoxCPMContext weights(ContextType::Graph, 64, 64), graph(ContextType::Graph, 128, 128);
    auto* ctx = graph.raw_context();
    auto* x = graph.new_tensor_2d(GGML_TYPE_F32, k, 5);
    ggml_set_input(x);
    const auto type = GGML_TYPE_Q8_0;
    auto* w = weights.new_tensor_2d(type, k, m);
    auto* buft = ggml_backend_cpu_buffer_type();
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
    dit_row_split_register(k, m);
    FeatMatmul mat{false};
    if (mat.project(ctx, w, x)->op != GGML_OP_MUL_MAT) return false;
    mat.enabled = true;
    auto* padded = graph.new_tensor_2d(GGML_TYPE_F32, k + 16, 5);
    auto* view = ggml_view_2d(ctx, padded, k, 5, padded->nb[1], 0);
    for (auto* other : {view, graph.new_tensor_2d(GGML_TYPE_F32, k, 4), graph.new_tensor_3d(GGML_TYPE_F32, k, 5, 2)})
        if (mat.project(ctx, w, other)->op != GGML_OP_MUL_MAT) return false;
    auto* ref = ggml_mul_mat(ctx, w, x);
    auto* fast = mat.project(ctx, w, x);
    bool supported = false;
#if defined(__aarch64__) && defined(__linux__)
    supported = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#endif
    if (fast->op != (supported ? GGML_OP_CUSTOM : GGML_OP_MUL_MAT)) return false;
    if (supported && (mat.project(ctx, w, x)->src[1] != fast->src[1] || mat.hits != 2 || mat.packs != 1)) return false;
    ggml_set_output(ref);
    ggml_set_output(fast);
    auto* g = graph.new_graph();
    graph.build_forward(g, ref);
    graph.build_forward(g, fast);
    backend.reserve_compute_memory(g, "feat5");
    std::vector<float> input(k * 5), a(m * 5), b(m * 5);
    for (int test = 0; test < 4; test++) {
        if (test == 2 && threads == 3) {
            int64_t bounds[] = {0, m / 4, m / 2, m};
            if (!dit_row_split_force_for_test(k, m, threads, bounds)) return false;
        }
        for (auto& v : input) v = test == 0 ? 0.f : sample();
        if (test == 2) input[4 * k + 31] = 200.f;
        if (test == 3)
            for (int i = 0; i < 5 * k; i++) input[i] = i % 32 == 0 ? 127.f : float(i % 31) - 15.5f;
        backend.alloc_graph(g, "feat5");
        backend.tensor_set(x, input.data(), 0, ggml_nbytes(x));
        if (backend.compute(g) != GGML_STATUS_SUCCESS) return false;
        backend.tensor_get(ref, a.data(), 0, ggml_nbytes(ref));
        backend.tensor_get(fast, b.data(), 0, ggml_nbytes(fast));
        for (int i = 0; i < m * 5; ++i)
            if (!std::isfinite(a[i]) || std::memcmp(&a[i], &b[i], sizeof(float))) {
                std::fprintf(stderr, "case=%d col=%d row=%d ref=%a actual=%a\n", test, i / m, i % m, a[i], b[i]);
                return false;
            }
    }
    return true;
}
}  // namespace
int main() {
    for (int threads : {1, 2, 3})
        for (auto [k, m] : {std::pair{1024, 128}, {1024, 1024}, {1024, 4096}, {4096, 1024}})
            if (!check(k, m, threads)) {
                std::fprintf(stderr, "FAIL k=%d m=%d threads=%d\n", k, m, threads);
                return 1;
            }
    std::fprintf(stderr, "feat5: 48 cases bitwise equal\n");
}
