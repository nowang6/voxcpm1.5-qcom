#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <tuple>

#include "../src/prefill-matmul.h"
#include "../src/vae-repack.h"
#include "ggml-cpu.h"
#include "voxcpm/backend.h"
#include "voxcpm/context.h"
#include "voxcpm/seq-qc.h"
using namespace voxcpm;
bool check(int k, int m, int n, ggml_type type, int threads, bool prefill = false, bool lane = false) {
    if (lane && !p0_i8mm()) return false;
    VoxCPMBackend backend(threads);
    VoxCPMContext weights(ContextType::Graph, 64, 64), packed(ContextType::Graph, 64, 64),
        graph(ContextType::Graph, 128, 128);
    auto* ctx = graph.raw_context();
    auto* x = graph.new_tensor_2d(GGML_TYPE_F32, k, n);
    ggml_set_input(x);
    auto* w = weights.new_tensor_2d(type, k, m);
    auto* buf = ggml_backend_alloc_ctx_tensors_from_buft(weights.raw_context(), backend.buffer_type());
    std::mt19937 rng(42);
    auto sample = [&]() { return (int(rng() >> 8) - 8388608) / 8388608.f; };
    std::vector<float> values(k * m);
    for (auto& v : values) v = sample();
    std::vector<uint8_t> bytes(ggml_nbytes(w));
    ggml_quantize_chunk(type, values.data(), bytes.data(), 0, m, k, nullptr);
    backend.tensor_set(w, bytes.data(), 0, bytes.size());
    auto* ref = ggml_mul_mat(ctx, w, x);
    auto* fast = w;
    ggml_backend_buffer_t rb = nullptr;
    if (type == GGML_TYPE_F16) {
        PrefillMatmul p;
        p.enabled = true;
        auto* padded = graph.new_tensor_2d(GGML_TYPE_F32, k + 16, n);
        if (n > 1 && p.project(ctx, w, ggml_view_2d(ctx, padded, k, n, padded->nb[1], 0))->op != GGML_OP_MUL_MAT)
            return false;
        fast = p.project(ctx, w, x);
        if (fast->op == GGML_OP_CUSTOM && p.project(ctx, w, x)->src[1] != fast->src[1]) return false;
    } else {
        const bool safe = seq_all_paired(m, n, threads);
        if (p0_i8mm() && (prefill ? safe : type == GGML_TYPE_Q8_0 || (safe && m * n >= 4096))) {
            fast = lane ? packed.new_tensor_2d(GGML_TYPE_I8, k / 32 * 136, m / 4) : packed.new_tensor_2d(type, k, m);
            rb = ggml_backend_alloc_ctx_tensors_from_buft(
                packed.raw_context(), lane ? backend.buffer_type() : backend.cpu_repack_buffer_type());
            if (!rb || (!lane && !fast->extra)) return false;
            ggml_backend_buffer_set_usage(rb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            if (lane) {
                std::vector<uint8_t> interleaved(bytes.size());
                vae_pack_lane(interleaved.data(), bytes.data(), k, m);
                backend.tensor_set(fast, interleaved.data(), 0, interleaved.size());
            } else
                backend.tensor_set(fast, bytes.data(), 0, bytes.size());
        }
        fast = type == GGML_TYPE_Q8_0 && !prefill ? vae_q8_matmul(ctx, fast, x, threads) : ggml_mul_mat(ctx, fast, x);
    }
    const bool sdot = type == GGML_TYPE_Q8_0 && fast->op == GGML_OP_CUSTOM;
    if (lane && (!sdot || std::strcmp(fast->name, "vae_q8_lane"))) return false;
    if (sdot) ggml_set_output(fast->src[0]);
    ggml_set_output(ref);
    ggml_set_output(fast);
    auto* g = graph.new_graph();
    graph.build_forward(g, ref);
    graph.build_forward(g, fast);
    backend.reserve_compute_memory(g, "p0");
    std::vector<float> input(k * n), a(m * n), b(m * n);
    for (int i = 0; i < k * n; ++i) input[i] = i < 32 ? 0 : i < 64 ? (i == 32 ? 127.f : i % 31 - 15.5f) : sample();
    input.back() = 200;
    backend.alloc_graph(g, "p0");
    backend.tensor_set(x, input.data(), 0, ggml_nbytes(x));
    if (backend.compute(g) != GGML_STATUS_SUCCESS) return false;
    if (sdot) {
        // 核对动态激活的 F16 尺度与量化字节，同时检查重排前后第一、末行的整数点积。
        const int blocks = k / 32;
        std::vector<uint8_t> actual(n * blocks * 34), expected(actual.size());
        backend.tensor_get(fast->src[0], actual.data(), 0, actual.size());
        auto quant = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        for (int c = 0; c < n; ++c) quant(input.data() + c * k, expected.data() + c * blocks * 34, k);
        if (expected != actual) return false;
        const auto* packed_data = static_cast<const int8_t*>(ggml_get_first_tensor(packed.raw_context())->data);
        for (int row : {0, m - 1})
            for (int block = 0; block < blocks; ++block) {
                auto* orig = reinterpret_cast<const int8_t*>(bytes.data()) + (row * blocks + block) * 34;
                auto* group = packed_data + (row / 4 * blocks + block) * 136;
                if (std::memcmp(group + row % 4 * 2, orig, 2)) return false;
                for (int c : {0, n - 1}) {
                    auto* q = reinterpret_cast<const int8_t*>(actual.data()) + (c * blocks + block) * 34 + 2;
                    int ref_dot = 0, packed_dot = 0;
                    for (int j = 0; j < 32; ++j) {
                        ref_dot += q[j] * orig[2 + j];
                        const int width = lane ? 4 : 8;
                        const int offset = 8 + 4 * width * (j / width) + width * (row % 4) + j % width;
                        if (group[offset] != orig[2 + j]) return false;
                        packed_dot += q[j] * group[offset];
                    }
                    if (ref_dot != packed_dot) return false;
                }
            }
    }
    backend.tensor_get(ref, a.data(), 0, ggml_nbytes(ref));
    backend.tensor_get(fast, b.data(), 0, ggml_nbytes(fast));
    for (int i = 0; i < m * n; ++i)
        if (!std::isfinite(a[i]) || std::memcmp(&a[i], &b[i], 4)) {
            std::fprintf(stderr, "%s %dx%dx%d threads=%d col=%d row=%d ref=%a actual=%a\n", ggml_type_name(type), k, m,
                         n, threads, i / m, i % m, a[i], b[i]);
            return false;
        }
    if (rb) ggml_backend_buffer_free(rb);
    ggml_backend_buffer_free(buf);
    return true;
}
int main(int argc, char**) {
    bool full = argc > 1;
    if (vae_q8_valid_width(96) || !vae_q8_valid_width(128)) return 6;
    // M=128, nth=3：N=16 时 8 块重分为 43/43/42，N=20 时 16 块不重分。
    for (int n : {16, 20}) {
        if (seq_all_paired(128, n, 3) != (n == 20)) return 7;
        if (!check(1024, 128, n, GGML_TYPE_Q8_0, 3)) return 8;
    }
    for (int n : {10, 14, 16, 110}) {
        for (int threads : {2, 3}) {
            if (seq_all_paired(128, n, threads) != (threads == 2 || n == 110)) return 3;
            if (!check(1024, 128, n, GGML_TYPE_Q8_0, threads, true)) return 4;
        }
        if (!check(1024, 128, n, GGML_TYPE_Q8_0, 3)) return 5;
    }
#ifdef TEST_VAE
    // 无 I8MM 的主机也验证整块重排，覆盖两个四行组和相邻的两个 Q8_0 块。
    uint8_t src[8 * 2 * 34], dst[sizeof(src)] = {};
    for (size_t i = 0; i < sizeof(src); ++i) src[i] = static_cast<uint8_t>(i * 37);
    vae_pack_lane(dst, src, 64, 8);
    for (int row = 0; row < 8; ++row)
        for (int b = 0; b < 2; ++b) {
            const auto* block = src + (row * 2 + b) * 34;
            const auto* group = dst + (row / 4 * 2 + b) * 136;
            if (std::memcmp(block, group + row % 4 * 2, 2)) return 10;
            for (int t = 0; t < 8; ++t)
                if (std::memcmp(block + 2 + t * 4, group + 8 + (t * 4 + row % 4) * 4, 4)) return 11;
        }
    if (!p0_i8mm()) std::puts("SKIP lane SDOT (requires I8MM), layout verified");
    if (p0_i8mm())
        for (int threads : {1, 2, 3})
            for (int n : {13, 16, 20})
                if (!check(128, 128, n, GGML_TYPE_Q8_0, threads, false, true)) return 9;
    for (auto [k, m, n] :
         {std::tuple{2048, 14336, 13}, {1024, 7168, 85}, {512, 3072, 589}, {256, 768, 3529}, {128, 256, 10585}}) {
        for (bool lane : {false, true})
            if (!lane || p0_i8mm())
                for (int t : {n, n - 1, 1, 4, 5, 9, 102})
                    if (!check(k, full ? m : 64, full ? t : std::min(t, 17), GGML_TYPE_Q8_0, 3, false, lane)) return 1;
    }
    for (auto [k, m, n] : {std::tuple{64, 2048, 12},
                           {1024, 1024, 84},
                           {512, 512, 588},
                           {256, 256, 3528},
                           {128, 128, 10584},
                           {64, 64, 21168}})
        for (int t : {1, 4, 8, 12, 13, 20, n, 2 * n / 3})
            if (!check(k, full ? m : 64, full ? t : std::min(t, 64), GGML_TYPE_Q4_0, 3)) return 2;
#else
    for (auto [k, m] : {std::pair{1024, 4096}, {4096, 1024}, {1024, 1024}, {1024, 128}})
        for (int threads = 1; threads <= 3; ++threads)
            for (int n : {1, 2, 4, 5, 9, 22, 58, 110, 141, 290}) {
                if (!full && (threads != 3 || n > 9)) continue;
                if (!check(k, m, n, GGML_TYPE_F16, threads)) return 1;
            }
#endif
    std::puts("P0 matmul PASS");
}
