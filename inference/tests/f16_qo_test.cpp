#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "voxcpm/backend.h"
#include "voxcpm/context.h"

static void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

int main() {
    int checks = 0;
    for (int threads : {1, 3}) {
        voxcpm::VoxCPMBackend backend(threads);
        for (const char* name :
             {"dit.decoder.layers.2.self_attn.q_proj.weight", "dit.decoder.layers.2.self_attn.o_proj.weight",
              "dit.decoder.layers.3.self_attn.q_proj.weight", "dit.decoder.layers.3.self_attn.o_proj.weight",
              "dit.decoder.layers.0.self_attn.q_proj.weight", "dit.decoder.layers.2.self_attn.k_proj.weight"})
            for (int rows : {1, 3, 17})
                for (int cols : {1, 2, 5})
                    for (int batch : {1, 2})
                        for (int layout = 0; layout < 5; ++layout) {
                            // Contiguous F32/F16, strided F32/F16, and strided weights.
                            const int k = 80, wk = k + (layout == 4 ? 16 : 0);
                            const int xk = k + (layout == 2 || layout == 3 ? 16 : 0);
                            const bool half = layout == 1 || layout == 3;
                            voxcpm::VoxCPMContext ctx(voxcpm::ContextType::Graph, 32, 32);
                            auto raw = ctx.raw_context();
                            auto weights = ctx.new_tensor_2d(GGML_TYPE_F16, wk, rows);
                            auto input = ctx.new_tensor_3d(half ? GGML_TYPE_F16 : GGML_TYPE_F32, xk, cols, batch);
                            ggml_set_input(weights);
                            ggml_set_input(input);
                            auto refw = ggml_view_2d(raw, weights, k, rows, weights->nb[1], 0);
                            auto optw = ggml_view_2d(raw, weights, k, rows, weights->nb[1], 0);
                            ggml_set_name(refw, (std::string("ref.") + name).c_str());
                            ggml_set_name(optw, name);
                            auto x = ggml_view_3d(raw, input, k, cols, batch, input->nb[1], input->nb[2], 0);
                            auto ref = ggml_mul_mat(raw, refw, x);
                            auto opt = ggml_mul_mat(raw, optw, x);
                            ggml_set_output(ref);
                            ggml_set_output(opt);
                            auto graph = ctx.new_graph();
                            ctx.build_forward(graph, ref);
                            ctx.build_forward(graph, opt);
                            backend.reserve_compute_memory(graph, "f16-qo-test");
                            backend.alloc_graph(graph, "f16-qo-test");
                            std::vector<ggml_fp16_t> w(wk * rows), h(xk * cols * batch);
                            std::vector<float> f(h.size()), a(rows * cols * batch), b(a.size());
                            unsigned state = 42;
                            auto random = [&]() {
                                state = state * 1664525u + 1013904223u;
                                return (int(state >> 8) - 8388608) / 8388608.f;
                            };
                            for (auto& value : w) value = ggml_fp32_to_fp16(random());
                            backend.tensor_set(weights, w.data(), 0, w.size() * sizeof(w[0]));
                            for (int repeat = 0; repeat < 3; ++repeat) {
                                for (size_t i = 0; i < f.size(); ++i) {
                                    f[i] = repeat == 1 ? 0.f : random() * (repeat == 2 ? .003f : 1.f);
                                    h[i] = ggml_fp32_to_fp16(f[i]);
                                }
                                backend.tensor_set(input,
                                                   half ? static_cast<void*>(h.data()) : static_cast<void*>(f.data()),
                                                   0, ggml_nbytes(input));
                                require(backend.compute(graph) == GGML_STATUS_SUCCESS, "compute");
                                backend.tensor_get(ref, a.data(), 0, a.size() * sizeof(float));
                                backend.tensor_get(opt, b.data(), 0, b.size() * sizeof(float));
                                for (float value : a) require(std::isfinite(value), "finite reference");
                                require(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0, "bit equality");
                                ++checks;
                            }
                        }
    }
    std::printf("PASS f16-qo: %d bit-equal checks\n", checks);
}
