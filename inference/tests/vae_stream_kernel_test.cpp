#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

#include "../src/vae-stream-dw.h"
#include "voxcpm/backend.h"
#include "voxcpm/weight-store.h"
using namespace voxcpm;
using Floats = std::vector<float>;
static void same(const Floats& a, const Floats& b, int site) {
    if (a.size() != b.size()) std::abort();
    for (size_t i = 0; i < a.size(); ++i)
        if (!std::isfinite(a[i]) || std::memcmp(&a[i], &b[i], 4)) {
            std::fprintf(stderr, "site=%d offset=%zu ref=%a actual=%a\n", site, i, a[i], b[i]);
            std::exit(1);
        }
}
static Floats get(VoxCPMBackend& backend, ggml_tensor* t) {
    Floats v(ggml_nelements(t));
    backend.tensor_get(t, v.data(), 0, v.size() * 4);
    return v;
}
static void primitive(int d, int n) {
    VoxCPMBackend backend(3);
    VoxCPMContext graph(ContextType::Graph, 128, 128);
    auto* ctx = graph.raw_context();
    auto* x = graph.new_tensor_2d(GGML_TYPE_F32, 68, n);
    auto* s = graph.new_tensor_2d(GGML_TYPE_F32, 68, 6 * d);
    auto* w = graph.new_tensor_2d(GGML_TYPE_F32, 68, 7);
    auto* bias = graph.new_tensor_1d(GGML_TYPE_F32, 68);
    for (auto* t : {x, s, w, bias}) ggml_set_input(t);
    AudioVAEDepthwiseConvOpData op{1, d, 3 * d};
    AudioVAEStreamWiring a, b;
    a.state_in = {s};
    b.state_in = {s};
    auto* ref = stream_dw(ctx, x, w, bias, &op, &a, 0, false);
    auto* fast = stream_dw(ctx, x, w, bias, &op, &b, 0, true);
    auto* g = graph.new_graph();
    for (auto* t : {ref, fast, a.state_out[0], b.state_out[0]}) {
        ggml_set_output(t);
        graph.build_forward(g, t);
    }
    backend.reserve_compute_memory(g, "dw");
    backend.alloc_graph(g, "dw");
    std::mt19937 rng(42);
    for (auto* t : {x, s, w, bias}) {
        Floats v(ggml_nelements(t));
        for (auto& f : v) f = (int(rng() >> 8) - 8388608) / 8388608.f;
        backend.tensor_set(t, v.data(), 0, v.size() * 4);
    }
    if (backend.compute(g) != GGML_STATUS_SUCCESS) std::abort();
    same(get(backend, ref), get(backend, fast), -1);
    same(get(backend, a.state_out[0]), get(backend, b.state_out[0]), d);
}
struct Result {
    Floats pcm;
    std::vector<AudioVAEStreamBank> states;
};
static Result decode(const std::shared_ptr<VoxCPMWeightStore>& store, int batch, const Floats& latent, bool fast,
                     const char* lane) {
    setenv("VOXCPM_VAE_Q8_LANE", fast ? lane : "off", 1);
    setenv("VOXCPM_VAE_FUSE", fast ? "on" : "off", 1);
    setenv("VOXCPM_VAE_STREAM_DW", fast ? "on" : "off", 1);
    setenv("VOXCPM_VAE_REPACK", fast ? "all" : "off", 1);
    VoxCPMBackend backend(3);
    AudioVAE vae;
    if (!vae.load_from_store(store) || !vae.ensure_derived_weights(backend)) std::abort();
    AudioVAEStreamBank bank;
    vae.resize_stream_bank(bank);
    bank.reset();
    if (bank.sites.size() != 21) std::abort();
    Result result;
    // 两个提示 patch 预热，随后 7 个 patch，尾块补零。
    for (int phase : {0, 1}) {
        const int n = phase ? 4 * batch : 8;
        VoxCPMContext graph(ContextType::Graph, 4096, 4096);
        auto* z = graph.new_tensor_2d(GGML_TYPE_F32, 6 + n, 64);
        ggml_set_input(z);
        auto* out = vae.decode_stream(graph, z, n);
        auto* g = graph.new_graph();
        graph.build_forward(g, out);
        for (auto* t : vae.stream_state_out()) graph.build_forward(g, t);
        backend.reserve_compute_memory(g, "vae");
        backend.alloc_graph(g, "vae");
        for (int start = phase ? 8 : 0; start < (phase ? 36 : 8); start += n) {
            Floats input(64 * (6 + n));
            for (int c = 0; c < 64; ++c)
                for (int t = 0; t < n + 6; ++t) {
                    int i = start + t - 6;
                    if (i >= 0 && i < 36) input[c * (6 + n) + t] = latent[i * 64 + c];
                }
            backend.tensor_set(z, input.data(), 0, input.size() * 4);
            vae.prepare_decode_inputs(backend);
            vae.prepare_stream_inputs(backend, bank);
            if (backend.compute(g) != GGML_STATUS_SUCCESS) std::abort();
            vae.collect_stream_state(backend, bank);
            result.states.push_back(bank);
            auto y = get(backend, out);
            if (y.size() != static_cast<size_t>(1764 * n)) std::abort();
            if (phase) result.pcm.insert(result.pcm.end(), y.begin(), y.begin() + 1764 * std::min(n, 36 - start));
        }
    }
    return result;
}
int main(int argc, char** argv) {
    for (int d : {1, 3, 9})
        for (int n : {1, 6 * d - 1, 6 * d, 6 * d + 1, 84, 588, 3528, 10584, 21168}) primitive(d, n);
    if (argc == 2) {
        VoxCPMBackend backend(3);
        auto store = std::make_shared<VoxCPMWeightStore>();
        if (!store->load_from_file(argv[1], backend)) return 1;
        Floats z(36 * 64);
        std::mt19937 rng(42);
        for (auto& f : z) f = (int(rng() >> 8) - 8388608) / 8388608.f;
        Result one;
        const char* value = std::getenv("VOXCPM_VAE_Q8_LANE");
        const std::string lane = value ? value : "off";
        for (int batch : {1, 2, 3, 5}) {
            auto ref = decode(store, batch, z, false, lane.c_str()), fast = decode(store, batch, z, true, lane.c_str());
            if (batch == 1) one = ref;
            same(ref.pcm, fast.pcm, -1);
            same(one.pcm, fast.pcm, -2);
            if (ref.pcm.size() != 7 * 7056 || ref.states.size() != static_cast<size_t>(1 + (7 + batch - 1) / batch) ||
                fast.states.size() != ref.states.size()) {
                std::fprintf(stderr, "batch=%d pcm=%zu states=%zu fast_states=%zu\n", batch, ref.pcm.size(),
                             ref.states.size(), fast.states.size());
                return 1;
            }
            for (size_t i = 0; i < ref.states.size(); ++i)
                for (int j = 0; j < 21; ++j) {
                    same(ref.states[i].sites[j], fast.states[i].sites[j], j);
                    if (i * batch < one.states.size()) same(one.states[i * batch].sites[j], fast.states[i].sites[j], j);
                }
            std::fprintf(stderr, "batch=%d states=21 pcm=%zu PASS\n", batch, ref.pcm.size());
        }
    }
    std::puts("vae stream PASS");
}
