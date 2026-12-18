// 蒸馏 DiT 开环诊断。逐帧复位 mu、cond、x0，不运行 LM 或合成音频。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include "io_utils.h"
#include "tts/tts_cli.h"
#include "voxcpm/backend.h"
#include "voxcpm/unified-cfm.h"
#include "voxcpm/weight-store.h"

using namespace voxcpm;

int main(int argc, char** argv) {
    if (argc != 3) vio::die("用法: voxcpm-dit-replay <蒸馏 GGUF> <dit_distill.npz>");
    if (std::getenv("VOXCPM_DIT_TRUNC_STEPS")) vio::die("开环对拍请取消 VOXCPM_DIT_TRUNC_STEPS");
    apply_tts_qc_defaults();
    VoxCPMBackend backend(3);
    auto store = std::make_shared<VoxCPMWeightStore>();
    LocDiTModel dit;
    if (!store->load_from_file(argv[1], backend) || !dit.load_from_store(store)) vio::die("DiT 加载失败");
    const auto& cfg = dit.config();
    if (!cfg.use_distill || cfg.temperature != 1 || cfg.n_timesteps != 10 || cfg.in_channels != 64 ||
        cfg.out_channels != 64 || cfg.patch_size != 2 || cfg.hidden_size != 1024)
        vio::die("需要 10 步 VoxCPM-0.5B 蒸馏模型");
    auto read = [&](const char* name, const std::vector<int64_t>& shape) {
        auto a = vio::read_npz_array(argv[2], name);
        if (a.shape != shape || a.fortran_order || a.empty() ||
            !std::all_of(a.data.begin(), a.data.end(), [](float v) { return std::isfinite(v); }))
            vio::die(std::string("参考字段错误: ") + name);
        return a;
    };
    if (read("cfg_value", {1}).data[0] != cfg.cfg_value ||
        read("sway_sampling_coef", {1}).data[0] != cfg.sway_sampling_coef || read("distill_use_dt", {1}).data[0] != 0)
        vio::die("求解配置与参考数据不符");
    const auto grid = UnifiedCFM::compute_t_span(cfg.n_timesteps, cfg.sway_sampling_coef);
    const auto times = read("t_span", {cfg.n_timesteps + 1});
    for (size_t i = 0; i < grid.size(); ++i)
        if (std::abs(grid[i] - times.data[i]) > 1e-6f) vio::die("时间网格与参考数据不符");

    constexpr int frames = 183;
    const auto mus = read("mu", {frames, 1024});
    const auto conds = read("cond", {frames, 64, 2});
    const auto noise = read("x0", {frames, 64, 2});
    const auto refs = read("latent_ref", {frames, 64, 2});
    if (!dit.ensure_derived_weights(backend)) vio::die("DiT 派生失败");
    CFMRunConfig run;
    run.use_distill = true;
    run.use_cfg_zero_star = false;
    run.cfg_value = cfg.cfg_value;
    run.sway_sampling_coef = cfg.sway_sampling_coef;
    run.n_timesteps = cfg.n_timesteps;
    UnifiedCFM cfm(dit, run);
    VoxCPMContext ctx(ContextType::Graph, 4096, 65536);
    auto* x0 = ctx.new_tensor_3d(GGML_TYPE_F32, 64, 2, 1);
    auto* mu = ctx.new_tensor_2d(GGML_TYPE_F32, 1024, 1);
    auto* cond = ctx.new_tensor_3d(GGML_TYPE_F32, 64, 2, 1);
    for (auto* input : {x0, mu, cond}) ggml_set_input(input);
    auto* out = cfm.forward(ctx, x0, mu, cond);
    ggml_set_output(out);
    auto* graph = ctx.new_graph();
    ctx.build_forward(graph, out);
    backend.reserve_compute_memory(graph, "dit-replay");
    backend.alloc_graph(graph, "dit-replay");

    std::vector<float> got(128), ref(128), z(128), prefix(128), scores;
    double sum = 0;
    std::puts("frame,latent_cos,max_abs");
    for (int i = 0; i < frames; ++i) {
        // NPZ [N,C,T] 行主序转 ggml 的 C 连续布局。
        for (int j = 0; j < 128; ++j) {
            const int k = i * 128 + (j % 64) * 2 + j / 64;
            z[j] = noise.data[k];
            prefix[j] = conds.data[k];
            ref[j] = refs.data[k];
        }
        backend.tensor_set(x0, z.data(), 0, z.size() * sizeof(float));
        backend.tensor_set(mu, mus.data.data() + i * 1024, 0, 1024 * sizeof(float));
        backend.tensor_set(cond, prefix.data(), 0, prefix.size() * sizeof(float));
        if (backend.compute(graph) != GGML_STATUS_SUCCESS) vio::die("DiT 计算失败");
        backend.tensor_get(out, got.data(), 0, got.size() * sizeof(float));
        float cos = vio::cosine(got, ref);
        if (!std::isfinite(cos)) vio::die("DiT 输出非有限");
        float diff = 0;
        for (size_t j = 0; j < got.size(); ++j) diff = std::max(diff, std::abs(got[j] - ref[j]));
        std::printf("%d,%.9f,%.9g\n", i, cos, diff);
        scores.push_back(cos);
        sum += cos;
    }
    auto worst = std::min_element(scores.begin(), scores.end());
    std::fprintf(stderr, "frames=%d frame0=%.9f mean=%.9f min=%.9f worst_frame=%td\n", frames, scores.front(),
                 sum / frames, *worst, worst - scores.begin());
}
