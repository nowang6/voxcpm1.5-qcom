// 蒸馏 DiT 开环诊断。逐帧复位 mu、cond、x0，不运行 LM 或合成音频。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <vector>

#include "io_utils.h"
#include "tts/tts_cli.h"
#include "voxcpm/backend.h"
#include "voxcpm/unified-cfm.h"
#include "voxcpm/weight-store.h"

using namespace voxcpm;

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) vio::die("用法: voxcpm-dit-replay <单分支 GGUF> <dit.npz> [输出.f32]");
    if (std::getenv("VOXCPM_DIT_TRUNC_STEPS")) vio::die("开环对拍请取消 VOXCPM_DIT_TRUNC_STEPS");
    apply_tts_qc_defaults(argv[1]);
    VoxCPMBackend backend(3);
    auto store = std::make_shared<VoxCPMWeightStore>();
    LocDiTModel dit;
    if (!store->load_from_file(argv[1], backend) || !dit.load_from_store(store)) vio::die("DiT 加载失败");
    const auto& cfg = dit.config();
    if (!cfg.use_distill || cfg.temperature != 1 || cfg.n_timesteps != 10 || cfg.in_channels != 64 ||
        cfg.out_channels != 64 || cfg.n_layer != 8 || cfg.hidden_size != 1024)
        vio::die("需要 10 步 VoxCPM1.5 蒸馏模型（8 层，patch 4）");
    const int patch = cfg.patch_size;
    const int elements = cfg.in_channels * patch;
    auto read = [&](const char* name, std::vector<int64_t> shape) {
        auto a = vio::read_npz_array(argv[2], name);
        if (shape.front() == -1) shape.front() = a.dim(0);
        if (a.shape != shape || a.dim(0) <= 0 || a.fortran_order || a.empty() ||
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

    const auto mus = read("mu", {-1, 1024});
    const auto frames = mus.dim(0);
    const auto conds = read("cond", {frames, 64, patch});
    const auto noise = read("x0", {frames, 64, patch});
    const auto refs = read("latent_ref", {frames, 64, patch});
    if (!dit.ensure_derived_weights(backend)) vio::die("DiT 派生失败");
    CFMRunConfig run;
    run.use_distill = true;
    run.use_cfg_zero_star = false;
    run.cfg_value = cfg.cfg_value;
    run.sway_sampling_coef = cfg.sway_sampling_coef;
    run.n_timesteps = cfg.n_timesteps;
    UnifiedCFM cfm(dit, run);
    // 调试：VOXCPM_DIT_STEP_DUMP=<path> 把每个 Euler 步更新后的 x 逐帧写出 [N, steps, C·T]（C 连续），
    // 供与 PyTorch 逐步轨迹比较，定位 ggml 执行路径的首个偏离步。
    const char* step_dump_path = std::getenv("VOXCPM_DIT_STEP_DUMP");
    if (step_dump_path) cfm.set_trace_steps(true);
    VoxCPMContext ctx(ContextType::Graph, 4096, 65536);
    auto* x0 = ctx.new_tensor_3d(GGML_TYPE_F32, 64, patch, 1);
    auto* mu = ctx.new_tensor_2d(GGML_TYPE_F32, 1024, 1);
    auto* cond = ctx.new_tensor_3d(GGML_TYPE_F32, 64, patch, 1);
    for (auto* input : {x0, mu, cond}) ggml_set_input(input);
    auto* out = cfm.forward(ctx, x0, mu, cond);
    ggml_set_output(out);
    std::ofstream step_dump;
    if (step_dump_path) {
        for (auto* s : cfm.step_states()) ggml_set_output(s);
        step_dump.open(step_dump_path, std::ios::binary);
        if (!step_dump) vio::die("无法创建逐步输出");
        std::fprintf(stderr, "step_dump=%s steps=%zu\n", step_dump_path, cfm.step_states().size());
    }
    auto* graph = ctx.new_graph();
    ctx.build_forward(graph, out);
    backend.reserve_compute_memory(graph, "dit-replay");
    backend.alloc_graph(graph, "dit-replay");

    std::vector<float> got(elements), ref(elements), z(elements), prefix(elements), scores, step_buf(elements);
    double sum = 0;
    // 可选逐帧原始输出 [N, patch, C]，供同设备不同内核直接比较。
    std::ofstream dump;
    if (argc == 4) {
        dump.open(argv[3], std::ios::binary);
        if (!dump) vio::die("无法创建开环输出");
    }
    std::puts("frame,latent_cos,max_abs");
    for (int64_t i = 0; i < frames; ++i) {
        // NPZ [N,C,T] 行主序转 ggml 的 C 连续布局。
        for (int j = 0; j < elements; ++j) {
            const auto k = i * elements + (j % 64) * patch + j / 64;
            z[j] = noise.data[k];
            prefix[j] = conds.data[k];
            ref[j] = refs.data[k];
        }
        backend.tensor_set(x0, z.data(), 0, z.size() * sizeof(float));
        backend.tensor_set(mu, mus.data.data() + i * 1024, 0, 1024 * sizeof(float));
        backend.tensor_set(cond, prefix.data(), 0, prefix.size() * sizeof(float));
        if (backend.compute(graph) != GGML_STATUS_SUCCESS) vio::die("DiT 计算失败");
        backend.tensor_get(out, got.data(), 0, got.size() * sizeof(float));
        if (step_dump.is_open()) {
            for (auto* s : cfm.step_states()) {
                backend.tensor_get(s, step_buf.data(), 0, step_buf.size() * sizeof(float));
                step_dump.write(reinterpret_cast<const char*>(step_buf.data()), step_buf.size() * sizeof(float));
            }
        }
        float cos = vio::cosine(got, ref);
        if (!std::isfinite(cos)) vio::die("DiT 输出非有限");
        float diff = 0;
        for (size_t j = 0; j < got.size(); ++j) diff = std::max(diff, std::abs(got[j] - ref[j]));
        std::printf("%lld,%.9f,%.9g\n", static_cast<long long>(i), cos, diff);
        if (argc == 4) dump.write(reinterpret_cast<const char*>(got.data()), elements * sizeof(float));
        scores.push_back(cos);
        sum += cos;
    }
    if (argc == 4) {
        dump.close();
        if (!dump) vio::die("写入开环输出失败");
    }
    if (step_dump.is_open()) {
        step_dump.close();
        if (!step_dump) vio::die("写入逐步输出失败");
    }
    auto worst = std::min_element(scores.begin(), scores.end());
    std::fprintf(stderr, "frames=%lld frame0=%.9f mean=%.9f min=%.9f worst_frame=%td\n", static_cast<long long>(frames),
                 scores.front(), sum / frames, *worst, worst - scores.begin());
}
