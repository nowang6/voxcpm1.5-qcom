/**
 * @file cfm_test.cpp
 * @brief UnifiedCFM：时间表 compute_t_span、Euler 更新、CFG 合并与蒸馏配置（src/unified-cfm.cpp）
 *
 * 估计器为临时小 DiT GGUF（九列输入：1 + 4 cond + 4 x），权重预设成可手算结构：
 *  - 恒定速度场（仅 out_proj.bias）→ Euler 解析解 x_n = x_0 − Σ dt_k·c = x_0 − c·(t_0 − t_n)，
 *    零速度时输出逐位不变，temperature 先缩放 x_0；
 *  - 时间条件直通预设 → 预烘焙时间表逐列可手算：dt 嵌入输入为零、w 嵌入输入 = cfg_value = 2.0，
 *    与 Euler 实际步长 dt_k 区分；
 *  - 均匀注意力预设 → mu 混入 x 位置，v_cond ≠ v_uncond，CFG-Zero* 缩放系数逐 batch 手算；
 *    mu 为零时负向量精确为零，输出有限。
 * 容差（预先声明）：恒定速度场的 Euler 累减为 F32 逐步计算，与双精度解析解差 ~1e-7，取 1e-5；
 * 时间表各列为同一 libm（sinf/expf）与单位投影，取 1e-6；CFG 合并参考由同一估计器测得
 * v_cond/v_uncond 后手算，取 1e-5。烘焙表与逐帧现算须逐位一致。
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "dit_fixture.h"
#include "fixtures.h"
#include "test_utils.h"
#include "voxcpm/backend.h"
#include "voxcpm/unified-cfm.h"
#include "voxcpm/weight-store.h"

namespace {

using voxcpm::CFMRunConfig;
using voxcpm::LocDiTModel;
using voxcpm::UnifiedCFM;
using voxcpm::VoxCPMContext;

constexpr int kH = 128, kC = 64, kP = 4;
constexpr float kEulerTol = 1e-5f;
constexpr float kTableTol = 1e-6f;
constexpr float kCfgTol = 1e-5f;

std::vector<float> lcg(size_t n, float scale, unsigned seed) {
    std::vector<float> out(n);
    uint32_t state = seed * 2654435761u + 11u;
    for (auto& v : out) {
        state = state * 1664525u + 1013904223u;
        v = scale * (int(state >> 8) - 8388608) / 8388608.0f;
    }
    return out;
}

float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

// 生产 forward 的 t/dt 累减序列（float），返回每步 (t_k, dt_k)
std::vector<std::pair<float, float>> schedule(int n_steps, float sway) {
    const std::vector<float> t_span = UnifiedCFM::compute_t_span(n_steps, sway);
    std::vector<std::pair<float, float>> out;
    float t = t_span[0];
    float dt = t_span[0] - t_span[1];
    for (int step = 1; step <= n_steps; ++step) {
        out.emplace_back(t, dt);
        t -= dt;
        if (step < n_steps) dt = t - t_span[static_cast<size_t>(step + 1)];
    }
    return out;
}

// 估计器 + 共享 backend；权重来自临时 GGUF
struct Dit {
    vt::TempDir dir{"cfm-"};
    voxcpm::VoxCPMBackend backend{2};
    std::shared_ptr<voxcpm::VoxCPMWeightStore> store = std::make_shared<voxcpm::VoxCPMWeightStore>();
    LocDiTModel model;
    bool loaded = false;

    explicit Dit(vt::SmallDitGguf& fx) {
        const std::string path = fx.write(dir);
        vt::expect(store->load_from_file(path, backend), "加载 DiT 夹具 GGUF");
        loaded = model.load_from_store(store);
    }
    void derive() {
        vt::expect(model.ensure_derived_weights(backend), "DiT 派生张量");
    }
};

// 一次 UnifiedCFM::forward 的静态图：z [C,T,B]、mu [H,B]、cond [C,T',B]
struct CfmGraph {
    voxcpm::VoxCPMBackend& backend;
    VoxCPMContext ctx{voxcpm::ContextType::Graph, 4096, 65536};
    ggml_tensor* z = nullptr;
    ggml_tensor* mu = nullptr;
    ggml_tensor* cond = nullptr;
    ggml_tensor* out = nullptr;
    ggml_cgraph* graph = nullptr;
    int B = 1;

    CfmGraph(Dit& d, UnifiedCFM& cfm, int batch)
        : backend(d.backend), B(batch) {
        z = ctx.new_tensor_3d(GGML_TYPE_F32, kC, kP, batch);
        mu = ctx.new_tensor_2d(GGML_TYPE_F32, kH, batch);
        cond = ctx.new_tensor_3d(GGML_TYPE_F32, kC, kP, batch);
        ggml_set_input(z);
        ggml_set_input(mu);
        ggml_set_input(cond);
        out = cfm.forward(ctx, z, mu, cond);
        ggml_set_output(out);
        graph = ctx.new_graph();
        ctx.build_forward(graph, out);
    }
    void reserve() {
        backend.reserve_compute_memory(graph, "cfm-test");
    }
    void alloc() {
        backend.alloc_graph(graph, "cfm-test");
    }
    std::vector<float> run(const std::vector<float>& z_in, const std::vector<float>& mu_in,
                           const std::vector<float>& cond_in) {
        vt::expect_eq(z_in.size(), static_cast<size_t>(kC) * kP * B, "z 大小");
        vt::expect_eq(mu_in.size(), static_cast<size_t>(kH) * B, "mu 大小");
        vt::expect_eq(cond_in.size(), static_cast<size_t>(kC) * kP * B, "cond 大小");
        backend.tensor_set(z, z_in.data(), 0, z_in.size() * sizeof(float));
        backend.tensor_set(mu, mu_in.data(), 0, mu_in.size() * sizeof(float));
        backend.tensor_set(cond, cond_in.data(), 0, cond_in.size() * sizeof(float));
        vt::expect(backend.compute(graph) == GGML_STATUS_SUCCESS, "cfm compute");
        std::vector<float> y(static_cast<size_t>(ggml_nelements(out)));
        backend.tensor_get(out, y.data(), 0, y.size() * sizeof(float));
        for (float v : y) vt::expect(std::isfinite(v), "输出有限");
        return y;
    }
    // 图中 in_proj 的 mul_mat 批维（1 = 蒸馏单分支，2 = 官方双分支）
    int in_proj_batch() const {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            ggml_tensor* t = ggml_graph_node(graph, i);
            if (t->op == GGML_OP_MUL_MAT && t->src[0] != nullptr && t->src[0]->ne[0] == kC && t->src[0]->ne[1] == kH &&
                t->src[0]->ne[2] == 1 && t->src[0]->ne[3] == 1 && t->src[1] != nullptr && t->src[1]->ne[0] == kC)
                return static_cast<int>(t->ne[2]);
        }
        return -1;
    }
};

void t_span_grid() {
    for (int n : {1, 4, 10, 20}) {
        const std::vector<float> t = UnifiedCFM::compute_t_span(n, /*sway=*/1.0f);
        vt::expect_eq(t.size(), static_cast<size_t>(n) + 1, "时间点数量");
        vt::expect_near(t[0], 1.0f, 1e-6f, "起点约 1");
        vt::expect_eq(t.back(), 0.0f, "终点为 0");
        for (int i = 0; i < n; ++i)
            vt::expect(t[static_cast<size_t>(i)] > t[static_cast<size_t>(i) + 1], "默认参数单调递减");
        // 双精度参考
        for (int i = 0; i <= n; ++i) {
            const double base = 1.0 - static_cast<double>(i) / n;
            const double ref = base + 1.0 * (std::cos(static_cast<double>(M_PI_2) * base) - 1.0 + base);
            vt::expect_near(t[static_cast<size_t>(i)], static_cast<float>(ref), 1e-6f, "双精度参考");
        }
        // sway 为零时等距
        const std::vector<float> u = UnifiedCFM::compute_t_span(n, 0.0f);
        for (int i = 0; i <= n; ++i)
            vt::expect_eq(u[static_cast<size_t>(i)], 1.0f - static_cast<float>(i) / n, "等距时间表");
    }
}

// 恒定速度场：x_n = x_0 − c·Σ dt_k = x_0 − c·(t_0 − t_n)
void euler_constant_velocity() {
    const std::vector<float> z0 = lcg(static_cast<size_t>(kC) * kP, 1.0f, 3u);
    const std::vector<float> mu0 = lcg(kH, 1.0f, 5u);
    const std::vector<float> cond0 = lcg(static_cast<size_t>(kC) * kP, 1.0f, 9u);
    for (int n : {1, 4, 10}) {
        vt::SmallDitConfig fc;
        fc.n_timesteps = n;
        vt::SmallDitGguf fx{fc};
        fx.constant_velocity(0.3f);
        Dit d(fx);
        vt::expect(d.loaded, "夹具加载");
        d.derive();
        CFMRunConfig rc;
        rc.n_timesteps = n;
        rc.use_cfg_zero_star = false;
        UnifiedCFM cfm(d.model, rc);
        CfmGraph g(d, cfm, 1);
        g.reserve();
        g.alloc();
        const std::vector<float> y = g.run(z0, mu0, cond0);
        // 累减 dt 之和（float，与生产同序）
        float sum_dt = 0.0f;
        for (const auto& [t, dt] : schedule(n, rc.sway_sampling_coef)) sum_dt += dt;
        vt::expect_near(sum_dt, 1.0f, 1e-6f, "Σ dt_k = t_0 − t_n = 1");
        for (size_t i = 0; i < y.size(); ++i) {
            vt::expect_near(y[i], z0[i] - 0.3f * sum_dt, kEulerTol, "恒定速度 Euler 解 n=" + std::to_string(n));
            vt::expect(y[i] < z0[i], "更新方向：沿速度反方向");
        }
    }
    // 零速度：输出逐位不变；temperature 先缩放 x_0；sway 不改变解析解
    {
        vt::SmallDitGguf fx0;
        fx0.constant_velocity(0.0f);
        Dit d(fx0);
        d.derive();
        UnifiedCFM cfm(d.model, CFMRunConfig{});
        CfmGraph g(d, cfm, 1);
        g.reserve();
        g.alloc();
        vt::expect_vector(g.run(z0, mu0, cond0), z0, "零速度输出保持不变");
    }
    {
        vt::SmallDitGguf fx1;
        fx1.constant_velocity(0.3f);
        Dit d(fx1);
        d.derive();
        CFMRunConfig rc;
        rc.temperature = 0.5f;
        rc.use_cfg_zero_star = false;
        UnifiedCFM cfm(d.model, rc);
        CfmGraph g(d, cfm, 1);
        g.reserve();
        g.alloc();
        const std::vector<float> y = g.run(z0, mu0, cond0);
        for (size_t i = 0; i < y.size(); ++i) vt::expect_near(y[i], 0.5f * z0[i] - 0.3f, kEulerTol, "temperature=0.5");
    }
    {
        vt::SmallDitConfig fc;
        fc.n_timesteps = 4;
        fc.sway = 0.0f;
        vt::SmallDitGguf fx{fc};
        fx.constant_velocity(0.3f);
        Dit d(fx);
        d.derive();
        CFMRunConfig rc;
        rc.n_timesteps = 4;
        rc.sway_sampling_coef = 0.0f;
        rc.use_cfg_zero_star = false;
        UnifiedCFM cfm(d.model, rc);
        CfmGraph g(d, cfm, 1);
        g.reserve();
        g.alloc();
        const std::vector<float> y = g.run(z0, mu0, cond0);
        for (size_t i = 0; i < y.size(); ++i) vt::expect_near(y[i], z0[i] - 0.3f, kEulerTol, "sway=0 解析解相同");
    }
}

// CFG-Zero*：前 zero_init_steps 步零速度 → x_n = x_0 − c·(t_zis − t_n)
void euler_cfg_zero_star_zero_init() {
    const std::vector<float> z0 = lcg(static_cast<size_t>(kC) * kP, 1.0f, 3u);
    const std::vector<float> mu0 = lcg(kH, 1.0f, 5u);
    const std::vector<float> cond0 = lcg(static_cast<size_t>(kC) * kP, 1.0f, 9u);
    constexpr int n = 4;
    vt::SmallDitConfig fc;
    fc.n_timesteps = n;
    vt::SmallDitGguf fx{fc};
    fx.constant_velocity(0.3f);
    Dit d(fx);
    d.derive();
    CFMRunConfig rc;
    rc.n_timesteps = n;
    rc.use_cfg_zero_star = true;
    UnifiedCFM cfm(d.model, rc);
    CfmGraph g(d, cfm, 1);
    g.reserve();
    g.alloc();
    const std::vector<float> y = g.run(z0, mu0, cond0);
    const std::vector<float> t = UnifiedCFM::compute_t_span(n, rc.sway_sampling_coef);
    const int zero_init = std::max(1, static_cast<int>(t.size() * 0.04f));  // = 1
    float sum_dt = 0.0f;
    for (const auto& [tk, dt] : schedule(n, rc.sway_sampling_coef)) sum_dt += dt;
    // 第 1 步零速度：有效累减 = Σ dt − dt_0
    const float effective = sum_dt - (t[0] - t[1]);
    vt::expect_eq(zero_init, 1, "zero_init_steps");
    for (size_t i = 0; i < y.size(); ++i)
        vt::expect_near(y[i], z0[i] - 0.3f * effective, kEulerTol, "CFG-Zero* 零初始化步");
}

// 蒸馏配置：单分支、cfg_value = 2.0、dt 嵌入输入为零、w 嵌入输入 = cfg_value；时间表逐列可手算
void distill_time_table_and_single_branch() {
    vt::SmallDitConfig fc;
    fc.use_distill = true;
    fc.n_timesteps = 10;
    fc.cfg_value = 2.0f;
    vt::SmallDitGguf fx{fc};
    fx.sinusoid_time(/*dt_mark=*/0.37f, /*w_mark=*/0.11f);
    Dit d(fx);
    vt::expect(d.loaded, "蒸馏夹具加载（cfg_mlp 4 键齐全）");
    d.derive();
    const voxcpm::UnifiedCFMConfig& cfg = d.model.config();
    vt::expect(cfg.use_distill, "use_distill");
    vt::expect_eq(cfg.cfg_value, 2.0f, "cfg_value = 训练 w");
    vt::expect_eq(cfg.n_timesteps, 10, "GGUF n_timesteps");
    ggml_tensor* table = d.model.time_emb_table();
    vt::expect(table != nullptr, "预烘焙时间表存在");
    vt::expect_eq(table->ne[0], static_cast<int64_t>(kH), "表宽 = hidden");
    vt::expect_eq(table->ne[1], static_cast<int64_t>(10), "表列数 = n_timesteps");
    std::vector<float> host(static_cast<size_t>(ggml_nelements(table)));
    d.backend.tensor_get(table, host.data(), 0, host.size() * sizeof(float));
    const auto sch = schedule(10, cfg.sway_sampling_coef);
    const float w_term = silu(std::sin(1000.0f * cfg.cfg_value)) + 0.11f;
    for (int k = 0; k < 10; ++k) {
        const float t_k = sch[static_cast<size_t>(k)].first;
        // 第 0 维：emb(t_k) + emb(dt=0) + emb(w)；dt 嵌入输入为零 → silu(sin 0) = 0，只剩标记
        const float want0 = silu(std::sin(1000.0f * t_k)) + 0.0f + 0.37f + w_term;
        vt::expect_near(host[static_cast<size_t>(k) * kH], want0, kTableTol,
                        "时间表列 " + std::to_string(k) + " 第 0 维（t=" + std::to_string(t_k) + "）");
        for (int i = 1; i < kH; ++i) vt::expect_eq(host[static_cast<size_t>(k) * kH + i], 0.0f, "时间表其他维为零");
        // Euler 实际步长 dt_k 非零，与嵌入输入 dt = 0 区分
        vt::expect(std::fabs(sch[static_cast<size_t>(k)].second) > 1e-3f, "Euler 步长 dt_k 非零");
    }
    // 单分支：图中 in_proj 的 mul_mat 批维为 1；官方 CFG 为 2（引擎按 dcfg.use_distill 设置 run_cfg_）
    CFMRunConfig rc;
    rc.use_distill = cfg.use_distill;
    rc.cfg_value = cfg.cfg_value;
    UnifiedCFM cfm(d.model, rc);
    CfmGraph g(d, cfm, 1);
    vt::expect_eq(g.in_proj_batch(), 1, "蒸馏单分支批维");
    g.reserve();
    g.alloc();
    const std::vector<float> z0 = lcg(static_cast<size_t>(kC) * kP, 1.0f, 3u), mu0 = lcg(kH, 1.0f, 5u);
    const std::vector<float> y = g.run(z0, mu0, std::vector<float>(kC * kP, 0.0f));
    vt::expect_eq(y.size(), z0.size(), "输出大小");
    // 官方路径（同一夹具权重，run_cfg 关闭蒸馏）为双分支
    rc.use_distill = false;
    UnifiedCFM cfm_base(d.model, rc);
    CfmGraph gb(d, cfm_base, 1);
    vt::expect_eq(gb.in_proj_batch(), 2, "官方 CFG 双分支批维");

    // 半套 cfg_mlp 或元数据不一致 → 拒绝加载
    {
        vt::SmallDitGguf bad{fc};
        bad.set_write_cfg_mlp(false);
        Dit d2(bad);
        vt::expect(!d2.loaded, "use_distill=true 但 cfg_mlp 缺失须拒绝");
    }
    {
        vt::SmallDitConfig bc = fc;
        bc.use_distill = false;
        vt::SmallDitGguf bad{bc};
        bad.set_force_cfg_mlp(true);
        Dit d2(bad);
        vt::expect(!d2.loaded, "use_distill=false 但含 cfg_mlp 须拒绝");
    }
}

// 烘焙时间表与逐帧现算逐位一致；运行步数与 GGUF 步数不同时不得套用烘焙表（各步 t 不同）。
// 表/现算的选择发生在建图期，两条路径各建一张静态图后比较。
void baked_table_equals_per_step_computation() {
    for (auto [run_steps, gguf_steps] : {std::pair<int, int>{10, 10}, {5, 10}, {3, 3}}) {
        vt::TempDir dir("cfm-table-");
        vt::SmallDitConfig fc;
        fc.use_distill = true;
        fc.n_timesteps = gguf_steps;
        vt::SmallDitGguf fx{fc};
        fx.sinusoid_time(0.0f, 0.0f);
        fx.attention_mix();  // 速度经 mu_token 依赖时间条件
        Dit d(fx);
        vt::expect(d.loaded, "夹具加载");
        d.derive();
        vt::expect(d.model.time_emb_table() != nullptr, "预烘焙时间表存在");
        CFMRunConfig rc;
        rc.n_timesteps = run_steps;
        rc.use_distill = true;
        UnifiedCFM cfm(d.model, rc);
        unsetenv("VOXCPM_DIT_EMB_BAKE_OFF");
        CfmGraph g_table(d, cfm, 1);
        setenv("VOXCPM_DIT_EMB_BAKE_OFF", "1", 1);
        CfmGraph g_step(d, cfm, 1);
        unsetenv("VOXCPM_DIT_EMB_BAKE_OFF");
        g_step.reserve();
        g_table.reserve();
        g_step.alloc();
        g_table.alloc();
        const std::vector<float> z0 = lcg(static_cast<size_t>(kC) * kP, 1.0f, 3u), mu0 = lcg(kH, 1.0f, 5u);
        const std::vector<float> cond0 = std::vector<float>(kC * kP, 0.0f);
        const std::vector<float> baked = g_table.run(z0, mu0, cond0);
        const std::vector<float> per_step = g_step.run(z0, mu0, cond0);
        vt::expect_vector(
            baked, per_step,
            "烘焙表 vs 逐帧现算（run=" + std::to_string(run_steps) + ", gguf=" + std::to_string(gguf_steps) + "）");
    }
    // 对照：逐帧现算下不同步数的时间表不同，输出必须不同（证明本用例对时间条件敏感）
    {
        vt::TempDir dir("cfm-table-");
        vt::SmallDitConfig fc;
        fc.use_distill = true;
        fc.n_timesteps = 10;
        vt::SmallDitGguf fx{fc};
        fx.sinusoid_time(0.0f, 0.0f);
        fx.attention_mix();
        Dit d(fx);
        d.derive();
        CFMRunConfig rc;
        rc.use_distill = true;
        rc.n_timesteps = 5;
        UnifiedCFM cfm5(d.model, rc);
        rc.n_timesteps = 10;
        UnifiedCFM cfm10(d.model, rc);
        setenv("VOXCPM_DIT_EMB_BAKE_OFF", "1", 1);
        CfmGraph g5(d, cfm5, 1), g10(d, cfm10, 1);
        unsetenv("VOXCPM_DIT_EMB_BAKE_OFF");
        g5.reserve();
        g10.reserve();
        g5.alloc();
        g10.alloc();
        const std::vector<float> z0 = lcg(static_cast<size_t>(kC) * kP, 1.0f, 3u), mu0 = lcg(kH, 1.0f, 5u);
        const std::vector<float> cond0 = std::vector<float>(kC * kP, 0.0f);
        vt::expect(g5.run(z0, mu0, cond0) != g10.run(z0, mu0, cond0), "不同步数的逐帧现算结果须不同（用例敏感性）");
    }
}

// 与生产 compute_velocity_with_cfg 相同的 2B 拼接，测得每个 batch 的 v_cond / v_uncond
struct VelGraph {
    voxcpm::VoxCPMBackend& backend;
    VoxCPMContext ctx{voxcpm::ContextType::Graph, 2048, 32768};
    ggml_tensor* x = nullptr;
    ggml_tensor* mu = nullptr;
    ggml_tensor* cond = nullptr;
    ggml_tensor* v = nullptr;  // [C, T, 2B]：batch i 为 cond，B + i 为 uncond
    ggml_cgraph* graph = nullptr;
    int B = 1;

    VelGraph(Dit& d, int batch, float t)
        : backend(d.backend), B(batch) {
        auto* raw = ctx.raw_context();
        x = ctx.new_tensor_3d(GGML_TYPE_F32, kC, kP, batch);
        mu = ctx.new_tensor_2d(GGML_TYPE_F32, kH, batch);
        cond = ctx.new_tensor_3d(GGML_TYPE_F32, kC, kP, batch);
        ggml_set_input(x);
        ggml_set_input(mu);
        ggml_set_input(cond);
        ggml_tensor* x_cat = ggml_concat(raw, x, x, /*dim=*/2);
        ggml_tensor* cond_cat = ggml_concat(raw, cond, cond, /*dim=*/2);
        ggml_tensor* zero_mu = ggml_scale(raw, mu, 0.0f);
        ggml_tensor* mu_cat = ggml_concat(raw, mu, zero_mu, /*dim=*/1);
        ggml_tensor* t_1 = ggml_arange(raw, t, t + 1.0f, 1.0f);
        ggml_tensor* t_cat = ggml_repeat(raw, t_1, ggml_new_tensor_1d(raw, GGML_TYPE_F32, 2 * batch));
        ggml_tensor* dt_cat = ggml_scale(raw, t_cat, 0.0f);
        v = d.model.forward_single_step(ctx, x_cat, mu_cat, t_cat, cond_cat, dt_cat);
        ggml_set_output(v);
        graph = ctx.new_graph();
        ctx.build_forward(graph, v);
    }
    void reserve() {
        backend.reserve_compute_memory(graph, "cfm-test.vel");
    }
    void alloc() {
        backend.alloc_graph(graph, "cfm-test.vel");
    }
    std::vector<float> run(const std::vector<float>& x_in, const std::vector<float>& mu_in,
                           const std::vector<float>& cond_in) {
        backend.tensor_set(x, x_in.data(), 0, x_in.size() * sizeof(float));
        backend.tensor_set(mu, mu_in.data(), 0, mu_in.size() * sizeof(float));
        backend.tensor_set(cond, cond_in.data(), 0, cond_in.size() * sizeof(float));
        vt::expect(backend.compute(graph) == GGML_STATUS_SUCCESS, "velocity compute");
        std::vector<float> y(static_cast<size_t>(ggml_nelements(v)));
        backend.tensor_get(v, y.data(), 0, y.size() * sizeof(float));
        for (float q : y) vt::expect(std::isfinite(q), "速度场有限");
        return y;
    }
    // batch b 的 v_cond / v_uncond（[C·T]）
    std::vector<float> pick(const std::vector<float>& y, int b, bool positive) const {
        const int idx = (positive ? 0 : B) + b;
        std::vector<float> out(static_cast<size_t>(kC) * kP);
        for (int t = 0; t < kP; ++t)
            for (int c = 0; c < kC; ++c)
                out[static_cast<size_t>(t) * kC + c] =
                    y[c + static_cast<size_t>(t) * kC + static_cast<size_t>(idx) * kC * kP];
        return out;
    }
};

// 官方 CFG：两组不同正负向量，逐 batch 手算缩放系数；负向量全零时输出有限；改变一组不影响另一组。
// x_bias 为 in_proj.bias：为 0 时 uncond 分支（zero_mu）精确为零（负向量全零）；非零时两分支
// 都含 x 的常量贡献，v_uncond ≠ 0，各 batch 的 st = <pos,neg>/(‖neg‖²+ε) 互不相同。
void cfg_case(float x_bias) {
    const std::string tag = x_bias == 0.0f ? "零负向量" : "非零负向量";
    vt::SmallDitConfig fc;
    fc.n_timesteps = 2;
    vt::SmallDitGguf fx{fc};
    fx.attention_mix();
    if (x_bias != 0.0f) {
        std::vector<float>& b = fx.w("dit.in_proj.bias");
        std::fill(b.begin(), b.end(), x_bias);
    }
    Dit d(fx);
    vt::expect(d.loaded, "夹具加载");
    d.derive();
    const std::vector<float> z0 = lcg(static_cast<size_t>(kC) * kP, 1.0f, 3u);
    const std::vector<float> cond0 = std::vector<float>(kC * kP, 0.0f);
    const std::vector<float> mu_a = lcg(kH, 1.0f, 5u), mu_b = lcg(kH, 1.0f, 17u), mu_c = lcg(kH, 1.0f, 29u);
    constexpr float kCfg = 2.5f;

    CFMRunConfig plain;
    plain.n_timesteps = 1;
    plain.use_cfg_zero_star = false;
    plain.cfg_value = kCfg;
    CFMRunConfig zs;
    zs.n_timesteps = 2;
    zs.use_cfg_zero_star = true;
    zs.cfg_value = kCfg;
    UnifiedCFM cfm_plain(d.model, plain), cfm_zs(d.model, zs);
    CfmGraph g_plain(d, cfm_plain, 1), g_zs(d, cfm_zs, 1), g_zs2(d, cfm_zs, 2);
    const float t0 = UnifiedCFM::compute_t_span(1, plain.sway_sampling_coef)[0];
    const float t1 = schedule(2, zs.sway_sampling_coef)[1].first;
    const float dt0 = UnifiedCFM::compute_t_span(1, plain.sway_sampling_coef)[0] -
                      UnifiedCFM::compute_t_span(1, plain.sway_sampling_coef)[1];
    const float dt1 = schedule(2, zs.sway_sampling_coef)[1].second;
    VelGraph v0(d, 1, t0), v1(d, 1, t1), v1_b2(d, 2, t1);
    v1_b2.reserve();
    v1.reserve();
    v0.reserve();
    g_zs2.reserve();
    g_zs.reserve();
    g_plain.reserve();
    v1_b2.alloc();
    v1.alloc();
    v0.alloc();
    g_zs2.alloc();
    g_zs.alloc();
    g_plain.alloc();

    auto zero_star_scale = [](const std::vector<float>& vc, const std::vector<float>& vu) {
        double dot = 0, norm2 = 0;
        for (size_t i = 0; i < vc.size(); ++i) {
            dot += static_cast<double>(vc[i]) * vu[i];
            norm2 += static_cast<double>(vu[i]) * vu[i];
        }
        return dot / (norm2 + 1e-8);
    };

    // 单 batch：plain CFG = v_u + cfg·(v_c − v_u)；x1 = x0 − dt_0·v
    {
        const std::vector<float> yv = v0.run(z0, mu_a, cond0);
        const std::vector<float> vc = v0.pick(yv, 0, true), vu = v0.pick(yv, 0, false);
        vt::expect(vc != vu, tag + "：注意力混合预设须使 v_cond ≠ v_uncond");
        double vc_norm = 0;
        for (float q : vc) vc_norm += static_cast<double>(q) * q;
        vt::expect(vc_norm > 1e-12, tag + "：正向量非零");
        if (x_bias == 0.0f)
            for (float q : vu) vt::expect_eq(q, 0.0f, "负向量精确为零");
        else
            vt::expect(zero_star_scale(vc, vu) != 0.0, tag + "：负向量非零");
        const std::vector<float> y = g_plain.run(z0, mu_a, cond0);
        for (size_t i = 0; i < y.size(); ++i) {
            const double v = vu[i] + static_cast<double>(kCfg) * (vc[i] - vu[i]);
            vt::expect_near(y[i], static_cast<float>(z0[i] - static_cast<double>(dt0) * v), kCfgTol,
                            tag + " plain CFG 合并");
        }
        // CFG-Zero*（第 2 步实际求解）：v = st·v_u + cfg·(v_c − st·v_u)，st = <pos,neg>/(‖neg‖²+ε)；
        // 负向量全零时 st = 0/(0+ε) = 0 → 输出 = x0 − dt·cfg·v_cond，有限
        const std::vector<float> yz = g_zs.run(z0, mu_a, cond0);
        const double st = zero_star_scale(vc, vu);
        for (size_t i = 0; i < yz.size(); ++i) {
            const double scaled_neg = st * vu[i];
            const double v = scaled_neg + static_cast<double>(kCfg) * (vc[i] - scaled_neg);
            vt::expect_near(yz[i], static_cast<float>(z0[i] - static_cast<double>(dt1) * v), kCfgTol,
                            tag + " CFG-Zero* 合并");
            vt::expect(std::isfinite(yz[i]), "输出有限");
        }
    }
    // 双 batch：逐 batch 缩放系数；改变 batch 1 的 mu 不影响 batch 0
    {
        std::vector<float> z2(z0), c2(cond0), mu2(mu_a);
        z2.insert(z2.end(), z0.begin(), z0.end());
        c2.insert(c2.end(), cond0.begin(), cond0.end());
        mu2.insert(mu2.end(), mu_b.begin(), mu_b.end());
        const std::vector<float> yv = v1_b2.run(z2, mu2, c2);
        std::vector<double> st(2);
        for (int b = 0; b < 2; ++b)
            st[static_cast<size_t>(b)] = zero_star_scale(v1_b2.pick(yv, b, true), v1_b2.pick(yv, b, false));
        if (x_bias != 0.0f)
            vt::expect(std::fabs(st[0] - st[1]) > 1e-6, "两个 batch 的缩放系数不同");
        else
            vt::expect(st[0] == 0.0 && st[1] == 0.0, "零负向量下各 batch 的缩放系数为零");
        const std::vector<float> y = g_zs2.run(z2, mu2, c2);
        const size_t n = z0.size();
        for (int b = 0; b < 2; ++b) {
            const std::vector<float> vc = v1_b2.pick(yv, b, true), vu = v1_b2.pick(yv, b, false);
            for (size_t i = 0; i < n; ++i) {
                const double scaled_neg = st[static_cast<size_t>(b)] * vu[i];
                const double v = scaled_neg + static_cast<double>(kCfg) * (vc[i] - scaled_neg);
                vt::expect_near(y[static_cast<size_t>(b) * n + i],
                                static_cast<float>(z0[i] - static_cast<double>(dt1) * v), kCfgTol,
                                tag + " 双 batch CFG-Zero* b=" + std::to_string(b));
            }
        }
        // 改变 batch 1 的 mu：batch 0 逐位不变，batch 1 改变
        std::vector<float> mu2b(mu_a);
        mu2b.insert(mu2b.end(), mu_c.begin(), mu_c.end());
        const std::vector<float> y2 = g_zs2.run(z2, mu2b, c2);
        vt::expect(std::equal(y.begin(), y.begin() + static_cast<std::ptrdiff_t>(n), y2.begin()),
                   "batch 0 不受 batch 1 影响");
        vt::expect(!std::equal(y.begin() + static_cast<std::ptrdiff_t>(n), y.end(),
                               y2.begin() + static_cast<std::ptrdiff_t>(n)),
                   "batch 1 随其 mu 改变");
    }
    // 两分支皆零（mu 为零且 x/cond/时间条件为零）→ 输出 = x0 逐位不变
    if (x_bias == 0.0f) {
        const std::vector<float> zero_mu(kH, 0.0f);
        vt::expect_vector(g_plain.run(z0, zero_mu, cond0), z0, "两分支皆零时输出 = x0");
    }
}

void reject_incompatible_patch() {
    vt::SmallDitConfig cfg;
    cfg.patch_size = 2;
    vt::SmallDitGguf fx{cfg};
    Dit dit(fx);
    vt::expect(!dit.loaded, "DiT 应拒绝非 4 帧 patch");
}

void cfg_merge_formula() {
    cfg_case(0.0f);
    cfg_case(0.1f);
}

}  // namespace

int main() {
    return vt::run("cfm", {{"compute_t_span：数量、端点、等距与单调", t_span_grid},
                           {"拒绝不匹配的 patch 长度", reject_incompatible_patch},
                           {"恒定速度场 Euler 更新", euler_constant_velocity},
                           {"CFG-Zero* 零初始化步", euler_cfg_zero_star_zero_init},
                           {"蒸馏配置：单分支、cfg_value、dt=0 与时间表", distill_time_table_and_single_branch},
                           {"烘焙时间表 vs 逐帧现算", baked_table_equals_per_step_computation},
                           {"官方 CFG 合并与逐 batch 缩放", cfg_merge_formula}});
}
