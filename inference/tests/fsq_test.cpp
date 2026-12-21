/**
 * @file fsq_test.cpp
 * @brief FSQ 量化（BaseLMModel::apply_fsq / forward_fsq）的数值行为
 *
 * 用单位投影、选择/散射投影与缩放投影隔离量化与前后投影，权重来自临时小 GGUF：
 *  - 舍入规则单独在舍入输入上验证（半整数取偶，对照半整数远离零的 std::round），
 *    避免把反双曲函数的浮点误差误判为舍入错误；
 *  - 图内量化中间值只检查 [-1,1] 与 1/9 网格；输出投影后按已知权重与偏置另算期望值；
 *  - 标量参考 rint(tanh(x)·9)/9 与 ggml 回调共用 voxcpm/fsq.h，CPU tanh 为逐元素 tanhf，
 *    故随机输入下逐位一致（离散精确比较）；
 *  - 批量 [H,B] 与逐列单步 [H,1] 结果逐位相同。
 * 本测试用于定位 FSQ 实现问题，不能单独解释上游量化引起的 seam_fsq 超差。
 */

#include "voxcpm/fsq.h"

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "fixtures.h"
#include "lm_fixture.h"
#include "test_utils.h"
#include "voxcpm/backend.h"
#include "voxcpm/base-lm.h"
#include "voxcpm/weight-store.h"

namespace {

using voxcpm::BaseLMModel;

constexpr int kH = 128;
constexpr int kLatent = 32;
constexpr int kScale = 9;

std::vector<float> lcg(size_t n, float lo, float hi, unsigned seed) {
    std::vector<float> out(n);
    uint32_t state = seed * 2654435761u + 12345u;
    for (auto& v : out) {
        state = state * 1664525u + 1013904223u;
        v = lo + (hi - lo) * (static_cast<float>(static_cast<int>(state >> 8)) / 16777216.0f + 0.5f);
    }
    return out;
}

struct FsqGraph {
    voxcpm::VoxCPMBackend backend{1};
    std::shared_ptr<voxcpm::VoxCPMWeightStore> store = std::make_shared<voxcpm::VoxCPMWeightStore>();
    BaseLMModel model;
    voxcpm::VoxCPMContext ctx{voxcpm::ContextType::Graph, 64, 64};
    ggml_tensor* in = nullptr;
    ggml_tensor* out = nullptr;
    ggml_cgraph* graph = nullptr;

    explicit FsqGraph(const std::string& gguf, int batch) {
        vt::expect(store->load_from_file(gguf, backend), "加载夹具 GGUF");
        vt::expect(model.load_from_store(store), "BaseLMModel 加载夹具");
        in = ctx.new_tensor_2d(GGML_TYPE_F32, kH, batch);
        ggml_set_input(in);
        out = model.forward_fsq(ctx, in);
        ggml_set_output(out);
        graph = ctx.new_graph();
        ctx.build_forward(graph, out);
        backend.reserve_compute_memory(graph, "fsq-test");
        backend.alloc_graph(graph, "fsq-test");
    }

    std::vector<float> run(const std::vector<float>& x) {
        vt::expect_eq(static_cast<int64_t>(x.size()), ggml_nelements(in), "输入元素数");
        backend.tensor_set(in, x.data(), 0, x.size() * sizeof(float));
        vt::expect(backend.compute(graph) == GGML_STATUS_SUCCESS, "compute");
        std::vector<float> y(static_cast<size_t>(ggml_nelements(out)));
        backend.tensor_get(out, y.data(), 0, y.size() * sizeof(float));
        return y;
    }
};

// 仅检查量化中间值的 [-1,1] 与 1/9 网格
void expect_on_grid(float y, const std::string& what) {
    vt::expect(std::isfinite(y) && std::fabs(y) <= 1.0f, what + " 须在 [-1,1]：got " + std::to_string(y));
    const float k = y * kScale;
    vt::expect(std::fabs(k - std::round(k)) < 1e-6f, what + " 须落在 1/9 网格：got " + std::to_string(y));
}

void rounding_rule_on_scaled_input() {
    // 半整数取偶：0.5→0、1.5→2、2.5→2、8.5→8；负数对称；与 std::round（远离零）不同
    const float expect_k[] = {0, 2, 2, 4, 4, 6, 6, 8, 8};
    for (int k = 0; k < kScale; ++k) {
        const float scaled = static_cast<float>(k) + 0.5f;
        vt::expect_eq(voxcpm::fsq_round_scaled(scaled, kScale), static_cast<float>(expect_k[k]) / kScale,
                      "rint(" + std::to_string(scaled) + ")/9");
        vt::expect_eq(voxcpm::fsq_round_scaled(-scaled, kScale), -static_cast<float>(expect_k[k]) / kScale,
                      "rint(-" + std::to_string(scaled) + ")/9");
    }
    vt::expect(voxcpm::fsq_round_scaled(0.5f, kScale) != std::round(0.5f) / kScale, "半整数不得远离零");
    vt::expect(voxcpm::fsq_round_scaled(2.5f, kScale) != std::floor(2.5f + 0.5f) / kScale,
               "floor(x+0.5) 在 2.5 处差一格");
    vt::expect_eq(voxcpm::fsq_round_scaled(0.4999f, kScale), 0.0f, "分界下侧归 0");
    vt::expect_eq(voxcpm::fsq_round_scaled(0.5001f, kScale), 1.0f / kScale, "分界上侧归 1");
}

// 单位投影夹具：fsq 潜在维 = hidden，in/out_proj 均为单位阵、bias 为零 → 输出即量化值
vt::SmallLmGguf identity_fixture() {
    vt::SmallLmConfig cfg;
    cfg.fsq_latent = kH;
    vt::SmallLmGguf fx{cfg};
    fx.weights("fsq_layer.in_proj.weight") = vt::identity(kH);
    fx.weights("fsq_layer.in_proj.bias").assign(kH, 0.0f);
    fx.weights("fsq_layer.out_proj.weight") = vt::identity(kH);
    fx.weights("fsq_layer.out_proj.bias").assign(kH, 0.0f);
    return fx;
}

void identity_projection_matches_scalar_reference() {
    vt::TempDir dir("fsq-");
    vt::SmallLmGguf fx = identity_fixture();
    FsqGraph g(fx.write(dir), /*batch=*/8);
    vt::expect_eq(ggml_nelements(g.out), static_cast<int64_t>(kH) * 8, "输出形状 [H,B]");

    const std::vector<float> x = lcg(static_cast<size_t>(kH) * 8, -8.0f, 8.0f, 7u);
    const std::vector<float> y = g.run(x);
    for (size_t i = 0; i < x.size(); ++i) {
        expect_on_grid(y[i], "y[" + std::to_string(i) + "]");
        vt::expect_eq(y[i], voxcpm::fsq_quantize(x[i], kScale), "单位投影输出 = 标量参考 @" + std::to_string(i));
    }
}

void saturation_zero_symmetry_and_boundaries() {
    vt::TempDir dir("fsq-");
    vt::SmallLmGguf fx = identity_fixture();
    FsqGraph g(fx.write(dir), 1);
    std::vector<float> x;
    for (float v : {0.0f, 100.0f, -100.0f, 20.0f, -20.0f, 0.1f,    -0.1f,  0.5f,    -0.5f,  1.0f,   -1.0f,
                    2.5f, -2.5f,  7.0f,    -7.0f, 0.055f, -0.055f, 0.168f, -0.168f, 0.284f, -0.284f})
        x.push_back(v);
    // 补齐到 H：复制前几个值
    while (x.size() < static_cast<size_t>(kH)) x.push_back(x[x.size() % 21]);
    const std::vector<float> y = g.run(x);
    vt::expect_eq(y[0], 0.0f, "f(0) = 0");
    vt::expect_eq(y[1], 1.0f, "正饱和 = 1");
    vt::expect_eq(y[2], -1.0f, "负饱和 = -1");
    vt::expect_eq(y[3], 1.0f, "tanh(20) 已饱和");
    vt::expect_eq(y[4], -1.0f, "tanh(-20) 已饱和");
    // 量化分界两侧：tanh(0.055)·9 ≈ 0.49（→0）、tanh(0.168)·9 ≈ 1.5 附近、tanh(0.284)·9 ≈ 2.5 附近
    // 这些点的取整由标量参考决定，图内结果须与之逐位一致（已由上组用例覆盖），此处只查对称与网格
    for (size_t i = 1; i + 1 < 21; i += 2) {
        expect_on_grid(y[i], "边界值");
        vt::expect_eq(y[i + 1], -y[i], "f(-x) = -f(x) 对称 @" + std::to_string(i));
        vt::expect_eq(y[i], voxcpm::fsq_quantize(x[i], kScale), "边界值 = 标量参考 @" + std::to_string(i));
    }
    vt::expect(y[5] == 0.0f || std::fabs(y[5]) == 1.0f / kScale, "|x|=0.1 → 0 或 1/9");
    vt::expect_eq(y[13], 1.0f, "x=7 → 饱和 1");
    vt::expect_eq(y[14], -1.0f, "x=-7 → 饱和 -1");
}

void select_scatter_projection() {
    // in_proj 从 128 维选出前 32 维量化，out_proj 散射回前 32 维，其余维为偏置
    vt::TempDir dir("fsq-");
    vt::SmallLmGguf fx;
    std::vector<float> select(static_cast<size_t>(kLatent) * kH, 0.0f),
        scatter(static_cast<size_t>(kH) * kLatent, 0.0f);
    for (int j = 0; j < kLatent; ++j) {
        select[static_cast<size_t>(j) * kH + j] = 1.0f;        // ne=[H, L]：行 j 取 x_j
        scatter[static_cast<size_t>(j) * kLatent + j] = 1.0f;  // ne=[L, H]：列 j → 输出 j
    }
    fx.weights("fsq_layer.in_proj.weight") = select;
    fx.weights("fsq_layer.in_proj.bias").assign(kLatent, 0.0f);
    fx.weights("fsq_layer.out_proj.weight") = scatter;
    std::vector<float> bias = lcg(kH, -0.5f, 0.5f, 3u);
    fx.weights("fsq_layer.out_proj.bias") = bias;
    FsqGraph g(fx.write(dir), 4);
    const std::vector<float> x = lcg(static_cast<size_t>(kH) * 4, -6.0f, 6.0f, 11u);
    const std::vector<float> y = g.run(x);
    for (int b = 0; b < 4; ++b)
        for (int i = 0; i < kH; ++i) {
            const float got = y[static_cast<size_t>(b) * kH + i];
            // 输出投影的 bias 广播到全部维度：前 32 维 = q(x_i) + b_i，其余维 = b_i
            const float want = (i < kLatent ? voxcpm::fsq_quantize(x[static_cast<size_t>(b) * kH + i], kScale) : 0.0f) +
                               bias[static_cast<size_t>(i)];
            vt::expect_eq(got, want, "选择/散射投影 (b=" + std::to_string(b) + ",i=" + std::to_string(i) + ")");
        }
}

void scaled_projection_with_bias() {
    // out_proj = 2·I、bias = 0.5 → y = 2·q + 0.5（按已知权重与偏置另算）
    vt::TempDir dir("fsq-");
    vt::SmallLmGguf fx = identity_fixture();
    std::vector<float> twice = vt::identity(kH);
    for (auto& v : twice) v *= 2.0f;
    fx.weights("fsq_layer.out_proj.weight") = twice;
    fx.weights("fsq_layer.out_proj.bias").assign(kH, 0.5f);
    FsqGraph g(fx.write(dir), 2);
    const std::vector<float> x = lcg(static_cast<size_t>(kH) * 2, -3.0f, 3.0f, 5u);
    const std::vector<float> y = g.run(x);
    for (size_t i = 0; i < x.size(); ++i) {
        const float q = voxcpm::fsq_quantize(x[i], kScale);
        vt::expect_eq(y[i], 2.0f * q + 0.5f, "缩放投影 @" + std::to_string(i));
        vt::expect(y[i] >= -1.5f && y[i] <= 2.5f, "缩放投影值域");
    }
}

void batch_equals_single_step() {
    vt::TempDir dir("fsq-");
    vt::SmallLmGguf fx = identity_fixture();
    const std::string path = fx.write(dir);
    FsqGraph batch(path, 16);
    FsqGraph single(path, 1);
    const std::vector<float> x = lcg(static_cast<size_t>(kH) * 16, -10.0f, 10.0f, 23u);
    const std::vector<float> yb = batch.run(x);
    std::vector<float> ys;
    for (int b = 0; b < 16; ++b) {
        const std::vector<float> col(x.begin() + b * kH, x.begin() + (b + 1) * kH);
        const std::vector<float> y = single.run(col);
        ys.insert(ys.end(), y.begin(), y.end());
    }
    vt::expect_vector(ys, yb, "批量 vs 单步");
}

void random_weights_match_reference_chain() {
    // 随机投影：按权重手算前投影 → 量化 → 后投影，验证 mul_mat 方向与 bias 广播。
    // 参考为双精度累加；容差 1e-5：F32 点积与双精度累加在 fan-in 128、O(1) 输入下的差 ~1e-6，
    // 经 1/9 格点量化与后投影（权重 ~1/√32）后 ≤ ~1e-6，1e-5 为 10 倍余量。
    // 预声明的输入准则：量化器输入 tanh(acc)·9 须远离半整数分界 ≥ 1e-3（F32/双精度差异 ~1e-6
    // 不会翻转格点）；固定种子下断言该准则，违反则更换种子而非放宽容差。
    constexpr double kBoundaryMargin = 1e-3;
    constexpr float kTol = 1e-5f;
    vt::TempDir dir("fsq-");
    vt::SmallLmGguf fx;
    const std::string path = fx.write(dir);
    FsqGraph g(path, 3);
    auto w = [&](const char* name) {
        ggml_tensor* t = g.store->get_tensor(name);
        vt::expect(t != nullptr, std::string("夹具含 ") + name);
        std::vector<float> v(static_cast<size_t>(ggml_nelements(t)));
        g.backend.tensor_get(t, v.data(), 0, v.size() * sizeof(float));
        return v;
    };
    const auto in_w = w("fsq_layer.in_proj.weight"), in_b = w("fsq_layer.in_proj.bias");
    const auto out_w = w("fsq_layer.out_proj.weight"), out_b = w("fsq_layer.out_proj.bias");
    vt::expect_eq(in_w.size(), static_cast<size_t>(kLatent) * kH, "in_proj 形状 [H, L]");
    vt::expect_eq(out_w.size(), static_cast<size_t>(kH) * kLatent, "out_proj 形状 [L, H]");
    const std::vector<float> x = lcg(static_cast<size_t>(kH) * 3, -2.0f, 2.0f, 99u);
    const std::vector<float> y = g.run(x);
    for (int b = 0; b < 3; ++b) {
        std::vector<float> q(kLatent);
        for (int j = 0; j < kLatent; ++j) {
            double acc = in_b[static_cast<size_t>(j)];
            for (int i = 0; i < kH; ++i)
                acc += static_cast<double>(in_w[static_cast<size_t>(j) * kH + i]) * x[static_cast<size_t>(b) * kH + i];
            const double scaled = std::tanh(acc) * kScale;
            const double dist = std::fabs(scaled - std::floor(scaled) - 0.5);
            vt::expect(dist > kBoundaryMargin, "参考输入须远离量化分界 (b=" + std::to_string(b) +
                                                   ",j=" + std::to_string(j) + ") dist=" + std::to_string(dist));
            q[static_cast<size_t>(j)] = static_cast<float>(std::rint(scaled) / kScale);
        }
        for (int i = 0; i < kH; ++i) {
            double acc = out_b[static_cast<size_t>(i)];
            for (int j = 0; j < kLatent; ++j)
                acc += static_cast<double>(out_w[static_cast<size_t>(i) * kLatent + j]) * q[static_cast<size_t>(j)];
            vt::expect_near(y[static_cast<size_t>(b) * kH + i], static_cast<float>(acc), kTol,
                            "随机投影链 (b=" + std::to_string(b) + ",i=" + std::to_string(i) + ")");
        }
    }
}

}  // namespace

int main() {
    return vt::run("fsq", {{"舍入规则（舍入输入上半整数取偶）", rounding_rule_on_scaled_input},
                           {"单位投影 = 标量参考", identity_projection_matches_scalar_reference},
                           {"饱和、零、对称与分界", saturation_zero_symmetry_and_boundaries},
                           {"选择/散射投影与 bias", select_scatter_projection},
                           {"缩放投影与 bias", scaled_projection_with_bias},
                           {"批量与单步逐位一致", batch_equals_single_step},
                           {"随机投影链 vs 双精度参考", random_weights_match_reference_chain}});
}
