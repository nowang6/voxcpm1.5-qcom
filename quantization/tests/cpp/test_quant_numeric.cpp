// =============================================================================
// test_quant_numeric —— 浮点转换与量化数值
//
// 反量化参考按 GGUF 块布局手写（Q4_0：fp16 d + 16 字节，低 nibble 为前 16 个元素、
// 高 nibble 为后 16 个，x=(q-8)·d；Q8_0：fp16 d + 32 个 int8，x=q·d），不依赖 ggml
// 自带反量化。正常幅值按 L0（validate_block_level.py REL_GATES）的理论上界检查，
// 另加逐块断言以发现小幅值块异常。极小值单列 fp16 scale 下溢的当前行为。
// NaN/Inf 见独立进程 quant-numeric-nonfinite。
// =============================================================================

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "quant_kernel.h"
#include "test_common.h"

namespace {

using voxcpm::testfw::Checker;

// L0 门槛（validate_block_level.py）：步长项 + fp16 scale 舍入项，再乘 1% 余量
constexpr double kMargin = 1.01;
constexpr double kFp16ScaleErr = 1.0 / 2048.0;  // 2^-11
const double kRelGateQ8 = (1.0 / 254.0 + kFp16ScaleErr) * kMargin;
const double kRelGateQ4 = (1.0 / 8.0 + kFp16ScaleErr) * kMargin;
constexpr double kFp16MinSubnormal = 5.9604644775390625e-08;
constexpr double kFp16MinNormal = 6.103515625e-05;

std::vector<float> dequantize_q4_0(const uint8_t* data, int64_t n) {
    std::vector<float> out(static_cast<size_t>(n));
    for (int64_t b = 0; b * 32 < n; ++b) {
        const float d = ggml_fp16_to_fp32(*reinterpret_cast<const ggml_fp16_t*>(data + b * 18));
        const uint8_t* qs = data + b * 18 + 2;
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j] = ((qs[j] & 0x0F) - 8) * d;
            out[b * 32 + 16 + j] = ((qs[j] >> 4) - 8) * d;
        }
    }
    return out;
}

std::vector<float> dequantize_q8_0(const uint8_t* data, int64_t n) {
    std::vector<float> out(static_cast<size_t>(n));
    for (int64_t b = 0; b * 32 < n; ++b) {
        const float d = ggml_fp16_to_fp32(*reinterpret_cast<const ggml_fp16_t*>(data + b * 34));
        const int8_t* qs = reinterpret_cast<const int8_t*>(data + b * 34 + 2);
        for (int j = 0; j < 32; ++j) {
            out[b * 32 + j] = qs[j] * d;
        }
    }
    return out;
}

std::vector<float> dequantize(ggml_type type, const std::vector<uint8_t>& data, int64_t n) {
    return type == GGML_TYPE_Q4_0 ? dequantize_q4_0(data.data(), n) : dequantize_q8_0(data.data(), n);
}

struct Metrics {
    double max_d = 0.0;
    double amax = 0.0;
    double rel = 0.0;          // max|Δ| / amax（L0 口径）
    double worst_block = 0.0;  // 最差块的 max|Δ| / block_amax
};

Metrics metrics(const std::vector<float>& src, const std::vector<float>& deq) {
    Metrics m;
    for (size_t i = 0; i < src.size(); ++i) {
        m.max_d = std::max(m.max_d, static_cast<double>(std::fabs(src[i] - deq[i])));
        m.amax = std::max(m.amax, static_cast<double>(std::fabs(src[i])));
    }
    m.rel = m.max_d / std::max(m.amax, 1e-30);
    for (size_t b = 0; b * 32 < src.size(); ++b) {
        double bd = 0.0, bamax = 0.0;
        for (int j = 0; j < 32 && b * 32 + j < src.size(); ++j) {
            bd = std::max(bd, static_cast<double>(std::fabs(src[b * 32 + j] - deq[b * 32 + j])));
            bamax = std::max(bamax, static_cast<double>(std::fabs(src[b * 32 + j])));
        }
        m.worst_block = std::max(m.worst_block, bd / std::max(bamax, 1e-30));
    }
    return m;
}

// 量化一行并返回 L0 口径与逐块口径的误差；任何一步失败返回 nullopt 式的负值
bool quantize_row(ggml_type type, const std::vector<float>& src, std::vector<uint8_t>* out) {
    return voxcpm::quant_kernel::quantize_rows_parallel(type, src, 1, static_cast<int64_t>(src.size()), 2, out);
}

void check_case(Checker& c, const std::string& id, ggml_type type, const std::vector<float>& src,
                double max_rel_override = -1.0) {
    c.begin(id);
    const double gate = type == GGML_TYPE_Q4_0 ? kRelGateQ4 : kRelGateQ8;
    c.subject(std::string(ggml_type_name(type)) + " n=" + std::to_string(src.size()));
    std::vector<uint8_t> out;
    c.truth(quantize_row(type, src, &out), "quantize_rows_parallel");
    const size_t expect_bytes = ggml_row_size(type, static_cast<int64_t>(src.size()));
    c.eq(out.size(), expect_bytes, "输出字节数 = ggml_row_size");
    const std::vector<float> deq = dequantize(type, out, static_cast<int64_t>(src.size()));
    const Metrics m = metrics(src, deq);
    const double rel_gate = max_rel_override > 0 ? max_rel_override : gate;
    c.truth(m.rel <= rel_gate, "L0 口径 max|Δ|/amax=" + std::to_string(m.rel) + " ≤ " + std::to_string(rel_gate));
    c.truth(m.worst_block <= gate,
            "逐块 max|Δ|/block_amax=" + std::to_string(m.worst_block) + " ≤ " + std::to_string(gate));
}

}  // namespace

int main() {
    Checker c("quant-numeric");

    // ---- F16 → F32 已知值（含最大有限、最小正规、最小次正规） ----
    c.begin("CONV-F16-F32");
    {
        const float inputs[] = {0.0f,
                                -0.0f,
                                1.0f,
                                -1.0f,
                                0.5f,
                                65504.0f,
                                static_cast<float>(kFp16MinNormal),
                                static_cast<float>(kFp16MinSubnormal),
                                -1024.0f};
        std::vector<ggml_fp16_t> f16(std::size(inputs));
        ggml_fp32_to_fp16_row(inputs, f16.data(), static_cast<int64_t>(f16.size()));
        voxcpm::testfw::TensorFactory factory;
        ggml_tensor* tensor = factory.make(GGML_TYPE_F16, {static_cast<int64_t>(f16.size())}, f16.data());
        std::vector<float> f32;
        c.truth(voxcpm::quant_kernel::convert_tensor_to_f32(tensor, &f32), "convert_tensor_to_f32");
        c.eq(f32.size(), std::size(inputs), "元素数");
        for (size_t i = 0; i < std::size(inputs); ++i) {
            c.subject(std::string("inputs[") + std::to_string(i) + "]=" + std::to_string(inputs[i]));
            // 所选值均可被 fp16 精确表示，往返应逐位相等
            c.truth(f32[i] == inputs[i], "F16 → F32 精确值，实得 " + std::to_string(f32[i]));
        }
        // 不支持的类型返回 false
        ggml_tensor* q8 = factory.make(GGML_TYPE_Q8_0, {32});
        c.truth(!voxcpm::quant_kernel::convert_tensor_to_f32(q8, &f32), "Q8_0 输入应拒绝");
    }

    // ---- F32 → F16 字节 ----
    c.begin("CONV-F32-F16");
    {
        std::vector<uint8_t> out;
        c.truth(voxcpm::quant_kernel::convert_f32_to_type({1.0f, -2.5f}, GGML_TYPE_F16, &out), "convert_f32_to_type");
        c.eq(out.size(), std::size_t(4), "字节数");
        const uint16_t h0 = static_cast<uint16_t>(out[0] | (out[1] << 8));
        const uint16_t h1 = static_cast<uint16_t>(out[2] | (out[3] << 8));
        c.eq(static_cast<int64_t>(h0), 0x3C00, "1.0f → 0x3C00");
        c.eq(static_cast<int64_t>(h1), 0xC100, "-2.5f → 0xC100");
        c.truth(voxcpm::quant_kernel::convert_f32_to_type({1.0f}, GGML_TYPE_F32, &out), "F32 直拷");
        const float back = *reinterpret_cast<const float*>(out.data());
        c.truth(back == 1.0f, "F32 逐字节相同");
        c.truth(!voxcpm::quant_kernel::convert_f32_to_type({1.0f}, GGML_TYPE_Q8_0, &out), "量化类型应拒绝");
    }

    // ---- 量化数值 ----
    {
        std::vector<float> zeros(1024, 0.0f);
        check_case(c, "NUM-zero", GGML_TYPE_Q8_0, zeros);
        check_case(c, "NUM-zero", GGML_TYPE_Q4_0, zeros);
        std::vector<uint8_t> out;
        quantize_row(GGML_TYPE_Q4_0, zeros, &out);
        const std::vector<float> deq = dequantize_q4_0(out.data(), 1024);
        c.begin("NUM-zero");
        c.truth(std::fabs(metrics(zeros, deq).max_d) == 0.0, "全零反量化仍为全零");
    }
    {
        std::vector<float> alt(1024);
        for (size_t i = 0; i < alt.size(); ++i) {
            alt[i] = (i & 1) ? -1.0f : 1.0f;
        }
        check_case(c, "NUM-alt", GGML_TYPE_Q8_0, alt);
        check_case(c, "NUM-alt", GGML_TYPE_Q4_0, alt);
        // Q4_0 负端点不可表示：+1 → q=-8 精确，-1 → q=7 → -0.875，误差恰为 amax/8
        std::vector<uint8_t> out;
        quantize_row(GGML_TYPE_Q4_0, alt, &out);
        const Metrics m = metrics(alt, dequantize_q4_0(out.data(), 1024));
        c.begin("NUM-alt");
        c.subject("q4_0 正负交替 ±1");
        c.truth(std::fabs(m.max_d - 0.125) < 1e-9,
                "Q4_0 负端点误差恰为 amax/8 = 0.125，实得 " + std::to_string(m.max_d));
    }
    {
        // 单个离群值：所在块其余元素被压到 0，但相对块 amax 仍在上界内
        std::vector<float> outlier(1024, 0.01f);
        outlier[500] = 100.0f;
        check_case(c, "NUM-outlier", GGML_TYPE_Q8_0, outlier);
        check_case(c, "NUM-outlier", GGML_TYPE_Q4_0, outlier);
    }
    {
        // 相邻块幅值悬殊（正常幅值）：逐块断言能发现用全局 scale 的实现错误
        std::vector<float> ramp(1024);
        std::mt19937 gen(20260920u);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (size_t i = 0; i < ramp.size(); ++i) {
            const size_t block = i / 32;
            const float scale = std::pow(10.0f, static_cast<float>(block % 3) - 1.0f);  // 0.1 / 1 / 10
            ramp[i] = dist(gen) * scale;
        }
        check_case(c, "NUM-blocks", GGML_TYPE_Q8_0, ramp);
        check_case(c, "NUM-blocks", GGML_TYPE_Q4_0, ramp);
    }
    {
        // 小幅值块异常记录：幅值 1e-3 时 Q8_0 的 scale = amax/127 ≈ 8e-6 落入 fp16 次正规区
        // （< 6.1e-5），scale 相对舍入误差远大于 2^-11，逐块相对误差超过 L0 上界；同幅值下
        // Q4_0 的 scale = amax/8 ≈ 1.25e-4 仍为正规数，上界成立。真实权重块幅值远大于此。
        std::vector<float> tiny_blocks(1024);
        std::mt19937 gen(20260920u);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (size_t i = 0; i < tiny_blocks.size(); ++i) {
            const float scale = std::pow(1000.0f, static_cast<float>((i / 32) % 3) - 1.0f);  // 1e-3 / 1 / 1e3
            tiny_blocks[i] = dist(gen) * scale;
        }
        c.begin("NUM-blocks-tiny");
        for (const ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
            c.subject(std::string(ggml_type_name(type)) + " 块幅值 1e-3/1/1e3");
            std::vector<uint8_t> out;
            c.truth(quantize_row(type, tiny_blocks, &out), "quantize_rows_parallel");
            const Metrics m = metrics(tiny_blocks, dequantize(type, out, 1024));
            const double gate = type == GGML_TYPE_Q4_0 ? kRelGateQ4 : kRelGateQ8;
            if (type == GGML_TYPE_Q8_0) {
                c.truth(m.worst_block > gate && m.worst_block < 0.01,
                        "当前行为：次正规 scale 使最差块相对误差超过 L0 上界 " + std::to_string(gate) + "，实得 " +
                            std::to_string(m.worst_block));
                c.truth(m.rel <= gate, "全局 L0 口径仍以最大幅值块为准，rel=" + std::to_string(m.rel));
            } else {
                c.truth(m.worst_block <= gate,
                        "Q4_0 同幅值 scale 仍为正规数，逐块上界成立 " + std::to_string(m.worst_block));
            }
        }
    }
    {
        // 固定种子随机输入
        std::vector<float> rnd(1024);
        std::mt19937 gen(20260920u);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (float& v : rnd) {
            v = dist(gen);
        }
        check_case(c, "NUM-random", GGML_TYPE_Q8_0, rnd);
        check_case(c, "NUM-random", GGML_TYPE_Q4_0, rnd);
    }
    {
        // 极小值：fp16 scale 下溢。当前行为：amax=1e-8 时两种格式的 scale 都舍入为 0，
        // 反量化全零（L0 口径 rel=1 会超差，由 validate_block_level 报出）
        std::vector<float> tiny(1024, 1e-8f);
        for (ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
            c.begin("NUM-tiny");
            c.subject(std::string(ggml_type_name(type)) + " amax=1e-8");
            std::vector<uint8_t> out;
            c.truth(quantize_row(type, tiny, &out), "quantize_rows_parallel");
            const std::vector<float> deq = dequantize(type, out, 1024);
            bool all_zero = true;
            for (float v : deq) {
                all_zero = all_zero && v == 0.0f;
            }
            c.truth(all_zero, "当前行为：scale 下溢为 0，反量化全零");
            const Metrics m = metrics(tiny, deq);
            c.truth(std::fabs(m.rel - 1.0) < 1e-6, "相对误差为 1.0（L0 会判超差）");
        }
    }

    return c.exit_code();
}
