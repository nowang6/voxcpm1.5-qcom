// =============================================================================
// test_tensor_layout —— 布局折叠与形状回退+ 折叠前后逐字节一致
//
// 卷积核折叠必须是纯 reshape：用随通道、行、列变化的值填充三维 F16 张量，按原始
// 扁平顺序（cout, cin, k）独立生成二维参考输入并单次 ggml_quantize_chunk，与
// decide_tensor 布局 + convert_tensor_to_f32 + quantize_rows_parallel 的产物逐字节比较。
// =============================================================================

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "quant_kernel.h"
#include "quant_policy.h"
#include "test_common.h"

namespace {

using voxcpm::quant_policy::QuantizeOptions;
using voxcpm::quant_policy::TensorDecision;
using voxcpm::tensor_layout::TensorLayout;
using voxcpm::testfw::Checker;
using voxcpm::testfw::TensorFactory;

struct FoldCase {
    const char* id;
    const char* name;
    std::vector<int64_t> ne;           // 输入 ggml 维度
    ggml_ftype ftype;                  // 基底
    ggml_type expected_type;           // 最终输出类型
    std::vector<int64_t> expected_ne;  // 最终输出维度（补齐到 4 维）
    int expected_nd;
    bool expect_shape_preserved;
};

std::vector<int64_t> pad4(std::vector<int64_t> ne) {
    while (ne.size() < 4) {
        ne.push_back(1);
    }
    return ne;
}

TensorLayout layout_of(const std::vector<int64_t>& ne, int nd) {
    TensorLayout layout;
    layout.n_dims = nd;
    const std::vector<int64_t> padded = pad4(ne);
    for (size_t i = 0; i < 4; ++i) {
        layout.ne[i] = padded[i];
    }
    return layout;
}

// 普通卷积值：随 cout / cin / k 变化，幅值在 [-1, 1)，相邻元素可区分。先经 fp16
// 舍入，使张量的 F16 存储与参考 f32 逐位一致
float conv_value(int64_t cout, int64_t cin, int64_t k) {
    const float raw = static_cast<float>(((cout * 31 + cin * 7 + k) * 13) % 977) / 488.5f - 1.0f;
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(raw));
}

// 按 (cout, cin, k) 循环直接生成扁平参考（与张量内存无关）
std::vector<float> conv_reference(int64_t k_size, int64_t cin, int64_t cout, bool transpose_order) {
    std::vector<float> flat;
    flat.reserve(static_cast<size_t>(k_size * cin * cout));
    if (!transpose_order) {
        for (int64_t co = 0; co < cout; ++co) {
            for (int64_t ci = 0; ci < cin; ++ci) {
                for (int64_t k = 0; k < k_size; ++k) {
                    flat.push_back(conv_value(co, ci, k));
                }
            }
        }
    } else {
        // 转置卷积 ggml ne=[K, Cout, Cin]：扁平序为 (cin, cout, k)，行内 j = cout*K + k
        for (int64_t ci = 0; ci < cin; ++ci) {
            for (int64_t co = 0; co < cout; ++co) {
                for (int64_t k = 0; k < k_size; ++k) {
                    flat.push_back(conv_value(co, ci, k));
                }
            }
        }
    }
    return flat;
}

// 折叠一致性：返回首个不一致的 (行, 字节偏移)，一致时为 (-1, -1)
std::pair<int64_t, int64_t> first_mismatch(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b,
                                           size_t row_size) {
    if (a.size() != b.size()) {
        return {-1, static_cast<int64_t>(b.size())};
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            return {static_cast<int64_t>(row_size ? i / row_size : 0), static_cast<int64_t>(i)};
        }
    }
    return {-1, -1};
}

void check_fold_bytes(Checker& c, TensorFactory& factory, const char* name, ggml_ftype ftype,
                      const std::vector<float>& reference, int64_t k_size, int64_t cin, int64_t cout,
                      bool transpose_order) {
    c.subject(std::string(name) + " --type " + (ftype == GGML_FTYPE_MOSTLY_Q8_0 ? "q8_0" : "q4_0"));
    // 同一参考值以 F16 存入张量内存：按 ggml 扁平序逐元素写入
    const int64_t ne[3] = {k_size, transpose_order ? cout : cin, transpose_order ? cin : cout};
    std::vector<ggml_fp16_t> f16(static_cast<size_t>(k_size * cin * cout));
    ggml_fp32_to_fp16_row(reference.data(), f16.data(), static_cast<int64_t>(f16.size()));
    ggml_tensor* tensor = factory.make(GGML_TYPE_F16, {ne[0], ne[1], ne[2]}, f16.data());

    QuantizeOptions options;
    options.file_type = ftype;
    const TensorDecision d = voxcpm::quant_policy::decide_tensor(tensor, name, options, {});
    c.truth(!d.shape_preserved && d.quantized, "卷积核应折叠量化");

    std::vector<float> f32;
    c.truth(voxcpm::quant_kernel::convert_tensor_to_f32(tensor, &f32), "convert_tensor_to_f32");
    c.eq(f32.size(), reference.size(), "元素数");
    for (size_t i = 0; i < reference.size() && i < f32.size(); ++i) {
        if (f32[i] != reference[i]) {
            c.check(false, "扁平序与 (cout, cin, k) 参考一致", "相同", "首个差异元素 " + std::to_string(i));
            break;
        }
    }

    const int64_t n_per_row = d.output_layout.ne[0];
    const int64_t n_rows = voxcpm::tensor_layout::layout_nelements(d.output_layout) / n_per_row;
    std::vector<uint8_t> out;
    c.truth(voxcpm::quant_kernel::quantize_rows_parallel(d.output_type, f32, n_rows, n_per_row, 3, &out),
            "quantize_rows_parallel");

    std::vector<uint8_t> ref_out(ggml_row_size(d.output_type, n_per_row) * static_cast<size_t>(n_rows));
    const size_t written =
        ggml_quantize_chunk(d.output_type, reference.data(), ref_out.data(), 0, n_rows, n_per_row, nullptr);
    c.eq(static_cast<int64_t>(written), static_cast<int64_t>(ref_out.size()), "参考量化写入字节数");
    c.eq(static_cast<int64_t>(out.size()), static_cast<int64_t>(ref_out.size()), "输出字节数");

    const std::pair<int64_t, int64_t> diff = first_mismatch(out, ref_out, ggml_row_size(d.output_type, n_per_row));
    c.check(diff.first < 0, "与独立量化参考逐字节一致", "无差异",
            diff.first < 0 ? "无差异"
                           : "首个差异行 " + std::to_string(diff.first) + " 字节偏移 " + std::to_string(diff.second));
}

}  // namespace

int main() {
    Checker c("tensor-layout");
    TensorFactory factory;

    // ---- 布局用例：形状、类型、shape 跳过计数增量 ----
    const ggml_ftype T_Q4 = GGML_FTYPE_MOSTLY_Q4_0;
    const ggml_ftype T_Q8 = GGML_FTYPE_MOSTLY_Q8_0;
    const std::vector<FoldCase> cases = {
        {"LAY-01", "audio_vae.decoder.model.1.weight", {3, 32, 64}, T_Q4, GGML_TYPE_Q4_0, {96, 64}, 2, false},
        {"LAY-02", "audio_vae.decoder.model.1.weight", {7, 32, 64}, T_Q4, GGML_TYPE_Q4_0, {224, 64}, 2, false},
        {"LAY-03",
         "audio_vae.decoder.model.2.block.1.weight",
         {16, 64, 32},
         T_Q4,
         GGML_TYPE_Q8_0,
         {1024, 32},
         2,
         false},
        {"LAY-04",
         "audio_vae.decoder.model.2.block.2.block.1.weight",
         {7, 1, 128},
         T_Q4,
         GGML_TYPE_F16,
         {7, 1, 128},
         3,
         false},
        {"LAY-05", "audio_vae.decoder.model.1.weight", {3, 17, 64}, T_Q4, GGML_TYPE_F16, {3, 17, 64}, 3, false},
        {"LAY-06",
         "audio_vae.decoder.model.2.block.1.weight",
         {10, 17, 64},
         T_Q4,
         GGML_TYPE_F16,
         {10, 17, 64},
         3,
         true},
        {"LAY-07", "base_lm.layers.0.self_attn.q_proj.weight", {33, 64}, T_Q4, GGML_TYPE_F16, {33, 64}, 2, true},
        {"LAY-08", "audio_vae.decoder.model.1.weight", {3, 32, 64}, T_Q8, GGML_TYPE_Q8_0, {96, 64}, 2, false},
        {"LAY-10", "audio_vae.decoder.plain.weight", {64, 32}, T_Q4, GGML_TYPE_Q4_0, {64, 32}, 2, false},
        {"LAY-11", "audio_vae.decoder.plain.weight", {33, 2}, T_Q4, GGML_TYPE_F16, {33, 2}, 2, false},
    };
    int64_t shape_skips = 0;
    int64_t expect_skips = 0;
    for (const FoldCase& k : cases) {
        c.begin(k.id);
        const std::vector<int64_t> padded = pad4(k.ne);
        ggml_tensor* tensor = factory.make(GGML_TYPE_F16, padded.data(), static_cast<int>(k.ne.size()));
        QuantizeOptions options;
        options.file_type = k.ftype;
        c.subject(std::string(k.name) + " ne=" + voxcpm::testfw::join(padded.data(), padded.size()) + " --type " +
                  (k.ftype == T_Q8 ? "q8_0" : "q4_0"));
        const TensorDecision d = voxcpm::quant_policy::decide_tensor(tensor, k.name, options, {});
        const TensorLayout expected_layout = layout_of(k.expected_ne, k.expected_nd);
        c.eq(d.output_type, k.expected_type, "output_type");
        c.eq(d.output_layout, expected_layout, "output_layout");
        c.eq(d.shape_preserved, k.expect_shape_preserved, "shape_preserved");
        c.eq(d.quantized, k.expected_type != GGML_TYPE_F16, "quantized");
        c.eq(d.policy_preserved, !d.quantized && !d.shape_preserved,
             "policy_preserved（普通卷积回退 F16 记入策略保留）");
        if (!d.shape_preserved) {
            c.eq(voxcpm::tensor_layout::layout_nelements(d.output_layout), ggml_nelements(tensor), "折叠保持元素总数");
        }
        // 输出元信息：字节数与 nb[] 按 ggml 规则
        const ggml_tensor meta =
            voxcpm::tensor_layout::make_output_tensor_metadata(tensor, d.output_type, d.output_layout);
        const int64_t rows = voxcpm::tensor_layout::layout_nelements(d.output_layout) / d.output_layout.ne[0];
        const int64_t row_size = static_cast<int64_t>(ggml_row_size(d.output_type, d.output_layout.ne[0]));
        c.eq(static_cast<int64_t>(ggml_nbytes(&meta)), row_size * rows, "输出字节数");
        c.eq(static_cast<int64_t>(meta.nb[1]), row_size, "nb[1] = 行大小");
        if (d.output_layout.n_dims >= 3) {
            c.eq(static_cast<int64_t>(meta.nb[2]), row_size * d.output_layout.ne[1], "nb[2]");
        }
        if (!d.quantized) {
            c.eq(static_cast<int64_t>(ggml_nbytes(&meta)), static_cast<int64_t>(ggml_nbytes(tensor)),
                 "保留组输出字节数等于输入");
        }
        shape_skips += d.shape_preserved;
        expect_skips += k.expect_shape_preserved;
    }
    c.begin("LAY-SKIP");
    c.subject("布局用例 shape 跳过计数");
    c.eq(shape_skips, expect_skips, "shape 跳过计数增量");

    // ---- 折叠前后逐字节一致（普通卷积 q4_0 / q8_0，转置卷积 q4_0 / q8_0） ----
    for (const ggml_ftype ftype : {T_Q4, T_Q8}) {
        c.begin("FOLD-REG");
        check_fold_bytes(c, factory, "audio_vae.decoder.model.1.weight", ftype, conv_reference(3, 32, 64, false), 3, 32,
                         64, false);
        c.begin("FOLD-REG-K7");
        check_fold_bytes(c, factory, "audio_vae.decoder.model.1.weight", ftype, conv_reference(7, 32, 64, false), 7, 32,
                         64, false);
        c.begin("FOLD-TRANS");
        check_fold_bytes(c, factory, "audio_vae.decoder.model.2.block.1.weight", ftype,
                         conv_reference(16, 64, 32, true), 16, 64, 32, true);
    }

    return c.exit_code();
}
