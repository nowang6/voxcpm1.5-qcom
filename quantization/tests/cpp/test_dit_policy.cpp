// =============================================================================
// test_dit_policy —— DIT-01～04：蒸馏 DiT 混合精度
//
// VoxCPM1.5 学生 DiT 有 65 个二维矩阵：层 1～7 的 SwiGLU gate/up/down（21 个）为
// Q8_0，其余 44 个（注意力、时间嵌入、cfg_mlp、输入/输出投影、第 0 层 MLP）保留
// F16，且该规则优先于 --type q8_0 的早退。
// =============================================================================

#include <string>
#include <vector>

#include "manifest_model.h"
#include "quant_policy.h"
#include "test_common.h"

namespace {

using voxcpm::quant_policy::QuantizeOptions;
using voxcpm::quant_policy::TensorDecision;
using voxcpm::testfw::Checker;
using voxcpm::testfw::TensorFactory;

const char* kMlpParts[3] = {"gate", "up", "down"};

// down_proj 为 [in_channels, intermediate]，其余为 [intermediate, hidden]
std::vector<int64_t> mlp_ne(const char* part) {
    return std::string(part) == "down" ? std::vector<int64_t>{4096, 1024} : std::vector<int64_t>{1024, 4096};
}

TensorDecision decide_mlp(TensorFactory& factory, ggml_ftype ftype, const std::string& name, std::vector<int64_t> ne) {
    QuantizeOptions options;
    options.file_type = ftype;
    ggml_tensor* tensor = factory.make(GGML_TYPE_F16, ne);
    return voxcpm::quant_policy::decide_tensor(tensor, name, options, {});
}

}  // namespace

int main() {
    Checker c("dit-policy");
    TensorFactory factory;
    const ggml_ftype types[2] = {GGML_FTYPE_MOSTLY_Q4_0, GGML_FTYPE_MOSTLY_Q8_0};
    const char* type_names[2] = {"q4_0", "q8_0"};

    // ---- DIT-01/02/03：合成名，两种基底都核对 ----
    for (int t = 0; t < 2; ++t) {
        for (const char* part : kMlpParts) {
            // DIT-01 第 0 层全部 F16
            c.begin("DIT-01");
            const std::string layer0 = std::string("dit.decoder.layers.0.mlp.") + part + "_proj.weight";
            c.subject(layer0 + " --type " + type_names[t]);
            c.eq(decide_mlp(factory, types[t], layer0, mlp_ne(part)).output_type, GGML_TYPE_F16, "output_type");

            // DIT-02 第 1～7 层全部 Q8_0
            c.begin("DIT-02");
            for (int layer = 1; layer <= 7; ++layer) {
                const std::string name =
                    "dit.decoder.layers." + std::to_string(layer) + ".mlp." + part + "_proj.weight";
                c.subject(name + " --type " + type_names[t]);
                const TensorDecision d = decide_mlp(factory, types[t], name, mlp_ne(part));
                c.eq(d.output_type, GGML_TYPE_Q8_0, "output_type");
                c.truth(d.quantized && !d.policy_preserved, "Q8_0 记入量化");
            }
        }

        // DIT-03 其余二维矩阵全部 F16
        c.begin("DIT-03");
        const std::vector<std::string> others = {
            "dit.decoder.layers.0.self_attn.q_proj.weight",
            "dit.decoder.layers.0.self_attn.k_proj.weight",
            "dit.decoder.layers.0.self_attn.v_proj.weight",
            "dit.decoder.layers.0.self_attn.o_proj.weight",
            "dit.decoder.layers.7.self_attn.q_proj.weight",
            "dit.decoder.layers.7.self_attn.k_proj.weight",
            "dit.decoder.layers.7.self_attn.v_proj.weight",
            "dit.decoder.layers.7.self_attn.o_proj.weight",
            "dit.decoder.layers.3.self_attn.q_proj.weight",
            "dit.time_mlp.linear_1.weight",
            "dit.time_mlp.linear_2.weight",
            "dit.delta_time_mlp.linear_1.weight",
            "dit.delta_time_mlp.linear_2.weight",
            "dit.cfg_mlp.linear_1.weight",
            "dit.cfg_mlp.linear_2.weight",
            "dit.in_proj.weight",
            "dit.cond_proj.weight",
            "dit.out_proj.weight",
        };
        for (const std::string& name : others) {
            c.subject(name + " --type " + type_names[t]);
            c.eq(decide_mlp(factory, types[t], name, {1024, 1024}).output_type, GGML_TYPE_F16, "output_type");
        }
        // 一维 norm/bias 由通用保留组保 F16
        c.begin("DIT-03");
        c.subject("dit.decoder.layers.1.input_layernorm.weight --type " + std::string(type_names[t]));
        c.eq(decide_mlp(factory, types[t], "dit.decoder.layers.1.input_layernorm.weight", {1024}).output_type,
             GGML_TYPE_F16, "output_type");
        c.subject("dit.cfg_mlp.linear_1.bias --type " + std::string(type_names[t]));
        c.eq(decide_mlp(factory, types[t], "dit.cfg_mlp.linear_1.bias", {1024}).output_type, GGML_TYPE_F16,
             "output_type");
    }

    // ---- DIT-04：清单里全部 65 个 DiT 二维矩阵，两种基底各核对一次 ----
    for (int t = 0; t < 2; ++t) {
        c.begin("DIT-04");
        QuantizeOptions options;
        options.file_type = types[t];
        int64_t matrices = 0, q8 = 0, f16 = 0, layer0_mlp_f16 = 0, layers17_mlp_q8 = 0;
        const std::vector<std::string> no_prefixes;
        for (size_t i = 0; i < voxcpm::testfixtures::kVoxcpm15DistillManifestCount; ++i) {
            const auto& e = voxcpm::testfixtures::kVoxcpm15DistillManifest[i];
            const std::string name(e.name);
            if (name.rfind("dit.", 0) != 0 || !voxcpm::tensor_layout::has_suffix(name, ".weight")) {
                continue;
            }
            ggml_tensor* tensor = factory.make(GGML_TYPE_F16, e.ne, e.n_dims);
            // 一维 norm/bias 已由通用保留组处理（ggml_is_matrix 对 [N,1,1,1] 也为 true）
            if (ggml_n_dims(tensor) != 2) {
                continue;
            }
            ++matrices;
            c.subject(name + " --type " + type_names[t]);
            const TensorDecision d = voxcpm::quant_policy::decide_tensor(tensor, name, options, no_prefixes);
            const bool is_mlp = name.find(".mlp.") != std::string::npos;
            const bool layer0 = name.rfind("dit.decoder.layers.0.", 0) == 0;
            if (d.output_type == GGML_TYPE_Q8_0) {
                ++q8;
                c.truth(is_mlp && !layer0, "Q8_0 只允许出现在层 1～7 的 MLP");
            } else if (d.output_type == GGML_TYPE_F16) {
                ++f16;
                c.truth(!is_mlp || layer0, "MLP 外或第 0 层才可保留 F16");
            } else {
                c.check(false, "DiT 出现未预期类型", "Q8_0|F16", voxcpm::testfw::type_name(d.output_type));
            }
            if (is_mlp) {
                layer0_mlp_f16 += layer0 && d.output_type == GGML_TYPE_F16;
                layers17_mlp_q8 += !layer0 && d.output_type == GGML_TYPE_Q8_0;
            }
            c.eq(d.output_layout, voxcpm::tensor_layout::make_tensor_layout(tensor), "DiT 矩阵不折叠");
        }
        c.subject(std::string("--type ") + type_names[t]);
        c.eq(matrices, 65, "DiT 二维矩阵总数");
        c.eq(q8, 21, "DiT Q8_0 矩阵数");
        c.eq(f16, 44, "DiT F16 矩阵数");
        c.eq(layer0_mlp_f16, 3, "第 0 层 MLP 保留 F16 数");
        c.eq(layers17_mlp_q8, 21, "层 1～7 MLP Q8_0 数");
    }

    c.begin("STRICT-NAME");
    for (const char* name : {"dit.decoder.layers.00.mlp.gate_proj.weight", "dit.decoder.layers.01.mlp.gate_proj.weight",
                             "dit.decoder.layers.1.mlp.gate_proj.weight.extra"}) {
        c.subject(name);
        for (auto type : {GGML_FTYPE_MOSTLY_Q4_0, GGML_FTYPE_MOSTLY_Q8_0}) {
            c.eq(decide_mlp(factory, type, name, {1024, 4096}).output_type, GGML_TYPE_F16, "非标准层号或后缀保留 F16");
        }
    }
    c.subject("audio_vae.decoder.model.2.block.1.weight.extra");
    c.truth(
        !voxcpm::tensor_layout::is_audio_vae_transpose_conv_weight("audio_vae.decoder.model.2.block.1.weight.extra"),
        "转置卷积后缀完整匹配");
    return c.exit_code();
}
