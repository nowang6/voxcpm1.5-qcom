// =============================================================================
// test_quant_policy —— POL-01～04 合成用例 + VoxCPM1.5 蒸馏版 583 项清单逐张量核对
//
// 以 decide_tensor 的最终决策为准（含整数透传、F16 分组、布局折叠与形状回退的
// 交互），对照 tests/fixtures/voxcpm15_distill_manifest.h（按策略表独立推算，非
// 量化器输出）。最后用"互换两层 DiT MLP 期望类型"的反例自检：即使直方图不变，
// 也必须报出两个错误名字。
// =============================================================================

#include <algorithm>
#include <set>
#include <string>
#include <vector>

#include "manifest_model.h"
#include "quant_policy.h"
#include "test_common.h"

namespace {

using voxcpm::quant_policy::QuantizeOptions;
using voxcpm::quant_policy::TensorDecision;
using voxcpm::tensor_layout::TensorLayout;
using voxcpm::testfw::Checker;
using voxcpm::testfw::ManifestModel;
using voxcpm::testfw::TensorFactory;
using voxcpm::testfw::TypeHistogram;

struct PolicyCase {
    const char* id;
    const char* name;
    std::vector<int64_t> ne;
    ggml_type input_type;
    ggml_type expected;
    ggml_ftype ftype;
};

std::string ftype_str(ggml_ftype ftype) {
    switch (ftype) {
        case GGML_FTYPE_MOSTLY_Q4_0:
            return "q4_0";
        case GGML_FTYPE_MOSTLY_Q8_0:
            return "q8_0";
        default:
            return "ftype" + std::to_string(static_cast<int>(ftype));
    }
}

std::string describe(const PolicyCase& k) {
    return std::string(k.name) + " ne=" + voxcpm::testfw::join(k.ne.data(), k.ne.size()) +
           " in=" + voxcpm::testfw::type_name(k.input_type) + " --type " + ftype_str(k.ftype);
}

void run_policy_cases(Checker& c, TensorFactory& factory, const std::vector<PolicyCase>& cases) {
    const std::vector<std::string> no_prefixes;
    for (const auto& k : cases) {
        c.begin(k.id);
        ggml_tensor* tensor = factory.make(k.input_type, k.ne);
        QuantizeOptions options;
        options.file_type = k.ftype;
        c.subject(describe(k));
        const TensorDecision d = voxcpm::quant_policy::decide_tensor(tensor, k.name, options, no_prefixes);
        c.eq(d.output_type, k.expected, "output_type");
        if (k.expected == k.input_type) {
            // 保留组：类型不变、不计形状跳过、记入策略保留
            c.truth(d.policy_preserved && !d.quantized && !d.shape_preserved, "保留组标志");
        }
    }
}

}  // namespace

int main() {
    Checker c("quant-policy");
    TensorFactory factory;
    const std::vector<std::string> no_prefixes;

    const ggml_type F16 = GGML_TYPE_F16;
    const ggml_type Q8 = GGML_TYPE_Q8_0;
    const ggml_type Q4 = GGML_TYPE_Q4_0;
    const ggml_ftype T_Q4 = GGML_FTYPE_MOSTLY_Q4_0;
    const ggml_ftype T_Q8 = GGML_FTYPE_MOSTLY_Q8_0;

    // ---- 合成用例（对齐 F16 输入；折叠与形状回退见 test_tensor_layout） ----
    const std::vector<PolicyCase> cases = {
        // POL-01 词嵌入、Base LM 首末层、Residual LM、FeatEncoder 普通二维权重 → Q8_0
        {"POL-01", "base_lm.embed_tokens.weight", {1024, 73448}, F16, Q8, T_Q4},
        {"POL-01", "base_lm.layers.0.self_attn.q_proj.weight", {1024, 1024}, F16, Q8, T_Q4},
        {"POL-01", "base_lm.layers.0.mlp.down_proj.weight", {1024, 4096}, F16, Q8, T_Q4},
        {"POL-01", "base_lm.layers.23.mlp.down_proj.weight", {1024, 4096}, F16, Q8, T_Q4},
        {"POL-01", "base_lm.layers.12.mlp.gate_proj.weight", {4096, 1024}, F16, Q8, T_Q4},
        {"POL-01", "residual_lm.layers.3.mlp.up_proj.weight", {4096, 1024}, F16, Q8, T_Q4},
        {"POL-01", "feat_encoder.encoder.layers.7.self_attn.v_proj.weight", {1024, 1024}, F16, Q8, T_Q4},
        {"POL-01", "feat_encoder.encoder.layers.4.mlp.down_proj.weight", {1024, 4096}, F16, Q8, T_Q4},
        // POL-02 FSQ 输入/输出投影、编码器到 LM 投影 → Q8_0
        {"POL-02", "fsq_layer.in_proj.weight", {1024, 1024}, F16, Q8, T_Q4},
        {"POL-02", "fsq_layer.out_proj.weight", {1024, 1024}, F16, Q8, T_Q4},
        {"POL-02", "enc_to_lm_proj.weight", {1024, 1024}, F16, Q8, T_Q4},
        {"POL-02", "lm_to_dit_proj.weight", {1024, 1024}, F16, Q8, T_Q4},
        {"POL-02", "res_to_dit_proj.weight", {1024, 1024}, F16, Q8, T_Q4},
        {"POL-02", "feat_encoder.in_proj.weight", {1024, 64}, F16, Q8, T_Q4},
        // POL-03 stop 头、特殊 token、归一化、偏置、alpha、一维参数 → 保留 F16（q8_0 基底亦然）
        {"POL-03", "stop_proj.weight", {1024, 1024}, F16, F16, T_Q4},
        {"POL-03", "stop_head.weight", {2, 1024}, F16, F16, T_Q4},
        {"POL-03", "stop_proj.weight", {1024, 1024}, F16, F16, T_Q8},
        {"POL-03", "feat_encoder.special_token", {1024}, F16, F16, T_Q4},
        {"POL-03", "base_lm.norm.weight", {1024}, F16, F16, T_Q4},
        {"POL-03", "base_lm.layers.0.input_layernorm.weight", {1024}, F16, F16, T_Q8},
        {"POL-03", "residual_lm.norm.weight", {1024}, F16, F16, T_Q4},
        {"POL-03", "dit.decoder.norm.weight", {1024}, F16, F16, T_Q4},
        {"POL-03", "base_lm.layers.0.self_attn.q_proj.bias", {1024}, F16, F16, T_Q4},
        {"POL-03", "audio_vae.decoder.model.2.block.0.alpha", {1, 2048}, F16, F16, T_Q4},
        {"POL-03", "some.ones_d", {7}, F16, F16, T_Q4},
    };
    run_policy_cases(c, factory, cases);

    // ---- POL-04 整数透传：类型、布局、数据保持不变（数据层面由集成测试核对字节） ----
    c.begin("POL-04");
    {
        ggml_tensor* i32_1d = factory.make(GGML_TYPE_I32, {4});
        c.subject("metadata.i32 ne=[4] in=I32");
        TensorDecision d = voxcpm::quant_policy::decide_tensor(i32_1d, "metadata.i32", QuantizeOptions(), no_prefixes);
        c.eq(d.output_type, GGML_TYPE_I32, "output_type");
        c.eq(d.output_layout, voxcpm::tensor_layout::make_tensor_layout(i32_1d), "output_layout");
        c.truth(d.policy_preserved && !d.quantized && !d.shape_preserved, "透传标志");

        ggml_tensor* i32_2d = factory.make(GGML_TYPE_I32, {32, 2});
        c.subject("metadata.i32_2d ne=[32,2] in=I32");
        d = voxcpm::quant_policy::decide_tensor(i32_2d, "base_lm.layers.0.metadata", QuantizeOptions(), no_prefixes);
        c.eq(d.output_type, GGML_TYPE_I32, "output_type（命中 base_lm 前缀仍透传）");
        c.truth(d.policy_preserved && !d.quantized, "透传标志");
    }

    // ---- 583 项清单：名称唯一、计划、默认与 q8_0 两种基底的逐张量决策 ----
    c.begin("MANIFEST-00");
    const size_t count = voxcpm::testfixtures::kVoxcpm15DistillManifestCount;
    std::set<std::string> unique;
    for (size_t i = 0; i < count; ++i) {
        unique.insert(voxcpm::testfixtures::kVoxcpm15DistillManifest[i].name);
    }
    c.eq(static_cast<int64_t>(unique.size()), static_cast<int64_t>(count), "清单名称唯一");
    c.eq(static_cast<int64_t>(count), 583, "清单张量总数");

    ManifestModel model = voxcpm::testfw::load_manifest();
    c.eq(model.plan.max_base_layer, 23, "plan base_lm.layers. 最大块号");

    c.begin("MANIFEST-01 默认 q4_0 逐张量");
    QuantizeOptions options;
    std::vector<TensorDecision> decisions = voxcpm::testfw::decide_all(model, options, no_prefixes);
    std::vector<std::string> bad = voxcpm::testfw::mismatches(model, decisions, nullptr);
    c.check(bad.empty(), "与清单不一致的张量", "无", voxcpm::testfw::join_names(bad));
    TypeHistogram hist;
    int64_t quantized = 0, policy = 0, shape = 0;
    for (size_t i = 0; i < model.size(); ++i) {
        hist.add(decisions[i].output_type);
        quantized += decisions[i].quantized;
        policy += decisions[i].policy_preserved;
        shape += decisions[i].shape_preserved;
        // 输出元信息：不触发 VOXCPM_ASSERT（行宽整除块大小），字节数 = 行大小 × 行数
        c.subject(model.entry(i).name);
        const ggml_tensor meta = voxcpm::tensor_layout::make_output_tensor_metadata(
            model.tensors[i], decisions[i].output_type, decisions[i].output_layout);
        const int64_t rows =
            voxcpm::tensor_layout::layout_nelements(decisions[i].output_layout) / decisions[i].output_layout.ne[0];
        c.eq(static_cast<int64_t>(ggml_nbytes(&meta)),
             static_cast<int64_t>(ggml_row_size(decisions[i].output_type, decisions[i].output_layout.ne[0])) * rows,
             "输出字节数");
    }
    c.subject("");
    c.truth(hist.equals(16, 313, 254), "默认直方图 16/313/254，实得 " + hist.str());
    c.eq(quantized, 329, "quantized 计数");
    c.eq(policy, 254, "policy_preserved 计数");
    c.eq(shape, 0, "shape_preserved 计数");

    c.begin("MANIFEST-02 q8_0 基底逐张量");
    QuantizeOptions options_q8;
    options_q8.file_type = T_Q8;
    std::vector<TensorDecision> decisions_q8 = voxcpm::testfw::decide_all(model, options_q8, no_prefixes);
    // q8_0 基底：Q4_0 → Q8_0（普通卷积升级），其余类型与布局不变
    std::vector<ggml_type> expected_q8;
    expected_q8.reserve(model.size());
    for (size_t i = 0; i < model.size(); ++i) {
        expected_q8.push_back(model.entry(i).expected_type == Q4 ? Q8 : model.entry(i).expected_type);
    }
    bad = voxcpm::testfw::mismatches(model, decisions_q8, &expected_q8);
    c.check(bad.empty(), "q8_0 与推算不一致的张量", "无", voxcpm::testfw::join_names(bad));
    TypeHistogram hist_q8;
    for (const TensorDecision& d : decisions_q8) {
        hist_q8.add(d.output_type);
    }
    c.truth(hist_q8.equals(0, 329, 254), "q8_0 直方图 0/329/254，实得 " + hist_q8.str());

    // ---- 反例自检：互换第 0/1 层 gate_proj 的期望类型，直方图不变但须报出两个名字 ----
    c.begin("COUNTEREX");
    std::vector<ggml_type> swapped;
    swapped.reserve(model.size());
    const char* name_a = "dit.decoder.layers.0.mlp.gate_proj.weight";
    const char* name_b = "dit.decoder.layers.1.mlp.gate_proj.weight";
    int seen = 0;
    for (size_t i = 0; i < model.size(); ++i) {
        ggml_type t = model.entry(i).expected_type;
        if (std::string(model.entry(i).name) == name_a || std::string(model.entry(i).name) == name_b) {
            t = (t == Q8) ? F16 : Q8;
            ++seen;
        }
        swapped.push_back(t);
    }
    c.eq(seen, 2, "反例命中两个张量");
    bad = voxcpm::testfw::mismatches(model, decisions, &swapped);
    std::sort(bad.begin(), bad.end());
    c.eq(bad, std::vector<std::string>{name_a, name_b}, "反例应恰好报出两个名字");

    return c.exit_code();
}
