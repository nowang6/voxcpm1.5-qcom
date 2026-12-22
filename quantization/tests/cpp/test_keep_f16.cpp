// =============================================================================
// test_keep_f16 —— --keep-f16 分组：解析、保护范围、顺序无关、拒绝非法组与直方图
//
// 分组只把原本 Q8_0 的矩阵改为 F16（Q4_0 不动）。对 583 项清单跑 decide_tensor
// 得到的直方图须与 预期表逐项相等；逐张量核对 base-0/base-23 边界、
// base-2 不影响第 20～23 层、组顺序无关。CLI 层的"重复 --keep-f16"与 q8_0 冲突在集成测试覆盖。
// =============================================================================

#include <array>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "manifest_model.h"
#include "quant_policy.h"
#include "test_common.h"

namespace {

using voxcpm::quant_policy::QuantizeOptions;
using voxcpm::quant_policy::TensorDecision;
using voxcpm::testfw::Checker;
using voxcpm::testfw::ManifestModel;
using voxcpm::testfw::TensorFactory;
using voxcpm::testfw::TypeHistogram;

// 10 层候选的层号（CLI 逐个传入 base-N）
const std::string kLm10 = "base-3,base-7,base-9,base-13,base-16,base-18,base-19,base-20,base-21,base-23";

std::vector<TensorDecision> decide_groups(const ManifestModel& model, const QuantizeOptions& options,
                                          const std::string& groups) {
    return voxcpm::testfw::decide_all(model, options, voxcpm::quant_policy::f16_prefixes(groups, model.plan));
}

// 捕获 fn() 抛出的 std::exception 文案；未抛返回空串
template <typename Fn>
std::string catch_what(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

}  // namespace

int main() {
    Checker c("keep-f16");
    ManifestModel model = voxcpm::testfw::load_manifest();
    QuantizeOptions options;  // 默认 q4_0 基底

    // ---- 解析：组名 → 完整层前缀 ----
    c.begin("PARSE");
    c.subject("f16_prefixes");
    c.eq(voxcpm::quant_policy::f16_prefixes("", model.plan), std::vector<std::string>{}, "空串 → 空前缀表");
    c.eq(voxcpm::quant_policy::f16_prefixes("dit,fsq", model.plan), std::vector<std::string>{"dit.", "fsq_layer."},
         "dit,fsq");
    c.eq(voxcpm::quant_policy::f16_prefixes("enc-proj", model.plan), std::vector<std::string>{"enc_to_lm_proj."},
         "enc-proj");
    c.eq(voxcpm::quant_policy::f16_prefixes("base-2", model.plan), std::vector<std::string>{"base_lm.layers.2."},
         "base-2 用完整层前缀（第 2 层不会匹配第 20 层）");
    c.eq(voxcpm::quant_policy::f16_prefixes("fsq,dit,base-2", model.plan),
         std::vector<std::string>{"fsq_layer.", "dit.", "base_lm.layers.2."}, "按输入顺序保留");

    // ---- 直方图：每种分组对 583 项清单跑 decide_tensor ----
    const std::vector<std::pair<std::string, std::array<int64_t, 3>>> table = {
        {"", {16, 313, 254}},         {"dit", {16, 292, 275}},          {"fsq", {16, 311, 256}},
        {"enc-proj", {16, 312, 255}}, {"base-23", {16, 306, 261}},      {"base-0-v,base-23-gate", {16, 311, 256}},
        {"dit,fsq", {16, 290, 277}},  {"fsq," + kLm10, {16, 241, 326}}, {"dit,fsq," + kLm10, {16, 220, 347}},
    };
    for (const auto& [groups, expected] : table) {
        c.begin("HIST");
        c.subject(std::string("--keep-f16 ") + (groups.empty() ? "<none>" : groups));
        TypeHistogram hist;
        for (const TensorDecision& d : decide_groups(model, options, groups)) {
            hist.add(d.output_type);
        }
        c.truth(hist.equals(expected[0], expected[1], expected[2]),
                "直方图应为 " + std::to_string(expected[0]) + "/" + std::to_string(expected[1]) + "/" +
                    std::to_string(expected[2]) + "，实得 " + hist.str());
    }

    // ---- 边界：base-0 / base-23 恰好改 7 个；base-2 不影响第 20～23 层 ----
    const std::vector<TensorDecision> base = voxcpm::testfw::decide_all(model, options, {});
    auto changed_names = [&](const std::string& groups) {
        std::vector<std::string> changed;
        const std::vector<TensorDecision> ds = decide_groups(model, options, groups);
        for (size_t i = 0; i < model.size(); ++i) {
            if (ds[i].output_type != base[i].output_type) {
                changed.emplace_back(model.entry(i).name);
            }
        }
        return changed;
    };
    for (const std::string layer : {"0", "23"}) {
        c.begin("BOUND");
        const std::string groups = "base-" + layer;
        c.subject("--keep-f16 " + groups);
        const std::vector<std::string> changed = changed_names(groups);
        c.eq(static_cast<int64_t>(changed.size()), 7, "恰好 7 个矩阵变为 F16");
        std::set<std::string> expect;
        const std::string prefix = "base_lm.layers." + layer + ".";
        for (const char* p : {"q", "k", "v", "o"}) {
            expect.insert(prefix + "self_attn." + p + "_proj.weight");
        }
        for (const char* p : {"gate", "up", "down"}) {
            expect.insert(prefix + "mlp." + p + "_proj.weight");
        }
        c.truth(std::set<std::string>(changed.begin(), changed.end()) == expect, "应恰为该层 7 个投影矩阵");
        for (const auto& projection : {"q", "k", "v", "o", "gate", "up", "down"}) {
            const std::string part = std::string(projection).size() == 1 ? "self_attn." : "mlp.";
            c.eq(changed_names(groups + "-" + projection),
                 std::vector<std::string>{prefix + part + projection + "_proj.weight"}, "只改变指定投影");
        }
    }
    {
        c.begin("BOUND");
        c.subject("--keep-f16 base-2");
        const std::vector<std::string> changed = changed_names("base-2");
        int64_t outside = 0;
        for (const std::string& n : changed) {
            outside += n.rfind("base_lm.layers.2.", 0) != 0;
        }
        c.eq(static_cast<int64_t>(changed.size()), 7, "恰好 7 个矩阵变为 F16");
        c.eq(outside, 0, "第 20～23 层及其他张量不受影响");
    }

    // ---- 顺序无关：逐张量 output_type 相同 ----
    c.begin("ORDER");
    c.subject("fsq,dit,base-2 vs base-2,fsq,dit");
    {
        const std::vector<TensorDecision> a = decide_groups(model, options, "fsq,dit,base-2");
        const std::vector<TensorDecision> b = decide_groups(model, options, "base-2,fsq,dit");
        int64_t diff = 0;
        for (size_t i = 0; i < model.size(); ++i) {
            diff += a[i].output_type != b[i].output_type;
        }
        c.eq(diff, 0, "组顺序不同时逐张量类型相同");
    }

    // ---- 拒绝非法组（f16_prefixes 抛 std::runtime_error，文案与 CLI 一致） ----
    struct Reject {
        const char* groups;
        const char* message;
    };
    const std::vector<Reject> rejects = {
        {"base-3-foo", "invalid --keep-f16 group: base-3-foo"},
        {"base-3,base-3-q", "overlapping --keep-f16 group: base-3-q"},
        {"base-3-up,base-3", "overlapping --keep-f16 group: base-3"},
        {"base-24", "invalid --keep-f16 group: base-24"},
        {"base--1", "invalid --keep-f16 group: base--1"},
        {"base-02", "invalid --keep-f16 group: base-02"},
        {"base-+3", "invalid --keep-f16 group: base-+3"},
        {"base-3x", "invalid --keep-f16 group: base-3x"},
        {"base-", "invalid --keep-f16 group: base-"},
        {"dit,dit", "duplicate --keep-f16 group: dit"},
        {"foo", "unknown --keep-f16 group: foo"},
        {"dit,,fsq", "unknown --keep-f16 group: "},
    };
    for (const Reject& r : rejects) {
        c.begin("REJECT");
        c.subject(std::string("--keep-f16 ") + r.groups);
        const std::string what = catch_what([&] { voxcpm::quant_policy::f16_prefixes(r.groups, model.plan); });
        c.check(what == r.message, "错误文案", r.message, what);
    }

    // ---- 保护范围细节：只改 Q8_0 ----
    c.begin("SCOPE");
    {
        TensorFactory factory;
        ggml_tensor* dit_mlp1 = factory.make(GGML_TYPE_F16, {1024, 4096});
        const std::vector<std::string> dit = voxcpm::quant_policy::f16_prefixes("dit", model.plan);
        c.subject("dit.decoder.layers.1.mlp.gate_proj.weight --keep-f16 dit");
        const TensorDecision d =
            voxcpm::quant_policy::decide_tensor(dit_mlp1, "dit.decoder.layers.1.mlp.gate_proj.weight", options, dit);
        c.eq(d.output_type, GGML_TYPE_F16, "dit 组把层 1 MLP 恢复为 F16");
        c.truth(!d.quantized && d.policy_preserved && !d.shape_preserved, "恢复的 F16 记入策略保留而非量化");
    }

    return c.exit_code();
}
