// =============================================================================
// manifest_model.h —— 把静态清单装进 ggml/gguf 元信息上下文，供策略类测试复用
//
// 只构造元信息（无数据）：名称、输入类型、形状与真实模型一致，不读取模型文件。
// =============================================================================

#ifndef VOXCPM_QUANT_MANIFEST_MODEL_H
#define VOXCPM_QUANT_MANIFEST_MODEL_H

#include <string>
#include <vector>

#include "quant_policy.h"
#include "test_common.h"
#include "voxcpm15_distill_manifest.h"

namespace voxcpm {
namespace testfw {

struct ManifestModel {
    TensorFactory factory;
    std::vector<ggml_tensor*> tensors;  // 与清单一一对应，无数据
    UniqueGGUFContext gguf{gguf_init_empty()};
    tensor_layout::QuantizationPlan plan;

    size_t size() const {
        return tensors.size();
    }
    const testfixtures::ManifestEntry& entry(size_t i) const {
        return testfixtures::kVoxcpm15DistillManifest[i];
    }
};

// 按清单构造张量与 gguf 上下文（名称唯一由 gguf_add_tensor 保证），并建立量化计划
inline ManifestModel load_manifest() {
    ManifestModel model;
    for (size_t i = 0; i < testfixtures::kVoxcpm15DistillManifestCount; ++i) {
        const auto& e = testfixtures::kVoxcpm15DistillManifest[i];
        ggml_tensor* tensor = model.factory.make(e.input_type, e.ne, e.n_dims);
        ggml_set_name(tensor, e.name);
        model.tensors.push_back(tensor);
        gguf_add_tensor(model.gguf.get(), tensor);
    }
    model.plan = tensor_layout::build_quantization_plan(model.gguf.get());
    return model;
}

// 对全部清单项跑 decide_tensor
inline std::vector<quant_policy::TensorDecision> decide_all(const ManifestModel& model,
                                                            const quant_policy::QuantizeOptions& options,
                                                            const std::vector<std::string>& f16_prefixes) {
    std::vector<quant_policy::TensorDecision> decisions;
    decisions.reserve(model.size());
    for (size_t i = 0; i < model.size(); ++i) {
        decisions.push_back(quant_policy::decide_tensor(model.tensors[i], model.entry(i).name, options, f16_prefixes));
    }
    return decisions;
}

// 类型或布局与清单不一致的张量名（两者都错只报一次）。expected_types 非空时
// 用它覆盖清单的期望类型（反例自检用）
inline std::vector<std::string> mismatches(const ManifestModel& model,
                                           const std::vector<quant_policy::TensorDecision>& decisions,
                                           const std::vector<ggml_type>* expected_types) {
    std::vector<std::string> bad;
    for (size_t i = 0; i < model.size(); ++i) {
        const auto& e = model.entry(i);
        const ggml_type expected_type = expected_types ? (*expected_types)[i] : e.expected_type;
        tensor_layout::TensorLayout expected_layout;
        expected_layout.n_dims = e.expected_n_dims;
        for (int k = 0; k < GGML_MAX_DIMS; ++k) {
            expected_layout.ne[static_cast<size_t>(k)] = e.expected_ne[k];
        }
        if (decisions[i].output_type != expected_type || decisions[i].output_layout.n_dims != expected_layout.n_dims ||
            decisions[i].output_layout.ne != expected_layout.ne) {
            bad.emplace_back(e.name);
        }
    }
    return bad;
}

}  // namespace testfw
}  // namespace voxcpm

#endif  // VOXCPM_QUANT_MANIFEST_MODEL_H
