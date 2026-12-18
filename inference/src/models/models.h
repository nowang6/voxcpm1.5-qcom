/**
 * @file models.h
 * @brief 精简版 llama.cpp src/models/models.h —— arch 模型类注册
 *
 * upstream 在此集中声明全部 arch 模型类；本项目只保留 MiniCPM4
 * （LLM_ARCH_MINICPM，graph 复用 llama_model_granite，见 llama-graph.h）。
 */

#ifndef VOXCPM_MODELS_H
#define VOXCPM_MODELS_H

#include "llama-model-loader.h"
#include "llama-model.h"

namespace voxcpm {

class llama_model_minicpm : public llama_model {
   public:
    // arch 专有 hparams：rms_eps + mup 缩放三元组（本 checkpoint use_mup=False，
    // 键缺省 = 全 0 不缩放；upstream 默认 residual_scale=1.4/√n_layer 不适用，
    // 差异是有意的，见 llama-hparams.h）
    void load_arch_hparams(llm_tensor_loader& ml) override;

    // arch 专有张量：tok_embd（可选）/ output_norm / output（lm_head，可选）/
    // 各层 attn/ffn 权重；rope 因子是 KV 数组（非张量），由持有方建派生张量
    // 后回填 layer.rope_long/rope_short/rope_freqs
    void load_arch_tensors(llm_tensor_loader& ml) override;
};

}  // namespace voxcpm

#endif  // VOXCPM_MODELS_H
