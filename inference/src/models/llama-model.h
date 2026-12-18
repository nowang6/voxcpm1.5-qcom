/**
 * @file llama-model.h
 * @brief 精简版 llama.cpp src/llama-model.h —— 仅 MiniCPM4/Granite 稠密层子集
 *
 * 从 ~/code/llama.cpp 裁剪：
 * - 去掉 llama_model_base 继承体系 / llama_model_loader / vocab / memory /
 *   cparams 依赖：权重装载由 llm_tensor_loader（llama-model-loader.h）经
 *   load_arch_hparams/load_arch_tensors 两个虚函数完成（与 upstream 同名），
 *   图的构建由 arch 类经 build_arch_graph 完成
 * - llama_layer 只保留 MiniCPM4 稠密 decoder 用到的槽位
 * - get_rope_factors 移植 llama-model.cpp：按 n_ctx_seq 与 n_ctx_orig_yarn
 *   比较选 long/short 因子（longrope）；rope_freqs 非空时优先（非 longrope 路径）
 */

#ifndef VOXCPM_LLAMA_MODEL_H
#define VOXCPM_LLAMA_MODEL_H

#include <cstdint>
#include <vector>

#include "llama-arch.h"
#include "llama-hparams.h"

struct ggml_tensor;

namespace voxcpm {

class llm_tensor_loader;

struct llama_layer {
    // normalization
    ggml_tensor* attn_norm = nullptr;
    ggml_tensor* ffn_norm = nullptr;

    // attention
    ggml_tensor* wq = nullptr;
    ggml_tensor* wk = nullptr;
    ggml_tensor* wv = nullptr;
    ggml_tensor* wo = nullptr;

    // ff
    ggml_tensor* ffn_gate = nullptr;  // w1
    ggml_tensor* ffn_down = nullptr;  // w2
    ggml_tensor* ffn_up = nullptr;    // w3

    // long rope factors / yarn rope factors
    ggml_tensor* rope_long = nullptr;
    ggml_tensor* rope_short = nullptr;
    ggml_tensor* rope_freqs = nullptr;
};

struct llama_model {
    llm_type type = LLM_TYPE_UNKNOWN;
    llm_arch arch = LLM_ARCH_UNKNOWN;

    llama_hparams hparams;

    ggml_tensor* tok_embd = nullptr;

    ggml_tensor* output_norm = nullptr;
    ggml_tensor* output = nullptr;

    std::vector<llama_layer> layers;

    // 与 llama.cpp llama_model::get_rope_factors 同逻辑：
    // n_ctx_seq > n_ctx_orig_yarn 用 long 因子，否则 short
    ggml_tensor* get_rope_factors(uint32_t n_ctx_seq, int il) const {
        if (layers[il].rope_freqs != nullptr) {
            return layers[il].rope_freqs;
        }
        if (n_ctx_seq > hparams.n_ctx_orig_yarn) {
            return layers[il].rope_long;
        }
        return layers[il].rope_short;
    }

    // 装载分两步（与 upstream 同名同形）：
    //   load_arch_hparams：arch 专有 KV（rms_eps、mup 缩放三元组）
    //   load_arch_tensors：按 LLM_TN 命名从 weight store 取张量指针
    // 通用 hparams（层数/维度/rope）由调用方（BaseLMModel）先经
    // load_hparams(llm_tensor_loader&) 填充（对应 upstream llama-model.cpp
    // 的通用键读取段）
    bool load_hparams(llm_tensor_loader& ml);

    virtual void load_arch_hparams(llm_tensor_loader& ml) = 0;
    virtual void load_arch_tensors(llm_tensor_loader& ml) = 0;

    virtual ~llama_model() = default;
};

}  // namespace voxcpm

#endif  // VOXCPM_LLAMA_MODEL_H
