/**
 * @file minicpm.cpp
 * @brief 精简版 llama.cpp src/models/minicpm.cpp —— LLM_ARCH_MINICPM
 *        （MiniCPM4：granite graph + longrope）
 *
 * 与 upstream 的差异：
 * - mup 缩放三元组默认 0 = 关闭（本 checkpoint use_mup=False；upstream 默认
 *   embedding_scale=12 / residual_scale=1.4/√n_layer / logit_scale=256/n_embd，
 *   见 models.h 头注释）
 * - rope 因子：upstream 从 GGUF 张量 blk.N.rope_factors_{long,short}.weight 读；
 *   本项目 unified GGUF 是 KV 数组 voxcpm_lm_config_rope_{long,short}_factor，
 *   由持有方（BaseLMModel）建派生张量后回填 layer.rope_long/rope_short，
 *   本文件只按 longrope 分支持有槽位
 * - 无 bias / MoE / deepstack 分支（稠密 MiniCPM4-0.5B）
 */

#include <cmath>

#include "llama-arch.h"
#include "models.h"

namespace voxcpm {

void llama_model_minicpm::load_arch_hparams(llm_tensor_loader& ml) {
    // rms_eps 必填（unified GGUF 有 voxcpm_lm_config_rms_norm_eps）
    ml.get_key(LLM_KV::ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    // mup 缩放三元组：可选，键缺省保持 0 = 不缩放（use_mup=False 口径；
    // 与 upstream 默认值不同是有意的，见文件头注释）
    ml.get_key(LLM_KV::EMBEDDING_SCALE, hparams.f_embedding_scale, /*required=*/false);
    ml.get_key(LLM_KV::RESIDUAL_SCALE, hparams.f_residual_scale, /*required=*/false);
    ml.get_key(LLM_KV::LOGIT_SCALE, hparams.f_logit_scale, /*required=*/false);
    ml.get_key(LLM_KV::ATTENTION_SCALE, hparams.f_attention_scale, /*required=*/false);

    switch (hparams.n_layer) {
        case 24:
            type = LLM_TYPE_0_5B;
            break;  // MiniCPM4-0.5B（本项目目标）
        case 52:
            type = LLM_TYPE_1B;
            break;
        case 40:
            type = LLM_TYPE_2B;
            break;
        default:
            type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_minicpm::load_arch_tensors(llm_tensor_loader& ml) {
    const LLM_TN tn(arch);

    // tok_embd：TTS 单步/全序列输入都是声学/FSQ 嵌入（不走 token 查表），
    // 可选
    tok_embd = ml.get_tensor(tn.token_embd(), /*required=*/false);

    // output_norm 必填；output（lm_head）可选（TTS 无 lm_head，logits 头
    // 在 facade 的 FSQ/stop）
    output_norm = ml.get_tensor(tn.output_norm());
    output = ml.get_tensor(tn.output(), /*required=*/false);

    layers.assign(hparams.n_layer, llama_layer{});
    for (uint32_t i = 0; i < hparams.n_layer; ++i) {
        auto& layer = layers[i];

        layer.attn_norm = ml.get_tensor(tn.attn_norm(i));
        layer.wq = ml.get_tensor(tn.attn_q(i));
        layer.wk = ml.get_tensor(tn.attn_k(i));
        layer.wv = ml.get_tensor(tn.attn_v(i));
        layer.wo = ml.get_tensor(tn.attn_out(i));

        layer.ffn_norm = ml.get_tensor(tn.ffn_norm(i));
        layer.ffn_gate = ml.get_tensor(tn.ffn_gate(i));
        layer.ffn_up = ml.get_tensor(tn.ffn_up(i));
        layer.ffn_down = ml.get_tensor(tn.ffn_down(i));

        // rope 因子槽位：longrope 时持有 long/short 两个槽位（数据由持有方
        // 从 KV 数组建派生张量后回填）；rope_freqs 留给非 longrope 路径
        if (hparams.rope_scaling_type_train == LLAMA_ROPE_SCALING_TYPE_LONGROPE) {
            layer.rope_long = nullptr;   // 回填：rope_long_factor 派生张量
            layer.rope_short = nullptr;  // 回填：rope_short_factor 派生张量
        } else {
            layer.rope_freqs = nullptr;
        }
    }
}

}  // namespace voxcpm
