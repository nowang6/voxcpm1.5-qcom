/**
 * @file seq-qc.cpp
 * @brief 阶段⑤' Prefill 影子权重派生实现（见 seq-qc.h 文档）
 */

#include "voxcpm/seq-qc.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "ggml-cpu.h"
#include "voxcpm/backend.h"
#include "voxcpm/dit-requantize.h"

namespace voxcpm {

ggml_type seq_qc_target_type_for_source(ggml_type src_type, bool prefer_q4) {
    if (src_type == GGML_TYPE_Q4_0) return GGML_TYPE_Q4_0;
    return prefer_q4 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0;
}

namespace {

// 槽位剔除日志（恒返回 true，配 remove_if 使用）
bool log_skip(const char* tag, const SeqQCSlot& s, const char* why) {
    std::fprintf(stderr, "[%s] QC %s L%d %s 跳过（%s）\n", tag, s.proj, s.layer, ggml_get_name(s.src), why);
    return true;
}

// =============================================================================
// 三步法共享实现（LM base/res、DiT CPU REPACK 共用的唯一派生路径）
// =============================================================================
SeqQCResult derive_seq_shadow_impl(VoxCPMBackend& backend, bool q4, const std::string& scope, const std::string& layers,
                                   const char* tag, std::vector<SeqQCSlot>& slots, ggml_context** out_ctx,
                                   ggml_backend_buffer_t* out_buffer) {
    SeqQCResult result;

    // ---- buft 选择与前置守卫 ----
    ggml_backend_buffer_type_t buft = nullptr;
    if (!ggml_cpu_has_matmul_int8()) {
        std::fprintf(stderr,
                     "[%s] QC=cpu：需要 I8MM 编译期支持"
                     "（GGML_CPU_ARM_ARCH 含 +i8mm），影子派生跳过\n",
                     tag);
        return result;
    }
    buft = backend.cpu_repack_buffer_type();
    if (buft == nullptr) {
        std::fprintf(stderr, "[%s] QC=cpu：无 CPU REPACK buft，跳过\n", tag);
        return result;
    }

    // ---- 槽位过滤：类型 / 形状约束 / scope / 层列表 ----
    // 约束同 REPACK kernel：块 32 + ne[1]%4==0，不满足时
    // get_optimal_repack_type 返回 nullptr，必须提前剔除。
    // scope 分类用精确 strcmp（首字母分类会把 DiT 的 dt_mlp_* 误判进 mlp、
    // out_proj 误判进 attn），层列表走逗号锚定匹配（seq_qc_layer_selected，
    // 避免 "12" 误选层 1）。
    const bool attn_only = (scope == "attn");
    const bool mlp_only = (scope == "mlp");
    slots.erase(std::remove_if(slots.begin(), slots.end(),
                               [&](const SeqQCSlot& s) {
                                   if (s.src == nullptr || s.shadow == nullptr) return true;
                                   if (s.src->type != GGML_TYPE_Q4_0 && s.src->type != GGML_TYPE_Q8_0 &&
                                       s.src->type != GGML_TYPE_F16)
                                       return log_skip(tag, s, "非 Q4_0/Q8_0/F16");
                                   if (s.src->ne[0] % 32 != 0) return log_skip(tag, s, "ne[0] 非 32 倍数");
                                   if (s.src->ne[1] % 4 != 0) return log_skip(tag, s, "ne[1] 非 4 倍数");
                                   const bool is_attn =
                                       std::strcmp(s.proj, "q_proj") == 0 || std::strcmp(s.proj, "k_proj") == 0 ||
                                       std::strcmp(s.proj, "v_proj") == 0 || std::strcmp(s.proj, "o_proj") == 0;
                                   if (attn_only && !is_attn) return log_skip(tag, s, "scope=attn");
                                   if (mlp_only) {
                                       const bool is_mlp = std::strcmp(s.proj, "gate_proj") == 0 ||
                                                           std::strcmp(s.proj, "up_proj") == 0 ||
                                                           std::strcmp(s.proj, "down_proj") == 0;
                                       if (!is_mlp) return log_skip(tag, s, "scope=mlp");
                                   }
                                   if (!seq_qc_layer_selected(layers, s.layer)) return log_skip(tag, s, "层过滤");
                                   return false;
                               }),
                slots.end());
    if (slots.empty()) {
        std::fprintf(stderr, "[%s] QC：无待派生槽位\n", tag);
        return result;
    }

    // ---- 第一步：按槽位声明同形影子张量（Q4 源保留，Q8/F16 按 pass 派生）----
    *out_ctx = ggml_init({
        .mem_size = ggml_tensor_overhead() * (slots.size() + 4) + 4096,
        .mem_buffer = nullptr,
        .no_alloc = true,
    });
    if (*out_ctx == nullptr) {
        std::fprintf(stderr, "[%s] QC：派生 ctx 初始化失败\n", tag);
        return result;
    }
    std::vector<ggml_tensor*> qw_list;
    qw_list.reserve(slots.size());
    for (const SeqQCSlot& s : slots) {
        const ggml_type target_type = seq_qc_target_type_for_source(s.src->type, q4);
        ggml_tensor* qw = ggml_new_tensor_2d(*out_ctx, target_type, s.src->ne[0], s.src->ne[1]);
        ggml_set_name(qw, ggml_get_name(s.src));
        qw_list.push_back(qw);
    }

    // ---- 第二步：repack buft 整体分配 + USAGE_WEIGHTS（GEMM 正确性前提）----
    *out_buffer = ggml_backend_alloc_ctx_tensors_from_buft(*out_ctx, buft);
    if (*out_buffer == nullptr) {
        std::fprintf(stderr, "[%s] QC：repack buffer 分配失败（%s），跳过\n", tag, ggml_backend_buft_name(buft));
        ggml_free(*out_ctx);
        *out_ctx = nullptr;
        return result;
    }
    ggml_backend_buffer_set_usage(*out_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    result.buffer_ok = true;

    // ---- 第三步：灌源数据 + 回写影子槽位 ----
    // 转换矩阵（Q4 源在 Q8-preference pass 中也保留 Q4，不升格、不剔除）：
    // - Q4_0→Q4_0 / Q8_0→Q8_0：逐字节同布局直拷；
    // - F16→Q8_0 / F16→Q4_0：requantize（反量化→块级重量化）；
    // - Q8_0→Q4_0：重量化（GEMV 字节流减半）。
    // 源权重在 host CPU buffer（GGUF 常驻），tensor_set 到 repack buft 时自动
    // 完成 repack（CPU 侧 q8_0_4x8 / q4_0 repack）
    int q4_copy = 0, q8_copy = 0, q8_to_q4 = 0, f16_to_q4 = 0, f16_to_q8 = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
        const SeqQCSlot& s = slots[i];
        ggml_tensor* qw = qw_list[i];
        const ggml_type target_type = seq_qc_target_type_for_source(s.src->type, q4);
        std::vector<uint8_t> bytes;
        bool conv_ok = true;
        if (s.src->type == target_type) {
            if (static_cast<size_t>(ggml_nbytes(s.src)) != static_cast<size_t>(ggml_nbytes(qw))) {
                std::fprintf(stderr, "[%s] QC %s 字节数不匹配，跳过\n", tag, s.proj);
                ++result.skipped;
                continue;
            }
            const uint8_t* p = static_cast<const uint8_t*>(s.src->data);
            bytes.assign(p, p + ggml_nbytes(s.src));
        } else if (s.src->type == GGML_TYPE_F16 && target_type == GGML_TYPE_Q8_0) {
            conv_ok = requantize_f16_to_q8_0(s.src, bytes);
        } else if (s.src->type == GGML_TYPE_F16 && target_type == GGML_TYPE_Q4_0) {
            conv_ok = requantize_f16_to_q4_0(s.src, bytes);
        } else if (s.src->type == GGML_TYPE_Q8_0 && target_type == GGML_TYPE_Q4_0) {
            conv_ok = requantize_q8_0_to_q4_0(s.src, bytes);
        } else {
            conv_ok = false;  // 不支持 Q4→Q8 或其他未定义组合
        }
        if (!conv_ok || bytes.size() != static_cast<size_t>(ggml_nbytes(qw))) {
            std::fprintf(stderr, "[%s] QC %s 派生失败/字节数不匹配（%s→%s），跳过\n", tag, s.proj,
                         ggml_type_name(s.src->type), ggml_type_name(target_type));
            ++result.skipped;
            continue;
        }
        backend.tensor_set(qw, bytes.data(), 0, bytes.size());
        *s.shadow = qw;
        ++result.derived;
        if (s.src->type == target_type) {
            if (target_type == GGML_TYPE_Q4_0) ++q4_copy;
            if (target_type == GGML_TYPE_Q8_0) ++q8_copy;
        } else if (s.src->type == GGML_TYPE_Q8_0) {
            ++q8_to_q4;
        } else if (target_type == GGML_TYPE_Q4_0) {
            ++f16_to_q4;
        } else {
            ++f16_to_q8;
        }
    }

    std::fprintf(stderr,
                 "[%s] QC 影子派生（request=%s scope=%s）：成功=%d 跳过=%d "
                 "q4_copy=%d q8_copy=%d q8_to_q4=%d f16_to_q4=%d f16_to_q8=%d buft=%s\n",
                 tag, q4 ? "cpu_q4" : "cpu_q8", scope.c_str(), result.derived, result.skipped, q4_copy, q8_copy,
                 q8_to_q4, f16_to_q4, f16_to_q8, ggml_backend_buft_name(buft));
    return result;
}

}  // namespace

// =============================================================================
// env 解析
// =============================================================================

bool seq_qc_layer_selected(const std::string& layers, int layer) {
    if (layers.empty() || layer < 0) return true;  // 空列表 / 顶层槽位恒保留
    const std::string haystack = "," + layers + ",";
    const std::string needle = "," + std::to_string(layer) + ",";
    return haystack.find(needle) != std::string::npos;
}

SeqQCSpec seq_qc_spec_from_env() {
    SeqQCSpec spec;
    const char* qc = std::getenv("VOXCPM_PREFILL_QC");
    if (qc == nullptr || qc[0] == '\0' || std::strcmp(qc, "off") == 0) {
        return spec;  // 默认 off：现网行为
    }
    if (std::strcmp(qc, "cpu_q8") == 0) {
        spec.enable = true;
    } else {
        std::fprintf(stderr, "[SeqQC] VOXCPM_PREFILL_QC=%s 无效（off/cpu_q8），忽略\n", qc);
        return spec;
    }
    if (const char* scope = std::getenv("VOXCPM_PREFILL_QC_SCOPE")) {
        if (scope[0] != '\0') spec.scope = scope;
    }
    if (const char* layers = std::getenv("VOXCPM_PREFILL_QC_LAYERS")) {
        if (layers[0] != '\0') spec.layers = layers;
    }
    return spec;
}

LMQCSpec lm_qc_spec_from_env() {
    LMQCSpec spec;
    const char* qc = std::getenv("VOXCPM_LM_QC");
    if (qc != nullptr && std::strcmp(qc, "off") == 0) {
        spec.enable = false;
        return spec;
    }
    spec.enable = true;
    spec.q4 = true;
    const bool explicit_qc = (qc != nullptr && qc[0] != '\0');
    if (explicit_qc) {
        if (std::strcmp(qc, "cpu_q8") == 0) {
            spec.q4 = false;
        } else if (std::strcmp(qc, "cpu_q4") != 0) {
            std::fprintf(stderr,
                         "[SeqQC] VOXCPM_LM_QC=%s 无效（off/cpu_q4/cpu_q8），"
                         "忽略按默认 cpu_q4\n",
                         qc);
        }
    }
    if (const char* scope = std::getenv("VOXCPM_LM_QC_SCOPE")) {
        if (scope[0] != '\0') spec.scope = scope;
    }
    if (const char* layers = std::getenv("VOXCPM_LM_QC_LAYERS")) {
        if (layers[0] != '\0') spec.layers = layers;
    }
    return spec;
}

bool seq_qc_model_participates(const std::string& scope, const char* model_role) {
    const bool is_enc = std::strcmp(model_role, "enc") == 0;
    if (scope == "enc") return is_enc;
    if (scope == "no_enc") return !is_enc;
    return !is_enc;  // all / attn / mlp → 仅 lm 模型（enc 不参与）
}

// =============================================================================
// 三步法派生（薄封装：共享实现见文件头匿名 namespace）
// =============================================================================

SeqQCResult derive_seq_q8_0_shadow(VoxCPMBackend& backend, const std::string& scope, const std::string& layers,
                                   const char* tag, std::vector<SeqQCSlot>& slots, ggml_context** out_ctx,
                                   ggml_backend_buffer_t* out_buffer) {
    return derive_seq_shadow_impl(backend, /*q4=*/false, scope, layers, tag, slots, out_ctx, out_buffer);
}

SeqQCResult derive_seq_q4_0_shadow(VoxCPMBackend& backend, const std::string& scope, const std::string& layers,
                                   const char* tag, std::vector<SeqQCSlot>& slots, ggml_context** out_ctx,
                                   ggml_backend_buffer_t* out_buffer) {
    return derive_seq_shadow_impl(backend, /*q4=*/true, scope, layers, tag, slots, out_ctx, out_buffer);
}
}  // namespace voxcpm
