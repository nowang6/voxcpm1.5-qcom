/**
 * @file seq-qc.h
 * @brief 阶段⑤' Prefill 全序列影子权重派生（QC 快捷开关，base/res/enc 共用）
 *
 * 依据 2026-09 SM6650 设备实测：
 * - prefill GEMM 主路径 = CPU REPACK I8MM（q8_0_4x8，全形状 3-6× vs plain，
 *   T_proj ≈ 623ms）。
 * - 影子集（shadow weights）机制：派生副本只服务 forward_seq（prefill 全序列），
 *   forward_step（AR 单步 decode）恒用原权重指针 / step 影子集，两者互不影响。
 *
 * 环境变量（照 VOXCPM_DIT_QC 风格，全默认关闭 = 现网行为）：
 *   VOXCPM_PREFILL_QC       = off | cpu_q8                （默认 off）
 *   VOXCPM_PREFILL_QC_SCOPE = all | attn | mlp | enc | no_enc（默认 all）
 *   VOXCPM_PREFILL_QC_LAYERS= 0,1,7                  （层过滤，A/B 定位）
 *
 * 派生三步法（unified-cfm.cpp 同款）：声明同形 Q8_0 → repack buft 整体
 * alloc + USAGE_WEIGHTS → tensor_set 灌源数据（Q8_0→Q8_0 逐字节同布局，
 * set_tensor 自动触发 repack：CPU 侧 q8_0_4x8）→ 回写影子槽位。
 */

#ifndef VOXCPM_SEQ_QC_H
#define VOXCPM_SEQ_QC_H

#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"

namespace voxcpm {

class VoxCPMBackend;

// 单个待派生槽位：源权重（Q4_0/Q8_0/F16）→ 影子结构体里的指针槽
struct SeqQCSlot {
    const char* proj;      // q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj/in_proj 等
    int layer;             // 层号；-1 = 顶层（enc_to_lm 等）
    ggml_tensor* src;      // 源 Q4_0/Q8_0/F16 权重（GGUF 常驻）
    ggml_tensor** shadow;  // 影子槽位（派生成功后回写）
};

// env 解析结果
struct SeqQCSpec {
    bool enable = false;        // VOXCPM_PREFILL_QC ∈ {cpu_q8}
    std::string scope = "all";  // all | attn | mlp | enc | no_enc
    std::string layers;         // 逗号层列表（空 = 不过滤）
};

/** 读 VOXCPM_PREFILL_QC* 环境变量（缺省 off） */
SeqQCSpec seq_qc_spec_from_env();

// LM decode QC（forward_step 影子集）env 解析结果
struct LMQCSpec {
    bool enable = true;         // 默认启用（cpu_q4 + mlp，2026-09-20 验收）
    bool q4 = true;             // true = Q8_0→Q4_0 重量化；false = Q8_0 直拷 repack
    std::string scope = "mlp";  // all | attn | mlp（槽位级过滤；默认 mlp，
                                //  attention/KV 保持 Q8_0 精确，Q4 噪声由
                                //  FSQ 网格吸收，见 seq-qc.cpp 默认值注）
    std::string layers;         // 逗号层列表（空 = 不过滤）
};

/**
 * 读 VOXCPM_LM_QC* 环境变量（缺省 = cpu_q4 启用，显式 VOXCPM_LM_QC=off 关闭）。
 *   VOXCPM_LM_QC        = off | cpu_q4 | cpu_q8（默认 cpu_q4）
 *   VOXCPM_LM_QC_SCOPE  = all | attn | mlp            （默认 mlp）
 *   VOXCPM_LM_QC_LAYERS = 0,1,7                        （层过滤，A/B 定位）
 * 依据 2026-09-19 冷缓存校准 + 2026-09-20 上板验收：lm(③④) 1.12×、frame0 mu cos
 * 与 Q8 逐位一致、stop 结构门槛保持（scope=all 更快但 frame0 0.9964 跌破 0.999
 * 门槛，不采用）。
 */
LMQCSpec lm_qc_spec_from_env();

/**
 * @brief 模型是否参与派生（scope 对 lm / enc 两类模型的门）
 *
 * all    → lm + enc 都参与；attn/mlp → 仅 lm（槽位级再过滤）；enc → 仅 enc；
 * no_enc → 仅 lm。
 */
bool seq_qc_model_participates(const std::string& scope, const char* model_role);

struct SeqQCResult {
    int derived = 0;  // 成功派生并回写槽位数
    int skipped = 0;  // 形状/类型不满足被跳过数
    bool buffer_ok = false;
};

/**
 * @brief 逗号锚定的层列表匹配（避免子串误选：layers="12" 不再命中层 1）
 *
 * 判 "," + layers + "," 是否含 "," + layer + ","；layers 为空或 layer < 0
 *（顶层槽位）恒命中。LM/DiT 各条 QC 路径共用的唯一层过滤口径。
 */
bool seq_qc_layer_selected(const std::string& layers, int layer);

/**
 * @brief 决定单个源张量的影子类型（仅供 Q4_0/Q8_0/F16 源）
 *
 * 离线 Q4_0 始终保持 Q4_0，避免补集 Q8 pass 将其剔除或错误升格；Q8_0/F16
 * 按 prefer_q4 选择目标。声明影子张量和灌数据必须共用本函数，防止规则漂移。
 */
ggml_type seq_qc_target_type_for_source(ggml_type src_type, bool prefer_q4);

/**
 * @brief 三步法派生 Q8-preference 影子权重（幂等由调用方保证）
 *
 * 源类型接受 Q4_0/Q8_0/F16：Q4_0 原样直拷并 repack，Q8_0 逐字节直拷，
 * F16 运行时 requantize 为 Q8_0（见 dit-requantize.h）；其余类型跳过。
 *
 * @param backend    已初始化的 backend
 * @param scope      attn/mlp 槽位级过滤（lm 模型传 "all" 表示不过滤）
 * @param layers     逗号层列表过滤（空 = 不过滤；仅作用 layer>=0 槽位）
 * @param tag        日志前缀（BaseLM / ResidualLM / FeatEncoder）
 * @param slots      待派生槽位（会就地剔除不满足项）
 * @param out_ctx    派生 ctx（成功时非空，生命周期归调用方）
 * @param out_buffer 派生 buffer（成功时非空）
 */
SeqQCResult derive_seq_q8_0_shadow(VoxCPMBackend& backend, const std::string& scope, const std::string& layers,
                                   const char* tag, std::vector<SeqQCSlot>& slots, ggml_context** out_ctx,
                                   ggml_backend_buffer_t* out_buffer);

/**
 * @brief 三步法派生 Q4-preference 影子权重（LM decode q4_0_repk，仅 CPU REPACK）
 *
 * 与 derive_seq_q8_0_shadow 同构，差异：
 * - Q8_0/F16 源派生为 Q4_0（q8_0_4x8 → q4_0 repack kernel，GEMV 字节流减半）；
 * - 已是 Q4_0 的源保持 Q4_0 同型直拷，不做反量化或重复重量化；
 * - Q8_0→Q4_0 走 requantize_q8_0_to_q4_0，F16→Q4_0 走对应重量化。
 */
SeqQCResult derive_seq_q4_0_shadow(VoxCPMBackend& backend, const std::string& scope, const std::string& layers,
                                   const char* tag, std::vector<SeqQCSlot>& slots, ggml_context** out_ctx,
                                   ggml_backend_buffer_t* out_buffer);

}  // namespace voxcpm

#endif  // VOXCPM_SEQ_QC_H
