// =============================================================================
// quantize —— VoxCPM GGUF 模型离线量化工具（CLI 入口）
//
//
//   - AudioVAE 专属分支：encoder.fc_logvar / sr_cond embed / depthwise(7×1×C) /
//     transpose_conv 一律 F16；regular conv weight 走 base type。
//   - 通用保留组：1D / .bias / .alpha / *_norm.weight / stop.* / locenc.special_token。
//   - 通用升级：token_embd.weight、base_lm.embed_tokens.weight（阶段⑤' 显式
//     列出，词表查表误差直入 24 层）、proj.* / fsq.*、locdit.in_proj / out_proj
//     / cond_proj / time_mlp.* / delta_time_mlp.* 一律 Q8_0。embed_tokens Q4_K
//     为阶段⑩ 实验（--embed-q4-k）：裸量化块级健康但 prefill 主验收轨 8/14 项
//     超差 1.2~1.8×（与阶段⑥ q?k_mlp 同一放大机制，且单张量 enc_raw 3.72
//     劣于 90 张量 Q6_K 的 3.18），实测否决，在役维持 Q8_0。
//   - Transformer stack（blk. / locenc.blk. / locdit.blk.）
//     的 .attn_v.weight 与首末块 .ffn_down.weight 升精度（sensitive override）；
//     base_lm.layers.（MiniCPM 命名）对应后缀为 .self_attn.v_proj.weight /
//     .mlp.down_proj.weight。
//   - 阶段④ Residual LM（residual_lm.*）与 base_lm 同决策：全 Q8_0，不走敏感层升级
//     （模型级验证：q4_0 基底 + v_proj/首末 down 升级时 mu max|Δ|=0.134，
//     全 Q8_0 降至 2.2e-2，代价 +38.4 MiB）；lm_to_dit_proj / res_to_dit_proj
//
//   - UnifiedCFM DiT（dit.*，inference/ 项目命名）：SwiGLU MLP（layers 1..n-1
//     gate/up/down_proj）→ Q8_0（与端侧运行时 Q8_0 派生同算法）；其余
//     2D 线性层保留 F16（Q4/Q8 经激活离群值 + 10 步 ODE 放大，179 帧实测
//     mean max|Δ|≈0.1，F16 为 3e-3）；详见 choose_target_type 内注释。
//   - 3D 张量折叠：audio_vae 卷积核（regular conv + transpose_conv，避开
//     depthwise）行宽整除 32 时折叠；折叠失败时 audio_vae 卷积核兜底 F16，
//     其余原样保留。
//   - 转置卷积核（audio_vae.decoder.model.{N}.block.1.weight）→ Q8_0：3D
//     折叠为 2D [K*Cout, Cin]，与 inference/audio-vae.cpp 两条消费路径
//     （unfold_transpose_conv1d_weight / reorder_convt_weight_q8_0）对齐；
//     VoxCPM.cpp 的 F16 保护为保守策略（无实测否决），见
//     choose_audio_vae_target_type 内注释。
//
// CLI 为简化形态：支持 `--type q4_0|q8_0`（与 GGML_FTYPE_MOSTLY_Q4_0 / Q8_0
// 对应），以及阶段⑥ 实验混合模式 `--type q4k_mlp|q5k_mlp|q6k_mlp`：
// base_lm / residual_lm 的 MLP（.mlp.{gate,up,down}_proj.weight，24+8 层）
// → Q4_K/Q5_K/Q6_K（decode 每步权重带宽主体，base_lm 占 302M/357M 参数），
// attn q/k/v/o_proj / embed_tokens / feat_encoder MLP 维持 Q8_0，fsq/stop
// 不动，其余部分与 q4_0 模式同口径（audio_vae 基础类型仍 Q4_0）。
// 注意：q?k_mlp 全档位未过 prefill 主验收轨（2026-09-18 实测），最终决策
// 维持 Q8_0；模式与 --mlp-q8-layers 层保护保留作实验能力（复现命令见
// README「阶段⑥」），不出正式产物。
//
// 阶段⑦ imatrix：`--imatrix PATH` 传入
// inference/voxcpm-imatrix 的校准产物（GGUF：逐 MUL_MAT 权重名记录激活
// 平方和），K 量化（Q4_K/Q5_K）按激活重要性分配量化误差；Q4_0/Q8_0/Q6_K
// 的 ggml 实现不消费 imatrix（传入与否结果一致）。产物 GGUF 追加
// quantize.imatrix.* 元数据记录校准文件来源。
// =============================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "voxcpm/common.h"

namespace voxcpm {

// =============================================================================
// Public types
// =============================================================================

// AudioVAE 子树的量化模式
enum class AudioVAEQuantizationMode {
    Mixed,  // Mixed：fc_logvar/sr_cond/depthwise/transpose_conv 走 F16，其余走 base type
    F16,    // F16：audio_vae.* 一律 F16（不量化）
};

// 量化参数（CLI 解析结果 + 内部运行参数）
struct QuantizeOptions {
    std::string input_path;
    std::string output_path;
    std::string imatrix_path;  // 当前 CLI 不暴露，默认空
    ggml_ftype file_type = GGML_FTYPE_MOSTLY_Q4_0;
    AudioVAEQuantizationMode audio_vae_mode = AudioVAEQuantizationMode::Mixed;
    // q?k_mlp 模式：这些块号的 MLP 权重保 Q8_0 不降 K 量化（层保护，
    // 应对 massive activation 层；块号按各 stack 自身索引匹配）
    std::vector<int> mlp_q8_layers;
    std::string keep_f16;  // 独立精度实验，默认不改变任何权重
    // 阶段⑩ 实验：base_lm.embed_tokens.weight → Q4_K。实测未过 prefill
    // 主验收轨（8/14 项超差 1.2~1.8×），在役维持 Q8_0；仅作实验复现能力保留
    bool embed_q4_k = false;
    int n_threads = 4;
    bool dry_run = false;
};

// 量化统计
struct QuantizeStats {
    size_t input_bytes = 0;
    size_t output_bytes = 0;
    int total_tensors = 0;
    int quantized_tensors = 0;
    int preserved_tensors = 0;
    int skipped_for_policy = 0;
    int skipped_for_shape = 0;
    int audio_vae_tensors = 0;
    int audio_vae_quantized_tensors = 0;
    int audio_vae_f16_tensors = 0;
    int audio_vae_preserved_tensors = 0;
    std::vector<size_t> input_type_counts = std::vector<size_t>(GGML_TYPE_COUNT, 0);
    std::vector<size_t> output_type_counts = std::vector<size_t>(GGML_TYPE_COUNT, 0);
};

// =============================================================================
// CLI options —— 保持与旧版兼容：--type {q8_0|q4_0}
// =============================================================================

namespace {

// CLI 选项
struct Options {
    std::string input_path;
    std::string output_path;
    ggml_ftype file_type = GGML_FTYPE_MOSTLY_Q4_0;  // CLI 内部用 ftype 表达
    std::vector<int> mlp_q8_layers;
    std::string keep_f16;      // 独立精度实验，默认不改变任何权重
    bool embed_q4_k = false;   // 阶段⑩ 实验：embed_tokens → Q4_K（未过验收，默认关）
    std::string imatrix_path;  // 激活加权量化（inference/voxcpm-imatrix 产物）；空 = 不用
    int threads = 4;
    bool dry_run = false;
};

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

void print_usage(const char* argv0) {
    std::cerr << "Usage:\n"
              << "  " << argv0 << " --input MODEL-fp16.gguf --output MODEL-q4_0.gguf [options]\n\n"
              << "Options:\n"
              << "  --input PATH\n"
              << "  --output PATH\n"
              << "  --type {q8_0|q4_0|q4k_mlp|q5k_mlp|q6k_mlp} (default: q4_0)\n"
              << "  --embed-q4-k (实验：base_lm.embed_tokens.weight → Q4_K；\n"
              << "               阶段⑩ 实测未过主验收轨，默认关闭)\n"
              << "  --imatrix PATH (激活加权量化，inference/voxcpm-imatrix 产物 GGUF；\n"
              << "                  Q4_K/Q5_K 等 K 量化消费，Q4_0/Q8_0/Q6_K 不消费)\n"
              << "  --threads INT (default: 4)\n"
              << "  --keep-f16 GROUPS (q4_0 实验，逗号分隔 dit,fsq,enc-proj,base-N，N 从 0 起)\n"
              << "  --dry-run\n";
}

// CLI --type 解析（大小写不敏感），并把 ggml_type 翻译成 ggml_ftype
bool parse_base_type(const std::string& raw, ggml_ftype* file_type) {
    std::string value = raw;
    for (char& ch : value) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (value == "q8_0" || value == "q8") {
        *file_type = GGML_FTYPE_MOSTLY_Q8_0;
        return true;
    }
    if (value == "q4_0" || value == "q4") {
        *file_type = GGML_FTYPE_MOSTLY_Q4_0;
        return true;
    }
    // 阶段⑥ 混合模式：LM stack MLP → K 量化（Q4_K/Q5_K/Q6_K），其余与 q4_0
    // 模式同口径。q4k_mlp 实测未过 prefill 主验收轨（enc_raw 8.0 > 3.0），
    // q5k/q6k 为带宽-精度中间档（见 README 阶段⑥ 决策表）。
    if (value == "q4k_mlp" || value == "q4_k_mlp" || value == "q4k-mlp") {
        *file_type = GGML_FTYPE_MOSTLY_Q4_K;
        return true;
    }
    if (value == "q5k_mlp" || value == "q5_k_mlp" || value == "q5k-mlp") {
        *file_type = GGML_FTYPE_MOSTLY_Q5_K;
        return true;
    }
    if (value == "q6k_mlp" || value == "q6_k_mlp" || value == "q6k-mlp") {
        *file_type = GGML_FTYPE_MOSTLY_Q6_K;
        return true;
    }
    return false;
}

Options parse_args(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto require_value = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                fail(std::string("Missing value for ") + name);
            }
            return argv[++i];
        };

        if (arg == "--input") {
            options.input_path = require_value("--input");
        } else if (arg == "--output") {
            options.output_path = require_value("--output");
        } else if (arg == "--type") {
            if (!parse_base_type(require_value("--type"), &options.file_type)) {
                fail("--type must be one of: q8_0, q4_0, q4k_mlp, q5k_mlp, q6k_mlp");
            }
        } else if (arg == "--mlp-q8-layers") {
            // 逗号分隔块号列表，如 "7,23"；仅 q?k_mlp 模式生效
            const std::string list = require_value("--mlp-q8-layers");
            std::istringstream stream(list);
            std::string piece;
            while (std::getline(stream, piece, ',')) {
                if (!piece.empty()) {
                    options.mlp_q8_layers.push_back(std::stoi(piece));
                }
            }
        } else if (arg == "--keep-f16") {
            if (!options.keep_f16.empty()) fail("--keep-f16 must be specified only once");
            options.keep_f16 = require_value("--keep-f16");
            if (options.keep_f16.empty() || options.keep_f16.back() == ',') fail("empty --keep-f16 group");
        } else if (arg == "--embed-q4-k") {
            // 阶段⑩ 实验：base_lm.embed_tokens.weight → Q4_K（q4_0 基底模式）。
            // 实测未过 prefill 主验收轨，不出在役产物（README 阶段⑩）
            options.embed_q4_k = true;
        } else if (arg == "--imatrix") {
            options.imatrix_path = require_value("--imatrix");
        } else if (arg == "--threads") {
            options.threads = std::stoi(require_value("--threads"));
        } else if (arg == "--dry-run") {
            options.dry_run = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            fail("Unknown argument: " + arg);
        }
    }

    if (options.input_path.empty()) {
        fail("--input is required");
    }
    if (options.output_path.empty() && !options.dry_run) {
        fail("--output is required unless --dry-run is used");
    }
    if (!options.keep_f16.empty() && (options.file_type != GGML_FTYPE_MOSTLY_Q4_0 || options.embed_q4_k)) {
        fail("--keep-f16 requires q4_0 without --embed-q4-k");
    }
    if (options.threads < 1) {
        fail("--threads must be >= 1");
    }

    const std::filesystem::path input_path(options.input_path);
    if (!std::filesystem::exists(input_path) || !std::filesystem::is_regular_file(input_path)) {
        fail("--input must point to an existing GGUF file");
    }
    if (!options.imatrix_path.empty() &&
        (!std::filesystem::exists(options.imatrix_path) || !std::filesystem::is_regular_file(options.imatrix_path))) {
        fail("--imatrix must point to an existing imatrix file");
    }

    return options;
}

const char* ggml_type_name_safe(ggml_type type) {
    if (type < 0 || type >= GGML_TYPE_COUNT) {
        return "UNKNOWN";
    }
    return ggml_type_name(type);
}

void print_stats(const QuantizeStats& stats, ggml_ftype file_type) {
    const auto print_size_mb = [](size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "tensors: total=" << stats.total_tensors << ", quantized=" << stats.quantized_tensors
              << ", preserved=" << stats.preserved_tensors << "\n";
    std::cout << "audio_vae detail: total=" << stats.audio_vae_tensors
              << ", quantized=" << stats.audio_vae_quantized_tensors << ", f16=" << stats.audio_vae_f16_tensors
              << ", preserved=" << stats.audio_vae_preserved_tensors << "\n";
    std::cout << "preserved detail: audio_vae=" << stats.audio_vae_preserved_tensors
              << ", policy=" << stats.skipped_for_policy << ", shape=" << stats.skipped_for_shape << "\n";
    std::cout << "size: input=" << print_size_mb(stats.input_bytes)
              << " MiB, output=" << print_size_mb(stats.output_bytes) << " MiB\n";

    std::cout << "output tensor types:\n";
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        const size_t count = stats.output_type_counts[static_cast<size_t>(i)];
        if (count == 0) {
            continue;
        }
        std::cout << "  " << ggml_type_name(static_cast<ggml_type>(i)) << ": " << count << "\n";
    }
    VOXCPM_UNUSED(file_type);
}

}  // namespace

// =============================================================================
// Quantization plan & name helpers
// =============================================================================

namespace {

// 一个张量名字 + 已转换好的字节数据（等待写出）
struct TensorDataBuffer {
    std::string name;
    std::vector<uint8_t> bytes;
};

// transformer stack 中某一前缀的最大块号（用于 ffn_down 首/末块判定）
struct LayerLayout {
    int max_block_index = -1;
};

// 整张表的量化计划：在量化前一次性扫一遍张量名字，得出每个 stack 前缀的 max_block_index
struct QuantizationPlan {
    std::unordered_map<std::string, LayerLayout> layouts;
};

// 与 ggml_tensor 解耦的张量形状描述（维度数 + 各维长度）
struct TensorLayout {
    int n_dims = 0;
    std::array<int64_t, GGML_MAX_DIMS> ne = {1, 1, 1, 1};
};

// ---- 字符串小工具 ----
bool has_prefix(const std::string& value, const std::string& prefix) {
    return value.size() >= prefix.size() && value.compare(0, prefix.size(), prefix) == 0;
}

bool has_suffix(const std::string& value, const std::string& suffix) {
    return value.size() >= suffix.size() && value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool remove_suffix(std::string* value, const std::string& suffix) {
    if (!value || !has_suffix(*value, suffix)) {
        return false;
    }
    value->resize(value->size() - suffix.size());
    return true;
}

// 是否为浮点张量类型（量化只接受浮点输入）
bool is_float_tensor_type(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
}

// 是否直接透传（既不是浮点也不是量化类型，通常是整数元数据类张量，原样拷贝）
bool should_passthrough_tensor_type(ggml_type type) {
    return !is_float_tensor_type(type) && !ggml_is_quantized(type);
}

// ggml_ftype 是否是当前工具支持的输出类型
bool is_supported_output_type(ggml_ftype type) {
    // 简化 CLI：Q4_0/Q8_0/Q4_K/Q5_K/Q6_K(=q?k_mlp 混合模式)；其余 ggml_ftype
    // 通过 choose_target_type 也能映射，但 CLI 不暴露，避免无 imatrix 时使用
    // IQ* 等依赖 imatrix 的类型失败。
    return type == GGML_FTYPE_MOSTLY_Q4_0 || type == GGML_FTYPE_MOSTLY_Q8_0 || type == GGML_FTYPE_MOSTLY_Q4_K ||
           type == GGML_FTYPE_MOSTLY_Q5_K || type == GGML_FTYPE_MOSTLY_Q6_K;
}

// q?k_mlp 模式下 LM stack MLP 的目标类型；非 q?k_mlp 模式返回 COUNT（不触发）
ggml_type mlp_k_quant_type(ggml_ftype file_type) {
    switch (file_type) {
        case GGML_FTYPE_MOSTLY_Q4_K:
            return GGML_TYPE_Q4_K;
        case GGML_FTYPE_MOSTLY_Q5_K:
            return GGML_TYPE_Q5_K;
        case GGML_FTYPE_MOSTLY_Q6_K:
            return GGML_TYPE_Q6_K;
        default:
            return GGML_TYPE_COUNT;
    }
}

// 把 ggml_ftype 翻成"基础类型"（audio_vae regular conv 与未命中任何规则的
// 兜底走向）。q?k_mlp 模式的基础类型仍为 Q4_0：除 LM stack MLP 显式升 K 量化
// 外，其余部分维持既有 q4_0 策略口径不变（见 choose_target_type 的对应规则）。
ggml_type quantize_base_type(ggml_ftype file_type) {
    switch (file_type) {
        case GGML_FTYPE_MOSTLY_Q4_0:
            return GGML_TYPE_Q4_0;
        case GGML_FTYPE_MOSTLY_Q8_0:
            return GGML_TYPE_Q8_0;
        case GGML_FTYPE_MOSTLY_Q4_K:
        case GGML_FTYPE_MOSTLY_Q5_K:
        case GGML_FTYPE_MOSTLY_Q6_K:
            return GGML_TYPE_Q4_0;
        default:
            return GGML_TYPE_COUNT;
    }
}

// 把 transformer stack 前缀里的数字块号解析出来，例如 "blk.12.attn_v.weight" → 12
bool parse_block_index(const std::string& name, const std::string& prefix, int* block_index) {
    if (!has_prefix(name, prefix)) {
        return false;
    }

    size_t offset = prefix.size();
    size_t end = offset;
    while (end < name.size() && std::isdigit(static_cast<unsigned char>(name[end]))) {
        ++end;
    }
    if (end == offset || end >= name.size() || name[end] != '.') {
        return false;
    }

    *block_index = std::stoi(name.substr(offset, end - offset));
    return true;
}

// 扫一遍所有张量名字，得出每个 stack 前缀（blk. / locenc.blk. /
// locdit.blk. / base_lm.layers. / feat_encoder.encoder.layers.）的最大块号。
// ffn_down 首末块升级时用 last_block。
QuantizationPlan build_quantization_plan(gguf_context* gguf_ctx) {
    QuantizationPlan plan;
    const std::array<std::string, 5> prefixes = {
        "blk.", "locenc.blk.", "locdit.blk.", "base_lm.layers.", "feat_encoder.encoder.layers.",
    };

    const int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const std::string name = gguf_get_tensor_name(gguf_ctx, i);
        for (const std::string& prefix : prefixes) {
            int block_index = -1;
            if (!parse_block_index(name, prefix, &block_index)) {
                continue;
            }
            LayerLayout& layout = plan.layouts[prefix];
            layout.max_block_index = std::max(layout.max_block_index, block_index);
        }
    }

    return plan;
}

// 是否为归一化层权重
bool is_norm_tensor_name(const std::string& name) {
    return has_suffix(name, "_norm.weight") || has_suffix(name, ".output_norm.weight") || name == "output_norm.weight";
}

// ---- AudioVAE 专属识别 ----
bool is_audio_vae_tensor_name(const std::string& name) {
    return has_prefix(name, "audio_vae.");
}

bool is_audio_vae_weight_name(const std::string& name) {
    return is_audio_vae_tensor_name(name) && has_suffix(name, ".weight");
}

// encoder 里有一个训练用但推理丢弃的 fc_logvar，量化它没收益
bool is_audio_vae_unused_weight(const std::string& name) {
    return name == "audio_vae.encoder.fc_logvar.weight";
}

// sr_cond 三个 embedding（scale/bias/cond）极敏感，F16 保护
bool is_audio_vae_sr_cond_embedding_weight(const std::string& name) {
    return has_prefix(name, "audio_vae.decoder.sr_cond_model.") &&
           (has_suffix(name, ".scale_embed.weight") || has_suffix(name, ".bias_embed.weight") ||
            has_suffix(name, ".cond_embed.weight"));
}

// depthwise 7×1×C：折叠后行宽 7 不能整除 32，量化收益差，F16 保护
bool is_audio_vae_depthwise_weight(const ggml_tensor* tensor, const std::string& name) {
    return is_audio_vae_weight_name(name) && ggml_n_dims(tensor) == 3 && tensor->ne[0] == 7 && tensor->ne[1] == 1;
}

// decoder 内的转置卷积核（audio_vae.decoder.model.{N}.block.1.weight）。
// 历史上按 VoxCPM.cpp 保守策略 F16 保护（注释曾记"极度敏感"，无实测否决）；
// 现折叠为 2D [K*Cout, Cin] 走 Q8_0，见 choose_audio_vae_target_type 内注释。
bool is_audio_vae_transpose_conv_weight(const std::string& name) {
    static const std::string prefix = "audio_vae.decoder.model.";
    if (!has_prefix(name, prefix)) {
        return false;
    }

    size_t pos = prefix.size();
    size_t end = pos;
    while (end < name.size() && std::isdigit(static_cast<unsigned char>(name[end]))) {
        ++end;
    }
    if (end == pos || end >= name.size() || name[end] != '.') {
        return false;
    }

    return name.compare(end + 1, std::string("block.1.weight").size(), "block.1.weight") == 0;
}

// audio_vae 普通卷积核（不是 depthwise、不是 transpose_conv）——可量化，3D 折叠
bool is_audio_vae_regular_conv_weight(const ggml_tensor* tensor, const std::string& name) {
    return is_audio_vae_weight_name(name) && !is_audio_vae_depthwise_weight(tensor, name) &&
           !is_audio_vae_transpose_conv_weight(name);
}

// dit 的 SwiGLU MLP 权重（dit.decoder.layers.{N≥1}.mlp.{gate,up,down}_proj.weight）。
// 与端侧运行时 Q8_0 派生（inference 的 requantize_f16_to_q8_0）同算法；layer0
// 排除——cond token 激活离群值 max≈200，全 Q8 数值失败（实测否决）。
bool is_dit_swiglu_mlp_weight(const std::string& name) {
    static const std::string prefix = "dit.decoder.layers.";
    if (!has_prefix(name, prefix)) {
        return false;
    }

    size_t pos = prefix.size();
    size_t end = pos;
    while (end < name.size() && std::isdigit(static_cast<unsigned char>(name[end]))) {
        ++end;
    }
    if (end == pos || end >= name.size() || name[end] != '.') {
        return false;
    }
    if (end - pos == 1 && name[pos] == '0') {
        return false;  // layer0：激活离群值，保持 F16
    }

    // 比较起点为 end+1（层号后的 '.' 之后），suffix 不带前导点
    static const std::array<std::string, 3> suffixes = {
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    };
    for (const auto& suffix : suffixes) {
        if (name.compare(end + 1, suffix.size(), suffix) == 0) {
            return true;
        }
    }
    return false;
}

// ---- Transformer stack 识别 ----
bool is_transformer_stack_name(const std::string& name, std::string* matched_prefix, int* block_index) {
    const std::array<std::string, 5> prefixes = {
        "blk.", "locenc.blk.", "locdit.blk.", "base_lm.layers.", "feat_encoder.encoder.layers.",
    };

    for (const std::string& prefix : prefixes) {
        int parsed = -1;
        if (!parse_block_index(name, prefix, &parsed)) {
            continue;
        }
        if (matched_prefix) {
            *matched_prefix = prefix;
        }
        if (block_index) {
            *block_index = parsed;
        }
        return true;
    }

    return false;
}

// 阶段⑥ Decode 带宽优化：LM stack 的 MLP 权重
// （base_lm.layers.* / residual_lm.layers.* / feat_encoder.encoder.layers.*
// 的 .mlp.{gate,up,down}_proj.weight，三层 MLP 行宽 1024/4096）。
// MLP 占 base_lm 权重 82% 字节（302M/357M 参数），是 decode 每步读权重带宽的
// 主体；attn q/k/v/o_proj（Q8_0，输出直接进残差主链）、embed_tokens（Q8_0
// 查表）、fsq_layer/stop（红线，q4_0 历史 Pearson 0.97）均不在此列。
// 注意：feat_encoder MLP 由此 helper 命中，但在 choose_target_type 的 Q4_K
// 规则处被显式排除（⑤ 验收实测未过，见该处注释）。
bool is_lm_stack_mlp_weight(const ggml_tensor* tensor, const std::string& name) {
    static constexpr const char* kMlpSuffixes[] = {
        ".mlp.gate_proj.weight",
        ".mlp.up_proj.weight",
        ".mlp.down_proj.weight",
    };
    if (!ggml_is_matrix(tensor)) {
        return false;
    }
    bool suffix_ok = false;
    for (const char* suffix : kMlpSuffixes) {
        if (has_suffix(name, suffix)) {
            suffix_ok = true;
            break;
        }
    }
    if (!suffix_ok) {
        return false;
    }
    return has_prefix(name, "base_lm.layers.") || has_prefix(name, "residual_lm.layers.") ||
           has_prefix(name, "feat_encoder.encoder.layers.");
}

// 根据 file_type 决定 transformer 敏感层的升精度目标。
// 本工具 CLI 仅暴露 Q4_0/Q8_0：Q4_0 比 Q4_K 更粗（无 per-subblock min），
// 敏感层（attn_v + 首末块 ffn_down）升 Q8_0 补偿（项目决策）；
// Q8_0/F16 基底为最高/原精度，不升级，返回 COUNT（原行为）。
ggml_type transformer_sensitive_override_type(ggml_ftype file_type) {
    if (file_type == GGML_FTYPE_MOSTLY_Q4_0) {
        return GGML_TYPE_Q8_0;
    }
    return GGML_TYPE_COUNT;
}

}  // namespace

// =============================================================================
// Tensor type & layout decisions
// =============================================================================

namespace {

TensorLayout make_tensor_layout(const ggml_tensor* tensor) {
    VOXCPM_ASSERT(tensor != nullptr);

    TensorLayout layout;
    layout.n_dims = ggml_n_dims(tensor);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        layout.ne[static_cast<size_t>(i)] = tensor->ne[i];
    }
    return layout;
}

// 3D 折叠适用于 audio_vae 卷积核（regular conv 与 transpose_conv，避开
// depthwise）。两者折叠均为纯 reshape [ne0*ne1, ne2]，保持反量化后扁平元素
// 序与原 F16 完全一致：
//   - regular conv（ggml ne=[K, Cin, Cout]）→ [K*Cin, Cout]，行内 j = cin*K + k
//   - transpose_conv（ggml ne=[K, Cout, Cin]）→ [K*Cout, Cin]，行内 j = cout*K + k
//     （inference/audio-vae.cpp unfold_transpose_conv1d_weight /
//     reorder_convt_weight_q8_0 的契约布局）
// 折叠后行宽能整除 32 时才允许走量化；折叠失败经 tensor_can_change_type 兜底
// 原样保留（skipped_for_shape）。
TensorLayout choose_output_layout(const ggml_tensor* tensor, const std::string& name, ggml_type output_type) {
    TensorLayout layout = make_tensor_layout(tensor);
    const bool is_foldable_conv =
        is_audio_vae_regular_conv_weight(tensor, name) || is_audio_vae_transpose_conv_weight(name);
    if (!is_foldable_conv || !ggml_is_quantized(output_type) || ggml_n_dims(tensor) != 3) {
        return layout;
    }

    layout.n_dims = 2;
    layout.ne[0] = tensor->ne[0] * tensor->ne[1];
    layout.ne[1] = tensor->ne[2];
    layout.ne[2] = 1;
    layout.ne[3] = 1;
    return layout;
}

int64_t layout_nelements(const TensorLayout& layout) {
    int64_t total = 1;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        total *= layout.ne[static_cast<size_t>(i)];
    }
    return total;
}

ggml_tensor make_output_tensor_metadata(const ggml_tensor* tensor, ggml_type output_type, const TensorLayout& layout) {
    VOXCPM_ASSERT(tensor != nullptr);

    ggml_tensor out = *tensor;
    out.type = output_type;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        out.ne[i] = layout.ne[static_cast<size_t>(i)];
    }

    const int64_t blck_size = ggml_blck_size(output_type);
    VOXCPM_ASSERT(blck_size > 0);
    VOXCPM_ASSERT(out.ne[0] % blck_size == 0);

    out.nb[0] = ggml_type_size(output_type);
    out.nb[1] = out.nb[0] * (out.ne[0] / blck_size);
    for (int i = 2; i < GGML_MAX_DIMS; ++i) {
        out.nb[i] = out.nb[i - 1] * out.ne[i - 1];
    }
    out.data = nullptr;
    return out;
}

// 通用保留组
bool should_preserve_tensor(const ggml_tensor* tensor, const std::string& name) {
    if (has_prefix(name, "stop.")) {
        return true;
    }
    if (has_prefix(name, "stop_proj.") || has_prefix(name, "stop_head.")) {
        return true;
    }
    if (ggml_n_dims(tensor) < 2) {
        return true;
    }
    if (has_suffix(name, ".bias") || has_suffix(name, ".alpha")) {
        return true;
    }
    if (is_norm_tensor_name(name)) {
        return true;
    }
    if (name == "locenc.special_token") {
        return true;
    }
    if (name == "feat_encoder.special_token") {
        return true;
    }
    return false;
}

// AudioVAE 子树的输出类型选择
ggml_type choose_audio_vae_target_type(const ggml_tensor* tensor, const std::string& name,
                                       const QuantizeOptions& options) {
    VOXCPM_ASSERT(tensor != nullptr);

    if (!is_audio_vae_tensor_name(name)) {
        return GGML_TYPE_COUNT;
    }
    if (has_suffix(name, ".bias") || has_suffix(name, ".alpha")) {
        return tensor->type;
    }
    if (options.audio_vae_mode == AudioVAEQuantizationMode::F16) {
        return GGML_TYPE_F16;
    }
    if (is_audio_vae_unused_weight(name)) {
        return GGML_TYPE_F16;
    }
    if (is_audio_vae_sr_cond_embedding_weight(name)) {
        return GGML_TYPE_F16;
    }
    if (is_audio_vae_depthwise_weight(tensor, name)) {
        return GGML_TYPE_F16;
    }
    // 转置卷积核 → Q8_0（不随 base type，同 embed_tokens 强制升级做法）。
    // 依据：inference/audio-vae.cpp 两条消费路径均已支持折叠 2D 量化核——
    //   unfold_transpose_conv1d_weight（to_f32 后 reshape 3D [K, Cout, Cin]
    //   喂 ggml_conv_transpose_1d）；reorder_convt_weight_q8_0（行重排为
    //   k 主序单 GEMM 权重 wcat，在役 W_cat 类型为 Q8_0，见该函数注释）。
    // VoxCPM.cpp 的 transpose_conv 一律 F16 为保守策略，无实测否决记录。
    // Q8_0 相对同分支已量化 Q4_0 的 regular conv 有 2 倍 bpw 冗余，补偿其
    // 波形末端位置；转置卷积折叠后行宽 K*Cout（VoxCPM-0.5B model.{2..5}：
    // {12288, 6144, 1920, 384}；VoxCPM1.5 model.{2..6}：{14336, 7168, 3072, 768, 256}）均整除 32。
    if (is_audio_vae_transpose_conv_weight(name)) {
        return GGML_TYPE_Q8_0;
    }

    const ggml_type base_type = quantize_base_type(options.file_type);
    VOXCPM_ASSERT(base_type != GGML_TYPE_COUNT);
    return base_type;
}

// 实验只允许将原本 Q8_0 的矩阵改为 F16。用完整层前缀，避免第 2 层匹配第 20 层。
std::vector<std::string> f16_prefixes(const std::string& groups, const QuantizationPlan& plan) {
    std::vector<std::string> prefixes;
    std::istringstream input(groups);
    std::string group;
    while (std::getline(input, group, ',')) {
        std::string prefix;
        if (group == "dit")
            prefix = "dit.";
        else if (group == "fsq")
            prefix = "fsq_layer.";
        else if (group == "enc-proj")
            prefix = "enc_to_lm_proj.";
        else if (has_prefix(group, "base-")) {
            const int layer = std::stoi(group.substr(5));
            if (layer < 0 || group != "base-" + std::to_string(layer) ||
                layer > plan.layouts.at("base_lm.layers.").max_block_index) {
                fail("invalid --keep-f16 group: " + group);
            }
            prefix = "base_lm.layers." + std::to_string(layer) + ".";
        } else {
            fail("unknown --keep-f16 group: " + group);
        }
        if (std::find(prefixes.begin(), prefixes.end(), prefix) != prefixes.end()) {
            fail("duplicate --keep-f16 group: " + group);
        }
        prefixes.push_back(prefix);
    }
    return prefixes;
}

ggml_type choose_target_type(const ggml_tensor* tensor, const std::string& name, ggml_ftype file_type,
                             const QuantizeOptions& options, const QuantizationPlan& plan) {
    const ggml_type audio_vae_type = choose_audio_vae_target_type(tensor, name, options);
    if (audio_vae_type != GGML_TYPE_COUNT) {
        return audio_vae_type;
    }
    if (should_preserve_tensor(tensor, name)) {
        return tensor->type;
    }

    const ggml_type base_type = quantize_base_type(file_type);
    VOXCPM_ASSERT(base_type != GGML_TYPE_COUNT);

    // UnifiedCFM DiT（inference/ 项目命名 dit.*）：SwiGLU MLP（layers 1..n-1
    // 的 gate/up/down_proj）→ Q8_0，与 inference 运行时 requantize_f16_to_q8_0
    // 派生同一量化算法（scale = amax/127 F16 存储；舍入差异仅 x.5 半值边界
    // ±1 LSB），离线化省磁盘（VoxCPM-0.5B 命中 3 层 9 个矩阵，VoxCPM1.5 命中
    // 7 层 21 个；每个 8 MiB F16 → 4.25 MiB Q8_0）与启动时 F16+Q8_0 双份驻留。
    // layer0 SwiGLU 保持 F16：cond token 激活离群值 max≈200，全 Q8 数值失败
    // （实测否决）。其余 dit 2D（attn q/k/v/o、
    // time/delta_time_mlp、in/cond/out_proj）保留 F16：179 帧全扫（对照
    // PyTorch fp32 重放）实测全 Q4_0 mean max|Δ|≈0.11 / Pearson 最低 0.97、
    // 全 Q8_0 mean ≈0.11 / 最低 0.84、MLP 保 F16 + 其余 Q8_0 mean ≈0.085
    // （均不合格）；全 F16 mean 3.2e-3 / p95 4.8e-3 / Pearson 最低 0.9988。
    // 注：以上为 VoxCPM-0.5B 4 层 DiT 的实测记录；VoxCPM1.5 为 8 层，离群值分布须按
    // D4 重新校准（inference L4），规则暂时沿用。
    // 该规则优先于下方"Q8_0/F16 直接走 base type"的早退——否则 --type q8_0
    // 会把 dit 全部量化成 Q8_0。注：1D norm/bias 已由 preserve 规则保 F16。
    if (has_prefix(name, "dit.") && ggml_is_matrix(tensor)) {
        if (is_dit_swiglu_mlp_weight(name)) {
            return GGML_TYPE_Q8_0;
        }
        return GGML_TYPE_F16;
    }

    // Q8_0 / F16：直接走 base type
    if (file_type == GGML_FTYPE_MOSTLY_Q8_0 || file_type == GGML_FTYPE_MOSTLY_F16) {
        return base_type;
    }

    // token embedding：必须 Q8_0（词表查表精度敏感）
    if (name == "token_embd.weight") {
        return GGML_TYPE_Q8_0;
    }

    // 阶段⑤' Prompt Prefill：unified 命名下的文本嵌入表 [1024,73448]（全模型
    // 最大张量，fp16 143.45 MiB）。逐 token 查表直取（唯一消费路径
    // inference/src/prefill.cpp 的 ggml_get_rows，CPU 反量化），误差直接进入
    // base_lm 24 层并冲击 FSQ 网格（步长 1/9≈0.111，③ 的已知失败模式）。
    // base_lm.* 前缀规则本已覆盖，此处显式列出作双保险（同
    // feat_encoder.special_token 的做法），防止前缀表后续调整被静默降级。
    //
    // 阶段⑩ 实验未过、在役维持 Q8_0（--embed-q4-k 可复现实验产物）：Q4_K 裸
    // 量化（imatrix 对查表权重无效，GET_ROWS 非 MUL_MAT 无激活条目）块级
    // 健康（max|Δ|/amax=3.4e-2 ≈ 理论步长 1/30），但 prefill 主验收轨 8/14
    // 项超差 1.2~1.8×（enc_raw 3.72>3.0、lm_hidden r 0.99896<0.999、
    // base_kv 0.26>0.15；fsq 翻转仍 0/1024、缝合 5 项全过）——embed 量化噪声
    // 在输入端直注残差流，经 24 层 + massive activation 通道放大的失败模式与
    // 阶段⑥ q?k_mlp 一致，且单张量 Q4_K 的 enc_raw 劣于 90 张量 Q6_K
    // （3.72 vs 3.18）。完整画像见 README「阶段⑩」。
    if (name == "base_lm.embed_tokens.weight") {
        if (options.embed_q4_k && file_type == GGML_FTYPE_MOSTLY_Q4_0 &&
            tensor->ne[0] % ggml_blck_size(GGML_TYPE_Q4_K) == 0) {
            return GGML_TYPE_Q4_K;
        }
        return GGML_TYPE_Q8_0;
    }

    // 阶段⑥ q?k_mlp 模式：LM stack MLP → K 量化（decode 每步权重带宽主体）。
    // 置于 base_lm./residual_lm./feat_encoder. 前缀 Q8_0 规则之前，MLP 成员被
    // 优先截获；同 stack 其余成员（attn q/k/v/o_proj → Q8_0、norm → 透传）
    // 维持原策略。行宽不满足目标块大小（K 量化均 QK_K=256）时回退 Q8_0——走
    // 形状兜底会把张量留在输入 F16（体积反而大于 Q8_0）；当前模型 MLP 行宽
    // 1024/4096 均整除 256，此为防御分支。注意与 ③ q4_0 历史结论不矛盾：
    // K 量化（per-256 块 6-bit scale + per-16 子块 6-bit min）远细于当年被
    // 否决的 q4_0（单 scale，负方向只到 -0.875·amax，fsq Pearson 0.97）。
    //
    // feat_encoder MLP 不参与（维持 Q8_0，⑤ 验收实测 2026-09-18，Q4_K 档）：
    // mock curr_embed min Pearson=0.99895（< 0.999）、max|Δ|=4.50e-2；
    // 真实 181 步开环 curr_embed min cos=0.99652（< 0.999，Q8_0 为 0.99981）。
    // curr_embed 每帧直喂 base_lm 24 层后冲击 FSQ 网格（⑤ 已知失败模式），
    // "非敏感"的预期不成立，仅省 24 MiB，不值得破 ⑤ 门槛。
    //
    // 档位实测（prefill 主验收轨，真实录制输入，2026-09-18）——全档位未过
    // 验收，阶段⑥ 最终决策维持 Q8_0（唯一 fsq 格点翻转 0/1024 不变，但统计
    // 门槛系统性超差 1.3~2.7×）：
    //   q4k_mlp：enc_raw 8.009（门槛 ≤3.0）、r=0.99868（≥0.9998）；
    //   q5k_mlp：enc_raw 4.035、r=0.99967；lm_hidden/res_kv/缝合全超；
    //   q6k_mlp：enc_raw 3.178、r=0.99990；12/14 项超差 1.3~2×（最接近档）。
    // 层 7/23 保 Q8_0（--mlp-q8-layers）实测无外科手术点且非单调（q6k 反升
    // 3.914），max|Δ| 由 massive activation 通道的混沌主导，与 Q8_0 压力轨
    // 根因分析一致。完整门槛画像见 README「阶段⑥」。
    const ggml_type mlp_k_type = mlp_k_quant_type(file_type);
    if (mlp_k_type != GGML_TYPE_COUNT && is_lm_stack_mlp_weight(tensor, name)) {
        const bool feat_encoder_mlp = has_prefix(name, "feat_encoder.");
        // 层保护（--mlp-q8-layers）：块号命中的 MLP 保 Q8_0。用于 massive
        // activation 层（实测 base_lm 层 7/23 生成 ±10² 量级通道，见 prefill
        // 压力轨根因分析），K 量化误差在这些通道上被全序列注意力放大。
        bool layer_protected = false;
        if (!options.mlp_q8_layers.empty()) {
            int block_index = -1;
            const std::array<std::string, 3> mlp_prefixes = {
                "base_lm.layers.",
                "residual_lm.layers.",
                "feat_encoder.encoder.layers.",
            };
            for (const std::string& prefix : mlp_prefixes) {
                if (parse_block_index(name, prefix, &block_index)) {
                    break;
                }
            }
            layer_protected = block_index >= 0 && std::find(options.mlp_q8_layers.begin(), options.mlp_q8_layers.end(),
                                                            block_index) != options.mlp_q8_layers.end();
        }
        if (!feat_encoder_mlp && !layer_protected && tensor->ne[0] % ggml_blck_size(mlp_k_type) == 0) {
            return mlp_k_type;
        }
        return GGML_TYPE_Q8_0;
    }
    if (file_type == GGML_FTYPE_MOSTLY_Q4_K && is_lm_stack_mlp_weight(tensor, name)) {
        if (tensor->ne[0] % ggml_blck_size(GGML_TYPE_Q4_K) == 0) {
            return GGML_TYPE_Q4_K;
        }
        return GGML_TYPE_Q8_0;
    }

    if (has_prefix(name, "proj.") || has_prefix(name, "fsq.") || has_prefix(name, "fsq_layer.") ||
        has_prefix(name, "base_lm.") || has_prefix(name, "residual_lm.") || has_prefix(name, "feat_encoder.") ||
        name == "lm_to_dit_proj.weight" || name == "res_to_dit_proj.weight" || name == "locenc.in_proj.weight" ||
        name == "feat_encoder.in_proj.weight" ||  // 阶段⑤
        name == "enc_to_lm_proj.weight" ||        // 阶段⑤，curr_embed 产出投影，同 lm_to_dit/res_to_dit_proj 决策
        name == "locdit.in_proj.weight" || name == "locdit.out_proj.weight" || name == "locdit.cond_proj.weight" ||
        has_prefix(name, "locdit.time_mlp.") || has_prefix(name, "locdit.delta_time_mlp.")) {
        return GGML_TYPE_Q8_0;
    }

    // UnifiedCFM DiT（inference/ 项目命名 dit.*）：所有 2D 线性层保留 F16，
    // 不参与 Q4/Q8 量化。
    // 该模型 layer0 SwiGLU 在 cond token 上有 max≈200 的激活离群值，且 10 步
    // ODE + CFG 对微小权重误差极度敏感。179 帧全扫（对照 PyTorch fp32 重放，
    // 非录制的 bf16 latent_ref）实测：
    //   全 Q4_0：mean max|Δ|≈0.11、Pearson 最低 0.97；
    //   全 Q8_0：mean ≈0.11、最低 0.84；
    //   MLP 保 F16 + 其余 Q8_0：mean ≈0.085（仍不够）；
    //   全 F16：mean 3.2e-3、p95 4.8e-3、Pearson 最低 0.9988。
    // 注：1D norm/bias 已由 preserve 规则保 F16。
    // （dit 保护规则已上移至 Q8_0/F16 早退之前，对所有 base type 生效。）

    // Transformer stack 内的 attn_v / ffn_down 升精度：
    //   Q4_0 基底 → Q8_0
    //   Q8_0/F16 基底 → 不触发（sensitive_type == COUNT）。
    // 敏感层后缀按命名空间区分
    // .ffn_down.weight；阶段③ Base LM（base_lm.layers.*，MiniCPM 命名）用
    // .self_attn.v_proj.weight / .mlp.down_proj.weight。
    // （阶段④ residual_lm.* 已在上文全量 Q8_0，不会走到这里。）
    std::string stack_prefix;
    int block_index = -1;
    if (is_transformer_stack_name(name, &stack_prefix, &block_index)) {
        const ggml_type sensitive_type = transformer_sensitive_override_type(file_type);
        // MiniCPM 命名的栈（阶段③ Base LM、阶段⑤ Feature Encoder）：
        // attn_v ↔ .self_attn.v_proj.weight、ffn_down ↔ .mlp.down_proj.weight
        const bool is_minicpm_stack =
            stack_prefix == "base_lm.layers." || stack_prefix == "feat_encoder.encoder.layers.";
        const char* attn_v_suffix = is_minicpm_stack ? ".self_attn.v_proj.weight" : ".attn_v.weight";
        const char* ffn_down_suffix = is_minicpm_stack ? ".mlp.down_proj.weight" : ".ffn_down.weight";
        if (sensitive_type != GGML_TYPE_COUNT && has_suffix(name, attn_v_suffix)) {
            return sensitive_type;
        }
        if (has_suffix(name, ffn_down_suffix)) {
            const auto it = plan.layouts.find(stack_prefix);
            if (it != plan.layouts.end()) {
                const int last_block = it->second.max_block_index;
                if ((block_index == 0 || block_index == last_block) && sensitive_type != GGML_TYPE_COUNT) {
                    return sensitive_type;
                }
            }
        }
    }

    return base_type;
}

// 形状不兼容目标类型时的兜底：
//   - audio_vae regular conv weight 折叠失败 → 降级 F16
//   - audio_vae transpose_conv weight 折叠失败 → 原样保留（未折叠 3D 行宽
//     K∈{16,10,4} 不整除 32，走 skipped_for_shape；已在役 4 个核折叠后行宽
//     均整除，不触发）
//   - 其余 → 原样保留，计入 skipped_for_shape
bool tensor_can_change_type(const ggml_tensor* tensor, const std::string&, ggml_type dst_type,
                            const TensorLayout& layout) {
    if (tensor->type == dst_type) {
        return true;
    }
    if (dst_type == GGML_TYPE_F32) {
        return true;
    }
    return layout.ne[0] % ggml_blck_size(dst_type) == 0;
}

}  // namespace

// =============================================================================
// Conversion & quantization kernels
// =============================================================================

namespace {

// =============================================================================
// imatrix（激活加权量化）
// 文件来源：inference/voxcpm-imatrix 校准产物（GGUF 容器，
// <name>.in_sum2 / <name>.counts 张量对 + imatrix.* KV），兼容读取
// llama.cpp 风格 legacy 二进制 imatrix。
// =============================================================================

// 上面 KV 常量（load 端读取）
constexpr const char* LLM_KV_IMATRIX_DATASETS = "imatrix.datasets";
constexpr const char* LLM_KV_IMATRIX_CHUNK_COUNT = "imatrix.chunk_count";
constexpr const char* LLM_KV_IMATRIX_CHUNK_SIZE = "imatrix.chunk_size";

constexpr const char* LLM_KV_QUANTIZE_IMATRIX_FILE = "quantize.imatrix.file";
constexpr const char* LLM_KV_QUANTIZE_IMATRIX_DATASET = "quantize.imatrix.dataset";
constexpr const char* LLM_KV_QUANTIZE_IMATRIX_N_ENTRIES = "quantize.imatrix.entries_count";
constexpr const char* LLM_KV_QUANTIZE_IMATRIX_N_CHUNKS = "quantize.imatrix.chunks_count";

struct LoadedImatrix {
    std::vector<std::string> datasets;
    // key = 权重张量名；value = 逐列激活均方（sum2/counts 归一后）
    std::unordered_map<std::string, std::vector<float>> entries;
    int chunks_count = 0;

    bool empty() const {
        return entries.empty();
    }
};

int load_legacy_imatrix(const std::string& imatrix_file, LoadedImatrix* out) {
    VOXCPM_ASSERT(out != nullptr);

    std::ifstream in(imatrix_file.c_str(), std::ios::binary);
    if (!in) {
        throw Error(ErrorCode::FileNotFound, "failed to open imatrix file: " + imatrix_file);
    }

    int n_entries = 0;
    in.read(reinterpret_cast<char*>(&n_entries), sizeof(n_entries));
    if (in.fail() || n_entries < 1) {
        throw Error(ErrorCode::InvalidFormat, "no imatrix data in file: " + imatrix_file);
    }

    for (int i = 0; i < n_entries; ++i) {
        int len = 0;
        in.read(reinterpret_cast<char*>(&len), sizeof(len));
        if (in.fail() || len < 1) {
            throw Error(ErrorCode::InvalidFormat, "failed reading imatrix entry name length");
        }

        std::vector<char> name_as_vec(static_cast<size_t>(len) + 1, 0);
        in.read(name_as_vec.data(), len);
        if (in.fail()) {
            throw Error(ErrorCode::InvalidFormat, "failed reading imatrix entry name");
        }

        const std::string name(name_as_vec.data());
        int ncall = 0;
        int nval = 0;
        in.read(reinterpret_cast<char*>(&ncall), sizeof(ncall));
        in.read(reinterpret_cast<char*>(&nval), sizeof(nval));
        if (in.fail() || nval < 1) {
            throw Error(ErrorCode::InvalidFormat, "failed reading imatrix entry size for " + name);
        }

        std::vector<float>& entry = out->entries[name];
        entry.resize(static_cast<size_t>(nval));
        in.read(reinterpret_cast<char*>(entry.data()), nval * sizeof(float));
        if (in.fail()) {
            throw Error(ErrorCode::InvalidFormat, "failed reading imatrix entry payload for " + name);
        }

        if (ncall > 0) {
            for (float& value : entry) {
                value /= ncall;
            }
        }
    }

    int chunks_count = 0;
    if (in.peek() != EOF) {
        in.read(reinterpret_cast<char*>(&chunks_count), sizeof(chunks_count));
        int dataset_len = 0;
        in.read(reinterpret_cast<char*>(&dataset_len), sizeof(dataset_len));
        if (!in.fail() && dataset_len > 0) {
            std::vector<char> dataset_as_vec(static_cast<size_t>(dataset_len));
            in.read(dataset_as_vec.data(), dataset_len);
            if (!in.fail()) {
                out->datasets.emplace_back(dataset_as_vec.begin(), dataset_as_vec.end());
            }
        }
    }

    out->chunks_count = chunks_count;
    return chunks_count;
}

LoadedImatrix load_imatrix_file(const std::string& imatrix_file) {
    if (imatrix_file.empty()) {
        return {};
    }

    LoadedImatrix out;
    ggml_context* ctx_raw = nullptr;
    gguf_init_params params = {
        .no_alloc = false,
        .ctx = &ctx_raw,
    };

    UniqueGGUFContext gguf_ctx(gguf_init_from_file(imatrix_file.c_str(), params));
    UniqueContext ctx(ctx_raw);

    // 非 GGUF 容器 → llama.cpp legacy 二进制
    if (!gguf_ctx || !ctx) {
        load_legacy_imatrix(imatrix_file, &out);
        return out;
    }

    const int32_t n_entries = static_cast<int32_t>(gguf_get_n_tensors(gguf_ctx.get()));
    if (n_entries < 1) {
        throw Error(ErrorCode::InvalidFormat, "no imatrix tensor data in file: " + imatrix_file);
    }

    const int dataset_idx = gguf_find_key(gguf_ctx.get(), LLM_KV_IMATRIX_DATASETS);
    const int chunk_count_idx = gguf_find_key(gguf_ctx.get(), LLM_KV_IMATRIX_CHUNK_COUNT);
    const int chunk_size_idx = gguf_find_key(gguf_ctx.get(), LLM_KV_IMATRIX_CHUNK_SIZE);
    if (dataset_idx < 0 || chunk_count_idx < 0 || chunk_size_idx < 0) {
        throw Error(ErrorCode::InvalidFormat, "missing imatrix metadata in file: " + imatrix_file);
    }

    const uint32_t chunk_size = gguf_get_val_u32(gguf_ctx.get(), chunk_size_idx);
    VOXCPM_UNUSED(chunk_size);

    const std::string sums_suffix = ".in_sum2";
    const std::string counts_suffix = ".counts";
    std::map<std::string, std::pair<ggml_tensor*, ggml_tensor*>> sums_counts_for;

    for (ggml_tensor* cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
        std::string name = cur->name;
        if (name.empty()) {
            continue;
        }
        if (remove_suffix(&name, sums_suffix)) {
            sums_counts_for[std::move(name)].first = cur;
        } else if (remove_suffix(&name, counts_suffix)) {
            sums_counts_for[std::move(name)].second = cur;
        }
    }

    // 归一成逐列均方
    for (const auto& item : sums_counts_for) {
        const std::string& name = item.first;
        const ggml_tensor* sums = item.second.first;
        const ggml_tensor* counts = item.second.second;
        if (!sums || !counts) {
            throw Error(ErrorCode::InvalidFormat, "mismatched imatrix sums/counts for tensor: " + name);
        }

        const int64_t ne0 = sums->ne[0];
        const int64_t ne1 = sums->ne[1];
        std::vector<float>& entry = out.entries[name];
        entry.resize(static_cast<size_t>(ggml_nelements(sums)));
        for (int64_t row = 0; row < ne1; ++row) {
            const float count = static_cast<const float*>(counts->data)[row];
            for (int64_t col = 0; col < ne0; ++col) {
                const size_t offset = static_cast<size_t>(row * ne0 + col);
                entry[offset] = count > 0.0f ? static_cast<const float*>(sums->data)[offset] / count : 1.0f;
            }
        }
    }

    const int64_t n_datasets = static_cast<int64_t>(gguf_get_arr_n(gguf_ctx.get(), dataset_idx));
    out.datasets.reserve(static_cast<size_t>(std::max<int64_t>(0, n_datasets)));
    for (int64_t i = 0; i < n_datasets; ++i) {
        out.datasets.push_back(gguf_get_arr_str(gguf_ctx.get(), dataset_idx, static_cast<size_t>(i)));
    }
    out.chunks_count = static_cast<int>(gguf_get_val_u32(gguf_ctx.get(), chunk_count_idx));

    return out;
}

// 该张量的量化 importance 权重；不需要/缺失时返回 nullptr（Q4_0/Q8_0/Q6_K
// 等 ggml 实现不消费 imatrix，缺失不报错）；Q2_K/Q3_K/IQ* 等强制类型缺失
// 即报错；条目存在但行宽不足一律报错
const float* resolve_imatrix_for_tensor(const LoadedImatrix& imatrix, const std::string& name, ggml_type dst_type,
                                        int64_t n_per_row) {
    if (!ggml_quantize_requires_imatrix(dst_type)) {
        const auto it = imatrix.entries.find(name);
        if (it == imatrix.entries.end()) {
            return nullptr;
        }
        if (static_cast<int64_t>(it->second.size()) < n_per_row) {
            throw Error(ErrorCode::InvalidArgument, "imatrix entry for " + name + " is too small: expected at least " +
                                                        std::to_string(n_per_row) + " floats, found " +
                                                        std::to_string(it->second.size()));
        }
        return it->second.data();
    }

    if (imatrix.empty()) {
        throw Error(ErrorCode::InvalidArgument,
                    "quantization type " + std::string(ggml_type_name_safe(dst_type)) + " requires --imatrix");
    }

    const auto it = imatrix.entries.find(name);
    if (it == imatrix.entries.end()) {
        throw Error(ErrorCode::InvalidArgument,
                    "missing imatrix entry for tensor " + name + " required by " + ggml_type_name_safe(dst_type));
    }
    if (static_cast<int64_t>(it->second.size()) < n_per_row) {
        throw Error(ErrorCode::InvalidArgument, "imatrix entry for " + name + " is too small: expected at least " +
                                                    std::to_string(n_per_row) + " floats, found " +
                                                    std::to_string(it->second.size()));
    }
    return it->second.data();
}

// 产物 GGUF 记录量化来源元数据
void attach_imatrix_metadata(const QuantizeOptions& options, const LoadedImatrix& imatrix, gguf_context* gguf_out) {
    if (options.imatrix_path.empty() || imatrix.empty()) {
        return;
    }

    gguf_set_val_str(gguf_out, LLM_KV_QUANTIZE_IMATRIX_FILE, options.imatrix_path.c_str());
    if (!imatrix.datasets.empty()) {
        gguf_set_val_str(gguf_out, LLM_KV_QUANTIZE_IMATRIX_DATASET, imatrix.datasets.front().c_str());
    }
    gguf_set_val_u32(gguf_out, LLM_KV_QUANTIZE_IMATRIX_N_ENTRIES, static_cast<uint32_t>(imatrix.entries.size()));
    if (imatrix.chunks_count > 0) {
        gguf_set_val_u32(gguf_out, LLM_KV_QUANTIZE_IMATRIX_N_CHUNKS, static_cast<uint32_t>(imatrix.chunks_count));
    }
}

bool convert_tensor_to_f32(const ggml_tensor* tensor, std::vector<float>* dst) {
    if (!tensor || !dst) {
        return false;
    }

    const int64_t ne = ggml_nelements(tensor);
    if (ne < 0) {
        return false;
    }

    dst->resize(static_cast<size_t>(ne));
    if (tensor->type == GGML_TYPE_F32) {
        std::memcpy(dst->data(), tensor->data, static_cast<size_t>(ne) * sizeof(float));
        return true;
    }
    if (tensor->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t*>(tensor->data), dst->data(), ne);
        return true;
    }
    if (tensor->type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t*>(tensor->data), dst->data(), ne);
        return true;
    }

    return false;
}

bool convert_f32_to_type(const std::vector<float>& src, ggml_type dst_type, std::vector<uint8_t>* dst) {
    if (!dst) {
        return false;
    }

    if (dst_type == GGML_TYPE_F32) {
        dst->resize(src.size() * sizeof(float));
        std::memcpy(dst->data(), src.data(), dst->size());
        return true;
    }
    if (dst_type == GGML_TYPE_F16) {
        dst->resize(src.size() * sizeof(ggml_fp16_t));
        ggml_fp32_to_fp16_row(src.data(), reinterpret_cast<ggml_fp16_t*>(dst->data()),
                              static_cast<int64_t>(src.size()));
        return true;
    }
    return false;
}

bool quantize_rows_parallel(ggml_type dst_type, const std::vector<float>& src, const float* imatrix, int64_t n_rows,
                            int64_t n_per_row, int n_threads, std::vector<uint8_t>* dst) {
    if (!dst || n_rows < 0 || n_per_row <= 0 || !ggml_is_quantized(dst_type)) {
        return false;
    }

    const size_t total_size = ggml_row_size(dst_type, n_per_row) * static_cast<size_t>(n_rows);
    dst->assign(total_size, 0);

    const int worker_count = std::max(1, n_threads);
    const int64_t rows_per_chunk = std::max<int64_t>(1, (64 * 1024) / std::max<int64_t>(1, n_per_row));
    std::mutex mutex;
    int64_t next_row = 0;
    bool ok = true;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(std::max(0, worker_count - 1)));

    auto work = [&]() {
        while (true) {
            int64_t first_row = 0;
            int64_t this_rows = 0;
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (!ok || next_row >= n_rows) {
                    return;
                }
                first_row = next_row;
                this_rows = std::min<int64_t>(rows_per_chunk, n_rows - next_row);
                next_row += this_rows;
            }

            const size_t written = ggml_quantize_chunk(dst_type, src.data(), dst->data(), first_row * n_per_row,
                                                       this_rows, n_per_row, imatrix);
            const size_t expected = ggml_row_size(dst_type, n_per_row) * static_cast<size_t>(this_rows);
            if (written != expected) {
                std::lock_guard<std::mutex> lock(mutex);
                ok = false;
                return;
            }

            void* row_ptr = dst->data() + ggml_row_size(dst_type, n_per_row) * static_cast<size_t>(first_row);
            if (!ggml_validate_row_data(dst_type, row_ptr, expected)) {
                std::lock_guard<std::mutex> lock(mutex);
                ok = false;
                return;
            }
        }
    };

    for (int i = 1; i < worker_count; ++i) {
        workers.emplace_back(work);
    }
    work();
    for (std::thread& worker : workers) {
        worker.join();
    }

    return ok;
}

bool copy_or_convert_tensor_data(const ggml_tensor* tensor, const std::string& name, ggml_type dst_type,
                                 const TensorLayout& layout, const LoadedImatrix& imatrix, int n_threads,
                                 std::vector<uint8_t>* dst) {
    if (!tensor || !dst) {
        return false;
    }

    const TensorLayout src_layout = make_tensor_layout(tensor);
    const bool same_layout = src_layout.n_dims == layout.n_dims && src_layout.ne == layout.ne;

    if (dst_type == tensor->type && same_layout) {
        dst->resize(ggml_nbytes(tensor));
        std::memcpy(dst->data(), tensor->data, dst->size());
        return true;
    }

    std::vector<float> src_f32;
    if (!convert_tensor_to_f32(tensor, &src_f32)) {
        return false;
    }

    if (dst_type == GGML_TYPE_F32 || dst_type == GGML_TYPE_F16 || dst_type == GGML_TYPE_BF16) {
        return convert_f32_to_type(src_f32, dst_type, dst);
    }

    if (layout.n_dims < 2) {
        return false;
    }

    const int64_t n_per_row = layout.ne[0];
    const int64_t n_rows = layout_nelements(layout) / std::max<int64_t>(1, n_per_row);
    const float* quant_weights = resolve_imatrix_for_tensor(imatrix, name, dst_type, n_per_row);
    return quantize_rows_parallel(dst_type, src_f32, quant_weights, n_rows, n_per_row, n_threads, dst);
}

void fill_stats_for_input_tensor(const ggml_tensor* tensor, QuantizeStats* stats) {
    if (!stats || !tensor) {
        return;
    }
    if (tensor->type >= 0 && tensor->type < GGML_TYPE_COUNT) {
        stats->input_type_counts[static_cast<size_t>(tensor->type)] += 1;
    }
    stats->input_bytes += ggml_nbytes(tensor);
    stats->total_tensors += 1;
}

void fill_stats_for_output_tensor(const std::string& name, bool quantized, bool policy_preserved, bool shape_preserved,
                                  ggml_type output_type, size_t output_bytes, QuantizeStats* stats) {
    if (!stats) {
        return;
    }
    if (output_type >= 0 && output_type < GGML_TYPE_COUNT) {
        stats->output_type_counts[static_cast<size_t>(output_type)] += 1;
    }
    stats->output_bytes += output_bytes;
    if (quantized) {
        stats->quantized_tensors += 1;
    } else {
        stats->preserved_tensors += 1;
    }
    if (policy_preserved) {
        stats->skipped_for_policy += 1;
    }
    if (shape_preserved) {
        stats->skipped_for_shape += 1;
    }
    if (has_prefix(name, "audio_vae.")) {
        stats->audio_vae_tensors += 1;
        if (quantized && ggml_is_quantized(output_type)) {
            stats->audio_vae_quantized_tensors += 1;
        } else if (output_type == GGML_TYPE_F16) {
            stats->audio_vae_f16_tensors += 1;
        } else {
            stats->audio_vae_preserved_tensors += 1;
        }
    }
}

}  // namespace

// =============================================================================
// Top-level: quantize_gguf
// =============================================================================

bool quantize_gguf(const QuantizeOptions& options, QuantizeStats* stats) {
    if (options.input_path.empty()) {
        throw Error(ErrorCode::InvalidArgument, "quantize_gguf requires input_path");
    }
    if (!options.dry_run && options.output_path.empty()) {
        throw Error(ErrorCode::InvalidArgument, "quantize_gguf requires output_path unless dry_run is enabled");
    }
    if (options.n_threads < 1) {
        throw Error(ErrorCode::InvalidArgument, "quantize_gguf requires n_threads >= 1");
    }
    if (!is_supported_output_type(options.file_type)) {
        throw Error(ErrorCode::InvalidArgument,
                    "unsupported quantization type for VoxCPM (only Q4_0 / Q8_0 / q4k_mlp / q5k_mlp / q6k_mlp in CLI)");
    }

    const LoadedImatrix imatrix = load_imatrix_file(options.imatrix_path);
    if (!imatrix.empty()) {
        std::cerr << "imatrix: " << options.imatrix_path << " (entries=" << imatrix.entries.size()
                  << ", chunks=" << imatrix.chunks_count << ", datasets=" << imatrix.datasets.size() << ")\n";
    }
    QuantizeStats local_stats;
    ggml_context* ggml_ctx_raw = nullptr;
    gguf_init_params params = {
        .no_alloc = false,
        .ctx = &ggml_ctx_raw,
    };

    UniqueGGUFContext gguf_ctx(gguf_init_from_file(options.input_path.c_str(), params));
    UniqueContext ggml_ctx(ggml_ctx_raw);
    if (!gguf_ctx || !ggml_ctx) {
        throw Error(ErrorCode::InvalidFormat, "failed to load GGUF input model");
    }

    const QuantizationPlan plan = build_quantization_plan(gguf_ctx.get());

    UniqueGGUFContext gguf_out(gguf_init_empty());
    if (!gguf_out) {
        throw Error(ErrorCode::OutOfMemory, "failed to allocate output GGUF context");
    }

    gguf_set_kv(gguf_out.get(), gguf_ctx.get());
    gguf_set_val_u32(gguf_out.get(), "general.quantization_version", GGML_QNT_VERSION);
    gguf_set_val_u32(gguf_out.get(), "general.file_type", static_cast<uint32_t>(options.file_type));
    attach_imatrix_metadata(options, imatrix, gguf_out.get());
    const auto prefixes = f16_prefixes(options.keep_f16, plan);
    if (!prefixes.empty()) {
        gguf_set_val_str(gguf_out.get(), "quantize.keep_f16", options.keep_f16.c_str());
        std::cout << "keep_f16: " << options.keep_f16 << "\n";
    }

    std::vector<TensorDataBuffer> owned_buffers;
    owned_buffers.reserve(static_cast<size_t>(gguf_get_n_tensors(gguf_ctx.get())));

    const int64_t n_tensors = gguf_get_n_tensors(gguf_ctx.get());
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char* tensor_name = gguf_get_tensor_name(gguf_ctx.get(), i);
        ggml_tensor* tensor = ggml_get_tensor(ggml_ctx.get(), tensor_name);
        if (!tensor) {
            throw Error(ErrorCode::InvalidFormat, "GGUF tensor missing from ggml context: " + std::string(tensor_name));
        }

        fill_stats_for_input_tensor(tensor, &local_stats);
        const std::string name(tensor_name);
        const bool passthrough_type = should_passthrough_tensor_type(tensor->type);
        if (!passthrough_type && !is_float_tensor_type(tensor->type)) {
            throw Error(
                ErrorCode::InvalidArgument,
                "quantize_gguf only accepts floating-point input tensors or passthrough integer metadata; found " +
                    std::string(ggml_type_name_safe(tensor->type)) + " in " + tensor_name);
        }
        const ggml_type desired_type =
            passthrough_type ? tensor->type : choose_target_type(tensor, name, options.file_type, options, plan);
        ggml_type output_type = desired_type;
        if (desired_type == GGML_TYPE_Q8_0 &&
            std::any_of(prefixes.begin(), prefixes.end(), [&](const auto& p) { return has_prefix(name, p); })) {
            output_type = GGML_TYPE_F16;
        }
        TensorLayout output_layout =
            passthrough_type ? make_tensor_layout(tensor) : choose_output_layout(tensor, name, output_type);
        bool shape_preserved = false;
        if (!passthrough_type && output_type != tensor->type &&
            !tensor_can_change_type(tensor, name, output_type, output_layout)) {
            if (is_audio_vae_regular_conv_weight(tensor, name) && ggml_is_quantized(output_type)) {
                output_type = GGML_TYPE_F16;
                output_layout = choose_output_layout(tensor, name, output_type);
            } else {
                shape_preserved = true;
                output_type = tensor->type;
                output_layout = make_tensor_layout(tensor);
            }
        }
        const bool policy_preserved = passthrough_type || (output_type == tensor->type && !shape_preserved);
        const bool quantized = output_type != tensor->type;

        const ggml_tensor output_tensor = make_output_tensor_metadata(tensor, output_type, output_layout);
        gguf_add_tensor(gguf_out.get(), &output_tensor);

        TensorDataBuffer& buffer = owned_buffers.emplace_back();
        buffer.name = name;
        if (!copy_or_convert_tensor_data(tensor, name, output_type, output_layout, imatrix, options.n_threads,
                                         &buffer.bytes)) {
            throw Error(ErrorCode::InvalidFormat, "failed to convert tensor data for " + name);
        }
        gguf_set_tensor_data(gguf_out.get(), tensor_name, buffer.bytes.data());

        fill_stats_for_output_tensor(name, quantized, policy_preserved, shape_preserved, output_type,
                                     buffer.bytes.size(), &local_stats);
    }

    if (!options.dry_run) {
        if (!gguf_write_to_file(gguf_out.get(), options.output_path.c_str(), false)) {
            throw Error(ErrorCode::BackendError, "failed to write quantized GGUF file");
        }
    }

    if (stats) {
        *stats = std::move(local_stats);
    }
    return true;
}

}  // namespace voxcpm

int main(int argc, char** argv) {
    try {
        const voxcpm::Options cli = voxcpm::parse_args(argc, argv);

        voxcpm::QuantizeOptions options;
        options.input_path = cli.input_path;
        options.output_path = cli.output_path;
        options.file_type = cli.file_type;
        options.mlp_q8_layers = cli.mlp_q8_layers;
        options.embed_q4_k = cli.embed_q4_k;
        options.keep_f16 = cli.keep_f16;
        options.imatrix_path = cli.imatrix_path;
        options.n_threads = cli.threads;
        options.dry_run = cli.dry_run;
        // options.audio_vae_mode 保持默认 Mixed。

        voxcpm::QuantizeStats stats;
        voxcpm::quantize_gguf(options, &stats);

        std::cout << (options.dry_run ? "Dry run completed" : "Quantization completed") << " (file_type "
                  << static_cast<int>(options.file_type) << ")\n";
        voxcpm::print_stats(stats, options.file_type);

        if (!options.dry_run) {
            std::cout << "output: " << options.output_path << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "quantize: " << e.what() << "\n";
        return 1;
    }
}
