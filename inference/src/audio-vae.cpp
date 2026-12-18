/**
 * @file audio-vae.cpp
 * @brief VoxCPM AudioVAE implementation
 */

#include "voxcpm/audio-vae.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "ggml-impl.h"
#include "voxcpm/backend.h"
#include "voxcpm/weight-store.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace voxcpm {

// 融合 snake 自定义算子的参数：alpha/inv 为 [C] F32 派生权重（CPU buffer，
// ensure_derived_weights 分配后 data 指针稳定，图构建期即可捕获）。
// 回调声明见 audio-vae.h。

struct AudioVAEDepthwiseConvOpData {
    int stride = 1;
    int dilation = 1;
    int padding = 0;
};

struct AudioVAEConv1DSpec {
    int64_t kernel = 0;
    int64_t in_channels = 0;
    int64_t out_channels = 0;
};

// ggml_conv_transpose_1d 权重约定为 [K, Cout, Cin](ne[2] == 输入通道)。
struct AudioVAETransposeConv1DSpec {
    int64_t kernel = 0;
    int64_t in_channels = 0;
    int64_t out_channels = 0;
};

namespace {

static float load_f32_scalar(const uint8_t* ptr, ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return *reinterpret_cast<const float*>(ptr);
        case GGML_TYPE_F16:
            return ggml_fp16_to_fp32(*reinterpret_cast<const ggml_fp16_t*>(ptr));
        default:
            VOXCPM_ASSERT(false && "unsupported tensor type");
            return 0.0f;
    }
}

static AudioVAEConv1DSpec resolve_conv1d_spec(const ggml_tensor* weight, int expected_kernel) {
    VOXCPM_ASSERT(weight != nullptr);

    AudioVAEConv1DSpec spec;
    if (ggml_n_dims(weight) == 3) {
        spec.kernel = weight->ne[0];
        spec.in_channels = weight->ne[1];
        spec.out_channels = weight->ne[2];
        return spec;
    }

    VOXCPM_ASSERT(ggml_n_dims(weight) == 2);
    VOXCPM_ASSERT(expected_kernel > 0);

    // 量化产物(q8_0 / q4_0)的普通卷积核由量化端折叠为 2 维 [K*Cin, Cout]
    // (纯 reshape:行内 j = cin*K + k,k 最快),
    // 与 im2col 激活布局天然对齐;Q4_0 与 Q8_0 分块布局同为 32 元素/块。
    if (weight->type == GGML_TYPE_Q8_0 || weight->type == GGML_TYPE_Q4_0) {
        VOXCPM_ASSERT(weight->ne[0] % 32 == 0);
        VOXCPM_ASSERT(weight->ne[0] % expected_kernel == 0);
        spec.kernel = expected_kernel;
        spec.in_channels = weight->ne[0] / expected_kernel;
        spec.out_channels = weight->ne[1];
        return spec;
    }

    if (weight->ne[0] == expected_kernel) {
        spec.kernel = weight->ne[0];
        spec.in_channels = weight->ne[1];
        spec.out_channels = 1;
        return spec;
    }

    VOXCPM_ASSERT(weight->ne[0] % expected_kernel == 0);

    spec.kernel = expected_kernel;
    spec.in_channels = weight->ne[0] / expected_kernel;
    spec.out_channels = weight->ne[1];
    return spec;
}

static ggml_tensor* reshape_conv1d_weight_2d(ggml_context* ctx, ggml_tensor* weight, const AudioVAEConv1DSpec& spec) {
    if (ggml_n_dims(weight) == 2 && !(weight->ne[0] == spec.kernel && spec.out_channels == 1)) {
        return weight;
    }
    ggml_tensor* reshaped = ggml_reshape_2d(ctx, weight, spec.kernel * spec.in_channels, spec.out_channels);
    ggml_set_name(reshaped, weight->name);
    return reshaped;
}

static AudioVAETransposeConv1DSpec resolve_transpose_conv1d_spec(const ggml_tensor* weight, int expected_kernel) {
    VOXCPM_ASSERT(weight != nullptr);

    AudioVAETransposeConv1DSpec spec;
    if (ggml_n_dims(weight) == 3) {
        spec.kernel = weight->ne[0];
        spec.out_channels = weight->ne[1];
        spec.in_channels = weight->ne[2];
        return spec;
    }

    // 折叠形式 [K*Cout, Cin]:量化产物中转置卷积跟随基础类型(Q8_0 或 Q4_0,
    // 两者块大小均为 32)。行内 j = cout*K + k,k 最快。
    VOXCPM_ASSERT(ggml_n_dims(weight) == 2);
    VOXCPM_ASSERT(expected_kernel > 0);
    VOXCPM_ASSERT(weight->ne[0] % expected_kernel == 0);

    spec.kernel = expected_kernel;
    spec.out_channels = weight->ne[0] / expected_kernel;
    spec.in_channels = weight->ne[1];
    return spec;
}

// 把折叠 2 维转置卷积核还原为 ggml_conv_transpose_1d 所需的 3 维 [K, Cout, Cin]。
// 折叠是纯 reshape,展开无需任何置换;量化权重
// (Q8_0/Q4_0)先上转 F32(vendored ggml 的 cast 仅支持量化类型 → F32),
// 3 维 F16/F32 权重原样返回。
static ggml_tensor* unfold_transpose_conv1d_weight(ggml_context* ctx, ggml_tensor* weight, int expected_kernel) {
    if (ggml_n_dims(weight) == 3) {
        return weight;
    }
    const AudioVAETransposeConv1DSpec spec = resolve_transpose_conv1d_spec(weight, expected_kernel);
    ggml_tensor* weight_f32 = to_f32(ctx, weight);
    ggml_tensor* unfolded = ggml_reshape_3d(ctx, weight_f32, spec.kernel, spec.out_channels, spec.in_channels);
    ggml_set_name(unfolded, weight->name);
    return unfolded;
}

static void depthwise_conv_custom(ggml_tensor* dst, const ggml_tensor* x, const ggml_tensor* weight,
                                  const ggml_tensor* bias, int ith, int nth, void* userdata) {
    const auto* op = static_cast<const AudioVAEDepthwiseConvOpData*>(userdata);
    const int64_t t_len = x->ne[0];
    const int64_t channels = x->ne[1];
    const int64_t batch = x->ne[2];
    const int64_t kernel = weight->ne[0];

    VOXCPM_ASSERT(batch >= 1);
    VOXCPM_ASSERT(weight->ne[1] == 1);
    VOXCPM_ASSERT(weight->ne[2] == channels);
    VOXCPM_ASSERT(dst->ne[0] == x->ne[0]);
    VOXCPM_ASSERT(dst->ne[1] == x->ne[1]);
    VOXCPM_ASSERT(dst->ne[2] == x->ne[2]);
    VOXCPM_ASSERT(x->type == GGML_TYPE_F32);
    VOXCPM_ASSERT(dst->type == GGML_TYPE_F32);
    VOXCPM_ASSERT(weight->type == GGML_TYPE_F32 || weight->type == GGML_TYPE_F16);
    VOXCPM_ASSERT(bias == nullptr || bias->type == GGML_TYPE_F32 || bias->type == GGML_TYPE_F16);

    const uint8_t* x_data = static_cast<const uint8_t*>(x->data);
    const uint8_t* w_data = static_cast<const uint8_t*>(weight->data);
    const uint8_t* b_data = bias ? static_cast<const uint8_t*>(bias->data) : nullptr;
    uint8_t* dst_data = static_cast<uint8_t*>(dst->data);

    const int64_t work_items = channels * batch;
    const int64_t items_per_thread = (work_items + nth - 1) / nth;
    const int64_t item_begin = ith * items_per_thread;
    const int64_t item_end = std::min<int64_t>(item_begin + items_per_thread, work_items);

    for (int64_t item = item_begin; item < item_end; ++item) {
        const int64_t b = item / channels;
        const int64_t c = item % channels;
        const float bias_val = b_data ? load_f32_scalar(b_data + c * bias->nb[0], bias->type) : 0.0f;

        const uint8_t* x_channel = x_data + b * x->nb[2] + c * x->nb[1];
        const uint8_t* w_channel = w_data + c * weight->nb[2];
        uint8_t* dst_channel = dst_data + b * dst->nb[2] + c * dst->nb[1];

        for (int64_t t = 0; t < t_len; ++t) {
            float sum = bias_val;
            for (int64_t k = 0; k < kernel; ++k) {
                const int64_t src_t = t * op->stride + k * op->dilation - op->padding * 2;
                if (src_t < 0 || src_t >= t_len) {
                    continue;
                }
                const float x_val = load_f32_scalar(x_channel + src_t * x->nb[0], x->type);
                const float w_val = load_f32_scalar(w_channel + k * weight->nb[0], weight->type);
                sum += x_val * w_val;
            }
            *reinterpret_cast<float*>(dst_channel + t * dst->nb[0]) = sum;
        }
    }
}

// 原 L1 路径，做 im2col 展开 + permute + cont（纯拷贝开销）
static ggml_tensor* conv1d_mul_mat_impl(ggml_context* ctx, ggml_tensor* weight, ggml_tensor* input, int expected_kernel,
                                        int stride, int dilation) {
    const AudioVAEConv1DSpec spec = resolve_conv1d_spec(weight, expected_kernel);
    ggml_tensor* weight_2d = reshape_conv1d_weight_2d(ctx, weight, spec);

    ggml_tensor* kernel_shape =
        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, spec.kernel, spec.in_channels, spec.out_channels);
    ggml_tensor* im2col = ggml_im2col(ctx, kernel_shape, input, stride, 0, 0, 0, dilation, 0, false, GGML_TYPE_F32);
    ggml_tensor* activations = ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[1] * im2col->ne[2]);
    ggml_tensor* result = ggml_mul_mat(ctx, weight_2d, activations);
    result = ggml_reshape_3d(ctx, result, spec.out_channels, im2col->ne[1], im2col->ne[2]);
    return ggml_cont(ctx, ggml_permute(ctx, result, 1, 0, 2, 3));
}

static std::string encoder_res_prefix(int block_idx, int res_idx) {
    return "audio_vae.encoder.block." + std::to_string(block_idx) + ".block." + std::to_string(res_idx) + ".block.";
}

static std::string decoder_res_prefix(int model_idx, int res_idx) {
    return "audio_vae.decoder.model." + std::to_string(model_idx) + ".block." + std::to_string(res_idx) + ".block.";
}

static int decoder_final_snake_model_idx(const AudioVAEConfig& config) {
    return config.num_decoder_blocks() + 2;
}

static int decoder_final_conv_model_idx(const AudioVAEConfig& config) {
    return config.num_decoder_blocks() + 3;
}

static bool get_required_tensor(const VoxCPMWeightStore& store, const std::string& name, ggml_tensor** dst) {
    *dst = store.get_tensor(name.c_str());
    return *dst != nullptr;
}

static ggml_tensor* get_optional_tensor(const VoxCPMWeightStore& store, const std::string& name) {
    return store.get_tensor(name.c_str());
}

static ggml_tensor* reshape_bias_3d(ggml_context* ctx, ggml_tensor* bias) {
    const int64_t channels = bias->ne[0];
    return ggml_reshape_3d(ctx, bias, 1, channels, 1);
}

// F16 bias 上转:二元 add 不支持 F32(src0)+F16(src1)。
static ggml_tensor* conv_add_bias(ggml_context* ctx, ggml_tensor* result, ggml_tensor* bias) {
    if (bias == nullptr) {
        return result;
    }
    return ggml_add(ctx, result, reshape_bias_3d(ctx, to_f32(ctx, bias)));
}

}  // namespace

ggml_tensor* snake_activation(ggml_context* ctx, ggml_tensor* x, ggml_tensor* alpha, float eps) {
    // F16 alpha 上转:后续 mul/div/add 都是二元算子,不支持 F32(src0)+F16(src1)。
    alpha = to_f32(ctx, alpha);
    const int64_t channels = alpha->ne[1] > 1 ? alpha->ne[1] : alpha->ne[0];
    ggml_tensor* alpha_view = ggml_reshape_3d(ctx, alpha, 1, channels, 1);
    ggml_tensor* alpha_broadcast = ggml_repeat(ctx, alpha_view, x);
    // ggml_add1 已弃用；arange 单元素 [eps] 经 ADD 的 src1 广播语义等价于标量加
    ggml_tensor* alpha_eps = ggml_add(ctx, alpha_broadcast, ggml_arange(ctx, eps, eps + 1.0f, 1.0f));
    ggml_tensor* ax = ggml_mul(ctx, x, alpha_broadcast);
    ggml_tensor* sin_sq = ggml_sqr(ctx, ggml_sin(ctx, ax));
    ggml_tensor* one = ggml_arange(ctx, 1.0f, 2.0f, 1.0f);
    return ggml_add(ctx, x, ggml_mul(ctx, sin_sq, ggml_div(ctx, ggml_repeat(ctx, one, alpha_eps), alpha_eps)));
}

AudioVAE::AudioVAE(const AudioVAEConfig& config)
    : config_(config) {}

AudioVAE::~AudioVAE() {
    if (weight_buffer_) {
        ggml_backend_buffer_free(weight_buffer_);
        weight_buffer_ = nullptr;
    }
    if (weight_ctx_) {
        ggml_free(weight_ctx_);
        weight_ctx_ = nullptr;
    }
    if (derived_.buffer) {
        ggml_backend_buffer_free(derived_.buffer);
        derived_.buffer = nullptr;
    }
    if (derived_.ctx) {
        ggml_free(derived_.ctx);
        derived_.ctx = nullptr;
    }
}

bool AudioVAE::load_encoder_weights(const VoxCPMWeightStore& store) {
    bool ok = true;
    ok &= get_required_tensor(store, "audio_vae.encoder.block.0.weight", &weights_.encoder_block_0_weight);
    ok &= get_required_tensor(store, "audio_vae.encoder.block.0.bias", &weights_.encoder_block_0_bias);
    ok &= get_required_tensor(store, "audio_vae.encoder.fc_mu.weight", &weights_.encoder_fc_mu_weight);
    ok &= get_required_tensor(store, "audio_vae.encoder.fc_mu.bias", &weights_.encoder_fc_mu_bias);

    weights_.encoder_blocks.resize(static_cast<size_t>(config_.num_encoder_blocks()));
    for (int i = 0; i < config_.num_encoder_blocks(); ++i) {
        EncoderBlockWeights& block = weights_.encoder_blocks[static_cast<size_t>(i)];
        const int block_idx = i + 1;
        const std::string block_prefix = "audio_vae.encoder.block." + std::to_string(block_idx) + ".block.";

        auto load_res = [&](ResidualUnitWeights& res, int res_idx) {
            const std::string prefix = encoder_res_prefix(block_idx, res_idx);
            ok &= get_required_tensor(store, prefix + "0.alpha", &res.snake1_alpha);
            ok &= get_required_tensor(store, prefix + "1.weight", &res.conv1_weight);
            ok &= get_required_tensor(store, prefix + "1.bias", &res.conv1_bias);
            ok &= get_required_tensor(store, prefix + "2.alpha", &res.snake2_alpha);
            ok &= get_required_tensor(store, prefix + "3.weight", &res.conv2_weight);
            ok &= get_required_tensor(store, prefix + "3.bias", &res.conv2_bias);
        };

        load_res(block.res0, 0);
        load_res(block.res1, 1);
        load_res(block.res2, 2);
        ok &= get_required_tensor(store, block_prefix + "3.alpha", &block.snake_alpha);
        ok &= get_required_tensor(store, block_prefix + "4.weight", &block.conv_weight);
        ok &= get_required_tensor(store, block_prefix + "4.bias", &block.conv_bias);
    }

    return ok;
}

bool AudioVAE::load_decoder_weights(const VoxCPMWeightStore& store) {
    bool ok = true;
    ok &= get_required_tensor(store, "audio_vae.decoder.model.0.weight", &weights_.decoder_model_0_weight);
    ok &= get_required_tensor(store, "audio_vae.decoder.model.0.bias", &weights_.decoder_model_0_bias);
    ok &= get_required_tensor(store, "audio_vae.decoder.model.1.weight", &weights_.decoder_model_1_weight);
    ok &= get_required_tensor(store, "audio_vae.decoder.model.1.bias", &weights_.decoder_model_1_bias);

    const int final_snake_idx = decoder_final_snake_model_idx(config_);
    const int final_conv_idx = decoder_final_conv_model_idx(config_);

    ok &= get_required_tensor(store, "audio_vae.decoder.model." + std::to_string(final_snake_idx) + ".alpha",
                              &weights_.decoder_final_snake_alpha);
    ok &= get_required_tensor(store, "audio_vae.decoder.model." + std::to_string(final_conv_idx) + ".weight",
                              &weights_.decoder_final_conv_weight);
    ok &= get_required_tensor(store, "audio_vae.decoder.model." + std::to_string(final_conv_idx) + ".bias",
                              &weights_.decoder_final_conv_bias);

    weights_.decoder_blocks.resize(static_cast<size_t>(config_.num_decoder_blocks()));
    for (int i = 0; i < config_.num_decoder_blocks(); ++i) {
        DecoderBlockWeights& block = weights_.decoder_blocks[static_cast<size_t>(i)];
        const int model_idx = i + 2;
        const std::string block_prefix = "audio_vae.decoder.model." + std::to_string(model_idx) + ".block.";
        const std::string sr_cond_prefix = "audio_vae.decoder.sr_cond_model." + std::to_string(model_idx) + ".";

        block.sr_cond.scale_embed = get_optional_tensor(store, sr_cond_prefix + "scale_embed.weight");
        block.sr_cond.bias_embed = get_optional_tensor(store, sr_cond_prefix + "bias_embed.weight");
        block.sr_cond.cond_embed = get_optional_tensor(store, sr_cond_prefix + "cond_embed.weight");
        block.sr_cond.out_snake_alpha = get_optional_tensor(store, sr_cond_prefix + "out_layer.0.alpha");
        block.sr_cond.out_weight = get_optional_tensor(store, sr_cond_prefix + "out_layer.1.weight");
        block.sr_cond.out_bias = get_optional_tensor(store, sr_cond_prefix + "out_layer.1.bias");

        ok &= get_required_tensor(store, block_prefix + "0.alpha", &block.snake_alpha);
        ok &= get_required_tensor(store, block_prefix + "1.weight", &block.conv_weight);
        ok &= get_required_tensor(store, block_prefix + "1.bias", &block.conv_bias);

        auto load_res = [&](ResidualUnitWeights& res, int res_idx) {
            const std::string prefix = decoder_res_prefix(model_idx, res_idx + 2);
            ok &= get_required_tensor(store, prefix + "0.alpha", &res.snake1_alpha);
            ok &= get_required_tensor(store, prefix + "1.weight", &res.conv1_weight);
            ok &= get_required_tensor(store, prefix + "1.bias", &res.conv1_bias);
            ok &= get_required_tensor(store, prefix + "2.alpha", &res.snake2_alpha);
            ok &= get_required_tensor(store, prefix + "3.weight", &res.conv2_weight);
            ok &= get_required_tensor(store, prefix + "3.bias", &res.conv2_bias);
        };

        load_res(block.res0, 0);
        load_res(block.res1, 1);
        load_res(block.res2, 2);
    }

    return ok;
}

bool AudioVAE::load_from_store(const std::shared_ptr<VoxCPMWeightStore>& store, bool require_encoder) {
    if (!store || !store->owns_storage()) {
        return false;
    }

    shared_store_ = store;

    uint32_t u32 = 0;
    const bool has_encoder_dim = store->get_u32("voxcpm_audio_vae_config_encoder_dim", u32);
    if (has_encoder_dim) config_.encoder_dim = static_cast<int>(u32);
    const bool has_decoder_dim = store->get_u32("voxcpm_audio_vae_config_decoder_dim", u32);
    if (has_decoder_dim) config_.decoder_dim = static_cast<int>(u32);
    const bool has_latent_dim = store->get_u32("voxcpm_audio_vae_config_latent_dim", u32);
    if (has_latent_dim) config_.latent_dim = static_cast<int>(u32);
    const bool has_sample_rate = store->get_u32("voxcpm_audio_vae_config_sample_rate", u32);
    if (has_sample_rate) config_.sample_rate = static_cast<int>(u32);
    const bool has_out_sample_rate = store->get_u32("voxcpm_audio_vae_config_out_sample_rate", u32);
    if (has_out_sample_rate) config_.out_sample_rate = static_cast<int>(u32);
    const bool has_depthwise = store->get_bool("voxcpm_audio_vae_config_depthwise", config_.depthwise);
    const bool has_use_noise_block =
        store->get_bool("voxcpm_audio_vae_config_use_noise_block", config_.use_noise_block);
    const bool has_encoder_rates = store->get_i32_array("voxcpm_audio_vae_config_encoder_rates", config_.encoder_rates);
    const bool has_decoder_rates = store->get_i32_array("voxcpm_audio_vae_config_decoder_rates", config_.decoder_rates);
    store->get_i32_array("voxcpm_audio_vae_config_sr_bin_boundaries", config_.sr_bin_boundaries);
    store->get_string("voxcpm_audio_vae_config_cond_type", config_.cond_type);
    if (store->get_u32("voxcpm_audio_vae_config_cond_dim", u32)) config_.cond_dim = static_cast<int>(u32);
    store->get_bool("voxcpm_audio_vae_config_cond_out_layer", config_.cond_out_layer);

    if (!has_encoder_dim || !has_decoder_dim || !has_latent_dim || !has_sample_rate || !has_encoder_rates ||
        !has_decoder_rates) {
        return false;
    }
    if (config_.encoder_rates.empty() || config_.decoder_rates.empty()) {
        return false;
    }
    if (!has_depthwise) {
        config_.depthwise = true;
    }
    if (!has_use_noise_block) {
        config_.use_noise_block = false;
    }

    // encoder 权重可选：统一模型 GGUF（voxcpm-0.5b-unified-*）仅导出 decoder
    // （阶段① 流式解码用途）；独立 audio-vae GGUF 才含 encoder（encode /
    // feature extractor 用途）。require_encoder=false 时允许 decode-only 加载。
    const bool has_encoder = get_optional_tensor(*store, "audio_vae.encoder.block.0.weight") != nullptr;
    if (has_encoder) {
        if (!load_encoder_weights(*store)) return false;
    } else if (require_encoder) {
        std::fprintf(stderr,
                     "[AudioVAE] GGUF 缺少 audio_vae.encoder.* 权重（decode-only "
                     "模型请用 load_from_store(store, /*require_encoder=*/false)）\n");
        return false;
    } else {
        std::fprintf(stderr, "[AudioVAE] GGUF 无 encoder 权重，仅加载 decoder\n");
    }
    return load_decoder_weights(*store);
}

std::vector<float> AudioVAE::preprocess(std::vector<float> audio_data, int sample_rate) const {
    const int actual_sample_rate = sample_rate < 0 ? config_.sample_rate : sample_rate;
    VOXCPM_ASSERT(actual_sample_rate == config_.sample_rate);

    const int hop = config_.hop_length();
    const size_t length = audio_data.size();
    const size_t aligned =
        ((length + static_cast<size_t>(hop) - 1) / static_cast<size_t>(hop)) * static_cast<size_t>(hop);
    audio_data.resize(aligned, 0.0f);
    return audio_data;
}

ggml_tensor* AudioVAE::causal_conv1d(ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight, ggml_tensor* bias,
                                     int kernel_size, int stride, int dilation, int padding) const {
    ggml_tensor* padded = x;
    if (padding > 0) {
        padded = ggml_pad_ext(ctx, x, padding * 2, 0, 0, 0, 0, 0, 0, 0);
    }
    ggml_tensor* result = conv1d_mul_mat_impl(ctx, weight, padded, kernel_size, stride, dilation);
    if (bias) {
        result = conv_add_bias(ctx, result, bias);
    }
    return result;
}

ggml_tensor* AudioVAE::causal_conv1d_dw(ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight, ggml_tensor* bias,
                                        int stride, int dilation, int padding) const {
    auto op = std::make_unique<AudioVAEDepthwiseConvOpData>();
    op->stride = stride;
    op->dilation = dilation;
    op->padding = padding;

    AudioVAEDepthwiseConvOpData* op_ptr = op.get();
    depthwise_ops_.push_back(std::move(op));
    return ggml_map_custom3(ctx, x, weight, bias, depthwise_conv_custom, GGML_N_TASKS_MAX, op_ptr);
}

ggml_tensor* AudioVAE::causal_transpose_conv1d(ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight,
                                               ggml_tensor* bias, int expected_kernel, int stride, int padding,
                                               int output_padding) const {
    weight = unfold_transpose_conv1d_weight(ctx, weight, expected_kernel);
    ggml_tensor* result = ggml_conv_transpose_1d(ctx, weight, x, stride, 0, 1);
    if (result->ne[3] == 1) {
        result = ggml_reshape_3d(ctx, result, result->ne[0], result->ne[1], result->ne[2]);
    }

    const int crop = padding * 2 - output_padding;
    if (crop > 0) {
        result = ggml_view_3d(ctx, result, result->ne[0] - crop, result->ne[1], result->ne[2], result->nb[1],
                              result->nb[2], 0);
    }
    if (bias) {
        result = conv_add_bias(ctx, result, bias);
    }
    return result;
}

ggml_tensor* AudioVAE::residual_unit_forward(ggml_context* ctx, ggml_tensor* x, const ResidualUnitWeights& weights,
                                             int dilation) const {
    ggml_tensor* h = snake_activation(ctx, x, weights.snake1_alpha);
    h = causal_conv1d_dw(ctx, h, weights.conv1_weight, weights.conv1_bias, 1, dilation, ((7 - 1) * dilation) / 2);
    h = snake_activation(ctx, h, weights.snake2_alpha);
    h = causal_conv1d(ctx, h, weights.conv2_weight, weights.conv2_bias, 1, 1, 1, 0);

    if (x->ne[0] != h->ne[0]) {
        const int64_t target = std::min<int64_t>(x->ne[0], h->ne[0]);
        x = ggml_view_3d(ctx, x, target, x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0);
        h = ggml_view_3d(ctx, h, target, h->ne[1], h->ne[2], h->nb[1], h->nb[2], 0);
    }
    return ggml_add(ctx, x, h);
}

ggml_tensor* AudioVAE::encoder_block_forward(ggml_context* ctx, ggml_tensor* x, const EncoderBlockWeights& weights,
                                             int stride) const {
    x = residual_unit_forward(ctx, x, weights.res0, 1);
    x = residual_unit_forward(ctx, x, weights.res1, 3);
    x = residual_unit_forward(ctx, x, weights.res2, 9);
    x = snake_activation(ctx, x, weights.snake_alpha);
    return causal_conv1d(ctx, x, weights.conv_weight, weights.conv_bias, stride * 2, stride, 1,
                         static_cast<int>(std::ceil(stride / 2.0f)));
}

ggml_tensor* AudioVAE::decoder_block_forward(ggml_context* ctx, ggml_tensor* x, const DecoderBlockWeights& weights,
                                             ggml_tensor* sr_bucket, int stride) const {
    x = sample_rate_condition_forward(ctx, x, weights.sr_cond, sr_bucket);
    x = snake_activation(ctx, x, weights.snake_alpha);
    x = causal_transpose_conv1d(ctx, x, weights.conv_weight, weights.conv_bias, stride * 2, stride,
                                static_cast<int>(std::ceil(stride / 2.0f)), stride % 2);
    x = residual_unit_forward(ctx, x, weights.res0, 1);
    x = residual_unit_forward(ctx, x, weights.res1, 3);
    x = residual_unit_forward(ctx, x, weights.res2, 9);
    return x;
}

ggml_tensor* AudioVAE::sample_rate_condition_forward(ggml_context* ctx, ggml_tensor* x,
                                                     const DecoderBlockWeights::SampleRateConditionWeights& weights,
                                                     ggml_tensor* sr_bucket) const {
    if (!weights.active()) {
        return x;
    }

    VOXCPM_ASSERT(sr_bucket != nullptr);
    VOXCPM_ASSERT(sr_bucket->type == GGML_TYPE_I32);

    ggml_tensor* conditioned = x;
    if (config_.cond_type == "scale_bias" || config_.cond_type == "scale_bias_init") {
        VOXCPM_ASSERT(weights.scale_embed != nullptr);
        VOXCPM_ASSERT(weights.bias_embed != nullptr);
        ggml_tensor* scale = ggml_get_rows(ctx, weights.scale_embed, sr_bucket);
        ggml_tensor* bias = ggml_get_rows(ctx, weights.bias_embed, sr_bucket);
        ggml_tensor* scale_3d = ggml_reshape_3d(ctx, scale, 1, scale->ne[0], 1);
        ggml_tensor* bias_3d = ggml_reshape_3d(ctx, bias, 1, bias->ne[0], 1);
        conditioned = ggml_add(ctx, ggml_mul(ctx, conditioned, ggml_repeat(ctx, scale_3d, conditioned)),
                               ggml_repeat(ctx, bias_3d, conditioned));
    } else if (config_.cond_type == "add") {
        VOXCPM_ASSERT(weights.cond_embed != nullptr);
        ggml_tensor* cond = ggml_get_rows(ctx, weights.cond_embed, sr_bucket);
        ggml_tensor* cond_3d = ggml_reshape_3d(ctx, cond, 1, cond->ne[0], 1);
        conditioned = ggml_add(ctx, conditioned, ggml_repeat(ctx, cond_3d, conditioned));
    } else if (config_.cond_type == "concat") {
        VOXCPM_ASSERT(weights.cond_embed != nullptr);
        ggml_tensor* cond = ggml_get_rows(ctx, weights.cond_embed, sr_bucket);
        ggml_tensor* cond_3d = ggml_reshape_3d(ctx, cond, 1, cond->ne[0], 1);
        ggml_tensor* cond_repeat = ggml_repeat(
            ctx, cond_3d,
            ggml_new_tensor_3d(ctx, conditioned->type, conditioned->ne[0], cond->ne[0], conditioned->ne[2]));
        conditioned = ggml_cont(ctx, ggml_concat(ctx, conditioned, cond_repeat, 1));
    } else {
        VOXCPM_ASSERT(false && "unsupported AudioVAE sample-rate conditioning type");
    }

    if (weights.out_weight != nullptr) {
        VOXCPM_ASSERT(weights.out_snake_alpha != nullptr);
        conditioned = snake_activation(ctx, conditioned, weights.out_snake_alpha);
        conditioned = causal_conv1d(ctx, conditioned, weights.out_weight, weights.out_bias, 1, 1, 1, 0);
    }

    return conditioned;
}

ggml_tensor* AudioVAE::encode_tensor(VoxCPMContext& ctx, ggml_tensor* audio) const {
    ggml_context* raw = ctx.raw_context();
    ggml_tensor* x =
        causal_conv1d(raw, audio, weights_.encoder_block_0_weight, weights_.encoder_block_0_bias, 7, 1, 1, 3);

    for (int i = 0; i < config_.num_encoder_blocks(); ++i) {
        x = encoder_block_forward(raw, x, weights_.encoder_blocks[static_cast<size_t>(i)],
                                  config_.encoder_rates[static_cast<size_t>(i)]);
    }

    return causal_conv1d(raw, x, weights_.encoder_fc_mu_weight, weights_.encoder_fc_mu_bias, 3, 1, 1, 1);
}

ggml_tensor* AudioVAE::encode(VoxCPMContext& ctx, std::vector<float>& audio_data, int sample_rate) {
    depthwise_ops_.clear();
    last_preprocessed_audio_ = preprocess(audio_data, sample_rate);
    last_input_tensor_ = ctx.new_tensor_3d(GGML_TYPE_F32, static_cast<int64_t>(last_preprocessed_audio_.size()), 1, 1);
    VOXCPM_ASSERT(last_input_tensor_ != nullptr);
    ggml_set_input(last_input_tensor_);

    ggml_tensor* latent = encode_tensor(ctx, last_input_tensor_);
    ggml_set_output(latent);
    return latent;
}

ggml_tensor* AudioVAE::decode(VoxCPMContext& ctx, ggml_tensor* z) {
    depthwise_ops_.clear();
    last_decode_sr_cond_tensor_ = nullptr;
    last_decode_sr_bucket_ = 0;
    VOXCPM_ASSERT(z != nullptr);
    VOXCPM_ASSERT(derived_.ready && "call ensure_derived_weights() before decode()");
    ggml_context* raw = ctx.raw_context();

    ggml_tensor* x = z;
    if (ggml_n_dims(x) == 2) {
        x = ggml_reshape_3d(raw, x, x->ne[0], x->ne[1], 1);
    }
    VOXCPM_ASSERT(x->ne[1] == config_.latent_dim);
    VOXCPM_ASSERT(x->ne[2] == 1);

    ggml_tensor* sr_bucket = nullptr;
    const bool has_sr_conditioning =
        std::any_of(weights_.decoder_blocks.begin(), weights_.decoder_blocks.end(),
                    [](const DecoderBlockWeights& block) { return block.sr_cond.active(); });
    if (has_sr_conditioning) {
        last_decode_sr_bucket_ = static_cast<int32_t>(config_.sample_rate_bucket(config_.output_sample_rate()));
        last_decode_sr_cond_tensor_ = ggml_new_tensor_1d(raw, GGML_TYPE_I32, 1);
        ggml_set_input(last_decode_sr_cond_tensor_);
        sr_bucket = last_decode_sr_cond_tensor_;
    }

    // Stage 2c：decoder 全链切到 L2 布局图（pw K=1 短路 + convT lowering +
    // snake 5 节点；sin 与 final conv k7 留 CPU）
    x = decode_tensor_l2(raw, x, sr_bucket);
    ggml_set_output(x);
    return x;
}

// =============================================================================
// 增量流式解码（VAE 版 KV cache）
//
// decoder 全部卷积严格因果（零 lookahead）：dw/final conv taps ∈ [t−6d, t]，
// convT y[t·s+i] = w[i]·x[t] + w[s+i]·x[t−1]。故每个带时间维的卷积只需缓存
// 输入尾段（convT 1 帧 / res dw 6·d 帧 / final conv 6 采样），即可与离线
// 整序列解码严格等价——每步只解 t_new 帧新增 latent，砍掉滚动窗的 3× 冗余。
//
// 接线通则（零 kernel 改动）：
//   有状态站点：input' = concat(state_in [C,p], x [C,t], dim=1) → 原算子作用于
//   input'（其隐式零 pad/边界跳过语义不变）→ 取尾 t（convT 为 s·t）个新输出；
//   state_out = input' 尾 p 列视图（t<p 时尾段含旧状态样本——正确，真边界）。
// model.0 dw 的"状态"即 latent 本身：由调用方在 z 前垫 kStreamLatentHistory
// 帧（host 侧从 patches_ 拼装），不进状态库；其输出尾切 t_new 列。
// =============================================================================

const std::vector<AudioVAEStreamSiteSpec>& AudioVAE::stream_site_specs() const {
    if (stream_site_specs_.empty()) {
        // 站点序：每 block b 按 [convT, res0(d1), res1(d3), res2(d9)]，末尾 final conv
        for (size_t bi = 0; bi < weights_.decoder_blocks.size(); ++bi) {
            const DecoderBlockWeights& block = weights_.decoder_blocks[bi];
            const ggml_tensor* w = block.conv_weight;
            VOXCPM_ASSERT(w != nullptr);
            // 与 ensure_derived_weights 同源：2D ne=[K*Cout, Cin] / 3D ne=[K, Cout, Cin]
            const bool file_2d = ggml_n_dims(w) == 2;
            const int64_t cin = file_2d ? w->ne[1] : w->ne[2];
            const int64_t cout_n = file_2d ? w->ne[0] / (2 * config_.decoder_rates[bi]) : w->ne[1];
            stream_site_specs_.push_back({cin, 1});      // convT 输入尾帧
            stream_site_specs_.push_back({cout_n, 6});   // res0 dw k7（d=1）
            stream_site_specs_.push_back({cout_n, 18});  // res1 dw k7（d=3）
            stream_site_specs_.push_back({cout_n, 54});  // res2 dw k7（d=9）
        }
        // final conv k7（96→1，因果左 6 采样）：输入通道 = 权重 ne[1]
        stream_site_specs_.push_back({weights_.decoder_final_conv_weight->ne[1], 6});
    }
    return stream_site_specs_;
}

void AudioVAE::resize_stream_bank(AudioVAEStreamBank& bank) const {
    const auto& specs = stream_site_specs();
    bank.sites.resize(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        bank.sites[i].assign(static_cast<size_t>(specs[i].channels) * static_cast<size_t>(specs[i].frames), 0.0f);
    }
}

void AudioVAE::prepare_stream_inputs(VoxCPMBackend& backend, const AudioVAEStreamBank& bank,
                                     const AudioVAEStreamWiring* w) const {
    const std::vector<ggml_tensor*>& sin = w ? w->state_in : stream_state_in_;
    VOXCPM_ASSERT(sin.size() == bank.sites.size());
    for (size_t i = 0; i < sin.size(); ++i) {
        backend.tensor_set(sin[i], bank.sites[i].data(), 0, bank.sites[i].size() * sizeof(float));
    }
}

void AudioVAE::collect_stream_state(VoxCPMBackend& backend, AudioVAEStreamBank& bank,
                                    const AudioVAEStreamWiring* w) const {
    const std::vector<ggml_tensor*>& sout = w ? w->state_out : stream_state_out_;
    VOXCPM_ASSERT(sout.size() == bank.sites.size());
    for (size_t i = 0; i < sout.size(); ++i) {
        backend.tensor_get(sout[i], bank.sites[i].data(), 0, bank.sites[i].size() * sizeof(float));
    }
    // 调试：VOXCPM_STREAM_DEBUG=1 时打印各站点统计（定位状态接线）
    static const bool dbg = [] {
        const char* e = std::getenv("VOXCPM_STREAM_DEBUG");
        return e && e[0] == '1';
    }();
    if (dbg) {
        std::fprintf(stderr, "[stream-state] n=%zu:", bank.sites.size());
        for (size_t i = 0; i < bank.sites.size(); ++i) {
            double sum = 0, mx = 0;
            for (float v : bank.sites[i]) {
                sum += v;
                mx = std::max(mx, std::fabs((double)v));
            }
            std::fprintf(stderr, " s%zu(sum=%.4f,max=%.4f)", i, sum, mx);
        }
        std::fprintf(stderr, "\n");
    }
}

ggml_tensor* AudioVAE::decode_stream(VoxCPMContext& ctx, ggml_tensor* z, int64_t t_new, AudioVAEStreamWiring* w_out,
                                     ggml_tensor** sr_cond_out) {
    // 不清空 depthwise_ops_：同一 AudioVAE 的稳态图与预热小图共存，custom op
    // userdata 须活到所有图析构（deque push_back 不搬迁既有元素，见头文件注释）
    if (sr_cond_out == nullptr) {
        last_decode_sr_cond_tensor_ = nullptr;
        last_decode_sr_bucket_ = 0;
    }
    VOXCPM_ASSERT(z != nullptr);
    VOXCPM_ASSERT(derived_.ready && "call ensure_derived_weights() before decode_stream()");
    VOXCPM_ASSERT(t_new >= 1);
    ggml_context* raw = ctx.raw_context();

    ggml_tensor* x = z;
    if (ggml_n_dims(x) == 2) {
        x = ggml_reshape_3d(raw, x, x->ne[0], x->ne[1], 1);
    }
    VOXCPM_ASSERT(x->ne[1] == config_.latent_dim);
    VOXCPM_ASSERT(x->ne[2] == 1);
    VOXCPM_ASSERT(x->ne[0] == kStreamLatentHistory + t_new && "z 需含 6 帧历史前缀");

    ggml_tensor* sr_bucket = nullptr;
    const bool has_sr_conditioning =
        std::any_of(weights_.decoder_blocks.begin(), weights_.decoder_blocks.end(),
                    [](const DecoderBlockWeights& block) { return block.sr_cond.active(); });
    if (has_sr_conditioning) {
        ggml_tensor* sr = ggml_new_tensor_1d(raw, GGML_TYPE_I32, 1);
        ggml_set_input(sr);
        if (sr_cond_out != nullptr) {
            *sr_cond_out = sr;  // 非稳态图：调用方持有并自行 tensor_set
        } else {
            last_decode_sr_bucket_ = static_cast<int32_t>(config_.sample_rate_bucket(config_.output_sample_rate()));
            last_decode_sr_cond_tensor_ = sr;
        }
        sr_bucket = sr;
    } else if (sr_cond_out != nullptr) {
        *sr_cond_out = nullptr;
    }

    // 状态输入张量（图输入，形状与站点规格一一对应）
    AudioVAEStreamWiring w_local;
    AudioVAEStreamWiring& w = w_out ? *w_out : w_local;
    const auto& specs = stream_site_specs();
    for (const auto& spec : specs) {
        ggml_tensor* sin = ggml_new_tensor_2d(raw, GGML_TYPE_F32, spec.channels, spec.frames);
        ggml_set_input(sin);
        w.state_in.push_back(sin);
    }

    x = decode_tensor_l2(raw, x, sr_bucket, &w, t_new);
    VOXCPM_ASSERT(w.state_out.size() == specs.size());
    ggml_set_output(x);
    // 关键：state_out 是 concat 结果的尾段视图——set_output 钉住其 view_src
    // （gallocr 对 OUTPUT 张量不释放），否则 concat 中间结果会被分配器回收
    for (ggml_tensor* so : w.state_out) ggml_set_output(so);

    if (w_out == nullptr) {
        stream_state_in_ = w.state_in;
        stream_state_out_ = w.state_out;
    }
    return x;
}

void AudioVAE::prepare_decode_inputs(VoxCPMBackend& backend) const {
    if (last_decode_sr_cond_tensor_ != nullptr) {
        backend.tensor_set(last_decode_sr_cond_tensor_, &last_decode_sr_bucket_, 0, sizeof(last_decode_sr_bucket_));
    }
}

// =============================================================================
// Stage 2c：decoder L2 布局图（激活 [C, T, 1]，通道在 ne[0]）
//
// 与 L1 原图的数学等价性：
//   - pw k1：im2col(k1,s1) 的激活恰为 x^T，mul_mat(w[Cin,Cout], x) 直接给出
//     L2 输出，省去 im2col 拷贝与尾部 permute+cont；
//   - convT：原生 op 的 crop(convT) 语义由双半权重 GEMM + 视图错位 + concat
//     等价实现（Stage 1 冒烟 T8 已对拍），尾部 s 样本内建丢弃；
//   - snake：alpha 的 F32 化与 inv=1/(alpha+eps) 在派生权重中预计算，
//     13 节点缩为 5 节点（sin 留 CPU）；
//   - dw k7：自定义核按 L2 索引（时间步进 nb[1]，通道步进 nb[0]）。
// =============================================================================

namespace {

// Q4_0 每行字节数（32 元素/块 = fp16 d + 16B nibble = 18B）
size_t q4_0_row_bytes(int64_t ne0) {
    VOXCPM_ASSERT(ne0 % 32 == 0);
    return static_cast<size_t>(ne0 / 32) * 18;
}

// convT 折叠权重反量化 + 拆半重排（输出 F16）。
// 真实文件布局：ggml [K*Cout, Cin]，量化块沿 ne[0]——ne[0]=j（j = k + cout*K，
// k 最快）是块维，ne[1]=ci 是行；元素 (j, ci) = w3(k=j%K, cout=j/K, ci)。
// lowering 需要（W_A/W_B 张量 [Cin, s*Cout]，F16）：
//   W_A(ci, i = k*Cout + cout)     = file 值 (j = cout*K + k, ci)   (k∈[0,s))
//   W_B(ci, i = (k-s)*Cout + cout) = file 值 (j = cout*K + k, ci)   (k∈[s,2s))
// convT 折叠权重行重排 + Q8_0 重量化（Stage 4b：双 GEMM 合并为单 GEMM）。
// 输入 [K·Cout, Cin]（量化块沿 ne[0]，行 = ci，行内 j = cout*K + k，cout 主序）
// → 输出 W_cat [Cin, K·Cout]（行 = r = k*Cout + cout，k 主序）。
// 单次 mul_mat(W_cat, XT) 得 F_cat [K·Cout, T] 后，FA3（k∈[0,s)）与
// FB3（k∈[s,2s)）恰为其连续行视图——省一次 GEMM 与一半提交/同步开销。
// file 块的 scale d 被同块 32 个 j 共享，而各 j 拆往不同目标行 → 无法字节级
// 无损；统一走"反量化 → F32 重排 → Q8_0"（W_cat 的在役权重类型）。
// 源权重类型/布局：
//  - 独立 audio-vae GGUF（量化期已折叠）：2D ne=[K*Cout, Cin]，可为 Q4_0
//    （按 18B 块手工反量化）或 F16/F32/Q8_0（type traits 反量化）；
//  - 统一模型 GGUF（torch state_dict 原样导出）：3D ne=[K, Cout, Cin] F16。
//    ggml 列主序展平（dim0=k 最快）的元素序恰为 (j = k + cout*K, ci) =
//    f32[ci][j] 的行主序，与 2D 布局同一寻址 —— to_float 后直接使用。
void reorder_convt_weight_q8_0(const ggml_tensor* w, int s, std::vector<uint8_t>& out) {
    const int K = 2 * s;
    const bool file_2d = ggml_n_dims(w) == 2;
    const int64_t j_n = file_2d ? w->ne[0]              // = K*Cout（块维）
                                : w->ne[0] * w->ne[1];  // = K*Cout
    const int64_t cin = file_2d ? w->ne[1] : w->ne[2];  // 行数
    VOXCPM_ASSERT(j_n % K == 0);
    const int64_t cout_n = j_n / K;

    // 反量化 file → f32[ci][j]
    std::vector<float> deq(static_cast<size_t>(cin) * j_n);
    if (file_2d && w->type == GGML_TYPE_Q4_0) {
        const size_t rb = q4_0_row_bytes(w->ne[0]);
        const uint8_t* src = static_cast<const uint8_t*>(w->data);
        const int nblk = static_cast<int>(j_n / 32);
        for (int64_t ci = 0; ci < cin; ++ci) {
            const uint8_t* row = src + static_cast<size_t>(ci) * rb;
            for (int b = 0; b < nblk; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * 18;
                ggml_fp16_t d16;
                memcpy(&d16, blk, 2);
                const float df = ggml_fp16_to_fp32(d16);
                float* dst = deq.data() + static_cast<size_t>(ci) * j_n + static_cast<size_t>(b) * 32;
                for (int i = 0; i < 16; ++i) {
                    dst[i] = (static_cast<int>(blk[2 + i] & 0x0F) - 8) * df;
                    dst[16 + i] = (static_cast<int>(blk[2 + i] >> 4) - 8) * df;
                }
            }
        }
    } else {
        const ggml_type_traits* traits = ggml_get_type_traits(w->type);
        VOXCPM_ASSERT(traits != nullptr && traits->to_float != nullptr);
        traits->to_float(w->data, deq.data(), ggml_nelements(w));
    }

    // 行重排为 k 主序：r = k*Cout + cout
    std::vector<float> cat(deq.size());
    for (int64_t c = 0; c < cout_n; ++c) {
        for (int k = 0; k < K; ++k) {
            const int64_t j = c * K + k;
            const int64_t r = k * cout_n + c;
            for (int64_t ci = 0; ci < cin; ++ci) {
                cat[r * cin + ci] = deq[static_cast<size_t>(ci) * j_n + j];
            }
        }
    }

    // F32 → Q8_0（行宽 = cin，per-32 块 d = amax/127 存 F16）
    VOXCPM_ASSERT(cin % 32 == 0);
    const int64_t nblk_out = cin / 32;
    out.resize(static_cast<size_t>(j_n * nblk_out) * 34);
    for (int64_t r = 0; r < j_n; ++r) {
        for (int64_t b = 0; b < nblk_out; ++b) {
            const float* blk = cat.data() + static_cast<size_t>(r) * cin + static_cast<size_t>(b) * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = std::max(amax, std::abs(blk[i]));
            }
            const float d = amax / 127.0f;
            const ggml_fp16_t d16 = ggml_fp32_to_fp16(d);
            uint8_t* o = out.data() + (static_cast<size_t>(r) * nblk_out + static_cast<size_t>(b)) * 34;
            memcpy(o, &d16, 2);
            const float inv_d = d > 0.0f ? 1.0f / d : 0.0f;
            for (int i = 0; i < 32; ++i) {
                o[2 + i] = static_cast<uint8_t>(static_cast<int>(std::lrintf(blk[i] * inv_d)));
            }
        }
    }
}

// 任意 F16/F32 张量 → host F32
void to_f32_host(const ggml_tensor* t, std::vector<float>& out) {
    const int64_t n = ggml_nelements(t);
    out.resize(static_cast<size_t>(n));
    if (t->type == GGML_TYPE_F32) {
        memcpy(out.data(), t->data, sizeof(float) * static_cast<size_t>(n));
        return;
    }
    VOXCPM_ASSERT(t->type == GGML_TYPE_F16);
    const auto* src = static_cast<const ggml_fp16_t*>(t->data);
    for (int64_t i = 0; i < n; ++i) {
        out[static_cast<size_t>(i)] = ggml_fp16_to_fp32(src[i]);
    }
}

}  // namespace

bool AudioVAE::ensure_derived_weights(VoxCPMBackend& backend) {
    if (derived_.ready) {
        return true;
    }

    // 派生张量（W_cat + bias/alpha/inv/dw 的 F32 化）统一常驻 CPU buft 上的
    // 持久 buffer；分配后 data 指针稳定，custom op userdata 在图构建期即可捕获。
    const size_t n_derived_hint = 256;
    derived_.ctx = ggml_init({
        /*mem_size=*/ggml_tensor_overhead() * n_derived_hint + 4096,
        /*mem_buffer=*/nullptr,
        /*no_alloc=*/true,
    });
    if (!derived_.ctx) {
        return false;
    }

    // 待灌数据表：派生名 → (张量指针, host 数据)
    struct PendingSet {
        ggml_tensor* tensor;
        std::vector<uint8_t> bytes;
    };
    std::vector<PendingSet> pending;

    auto new_derived_2d = [&](const std::string& key, ggml_type type, int64_t ne0, int64_t ne1) -> ggml_tensor* {
        ggml_tensor* t = ggml_new_tensor_2d(derived_.ctx, type, ne0, ne1);
        derived_.tensors.emplace(key, t);
        return t;
    };

    // ---- convT：行重排为 k 主序，单 GEMM 权重 W_cat（Stage 4b）----
    for (size_t bi = 0; bi < weights_.decoder_blocks.size(); ++bi) {
        const DecoderBlockWeights& block = weights_.decoder_blocks[bi];
        const int s = config_.decoder_rates[bi];
        const ggml_tensor* w = block.conv_weight;
        VOXCPM_ASSERT(w != nullptr);
        // 与 reorder_convt_weight_q8_0 同步的源布局推导：
        // 2D ne=[K*Cout, Cin]（独立 audio-vae GGUF）/ 3D ne=[K, Cout, Cin]
        // （统一模型 GGUF，torch state_dict 原样导出）
        const bool file_2d = ggml_n_dims(w) == 2;
        const int64_t j_n = file_2d ? w->ne[0] : w->ne[0] * w->ne[1];  // K*Cout
        const int64_t cin = file_2d ? w->ne[1] : w->ne[2];
        std::vector<uint8_t> wcat;
        reorder_convt_weight_q8_0(w, s, wcat);
        PendingSet& p = pending.emplace_back();
        // mul_mat 权重约定 [行内元素数=Cin, 行数=K*Cout]；Q8_0 见
        // reorder_convt_weight_q8_0 内 dtype 说明
        p.tensor = new_derived_2d(std::string(w->name) + "/wcat", GGML_TYPE_Q8_0, cin, j_n);
        p.bytes = std::move(wcat);
    }

    // ---- bias / alpha / inv 的 F32 化 ----
    auto derive_vector = [&](const std::string& key, const ggml_tensor* src, float eps, bool with_inv) {
        if (src == nullptr) {
            return;
        }
        std::vector<float> v;
        to_f32_host(src, v);
        PendingSet& p = pending.emplace_back();
        p.tensor = new_derived_2d(key, GGML_TYPE_F32, ggml_nelements(src), 1);
        p.bytes.resize(v.size() * sizeof(float));
        memcpy(p.bytes.data(), v.data(), p.bytes.size());
        if (with_inv) {
            std::vector<float> inv(v.size());
            for (size_t i = 0; i < v.size(); ++i) {
                inv[i] = 1.0f / (v[i] + eps);
            }
            PendingSet& pi = pending.emplace_back();
            pi.tensor = new_derived_2d(key + "/inv", GGML_TYPE_F32, static_cast<int64_t>(inv.size()), 1);
            pi.bytes.resize(inv.size() * sizeof(float));
            memcpy(pi.bytes.data(), inv.data(), pi.bytes.size());
        }
    };

    // ---- dw k7 权重 F32 化（B2：Neon 连续通道卷积，消除每 tap F16→F32）----
    // src [K,1,C] F16 扁平序 v[c*K + k]（ne[0]=k 最快）→ 转置灌入 F32 2D
    // [C, K]，使 kernel 的 w[k*C + c]（k 行、c 连续）索引与声明形状一致。
    auto derive_dw_weight = [&](const ggml_tensor* src) {
        if (src == nullptr) {
            return;
        }
        const int64_t K = src->ne[0];
        const int64_t C = src->ne[2];
        std::vector<float> v;
        to_f32_host(src, v);
        PendingSet& p = pending.emplace_back();
        p.tensor = new_derived_2d(std::string(src->name) + "/dwf32", GGML_TYPE_F32, C, K);
        p.bytes.resize(v.size() * sizeof(float));
        auto* wt = reinterpret_cast<float*>(p.bytes.data());
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t k = 0; k < K; ++k) {
                wt[k * C + c] = v[static_cast<size_t>(c) * K + k];
            }
        }
    };
    derive_dw_weight(weights_.decoder_model_0_weight);
    for (const DecoderBlockWeights& block : weights_.decoder_blocks) {
        for (const ResidualUnitWeights* res : {&block.res0, &block.res1, &block.res2}) {
            derive_dw_weight(res->conv1_weight);
        }
    }

    derive_vector("decoder.model.0.bias/f32", weights_.decoder_model_0_bias, 0.0f, false);
    derive_vector("decoder.model.1.bias/f32", weights_.decoder_model_1_bias, 0.0f, false);
    for (const DecoderBlockWeights& block : weights_.decoder_blocks) {
        derive_vector(std::string(block.conv_bias->name) + "/f32", block.conv_bias, 0.0f, false);
        derive_vector(std::string(block.snake_alpha->name) + "/f32", block.snake_alpha, 1e-9f, true);
        for (const ResidualUnitWeights* res : {&block.res0, &block.res1, &block.res2}) {
            derive_vector(std::string(res->snake1_alpha->name) + "/f32", res->snake1_alpha, 1e-9f, true);
            derive_vector(std::string(res->conv1_bias->name) + "/f32", res->conv1_bias, 0.0f, false);
            derive_vector(std::string(res->snake2_alpha->name) + "/f32", res->snake2_alpha, 1e-9f, true);
            derive_vector(std::string(res->conv2_bias->name) + "/f32", res->conv2_bias, 0.0f, false);
        }
        if (block.sr_cond.out_bias != nullptr) {
            derive_vector(std::string(block.sr_cond.out_bias->name) + "/f32", block.sr_cond.out_bias, 0.0f, false);
        }
        if (block.sr_cond.out_snake_alpha != nullptr) {
            derive_vector(std::string(block.sr_cond.out_snake_alpha->name) + "/f32", block.sr_cond.out_snake_alpha,
                          1e-9f, true);
        }
    }
    derive_vector("decoder.final.bias/f32", weights_.decoder_final_conv_bias, 0.0f, false);
    derive_vector("decoder.final.alpha/f32", weights_.decoder_final_snake_alpha, 1e-9f, true);

    // 分配 + 灌数据
    derived_.buffer = ggml_backend_alloc_ctx_tensors_from_buft(derived_.ctx, backend.buffer_type());
    if (!derived_.buffer) {
        return false;
    }

    for (PendingSet& p : pending) {
        backend.tensor_set(p.tensor, p.bytes.data(), 0, p.bytes.size());
    }
    derived_.ready = true;
    return true;
}

ggml_tensor* AudioVAE::lookup_derived(const std::string& key) const {
    const auto it = derived_.tensors.find(key);
    if (it == derived_.tensors.end()) {
        std::fprintf(stderr, "[derived] missing key: %s\n", key.c_str());
        VOXCPM_ASSERT(false && "missing derived weight");
    }
    return it->second;
}

// =============================================================================
// Stage 2c：L2 前向实现
// =============================================================================

namespace {

// L2 深度卷积自定义核：x [C, T, 1] / w [K, 1, C] / b [C]
// 语义与 L1 版 depthwise_conv_custom 一致：y[c,t] = b[c] + Σ_k x[c, t*s + k*d - 2p] * w[k,c]
// B2：F32 权重（"/dwf32" 派生）走 Neon 路径——t 外层、沿连续通道 vdupq/vld1q/vfmaq，
// 每 tap 消除 F16→F32 标量转换；F16 权重保留原标量路径（回退兼容）。
void depthwise_conv_l2_custom(ggml_tensor* dst, const ggml_tensor* x, const ggml_tensor* weight,
                              const ggml_tensor* bias, int ith, int nth, void* userdata) {
    const auto* op = static_cast<const AudioVAEDepthwiseConvOpData*>(userdata);
    const int64_t t_len = x->ne[1];     // L2：时间在 ne[1]
    const int64_t channels = x->ne[0];  // 通道在 ne[0]
    const int64_t batch = x->ne[2];
    // 两种权重布局：F16 原始 [K,1,C]（k 步进 nb[0]、c 步进 nb[2]）；
    // F32 派生 "/dwf32" 2D [C, K]（k 行、c 连续，nb[1] = C*4）
    const bool w_is_f32_2d = weight->type == GGML_TYPE_F32;
    const int64_t kernel = w_is_f32_2d ? weight->ne[1] : weight->ne[0];
    if (w_is_f32_2d) {
        VOXCPM_ASSERT(weight->ne[0] == channels);
        VOXCPM_ASSERT(weight->nb[0] == sizeof(float));
    } else {
        VOXCPM_ASSERT(weight->ne[1] == 1);
        VOXCPM_ASSERT(weight->ne[2] == channels);
    }
    VOXCPM_ASSERT(dst->ne[0] == channels);
    VOXCPM_ASSERT(dst->ne[1] == t_len);
    VOXCPM_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    const uint8_t* x_data = static_cast<const uint8_t*>(x->data);
    const uint8_t* w_data = static_cast<const uint8_t*>(weight->data);
    const uint8_t* b_data = bias ? static_cast<const uint8_t*>(bias->data) : nullptr;
    uint8_t* dst_data = static_cast<uint8_t*>(dst->data);

#if defined(__ARM_NEON)
    // Neon 路径：w 为 F32 "/dwf32"（k 行 c 连续，nb[1] = C*4），b 为 F32 或空。
    // 通道全部连续（x/dst 行内 nb[0]==4）时按 t 行并行，acc 沿通道驻留寄存器组。
    if (w_is_f32_2d && (bias == nullptr || bias->type == GGML_TYPE_F32) && x->nb[0] == sizeof(float) &&
        dst->nb[0] == sizeof(float) && weight->nb[0] == sizeof(float)) {
        const int64_t n_vec = channels / 4;  // 模型 C 均 4 的倍数（64~1536）
        const int64_t work_items = t_len * batch;
        const int64_t per = (work_items + nth - 1) / nth;
        const int64_t r0 = ith * per;
        const int64_t r1 = std::min(r0 + per, work_items);
        // acc 缓冲：C=1536 → 384 个 float32x4 = 6 KiB 栈
        float32x4_t acc[384];
        VOXCPM_ASSERT(n_vec <= 384);

        for (int64_t row = r0; row < r1; ++row) {
            const int64_t b = row / t_len;
            const int64_t t = row % t_len;
            const float* xr0 = reinterpret_cast<const float*>(x_data + b * x->nb[2]);
            float* yr = reinterpret_cast<float*>(dst_data + b * dst->nb[2] + t * dst->nb[1]);
            const float* wv = reinterpret_cast<const float*>(w_data);
            const float* bv = b_data ? reinterpret_cast<const float*>(b_data) : nullptr;

            // 因果/右界内的 tap 范围（src_t = t*s + k*d − 2p 对 k 单调）
            int64_t k_lo = 0;
            if (op->dilation > 0) {
                const int64_t min_k = (-t * op->stride + op->padding * 2 + op->dilation - 1) / op->dilation;
                k_lo = std::max<int64_t>(0, min_k);
            }
            int64_t k_hi = kernel;
            if (op->dilation > 0) {
                const int64_t max_k = (t_len - 1 - t * op->stride + op->padding * 2) / op->dilation + 1;
                k_hi = std::min<int64_t>(kernel, max_k);
            }

            for (int64_t v = 0; v < n_vec; ++v) {
                acc[v] = bv ? vld1q_f32(bv + v * 4) : vdupq_n_f32(0.0f);
            }
            for (int64_t k = k_lo; k < k_hi; ++k) {
                const int64_t src_t = t * op->stride + k * op->dilation - op->padding * 2;
                const float* xk = xr0 + src_t * (x->nb[1] / sizeof(float));
                const float* wk = wv + k * channels;
                for (int64_t v = 0; v < n_vec; ++v) {
                    acc[v] = vfmaq_f32(acc[v], vld1q_f32(xk + v * 4), vld1q_f32(wk + v * 4));
                }
            }
            for (int64_t v = 0; v < n_vec; ++v) {
                vst1q_f32(yr + v * 4, acc[v]);
            }
            // 标量尾（C % 4 ≠ 0 时；当前模型不触发）
            for (int64_t c = n_vec * 4; c < channels; ++c) {
                float s = bv ? bv[c] : 0.0f;
                for (int64_t k = k_lo; k < k_hi; ++k) {
                    const int64_t src_t = t * op->stride + k * op->dilation - op->padding * 2;
                    s += xr0[src_t * (x->nb[1] / sizeof(float)) + c] * wv[k * channels + c];
                }
                yr[c] = s;
            }
        }
        return;
    }
#endif  // __ARM_NEON

    const int64_t work_items = channels * batch;
    const int64_t items_per_thread = (work_items + nth - 1) / nth;
    const int64_t item_begin = ith * items_per_thread;
    const int64_t item_end = std::min<int64_t>(item_begin + items_per_thread, work_items);

    // 标量回退（host / 非 Neon，或 F16 权重兼容路径）
    auto w_at = [&](int64_t c, int64_t k) -> float {
        if (w_is_f32_2d) {
            // F32 派生 2D [C, K]：k 行、c 连续
            return reinterpret_cast<const float*>(w_data)[k * channels + c];
        }
        // 原始 F16 [K,1,C]：c 步进 nb[2]、k 步进 nb[0]
        return load_f32_scalar(w_data + c * weight->nb[2] + k * weight->nb[0], weight->type);
    };

    for (int64_t item = item_begin; item < item_end; ++item) {
        const int64_t b = item / channels;
        const int64_t c = item % channels;
        const float bias_val = b_data ? load_f32_scalar(b_data + c * bias->nb[0], bias->type) : 0.0f;

        // L2：通道间步进 nb[0]，时间间步进 nb[1]
        const uint8_t* x_channel = x_data + b * x->nb[2] + c * x->nb[0];
        uint8_t* dst_channel = dst_data + b * dst->nb[2] + c * dst->nb[0];

        for (int64_t t = 0; t < t_len; ++t) {
            float sum = bias_val;
            for (int64_t k = 0; k < kernel; ++k) {
                const int64_t src_t = t * op->stride + k * op->dilation - op->padding * 2;
                if (src_t < 0 || src_t >= t_len) {
                    continue;
                }
                const float x_val = load_f32_scalar(x_channel + src_t * x->nb[1], x->type);
                sum += x_val * w_at(c, k);
            }
            *reinterpret_cast<float*>(dst_channel + t * dst->nb[1]) = sum;
        }
    }
}

// ---- 融合 snake 的多项式 sin（B1）----
// 归约：Cody-Waite 三部 π/2；|x| > kSnakeBigFallback 回退 std::sin 保精度。
// 回退界取 1024：此时 q = x·2/π ≤ 652（10 位），q·hi（hi 尾数 11 位）需 21 位
// < float 24 位 → 乘法绝对精确；更大的界会使 q·hi 丢低位（T14 实测 x≈4e3 时
// 误差达 ulp(4096)≈4.9e-4）。snake 的 α·x 实测远小于此界，回退几乎不触发。
// 多项式：[-π/4,π/4] Taylor（sin 到 r¹³、cos 到 r¹²），截断误差 <1e-11，
// 远低于端到端预算（SNR ≥35dB / max|Δ| ≤1e-2）。
namespace {

constexpr float kSnake2OverPi = 0.6366197723675814f;
constexpr float kSnakePi2Hi = 1.5703125f;  // π/2 高 11 位（q*hi 尾数精确）
constexpr float kSnakePi2Mid = 4.83751296997070312e-4f;
constexpr float kSnakePi2Lo = 6.42041082529574494e-11f;
constexpr float kSnakeBigFallback = 1024.0f;

inline float snake_poly_sinf(float x) {
    if (std::fabs(x) > kSnakeBigFallback) {
        return std::sin(x);  // NaN 也走此路（libm 语义）
    }
    const float q = std::nearbyintf(x * kSnake2OverPi);
    float r = x - q * kSnakePi2Hi;
    r -= q * kSnakePi2Mid;
    r -= q * kSnakePi2Lo;
    const int qi = static_cast<int>(q);
    const float r2 = r * r;
    // sin(r) = r + r³·S(r²)，cos(r) = 1 + r²·C(r²)（Horner，Taylor 系数）
    float s = -2.5053763505e-08f;
    s = 2.7557314297e-06f + r2 * s;
    s = -1.9841270114e-04f + r2 * s;
    s = 8.3333337680e-03f + r2 * s;
    s = -1.6666667163e-01f + r2 * s;
    const float sin_r = r + r * r2 * s;
    float c = -2.7556946266e-07f;
    c = 2.4801587646e-05f + r2 * c;
    c = -1.3888889225e-03f + r2 * c;
    c = 4.1666667908e-02f + r2 * c;
    c = -4.9999999502e-01f + r2 * c;
    const float cos_r = 1.0f + r2 * c;
    const float v = (qi & 1) ? cos_r : sin_r;
    return (qi & 2) ? -v : v;
}

#if defined(__ARM_NEON)
inline float32x4_t snake_poly_sinv4(float32x4_t vx) {
    if (vmaxvq_f32(vabsq_f32(vx)) > kSnakeBigFallback) {  // 罕见：整块回退标量
        alignas(16) float xi[4], xo[4];
        vst1q_f32(xi, vx);
        for (int i = 0; i < 4; ++i) {
            xo[i] = snake_poly_sinf(xi[i]);
        }
        return vld1q_f32(xo);
    }
    const float32x4_t q = vrndq_f32(vmulq_n_f32(vx, kSnake2OverPi));
    float32x4_t r = vfmsq_n_f32(vx, q, kSnakePi2Hi);  // x - q·hi
    r = vfmsq_n_f32(r, q, kSnakePi2Mid);
    r = vfmsq_n_f32(r, q, kSnakePi2Lo);
    const int32x4_t qi = vcvtq_s32_f32(q);
    const float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t s = vdupq_n_f32(-2.5053763505e-08f);
    s = vfmaq_f32(vdupq_n_f32(2.7557314297e-06f), r2, s);
    s = vfmaq_f32(vdupq_n_f32(-1.9841270114e-04f), r2, s);
    s = vfmaq_f32(vdupq_n_f32(8.3333337680e-03f), r2, s);
    s = vfmaq_f32(vdupq_n_f32(-1.6666667163e-01f), r2, s);
    const float32x4_t sin_r = vfmaq_f32(r, vmulq_f32(r, r2), s);
    float32x4_t c = vdupq_n_f32(-2.7556946266e-07f);
    c = vfmaq_f32(vdupq_n_f32(2.4801587646e-05f), r2, c);
    c = vfmaq_f32(vdupq_n_f32(-1.3888889225e-03f), r2, c);
    c = vfmaq_f32(vdupq_n_f32(4.1666667908e-02f), r2, c);
    c = vfmaq_f32(vdupq_n_f32(-4.9999999502e-01f), r2, c);
    const float32x4_t cos_r = vfmaq_f32(vdupq_n_f32(1.0f), r2, c);
    // 奇象限取 cos 多项式；q 的 bit1 决定符号（sin 的对称性）
    const uint32x4_t qu = vreinterpretq_u32_s32(qi);
    const uint32x4_t odd_eq_zero = vceqq_u32(vandq_u32(qu, vdupq_n_u32(1)), vdupq_n_u32(0));
    const float32x4_t v = vbslq_f32(odd_eq_zero, sin_r, cos_r);
    const uint32x4_t sign = vshlq_n_u32(vandq_u32(qu, vdupq_n_u32(2)), 30);
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v), sign));
}
#endif  // __ARM_NEON

// ---- 融合 snake 的 sin² LUT（B1-LUT，预计算查表 + 线性插值，默认关）----
// y = x + inv·sin²(αx)：sin² 周期 π、偶对称 → 表只需 [0, π/2] 半周期。
// 运行时 Cody-Waite 三段 π 归约到 [−π/2, π/2]，取 |r| 线性插值查表；表 N+1 项
// （末项 sin²(π/2)=1），N=2048（8KB，L1 常驻）。插值误差 ≤ h²/8·max|f″| ≈ 1.5e-7
// （常规通道比 poly 的 ~1e-4 低 3 个数量级），但 alpha 有 ≈0 通道（|inv| 最大
// 3.3e4，如 model.4.block.4.block.2）：小 θ 处 LUT cell²/4·inv ≈ 3.3e-3 残差，
// 仍 <1e-2 op 预算但差于 poly。性能：A720 实测 gather+插值慢于纯 FMA poly
// ~1.3ms/帧（见 snake_lut_enabled），故默认关，仅作备选。
// 首次调用惰性构建（magic static，线程安全）；|x| > kSnakeBigFallback 回退
// std::sin（与 poly 同界）。π 三段分解 hi/mid/lo 之和与 double(π) 逐位一致
// （mid/lo 无需少尾数位：q·mid 舍入 ~1e-8，对索引偏移 <1e-4 个 cell，可忽略）。
constexpr int kSnakeLutN = 2048;
constexpr float kSnakeInvPi = 0.31830988618379067f;                      // 1/π
constexpr float kSnakePiHi = 3.140625f;                                  // 201/64
constexpr float kSnakePiMid = 9.676535846665502e-4f;                     // f32(π − hi)
constexpr float kSnakePiLo = 5.126565838509123e-12f;                     // f32(π − hi − mid)
constexpr float kSnakeLutScale = 2.0f * kSnakeLutN / 3.14159265358979f;  // N/(π/2)

struct SnakeSinSqLut {
    float t[kSnakeLutN + 1];
    SnakeSinSqLut() {
        constexpr double kPiHalf = 1.57079632679489661923;
        for (int i = 0; i <= kSnakeLutN; ++i) {
            const double s = std::sin(kPiHalf * (static_cast<double>(i) / kSnakeLutN));
            t[i] = static_cast<float>(s * s);
        }
    }
};

inline const SnakeSinSqLut& snake_sinsq_lut() {
    static const SnakeSinSqLut lut;
    return lut;
}

// 线性插值：idx = |r|·N/(π/2) ∈ [0, N]；i0 截尾、frac 为小数部。
// i0 钳到 N−1（|r| 最大精确对应 idx=N，frac=1 时自然落到 t[N]=1）。
inline float snake_lut_sinsqf(float x) {
    if (std::fabs(x) > kSnakeBigFallback) {
        const float s = std::sin(x);
        return s * s;
    }
    const float q = std::nearbyintf(x * kSnakeInvPi);
    float r = x - q * kSnakePiHi;
    r -= q * kSnakePiMid;
    r -= q * kSnakePiLo;
    const float uf = std::fabs(r) * kSnakeLutScale;
    int i0 = static_cast<int>(uf);
    if (i0 > kSnakeLutN - 1) i0 = kSnakeLutN - 1;
    const float frac = uf - static_cast<float>(i0);
    const float* lut = snake_sinsq_lut().t;
    return lut[i0] + frac * (lut[i0 + 1] - lut[i0]);
}

#if defined(__ARM_NEON)
// 注：NEON 无 32 位 gather，按 lane 标量取表（2×LDR/lane + 插值 FMA），
// 省掉 poly 的 9 次 FMA 长依赖链，换取 L1 查表延迟。
inline float32x4_t snake_lut_sinsqv4(float32x4_t vx) {
    if (vmaxvq_f32(vabsq_f32(vx)) > kSnakeBigFallback) {  // 罕见：整块回退标量
        alignas(16) float xi[4], xo[4];
        vst1q_f32(xi, vx);
        for (int i = 0; i < 4; ++i) {
            xo[i] = snake_lut_sinsqf(xi[i]);
        }
        return vld1q_f32(xo);
    }
    const float32x4_t q = vrndq_f32(vmulq_n_f32(vx, kSnakeInvPi));
    float32x4_t r = vfmsq_n_f32(vx, q, kSnakePiHi);  // x − q·hi
    r = vfmsq_n_f32(r, q, kSnakePiMid);
    r = vfmsq_n_f32(r, q, kSnakePiLo);  // r ∈ [−π/2, π/2]
    const float32x4_t uf = vmulq_n_f32(vabsq_f32(r), kSnakeLutScale);
    int32x4_t i0 = vcvtq_s32_f32(uf);  // 截尾（NaN→0）
    i0 = vminq_s32(i0, vdupq_n_s32(kSnakeLutN - 1));
    const float32x4_t frac = vsubq_f32(uf, vcvtq_f32_s32(i0));
    alignas(16) int32_t ii[4];
    alignas(16) float ff[4];
    vst1q_s32(ii, i0);
    vst1q_f32(ff, frac);
    const float* lut = snake_sinsq_lut().t;
    const float v0 = lut[ii[0]], v1 = lut[ii[1]], v2 = lut[ii[2]], v3 = lut[ii[3]];
    const float w0 = lut[ii[0] + 1], w1 = lut[ii[1] + 1];
    const float w2 = lut[ii[2] + 1], w3 = lut[ii[3] + 1];
    // 显式清零：首条 vsetq_lane 会读入其余 lane，未初始化属未定义行为（NDK clang 18 告警）
    float32x4_t s2 = vdupq_n_f32(0.0f);
    s2 = vsetq_lane_f32(v0 + ff[0] * (w0 - v0), s2, 0);
    s2 = vsetq_lane_f32(v1 + ff[1] * (w1 - v1), s2, 1);
    s2 = vsetq_lane_f32(v2 + ff[2] * (w2 - v2), s2, 2);
    s2 = vsetq_lane_f32(v3 + ff[3] * (w3 - v3), s2, 3);
    return s2;
}
#endif  // __ARM_NEON

bool snake_fuse_enabled() {
    const char* e = std::getenv("VOXCPM_SNAKE_FUSED");
    return e == nullptr || e[0] != '0';  // 默认融合；=0 回退 5 节点（2G 需要）
}

// B1-LUT A/B 开关：**默认 OFF（保留 Neon 多项式）**。A720 实测（2026-09，
// x0 对拍、交错 3 轮）：lerp LUT 稳定慢 ~1.3ms/帧（VAE 42.8 vs 41.6ms），
// gather+插值 打不过纯 FMA 依赖链；=1 启用 sin² LUT（数值近似 poly，见下）。
bool snake_lut_enabled() {
    const char* e = std::getenv("VOXCPM_SNAKE_LUT");
    return e != nullptr && e[0] == '1';
}

// B2 A/B 开关：=0 时 dw 卷积用原始 F16 权重回退（标量路径）
bool dw_f32_enabled() {
    const char* e = std::getenv("VOXCPM_DW_F32");
    return e == nullptr || e[0] != '0';
}

// B4：final conv k7（Cout=1）L2 核，替代 回L1 → im2col[672×T] → GEMM → permute
// 老路径（~10MB/步 激活拷贝）。**因果**语义（与 causal_conv1d / dw 的
// k*d − 2p 一致）：y[t] = b + Σ_c Σ_k w[c,k]·x[c, t+k−(K−1)]。
// x [C, T, 1] F32（L2：同 t 的通道连续，沿 t 步进 nb[1]）；w [K, Cin, Cout=1]
// （k 最快，c 步进 nb[1]）；b F32 派生。dst 与 x 同形（map_custom3 语义），
// 结果只写第 0 通道（沿 t stride），调用侧 view 第 0 通道行。
// 向量化沿连续通道（acc 4 lane 跨 c），每 t 跨通道归约一次。
void final_conv_k7_l2_custom(ggml_tensor* dst, const ggml_tensor* x, const ggml_tensor* weight, const ggml_tensor* bias,
                             int ith, int nth, void* userdata) {
    GGML_UNUSED(userdata);
    const int64_t channels = x->ne[0];
    const int64_t t_len = x->ne[1];
    const int64_t kernel = weight->ne[0];
    const int64_t causal = kernel - 1;  // st = t + k − (K−1)，只看过去
    VOXCPM_ASSERT(weight->ne[2] == 1 && weight->ne[1] == channels);
    VOXCPM_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    VOXCPM_ASSERT(x->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));

    const uint8_t* w_data = static_cast<const uint8_t*>(weight->data);
    // 权重预取并转置：wt[k*C + c]（k 行、c 连续——与激活的通道连续向量化对齐）
    float wt[96 * 7];
    VOXCPM_ASSERT(channels * kernel <= static_cast<int64_t>(sizeof(wt) / sizeof(float)));
    for (int64_t c = 0; c < channels; ++c) {
        const uint8_t* wc = w_data + c * weight->nb[1];
        for (int64_t k = 0; k < kernel; ++k) {
            wt[k * channels + c] = load_f32_scalar(wc + k * weight->nb[0], weight->type);
        }
    }
    const float bias_val = bias ? load_f32_scalar(static_cast<const uint8_t*>(bias->data), bias->type) : 0.0f;

    // y[t] = dst 第 0 通道、时间步进 dst->nb[1]
    float* y = reinterpret_cast<float*>(dst->data);
    const int64_t y_stride = dst->nb[1] / sizeof(float);
    const float* x_base = reinterpret_cast<const float*>(x->data);
    const int64_t x_tstride = x->nb[1] / sizeof(float);  // 沿 t 的元素步进（= C）

    const int64_t per = (t_len + nth - 1) / nth;
    const int64_t t0 = ith * per;
    const int64_t t1 = std::min(t0 + per, t_len);

    for (int64_t t = t0; t < t1; ++t) {
#if defined(__ARM_NEON)
        const int64_t n_vec = channels / 4;
        float32x4_t acc[96 / 4];
        for (int64_t v = 0; v < n_vec; ++v) {
            acc[v] = vdupq_n_f32(0.0f);
        }
        for (int64_t k = 0; k < kernel; ++k) {
            const int64_t st = t + k - causal;
            if (st < 0) {
                continue;
            }
            const float* xk = x_base + st * x_tstride;
            const float* wk = wt + k * channels;
            for (int64_t v = 0; v < n_vec; ++v) {
                acc[v] = vfmaq_f32(acc[v], vld1q_f32(xk + v * 4), vld1q_f32(wk + v * 4));
            }
        }
        float32x4_t s = vdupq_n_f32(bias_val);
        for (int64_t v = 0; v < n_vec; ++v) {
            s = vaddq_f32(s, acc[v]);
        }
        float sum = vaddvq_f32(s);
        // 标量尾（C % 4 ≠ 0；当前模型 C=96 不触发）
        for (int64_t c = n_vec * 4; c < channels; ++c) {
            for (int64_t k = 0; k < kernel; ++k) {
                const int64_t st = t + k - causal;
                if (st >= 0 && st < t_len) {
                    sum += wt[k * channels + c] * x_base[st * x_tstride + c];
                }
            }
        }
        y[t * y_stride] = sum;
#else
        float sum = bias_val;
        for (int64_t k = 0; k < kernel; ++k) {
            const int64_t st = t + k - causal;
            if (st < 0 || st >= t_len) {
                continue;
            }
            const float* xk = x_base + st * x_tstride;
            const float* wk = wt + k * channels;
            for (int64_t c = 0; c < channels; ++c) {
                sum += xk[c] * wk[c];
            }
        }
        y[t * y_stride] = sum;
#endif
    }
}

}  // namespace

// L2 snake：默认融合单节点（Neon 多项式 sin；VOXCPM_SNAKE_LUT=1 可切 sin²
// LUT 查表，默认关——A720 实测更慢）；VOXCPM_SNAKE_FUSED=0 时回退 5 节点链
// （MUL→SIN→SQR→MUL→ADD）。
// holder 由调用方（AudioVAE 成员函数）传入，持有 op data 至图生命周期结束。
ggml_tensor* snake_l2(ggml_context* ctx, ggml_tensor* x, ggml_tensor* alpha_f32, ggml_tensor* inv_f32,
                      std::deque<std::unique_ptr<AudioVAESnakeOpData>>& holder) {
    if (snake_fuse_enabled()) {
        VOXCPM_ASSERT(alpha_f32->type == GGML_TYPE_F32 && inv_f32->type == GGML_TYPE_F32);
        auto op = std::make_unique<AudioVAESnakeOpData>();
        op->alpha = static_cast<const float*>(alpha_f32->data);
        op->inv = static_cast<const float*>(inv_f32->data);
        void* op_ptr = op.get();
        holder.push_back(std::move(op));
        return ggml_map_custom1(ctx, x, snake_fused_l2_custom, GGML_N_TASKS_MAX, op_ptr);
    }
    const int64_t channels = ggml_nelements(alpha_f32);
    ggml_tensor* a3 = ggml_reshape_3d(ctx, alpha_f32, channels, 1, 1);
    ggml_tensor* i3 = ggml_reshape_3d(ctx, inv_f32, channels, 1, 1);
    ggml_tensor* ax = ggml_mul(ctx, x, a3);
    ggml_tensor* s = ggml_sin(ctx, ax);
    return ggml_add(ctx, x, ggml_mul(ctx, ggml_sqr(ctx, s), i3));
}

// L2 pw k1 + bias：x [Cin, T, 1] → [Cout, T, 1]。
// k1 的 im2col 恰为 x^T，故 mul_mat(w[Cin,Cout], XT) 直接给出 L2 输出。
// 权重布局：
//   - q4_0/q8_0：量化端已折成 2D [Cin, Cout]（K=1 时 K*Cin=Cin）
//   - FP16 统一 GGUF：仍为 3D [K, Cin, Cout]=[1, Cin, Cout]，此处与 L1
//     resolve_conv1d_spec 一样归一成 2D，避免 cin=w->ne[0]=1 误读崩溃。
ggml_tensor* pointwise_l2(ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight, ggml_tensor* bias_f32) {
    const AudioVAEConv1DSpec spec = resolve_conv1d_spec(weight, /*expected_kernel=*/1);
    VOXCPM_ASSERT(spec.kernel == 1);
    ggml_tensor* w2 = reshape_conv1d_weight_2d(ctx, weight, spec);  // [Cin, Cout]
    const int64_t cin = w2->ne[0];
    const int64_t cout = w2->ne[1];
    const int64_t t_len = x->ne[1];
    VOXCPM_ASSERT(x->ne[0] == cin);
    ggml_tensor* xt = ggml_reshape_2d(ctx, x, cin, t_len);
    ggml_tensor* y = ggml_mul_mat(ctx, w2, xt);  // [Cout, T]
    ggml_tensor* y3 = ggml_reshape_3d(ctx, y, cout, t_len, 1);
    if (bias_f32 == nullptr) {
        return y3;
    }
    const int64_t cout_n = ggml_nelements(bias_f32);
    VOXCPM_ASSERT(cout_n == cout);
    ggml_tensor* b3 = ggml_reshape_3d(ctx, bias_f32, cout_n, 1, 1);
    return ggml_add(ctx, y3, b3);
}

}  // namespace

// 融合 snake：y[c] = x[c] + inv[c]·sin²(alpha[c]·x[c])，单节点替代
// MUL→SIN→SQR→MUL→ADD 五节点（省 4 次全尺寸临时物化 + 标量 libm sin）。
// 沿 L2 连续通道 Neon 4×F32；按 t 行切分线程。sin 默认 Neon 多项式；
// VOXCPM_SNAKE_LUT=1 时改 sin² LUT 查表（默认关，A720 实测更慢——见
// snake_lut_enabled 注释）。（回调声明见 audio-vae.h。）
void snake_fused_l2_custom(ggml_tensor* dst, const ggml_tensor* x, int ith, int nth, void* userdata) {
    const auto* op = static_cast<const AudioVAESnakeOpData*>(userdata);
    const int64_t channels = x->ne[0];  // L2：通道在 ne[0]（连续）
    const int64_t t_len = x->ne[1];
    const int64_t batch = x->ne[2];
    VOXCPM_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    VOXCPM_ASSERT(x->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));

    const int64_t rows = t_len * batch;
    const int64_t rows_per = (rows + nth - 1) / nth;
    const int64_t r0 = ith * rows_per;
    const int64_t r1 = std::min(r0 + rows_per, rows);
    const bool use_lut = snake_lut_enabled();

    for (int64_t row = r0; row < r1; ++row) {
        const int64_t b = row / t_len;
        const int64_t t = row % t_len;
        const float* xr =
            reinterpret_cast<const float*>(static_cast<const uint8_t*>(x->data) + b * x->nb[2] + t * x->nb[1]);
        float* yr = reinterpret_cast<float*>(static_cast<uint8_t*>(dst->data) + b * dst->nb[2] + t * dst->nb[1]);
        const float* alpha = op->alpha;
        const float* inv = op->inv;
        int64_t c = 0;
#if defined(__ARM_NEON)
        if (use_lut) {
            for (; c + 4 <= channels; c += 4) {
                const float32x4_t a = vld1q_f32(alpha + c);
                const float32x4_t iv = vld1q_f32(inv + c);
                const float32x4_t v = vld1q_f32(xr + c);
                const float32x4_t s2 = snake_lut_sinsqv4(vmulq_f32(a, v));
                vst1q_f32(yr + c, vfmaq_f32(v, s2, iv));  // x + sin²(αx)·inv
            }
        } else {
            for (; c + 4 <= channels; c += 4) {
                const float32x4_t a = vld1q_f32(alpha + c);
                const float32x4_t iv = vld1q_f32(inv + c);
                const float32x4_t v = vld1q_f32(xr + c);
                const float32x4_t s = snake_poly_sinv4(vmulq_f32(a, v));
                vst1q_f32(yr + c, vfmaq_f32(v, vmulq_f32(s, s), iv));  // x + s²·inv
            }
        }
#endif
        if (use_lut) {
            for (; c < channels; ++c) {
                yr[c] = xr[c] + snake_lut_sinsqf(alpha[c] * xr[c]) * inv[c];
            }
        } else {
            for (; c < channels; ++c) {
                const float s = snake_poly_sinf(alpha[c] * xr[c]);
                yr[c] = xr[c] + s * s * inv[c];
            }
        }
    }
}

ggml_tensor* AudioVAE::residual_unit_forward_l2(ggml_context* ctx, ggml_tensor* x, const ResidualUnitWeights& weights,
                                                int dilation, AudioVAEStreamWiring* w, int site) const {
    auto op = std::make_unique<AudioVAEDepthwiseConvOpData>();
    op->stride = 1;
    op->dilation = dilation;
    op->padding = ((7 - 1) * dilation) / 2;
    AudioVAEDepthwiseConvOpData* op_ptr = op.get();
    depthwise_ops_.push_back(std::move(op));

    ggml_tensor* h = snake_l2(ctx, x, lookup_derived(std::string(weights.snake1_alpha->name) + "/f32"),
                              lookup_derived(std::string(weights.snake1_alpha->name) + "/f32/inv"), snake_ops_);
    // 增量模式：snake1 输出前垫 state_in（尾 6d 帧历史），dw 作用于拼接结果
    // （隐式零 pad 语义不变），输出尾切 t 列——新位置 u∈[p,p+t) 的 taps
    // [u−6d, u] ⊂ 状态∪新帧，与离线整序列逐位相同；t<p 时 state_out 尾段
    // 含旧状态样本，恰为真实边界。
    ggml_tensor* dw_in = h;
    int64_t t_keep = h->ne[1];
    if (w != nullptr) {
        const int64_t p = 6 * dilation;
        dw_in = ggml_concat(ctx, w->state_in[static_cast<size_t>(site)], h, 1);
        w->state_out.push_back(
            ggml_view_3d(ctx, dw_in, dw_in->ne[0], p, 1, dw_in->nb[1], p * dw_in->nb[1], t_keep * dw_in->nb[1]));
    }
    h = ggml_map_custom3(
        ctx, dw_in,
        dw_f32_enabled() ? lookup_derived(std::string(weights.conv1_weight->name) + "/dwf32") : weights.conv1_weight,
        dw_f32_enabled() ? lookup_derived(std::string(weights.conv1_bias->name) + "/f32") : weights.conv1_bias,
        depthwise_conv_l2_custom, GGML_N_TASKS_MAX, op_ptr);
    if (w != nullptr) {
        // 尾切 t_keep 列（显式 nb2=ne1*nb1：下游 pointwise_l2 的 reshape_2d
        // 断言输入完全连续）
        h = ggml_view_3d(ctx, h, h->ne[0], t_keep, 1, h->nb[1], t_keep * h->nb[1], (h->ne[1] - t_keep) * h->nb[1]);
    }
    h = snake_l2(ctx, h, lookup_derived(std::string(weights.snake2_alpha->name) + "/f32"),
                 lookup_derived(std::string(weights.snake2_alpha->name) + "/f32/inv"), snake_ops_);
    h = pointwise_l2(ctx, h, weights.conv2_weight, lookup_derived(std::string(weights.conv2_bias->name) + "/f32"));

    // 残差对齐（L1 版对齐时间轴 ne[0]，L2 下时间在 ne[1]）
    if (x->ne[1] != h->ne[1]) {
        const int64_t target = std::min<int64_t>(x->ne[1], h->ne[1]);
        x = ggml_view_3d(ctx, x, x->ne[0], target, x->ne[2], x->nb[1], x->nb[2], 0);
        h = ggml_view_3d(ctx, h, h->ne[0], target, h->ne[2], h->nb[1], h->nb[2], 0);
    }
    return ggml_add(ctx, x, h);
}

ggml_tensor* AudioVAE::sample_rate_condition_forward_l2(ggml_context* ctx, ggml_tensor* x,
                                                        const DecoderBlockWeights::SampleRateConditionWeights& weights,
                                                        ggml_tensor* sr_bucket) const {
    if (!weights.active()) {
        return x;
    }
    // 当前模型未携带 sr_cond 权重（实测 0 张量），此路径仅在带权重的模型上生效。
    // L2 语义：embed get_rows → [C, 1, 1] 广播（省 REPEAT）。
    VOXCPM_ASSERT(sr_bucket != nullptr && sr_bucket->type == GGML_TYPE_I32);
    ggml_tensor* conditioned = x;
    if (config_.cond_type == "scale_bias" || config_.cond_type == "scale_bias_init") {
        ggml_tensor* scale = ggml_get_rows(ctx, weights.scale_embed, sr_bucket);
        ggml_tensor* bias = ggml_get_rows(ctx, weights.bias_embed, sr_bucket);
        conditioned = ggml_add(ctx, ggml_mul(ctx, conditioned, ggml_reshape_3d(ctx, scale, scale->ne[0], 1, 1)),
                               ggml_reshape_3d(ctx, bias, bias->ne[0], 1, 1));
    } else if (config_.cond_type == "add") {
        ggml_tensor* cond = ggml_get_rows(ctx, weights.cond_embed, sr_bucket);
        conditioned = ggml_add(ctx, conditioned, ggml_reshape_3d(ctx, cond, cond->ne[0], 1, 1));
    } else {
        VOXCPM_ASSERT(false && "unsupported cond_type in L2 decoder");
    }

    if (weights.out_weight != nullptr) {
        conditioned = snake_l2(ctx, conditioned, lookup_derived(std::string(weights.out_snake_alpha->name) + "/f32"),
                               lookup_derived(std::string(weights.out_snake_alpha->name) + "/f32/inv"), snake_ops_);
        conditioned = pointwise_l2(ctx, conditioned, weights.out_weight,
                                   lookup_derived(std::string(weights.out_bias->name) + "/f32"));
    }
    return conditioned;
}

ggml_tensor* AudioVAE::decoder_block_forward_l2(ggml_context* ctx, ggml_tensor* x, const DecoderBlockWeights& weights,
                                                ggml_tensor* sr_bucket, int stride, AudioVAEStreamWiring* w,
                                                int site_base) const {
    x = sample_rate_condition_forward_l2(ctx, x, weights.sr_cond, sr_bucket);
    x = snake_l2(ctx, x, lookup_derived(std::string(weights.snake_alpha->name) + "/f32"),
                 lookup_derived(std::string(weights.snake_alpha->name) + "/f32/inv"), snake_ops_);

    // convT：行重排派生 W_A/W_B + lowering（尾部 crop 内建）
    // 增量模式：输入前垫 1 帧状态（上次调用的末帧），convT 输出头 s 列
    // （= w_i·x_prev，与上次调用尾部逐位相同）丢弃，新输出即余下 s·t 列——
    // Y'[(τ'+1)s+i] = w_i·x_new[τ'] + w_{s+i}·(τ'==0 ? x_prev : x_new[τ'−1])
    const std::string wn(weights.conv_weight->name);
    const std::string bn(weights.conv_bias->name);
    if (w != nullptr) {
        const int64_t t = x->ne[1];
        ggml_tensor* xp = ggml_concat(ctx, w->state_in[static_cast<size_t>(site_base)], x, 1);
        w->state_out.push_back(ggml_view_3d(ctx, xp, xp->ne[0], 1, 1, xp->nb[1], xp->nb[1], t * xp->nb[1]));
        x = xp;
    }
    x = causal_transpose_conv1d_l2(ctx, x, lookup_derived(wn + "/wcat"), lookup_derived(bn + "/f32"), stride,
                                   w != nullptr ? stride : 0);

    x = residual_unit_forward_l2(ctx, x, weights.res0, 1, w, w ? site_base + 1 : -1);
    x = residual_unit_forward_l2(ctx, x, weights.res1, 3, w, w ? site_base + 2 : -1);
    x = residual_unit_forward_l2(ctx, x, weights.res2, 9, w, w ? site_base + 3 : -1);
    return x;
}

ggml_tensor* AudioVAE::decode_tensor_l2(ggml_context* ctx, ggml_tensor* z, ggml_tensor* sr_bucket,
                                        AudioVAEStreamWiring* w, int64_t t_new) const {
    // 入口 [T, C, 1]（L1 latent）→ L2 [C, T, 1]
    ggml_tensor* x = ggml_cont(ctx, ggml_permute(ctx, z, 1, 0, 2, 3));

    // model.0 dw k7（增量模式输入已含历史前缀）：dw 后尾切 t_new 列，
    // 前 p0=kStreamLatentHistory 列是对历史帧的重算（taps [u−6, u] ⊂ 前垫
    // latent 历史，与离线逐位相同），直接丢弃。
    // model.0：dw k7（causal pad 3）
    {
        auto op = std::make_unique<AudioVAEDepthwiseConvOpData>();
        op->stride = 1;
        op->dilation = 1;
        op->padding = 3;
        AudioVAEDepthwiseConvOpData* op_ptr = op.get();
        depthwise_ops_.push_back(std::move(op));
        x = ggml_map_custom3(
            ctx, x,
            dw_f32_enabled() ? lookup_derived(std::string(weights_.decoder_model_0_weight->name) + "/dwf32")
                             : weights_.decoder_model_0_weight,
            dw_f32_enabled() ? lookup_derived("decoder.model.0.bias/f32") : weights_.decoder_model_0_bias,
            depthwise_conv_l2_custom, GGML_N_TASKS_MAX, op_ptr);
    }
    // 增量模式：model.0 输出尾切 t_new 列——前 p0=kStreamLatentHistory 列是对
    // 历史帧的重算（taps [u−6, u] ⊂ 前垫 latent 历史，与离线逐位相同），直接
    // 丢弃。显式 nb2=ne1*nb1：下游 pointwise_l2 的 reshape_2d 断言完全连续。
    if (w != nullptr) {
        const int64_t p0 = x->ne[1] - t_new;  // = kStreamLatentHistory
        x = ggml_view_3d(ctx, x, x->ne[0], t_new, 1, x->nb[1], t_new * x->nb[1], p0 * x->nb[1]);
    }

    // model.1：pw 64→1536（K=1 短路，替代 im2col 路径）
    // L2 布局（[C,T,1]，通道最快维）下激活本身就是 XT [Cin, T]——一次 reshape_2d 视图（零拷贝）直接喂 GEMM，省掉 im2col
    // 展开和尾部转置
    x = pointwise_l2(ctx, x, weights_.decoder_model_1_weight, lookup_derived("decoder.model.1.bias/f32"));

    const bool has_sr_conditioning =
        std::any_of(weights_.decoder_blocks.begin(), weights_.decoder_blocks.end(),
                    [](const DecoderBlockWeights& block) { return block.sr_cond.active(); });

    for (size_t i = 0; i < weights_.decoder_blocks.size(); ++i) {
        x = decoder_block_forward_l2(ctx, x, weights_.decoder_blocks[i], has_sr_conditioning ? sr_bucket : nullptr,
                                     config_.decoder_rates[i], w, static_cast<int>(4 * i));
    }

    // final snake → final conv k7（B4：L2 自定义核，省 im2col ~10MB/步）→ tanh
    x = snake_l2(ctx, x, lookup_derived("decoder.final.alpha/f32"), lookup_derived("decoder.final.alpha/f32/inv"),
                 snake_ops_);
    if (w != nullptr) {
        // 增量模式：final snake 输出前垫尾 6 采样状态（末站点，下标 =
        // 4·num_decoder_blocks），final conv taps st=t+k−6 在 t≥6 时全落真实
        // 历史；取 0 通道行尾 t_audio 个采样
        const size_t site = 4 * weights_.decoder_blocks.size();
        const int64_t C = x->ne[0];
        const int64_t t_audio = x->ne[1];
        ggml_tensor* xp = ggml_concat(ctx, w->state_in[site], x, 1);  // [C, 6+t_audio]
        w->state_out.push_back(ggml_view_3d(ctx, xp, C, 6, 1, xp->nb[1], 6 * xp->nb[1], t_audio * xp->nb[1]));
        x = ggml_map_custom3(ctx, xp, weights_.decoder_final_conv_weight, lookup_derived("decoder.final.bias/f32"),
                             final_conv_k7_l2_custom, GGML_N_TASKS_MAX, nullptr);
        x = ggml_view_2d(ctx, x, 1, t_audio, x->nb[1], 6 * x->nb[1]);
    } else {
        x = ggml_map_custom3(ctx, x, weights_.decoder_final_conv_weight, lookup_derived("decoder.final.bias/f32"),
                             final_conv_k7_l2_custom, GGML_N_TASKS_MAX, nullptr);
        // dst 与 x 同形 [C,T]：取第 0 通道行 [1,T]（stride 视图，tanh 逐元素
        // 支持 strided，无需 cont）
        x = ggml_view_2d(ctx, x, 1, x->ne[1], x->nb[1], 0);
    }
    return ggml_tanh(ctx, x);
}

// L2 convT lowering（Stage 4b：单 GEMM）：x [Cin, T, 1] → [Cout, T*s, 1]
//   F_cat = mul_mat(W_cat[Cin, K·Cout], XT) → [K·Cout, T]，行 = k*Cout + cout
//   FC3   = reshape_3d(F_cat, Cout, K, T)   // (c, k, t)
//   FA3   = view(FC3, k∈[0,s))，FB3 = view(FC3, k∈[s,2s))   // 连续行视图
//   D     = add(view(FA3, t∈[1,T)), view(FB3, t∈[0,T-1)))   // [Cout, s, T-1]
//   D2    = reshape_2d(D, Cout, (T-1)·s)
//   Y     = concat(view(FA3, [Cout, s], t=0), D2, dim=1)    // [Cout, T·s]
// 尾部 s 样本（原 convT crop 语义）内建丢弃。
// drop_head_cols（增量流式）：输入已前垫 1 帧状态 x_prev 时，Y 的头 s 列 =
// w_i·x_prev（与上次调用尾部逐位相同的重算），view 丢弃之，余下 s·(T−1)
// 列恰为新增帧输出（Y'[(τ'+1)s+i]=w_i·x_new[τ']+w_{s+i}·(τ'==0 ? x_prev : …)）。
ggml_tensor* AudioVAE::causal_transpose_conv1d_l2(ggml_context* ctx, ggml_tensor* x, ggml_tensor* wcat,
                                                  ggml_tensor* bias_f32, int stride, int64_t drop_head_cols) const {
    const int64_t cin = wcat->ne[0];
    const int64_t k_cout = wcat->ne[1];  // K*Cout
    const int64_t t_len = x->ne[1];
    const int K = 2 * stride;
    VOXCPM_ASSERT(x->ne[0] == cin);
    VOXCPM_ASSERT(k_cout % K == 0);
    const int64_t cout_n = k_cout / K;

    // 增量模式：convT 输入前垫 1 帧状态后，入口 xt 是 concat 视图（nb[2]
    // 有空洞），ggml_reshape 断言完全连续会失败——用显式 nb 的 2D/3D 视图
    // 实现同一重排（[Cin,T,1] 行主序内存与 [Cin,T] 2D 视图逐字节等价）
    ggml_tensor* xt = ggml_view_2d(ctx, x, cin, t_len, x->nb[1], 0);
    ggml_tensor* fc = ggml_mul_mat(ctx, wcat, xt);                                            // [K·Cout, T]
    ggml_tensor* fc3 = ggml_view_3d(ctx, fc, cout_n, K, t_len, fc->nb[1], fc->nb[1] * K, 0);  // (c, k, t)
    const size_t nb1 = sizeof(float) * cout_n;
    const size_t nb2 = nb1 * K;
    // FA3/FB3 = FC3 的连续行块（各 s·Cout 行），零拷贝
    ggml_tensor* fa3 = ggml_view_3d(ctx, fc3, cout_n, stride, t_len, nb1, nb2, 0);
    ggml_tensor* fb3 = ggml_view_3d(ctx, fc3, cout_n, stride, t_len, nb1, nb2, nb1 * stride);

    ggml_tensor* va = ggml_view_3d(ctx, fa3, cout_n, stride, t_len - 1, nb1, nb2,
                                   nb2);  // t ∈ [1, T)
    ggml_tensor* vb = ggml_view_3d(ctx, fb3, cout_n, stride, t_len - 1, nb1, nb2, 0);
    ggml_tensor* d = ggml_add(ctx, va, vb);
    ggml_tensor* d2 = ggml_reshape_2d(ctx, d, cout_n, (t_len - 1) * stride);
    ggml_tensor* head = ggml_view_2d(ctx, fa3, cout_n, stride, nb1, 0);
    ggml_tensor* y = ggml_concat(ctx, head, d2, 1);  // [Cout, T*s]
    // 增量模式：丢弃 head 的 s 列旧输出（见函数头注释）
    if (drop_head_cols > 0) {
        VOXCPM_ASSERT(y->ne[1] > drop_head_cols);
        y = ggml_view_2d(ctx, y, cout_n, y->ne[1] - drop_head_cols, y->nb[1], drop_head_cols * y->nb[1]);
    }

    // reshape_2d 断言 ggml_is_contiguous；drop_head_cols>0 时 y3 是显式 nb
    // 视图（nb[2]=nb[1]*ne[1]，完全连续），安全
    ggml_tensor* y3 = ggml_view_3d(ctx, y, cout_n, y->ne[1], 1, y->nb[1], y->nb[1] * y->ne[1], 0);
    if (bias_f32 == nullptr) {
        return y3;
    }
    ggml_tensor* b3 = ggml_reshape_3d(ctx, bias_f32, ggml_nelements(bias_f32), 1, 1);
    return ggml_add(ctx, y3, b3);
}

}  // namespace voxcpm
