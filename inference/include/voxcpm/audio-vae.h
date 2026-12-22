#ifndef VOXCPM_AUDIO_VAE_H
#define VOXCPM_AUDIO_VAE_H

#include <deque>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "voxcpm/common.h"
#include "voxcpm/config.h"
#include "voxcpm/context.h"

namespace voxcpm {

class VoxCPMBackend;
class VoxCPMWeightStore;
struct AudioVAEDepthwiseConvOpData;

// 融合 snake 自定义算子（ggml_map_custom1）的参数：alpha/inv 为 [C] F32
// 派生权重。回调沿 L2 连续通道 Neon 4×F32 计算 y = x + inv·sin²(alpha·x)。
struct AudioVAESnakeOpData {
    const float* alpha = nullptr;
    const float* inv = nullptr;
};

// 融合 snake 的 ggml custom1 回调
void snake_fused_l2_custom(ggml_tensor* dst, const ggml_tensor* x, int ith, int nth, void* userdata);

// ===== 增量流式解码（VAE 版 KV cache）=====
// decoder 全部卷积严格因果（零 lookahead），故每个带时间维的卷积只需缓存
// 边界历史即可与离线整序列解码严格等价，每步只解新增 latent 帧。
// model.0 dw 的"状态"就是 latent 本身：由调用方在 z 前垫 kStreamLatentHistory
// 帧历史（host 侧拼装），不进状态库。

// 单个状态站点规格（时间维尾段长度 + 通道数）
struct AudioVAEStreamSiteSpec {
    int64_t channels = 0;
    int64_t frames = 0;  // 尾段帧数（convT=1 / res dw=6·dilation / final conv=6）
};

// host 侧状态影子库：站点数 4·blocks+1（每 block 1 convT + 3 res dw，末尾 1 final conv）；
// VoxCPM1.5 5 块=21。
// 站点序：每 block b（b=0..blocks−1）按 [convT, res0(d1), res1(d3), res2(d9)] 排，
// 末尾为 final conv。每次 compute 后 tensor_get 回影子、下次 compute 前
// tensor_set 进图（满足共享 gallocr arena 的"最后一刻写入"纪律）。
struct AudioVAEStreamBank {
    std::vector<std::vector<float>> sites;  // 与 site specs 一一对应
    void reset() {
        for (auto& s : sites) std::fill(s.begin(), s.end(), 0.0f);
    }
};

// 图内接线：decode_stream 填充；state_in 为图输入张量，state_out 为
// concat 尾段视图（set_output 钉住 view_src，compute 后 tensor_get 读取）。
struct AudioVAEStreamWiring {
    int split_sites = 0;
    int fused_residual = 0, fused_overlap = 0;
    std::vector<ggml_tensor*> state_in;
    std::vector<ggml_tensor*> state_out;
};

struct ResidualUnitWeights {
    ggml_tensor* snake1_alpha = nullptr;
    ggml_tensor* conv1_weight = nullptr;
    ggml_tensor* conv1_bias = nullptr;
    ggml_tensor* snake2_alpha = nullptr;
    ggml_tensor* conv2_weight = nullptr;
    ggml_tensor* conv2_bias = nullptr;
};

struct DecoderBlockWeights {
    struct SampleRateConditionWeights {
        ggml_tensor* scale_embed = nullptr;
        ggml_tensor* bias_embed = nullptr;
        ggml_tensor* cond_embed = nullptr;
        ggml_tensor* out_snake_alpha = nullptr;
        ggml_tensor* out_weight = nullptr;
        ggml_tensor* out_bias = nullptr;

        bool active() const {
            return scale_embed != nullptr || bias_embed != nullptr || cond_embed != nullptr;
        }
    };

    SampleRateConditionWeights sr_cond;
    ggml_tensor* snake_alpha = nullptr;
    ggml_tensor* conv_weight = nullptr;
    ggml_tensor* conv_bias = nullptr;
    ResidualUnitWeights res0;
    ResidualUnitWeights res1;
    ResidualUnitWeights res2;
};

struct AudioVAEWeights {
    ggml_tensor* decoder_model_0_weight = nullptr;
    ggml_tensor* decoder_model_0_bias = nullptr;
    ggml_tensor* decoder_model_1_weight = nullptr;
    ggml_tensor* decoder_model_1_bias = nullptr;
    std::vector<DecoderBlockWeights> decoder_blocks;
    ggml_tensor* decoder_final_snake_alpha = nullptr;
    ggml_tensor* decoder_final_conv_weight = nullptr;
    ggml_tensor* decoder_final_conv_bias = nullptr;
};

class AudioVAE {
   public:
    explicit AudioVAE(const AudioVAEConfig& config = AudioVAEConfig());
    ~AudioVAE();

    AudioVAE(const AudioVAE&) = delete;
    AudioVAE& operator=(const AudioVAE&) = delete;

    // 统一 GGUF 仅包含 AudioVAE 解码权重。
    bool load_from_store(const std::shared_ptr<VoxCPMWeightStore>& store);

    ggml_tensor* decode(VoxCPMContext& ctx, ggml_tensor* z);
    void prepare_decode_inputs(VoxCPMBackend& backend) const;

    /**
     * @brief 构建 decoder 派生权重（幂等，首帧 decode 前调用一次）
     *
     * 派生内容：convT 权重重排为单次 GEMM 使用的 W_cat、
     * bias/alpha 的 F32 化、inv = 1/(alpha+eps)（折叠 snake 除法）。
     * 派生张量整体常驻 CPU buft 上的持久 buffer，服务 L2 decoder 图。
     */
    bool ensure_derived_weights(VoxCPMBackend& backend, int alternate_threads = 0);
    ggml_tensor* lookup_derived(const std::string& key) const;

    // ---- 增量流式解码（默认 CPU 单图路径；--vae-window 走旧窗口模式）----
    static constexpr int64_t kStreamLatentHistory = 6;  // model.0 dw k7 因果左邻域（d=1, pad 6）

    /**
     * @brief 增量解码图：z 为 [kStreamLatentHistory + t_new, C]（L1 布局，
     *        前 kStreamLatentHistory 帧为 latent 历史）。与 decode() 同构，
     *        另在 4·blocks+1 个卷积边界站点接线 state_in（图输入）/state_out（图输出）。
     *        输出音频 [1, t_new·hop]。
     *
     * 同一 AudioVAE 可先后构建多张共存图（稳态 T=patch_size·N 图 + 预热 T=2·patch_size 小图）：
     * 本函数**不清空** depthwise_ops_/snake_ops_（custom op userdata 生命周期
     * 覆盖所有存活图）。
     * @param w_out       状态接线存放处；nullptr 用内置稳态成员（stream_state_in_/out_）
     * @param sr_cond_out 非空时本图的 sr_bucket 输入张量写入 *sr_cond_out
     *        （且不触碰 last_decode_sr_cond_tensor_，调用方自行 tensor_set）；
     *        无 sr 条件时写 nullptr
     */
    ggml_tensor* decode_stream(VoxCPMContext& ctx, ggml_tensor* z, int64_t t_new, AudioVAEStreamWiring* w_out = nullptr,
                               ggml_tensor** sr_cond_out = nullptr);

    const std::vector<AudioVAEStreamSiteSpec>& stream_site_specs() const;  // 惰性构建（按 config_）
    void resize_stream_bank(AudioVAEStreamBank& bank) const;               // 分配并清零
    // w 默认 nullptr = 稳态图接线（内置成员）；预热图传 engine 侧保存的 wiring
    void prepare_stream_inputs(VoxCPMBackend& backend, const AudioVAEStreamBank& bank,
                               const AudioVAEStreamWiring* w = nullptr) const;  // tensor_set state_in
    void collect_stream_state(VoxCPMBackend& backend, AudioVAEStreamBank& bank,
                              const AudioVAEStreamWiring* w = nullptr) const;  // tensor_get state_out
    const std::vector<ggml_tensor*>& stream_state_out() const {
        return stream_state_out_;
    }  // 供 engine build_forward

    const AudioVAEConfig& config() const {
        return config_;
    }
    const AudioVAEWeights& weights() const {
        return weights_;
    }
    ggml_tensor* last_decode_sr_cond_tensor() const {
        return last_decode_sr_cond_tensor_;
    }
    int32_t last_decode_sr_bucket() const {
        return last_decode_sr_bucket_;
    }
    const void* shared_store_token() const {
        return shared_store_.get();
    }
    bool uses_shared_weights() const {
        return shared_store_ != nullptr;
    }

   private:
    // ---- Stage 2c：decoder L2 布局图（[C, T, 1]，通道在 ne[0]）专用前向 ----
    // 增量流式参数（默认 nullptr/-1 即旧窗口语义）：
    //   w            状态接线（state_in 前垫 + state_out 尾段输出）
    //   t_new        新增 latent 帧数（model.0 输出后尾切长度）
    //   site_base    block 状态站点起始下标（= 4·b）
    ggml_tensor* decode_tensor_l2(ggml_context* ctx, ggml_tensor* z, ggml_tensor* sr_bucket,
                                  AudioVAEStreamWiring* w = nullptr, int64_t t_new = -1) const;
    ggml_tensor* causal_transpose_conv1d_l2(ggml_context* ctx, ggml_tensor* x, ggml_tensor* wcat, ggml_tensor* bias_f32,
                                            int stride, int64_t drop_head_cols = 0) const;
    ggml_tensor* decoder_block_forward_l2(ggml_context* ctx, ggml_tensor* x, const DecoderBlockWeights& weights,
                                          ggml_tensor* sr_bucket, int stride, AudioVAEStreamWiring* w = nullptr,
                                          int site_base = 0) const;
    ggml_tensor* sample_rate_condition_forward_l2(ggml_context* ctx, ggml_tensor* x,
                                                  const DecoderBlockWeights::SampleRateConditionWeights& weights,
                                                  ggml_tensor* sr_bucket) const;
    ggml_tensor* residual_unit_forward_l2(ggml_context* ctx, ggml_tensor* x, const ResidualUnitWeights& weights,
                                          int dilation, AudioVAEStreamWiring* w = nullptr, int site = -1) const;

    bool load_decoder_weights(const VoxCPMWeightStore& store);

    AudioVAEConfig config_;
    AudioVAEWeights weights_;

    // Stage 2c 派生权重（decoder L2 图专用）：W_cat（convT 单 GEMM 权重）与
    // bias/alpha/inv/dw 的 F32 化，统一常驻一个 CPU ctx/buffer。
    struct Derived {
        ggml_context* ctx = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        std::map<std::string, ggml_tensor*> tensors;
        bool ready = false;
        int threads = 0;
        bool split_dw = false;
        bool fuse = false;
        std::vector<std::pair<ggml_context*, ggml_backend_buffer_t>> packed;
        std::map<ggml_tensor*, ggml_tensor*> pointwise;
    };
    Derived derived_;

    ggml_tensor* last_decode_sr_cond_tensor_ = nullptr;
    int32_t last_decode_sr_bucket_ = 0;

    // 增量流式解码：图内状态张量与站点规格（decode_stream 构建时填充）
    mutable std::vector<ggml_tensor*> stream_state_in_;
    mutable std::vector<ggml_tensor*> stream_state_out_;
    mutable std::vector<AudioVAEStreamSiteSpec> stream_site_specs_;
    // deque（而非 vector）：push_back 不搬迁既有元素，注册进图的 op data
    // 裸指针在后续 push 后保持有效（vector 扩容会使已注册指针悬垂）
    mutable std::deque<std::unique_ptr<AudioVAEDepthwiseConvOpData>> depthwise_ops_;
    mutable std::deque<std::unique_ptr<AudioVAESnakeOpData>> snake_ops_;
    std::shared_ptr<VoxCPMWeightStore> shared_store_;
};

}  // namespace voxcpm

#endif  // VOXCPM_AUDIO_VAE_H
