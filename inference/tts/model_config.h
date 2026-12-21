/**
 * @file model_config.h
 * @brief 模型配置交叉校验与采样率/patch 长度推导（TtsEngine §2 load_models 的纯判定部分）
 *
 * 自 tts_engine.cpp 的 load_models 提取，生产路径与 tests/model_config_test.cpp 共用。
 * 只含判定：返回空串表示通过，诊断文本与原 die 文案一致； GGUF 读取与 die 仍在引擎。
 * 除 config.h（纯 std）外不依赖 ggml。
 */

#ifndef VOXCPM_MODEL_CONFIG_H
#define VOXCPM_MODEL_CONFIG_H

#include <string>

#include "voxcpm/config.h"

namespace voxcpm {
namespace model_config {

// manifest 的声明值只做交叉校验（未给的键不比较）；采样率与 patch 采样点数以 GGUF 为准。
struct ManifestDecl {
    bool has_sample_rate = false;
    bool has_patch_len = false;
    int sample_rate = 0;
    int patch_len_samples = 0;
};

// 由 VAE 配置与 DiT patch_size 推导运行期参数：patch_len = hop × patch_size。
struct Derived {
    int sample_rate = 0;  // output_sample_rate()
    int hop = 0;          // encoder_rates 乘积
    int patch_len = 0;    // 每 AR 帧的采样点数
};

inline Derived derive(const AudioVAEConfig& vae, int patch_size) {
    Derived d;
    d.sample_rate = vae.output_sample_rate();
    d.hop = vae.hop_length();
    d.patch_len = d.hop * patch_size;
    return d;
}

// decode_vae_input 按 patch_len 切片的假设：encoder_rates 乘积 == decoder_rates 乘积。
inline std::string check_vae_rates(const AudioVAEConfig& vae) {
    const int hop = vae.hop_length();
    if (hop != vae.decode_hop_length())
        return "encoder_rates 乘积 " + std::to_string(hop) + " ≠ decoder_rates 乘积 " +
               std::to_string(vae.decode_hop_length()) + "（decode_vae_input 按 patch_len 切片的假设不成立）";
    return {};
}

// manifest 声明值与 GGUF 推导值不一致即退出（夹具与模型不匹配，须重录 assets/mock）。
inline std::string check_manifest(const ManifestDecl& manifest, const Derived& gguf) {
    if (manifest.has_sample_rate && manifest.sample_rate != gguf.sample_rate)
        return "manifest sample_rate=" + std::to_string(manifest.sample_rate) + " ≠ GGUF " +
               std::to_string(gguf.sample_rate) + "（夹具与模型不匹配，请重录 assets/mock）";
    if (manifest.has_patch_len && manifest.patch_len_samples != gguf.patch_len)
        return "manifest patch_len_samples=" + std::to_string(manifest.patch_len_samples) + " ≠ GGUF hop×patch_size " +
               std::to_string(gguf.patch_len) + "（夹具与模型不匹配，请重录 assets/mock）";
    return {};
}

inline std::string check_hidden_sizes(int base_hidden, int residual_hidden, int dit_hidden) {
    if (residual_hidden != base_hidden || dit_hidden != base_hidden) return "base/residual/dit hidden_size 不一致";
    return {};
}

inline std::string check_kv_capacity(int base_max_length, int residual_max_length) {
    if (residual_max_length != base_max_length) return "base/residual KV 容量不一致";
    return {};
}

// prompt_feat 切片口径依赖 DiT in_channels 与 FeatEncoder in_dim 相等。
inline std::string check_in_channels(int dit_in_channels, int feat_in_dim) {
    if (dit_in_channels != feat_in_dim)
        return "DiT in_channels 与 feat in_dim 不一致（prompt_feat 切片口径依赖二者相等）";
    return {};
}

}  // namespace model_config
}  // namespace voxcpm

#endif  // VOXCPM_MODEL_CONFIG_H
