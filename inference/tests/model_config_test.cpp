/**
 * @file model_config_test.cpp
 * @brief 模型配置：采样率/patch 长度推导、manifest 交叉校验、通道与容量一致性（tts/model_config.h）
 *
 * 参数从测试夹具传入（AudioVAEConfig 默认值即 VoxCPM1.5 配置）；通用运行时仍从 GGUF 读取。
 * 校验函数返回空串表示通过，诊断文本与引擎 die 文案一致。不依赖 ggml 计算。
 */

#include "tts/model_config.h"

#include <string>

#include "test_utils.h"
#include "voxcpm/base-lm.h"
#include "voxcpm/config.h"
#include "voxcpm/feat-encoder.h"
#include "voxcpm/residual-lm.h"
#include "voxcpm/unified-cfm.h"

namespace {

using voxcpm::AudioVAEConfig;
namespace mc = voxcpm::model_config;

void voxcpm15_derivation() {
    AudioVAEConfig vae;  // 默认值即 VoxCPM1.5
    vt::expect_eq(vae.sample_rate, 44100, "VoxCPM1.5 采样率");
    vt::expect_eq(vae.output_sample_rate(), 44100, "输出采样率（out_sample_rate 缺省取 sample_rate）");
    vt::expect_eq(vae.hop_length(), 1764, "hop = 2·3·6·7·7");
    vt::expect_eq(vae.decode_hop_length(), 1764, "decoder_rates 乘积");
    const mc::Derived d = mc::derive(vae, /*patch_size=*/4);
    vt::expect_eq(d.sample_rate, 44100, "推导采样率 44100 Hz");
    vt::expect_eq(d.hop, 1764, "推导 hop 1764");
    vt::expect_eq(d.patch_len, 7056, "每 patch 7056 采样（VoxCPM1.5 patch_size=4）");
    vt::expect(mc::check_vae_rates(vae).empty(), "1.5 encoder/decoder rates 一致");
    // 每 AR 帧 160 ms
    vt::expect_eq(d.patch_len * 1000 / d.sample_rate, 160, "每帧 160 ms");
    // out_sample_rate 覆盖输出采样率
    vae.out_sample_rate = 48000;
    vt::expect_eq(mc::derive(vae, 4).sample_rate, 48000, "out_sample_rate 覆盖");
    vae.out_sample_rate = 0;
    // sr 分桶：边界 {20000, 30000, 40000}
    vt::expect_eq(vae.sr_bin_bucket_count(), 4, "分桶数");
    vt::expect_eq(vae.sample_rate_bucket(16000), 0, "16 kHz → 桶 0");
    vt::expect_eq(vae.sample_rate_bucket(20000), 0, "20000 → 桶 0（> 边界才升桶）");
    vt::expect_eq(vae.sample_rate_bucket(25000), 1, "25 kHz → 桶 1");
    vt::expect_eq(vae.sample_rate_bucket(44100), 3, "44.1 kHz → 桶 3");
}

void rejects_vae_rate_mismatch() {
    AudioVAEConfig vae;
    vae.decoder_rates = {7, 7, 6, 3, 3};  // 乘积 2646 ≠ 1764
    const std::string err = mc::check_vae_rates(vae);
    vt::expect(err.find("encoder_rates 乘积 1764") != std::string::npos &&
                   err.find("decoder_rates 乘积 2646") != std::string::npos,
               "rates 不一致须拒绝：" + err);
}

void manifest_cross_check() {
    const AudioVAEConfig vae;
    const mc::Derived d = mc::derive(vae, 4);
    // 未给的键不比较
    mc::ManifestDecl absent;
    absent.sample_rate = 16000;  // 垃圾值但未声明
    absent.patch_len_samples = 1280;
    vt::expect(mc::check_manifest(absent, d).empty(), "manifest 未声明时不校验");
    // 一致通过
    mc::ManifestDecl ok{true, true, 44100, 7056};
    vt::expect(mc::check_manifest(ok, d).empty(), "manifest 与 GGUF 一致");
    // 旧模型夹具残留：采样率 / patch 长度冲突各自报错
    mc::ManifestDecl sr{true, false, 16000, 0};
    const std::string e1 = mc::check_manifest(sr, d);
    vt::expect(
        e1.find("manifest sample_rate=16000") != std::string::npos && e1.find("≠ GGUF 44100") != std::string::npos,
        "采样率冲突须拒绝：" + e1);
    mc::ManifestDecl pl{false, true, 0, 1280};
    const std::string e2 = mc::check_manifest(pl, d);
    vt::expect(
        e2.find("patch_len_samples=1280") != std::string::npos && e2.find("hop×patch_size 7056") != std::string::npos,
        "patch 长度冲突须拒绝：" + e2);
    vt::expect(e1.find("重录 assets/mock") != std::string::npos, "诊断提示重录夹具");
}

void hidden_channels_and_capacity_consistency() {
    vt::expect(mc::check_hidden_sizes(1024, 1024, 1024).empty(), "hidden 一致");
    vt::expect_eq(mc::check_hidden_sizes(1024, 1024, 512), std::string("base/residual/dit hidden_size 不一致"),
                  "DiT hidden 不一致");
    vt::expect_eq(mc::check_hidden_sizes(1024, 768, 1024), std::string("base/residual/dit hidden_size 不一致"),
                  "Residual hidden 不一致");
    vt::expect(mc::check_kv_capacity(4096, 4096).empty(), "KV 容量一致");
    vt::expect_eq(mc::check_kv_capacity(4096, 2048), std::string("base/residual KV 容量不一致"), "双 LM 容量不一致");
    vt::expect(mc::check_in_channels(64, 64).empty(), "in_channels 与 feat in_dim 一致");
    vt::expect_eq(mc::check_in_channels(64, 128),
                  std::string("DiT in_channels 与 feat in_dim 不一致（prompt_feat 切片口径依赖二者相等）"),
                  "通道不匹配");
}

// 结构体默认值即 VoxCPM1.5 口径，GGUF 缺键时生效；此处防止默认值意外漂移
void struct_defaults_match_voxcpm15() {
    voxcpm::UnifiedCFMConfig dit;
    vt::expect_eq(dit.patch_size, 4, "DiT patch_size 默认 4");
    vt::expect_eq(dit.n_layer, 8, "DiT 层数默认 8");
    vt::expect_eq(dit.in_channels, dit.out_channels, "in/out channels 相等");
    vt::expect_eq(dit.in_channels, 64, "latent 通道 64");
    vt::expect_eq(dit.n_timesteps, 10, "默认 10 步");
    vt::expect_eq(dit.cfg_value, 2.0f, "cfg_value 2.0");
    vt::expect(dit.use_short_factor(), "DiT 恒用 short_factor");
    vt::expect(!dit.use_distill, "默认官方 CFG");
    voxcpm::BaseLMConfig base;
    vt::expect_eq(base.n_layer, 24, "BaseLM 24 层");
    vt::expect_eq(base.fsq_scale, 9, "FSQ scale 9");
    vt::expect_eq(base.fsq_latent_dim, 256, "FSQ 潜在维 256");
    voxcpm::ResidualLMConfig res;
    vt::expect_eq(res.n_layer, 8, "ResidualLM 默认 8 层");
    voxcpm::FeatEncoderConfig enc;
    vt::expect_eq(enc.n_layer, 8, "FeatEncoder 默认 8 层");
    // 结构体默认容量不同（2048 / 4096）仅用于默认构造；统一 GGUF 对两者写入同一 voxcpm_lm_config_max_length，
    // 引擎用 check_kv_capacity 交叉校验加载后的值
    vt::expect_eq(base.max_length, 2048, "BaseLM 默认容量（GGUF 覆盖）");
    vt::expect_eq(res.max_length, 4096, "ResidualLM 默认容量（GGUF 覆盖）");
}

}  // namespace

int main() {
    return vt::run("model-config", {{"VoxCPM1.5：44100 Hz / hop 1764 / 7056 采样", voxcpm15_derivation},
                                    {"encoder/decoder rates 不一致拒绝", rejects_vae_rate_mismatch},
                                    {"manifest 交叉校验", manifest_cross_check},
                                    {"hidden / 通道 / 双 LM 容量一致性", hidden_channels_and_capacity_consistency},
                                    {"结构体默认值即 VoxCPM1.5 口径", struct_defaults_match_voxcpm15}});
}
