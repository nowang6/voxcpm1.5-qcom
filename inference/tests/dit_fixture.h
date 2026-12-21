/**
 * @file dit_fixture.h
 * @brief 可被 LocDiTModel::load_from_store 接受的最小 DiT GGUF 夹具
 *
 * 小尺寸 GQA：hidden 128、4 查询头 / 2 KV 头、head_dim 32、1 层、intermediate 256、
 * in_channels 64、patch_size 4（VoxCPM1.5 九列：1 + 4 cond + 4 x）。全部 F32 权重，
 * 默认投影为零、norm 权重为 1，预设把权重整理成可手算的结构：
 *  - constant_velocity：仅 out_proj.bias 非零 → 速度场恒为常向量；
 *  - sinusoid_time：time/dt/cfg_mlp 只让第 0 维通过（[0,0]=1）→ 预烘焙时间表可手算；
 *  - attention_mix：v_proj 选前 64 维、o_proj 单位 → mu 经均匀注意力混入 x 位置（CFG 可观测）。
 */

#ifndef VOXCPM_TEST_DIT_FIXTURE_H
#define VOXCPM_TEST_DIT_FIXTURE_H

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "fixtures.h"

namespace vt {

struct SmallDitConfig {
    int hidden = 128;
    int n_head = 4;
    int n_kv_head = 2;
    int head_dim = 32;
    int n_layer = 1;
    int intermediate = 256;
    int in_channels = 64;
    int patch_size = 4;
    int n_timesteps = 10;
    bool use_distill = false;
    bool use_cfg_zero_star = true;
    float cfg_value = 2.0f;
    float temperature = 1.0f;
    float sway = 1.0f;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
};

class SmallDitGguf {
   public:
    explicit SmallDitGguf(SmallDitConfig cfg = {})
        : cfg_(cfg) {}

    std::vector<int64_t> shape_of(const std::string& name) const {
        const int H = cfg_.hidden, I = cfg_.intermediate, C = cfg_.in_channels;
        const int nH = cfg_.n_head * cfg_.head_dim, nKV = cfg_.n_kv_head * cfg_.head_dim;
        const std::string layer = "dit.decoder.layers.0.";
        auto is = [&](const char* s) { return name == s; };
        if (is("dit.in_proj.weight") || is("dit.cond_proj.weight")) return {C, H};
        if (is("dit.out_proj.weight")) return {H, C};
        if (is("dit.in_proj.bias") || is("dit.cond_proj.bias")) return {H};
        if (is("dit.out_proj.bias")) return {C};
        if (name.rfind("dit.time_mlp.", 0) == 0 || name.rfind("dit.delta_time_mlp.", 0) == 0 ||
            name.rfind("dit.cfg_mlp.", 0) == 0) {
            const bool weight = name.size() > 7 && name.substr(name.size() - 7) == ".weight";
            return weight ? std::vector<int64_t>{H, H} : std::vector<int64_t>{H};
        }
        if (is("dit.decoder.norm.weight") || name == layer + "input_layernorm.weight" ||
            name == layer + "post_attention_layernorm.weight")
            return {H};
        if (name == layer + "self_attn.q_proj.weight") return {H, nH};
        if (name == layer + "self_attn.k_proj.weight" || name == layer + "self_attn.v_proj.weight") return {H, nKV};
        if (name == layer + "self_attn.o_proj.weight") return {nH, H};
        if (name == layer + "mlp.gate_proj.weight" || name == layer + "mlp.up_proj.weight") return {H, I};
        if (name == layer + "mlp.down_proj.weight") return {I, H};
        return {};
    }

    std::vector<std::string> tensor_names() const {
        std::vector<std::string> names = {"dit.in_proj.weight",
                                          "dit.in_proj.bias",
                                          "dit.cond_proj.weight",
                                          "dit.cond_proj.bias",
                                          "dit.out_proj.weight",
                                          "dit.out_proj.bias",
                                          "dit.time_mlp.linear_1.weight",
                                          "dit.time_mlp.linear_1.bias",
                                          "dit.time_mlp.linear_2.weight",
                                          "dit.time_mlp.linear_2.bias",
                                          "dit.delta_time_mlp.linear_1.weight",
                                          "dit.delta_time_mlp.linear_1.bias",
                                          "dit.delta_time_mlp.linear_2.weight",
                                          "dit.delta_time_mlp.linear_2.bias",
                                          "dit.decoder.norm.weight"};
        if (cfg_.use_distill || force_cfg_mlp_)
            for (const char* s : {"dit.cfg_mlp.linear_1.weight", "dit.cfg_mlp.linear_1.bias",
                                  "dit.cfg_mlp.linear_2.weight", "dit.cfg_mlp.linear_2.bias"})
                names.push_back(s);
        const std::string layer = "dit.decoder.layers.0.";
        for (const char* s : {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                              "self_attn.o_proj.weight", "input_layernorm.weight", "post_attention_layernorm.weight",
                              "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"})
            names.push_back(layer + s);
        return names;
    }

    // 访问权重（零初始化，norm 权重为 1）；返回可修改引用
    std::vector<float>& w(const std::string& name) {
        auto it = weights_.find(name);
        if (it != weights_.end()) return it->second;
        std::vector<int64_t> ne = shape_of(name);
        size_t n = 1;
        for (int64_t d : ne) n *= static_cast<size_t>(d);
        const bool is_norm =
            name.find("layernorm") != std::string::npos || name.find("norm.weight") != std::string::npos;
        std::vector<float> init(n, is_norm ? 1.0f : 0.0f);
        return weights_.emplace(name, std::move(init)).first->second;
    }

    // 预设：速度场恒为 c（仅 out_proj.bias）
    void constant_velocity(float c) {
        std::vector<float>& b = w("dit.out_proj.bias");
        std::fill(b.begin(), b.end(), c);
    }

    // 预设：time/dt/cfg_mlp 的第 0 维直通（l1.weight[0,0] = l2.weight[0,0] = 1），
    // l2.bias[0] 分别加标记，使预烘焙时间表第 0 维可手算：
    //   column_k[0] = silu(sin(1000·t_k)) + [dt: silu(sin(1000·0)) + dt_mark] + [cfg: silu(sin(1000·w)) + w_mark]
    void sinusoid_time(float dt_mark, float w_mark) {
        for (const char* mlp : {"dit.time_mlp.", "dit.delta_time_mlp.", "dit.cfg_mlp."}) {
            const bool present = std::string(mlp) != "dit.cfg_mlp." || cfg_.use_distill;
            if (!present) continue;
            w(std::string(mlp) + "linear_1.weight")[0] = 1.0f;  // ne=[H,H]：(in 0, out 0)
            w(std::string(mlp) + "linear_2.weight")[0] = 1.0f;
        }
        w("dit.delta_time_mlp.linear_2.bias")[0] = dt_mark;
        if (cfg_.use_distill) w("dit.cfg_mlp.linear_2.bias")[0] = w_mark;
    }

    // 预设：v_proj 取 norm(token) 的前 nKV·D 维，o_proj 单位 → 每个查询头的均匀注意力输出 =
    // (1/PC)·norm(mu_token)[kv 头对应 64 维]，其余 token 为零；out_proj 取前 64 维 → v_cond 非零、
    // v_uncond（mu 与时间条件为零）精确为零。
    void attention_mix() {
        const int H = cfg_.hidden, D = cfg_.head_dim, nH = cfg_.n_head, nKV = cfg_.n_kv_head, C = cfg_.in_channels;
        std::vector<float>& v = w("dit.decoder.layers.0.self_attn.v_proj.weight");  // ne=[H, nKV*D]
        for (int d = 0; d < nKV * D; ++d) v[static_cast<size_t>(d) * H + d] = 1.0f;
        std::vector<float>& o = w("dit.decoder.layers.0.self_attn.o_proj.weight");  // ne=[nH*D, H]
        for (int i = 0; i < nH * D && i < H; ++i) o[static_cast<size_t>(i) * H + i] = 1.0f;
        std::vector<float>& out = w("dit.out_proj.weight");  // ne=[H, C]
        for (int j = 0; j < C; ++j) out[static_cast<size_t>(j) * H + j] = 1.0f;
    }

    std::string write(vt::TempDir& dir, const std::string& name = "small-dit.gguf") {
        vt::GgufWriter g;
        g.u32("voxcpm_dit_config_hidden_size", cfg_.hidden);
        g.u32("voxcpm_dit_config_intermediate_size", cfg_.intermediate);
        g.u32("voxcpm_dit_config_num_attention_heads", cfg_.n_head);
        g.u32("voxcpm_dit_config_num_key_value_heads", cfg_.n_kv_head);
        g.u32("voxcpm_dit_config_num_hidden_layers", cfg_.n_layer);
        g.u32("voxcpm_dit_config_head_dim", cfg_.head_dim);
        g.u32("voxcpm_dit_config_in_channels", cfg_.in_channels);
        g.u32("voxcpm_dit_config_patch_size", cfg_.patch_size);
        g.u32("voxcpm_dit_config_n_timesteps", cfg_.n_timesteps);
        g.f32("voxcpm_dit_config_rms_norm_eps", cfg_.rms_eps);
        g.f32("voxcpm_dit_config_rope_theta", cfg_.rope_theta);
        g.f32("voxcpm_dit_config_cfg_value", cfg_.cfg_value);
        g.f32("voxcpm_dit_config_temperature", cfg_.temperature);
        g.f32("voxcpm_dit_config_sway_sampling_coef", cfg_.sway);
        std::vector<float> factor(cfg_.head_dim / 2, 1.0f);
        g.f32_array("voxcpm_dit_config_rope_short_factor", factor);
        g.f32_array("voxcpm_dit_config_rope_long_factor", factor);
        g.boolean("voxcpm_dit_config_use_cfg_zero_star", cfg_.use_cfg_zero_star);
        g.boolean("voxcpm_dit_config_use_distill", cfg_.use_distill);
        for (const auto& name : tensor_names()) {
            if (!write_cfg_mlp_ && name.rfind("dit.cfg_mlp.", 0) == 0) continue;
            auto it = weights_.find(name);
            std::vector<float> data = it != weights_.end() ? it->second : w(name);
            g.tensor_f32(name, shape_of(name), std::move(data));
        }
        const std::string path = dir.path(name);
        if (!g.write(path)) throw std::runtime_error("cannot write GGUF " + path);
        return path;
    }

    // 额外控制：写出时省略 cfg_mlp（制造 use_distill=true 但键不全的路径）
    void set_write_cfg_mlp(bool on) {
        write_cfg_mlp_ = on;
    }
    // 额外控制：use_distill=false 仍写出 cfg_mlp（制造"含 cfg_mlp 但元数据 use_distill=false"的路径）
    void set_force_cfg_mlp(bool on) {
        force_cfg_mlp_ = on;
    }

   private:
    SmallDitConfig cfg_;
    std::map<std::string, std::vector<float>> weights_;
    bool write_cfg_mlp_ = true;
    bool force_cfg_mlp_ = false;
};

}  // namespace vt

#endif  // VOXCPM_TEST_DIT_FIXTURE_H
