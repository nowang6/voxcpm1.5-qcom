/**
 * @file prefill_forward.cpp
 * @brief Prompt Prefill（阶段⑤'）全序列重放 / 对拍小工具
 *
 * 加载 unified GGUF（含 base_lm.embed_tokens），对照
 * ../assets/mock 三份资产复现 PromptPrefill.forward 九步：
 *
 *   prefill.npz   text_token/text_mask/feat_mask/feat [T=141 真实录制]
 *                 + 九步中间量 golden（feat_encoder_out / feat_embed /
 *                   prefill_base_in / prefill_base_out / fsq_raw /
 *                   prefill_res_in / prefill_res_out）
 *   lm_init.npz   prefill 后双 KV cache 快照（base_kv [2,24,1,2,T,64] /
 *                 res_kv [2,8,1,2,T,64] + enc_last/res_last 末位 raw hidden）
 *   lm_steps.npz  AR 逐步录制（缝合验证：prefill 后 position=T 续写第 0 帧）
 *
 * golden 口径（易错点，消费侧须知）：
 * - `prefill_base_in` = combined_embed、`prefill_base_out` = enc_outputs_raw；
 * - `fsq_raw` 是回混前输出，回混后 enc = fsq_raw·feat_mask +
 *   prefill_base_out·text_mask 由本工具重建后再对拍；
 * - lm_hidden / residual_hidden 无独立 golden，取重建后末位；
 * - `enc_last` = base_lm raw 末位（非 fsq），与 prefill_base_out[T-1] 相等
 *   （免费资产自检）。
 *
 * 验收门槛对齐 quantization/validate_prefill_q4_0.py REAL_GATES（Python 纯
 * 量化噪声参照）叠加 C++/录制偏差余量（首轮实测后 ×1.3 固化，README）。
 *
 *   CLI: --model <gguf> --mock-dir <dir> [--threads N] [--bench N]
 *        [--no-golden] [--no-seam] [--qc off|cpu_q8|repack_only] [--scope S]
 *        [--layers L]
 *
 * QC（阶段⑤' prefill 影子权重派生，见 include/voxcpm/seq-qc.h 与
 * src/seq-qc.cpp）：
 *   --qc cpu_q8  影子集落 CPU REPACK buft（I8MM q8_0_4x8 GEMM，主路径；
 *                需 GGML_CPU_ARM_ARCH 含 +i8mm 构建）
 *   --qc off     完全现网行为（缺省）
 * 数值验收：off / cpu_q8 各跑一轮，10 项中间量 + 双 KV + 缝合全部走
 * golden 对拍（门槛同一套），两轮均 PASS 即三方一致。
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../src/p0-options.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "io_utils.h"
#include "op_profiler.h"
#include "voxcpm/backend.h"
#include "voxcpm/base-lm.h"
#include "voxcpm/feat-encoder.h"
#include "voxcpm/prefill.h"
#include "voxcpm/residual-lm.h"
#include "voxcpm/weight-store.h"

namespace {

using vio::die;
using vio::NpyArray;
namespace fs = std::filesystem;

// =============================================================================
// CLI
// =============================================================================

struct Options {
    std::string model_path = "../models/voxcpm1.5-0.5b-distill-unified-q4_0.gguf";
    std::string mock_dir = "../assets/mock";
    int n_threads = 4;
    int bench = 1;
    bool no_golden = false;    // 设备跑分：跳过 golden 读取与数值对拍
    bool no_seam = false;      // 跳过 prefill→单步缝合验证
    bool profile_ops = false;  // 逐算子画像（callback 路径有膨胀，看占比不看绝对值）
    std::string qc;            // off | cpu_q8（空 = 读 env，缺省 off）
    std::string scope;         // all | attn | mlp | enc | no_enc
    std::string layers;        // 逗号层列表
};

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "用法: %s --model <gguf> --mock-dir <dir>\n"
                 "          [--threads N] [--bench N] [--no-golden] [--no-seam]\n"
                 "          [--qc off|cpu_q8|repack_only] [--scope S] [--layers L]\n"
                 "  --mock-dir 需含 prefill.npz / lm_init.npz / lm_steps.npz\n"
                 "  --no-golden 只做结构与计时（设备跑分）；--no-seam 跳过缝合验证\n"
                 "  --qc cpu_q8 影子权重落 CPU REPACK（I8MM 主路径）；off=现网行为。\n"
                 "              --scope/--layers 细粒度过滤（见 seq-qc.h）\n",
                 argv0);
}

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc)
            opt.model_path = argv[++i];
        else if (a == "--mock-dir" && i + 1 < argc)
            opt.mock_dir = argv[++i];
        else if (a == "--threads" && i + 1 < argc)
            opt.n_threads = std::atoi(argv[++i]);
        else if (a == "--bench" && i + 1 < argc)
            opt.bench = std::atoi(argv[++i]);
        else if (a == "--no-golden")
            opt.no_golden = true;
        else if (a == "--no-seam")
            opt.no_seam = true;
        else if (a == "--profile-ops")
            opt.profile_ops = true;
        else if (a == "--qc" && i + 1 < argc)
            opt.qc = argv[++i];
        else if (a == "--scope" && i + 1 < argc)
            opt.scope = argv[++i];
        else if (a == "--layers" && i + 1 < argc)
            opt.layers = argv[++i];
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            print_usage(argv[0]);
            die("unknown arg: " + a);
        }
    }
    if (opt.bench < 1) opt.bench = 1;
    if (!fs::exists(opt.model_path)) die("模型不存在: " + opt.model_path);
    if (!fs::is_directory(opt.mock_dir)) die("mock 目录不存在: " + opt.mock_dir);

    // QC 开关：CLI → env（seq-qc.cpp 在 ensure_seq_weights 时读取）
    if (!opt.qc.empty()) setenv("VOXCPM_PREFILL_QC", opt.qc.c_str(), 1);
    if (!opt.scope.empty()) setenv("VOXCPM_PREFILL_QC_SCOPE", opt.scope.c_str(), 1);
    if (!opt.layers.empty()) setenv("VOXCPM_PREFILL_QC_LAYERS", opt.layers.c_str(), 1);
    return opt;
}

// =============================================================================
// 计时
// =============================================================================

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void print_ms_stats(const char* tag, const std::vector<double>& v) {
    if (v.empty()) return;
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    double sum = 0.0;
    for (double x : s) sum += x;
    std::fprintf(stderr, "    [%s] n=%zu min=%.1f p50=%.1f mean=%.1f max=%.1f ms\n", tag, s.size(), s.front(),
                 s[s.size() / 2], sum / s.size(), s.back());
}

// =============================================================================
// 数值助手
// =============================================================================

float amax(const std::vector<float>& v) {
    float m = 0.0f;
    for (float x : v) m = std::max(m, std::fabs(x));
    return m;
}

size_t count_nan_inf(const std::vector<float>& v) {
    size_t n = 0;
    for (float x : v) {
        if (!std::isfinite(x)) ++n;
    }
    return n;
}

// 对拍门槛（Q8_0 真实录制口径；fp16 连线轨应远低于此，见运行后打印的实际值）
// 标定：初值取 quantization/validate_prefill_q4_0.py REAL_GATES（Python 纯量
// 化噪声）+ 阶段③④⑤ C++ 实测余量；x86 首轮实测（T=130，Q8_0）后按仓内惯例
// max|Δ|×1.3 固化，Pearson 取略低于实测的整数下限。首轮实测：
//   feat_encoder_out 5.7e-2/0.99976  feat_embed 4.4e-2/0.99872  combined 2.1e-2/0.99966
//   enc_raw 2.97/0.99995  lm_hidden 3.3e-2/0.99833  res_out 5.4e-1/0.99981
//   res_hidden 1.1e-1/0.99948  base_kv 0.236  res_kv 0.224  fsq 翻转 0.004%
// QC=cpu_q8 轮重标（SM6650 2026-09-18，I8MM q8_0_4x8 分块求和顺序差经残差链
// 放大，性质同 Q8_0 噪声：r≥0.9998、rel≤1.6%、fsq 翻转 0.003% 正常）：
//   residual_outputs 7.70e-1 → ×1.3 = 1.0（其余各项 cpu_q8 实测均低于原门槛）
struct Gate {
    const char* name;
    float max_abs;  // max|Δ| 门槛
    float pearson;  // Pearson 下限
};

constexpr Gate kGates[] = {
    {"feat_encoder_out", 7.5e-2f, 0.9995f}, {"feat_embed", 6.0e-2f, 0.9985f},
    {"combined_embed", 3.0e-2f, 0.9995f},   {"enc_outputs_raw", 3.9e+0f, 0.9999f},
    {"enc_outputs", 3.9e+0f, 0.9999f},      {"lm_hidden", 4.3e-2f, 0.9980f},
    {"residual_inputs", 3.9e+0f, 0.9999f},  {"residual_outputs", 1.0e+0f, 0.9997f},
    {"residual_hidden", 1.5e-1f, 0.9994f},
};

}  // namespace

// =============================================================================
// 逐层读取 KV cache，与录制前缀对拍
//
// lm_init 的 base_kv/res_kv 布局 [2(K/V), nL, 1, nKV, T, D] 行主序；K 段在前、
// V 段在后，各段 (l, h) 的 [T, D] 块与 cache [D, max_length, nKV, 1] 中固定
// (l, h) 的连续块一一对应（offset = h*D*max_length*2 字节，cache F16）。
// =============================================================================

// 按固定顺序导出有效编码列、全长中间量、双 KV、缝合和 mu。
static std::ofstream dump;
static void close_dump() {
    if (dump.is_open()) {
        dump.close();
        if (!dump) die("关闭 L2 对照文件失败");
    }
}
static void dump_bytes(const void* data, size_t bytes) {
    if (dump.is_open() && !dump.write(static_cast<const char*>(data), bytes)) die("写入 L2 对照失败");
}
template <typename Model>
vio::DiffStats compare_kv(Model& model, const NpyArray& kv, int64_t t_prefill, const char* tag) {
    const int nL = model.config().n_layer;
    const int nKV = model.config().n_kv_heads;
    const int D = model.config().head_dim;
    const int L = model.config().max_length;
    if (kv.numel() != static_cast<size_t>(2 * nL * 1 * nKV) * t_prefill * D)
        die(std::string(tag) + " 形状与模型配置不一致");

    const float* part[2] = {kv.data.data(), kv.data.data() + static_cast<size_t>(nL * nKV) * t_prefill * D};

    vio::DiffStats total;
    std::vector<float> got(static_cast<size_t>(t_prefill) * D);
    std::vector<ggml_fp16_t> got16(got.size());  // cache F16 读出 staging
    for (int part_i = 0; part_i < 2; ++part_i) {
        for (int l = 0; l < nL; ++l) {
            ggml_tensor* cache = part_i == 0 ? model.kv_k(l) : model.kv_v(l);
            for (int h = 0; h < nKV; ++h) {
                const size_t src = static_cast<size_t>(l * nKV + h) * t_prefill * D;
                const size_t off = static_cast<size_t>(h) * D * L * sizeof(ggml_fp16_t);
                const size_t bytes = static_cast<size_t>(t_prefill) * D * sizeof(ggml_fp16_t);
                ggml_backend_tensor_get(cache, got16.data(), off, bytes);
                dump_bytes(got16.data(), bytes);
                voxcpm::f16_to_f32_buf(got.data(), got16.data(), got.size());
                const float* ref = part[part_i] + src;
                total.merge(vio::compare(got, std::vector<float>(ref, ref + got.size())));
            }
        }
    }
    return total;
}

// =============================================================================
// main
// =============================================================================

int main(int argc, char** argv) {
    using namespace voxcpm;
    const Options opt = parse_args(argc, argv);
    if (auto path = std::getenv("VOXCPM_PREFILL_DUMP"); path && *path) {
        dump.open(path, std::ios::binary);
        if (!dump) die("无法打开 L2 对照文件");
    }
    const fs::path mock_dir(opt.mock_dir);
    int failures = 0;

    // ---- 后端 + 权重 ----
    const auto t_load = Clock::now();
    VoxCPMBackend backend(opt.n_threads);
    auto store = std::make_shared<VoxCPMWeightStore>();
    if (!store->load_from_file(opt.model_path, backend)) {
        die("无法加载模型: " + opt.model_path);
    }

    BaseLMModel base;
    ResidualLMModel residual;
    FeatEncoderModel feat;
    if (!base.load_from_store(store)) die("加载 base_lm.*/fsq_layer.*/stop_* 权重失败");
    if (!residual.load_from_store(store)) die("加载 residual_lm./*_to_dit_proj.* 权重失败");
    if (!feat.load_from_store(store)) die("加载 feat_encoder.*/enc_to_lm_proj.* 权重失败");
    if (!base.ensure_derived_weights(backend)) die("BaseLM 派生张量构建失败");
    if (!residual.ensure_derived_weights(backend)) die("ResidualLM 派生张量构建失败");
    if (!feat.ensure_derived_weights(backend)) die("FeatEncoder 派生张量构建失败");
    PrefillModel prefill(base, residual, feat);
    if (!prefill.load_from_store(store)) die("PrefillModel 加载失败（见上方日志）");
    std::fprintf(stderr, "[Prefill] load(gguf+derived, before QC) = %.1f ms\n", ms_since(t_load));

    const PrefillConfig& pcfg = prefill.config();
    std::fprintf(
        stderr, "[Prefill] vocab=%d scale_emb=%g use_mup=%d audio_start=%d | base %dL res %dL H=%d nH=%d nKV=%d D=%d\n",
        pcfg.vocab_size, pcfg.scale_emb, static_cast<int>(pcfg.use_mup), pcfg.audio_start_token, base.config().n_layer,
        residual.config().n_layer, base.config().hidden_size, base.config().n_heads, base.config().n_kv_heads,
        base.config().head_dim);

    // ---- 输入读取（prefill.npz：T=141 真实录制）----
    const std::string pf_path = (mock_dir / "prefill.npz").string();
    const NpyArray tok_a = vio::read_npz_array(pf_path, "text_token");
    const NpyArray tm_a = vio::read_npz_array(pf_path, "text_mask");
    const NpyArray fm_a = vio::read_npz_array(pf_path, "feat_mask");
    const NpyArray feat_a = vio::read_npz_array(pf_path, "feat");
    if (tok_a.empty() || tm_a.empty() || fm_a.empty() || feat_a.empty())
        die("prefill.npz 缺少 text_token/text_mask/feat_mask/feat: " + pf_path);
    if (feat_a.shape.size() != 3 || feat_a.dim(1) != pcfg.patch_size || feat_a.dim(2) != feat.config().in_dim)
        die("feat 形状与 GGUF 的 [T,patch_size,in_dim] 不符");
    const int T = static_cast<int>(feat_a.dim(0));
    const int H = base.config().hidden_size;
    if (T > voxcpm::prefill_max_len)
        die("prefill 序列长 " + std::to_string(T) + " > kPrefillMaxSeq(" + std::to_string(voxcpm::prefill_max_len) +
            ")，分块 prefill 未实现");
    if (T > base.config().max_length) die("prefill 序列长超过 KV 容量");

    // token：io_utils 把 <i8 统一转 float（vocab < 2^24 无损），round 回 I32
    std::vector<int32_t> tok(static_cast<size_t>(T));
    for (int i = 0; i < T; ++i) {
        const float f = tok_a.data[static_cast<size_t>(i)];
        const int32_t v = static_cast<int32_t>(std::lroundf(f));
        if (std::fabs(f - static_cast<float>(v)) > 0.25f) die("text_token 转换有损");
        tok[static_cast<size_t>(i)] = v;
    }

    // 结构自检：text_length + audio_length == T、audio_start 位、文本位 feat 全零
    const NpyArray tl_a = vio::read_npz_array(pf_path, "text_length");
    const NpyArray al_a = vio::read_npz_array(pf_path, "audio_length");
    const NpyArray tp_a = vio::read_npz_array(pf_path, "t_prefill");
    if (tl_a.empty() || al_a.empty() || tp_a.empty()) die("prefill.npz 缺少 text_length/audio_length/t_prefill 标量");
    const int text_length = static_cast<int>(tl_a.data[0]);
    const int audio_length = static_cast<int>(al_a.data[0]);
    const int t_prefill = static_cast<int>(tp_a.data[0]);
    if (text_length + audio_length != T || t_prefill != T) die("text_length+audio_length != T（资产不同步？）");
    if (tok[static_cast<size_t>(text_length - 1)] != pcfg.audio_start_token)
        die("text_token[text_length-1] != audio_start_token");
    for (size_t i = 0; i < static_cast<size_t>(text_length) * pcfg.patch_size * feat.config().in_dim; ++i) {
        if (!text_feature_zero(feat_a.data[i])) die("feat 文本位非零（资产不同步？）");
    }
    std::fprintf(stderr, "[Prefill] T=%d（text %d + audio %d）\n", T, text_length, audio_length);

    // ---- golden 读取 + 资产一致性自检 ----
    NpyArray g_feat_enc, g_feat_emb, g_base_in, g_base_out, g_fsq_raw, g_res_in, g_res_out, kv_base_a, kv_res_a,
        enc_last_a, res_last_a, s_in_embed, s_raw, s_res_in, s_res_out, s_position;
    if (!opt.no_golden) {
        g_feat_enc = vio::read_npz_array(pf_path, "feat_encoder_out");
        g_feat_emb = vio::read_npz_array(pf_path, "feat_embed");
        g_base_in = vio::read_npz_array(pf_path, "prefill_base_in");
        g_base_out = vio::read_npz_array(pf_path, "prefill_base_out");
        g_fsq_raw = vio::read_npz_array(pf_path, "fsq_raw");
        g_res_in = vio::read_npz_array(pf_path, "prefill_res_in");
        g_res_out = vio::read_npz_array(pf_path, "prefill_res_out");
        if (g_feat_enc.empty() || g_feat_emb.empty() || g_base_in.empty() || g_base_out.empty() || g_fsq_raw.empty() ||
            g_res_in.empty() || g_res_out.empty())
            die("prefill.npz 缺少 golden 中间量");

        const std::string li_path = (mock_dir / "lm_init.npz").string();
        kv_base_a = vio::read_npz_array(li_path, "base_kv");
        kv_res_a = vio::read_npz_array(li_path, "res_kv");
        enc_last_a = vio::read_npz_array(li_path, "enc_last");
        res_last_a = vio::read_npz_array(li_path, "res_last");
        if (kv_base_a.empty() || kv_res_a.empty() || enc_last_a.empty() || res_last_a.empty())
            die("lm_init.npz 缺少 base_kv/res_kv/enc_last/res_last");

        // 免费自检：enc_last = base raw 末位（非 fsq），res_last 同
        auto asset_check = [&](const char* name, const NpyArray& last, const NpyArray& full) {
            const size_t off = static_cast<size_t>(T - 1) * H;
            for (int i = 0; i < H; ++i) {
                if (std::fabs(last.data[static_cast<size_t>(i)] - full.data[off + static_cast<size_t>(i)]) > 1e-3f)
                    die(std::string(name) + " 与 prefill.npz 末位不一致（资产不同步）");
            }
        };
        asset_check("lm_init:enc_last", enc_last_a, g_base_out);
        asset_check("lm_init:res_last", res_last_a, g_res_out);
    }
    if (!opt.no_seam) {
        const std::string ls_path = (mock_dir / "lm_steps.npz").string();
        s_in_embed = vio::read_npz_array(ls_path, "input_embed");
        s_raw = vio::read_npz_array(ls_path, "raw_hidden");
        s_res_in = vio::read_npz_array(ls_path, "res_in");
        s_res_out = vio::read_npz_array(ls_path, "residual_hidden");
        s_position = vio::read_npz_array(ls_path, "position");
        if (s_in_embed.empty() || s_raw.empty() || s_res_in.empty() || s_res_out.empty() || s_position.empty())
            die("lm_steps.npz 缺少 input_embed/raw_hidden/res_in/residual_hidden/position");
        if (static_cast<int>(s_position.data[0]) != t_prefill)
            die("lm_steps.position[0] != t_prefill（缝合资产不同步）");
    }

    // ---- 组图（九步单图）----
    // QC 影子权重集（VOXCPM_PREFILL_QC*，见 seq-qc.h；off 时全部 no-op）。
    // 必须在组图前调用：forward_seq 组图时读取影子指针
    if (!base.ensure_seq_weights(backend, T)) die("BaseLM QC 影子权重派生失败");
    if (!residual.ensure_seq_weights(backend, T)) die("ResidualLM QC 影子权重派生失败");
    if (!feat.ensure_seq_weights(backend)) die("FeatEncoder QC 影子权重派生失败");

    const auto t_build = Clock::now();
    VoxCPMContext graph_ctx(ContextType::Graph, 4096, 8192);

    ggml_tensor* tok_t = graph_ctx.new_tensor_1d(GGML_TYPE_I32, T);
    ggml_tensor* tm_t = graph_ctx.new_tensor_1d(GGML_TYPE_F32, T);
    ggml_tensor* fm_t = graph_ctx.new_tensor_1d(GGML_TYPE_F32, T);
    ggml_tensor* feat_t = graph_ctx.new_tensor_3d(GGML_TYPE_F32, feat.config().in_dim, pcfg.patch_size, T);
    ggml_set_input(tok_t);
    ggml_set_input(tm_t);
    ggml_set_input(fm_t);
    ggml_set_input(feat_t);

    const auto audio = audio_suffix(tm_a.data, fm_a.data, feat_a.data, pcfg.patch_size * feat.config().in_dim);
    const PrefillOutputs out = prefill.forward(graph_ctx, tok_t, tm_t, fm_t, feat_t, audio);
    // 原始 L2 始终检查全部编码列。紧凑路径另外逐位检查真实音频后缀。
    auto* full_enc = out.feat_encoder_out;
    auto* full_embed = out.feat_embed;
    if (p0_enabled("VOXCPM_PREFILL_AUDIO_ONLY") && audio.begin && audio.count) {
        auto full = feat.forward_step(graph_ctx, feat_t, true);
        full_enc = ggml_cont(graph_ctx.raw_context(), full.feat_hidden);
        full_embed = full.curr_embed;
    }
    auto* mu = residual.forward_mu(graph_ctx, out.lm_hidden, out.residual_hidden);

    std::vector<ggml_tensor*> outs = {out.feat_encoder_out,
                                      out.feat_embed,
                                      out.combined_embed,
                                      out.enc_outputs_raw,
                                      out.fsq_outputs,
                                      out.enc_outputs,
                                      out.lm_hidden,
                                      out.residual_inputs,
                                      out.residual_outputs,
                                      out.residual_hidden,
                                      mu};
    const bool compact = full_enc != out.feat_encoder_out;
    if (compact) outs.insert(outs.end(), {full_enc, full_embed});
    for (ggml_tensor* t : outs) ggml_set_output(t);

    ggml_cgraph* graph = graph_ctx.new_graph();
    for (ggml_tensor* t : outs) graph_ctx.build_forward(graph, t);
    for (ggml_tensor* s : out.sinks) graph_ctx.build_forward(graph, s);
    std::fprintf(stderr, "[Prefill] build graph: %d nodes, %.1f ms\n", ggml_graph_n_nodes(graph), ms_since(t_build));

    // ---- reserve/alloc ----
    const auto t_alloc = Clock::now();
    // 画像 callback 必须在 reserve（sched 构建）之前挂上（backend.h 契约：set_eval_callback 先于
    // reserve_compute_memory）
    OpProfiler profiler;
    if (opt.profile_ops) {
        backend.set_eval_callback(OpProfiler::callback, &profiler);
    }
    backend.reserve_compute_memory(graph, "prefill");
    backend.alloc_graph(graph, "prefill");
    std::fprintf(stderr, "[Prefill] reserve+alloc: %.1f ms\n", ms_since(t_alloc));

    // ---- KV 清零 + 灌输入 + compute ----
    auto kv_clear = [](auto& model) {
        for (int i = 0; i < model.config().n_layer; ++i) {
            ggml_backend_tensor_memset(model.kv_k(i), 0, 0, ggml_nbytes(model.kv_k(i)));
            ggml_backend_tensor_memset(model.kv_v(i), 0, 0, ggml_nbytes(model.kv_v(i)));
        }
    };
    kv_clear(base);
    kv_clear(residual);

    std::vector<double> compute_ms;
    compute_ms.reserve(static_cast<size_t>(opt.bench));
    for (int r = 0; r < opt.bench; ++r) {
        // compute 会重写同样的 KV 槽位（幂等），bench 循环无需清 cache
        backend.tensor_set(tok_t, tok.data(), 0, static_cast<size_t>(T) * sizeof(int32_t));
        backend.tensor_set(tm_t, tm_a.data.data(), 0, static_cast<size_t>(T) * sizeof(float));
        backend.tensor_set(fm_t, fm_a.data.data(), 0, static_cast<size_t>(T) * sizeof(float));
        backend.tensor_set(feat_t, feat_a.data.data(), 0,
                           static_cast<size_t>(T) * pcfg.patch_size * feat.config().in_dim * sizeof(float));
        profiler.begin_call("prefill");
        const auto t0 = Clock::now();
        const ggml_status st = backend.compute(graph);
        compute_ms.push_back(ms_since(t0));
        profiler.end_call();
        if (st != GGML_STATUS_SUCCESS) die("compute failed");
    }
    print_ms_stats("prefill compute", compute_ms);
    if (opt.profile_ops) {
        backend.set_eval_callback(nullptr, nullptr);
        profiler.dump_top(40, opt.bench);
    }

    if (opt.no_golden && !dump.is_open()) {
        std::fprintf(stderr, "\n[Prefill] --no-golden：跳过数值对拍\n");
        return 0;
    }

    // ---- 读出输出 ----
    auto get_out = [&](ggml_tensor* t) {
        const size_t n = static_cast<size_t>(ggml_nelements(t));
        std::vector<float> v(n);
        backend.tensor_get(t, v.data(), 0, n * sizeof(float));
        return v;
    };
    const size_t skip = audio.count ? audio.begin * H : 0;
    std::map<ggml_tensor*, std::vector<float>> outputs;
    for (auto* t : outs) {
        const auto& v = outputs.emplace(t, get_out(t)).first->second;
        if (count_nan_inf(v)) die("L2 非有限值");
        // 全长参考仅供紧凑路径内部校验，两种模式写出相同布局。
        if (compact && (t == full_enc || t == full_embed)) {
            const auto& actual = outputs.at(t == full_enc ? out.feat_encoder_out : out.feat_embed);
            if (v.size() != actual.size() ||
                std::memcmp(v.data() + skip, actual.data() + skip, (v.size() - skip) * sizeof(float))) {
                ++failures;
                std::fprintf(stderr, "[Prefill] %s 有效列逐位 FAIL\n", t == full_enc ? "encoder" : "embed");
            }
            continue;
        }
        const size_t offset = t == out.feat_encoder_out || t == out.feat_embed ? skip : 0;
        dump_bytes(v.data() + offset, (v.size() - offset) * sizeof(float));
    }
    if (opt.no_golden) {
        std::fprintf(stderr, "[Prefill] --no-golden 仅转储 prefill 输出，不含 KV 和缝合\n");
        close_dump();
        return failures ? 1 : 0;
    }
    const auto& got_enc = outputs.at(out.enc_outputs_raw);
    const auto& got_res = outputs.at(out.residual_outputs);

    // ---- golden 重建（回混前口径，见文件头说明）----
    auto transpose_rows = [&](const NpyArray& a) {
        if (a.numel() != static_cast<size_t>(T) * H) die("golden 行数与 T 不一致");
        return a.data;  // [T, H] 行主序 == [H, T] 列主序
    };
    const std::vector<float> ref_enc = transpose_rows(g_base_out);
    const std::vector<float> ref_fsq = transpose_rows(g_fsq_raw);
    const std::vector<float> ref_res = transpose_rows(g_res_out);
    std::vector<float> ref_enc_out(static_cast<size_t>(T) * H);
    std::vector<float> ref_res_in(static_cast<size_t>(T) * H);
    for (int t = 0; t < T; ++t) {
        const float fm = fm_a.data[static_cast<size_t>(t)];
        const float tm = tm_a.data[static_cast<size_t>(t)];
        for (int i = 0; i < H; ++i) {
            const size_t k = static_cast<size_t>(t) * H + i;
            // enc = fsq_raw·feat_mask + base_raw·text_mask
            ref_enc_out[k] = fm * ref_fsq[k] + tm * ref_enc[k];
            // res_in = enc + feat_mask·feat_embed
            ref_res_in[k] = ref_enc_out[k] + fm * g_feat_emb.data[k];
        }
    }
    auto last_row = [&](const std::vector<float>& m) { return std::vector<float>(m.end() - H, m.end()); };

    // ---- 中间量对拍 ----
    std::fprintf(stderr, "\n[Compare] %d 项中间量（gate: max|Δ| / Pearson，Q8_0 真实录制口径）\n",
                 static_cast<int>(std::size(kGates)));
    auto check = [&](const char* name, const std::vector<float>& got, const std::vector<float>& ref, float gate_abs,
                     float gate_r, int* fails) {
        const vio::DiffStats d = vio::compare(got, ref);
        const float r = vio::pearson(d);
        const float a = amax(ref);
        const size_t nan_inf = count_nan_inf(got);
        const bool ok = d.max_abs <= gate_abs && r >= gate_r && nan_inf == 0;
        if (!ok) ++*fails;
        std::fprintf(stderr, "  %-18s max|Δ|=%.3e (rel %.2e) amax=%.4g r=%.6f cos=%.6f nan=%zu  gate(<%.1e,>%.4f) %s\n",
                     name, d.max_abs, a > 0 ? d.max_abs / a : 0.0f, a, r, vio::cosine(got, ref), nan_inf, gate_abs,
                     gate_r, ok ? "OK" : "FAIL");
    };
    check("feat_encoder_out", outputs.at(full_enc), transpose_rows(g_feat_enc), kGates[0].max_abs, kGates[0].pearson,
          &failures);
    check("feat_embed", outputs.at(full_embed), transpose_rows(g_feat_emb), kGates[1].max_abs, kGates[1].pearson,
          &failures);
    check("combined_embed", outputs.at(out.combined_embed), transpose_rows(g_base_in), kGates[2].max_abs,
          kGates[2].pearson, &failures);
    check("enc_outputs_raw", got_enc, ref_enc, kGates[3].max_abs, kGates[3].pearson, &failures);
    check("enc_outputs", outputs.at(out.enc_outputs), ref_enc_out, kGates[4].max_abs, kGates[4].pearson, &failures);
    check("lm_hidden", outputs.at(out.lm_hidden), last_row(ref_enc_out), kGates[5].max_abs, kGates[5].pearson,
          &failures);
    check("residual_inputs", outputs.at(out.residual_inputs), ref_res_in, kGates[6].max_abs, kGates[6].pearson,
          &failures);
    check("residual_outputs", got_res, ref_res, kGates[7].max_abs, kGates[7].pearson, &failures);
    check("residual_hidden", outputs.at(out.residual_hidden), last_row(ref_res), kGates[8].max_abs, kGates[8].pearson,
          &failures);

    // fsq_raw：量化阶跃对 r/max|Δ| 不敏感，单独统计格点翻转（|Δ| > 半格）
    {
        const auto& got_fsq = outputs.at(out.fsq_outputs);
        const float half = 0.5f / 9.0f;  // fsq 网格步长 1/9
        size_t flips = 0;
        const vio::DiffStats d = vio::compare(got_fsq, ref_fsq);
        for (size_t i = 0; i < got_fsq.size(); ++i) {
            if (std::fabs(got_fsq[i] - ref_fsq[i]) > half) ++flips;
        }
        const float pct = 100.0f * static_cast<float>(flips) / static_cast<float>(got_fsq.size());
        std::fprintf(stderr, "  %-18s max|Δ|=%.3e r=%.6f 格点翻转=%zu/%zu (%.3f%%)  %s\n", "fsq_outputs", d.max_abs,
                     vio::pearson(d), flips, got_fsq.size(), pct, pct < 1.0f ? "OK" : "FAIL");
        if (pct >= 1.0f) ++failures;
    }

    // ---- KV cache 对拍 ----
    std::fprintf(stderr, "\n[Compare] 双 KV cache 灌装 vs lm_init.npz（前缀 [0, %d)）\n", T);
    {
        const vio::DiffStats d_base = compare_kv(base, kv_base_a, T, "base_kv");
        const vio::DiffStats d_res = compare_kv(residual, kv_res_a, T, "res_kv");
        // 2026-09-20 重校准（钉定夹具 FIXTURE_SEED=20260920）：首轮口径的
        // 0.31 系旧夹具（enc 幅值 ±2477 时代）实测 0.236 ×1.3，新夹具下
        // fp16 模型纯实现差异底线 0.172、q4_0 实测 0.393，q4_0 恒不过；
        // 按 q4_0 实测 ×1.3 重校准（fp16 底线占用 33%）。依据见
        // docs/quantization-qa.md §6.6。
        const bool ok_base = d_base.max_abs <= 0.52f;
        const bool ok_res = d_res.max_abs <= 0.30f;  // 实测 0.186（fp16 底线 0.164），维持
        if (!ok_base) ++failures;
        if (!ok_res) ++failures;
        std::fprintf(stderr,
                     "  base_kv (2,24,1,2,%d,64)  max|Δ|=%.4e r=%.6f  gate(<0.52)  %s\n"
                     "  res_kv  (2,%d,1,2,%d,64)   max|Δ|=%.4e r=%.6f  gate(<0.30)  %s\n",
                     T, d_base.max_abs, vio::pearson(d_base), ok_base ? "OK" : "FAIL", residual.config().n_layer, T,
                     d_res.max_abs, vio::pearson(d_res), ok_res ? "OK" : "FAIL");
    }

    // ---- 缝合验证：prefill 后 position=T 续写单步（③④；set_rows 静态拓扑）----
    if (!opt.no_seam) {
        std::fprintf(stderr, "\n[Seam] prefill → 单步续写（position=%d, lm_steps 第 0 帧）\n", t_prefill);
        base.release_seq_weights();
        residual.release_seq_weights();
        feat.release_seq_weights();
        VoxCPMContext seam_ctx(ContextType::Graph, 2048, 8192);
        ggml_tensor* in_emb = seam_ctx.new_tensor_2d(GGML_TYPE_F32, H, 1);
        ggml_set_input(in_emb);
        // 单步静态拓扑：槽位索引运行期化（pos_tensor_），attention 前缀取
        // n_kv_max = T + 1（prefill 灌装 [0, T) + 本步槽位 T），mask 全可见。
        // mask 用模型持久张量（attn_mask_tensor_），不可用图 ctx 输入（会被
        // 共享 gallocr arena 里其他图的中间量覆写）
        const int n_kv_max = t_prefill + 1;
        BaseLMOutputs o3 = base.forward_step(seam_ctx, in_emb, n_kv_max);
        ggml_set_output(o3.raw_hidden);
        ggml_set_output(o3.fsq_hidden);
        ResidualLMOutputs o4 = residual.forward_step(seam_ctx, o3.fsq_hidden, in_emb, n_kv_max);
        ggml_set_output(o4.residual_hidden);
        ggml_set_output(o4.mu);

        ggml_cgraph* seam_graph = seam_ctx.new_graph();
        seam_ctx.build_forward(seam_graph, o4.residual_hidden);
        seam_ctx.build_forward(seam_graph, o4.mu);
        seam_ctx.build_forward(seam_graph, o3.raw_hidden);
        seam_ctx.build_forward(seam_graph, o3.fsq_hidden);
        for (ggml_tensor* s : o3.sinks) seam_ctx.build_forward(seam_graph, s);
        for (ggml_tensor* s : o4.sinks) seam_ctx.build_forward(seam_graph, s);
        backend.reserve_compute_memory(seam_graph, "prefill.seam");
        backend.alloc_graph(seam_graph, "prefill.seam");

        backend.tensor_set(in_emb, s_in_embed.data.data(), 0, static_cast<size_t>(H) * sizeof(float));
        const int32_t pos = t_prefill;
        backend.tensor_set(base.pos_tensor(), &pos, 0, sizeof(pos));
        backend.tensor_set(residual.pos_tensor(), &pos, 0, sizeof(pos));
        std::vector<ggml_fp16_t> seam_mask_host(static_cast<size_t>(n_kv_max), ggml_fp32_to_fp16(0.0f));
        backend.tensor_set(base.attn_mask_tensor(), seam_mask_host.data(), 0,
                           static_cast<size_t>(n_kv_max) * sizeof(ggml_fp16_t));
        backend.tensor_set(residual.attn_mask_tensor(), seam_mask_host.data(), 0,
                           static_cast<size_t>(n_kv_max) * sizeof(ggml_fp16_t));
        if (backend.compute(seam_graph) != GGML_STATUS_SUCCESS) die("seam compute failed");

        for (auto* t : {o3.raw_hidden, o3.fsq_hidden, o4.residual_hidden, o4.mu}) {
            auto v = get_out(t);
            if (count_nan_inf(v)) die("seam 非有限值");
            dump_bytes(v.data(), v.size() * sizeof(float));
        }
        auto seam_check = [&](const char* name, const std::vector<float>& got, const float* ref, float gate_abs,
                              float cos_floor) {
            const std::vector<float> r(ref, ref + H);
            const vio::DiffStats d = vio::compare(got, r);
            const bool ok = d.max_abs <= gate_abs && vio::cosine(got, r) >= cos_floor && count_nan_inf(got) == 0;
            if (!ok) ++failures;
            std::fprintf(stderr, "  %-22s max|Δ|=%.3e cos=%.6f  gate(<%.1e, cos>%.4f)  %s\n", name, d.max_abs,
                         vio::cosine(got, r), gate_abs, cos_floor, ok ? "OK" : "FAIL");
        };
        seam_check("seam raw_hidden", get_out(o3.raw_hidden), s_raw.data.data(), 1.3e-1f, 0.999f);
        // res_in = fsq_hidden + input_embed（单步口径，与 res_in[0] 对拍）。
        // 设备 aarch64 dotprod/I8MM 内核与 x86 的求和顺序差异经 fsq 半格敏感
        // 区放大（x86 实测 2.6e-2 / 设备 4.1e-2），门槛取设备实测 ×1.3
        std::vector<float> got_fsq = get_out(o3.fsq_hidden);
        std::vector<float> got_res_in(static_cast<size_t>(H));
        for (int i = 0; i < H; ++i)
            got_res_in[static_cast<size_t>(i)] =
                got_fsq[static_cast<size_t>(i)] + s_in_embed.data[static_cast<size_t>(i)];
        seam_check("seam res_in(recon)", got_res_in, s_res_in.data.data(), 5.3e-2f, 0.9985f);
        // 2026-09-20 重校准（钉定夹具）：旧门槛 1.4e-1 低于 fp16 模型的纯实现
        // 差异底线 0.145（无量化也 FAIL，失准铁证）；按 q4_0 实测 0.157 ×1.3
        // 重校准（fp16 底线占用 69%）。依据见 docs/quantization-qa.md §6.6。
        seam_check("seam residual_hidden", get_out(o4.residual_hidden), s_res_out.data.data(), 2.1e-1f, 0.999f);
    }

    close_dump();
    // ---- 汇总 ----
    std::fprintf(stderr, "\n[Summary] %s（%d 项 FAIL）\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
