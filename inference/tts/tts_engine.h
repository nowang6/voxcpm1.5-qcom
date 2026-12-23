/**
 * @file tts_engine.h
 * @brief TtsEngine：tts-bin
 */

#ifndef VOXCPM_TTS_ENGINE_H
#define VOXCPM_TTS_ENGINE_H

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "../io_utils.h"
#include "../op_profiler.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "streaming_timestretch.h"
#include "tts_cli.h"
#include "tts_utils.h"
#include "vae_pipeline.h"
#include "voxcpm/audio-vae.h"
#include "voxcpm/backend.h"
#include "voxcpm/base-lm.h"
#include "voxcpm/feat-encoder.h"
#include "voxcpm/prefill.h"
#include "voxcpm/residual-lm.h"
#include "voxcpm/unified-cfm.h"
#include "voxcpm/weight-store.h"

// 同步回调：pcm 仅在 write 调用期间有效；异步消费者必须复制。
// 返回 false 取消本句；finish 仅在 VAE/Sonic 正常排空后调用。
// --parallel-vae 下两个回调均在同一个 VAE 工作线程串行执行；sink 必须合作式返回。
struct PcmSink {
    std::function<bool(const float* pcm, size_t samples, int sample_rate)> write;
    std::function<bool()> finish;
};

class TtsEngine {
   public:
    explicit TtsEngine(Options opt, PcmSink sink = {})
        : options_(std::move(opt)), pcm_sink_(std::move(sink)) {}

    /** 端到端主流程（§1–§10），返回进程 exit code */
    int run();

   private:
    // =========================================================================
    // 阶段方法（与原 main 分节编号一一对应）
    // =========================================================================
    void resolve_texts();           // §1 manifest + text/prompt_text + cfg_zero_star
    void load_models();             // §2 backend + store + 5 模型 + QC 影子权重
    void tokenize();                // §3 分词（无 BOS）
    void build_prefill_inputs();    // §4 prompt_feat 资产 + prefill 输入构建
    void compute_effective_max();   // §7 effective_max + KV 容量自动收缩 + base/res 派生张量
    void run_prefill();             // §5 真实 KV 灌装 + lm/residual hidden
    void slice_first_frame_cond();  // §6 首帧条件切片 + cond0 哨兵
    void build_vae_decoder();       // §8 VAE 解码图（单图）
    void build_ar_graphs();         // 构建首帧 mu 和 AR 循环静态图，初始化掩码
    void run_ar_loop();             // §9 AR 闭环（§7 已前移至 compute_effective_max）
    void finalize();                // §10 wav + sanity + 对拍 + RTF + profile
    void append_audio(const float* pcm, size_t samples);
    void consume_audio(const float* pcm, size_t samples);
    void finish_audio();
    void submit_vae_block(int frames, bool tail);
    void consume_vae_task(VaeTask task);
    void write_pipeline_trace();
    void bind_vae_cpu();

    /** 流式 VAE 单窗解码（原 decode_window lambda；--vae-window 窗口模式） */
    void decode_window(const float* z_ct, std::vector<float>& chunk);

    // ---- 增量流式 VAE（conv 状态缓存；默认 CPU 单图路径）----
    /** 按 patches_ 拼装 z：[6 帧历史前缀 + P·N 新区]（P=patch_size，L2 [C,T] 列主序，预置全零）。
     *  新帧恒取 patches_ 尾部 n_real 个 patch：pad_zeros_after=false（正常）
     *  贴新区尾部；=true（flush）贴新区头部。 */
    void compose_vae_z(int n_real_patches, bool pad_zeros_after, std::vector<float>& z) const;
    /** 一次增量解码：n_real_patches 个真实 patch 计入新区，产出音频取前
     *  n_real·patch_len_ 采样；compute 后即刻回采全部卷积状态（共享 arena 纪律）。 */
    void decode_incremental(int n_real_patches, bool pad_zeros_after, std::vector<float>& audio_new);
    void decode_vae_input(const std::vector<float>& z, int n_real_patches, std::vector<float>& audio_new);
    voxcpm::VoxCPMBackend& vae_backend() {
        return vae_backend_ ? *vae_backend_ : *backend_;
    }
    /** prompt 尾 2 patch 预热：专用 T_new=2·patch_size 小图一次性消费 p₋₂,p₋₁
     *  （无零填充帧经过 pw——bias 使显式零帧 ≠ 隐式零 pad），音频丢弃，
     *  状态与离线整序列解码严格一致（N=1↔N=3 全序列逐位相同的前提） */
    void vae_warmup();
    /** 循环出口收尾：补零解码剩余 pending 帧 */
    void vae_flush();

    // =========================================================================
    // 状态（原 main 局部变量提升）
    // =========================================================================
    Options options_;
    PcmSink pcm_sink_;
    StreamingTimeStretch time_stretch_;
    bool stretch_active_ = false;
    std::vector<float> processed_wav_, processed_chunk_;
    Clock::time_point t_run_, t_pipeline_, t_last_pcm_, t_last_raw_, t_last_sink_, t_sink_finished_;
    double load_ms_ = 0.0, graph_ms_ = 0.0, warmup_ms_ = 0.0;
    double sonic_init_ms_ = 0.0, sonic_process_ms_ = 0.0, sonic_flush_ms_ = 0.0;
    double sink_write_ms_ = 0.0, sink_finish_ms_ = 0.0, pipeline_ms_ = 0.0;
    double first_raw_ms_ = -1.0, first_processed_ms_ = -1.0;
    std::vector<double> sonic_ms_per_80_, sonic_call_ms_, vae_audio_ms_;
    size_t output_samples_ = 0;

    // §1 manifest / 文本（sample_rate_/patch_len_ 以 GGUF 为准，manifest 只做交叉校验，§2 赋值）
    vio::JsonValue manifest_;
    int sample_rate_ = 0;
    int patch_len_ = 0;
    std::string text_, prompt_text_;

    // §2 后端 / 画像 / 模型
    Clock::time_point t_load_;
    // backend 不拥有外部 pool；先销毁 backend，再释放 pool。
    std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> ar_threadpool_{nullptr, ggml_threadpool_free};
    std::unique_ptr<voxcpm::VoxCPMBackend> backend_;
    std::unique_ptr<voxcpm::VoxCPMBackend> vae_backend_;
    OpProfiler profiler_;
    bool profile_ops_ = false;
    std::shared_ptr<voxcpm::VoxCPMWeightStore> store_;
    voxcpm::AudioVAE vae_;
    voxcpm::LocDiTModel dit_;
    voxcpm::CFMRunConfig run_cfg_;
    std::unique_ptr<voxcpm::UnifiedCFM> cfm_;
    voxcpm::BaseLMModel base_lm_;
    voxcpm::ResidualLMModel res_lm_;
    voxcpm::FeatEncoderModel feat_encoder_;
    std::unique_ptr<voxcpm::PrefillModel> prefill_;
    int hidden_size_ = 0;
    int channel_size_ = 0;  // 64
    int patch_size_ = 0;    // GGUF voxcpm_dit_config_patch_size
    int in_dim_ = 0;

    // §3 分词
    std::vector<int32_t> full_text_ids_;
    int target_text_length_ = 0;

    // §4 prefill 输入
    int prompt_feat_len_ = 0;
    int text_length_ = 0;
    int prefill_len_ = 0;
    std::vector<float> pf_rm_;  // prompt_feat 行主序化
    std::vector<int32_t> tok_text_;
    std::vector<float> text_mask_, feat_mask_, feat_in_;
    bool comparison_mode_ = false;

    // §5 prefill 输出
    std::vector<float> lm_hidden_, residual_hidden_;
    double prefill_ms_ = 0.0;

    // §6 首帧条件
    std::vector<float> prefix_cond_;
    std::vector<std::vector<float>> patches_;

    // §7 AR 帧数上限
    int effective_max_ = 0;

    // §8 VAE 解码图
    // 历史前缀帧数是模型结构常量：decoder model.0 深度卷积 k7、pad 3 ⇒ 6 帧因果左邻域。
    // 与 patch_size 无关。
    static constexpr int kVAELatentHistory = static_cast<int>(voxcpm::AudioVAE::kStreamLatentHistory);
    /** --vae-window 滚动窗帧数 = 3 个 patch（旧 A/B 基线）；patch_size=4 时为 12 */
    int vae_window_frames() const {
        return 3 * patch_size_;
    }
    /** 增量稳态图每次调用解的新 latent 帧数 = N × patch_size（N=3、VoxCPM1.5 时为 12）。
     *  图形状（build_vae_decoder）与 z 拼装（compose_vae_z）必须用同一表达式。 */
    int vae_steady_frames() const {
        return patch_size_ * options_.vae_decode_every;
    }
    std::unique_ptr<voxcpm::VoxCPMContext> vae_ctx_;
    ggml_tensor* vae_latent_ = nullptr;
    ggml_tensor* vae_audio_ = nullptr;
    ggml_cgraph* vae_graph_ = nullptr;
    // 增量流式状态（vae_incremental_=true 时启用；--vae-window 下关闭）
    bool vae_incremental_ = false;
    int vae_pending_ = 0;                  // 已生成、未解码的 AR 帧数
    int vae_warmup_calls_ = 0;             // 预热调用数（统计口径，恒 =1）
    voxcpm::AudioVAEStreamBank vae_bank_;  // 站点数 4·blocks+1（21），host 影子 ~636KB
    // 预热专用小图（T_new=2·patch_size，恰好装 p₋₂,p₋₁；与稳态图共存于 vae_ctx_）
    ggml_tensor* vae_latent_warmup_ = nullptr;
    ggml_tensor* vae_audio_warmup_ = nullptr;
    ggml_cgraph* vae_graph_warmup_ = nullptr;
    ggml_tensor* vae_sr_cond_warmup_ = nullptr;  // 无 sr 条件时为空
    voxcpm::AudioVAEStreamWiring vae_warmup_wiring_;

    // AR 静态图（ctx 持有内存池，graph/tensor 指针随其存活）
    // mu 投影已并入 res 图（mu_out_fused_）；mu_ctx_* 仅作 frame 0 种子计算
    std::unique_ptr<voxcpm::VoxCPMContext> mu_ctx_;
    ggml_tensor* mu_in_f_ = nullptr;
    ggml_tensor* mu_in_r_ = nullptr;
    ggml_tensor* mu_out_ = nullptr;
    ggml_cgraph* mu_graph_ = nullptr;
    ggml_tensor* mu_out_fused_ = nullptr;  // res 图内 fused mu 输出节点
    std::vector<float> mu_next_;           // 下一帧 DiT 的 mu（⑦ 产出、① 消费）

    std::unique_ptr<voxcpm::VoxCPMContext> dit_ctx_;
    ggml_tensor* dit_z_ = nullptr;
    ggml_tensor* dit_mu_ = nullptr;
    ggml_tensor* dit_cond_ = nullptr;
    ggml_tensor* dit_latent_ = nullptr;
    ggml_cgraph* dit_graph_ = nullptr;

    std::unique_ptr<voxcpm::VoxCPMContext> feat_ctx_;
    ggml_tensor* featenc_in_ = nullptr;
    ggml_tensor* feat_curr_embed_ = nullptr;  // FeatEncoderOutputs.curr_embed
    ggml_cgraph* feat_graph_ = nullptr;

    std::unique_ptr<voxcpm::VoxCPMContext> base_ctx_;
    ggml_tensor* base_in_ = nullptr;
    ggml_tensor* base_fsq_hidden_ = nullptr;   // BaseLMOutputs.fsq_hidden
    ggml_tensor* base_stop_logits_ = nullptr;  // BaseLMOutputs.stop_logits
    ggml_cgraph* base_graph_ = nullptr;

    std::unique_ptr<voxcpm::VoxCPMContext> res_ctx_;
    ggml_tensor* res_in_f_ = nullptr;
    ggml_tensor* res_in_e_ = nullptr;
    ggml_tensor* res_hidden_ = nullptr;  // ResidualLMOutputs.residual_hidden
    ggml_cgraph* res_graph_ = nullptr;

    int n_kv_max_ = 0;
    int lm_max_len_ = 0;
    std::vector<ggml_fp16_t> kv_mask_;

    // §9 AR 产物
    bool streaming() const {
        return !options_.pcm_f32.empty();
    }
    size_t raw_samples_ = 0;
    double energy_ = 0, peak_ = 0, max_gap_ms_ = 0;
    std::vector<float> vae_chunk_, serial_z_;
    std::vector<float> wav_out_;
    std::vector<double> dit_ms_, lm_ms_, feat_ms_, vae_ms_;
    int stop_index_ = -1;
    bool stopped_ = false;
    float mu0_cos_ = 1.0f, lat0_cos_ = 1.0f;
    double ar_ms_ = 0.0;

    struct AudioEvent {
        size_t sequence = 0, frames = 0, raw_samples = 0, output_samples = 0;
        double snapshot_begin = NAN, snapshot_ready = NAN, enqueued = NAN;
        double decode_begin = NAN, raw_ready = NAN, processed_ready = NAN, write_done = NAN;
    };
    struct FrameEvent {
        int frame = 0;
        uint64_t latent_hash = 0;
        double mu_begin = NAN, mu_end = NAN, dit_begin = NAN, dit_end = NAN;
        double feat_begin = NAN, feat_end = NAN, base_begin = NAN, base_end = NAN;
        double res_begin = NAN, res_end = NAN;
    };
    std::string trace_path_;
    std::vector<AudioEvent> audio_events_;
    std::vector<FrameEvent> frame_events_;
    size_t vae_sequence_ = 0;
    std::atomic<bool> audio_cancelled_{false};
    bool vae_cpu_bound_ = false;  // 仅 VAE worker 访问
    // 最后声明：即使调用者不走正常收尾，先 join 再销毁上面的全部计算／音频状态。
    std::unique_ptr<VaePipeline> vae_pipeline_;
};

#endif  // VOXCPM_TTS_ENGINE_H
