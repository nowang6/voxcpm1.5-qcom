/**
 * @file tts_engine.cpp
 * @brief tts-bin：端到端文本→语音（M5）：tokenizer → ⑤' Prefill →
 *        ③④②①⑤ AR 闭环 → ① 流式 VAE → wav
 *
 * 逐行对齐 model-export/tools/tts.py（Python 侧已通过，M5 基线写入
 * manifest["m5_chain_fp32"]）。与 chain_m4.cpp 的差异：无任何录制种子——
 *
 *   - KV cache 由 ⑤' PrefillModel::forward 现场灌装（真实 prefill，替代
 *     lm_init.npz；缝合可行性已由 voxcpm-prefill-forward 的 seam 验证证明）；
 *   - lm_hidden/residual_hidden 取 prefill 末位输出（替代 fsq(enc_last)/
 *     res_last）；
 *   - prefix_cond 与流式 VAE 前垫 patch 从 prompt_feat（--prompt-feat 指定
 *     的 npz 中 prompt_feat [T_a,2,64] 音色 latent 资产，端侧无 VAE
 *     encoder，必须预录）尾部 host 侧切片（替代 frame_0000.npz cond /
 *     window_0000.npz）；
 *   - curr_embed 恒走 ⑤ 真实闭环（无录制 golden input_embed）；
 *   - x0：--x0-dir 读录制噪声（对拍模式，钉死噪声源），否则 mt19937_64
 *     + Box-Muller 现采（不预乘 temperature——unified-cfm 图内已 scale）；
 *   - max 帧 = min(target_text_length*6+10, --max-len, KV容量-T)。
 *
 * 循环体每帧顺序（tts.py:194-248）：
 *   mu(④proj) → ②DiT ODE(cond 更新) → ①流式 VAE 取尾 patch_len_ → stop 判定
 *   （用上一帧 ③ 的 stop_logits，stop 帧本身仍被解码）→ ⑤FeatEncoder →
 *   ③base_lm 单步 → ④residual_lm 单步。
 *
 * 对拍口径（--x0-dir 模式）：live ⑤ 闭环下 AR 混沌放大（Python fp32
 * 重放 frame~20 起即与录制发散，见根 README 定性），硬门槛为 frame0 结构
 * 一致（mu0/latent0 cos）+ stop 帧接近 Python 基线 + 音频 sanity，非全轨迹
 * Pearson。各阶段逐帧正确性由既有工具保证（voxcpm-prefill-forward 十项
 * 对拍 + chain-m4 teacher-forced 全链）。
 */

#include "tts_engine.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "ggml-backend.h"
#include "src/dit-matmul-split.h"
#include "src/dit-matmul-trace.h"
#include "src/dit-matmul.h"
#include "voxcpm/context.h"
#include "voxcpm/tokenizer.h"
#ifdef __linux__
#include <omp.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#pragma weak omp_pause_resource_all
extern "C" int kmp_get_blocktime(void) __attribute__((weak));
extern "C" void kmp_set_blocktime(int) __attribute__((weak));
#endif

using vio::die;

namespace {
// 只在首块交接期使用。LLVM 的 blocktime 是调用线程的设置；恢复后稳态沿用原值。
class ScopedOmpIdle {
   public:
    explicit ScopedOmpIdle(bool enabled)
        : active_(enabled) {
        if (!active_) return;
#ifdef __linux__
        if (kmp_get_blocktime && kmp_set_blocktime) {
            saved_ = kmp_get_blocktime();
            kmp_set_blocktime(0);
        } else if (!omp_pause_resource_all) {
            throw std::runtime_error("first VAE team requires an OpenMP idle API");
        }
        std::fprintf(stderr, "[first-team] idle tid=%ld mode=%s saved=%d\n", syscall(SYS_gettid),
                     saved_ >= 0 ? "blocktime-zero" : "soft-pause", saved_);
#else
        throw std::runtime_error("first VAE team requires Linux/Android");
#endif
    }
    ~ScopedOmpIdle() {
        restore();
    }
    void restore() {
        if (!active_) return;
#ifdef __linux__
        if (saved_ >= 0) kmp_set_blocktime(saved_);
        std::fprintf(stderr, "[first-team] idle_restore tid=%ld value=%d\n", syscall(SYS_gettid), saved_);
#endif
        active_ = false;
    }
    static void park() {
#ifdef __linux__
        // GNU 主机没有 KMP 接口；此处所有图计算已经退出，可释放其空闲团队。
        if (!(kmp_get_blocktime && kmp_set_blocktime) &&
            (!omp_pause_resource_all || omp_pause_resource_all(omp_pause_soft) != 0))
            throw std::runtime_error("cannot park idle OpenMP team");
#endif
    }

   private:
    bool active_;
    int saved_ = -1;
};

// 仅诊断 trace 采集；正式计时不读取 /proc。
void handoff_snapshot(const char* stage) {
#ifdef __linux__
    const auto at =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    std::fprintf(stderr, "[handoff] stage=%s at_ns=%lld caller=%ld\n", stage, static_cast<long long>(at),
                 syscall(SYS_gettid));
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/task")) {
        unsigned long long cpu = 0;
        std::ifstream schedstat(entry.path() / "schedstat");
        if (!(schedstat >> cpu)) continue;
        std::string stat, allowed, line;
        std::ifstream status(entry.path() / "status"), stats(entry.path() / "stat");
        std::getline(stats, stat);
        while (std::getline(status, line))
            if (line.rfind("Cpus_allowed_list:", 0) == 0) allowed = line.substr(18);
        const size_t end = stat.rfind(')');
        if (end == std::string::npos || allowed.empty()) continue;
        std::fprintf(stderr, "[handoff-thread] stage=%s tid=%s state=%c cpu_ns=%llu allowed=%s\n", stage,
                     entry.path().filename().c_str(), stat[end + 2], cpu, allowed.c_str());
    }
#else
    (void)stage;
#endif
}

// 校准专用：串行 VAE／预热结束后恢复调用线程，worker 可保留其独立绑定。
class ScopedCpuAffinity {
   public:
    explicit ScopedCpuAffinity(uint64_t mask, bool restore = true) {
        if (mask == 0) return;
#ifdef __linux__
        if (sched_getaffinity(0, sizeof(before_), &before_) != 0)
            throw std::runtime_error(std::string("sched_getaffinity: ") + std::strerror(errno));
        cpu_set_t target;
        CPU_ZERO(&target);
        for (int i = 0; i < 64; ++i)
            if (mask & (uint64_t{1} << i)) CPU_SET(i, &target);
        if (sched_setaffinity(0, sizeof(target), &target) != 0)
            throw std::runtime_error(std::string("sched_setaffinity: ") + std::strerror(errno));
        restore_ = restore;
        if (!restore)
            std::fprintf(stderr, "[affinity] tid=%ld cpu_mask=0x%llx\n", syscall(SYS_gettid),
                         static_cast<unsigned long long>(mask));
#else
        (void)restore;
        throw std::runtime_error("CPU affinity calibration requires Linux/Android");
#endif
    }
    ~ScopedCpuAffinity() {
#ifdef __linux__
        if (restore_ && sched_setaffinity(0, sizeof(before_), &before_) != 0)
            std::fprintf(stderr, "[affinity] restore failed: %s\n", std::strerror(errno));
#endif
    }

   private:
#ifdef __linux__
    cpu_set_t before_{};
#endif
    bool restore_ = false;
};
}  // namespace

// =============================================================================
// run：§1–§10 编排（原 main 顺序）
// =============================================================================

int TtsEngine::run() {
    t_run_ = Clock::now();
    try {
        if (const char* trace = std::getenv("VOXCPM_PIPELINE_TRACE")) trace_path_ = trace;
        if (options_.vae_first_ar_team && (!options_.vae_warmup_ar_team || !options_.vae_cpu_mask))
            throw std::runtime_error("first VAE team requires warmup-team calibration and a bound VAE worker");
        if (options_.vae_warmup_ar_team &&
            (!options_.parallel_vae || options_.vae_threads != 1 || !options_.ar_cpu_mask))
            throw std::runtime_error("VAE warmup team requires bound parallel generation and single-thread VAE");
        if (options_.cpu_threadpool || options_.ar_cpu_mask || options_.vae_cpu_mask) {
            if (options_.backend_name != "cpu" || options_.vae_window)
                throw std::runtime_error("CPU affinity calibration only supports the CPU incremental path");
            if (options_.vae_cpu_mask &&
                ((!options_.parallel_vae && !options_.separate_vae) || options_.vae_threads != 1))
                throw std::runtime_error("VAE affinity requires a separate single-thread backend");
        }
        if (options_.parallel_vae || options_.separate_vae) {
            if (options_.backend_name != "cpu" || options_.vae_window || options_.vae_decode_every != 3)
                throw std::runtime_error("独立 VAE 仅支持 --backend cpu 的 N=3 增量路径");
            if (options_.threads < 1 || options_.ar_threads < 0 || options_.vae_threads < 1 ||
                options_.vae_queue_capacity < 1 || options_.vae_queue_capacity > 2)
                throw std::runtime_error("无效的 VAE 线程数或队列容量（仅支持 1/2）");
            if (std::getenv("VOXCPM_PROFILE_OPS"))
                throw std::runtime_error("独立 VAE 不支持逐节点 VOXCPM_PROFILE_OPS 画像");
        }
        resolve_texts();
        load_models();
        stretch_active_ = options_.enable_time_stretch && options_.tempo != 1.0f;
        if (stretch_active_) {
            const auto t0 = Clock::now();
            if (!time_stretch_.init(sample_rate_, 1, options_.tempo)) throw std::runtime_error("Sonic 初始化失败");
            sonic_init_ms_ = ms_since(t0);
        }
        tokenize();
        build_prefill_inputs();
        compute_effective_max();
        run_prefill();
        // prefill 影子（VOXCPM_PREFILL_QC 派生副本）只服务 forward_seq；
        // AR 闭环只走 forward_step（恒用原权重 / step 影子），prefill 一结束
        // 立即归还 ~数百 MB 常驻（在 build_ar_graphs 的 arena reserve 之前）
        {
            const size_t seq_bytes =
                base_lm_.release_seq_weights() + res_lm_.release_seq_weights() + feat_encoder_.release_seq_weights();
            if (seq_bytes > 0) {
                std::fprintf(stderr, "[mem] prefill 影子已释放（-%.0f MB）\n",
                             static_cast<double>(seq_bytes) / (1024.0 * 1024.0));
            }
        }
        if (vae_backend_ && options_.ar_threads > 0) backend_->set_n_threads(options_.ar_threads);
        slice_first_frame_cond();
        const auto t_graph = Clock::now();
        build_vae_decoder();
        build_ar_graphs();
        graph_ms_ += ms_since(t_graph);
        run_ar_loop();
        if (vae_pipeline_)
            vae_pipeline_->finish();
        else
            finish_audio();
        write_pipeline_trace();
        finalize();
        return 0;
    } catch (const std::exception& error) {
        audio_cancelled_.store(true, std::memory_order_release);
        vae_pipeline_.reset();  // 先取消、唤醒、join，再操作工作线程持有的 Sonic。
        time_stretch_.reset();
        std::fprintf(stderr, "[tts] %s\n", error.what());
        return 1;
    } catch (...) {
        audio_cancelled_.store(true, std::memory_order_release);
        vae_pipeline_.reset();
        time_stretch_.reset();
        std::fprintf(stderr, "[tts] unknown callback error\n");
        return 1;
    }
}

void TtsEngine::append_audio(const float* pcm, size_t samples) {
    if (options_.parallel_vae && audio_cancelled_.load(std::memory_order_acquire))
        throw std::runtime_error("audio cancelled");
    if (samples == 0) return;
    t_last_raw_ = Clock::now();
    if (first_raw_ms_ < 0.0) first_raw_ms_ = ms_since(t_pipeline_);
    wav_out_.insert(wav_out_.end(), pcm, pcm + samples);
    if (!stretch_active_) {
        consume_audio(pcm, samples);
        return;
    }
    const auto t0 = Clock::now();
    const double sink_before = sink_write_ms_;
    if (!time_stretch_.process(pcm, static_cast<int>(samples), processed_chunk_))
        throw std::runtime_error("Sonic PCM 写入失败");
    consume_audio(processed_chunk_.data(), processed_chunk_.size());
    const double elapsed = ms_since(t0) - (sink_write_ms_ - sink_before);
    sonic_process_ms_ += elapsed;
    sonic_call_ms_.push_back(elapsed);
    // 固定 80 ms 参考窗归一化（与 patch 长度无关、跨模型可比；VoxCPM1.5 每 patch 为 160 ms）
    sonic_ms_per_80_.push_back(elapsed * (0.080 * sample_rate_) / samples);
}

void TtsEngine::consume_audio(const float* pcm, size_t samples) {
    if (options_.parallel_vae && audio_cancelled_.load(std::memory_order_acquire))
        throw std::runtime_error("audio cancelled");
    if (samples == 0) return;
    t_last_pcm_ = Clock::now();
    if (first_processed_ms_ < 0.0) first_processed_ms_ = ms_since(t_pipeline_);
    output_samples_ += samples;
    if (stretch_active_) processed_wav_.insert(processed_wav_.end(), pcm, pcm + samples);
    if (pcm_sink_.write) {
        const auto t0 = Clock::now();
        const bool ok = pcm_sink_.write(pcm, samples, sample_rate_);
        t_last_sink_ = Clock::now();
        sink_write_ms_ += ms_since(t0);
        if (!ok) throw std::runtime_error("PCM 消费者取消或写入失败");
    }
}

void TtsEngine::finish_audio() {
    if (options_.vae_first_ar_team && !trace_path_.empty()) handoff_snapshot("steady_finish");
    if (options_.parallel_vae && audio_cancelled_.load(std::memory_order_acquire))
        throw std::runtime_error("audio cancelled");
    const size_t before = output_samples_;
    if (stretch_active_) {
        const auto t0 = Clock::now();
        const double sink_before = sink_write_ms_;
        if (!time_stretch_.flush(processed_chunk_)) throw std::runtime_error("Sonic flush 失败");
        t_last_pcm_ = Clock::now();
        consume_audio(processed_chunk_.data(), processed_chunk_.size());
        time_stretch_.reset();
        sonic_flush_ms_ = ms_since(t0) - (sink_write_ms_ - sink_before);
    }
    if (output_samples_ > 0)
        pipeline_ms_ = std::chrono::duration<double, std::milli>(t_last_pcm_ - t_pipeline_).count();
    if (!trace_path_.empty() && output_samples_ > before) {
        AudioEvent event;
        event.sequence = vae_sequence_;
        event.output_samples = output_samples_ - before;
        event.processed_ready = std::chrono::duration<double, std::milli>(t_last_pcm_ - t_pipeline_).count();
        if (pcm_sink_.write)
            event.write_done = std::chrono::duration<double, std::milli>(t_last_sink_ - t_pipeline_).count();
        audio_events_.push_back(event);
    }
    if (pcm_sink_.finish) {
        const auto t0 = Clock::now();
        const bool ok = pcm_sink_.finish();
        sink_finish_ms_ = ms_since(t0);
        t_sink_finished_ = Clock::now();
        if (!ok) throw std::runtime_error("PCM 消费者结束失败");
    }
}

void TtsEngine::submit_vae_block(int frames, bool tail) {
    if (!vae_backend_ && trace_path_.empty()) {
        std::vector<float> audio;
        decode_incremental(frames, tail, audio);
        append_audio(audio.data(), audio.size());
        return;
    }
    VaeTask task;
    task.sequence = vae_sequence_++;
    task.frames = frames;
    task.tail = tail;
    task.snapshot_begin = Clock::now();
    compose_vae_z(frames, tail, task.z);
    task.snapshot_ready = Clock::now();
    task.enqueued = task.snapshot_ready;
    if (vae_pipeline_) {
        // forkA：首块不再借 AR 线程池同步解码（producer 等待 ~56ms 全在 RTF 墙钟内），
        // 首块与稳态块同样走 VAE 单线程异步解码；AR 产出节奏 71ms/帧 快于 VAE
        // 消费节奏 ~49ms/帧，队列不会积压，首音频稍晚但 RTF_output 更低。
        vae_pipeline_->submit(std::move(task));
    } else
        consume_vae_task(std::move(task));
}

void TtsEngine::consume_vae_task(VaeTask task) {
    const auto begin = Clock::now();
    std::vector<float> audio;
    // forkA：first-team 借池同步解码已移除，首块与稳态块同路径（VAE 单线程异步）
    if (task.tail && options_.parallel_vae && options_.ar_threads > 0 && ar_threadpool_) {
        // 尾块：AR 循环已退出、AR 线程池空闲，借 3 线程解码最后一块
        // （复用 first-team 的绑定/线程池接管模式；无生产者竞争，免 OmpIdle）
        ScopedCpuAffinity affinity(options_.ar_cpu_mask);
        auto& decoder = vae_backend();
        decoder.set_n_threads(options_.ar_threads);
        ggml_backend_cpu_set_threadpool(decoder.raw_backend(), ar_threadpool_.get());
        std::fprintf(stderr, "[tail-team] decode threads=%d cpu_mask=0x%llx\n", options_.ar_threads,
                     static_cast<unsigned long long>(options_.ar_cpu_mask));
        try {
            decode_vae_input(task.z, task.frames, audio);
        } catch (...) {
            ggml_backend_cpu_set_threadpool(decoder.raw_backend(), nullptr);
            decoder.set_n_threads(options_.vae_threads);
            throw;
        }
        ggml_backend_cpu_set_threadpool(decoder.raw_backend(), nullptr);
        decoder.set_n_threads(options_.vae_threads);
    } else
        decode_vae_input(task.z, task.frames, audio);
    if (options_.vae_first_ar_team && task.sequence == 1 && !trace_path_.empty()) handoff_snapshot("steady_second");
    vae_ms_.push_back(ms_since(begin));
    vae_audio_ms_.push_back(1000.0 * task.frames * patch_len_ / sample_rate_);
    const size_t before = output_samples_;
    append_audio(audio.data(), audio.size());
    if (!trace_path_.empty()) {
        const auto at = [this](Clock::time_point t) {
            return std::chrono::duration<double, std::milli>(t - t_pipeline_).count();
        };
        AudioEvent event;
        event.sequence = task.sequence;
        event.frames = task.frames;
        event.raw_samples = audio.size();
        event.output_samples = output_samples_ - before;
        event.snapshot_begin = at(task.snapshot_begin);
        event.snapshot_ready = at(task.snapshot_ready);
        event.enqueued = at(task.enqueued);
        event.decode_begin = at(begin);
        event.raw_ready = at(t_last_raw_);
        if (event.output_samples) {
            event.processed_ready = at(t_last_pcm_);
            if (pcm_sink_.write) event.write_done = at(t_last_sink_);
        }
        audio_events_.push_back(event);
    }
}

void TtsEngine::bind_vae_cpu() {
    if (options_.vae_cpu_mask && !vae_cpu_bound_) {
        ScopedCpuAffinity bind(options_.vae_cpu_mask, false);
        vae_cpu_bound_ = true;
    }
}

void TtsEngine::write_pipeline_trace() {
    if (trace_path_.empty()) return;
    std::ofstream audio(trace_path_), frames(trace_path_ + ".frames.csv");
    if (!audio || !frames) throw std::runtime_error("cannot open pipeline trace");
    audio << std::setprecision(12)
          << "sequence,frames,raw_samples,output_samples,snapshot_begin_ms,snapshot_ready_ms,enqueued_ms,decode_begin_"
             "ms,raw_ready_ms,processed_ready_ms,write_done_ms\n";
    for (const auto& e : audio_events_)
        audio << e.sequence << ',' << e.frames << ',' << e.raw_samples << ',' << e.output_samples << ','
              << e.snapshot_begin << ',' << e.snapshot_ready << ',' << e.enqueued << ',' << e.decode_begin << ','
              << e.raw_ready << ',' << e.processed_ready << ',' << e.write_done << '\n';
    frames << std::setprecision(12)
           << "frame,latent_hash,mu_begin_ms,mu_end_ms,dit_begin_ms,dit_end_ms,feat_begin_ms,feat_end_ms,base_begin_ms,"
              "base_end_ms,res_begin_ms,res_end_ms\n";
    for (const auto& e : frame_events_)
        frames << e.frame << ',' << e.latent_hash << ',' << e.mu_begin << ',' << e.mu_end << ',' << e.dit_begin << ','
               << e.dit_end << ',' << e.feat_begin << ',' << e.feat_end << ',' << e.base_begin << ',' << e.base_end
               << ',' << e.res_begin << ',' << e.res_end << '\n';
    audio.flush();
    frames.flush();
    if (!audio || !frames) throw std::runtime_error("cannot write pipeline trace");
}

// =============================================================================
// §1 manifest（可选：text/prompt_text/z* 默认值来源）
// =============================================================================

void TtsEngine::resolve_texts() {
    manifest_ = vio::JsonValue{};  // 未给 --manifest 时保持 Null，json_* 一律回落默认
    if (!options_.manifest_path.empty()) manifest_ = vio::parse_json_file(options_.manifest_path);

    // 定义了一个 lambda 函数 json_int，用于从 manifest.json 中安全地读取整数配置
    auto json_int = [&](const char* key, int def) -> int {
        const vio::JsonValue* v = manifest_.find(key);
        return v ? static_cast<int>(v->number) : def;
    };
    // 定义了一个 lambda 函数 json_str，用于从 manifest.json 中安全地读取字符串配置
    auto json_str = [&](const char* key, const char* def) -> std::string {
        const vio::JsonValue* v = manifest_.find(key);
        return v ? v->string : std::string(def);
    };

    // 仅记录 manifest 的声明值供 §2 与 GGUF 交叉校验；未给 --manifest 时为 0，跳过校验。
    sample_rate_ = json_int("sample_rate", 0);
    patch_len_ = json_int("patch_len_samples", 0);

    text_ = options_.text.empty() ? json_str("text", "") : options_.text;
    prompt_text_ = options_.prompt_text.empty() ? json_str("prompt_text", "") : options_.prompt_text;
    if (text_.empty() || prompt_text_.empty()) die("缺少 text/prompt_text（CLI 或 manifest）");

    // use_cfg_zero_star：录制各帧恒同值（取 frames[0]），CLI --no-cfg-zero-star 关闭
    // （蒸馏模型无 CFG-Zero* 语义，manifest 覆盖无意义；distill 标志在 load_models
    //  从 GGUF 元数据取得，此处尚未可知，覆盖逻辑挪到 use_distill 判定后跳过）
    if (options_.use_cfg_zero_star) {
        if (const vio::JsonValue* frames = manifest_.find("frames")) {
            if (!frames->array.empty()) {
                if (const vio::JsonValue* f = frames->array[0].find("use_cfg_zero_star")) {
                    options_.use_cfg_zero_star = f->boolean;
                }
            }
        }
    }
    std::fprintf(stderr, "tts-bin: threads=%d seed=%d\n  prompt_text: %s\n  target_text: %s\n", options_.threads,
                 options_.seed, prompt_text_.c_str(), text_.c_str());
}

// =============================================================================
// §2 后端 + 模型
// =============================================================================

namespace {

// P0-2：五列内核按核加权分块要求线程号与物理核一一对应。串行 CPU 路径上尚未
// 绑核时，若进程可用 CPU 恰好等于线程数（如 taskset -c 5-7 --threads 3），
// 按进程掩码建立 strict_cpu 线程池；否则保持原样，内核均分。
// 线程池作用于整张图，只在五列内核实际启用时才改变：显式绑核（ar_cpu_mask）
// 和 Android 默认绑核保持不变，内核未启用时保留既有调度。
void pin_threadpool_for_row_split(Options& opt) {
#if defined(__linux__) || defined(__ANDROID__)
    if (opt.ar_cpu_mask != 0 || opt.backend_name != "cpu" || opt.vae_window || opt.parallel_vae || opt.separate_vae ||
        opt.serial_vae)
        return;
    if (voxcpm::dit_row_split_env() == voxcpm::DitRowSplitMode::kOff) return;
    if (!voxcpm::dit_fmlal_enabled()) {
        // 显式请求了行分配、但五列内核未启用（无 FP16FML 或 VOXCPM_DIT_FMLAL=off）时说明原因。
        if (const char* requested = std::getenv("VOXCPM_DIT_ROW_SPLIT"); requested != nullptr && *requested != '\0')
            std::fprintf(stderr, "[dit-split] 五列内核未启用（无 FP16FML 或 VOXCPM_DIT_FMLAL=off），不改变线程池\n");
        return;
    }
    if (opt.threads < 2 || opt.threads > voxcpm::kDitRowSplitMaxThreads) {
        std::fprintf(stderr, "[dit-split] threads=%d 超出行分配范围，不绑核，五列内核均分\n", opt.threads);
        return;
    }
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return;
    uint64_t mask = 0;
    for (int i = 0; i < 64 && i < CPU_SETSIZE; ++i)
        if (CPU_ISSET(i, &allowed)) mask |= uint64_t{1} << i;
    if (CPU_COUNT(&allowed) != opt.threads || CPU_ISSET(63, &allowed) || __builtin_popcountll(mask) != opt.threads) {
        std::fprintf(stderr, "[dit-split] 进程可用 CPU 数与线程数 %d 不一致，不绑核，五列内核均分\n", opt.threads);
        return;
    }
    opt.cpu_threadpool = true;
    opt.ar_cpu_mask = mask;
    std::fprintf(stderr, "[cpu-streaming] threads=%d cpu_mask=0x%llx strict（VOXCPM_DIT_ROW_SPLIT）\n", opt.threads,
                 static_cast<unsigned long long>(mask));
#else
    (void)opt;
#endif
}

}  // namespace

void TtsEngine::load_models() {
    using namespace voxcpm;
    t_load_ = Clock::now();
    backend_ = std::make_unique<VoxCPMBackend>(options_.threads);
    if (options_.parallel_vae || options_.separate_vae)
        vae_backend_ = std::make_unique<VoxCPMBackend>(options_.vae_threads);

    // 逐算子画像（VOXCPM_PROFILE_OPS=1）：挂到单 backend sched，backend 在每次
    // 建 sched 时自动重挂。注意 eval callback 强制逐节点 graph_view，绝对耗时
    // 相对生产路径膨胀，只看占比。
    profile_ops_ = std::getenv("VOXCPM_PROFILE_OPS") != nullptr;
    if (profile_ops_) {
        backend_->set_eval_callback(OpProfiler::callback, &profiler_);
        // 模型加载/派生权重期间的 compute 单列，避免混入 prefill/AR 阶段。
        profiler_.begin_call("model_load");
        // 可选 CSV：阶段、算子、实现标识、权重名、形状、buffer 类型与调用次数。
        // 未设置时仅保留控制台摘要。
        if (const char* csv = std::getenv("VOXCPM_PROFILE_OPS_CSV")) profiler_.csv_path = csv;
    }
    // 诊断构建的可选逐线程采样（VOXCPM_DIT_THREAD_TRACE_CSV=<路径>）。
    // 生产默认不设置；仅在需要解释 DiT 阶段耗时/负载不均时启用。
#if defined(VOXCPM_DIT_THREAD_TRACE)
    if (const char* trace_csv = std::getenv("VOXCPM_DIT_THREAD_TRACE_CSV")) {
        DitThreadTraceConfig tcfg;
        tcfg.csv_path = trace_csv;
        tcfg.n_threads = options_.threads;
        if (const char* every = std::getenv("VOXCPM_DIT_THREAD_TRACE_EVERY"))
            tcfg.sample_every = std::max(1, std::atoi(every));
        if (const char* cap = std::getenv("VOXCPM_DIT_THREAD_TRACE_CAP"))
            tcfg.max_samples_per_thread = static_cast<size_t>(std::strtoull(cap, nullptr, 10));
        if (!voxcpm::dit_thread_trace_enable(tcfg)) throw std::runtime_error("DiT 逐线程采样初始化失败（缓冲区不足）");
        std::fprintf(stderr, "[dit-trace] enabled csv=%s n_threads=%d every=%d\n", tcfg.csv_path.c_str(),
                     tcfg.n_threads, tcfg.sample_every);
    }
#endif
    store_ = std::make_shared<VoxCPMWeightStore>();
    if (!store_->load_from_file(options_.model_path, *backend_)) {
        die("无法加载模型: " + options_.model_path);
    }

    // 统一 CFM 配置
    UnifiedCFMConfig dcfg;
    dcfg.load_from_store(*store_);
    // 官方双分支及 VoxCPM1.5 的九列输入都不使用五列内核。
    const bool five_columns = dcfg.use_distill && dcfg.patch_size == 2;
    if (five_columns) pin_threadpool_for_row_split(options_);
    if (options_.cpu_threadpool || options_.ar_cpu_mask) {
        auto params = ggml_threadpool_params_default(std::max(options_.threads, options_.ar_threads));
        if (options_.ar_cpu_mask) {
            for (int i = 0; i < 64; ++i) params.cpumask[i] = (options_.ar_cpu_mask >> i) & 1;
            params.strict_cpu = true;
        }
        ar_threadpool_.reset(ggml_threadpool_new(&params));
        if (!ar_threadpool_) throw std::runtime_error("cannot create generation CPU pool");
        ggml_backend_cpu_set_threadpool(backend_->raw_backend(), ar_threadpool_.get());
        std::fprintf(stderr, "[affinity] ar_mask=0x%llx pool_threads=%d strict=%d\n",
                     static_cast<unsigned long long>(options_.ar_cpu_mask), params.n_threads, params.strict_cpu);
    }
    // P0-2：线程号与物理核一一对应（strict_cpu 线程池）后，五列内核才能按核加权
    // 分块。pin_requested 只表示已请求绑核，不代表操作系统已绑核成功；线程→CPU
    // 的实际映射只来自测量窗内每次内核入口处的采样，见收尾报告的 cpu= 字段。
    // 未请求绑核时 auto 保持均分。各形状的分配结果在收尾时打印。
    {
        DitRowSplitMode split = DitRowSplitMode::kOff;
        if (!dit_row_split_parse(std::getenv("VOXCPM_DIT_ROW_SPLIT"), &split))
            std::fprintf(stderr, "[dit-split] 无法识别 VOXCPM_DIT_ROW_SPLIT，按 off 处理\n");
        const bool pin_requested = options_.ar_cpu_mask != 0;
        dit_row_split_configure(split, pin_requested);
        if (five_columns && dit_fmlal_enabled())
            std::fprintf(stderr, "[dit-split] row split: mode=%s pin_requested=%d\n", dit_row_split_mode_name(split),
                         pin_requested ? 1 : 0);
    }

    if (!vae_.load_from_store(store_, /*require_encoder=*/false)) die("加载 audio_vae.* 权重失败");
    if (!vae_.ensure_derived_weights(vae_backend())) die("VAE 派生权重构建失败");

    if (!dit_.load_from_store(store_)) die("加载 dit.* 权重失败");
    if (!dit_.ensure_derived_weights(*backend_)) die("DiT 派生张量构建失败");

    run_cfg_.n_timesteps = options_.timesteps > 0 ? options_.timesteps : dcfg.n_timesteps;
    run_cfg_.cfg_value = options_.cfg > 0.0f ? options_.cfg : dcfg.cfg_value;
    run_cfg_.temperature = dcfg.temperature;
    run_cfg_.sway_sampling_coef = dcfg.sway_sampling_coef;
    run_cfg_.use_cfg_zero_star = options_.use_cfg_zero_star;
    run_cfg_.use_distill = dcfg.use_distill;
    if (dcfg.use_distill) {
        // 蒸馏求解无 CFG-Zero* 语义（CFG 已烘焙进 w 嵌入）；cfg_value 即训练 w=2.0，
        // 用户显式传 --cfg 偏离值时告警不阻断（w 嵌入只见过训练值）
        run_cfg_.use_cfg_zero_star = false;
        if (options_.use_cfg_zero_star == false) {
            std::fprintf(stderr, "[distill] 提示: --no-cfg-zero-star 在蒸馏模式下无意义（已忽略）\n");
        }
        if (options_.cfg > 0.0f && std::abs(run_cfg_.cfg_value - 2.0f) > 1e-3f) {
            std::fprintf(stderr, "[distill] 告警: --cfg=%g ≠ 训练 w=2.0，蒸馏 CFG 已烘焙，偏离值语义未定义\n",
                         run_cfg_.cfg_value);
        }
    }
    cfm_ = std::make_unique<UnifiedCFM>(dit_, run_cfg_);

    if (!base_lm_.load_from_store(store_)) die("加载 base_lm.*/fsq_layer.*/stop_* 权重失败");

    if (!res_lm_.load_from_store(store_)) die("加载 residual_lm.*/lm_to_dit_proj.*/res_to_dit_proj.* 权重失败");
    // base/res 的 KV cache 等派生张量不在此处分配：容量须等 §7 算出本次合成的
    // effective_max 后自动收缩（compute_effective_max，build_prefill_inputs 与
    // run_prefill 之间）再一次性分配——load 期文本未分词，需求未知。

    if (!feat_encoder_.load_from_store(store_)) die("加载 feat_encoder.*/enc_to_lm_proj.* 权重失败");
    if (!feat_encoder_.ensure_derived_weights(*backend_)) die("FeatEncoder 派生张量构建失败");

    // QC 影子权重（base/res 的 seq + step，见 compute_effective_max）：派生时机
    // 依赖 KV 容量收缩后的派生张量（rope 因子回填 model.layers），须在其后调用。
    // feat 的 seq 影子同段派生（保持原相对顺序）。

    prefill_ = std::make_unique<PrefillModel>(base_lm_, res_lm_, feat_encoder_);
    if (!prefill_->load_from_store(store_)) die("PrefillModel 加载失败（embed_tokens 缺失？）");
    const PrefillConfig& pcfg = prefill_->config();

    hidden_size_ = base_lm_.config().hidden_size;
    channel_size_ = dcfg.in_channels;  // 64
    patch_size_ = dcfg.patch_size;     // GGUF voxcpm_dit_config_patch_size（0.5B=2，1.5=4）

    // 检查模型配置一致性
    if (res_lm_.config().hidden_size != hidden_size_ || dit_.config().hidden_size != hidden_size_)
        die("base/residual/dit hidden_size 不一致");
    if (res_lm_.config().max_length != base_lm_.config().max_length) die("base/residual KV 容量不一致");
    if (dcfg.in_channels != feat_encoder_.config().in_dim)
        die("DiT in_channels 与 feat in_dim 不一致（prompt_feat 切片口径依赖二者相等）");

    // 采样率与 patch 采样点数以 GGUF 为准，manifest 只做交叉校验。二者决定
    // decode_vae_input 的切片长度（keep = n_real·patch_len_）与 WAV 头，不再使用
    // 0.5B 时代的 16000/1280 兜底。
    {
        const int hop = vae_.config().hop_length();
        if (hop != vae_.config().decode_hop_length())
            die("encoder_rates 乘积 " + std::to_string(hop) + " ≠ decoder_rates 乘积 " +
                std::to_string(vae_.config().decode_hop_length()) +
                "（decode_vae_input 按 patch_len 切片的假设不成立）");
        const int gguf_sr = vae_.config().output_sample_rate();
        const int gguf_patch_len = hop * patch_size_;
        if (manifest_.find("sample_rate") != nullptr && sample_rate_ != gguf_sr)
            die("manifest sample_rate=" + std::to_string(sample_rate_) + " ≠ GGUF " + std::to_string(gguf_sr) +
                "（夹具与模型不匹配，请重录 assets/mock）");
        if (manifest_.find("patch_len_samples") != nullptr && patch_len_ != gguf_patch_len)
            die("manifest patch_len_samples=" + std::to_string(patch_len_) + " ≠ GGUF hop×patch_size " +
                std::to_string(gguf_patch_len) + "（夹具与模型不匹配，请重录 assets/mock）");
        sample_rate_ = gguf_sr;
        patch_len_ = gguf_patch_len;
        std::fprintf(stderr, "[models] vae sr=%d hop=%d patch_size=%d → patch_len=%d 采样（%.0f ms/AR 帧）\n",
                     sample_rate_, hop, patch_size_, patch_len_, 1000.0 * patch_len_ / sample_rate_);
    }
    load_ms_ = ms_since(t_load_);
    std::fprintf(stderr,
                 "[models] load = %.1f ms | dit(ts=%d cfg=%g sway=%g temp=%g z*=%d distill=%d) base(L=%d) res(L=%d) "
                 "feat | vocab=%d\n",
                 load_ms_, run_cfg_.n_timesteps, run_cfg_.cfg_value, run_cfg_.sway_sampling_coef, run_cfg_.temperature,
                 run_cfg_.use_cfg_zero_star ? 1 : 0, run_cfg_.use_distill ? 1 : 0, base_lm_.config().n_layer,
                 res_lm_.config().n_layer, pcfg.vocab_size);
}

// =============================================================================
// §3 分词（tools.tts.py:116-119 同口径，无 BOS）
// =============================================================================

void TtsEngine::tokenize() {
    using namespace voxcpm;
    const auto t_tok = Clock::now();
    VoxCPMTokenizer tok;
    if (!tok.load_from_gguf(options_.tokenizer_path)) die("tokenizer 加载失败: " + options_.tokenizer_path);
    const ChineseCharSplitTokenizer split(tok);
    full_text_ids_ = split.encode(prompt_text_ + text_, /*add_bos=*/false);
    target_text_length_ = static_cast<int>(split.encode(text_, false).size());
    std::fprintf(stderr, "[tokenize] %zu ids（prompt_text+text），target_text_length=%d（%.1f ms）\n",
                 full_text_ids_.size(), target_text_length_, ms_since(t_tok));
    if (full_text_ids_.empty()) die("分词结果为空");
}

// =============================================================================
// §4 prompt_feat 资产 + prefill 输入构建
// =============================================================================

void TtsEngine::build_prefill_inputs() {
    const std::string& pf_path = options_.prompt_feat_path;  // parse_args 已校验存在
    const vio::NpyArray pf_a = vio::read_npz_array(pf_path, "prompt_feat");
    if (pf_a.empty() || pf_a.shape.size() != 3 || pf_a.dim(1) != patch_size_ ||
        pf_a.dim(2) != feat_encoder_.config().in_dim)
        die("prompt_feat 形状不是 [T_a," + std::to_string(patch_size_) + "," +
            std::to_string(feat_encoder_.config().in_dim) +
            "]（音色 latent npz，如 record_mock 的 prefill.npz）: " + pf_path);
    prompt_feat_len_ = static_cast<int>(pf_a.dim(0));
    if (prompt_feat_len_ < 2) die("prompt_feat 不足 2 patch（流式前垫需要），暂不支持");

    // 把 prompt_feat 张量逐元素拷贝成一个确定的行主序（C order）布局，
    // 同时兼容输入文件可能是列主序（Fortran order）存储的情况
    pf_rm_.resize(static_cast<size_t>(prompt_feat_len_) * patch_size_ * feat_encoder_.config().in_dim);
    for (int j = 0; j < prompt_feat_len_; ++j)
        for (int p = 0; p < patch_size_; ++p)
            for (int c = 0; c < feat_encoder_.config().in_dim; ++c) {
                const size_t src = pf_a.fortran_order
                                       ? static_cast<size_t>(j) + static_cast<size_t>(prompt_feat_len_) * p +
                                             static_cast<size_t>(prompt_feat_len_) * patch_size_ * c
                                       : (static_cast<size_t>(j) * patch_size_ + p) * feat_encoder_.config().in_dim + c;
                pf_rm_[(static_cast<size_t>(j) * patch_size_ + p) * feat_encoder_.config().in_dim + c] = pf_a.data[src];
            }

    // build_prefill_inputs（lm/prefill.py:42-88）：text = ids++[audio_start]，
    // feat = zeros(L 行) ⊕ prompt_feat，T = L + T_a
    text_length_ = static_cast<int>(full_text_ids_.size()) + 1;
    prefill_len_ = text_length_ + prompt_feat_len_;
    if (prefill_len_ > voxcpm::prefill_max_len)
        die("prefill 序列长 " + std::to_string(prefill_len_) + " > kPrefillMaxSeq(" +
            std::to_string(voxcpm::prefill_max_len) + ")，分块 prefill 未实现");
    if (prefill_len_ > base_lm_.config().max_length) die("prefill 序列长超过 KV 容量");
    full_text_ids_.push_back(static_cast<int32_t>(prefill_->config().audio_start_token));  // L = ids.size()

    // 把"文本 token 段"和"音频特征段"拼接成一条长度为 prefill_len = text_length + prompt_feat_len 的混合序列，
    //  一次性喂给 base_lm + residual_lm 灌装 KV cache
    in_dim_ = feat_encoder_.config().in_dim;
    tok_text_.assign(static_cast<size_t>(prefill_len_), 0);
    text_mask_.assign(static_cast<size_t>(prefill_len_), 0.0f);
    feat_mask_.assign(static_cast<size_t>(prefill_len_), 1.0f);
    feat_in_.assign(static_cast<size_t>(prefill_len_) * patch_size_ * in_dim_, 0.0f);
    for (int i = 0; i < text_length_; ++i) {
        tok_text_[static_cast<size_t>(i)] = full_text_ids_[static_cast<size_t>(i)];
        text_mask_[static_cast<size_t>(i)] = 1.0f;
        feat_mask_[static_cast<size_t>(i)] = 0.0f;
    }
    std::memcpy(feat_in_.data() + static_cast<size_t>(text_length_) * patch_size_ * in_dim_, pf_rm_.data(),
                static_cast<size_t>(prompt_feat_len_) * patch_size_ * in_dim_ * sizeof(float));
    std::fprintf(stderr, "[prefill-in] T=%d（text %d + audio %d）audio_start=%d\n", prefill_len_, text_length_,
                 prompt_feat_len_, prefill_->config().audio_start_token);

    // captures_dir 硬校验：分词必须与录制逐位一致（text_token 与 prompt_feat
    // 同录于一份 npz，故直接复用 --prompt-feat 文件做校验）
    comparison_mode_ = !options_.captures_dir.empty();
    if (comparison_mode_) {
        const vio::NpyArray rec = vio::read_npz_array(pf_path, "text_token");
        if (rec.empty()) die("--x0-dir 模式需要 prompt-feat npz 含 text_token 做录制校验");
        // 录制长度必须覆盖本次文本段：短录制直接报错（而非越界读垃圾数据
        // 后再触发 mismatch），提示重录或核对 --text/--prompt-text
        if (rec.data.size() < static_cast<size_t>(text_length_))
            die("prompt-feat npz text_token 长度 " + std::to_string(rec.data.size()) + " < 本次 text_length " +
                std::to_string(text_length_) + "（录制与 --text/--prompt-text 不匹配，请重录 captures）");
        for (int i = 0; i < text_length_; ++i) {
            if (static_cast<int32_t>(std::lroundf(rec.data[static_cast<size_t>(i)])) !=
                tok_text_[static_cast<size_t>(i)])
                die("--x0-dir 模式要求 --text/--prompt-text 与录制一致（tokenizer parity 失败）");
        }
    }
}

// =============================================================================
// §5 Prefill（真实 KV 灌装，替代 lm_init 种子）
// =============================================================================

void TtsEngine::run_prefill() {
    using namespace voxcpm;
    const auto t_graph = Clock::now();
    lm_hidden_.assign(static_cast<size_t>(hidden_size_), 0.0f);
    residual_hidden_.assign(static_cast<size_t>(hidden_size_), 0.0f);
    {
        VoxCPMContext graph_ctx(ContextType::Graph, 4096, 8192);  // 与 tools/prefill_forward.cpp 对齐
        ggml_tensor* tok_t = graph_ctx.new_tensor_1d(GGML_TYPE_I32, prefill_len_);
        ggml_tensor* tm_t = graph_ctx.new_tensor_1d(GGML_TYPE_F32, prefill_len_);
        ggml_tensor* fm_t = graph_ctx.new_tensor_1d(GGML_TYPE_F32, prefill_len_);
        ggml_tensor* feat_t = graph_ctx.new_tensor_3d(GGML_TYPE_F32, in_dim_, patch_size_, prefill_len_);
        ggml_set_input(tok_t);
        ggml_set_input(tm_t);
        ggml_set_input(fm_t);
        ggml_set_input(feat_t);

        const PrefillOutputs out = prefill_->forward(graph_ctx, tok_t, tm_t, fm_t, feat_t);
        ggml_set_output(out.lm_hidden);
        ggml_set_output(out.residual_hidden);
        ggml_cgraph* graph = graph_ctx.new_graph();
        graph_ctx.build_forward(graph, out.lm_hidden);
        graph_ctx.build_forward(graph, out.residual_hidden);
        for (ggml_tensor* s : out.sinks) graph_ctx.build_forward(graph, s);
        backend_->reserve_compute_memory(graph, "tts-bin.prefill");
        backend_->alloc_graph(graph, "tts-bin.prefill");

        kv_clear(base_lm_);
        kv_clear(res_lm_);
        backend_->tensor_set(tok_t, tok_text_.data(), 0, static_cast<size_t>(prefill_len_) * sizeof(int32_t));
        backend_->tensor_set(tm_t, text_mask_.data(), 0, static_cast<size_t>(prefill_len_) * sizeof(float));
        backend_->tensor_set(fm_t, feat_mask_.data(), 0, static_cast<size_t>(prefill_len_) * sizeof(float));
        backend_->tensor_set(feat_t, feat_in_.data(), 0,
                             static_cast<size_t>(prefill_len_) * patch_size_ * in_dim_ * sizeof(float));
        const auto t0 = Clock::now();
        graph_ms_ += std::chrono::duration<double, std::milli>(t0 - t_graph).count();
        t_pipeline_ = t0;
        if (profile_ops_) profiler_.begin_call("prefill");
        if (backend_->compute(graph) != GGML_STATUS_SUCCESS) die("prefill compute failed");
        prefill_ms_ = ms_since(t0);
        backend_->tensor_get(out.lm_hidden, lm_hidden_.data(), 0, static_cast<size_t>(hidden_size_) * sizeof(float));
        backend_->tensor_get(out.residual_hidden, residual_hidden_.data(), 0,
                             static_cast<size_t>(hidden_size_) * sizeof(float));
    }  // prefill arena 随作用域析构归还；KV 在独立持久 buffer 不失效
    std::fprintf(stderr, "[prefill] compute = %.1f ms，lm/residual hidden 已就绪（KV 灌至 %d）\n", prefill_ms_,
                 prefill_len_);
}

// =============================================================================
// §6 首帧条件切片（prompt_feat 尾部，host 现算）
// =============================================================================

void TtsEngine::slice_first_frame_cond() {
    // ct 布局：patch j → ggml ne=[C,P]，flat[c + p*C] = pf_rm[(j*P + p)*in_dim + c]
    auto patch_ct = [&](int j) {
        std::vector<float> v(static_cast<size_t>(channel_size_) * patch_size_);
        for (int c = 0; c < channel_size_; ++c)
            for (int p = 0; p < patch_size_; ++p)
                v[static_cast<size_t>(c) + static_cast<size_t>(p) * channel_size_] =
                    pf_rm_[(static_cast<size_t>(j) * patch_size_ + p) * in_dim_ + c];
        return v;
    };
    prefix_cond_ = patch_ct(prompt_feat_len_ - 1);                                // DiT 首帧 cond
    patches_ = {patch_ct(prompt_feat_len_ - 2), patch_ct(prompt_feat_len_ - 1)};  // 流式前垫
    if (comparison_mode_) {
        // 免费自检：prefix_cond 应与录制 frame_0000 cond 逐位一致（同源于
        // prompt_feat 尾 patch），任一布局/切片错误在此直接暴露
        const std::string cond0_path = (std::filesystem::path(options_.captures_dir) / "frame_0000.npz").string();
        const vio::NpyArray cond0 =
            std::filesystem::exists(cond0_path) ? vio::read_npz_array(cond0_path, "cond") : vio::NpyArray{};
        if (!cond0.empty()) {
            const std::vector<float> cond_ref = vio::npy_to_2d_ct(cond0, channel_size_, patch_size_);
            float dmax = 0.0f;
            for (size_t i = 0; i < cond_ref.size(); ++i)
                dmax = std::max(dmax, std::fabs(cond_ref[i] - prefix_cond_[i]));
            if (dmax > 1e-6f)
                die("prefix_cond 与 frame_0000 cond 不一致（max|Δ|=" + std::to_string(dmax) + "，切片/布局 bug）");
            std::fprintf(stderr, "[slice] prefix_cond == frame_0000 cond（max|Δ|=0）\n");
        }
    }
}

// =============================================================================
// §8 VAE 解码图（一次构建，全程序复用）
//
//   默认：增量流式单图 decode_stream（conv 状态缓存）
//   --vae-window：旧滚动 3-patch 窗单图 decode（A/B 基线）
// =============================================================================

void TtsEngine::build_vae_decoder() {
    auto& decoder = vae_backend();
    using namespace voxcpm;
    vae_incremental_ = !options_.vae_window;
    // 上下文默认只计一张图，增量模式还要容纳预热图。
    constexpr int nodes = 4096;
    const size_t extra = vae_incremental_ ? ggml_graph_overhead_custom(nodes, false) : 0;
    vae_ctx_ = std::make_unique<VoxCPMContext>(ContextType::Graph, vae_incremental_ ? 8192 : 4096, nodes, extra);
    // 增量模式：z 含 kVAELatentHistory=6 帧历史前缀 + patch_size·N 帧新区；
    // 窗口模式（--vae-window）：旧滚动 3-patch 窗（A/B 基线）
    const int64_t t_new = vae_incremental_ ? vae_steady_frames() : vae_window_frames();
    const int64_t z_frames = vae_incremental_ ? kVAELatentHistory + t_new : vae_window_frames();
    vae_latent_ = vae_ctx_->new_tensor_2d(GGML_TYPE_F32, z_frames, channel_size_);
    ggml_set_input(vae_latent_);
    vae_audio_ =
        vae_incremental_ ? vae_.decode_stream(*vae_ctx_, vae_latent_, t_new) : vae_.decode(*vae_ctx_, vae_latent_);
    if (!vae_audio_) die("VAE decode 图构建失败");
    vae_graph_ = vae_ctx_->new_graph();
    vae_ctx_->build_forward(vae_graph_, vae_audio_);
    if (vae_incremental_)
        for (ggml_tensor* so : vae_.stream_state_out()) vae_ctx_->build_forward(vae_graph_, so);
    if (vae_incremental_) {
        vae_.resize_stream_bank(vae_bank_);  // host 影子全零 = 流首语义
        size_t state_floats = 0;
        for (const auto& s : vae_bank_.sites) state_floats += s.size();
        std::fprintf(stderr, "[vae] 增量流式模式：N=%d（T=%lld latent 帧/调用，状态 %zu 站点 %.0f KB host 影子）\n",
                     options_.vae_decode_every, (long long)t_new, vae_bank_.sites.size(), state_floats * 4.0 / 1024.0);
        // 预热专用小图：T_new=2·patch_size 恰好装下 2 个 prompt patch。
        // 稳态图 N=1 装不下两个 patch，N=2 同形，N>2 需补零。
        // 显式零帧经过带 bias 的逐点卷积会污染状态，因此统一用无填充的预热图。
        const int64_t t_warm = 2 * patch_size_;
        vae_latent_warmup_ = vae_ctx_->new_tensor_2d(GGML_TYPE_F32, kVAELatentHistory + t_warm, channel_size_);
        ggml_set_input(vae_latent_warmup_);
        vae_audio_warmup_ =
            vae_.decode_stream(*vae_ctx_, vae_latent_warmup_, t_warm, &vae_warmup_wiring_, &vae_sr_cond_warmup_);
        if (!vae_audio_warmup_) die("VAE 预热图构建失败");
        vae_graph_warmup_ = vae_ctx_->new_graph();
        vae_ctx_->build_forward(vae_graph_warmup_, vae_audio_warmup_);
        for (ggml_tensor* so : vae_warmup_wiring_.state_out) vae_ctx_->build_forward(vae_graph_warmup_, so);
        // 关键纪律：两张图共享 backend gallocr——必须先 reserve 完所有图
        // （取 max、buffer 一次到位）再逐个 alloc；reserve 触发扩容时 buffer
        // realloc 搬家，已 alloc 图的全部张量 data 悬垂（N=1：稳态 T=patch_size <
        // 预热 T=2·patch_size 曾因此 SIGSEGV）。两图张量区域可互相覆写，靠既有
        // "compute 前最后一刻 set input / compute 后即刻 get" 纪律保证正确。
        decoder.reserve_compute_memory(vae_graph_, "tts-bin.vae.decode");
        decoder.reserve_compute_memory(vae_graph_warmup_, "tts-bin.vae.warmup");
        decoder.alloc_graph(vae_graph_, "tts-bin.vae.decode");
        decoder.alloc_graph(vae_graph_warmup_, "tts-bin.vae.warmup");
    } else {
        decoder.reserve_compute_memory(vae_graph_, "tts-bin.vae.decode");
        decoder.alloc_graph(vae_graph_, "tts-bin.vae.decode");
    }
}

void TtsEngine::decode_window(const float* z_ct, std::vector<float>& chunk) {
    auto& decoder = vae_backend();
    decoder.tensor_set(vae_latent_, z_ct, 0, static_cast<size_t>(vae_window_frames()) * channel_size_ * sizeof(float));
    vae_.prepare_decode_inputs(decoder);
    if (profile_ops_) profiler_.begin_call("vae_window");
    if (decoder.compute(vae_graph_) != GGML_STATUS_SUCCESS) die("VAE decode failed");
    chunk.resize(static_cast<size_t>(ggml_nelements(vae_audio_)));
    decoder.tensor_get(vae_audio_, chunk.data(), 0, chunk.size() * sizeof(float));
}

// =============================================================================
// 增量流式 VAE（conv 状态缓存）
//
// 每次调用解 patch_size·N 个新 latent 帧（N=vae_decode_every），z 布局 [6 历史 + P·N 新区]
// （L2 [C,T] 列主序）。补零规则（因果性保证两侧补零均精确）：
//   正常：真实帧贴新区尾部 → state_out 尾段恰终止于真实末帧；
//   flush：真实帧贴新区头部 + 尾部补零 → 补零列不扰动前面输出，取头部采样精确。
// 预热固定消费两个提示 patch，见 build_vae_decoder。
// 禁止把已解码帧当新帧重喂：状态边界会错位（state 已终止于 f_{k−1}）。
// =============================================================================

// z 布局 [6 历史前缀 + P·N 新区]（L2 [C,T] 列主序，预置全零）。
// 新帧恒取 patches_ 尾部 n_real 个 patch，其前的 kVAELatentHistory 帧填历史
// 前缀（model.0 dw 无图内状态，历史全靠 z 前缀提供 taps [u−6, u]）。
// 流首前置零 / flush 尾部补零均由预置全零覆盖。
void TtsEngine::compose_vae_z(int n_real_patches, bool pad_zeros_after, std::vector<float>& z) const {
    const int t_new = vae_steady_frames();
    const int t_tot = kVAELatentHistory + t_new;
    z.assign(static_cast<size_t>(channel_size_) * t_tot, 0.0f);
    // patches_ = [p₋₂, p₋₁, f₀, f₁, …]（ct 布局 [C,P] per patch）
    const int total_frames = static_cast<int>(patches_.size()) * patch_size_;
    const int new_frames = patch_size_ * n_real_patches;
    const int new_vf_begin = total_frames - new_frames;
    for (int tau = 0; tau < new_frames; ++tau) {
        // 新区列：flush 时贴头（col = 6+tau），否则贴尾（col = Ttot−P·n+tau）
        const int col = pad_zeros_after ? kVAELatentHistory + tau : t_tot - new_frames + tau;
        const int vf = new_vf_begin + tau;
        if (vf < 0 || vf >= total_frames) continue;  // 流首前置零 / 越界（保持零）
        const std::vector<float>& src = patches_[static_cast<size_t>(vf / patch_size_)];
        for (int c = 0; c < channel_size_; ++c)
            z[static_cast<size_t>(c) * t_tot + col] =
                src[static_cast<size_t>(c) + static_cast<size_t>(vf % patch_size_) * channel_size_];
    }
    // 历史前缀（列 0..5）= 新帧前 6 帧；flush（pad_after=true）时历史同样需填
    // （新帧在新区头部，其 taps 仍覆盖前 6 帧），只有流首才留零。
    for (int h = 0; h < kVAELatentHistory; ++h) {
        const int vf = new_vf_begin - kVAELatentHistory + h;
        if (vf < 0 || vf >= total_frames) continue;  // 流首前置零（保持零）
        const std::vector<float>& src = patches_[static_cast<size_t>(vf / patch_size_)];
        for (int c = 0; c < channel_size_; ++c)
            z[static_cast<size_t>(c) * t_tot + h] =
                src[static_cast<size_t>(c) + static_cast<size_t>(vf % patch_size_) * channel_size_];
    }
    static const bool dbg = [] {
        const char* e = std::getenv("VOXCPM_STREAM_DEBUG");
        return e && e[0] == '1';
    }();
    if (dbg) {
        std::fprintf(stderr, "[compose_z] n_real=%d pad_after=%d t_tot=%d total=%d nz_cols:", n_real_patches,
                     (int)pad_zeros_after, t_tot, total_frames);
        for (int col = 0; col < t_tot; ++col) {
            double s = 0;
            for (int c = 0; c < channel_size_; ++c) s += std::fabs(z[static_cast<size_t>(c) * t_tot + col]);
            if (s > 1e-9) std::fprintf(stderr, " %d", col);
        }
        std::fprintf(stderr, "\n");
    }
}

void TtsEngine::decode_incremental(int n_real_patches, bool pad_zeros_after, std::vector<float>& audio_new) {
    const auto t0 = Clock::now();
    std::vector<float> z;
    compose_vae_z(n_real_patches, pad_zeros_after, z);
    decode_vae_input(z, n_real_patches, audio_new);
    vae_ms_.push_back(ms_since(t0));
    vae_audio_ms_.push_back(1000.0 * n_real_patches * patch_len_ / sample_rate_);
}

void TtsEngine::decode_vae_input(const std::vector<float>& z, int n_real_patches, std::vector<float>& audio_new) {
    ScopedCpuAffinity affinity(options_.parallel_vae ? 0 : options_.vae_cpu_mask);
    auto& decoder = vae_backend();
    decoder.tensor_set(vae_latent_, z.data(), 0, z.size() * sizeof(float));
    vae_.prepare_decode_inputs(decoder);
    vae_.prepare_stream_inputs(decoder, vae_bank_);
    if (profile_ops_) profiler_.begin_call("vae_steady");
    if (decoder.compute(vae_graph_) != GGML_STATUS_SUCCESS) throw std::runtime_error("VAE decode failed");
    std::vector<float> chunk(static_cast<size_t>(ggml_nelements(vae_audio_)));
    decoder.tensor_get(vae_audio_, chunk.data(), 0, chunk.size() * sizeof(float));
    // 纪律：state_out 活在共享 gallocr arena，必须在任何其他图 compute 前回采
    // （与 tts_engine.cpp ⑦ 的"最后一刻写入"纪律同一原因）
    vae_.collect_stream_state(decoder, vae_bank_);
    const size_t keep = static_cast<size_t>(n_real_patches) * static_cast<size_t>(patch_len_);
    if (keep > chunk.size()) throw std::runtime_error("VAE 输出短于 n_real·patch_len（配置不匹配）");
    audio_new.assign(chunk.begin(), chunk.begin() + static_cast<std::ptrdiff_t>(keep));
}

void TtsEngine::vae_warmup() {
    ScopedCpuAffinity affinity(options_.vae_warmup_ar_team ? options_.ar_cpu_mask : options_.vae_cpu_mask);
    auto& decoder = vae_backend();
    // z = [6 零历史 | p₋₂ | p₋₁]，新区恰好包含两个提示 patch。
    const auto t0 = Clock::now();
    const int t_new = 2 * patch_size_;
    const int t_tot = kVAELatentHistory + t_new;
    std::vector<float> z(static_cast<size_t>(channel_size_) * t_tot, 0.0f);
    for (int vf = 0; vf < t_new; ++vf) {  // patches_[0]=p₋₂, patches_[1]=p₋₁
        const std::vector<float>& src = patches_[static_cast<size_t>(vf / patch_size_)];
        for (int c = 0; c < channel_size_; ++c)
            z[static_cast<size_t>(c) * t_tot + kVAELatentHistory + vf] =
                src[static_cast<size_t>(c) + static_cast<size_t>(vf % patch_size_) * channel_size_];
    }
    decoder.tensor_set(vae_latent_warmup_, z.data(), 0, z.size() * sizeof(float));
    if (vae_sr_cond_warmup_ != nullptr) {
        const int32_t bucket = vae_.last_decode_sr_bucket();  // 稳态图构建时已求值（同 config）
        decoder.tensor_set(vae_sr_cond_warmup_, &bucket, 0, sizeof(bucket));
    }
    vae_.prepare_stream_inputs(decoder, vae_bank_, &vae_warmup_wiring_);  // 全零 bank
    if (profile_ops_) profiler_.begin_call("vae_warmup");
    const int steady_threads = decoder.n_threads();
    if (options_.vae_warmup_ar_team) {
        // worker 尚未创建；生成团队此时空闲，仅在这一张预热图临时复用。
        const int threads = options_.ar_threads > 0 ? options_.ar_threads : options_.threads;
        decoder.set_n_threads(threads);
        ggml_backend_cpu_set_threadpool(decoder.raw_backend(), ar_threadpool_.get());
        std::fprintf(stderr, "[warmup-team] begin threads=%d cpu_mask=0x%llx\n", threads,
                     static_cast<unsigned long long>(options_.ar_cpu_mask));
    }
    const auto status = decoder.compute(vae_graph_warmup_);
    if (options_.vae_warmup_ar_team) {
        ggml_backend_cpu_set_threadpool(decoder.raw_backend(), nullptr);
        decoder.set_n_threads(steady_threads);
        std::fprintf(stderr, "[warmup-team] restored threads=%d pool=none\n", steady_threads);
    }
    if (status != GGML_STATUS_SUCCESS) throw std::runtime_error("VAE warmup failed");
    // 音频丢弃（不读输出张量）；状态必须先于任何其他图 compute 回采（共享 arena 纪律）
    vae_.collect_stream_state(decoder, vae_bank_, &vae_warmup_wiring_);
    warmup_ms_ += ms_since(t0);  // 预热单列，不计入有效生成与 VAE per-call
    ++vae_warmup_calls_;
}

void TtsEngine::vae_flush() {
    if (vae_pending_ <= 0) return;
    submit_vae_block(vae_pending_, /*tail=*/true);
    vae_pending_ = 0;
}

// =============================================================================
// §7 max 帧（tts.py:164 逐字对齐）+ §8.5 AR 每帧静态图（一次构建，循环内仅换输入）
//
// ①mu / ③DiT / ⑤FeatEncoder / ⑦base / ⑦res 五张图形状与输入拓扑完全
// 静态（每帧只有输入 buffer 内容变化），逐帧重建白白支付 graph build +
// reserve + alloc，并把构建噪声混进 dit_ms/feat_ms/lm_ms 计时。
// ⑦ base/res 单步图曾因 position 是构图期常量（KV 槽位偏移 + attention
// 前缀长度烘焙）必须逐帧重建；KV 写入改 set_rows（槽位索引 = 运行期 pos
// 张量）、attention 前缀改静态 n_kv_max + mask 输入后解耦，加入此列。
// =============================================================================

// =============================================================================
// §7 max 帧（tts.py:164 逐字对齐）+ KV 容量自动收缩 + base/res 派生张量
//
// 原式第二项「base_lm 容量 - prefill」是容量约束项；本函数先把 KV 容量自动
// 收缩到「prefill + 帧数上界」（min 交换后 effective_max 结果与固定 4096 容量
// 完全一致，逐位等价），再回算 effective_max。收缩必须在 base/res 的派生张量
// 分配（KV cache 按 max_length 定长）之前完成，故此函数编排于 run_prefill
// 之前——prefill 的 forward_seq 也要写 KV cache。
// =============================================================================

void TtsEngine::compute_effective_max() {
    using namespace voxcpm;

    const int frames_ub =
        std::min(static_cast<int>(static_cast<float>(target_text_length_) * 6.0f + 10.0f), options_.max_len);
    int frames_ub_capped = frames_ub;
    if (options_.max_frames > 0) frames_ub_capped = std::min(frames_ub_capped, options_.max_frames);
    base_lm_.set_kv_capacity(prefill_len_ + frames_ub_capped);
    res_lm_.set_kv_capacity(prefill_len_ + frames_ub_capped);
    effective_max_ = std::min(frames_ub_capped, base_lm_.config().max_length - prefill_len_);
    std::fprintf(stderr, "[ar] target_text_length=%d → effective_max=%d（min_len=%d）%s\n", target_text_length_,
                 effective_max_, options_.min_len, comparison_mode_ ? "--x0-dir 对拍模式" : "live 噪声");

    if (!base_lm_.ensure_derived_weights(*backend_)) die("BaseLM KV cache 构建失败");
    if (!res_lm_.ensure_derived_weights(*backend_)) die("ResidualLM KV cache 构建失败");

    // QC 影子权重（VOXCPM_PREFILL_QC* / VOXCPM_LM_QC*，off 时 no-op）：
    // 影子模型按层浅拷主模型（含 layers.rope_short/long 派生张量指针），必须
    // 晚于上面的 ensure_derived_weights（rope 因子回填后拷贝才完整）——原
    // load_models 时序在派生张量构建之前拷影子，容量收缩挪派生时机后即显形
    // （RoPE 空因子 → attention 数值错、stop 失灵）。
    if (!base_lm_.ensure_seq_weights(*backend_)) die("BaseLM QC 影子权重派生失败");
    if (!res_lm_.ensure_seq_weights(*backend_)) die("ResidualLM QC 影子权重派生失败");
    if (!feat_encoder_.ensure_seq_weights(*backend_)) die("FeatEncoder QC 影子权重派生失败");
    if (!base_lm_.ensure_step_weights(*backend_)) die("BaseLM decode QC 影子权重派生失败");
    if (!res_lm_.ensure_step_weights(*backend_)) die("ResidualLM decode QC 影子权重派生失败");
}

void TtsEngine::build_ar_graphs() {
    using namespace voxcpm;

    // ---- §7 effective_max：已在 compute_effective_max（run_prefill 前调用）
    //      完成并完成 KV 容量收缩 / base-res 派生张量分配 ----

    // ---- mu（frame 0 种子图；稳态 mu 已并入 res 图，见 res 构建处注释）----
    mu_ctx_ = std::make_unique<VoxCPMContext>(ContextType::Graph, 256, 2048);
    mu_in_f_ = mu_ctx_->new_tensor_2d(GGML_TYPE_F32, hidden_size_, 1);
    mu_in_r_ = mu_ctx_->new_tensor_2d(GGML_TYPE_F32, hidden_size_, 1);
    ggml_set_input(mu_in_f_);
    ggml_set_input(mu_in_r_);
    mu_out_ = res_lm_.forward_mu(*mu_ctx_, mu_in_f_, mu_in_r_);
    ggml_set_output(mu_out_);
    mu_graph_ = mu_ctx_->new_graph();
    mu_ctx_->build_forward(mu_graph_, mu_out_);
    backend_->reserve_compute_memory(mu_graph_, "tts-bin.mu");
    backend_->alloc_graph(mu_graph_, "tts-bin.mu");

    // ---- dit ----
    dit_ctx_ = std::make_unique<VoxCPMContext>(ContextType::Graph, 4096, 65536);
    dit_z_ = dit_ctx_->new_tensor_3d(GGML_TYPE_F32, channel_size_, patch_size_, 1);
    dit_mu_ = dit_ctx_->new_tensor_2d(GGML_TYPE_F32, hidden_size_, 1);
    dit_cond_ = dit_ctx_->new_tensor_3d(GGML_TYPE_F32, channel_size_, patch_size_, 1);
    ggml_set_input(dit_z_);
    ggml_set_input(dit_mu_);
    ggml_set_input(dit_cond_);
    dit_latent_ = cfm_->forward(*dit_ctx_, dit_z_, dit_mu_, dit_cond_);
    ggml_set_output(dit_latent_);
    dit_graph_ = dit_ctx_->new_graph();
    dit_ctx_->build_forward(dit_graph_, dit_latent_);
    backend_->reserve_compute_memory(dit_graph_, "tts-bin.dit");
    backend_->alloc_graph(dit_graph_, "tts-bin.dit");

    // ---- feat ----
    feat_ctx_ = std::make_unique<VoxCPMContext>(ContextType::Graph, 2048, 8192);
    featenc_in_ = feat_ctx_->new_tensor_2d(GGML_TYPE_F32, channel_size_, patch_size_);
    ggml_set_input(featenc_in_);
    const FeatEncoderOutputs fout = feat_encoder_.forward_step(*feat_ctx_, featenc_in_);
    feat_curr_embed_ = fout.curr_embed;
    ggml_set_output(feat_curr_embed_);
    feat_graph_ = feat_ctx_->new_graph();
    feat_ctx_->build_forward(feat_graph_, feat_curr_embed_);
    backend_->reserve_compute_memory(feat_graph_, "tts-bin.feat");
    backend_->alloc_graph(feat_graph_, "tts-bin.feat");

    // ⑦ base/res 单步静态图：n_kv_max = prefill + AR 帧数上限（§7 已知），
    // mask 语义：槽位 i ≤ 当前绝对位置 → 0，否则 -inf（cache 已 kv_clear 清零，
    // 掩码槽位 0×V 累加安全）。mask/pos 为模型自有持久张量（derived buffer），
    // 不可用图 ctx 输入替代——共享 gallocr 会把 data==NULL 的图 ctx 输入按
    // arena 分配，其他图的 compute 会覆写其内容（曾致 res_mask 被 base 中间
    // 量覆盖 → flash 读到垃圾 mask → NaN）。与上面三张图同款循环外 reserve+alloc。
    n_kv_max_ = prefill_len_ + effective_max_;

    base_ctx_ = std::make_unique<VoxCPMContext>(ContextType::Graph, 4096, 16384);
    base_in_ = base_ctx_->new_tensor_2d(GGML_TYPE_F32, hidden_size_, 1);
    ggml_set_input(base_in_);
    const BaseLMOutputs base_out = base_lm_.forward_step(*base_ctx_, base_in_, n_kv_max_);
    base_fsq_hidden_ = base_out.fsq_hidden;
    base_stop_logits_ = base_out.stop_logits;
    ggml_set_output(base_fsq_hidden_);
    ggml_set_output(base_stop_logits_);
    base_graph_ = base_ctx_->new_graph();
    base_ctx_->build_forward(base_graph_, base_fsq_hidden_);
    base_ctx_->build_forward(base_graph_, base_stop_logits_);
    for (ggml_tensor* sink : base_out.sinks) base_ctx_->build_forward(base_graph_, sink);
    backend_->reserve_compute_memory(base_graph_, "tts-bin.lm.base");
    backend_->alloc_graph(base_graph_, "tts-bin.lm.base");

    res_ctx_ = std::make_unique<VoxCPMContext>(ContextType::Graph, 4096, 16384);
    res_in_f_ = res_ctx_->new_tensor_2d(GGML_TYPE_F32, hidden_size_, 1);
    res_in_e_ = res_ctx_->new_tensor_2d(GGML_TYPE_F32, hidden_size_, 1);
    ggml_set_input(res_in_f_);
    ggml_set_input(res_in_e_);
    const ResidualLMOutputs res_out = res_lm_.forward_step(*res_ctx_, res_in_f_, res_in_e_, n_kv_max_);
    res_hidden_ = res_out.residual_hidden;
    ggml_set_output(res_hidden_);
    res_graph_ = res_ctx_->new_graph();
    res_ctx_->build_forward(res_graph_, res_hidden_);
    for (ggml_tensor* sink : res_out.sinks) res_ctx_->build_forward(res_graph_, sink);
    // ---- mu 并入 res 图：res_in_f_ 即 base 的 fsq hidden 输入（⑦ 已按纪律
    // 紧邻 compute 写入），res_hidden_ 即本图输出节点；mu 随 res 单次 compute
    // 产出，省每帧 1 次 dispatch + 2 次 tensor_set + 1 次 tensor_get。数据流
    // 不变：frame i 的 ⑦ 产出 frame i+1 DiT 所需 mu（原为 frame i+1 开头现算，
    // 同输入同内核，bit 级一致）。
    mu_out_fused_ = res_lm_.forward_mu(*res_ctx_, res_in_f_, res_hidden_);
    ggml_set_output(mu_out_fused_);
    res_ctx_->build_forward(res_graph_, mu_out_fused_);
    backend_->reserve_compute_memory(res_graph_, "tts-bin.lm.res");
    backend_->alloc_graph(res_graph_, "tts-bin.lm.res");

    // mask 种子（host 影子，全长 L；≥n_kv_max 段不进图，置 -inf 卫生）：
    // prefill 已灌 [0, prefill_len)；f16 经 ggml_fp32_to_fp16 保证位型与
    // flash kernel 读到的值一致
    lm_max_len_ = base_lm_.config().max_length;
    kv_mask_.resize(static_cast<size_t>(lm_max_len_));
    for (int i = 0; i < lm_max_len_; ++i)
        kv_mask_[static_cast<size_t>(i)] = ggml_fp32_to_fp16(i < prefill_len_ ? 0.0f : -INFINITY);
    backend_->tensor_set(base_lm_.attn_mask_tensor(), kv_mask_.data(), 0,
                         static_cast<size_t>(lm_max_len_) * sizeof(ggml_fp16_t));
    backend_->tensor_set(res_lm_.attn_mask_tensor(), kv_mask_.data(), 0,
                         static_cast<size_t>(lm_max_len_) * sizeof(ggml_fp16_t));
}

// =============================================================================
// §9 AR 闭环（tts.py:194-248）
// =============================================================================

void TtsEngine::run_ar_loop() {
    NormalRng rng(static_cast<uint64_t>(options_.seed));
    int last_stop_flag = 0;
    bool x0_fallback_logged = false;

    // 串行路径的 3 核约束：decode 主线程随 AR 池绑核——ggml 计算主线程参与执行，
    // 不绑则可漂出池 mask 占用第 4 核。绑后不恢复（进程即将收尾）。
    if (!options_.parallel_vae && options_.ar_cpu_mask) {
        ScopedCpuAffinity bind(options_.ar_cpu_mask, false);
        std::fprintf(stderr, "[affinity] serial decode main cpu_mask=0x%llx\n",
                     static_cast<unsigned long long>(options_.ar_cpu_mask));
    }

    const auto t_ar = Clock::now();
    // frame 0 的 mu 种子（稳态 mu 已并入 res 图，循环内不再现算；须在 §8.5
    // 图构建之后——mu graph 于 build_ar_graphs 创建）
    mu_next_.assign(static_cast<size_t>(hidden_size_), 0.0f);
    backend_->tensor_set(mu_in_f_, lm_hidden_.data(), 0, static_cast<size_t>(hidden_size_) * sizeof(float));
    backend_->tensor_set(mu_in_r_, residual_hidden_.data(), 0, static_cast<size_t>(hidden_size_) * sizeof(float));
    if (profile_ops_) profiler_.begin_call("mu_seed");
    if (backend_->compute(mu_graph_) != GGML_STATUS_SUCCESS) die("mu seed compute failed");
    backend_->tensor_get(mu_out_, mu_next_.data(), 0, static_cast<size_t>(hidden_size_) * sizeof(float));
    // 增量模式：prompt 尾 2 patch 预热卷积状态（音频丢弃，计时单列）
    if (vae_incremental_) vae_warmup();
    if (options_.parallel_vae)
        vae_pipeline_ = std::make_unique<VaePipeline>(
            options_.vae_queue_capacity,
            [this](VaeTask task) {
                bind_vae_cpu();
                consume_vae_task(std::move(task));
            },
            [this] {
                bind_vae_cpu();
                finish_audio();
            });
    for (int i = 0; i < effective_max_; ++i) {
        if (vae_pipeline_) vae_pipeline_->check();
        FrameEvent* event = nullptr;
        if (!trace_path_.empty()) {
            frame_events_.emplace_back();
            event = &frame_events_.back();
            event->frame = i;
            event->mu_begin = ms_since(t_pipeline_);
        }
        // ---- ① mu 拼接（④ 的两个 proj，作用在上一帧 fsq 后 hidden 上） ----
        // 已并入 res 图（§8.5）：mu_next_ 在上一帧 ⑦ 随 res compute 产出，
        // frame 0 由 run_ar_loop 开头的种子计算填充。此处拷贝消费（⑧ 对拍
        // 须用本帧 DiT 实际消费的 mu，不能被 ⑦ 的覆写污染——it13b 教训）
        std::vector<float> mu_host = mu_next_;
        if (event) event->mu_end = ms_since(t_pipeline_);

        // ---- ② x0：录制（对拍）或现采（live；不预乘 temperature） ----
        std::vector<float> x0(static_cast<size_t>(channel_size_) * patch_size_);
        std::vector<float> mu_ref, lat_ref;
        if (comparison_mode_) {
            char fname[64];
            std::snprintf(fname, sizeof(fname), "frame_%04d.npz", i);
            const std::string fpath = (std::filesystem::path(options_.captures_dir) / fname).string();
            // read_npz_array 对缺失文件是 die（缺失成员才返回空），超出录制帧数
            // 需先探存在性再回退现采（tts.py「超出后回退现采」同语义）
            const vio::NpyArray fr =
                std::filesystem::exists(fpath) ? vio::read_npz_array(fpath, "x0") : vio::NpyArray{};
            if (!fr.empty()) {
                x0 = vio::npy_to_2d_ct(fr, channel_size_, patch_size_);
                mu_ref = vio::npy_to_1d(vio::read_npz_array(fpath, "mu"), hidden_size_);
                lat_ref = vio::npy_to_2d_ct(vio::read_npz_array(fpath, "latent_ref"), channel_size_, patch_size_);
            } else {
                if (!x0_fallback_logged) {
                    std::fprintf(stderr, "  [ar] 录制噪声 @frame %d 缺失，其后回退现采\n", i);
                    x0_fallback_logged = true;
                }
                for (float& v : x0) v = rng.next();
            }
        } else {
            for (float& v : x0) v = rng.next();
        }

        // ---- ③ DiT 单帧采样（10 步 ODE 单图，CFG=2.0 batch=2） ----
        // 图在 §8.5 一次构建，dit_ms 计时为纯模型侧（无构建噪声）
        std::vector<float> latent_host(static_cast<size_t>(channel_size_) * patch_size_);
        {
            const auto t0 = Clock::now();
            if (event) event->dit_begin = ms_since(t_pipeline_);
            backend_->tensor_set(dit_z_, x0.data(), 0, x0.size() * sizeof(float));
            backend_->tensor_set(dit_mu_, mu_host.data(), 0, mu_host.size() * sizeof(float));
            backend_->tensor_set(dit_cond_, prefix_cond_.data(), 0, prefix_cond_.size() * sizeof(float));
            if (profile_ops_) profiler_.begin_call("dit");
#if defined(VOXCPM_DIT_THREAD_TRACE)
            if (voxcpm::dit_thread_trace_enabled()) voxcpm::dit_thread_trace_begin_call(0, i);
            if (backend_->compute(dit_graph_) != GGML_STATUS_SUCCESS) throw std::runtime_error("dit compute failed");
            voxcpm::dit_thread_trace_end_call();
#else
            if (backend_->compute(dit_graph_) != GGML_STATUS_SUCCESS) throw std::runtime_error("dit compute failed");
#endif
            backend_->tensor_get(dit_latent_, latent_host.data(), 0, latent_host.size() * sizeof(float));
            dit_ms_.push_back(ms_since(t0));
            if (profile_ops_) profiler_.end_call();
            if (event) {
                event->dit_end = ms_since(t_pipeline_);
                uint64_t hash = 14695981039346656037ULL;
                const auto* bytes = reinterpret_cast<const unsigned char*>(latent_host.data());
                for (size_t b = 0; b < latent_host.size() * sizeof(float); ++b)
                    hash = (hash ^ bytes[b]) * 1099511628211ULL;
                event->latent_hash = hash;
            }
        }

        // ---- ④ 流式 VAE：增量模式每 N 帧一次调用（conv 状态缓存）；
        //      窗口模式（--vae-window）：滚动 3-patch 窗取尾 patch_len_ ----
        patches_.push_back(latent_host);  // ggml [C,P] ≡ torch latent.transpose(1,2)
        if (vae_incremental_) {
            ++vae_pending_;
            if (vae_pending_ == options_.vae_decode_every) {
                // 末帧（上限帧或 stop 已预告）触发的解码块标 tail：AR 循环即将
                // 退出，借 AR 线程池 3 线程解码，省单线程 VAE 的 ~90ms 尾等待
                const bool last_frame = (i + 1 == effective_max_) || (i > options_.min_len && last_stop_flag == 1);
                submit_vae_block(vae_pending_, /*tail=*/last_frame);
                vae_pending_ = 0;
            }
        } else {
            const auto t0 = Clock::now();
            const int window_frames = vae_window_frames();
            std::vector<float> z_win(static_cast<size_t>(channel_size_) * window_frames);
            const std::vector<float>& w0 = patches_[patches_.size() - 3];
            const std::vector<float>& w1 = patches_[patches_.size() - 2];
            const std::vector<float>& w2 = patches_[patches_.size() - 1];
            for (int c = 0; c < channel_size_; ++c)
                for (int tau = 0; tau < window_frames; ++tau) {
                    const std::vector<float>& src = tau / patch_size_ == 0 ? w0 : (tau / patch_size_ == 1 ? w1 : w2);
                    z_win[static_cast<size_t>(c) * window_frames + tau] =
                        src[static_cast<size_t>(c) + static_cast<size_t>(tau % patch_size_) * channel_size_];
                }
            std::vector<float> chunk;
            decode_window(z_win.data(), chunk);
            const size_t tail = std::min(chunk.size(), static_cast<size_t>(patch_len_));
            vae_ms_.push_back(ms_since(t0));
            vae_audio_ms_.push_back(1000.0 * tail / sample_rate_);
            append_audio(chunk.data() + chunk.size() - tail, tail);
        }

        // ---- ⑤ stop 判定：上一帧 ③ 的 stop 头结果（stop 帧仍被解码） ----
        if (i > options_.min_len && last_stop_flag == 1) {
            stop_index_ = i;
            stopped_ = true;
            std::fprintf(stderr, "  [ar] frame %d: stop 触发（stop_flag=1, i > min_len=%d）\n", i, options_.min_len);
            break;
        }

        // ---- ⑥ ⑤ FeatEncoder：curr_embed（pred_feat 直传零拷贝） ----
        // 图在 §8.5 一次构建，feat_ms 计时为纯模型侧（无构建噪声）
        std::vector<float> curr_embed(static_cast<size_t>(hidden_size_));
        {
            const auto t0 = Clock::now();
            if (event) event->feat_begin = ms_since(t_pipeline_);
            backend_->tensor_set(featenc_in_, latent_host.data(), 0, latent_host.size() * sizeof(float));
            if (profile_ops_) profiler_.begin_call("feat_encoder");
            if (backend_->compute(feat_graph_) != GGML_STATUS_SUCCESS) throw std::runtime_error("feat compute failed");
            backend_->tensor_get(feat_curr_embed_, curr_embed.data(), 0,
                                 static_cast<size_t>(hidden_size_) * sizeof(float));
            feat_ms_.push_back(ms_since(t0));
            if (event) event->feat_end = ms_since(t_pipeline_);
        }

        // ---- ⑦ ③④ 单步（KV 续写；position = T_prefill + i，§8.5 静态图仅换输入） ----
        // 纪律：图 ctx 输入张量（base_in/res_in_f/res_in_e）活在共享 gallocr
        // arena，必须在各自 compute 前最后一刻写入，中间不得插入其他图的
        // compute（mask/pos 是模型派生缓冲持久张量，无此约束）。
        const int pos = prefill_len_ + i;
        {
            const auto t0 = Clock::now();
            if (event) event->base_begin = ms_since(t_pipeline_);
            std::vector<float> fsq_host(static_cast<size_t>(hidden_size_)), stop_host(2);
            const int32_t pos_i32 = pos;
            kv_mask_[static_cast<size_t>(pos)] = ggml_fp32_to_fp16(0.0f);  // 本步槽位对 flash 可见
            backend_->tensor_set(base_lm_.pos_tensor(), &pos_i32, 0, sizeof(pos_i32));
            backend_->tensor_set(base_lm_.attn_mask_tensor(), kv_mask_.data(), 0,
                                 static_cast<size_t>(n_kv_max_) * sizeof(ggml_fp16_t));
            backend_->tensor_set(base_in_, curr_embed.data(), 0, static_cast<size_t>(hidden_size_) * sizeof(float));
            if (profile_ops_) profiler_.begin_call("base_lm");
            if (backend_->compute(base_graph_) != GGML_STATUS_SUCCESS) throw std::runtime_error("base compute failed");
            backend_->tensor_get(base_fsq_hidden_, fsq_host.data(), 0,
                                 static_cast<size_t>(hidden_size_) * sizeof(float));
            backend_->tensor_get(base_stop_logits_, stop_host.data(), 0, 2 * sizeof(float));
            last_stop_flag = stop_host[1] > stop_host[0] ? 1 : 0;  // argmax == 1
            lm_hidden_ = std::move(fsq_host);
            if (event) {
                event->base_end = ms_since(t_pipeline_);
                event->res_begin = event->base_end;
            }
            backend_->tensor_set(res_lm_.pos_tensor(), &pos_i32, 0, sizeof(pos_i32));
            backend_->tensor_set(res_lm_.attn_mask_tensor(), kv_mask_.data(), 0,
                                 static_cast<size_t>(n_kv_max_) * sizeof(ggml_fp16_t));
            backend_->tensor_set(res_in_f_, lm_hidden_.data(), 0, static_cast<size_t>(hidden_size_) * sizeof(float));
            backend_->tensor_set(res_in_e_, curr_embed.data(), 0, static_cast<size_t>(hidden_size_) * sizeof(float));
            if (profile_ops_) profiler_.begin_call("residual_lm");
            if (backend_->compute(res_graph_) != GGML_STATUS_SUCCESS) throw std::runtime_error("res compute failed");
            backend_->tensor_get(res_hidden_, residual_hidden_.data(), 0,
                                 static_cast<size_t>(hidden_size_) * sizeof(float));
            // fused mu：随本次 res compute 一并产出（frame i+1 的 ③ 消费）
            backend_->tensor_get(mu_out_fused_, mu_next_.data(), 0, static_cast<size_t>(hidden_size_) * sizeof(float));
            lm_ms_.push_back(ms_since(t0));
            if (event) event->res_end = ms_since(t_pipeline_);
        }

        // ---- ⑧ 真实链上反馈 + 对拍统计 ----
        prefix_cond_ = latent_host;
        if (comparison_mode_ && !mu_ref.empty()) {
            const float mu_cos = vio::cosine(mu_host, mu_ref);
            const float lat_cos = vio::cosine(latent_host, lat_ref);
            if (i == 0) {
                mu0_cos_ = mu_cos;
                lat0_cos_ = lat_cos;
            }
            // 蒸馏模式下 latent 参考仍是 base 模型录制（若无蒸馏 golden 则仅信息级）；
            // mu 对拍恒有效（LM 栈冻结未变）
            const char* lat_tag = run_cfg_.use_distill ? "（distill·base-ref·仅信息级）" : "";
            if (i % 20 == 0)
                std::fprintf(stderr, "  [ar] frame %4d: mu cos=%.6f，latent cos=%.6f%s\n", i, mu_cos, lat_cos, lat_tag);
        } else if (i % 20 == 0) {
            std::fprintf(stderr, "  [ar] frame %4d（音频 %.2f s）\n", i,
                         options_.parallel_vae ? (i + 1) * static_cast<double>(patch_len_) / sample_rate_
                                               : static_cast<double>(wav_out_.size()) / sample_rate_);
        }
    }
    // 循环出口收尾：stop-break / effective_max 截断统一补零解码剩余 pending 帧
    // （stop 帧落入 pending、flush 时解码——"stop 帧仍被解码"语义保留）
    if (vae_incremental_) vae_flush();
    ar_ms_ =
        options_.parallel_vae ? NAN : std::max(0.0, ms_since(t_ar) - warmup_ms_ - sonic_process_ms_ - sink_write_ms_);
    if (!stopped_) std::fprintf(stderr, "  [ar] 达到 effective_max=%d 未触发 stop（截断）\n", effective_max_);
}

// =============================================================================
// §10 收尾：wav + sanity + 对拍 + RTF
// =============================================================================

void TtsEngine::finalize() {
    const int n_frames = stopped_ ? stop_index_ + 1 : effective_max_;
    double rms = 0.0, peak = 0.0;
    for (float v : wav_out_) {
        rms += static_cast<double>(v) * v;
        peak = std::max(peak, static_cast<double>(std::fabs(v)));
    }
    rms = wav_out_.empty() ? 0.0 : std::sqrt(rms / static_cast<double>(wav_out_.size()));

    if (!options_.raw_out_wav.empty()) vio::write_wav_pcm16(options_.raw_out_wav, wav_out_, sample_rate_);
    vio::write_wav_pcm16(options_.out_wav, stretch_active_ ? processed_wav_ : wav_out_, sample_rate_);
    const double task_ms = ms_since(t_run_);
    std::fprintf(stderr, "[tts] 帧数=%d stop=%d（index=%s）wav=%zu 采样（%.2f s @ %d Hz）RMS=%.4f peak=%.3f\n",
                 n_frames, stopped_ ? 1 : 0, stopped_ ? std::to_string(stop_index_).c_str() : "n/a", wav_out_.size(),
                 static_cast<double>(wav_out_.size()) / sample_rate_, sample_rate_, rms, peak);
    std::fprintf(stderr, "产物: %s\n", options_.out_wav.c_str());
    const double audio_per_frame = 1000.0 * patch_len_ / sample_rate_;
    print_ms_stats("dit per-frame", dit_ms_, audio_per_frame);
    print_ms_stats("lm(③④) per-frame", lm_ms_, audio_per_frame);
    print_ms_stats("feat per-frame", feat_ms_, audio_per_frame);
    if (vae_incremental_) {
        // 使用实际有效输出，末尾不足 N 个 patch 也按真实时长归一化；预热不混入。
        print_ms_stats("vae per-call", vae_ms_,
                       vae_audio_ms_.empty()
                           ? 0.0
                           : std::accumulate(vae_audio_ms_.begin(), vae_audio_ms_.end(), 0.0) / vae_audio_ms_.size());
        std::fprintf(
            stderr, "[vae] 有效调用 %zu 次（N=%d；另预热 %d 次，%.2f ms；摊 %.2f ms/帧）\n", vae_ms_.size(),
            options_.vae_decode_every, vae_warmup_calls_, warmup_ms_,
            vae_ms_.empty() ? 0.0 : std::accumulate(vae_ms_.begin(), vae_ms_.end(), 0.0) / std::max(1, n_frames));
    } else {
        print_ms_stats("vae per-frame", vae_ms_, audio_per_frame);
    }
    if (comparison_mode_)
        std::fprintf(stderr, "[m5] frame0: mu cos=%.6f，latent cos=%.6f%s\n", mu0_cos_, lat0_cos_,
                     run_cfg_.use_distill ? "（latent 对 base-ref 仅信息级）" : "");

    if (!options_.reference_wav.empty()) {
        const vio::WavData ref = vio::read_wav_file(options_.reference_wav);
        const size_t n = std::min(ref.samples.size(), wav_out_.size());
        const vio::DiffStats d =
            vio::compare(std::vector<float>(ref.samples.begin(), ref.samples.begin() + static_cast<std::ptrdiff_t>(n)),
                         std::vector<float>(wav_out_.begin(), wav_out_.begin() + static_cast<std::ptrdiff_t>(n)));
        std::fprintf(stderr, "[ref] vs %s: max|Δ|=%.3e Pearson=%.6f（参考级，live ⑤ 闭环混沌下不设硬阈值）\n",
                     options_.reference_wav.c_str(), d.max_abs, vio::pearson(d));
    }

    // ---- raw 生成与 processed 流水线分列，墙钟时间不累加嵌套阶段 ----
    const double gen_ms = prefill_ms_ + ar_ms_;
    const double audio_s = static_cast<double>(wav_out_.size()) / sample_rate_;
    const double output_s = static_cast<double>(output_samples_) / sample_rate_;
    const auto rtf = [](double milliseconds, double seconds) {
        return seconds > 0.0 ? milliseconds / 1000.0 / seconds : NAN;
    };
    const double raw_wall =
        audio_s > 0.0 ? std::chrono::duration<double, std::milli>(t_last_raw_ - t_pipeline_).count() : NAN;
    std::fprintf(stderr,
                 "[pipeline] parallel=%d separate=%d ar_threads=%d vae_threads=%d raw_wall %.3f ms RTF_raw_wall %.6f\n",
                 options_.parallel_vae, vae_backend_ != nullptr, backend_->n_threads(), vae_backend().n_threads(),
                 raw_wall, rtf(raw_wall, audio_s));
    if (vae_pipeline_) {
        const auto stats = vae_pipeline_->stats();
        std::fprintf(stderr,
                     "[pipeline] queue_capacity=%zu queue_peak=%zu queue_audio_peak_ms=%.1f queue_bytes_peak=%zu "
                     "submit_wait_ms=%.3f arena_gen_bytes=%zu arena_vae_bytes=%zu; legacy decoder counters are "
                     "serial-only (nan)\n",
                     options_.vae_queue_capacity, stats.peak_depth,
                     1000.0 * stats.peak_frames * patch_len_ / sample_rate_, stats.peak_bytes, stats.submit_wait_ms,
                     backend_->compute_buffer_size(), vae_backend().compute_buffer_size());
    }
    if (pcm_sink_.write && output_samples_ > 0)
        std::fprintf(
            stderr, "[pipeline] last_sink_write_ms=%.3f sink_finished_ms=%.3f\n",
            std::chrono::duration<double, std::milli>(t_last_sink_ - t_pipeline_).count(),
            pcm_sink_.finish ? std::chrono::duration<double, std::milli>(t_sink_finished_ - t_pipeline_).count() : NAN);
    std::fprintf(
        stderr,
        "[perf] 耗时明细 | 模型加载 %.0f ms | prefill %.0f ms | decoder(AR+VAE) %.0f ms | 端到端 %.0f ms | 音频 %.2f "
        "s\n"
        "[perf] RTF 维度 | 冷启动端到端(raw) %.3f | prefill+decoder %.3f | 纯decoder %.3f\n"
        "[perf] 口径 | %s；graph_setup %.3f ms | warmup %.3f ms\n"
        "[audio] stretch=%d tempo=%.3f raw_samples=%zu output_samples=%zu raw_s=%.6f output_s=%.6f\n"
        "[perf] Sonic | init %.3f ms | process %.3f ms | flush %.3f ms | sink_write %.3f ms | sink_finish %.3f ms\n"
        "[perf] 流水线 | wall %.3f ms | RTF_output %.6f | first_raw %.3f ms | first_processed %.3f ms（从 prefill "
        "开始，含区间内构图/预热/背压）\n",
        load_ms_, prefill_ms_, ar_ms_, task_ms, audio_s, rtf(task_ms, audio_s), rtf(gen_ms, audio_s),
        rtf(ar_ms_, audio_s),
        options_.parallel_vae ? "decoder 旧计数仅适用于串行，并行见 RTF_raw_wall/RTF_output"
                              : "decoder 已排除 warmup/Sonic/sink",
        graph_ms_, warmup_ms_, stretch_active_ ? 1 : 0, options_.tempo, wav_out_.size(), output_samples_, audio_s,
        output_s, sonic_init_ms_, sonic_process_ms_, sonic_flush_ms_, sink_write_ms_, sink_finish_ms_, pipeline_ms_,
        rtf(pipeline_ms_, output_s), first_raw_ms_, first_processed_ms_);
    if (!sonic_ms_per_80_.empty()) {
        std::sort(sonic_ms_per_80_.begin(), sonic_ms_per_80_.end());
        const size_t p95 = static_cast<size_t>(std::ceil(sonic_ms_per_80_.size() * 0.95)) - 1;
        print_ms_stats("sonic per-call", sonic_call_ms_, 0.0);
        std::fprintf(stderr, "[sonic per-80ms] n=%zu p50=%.3f p95=%.3f max=%.3f ms（按输入时长归一化，flush 单列）\n",
                     sonic_ms_per_80_.size(), sonic_ms_per_80_[sonic_ms_per_80_.size() / 2], sonic_ms_per_80_[p95],
                     sonic_ms_per_80_.back());
    }

    if (profile_ops_) {
        std::fprintf(stderr, "[profile] backend=%s\n", backend_->backend_name());
        profiler_.dump_top(40, 1);
    }
#if defined(VOXCPM_DIT_THREAD_TRACE)
    if (voxcpm::dit_thread_trace_enabled()) {
        voxcpm::dit_thread_trace_write_csv();
        const auto st = voxcpm::dit_thread_trace_stats();
        std::fprintf(stderr, "[dit-trace] calls=%llu active=%llu samples=%llu dropped=%llu threads=%d\n",
                     static_cast<unsigned long long>(st.calls), static_cast<unsigned long long>(st.active_calls),
                     static_cast<unsigned long long>(st.samples), static_cast<unsigned long long>(st.dropped),
                     st.n_threads);
    }
#endif
    // P0-2：各形状的行分配结果与保持均分的原因。仅在本进程构建过五列节点时输出。
    if (voxcpm::dit_row_split_any_registered()) {
        const std::string report = voxcpm::dit_row_split_report();
        size_t begin = 0;
        while (begin < report.size()) {
            const size_t end = report.find('\n', begin);
            std::fprintf(stderr, "[dit-split] %.*s\n", static_cast<int>(std::min(end, report.size()) - begin),
                         report.data() + begin);
            if (end == std::string::npos) break;
            begin = end + 1;
        }
    }
}
