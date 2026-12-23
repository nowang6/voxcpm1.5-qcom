/**
 * @file tts_cli.h
 * @brief tts-bin 命令行接口（Options + parse_args），自 tts.cpp 提取
 *
 *   CLI: --model <gguf> --tokenizer <gguf> --prompt-feat <npz>
 *        [--text ...] [--prompt-text ...] [--manifest manifest.json]
 *        [--x0-dir captures] [--reference ref.wav] [--seed N]
 *        [--timesteps N] [--cfg F] [--min-len N] [--max-len N]
 *        [--max-frames N] [--out path.wav] [--threads N] [--no-cfg-zero-star]
 *   --manifest 仅提供 text/prompt_text/use_cfg_zero_star 等录制默认值，
 *   与 QA golden 无关；--x0-dir/--reference 为 QA L4 对拍开关。
 */

#ifndef VOXCPM_TTS_CLI_H
#define VOXCPM_TTS_CLI_H

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "../io_utils.h"

struct Options {
    std::string model_path = VOXCPM_DEFAULT_MODEL;
    std::string tokenizer_path = "../models/voxcpm-tokenizer.gguf";
    std::string prompt_feat_path;  // 必填：含 prompt_feat [T_a,patch_size,64] 的 npz（VoxCPM1.5 为 [T_a,4,64]）
    std::string manifest_path;     // 可选：text/prompt_text/z* 等默认值来源
    std::string captures_dir;      // 对拍模式：录制噪声目录（可选）
    std::string reference_wav;     // 参考 wav（参考级指标，不设硬阈值）
    std::string text;              // 默认 manifest["text"]
    std::string prompt_text;       // 默认 manifest["prompt_text"]
    std::string out_wav = "../assets/out/tts_cpp.wav";
    int threads = 3;
    int seed = 0;
    int timesteps = 10;  // 默认 10；显式 0 = GGUF voxcpm_dit_config 值
    float cfg = 0.0f;    // 0 = GGUF
    int min_len = 2;
    int max_len = 2048;
    int max_frames = 0;  // 0 = effective_max（冒烟/截断用）
    bool use_cfg_zero_star = true;
    std::string backend_name = "cpu";  // 仅支持 cpu
    int vae_decode_every = 3;   // --vae-decode-every N：增量模式每次 VAE 调用聚合的 AR 帧数（T=patch_size·N latent 帧）
    bool vae_window = false;    // --vae-window：回退旧滚动 3-patch 窗逐帧重解码（A/B 基线）
    bool parallel_vae = false;  // 显式启用独立 VAE 工作线程
    bool serial_vae = false;    // --serial-vae：显式回退原串行路径
    // 设备默认配置由 tts.cpp 设置；校准入口可显式指定以下参数。
    bool separate_vae = false;
    int ar_threads = 0;  // 0 = threads；Prefill 始终使用 threads
    int vae_threads = 1;
    size_t vae_queue_capacity = 1;
    bool cpu_threadpool = false;      // 显式保留生成侧 GGML pool
    bool vae_warmup_ar_team = false;  // 预热借用生成团队，完成后恢复 VAE 线程数
    bool vae_first_ar_team = false;   // 首块借用生成团队，生产者等待完成后恢复稳态
    uint64_t ar_cpu_mask = 0;         // 生成团队的 CPU 集合，0 不绑定
    uint64_t vae_cpu_mask = 0;        // 单线程 VAE 的 CPU 集合
    bool enable_time_stretch = true;
    float tempo = 0.85f;
    std::string pcm_f32;
    bool play = false;        // Android 实时消费 PCM，默认不播放
    std::string raw_out_wav;  // 可选：后处理之前的 WAV，供回归验证
};

inline void print_usage(const char* argv0) {
    std::fprintf(
        stderr,
        "用法: %s --model <gguf> --tokenizer <gguf> --prompt-feat <npz>\n"
        "          [--text ...] [--prompt-text ...] [--manifest manifest.json]\n"
        "          [--x0-dir captures] [--reference ref.wav] [--seed N]\n"
        "          [--timesteps N] [--cfg F] [--min-len N] [--max-len N]\n"
        "          [--max-frames N] [--out path.wav] [--threads N] [--no-cfg-zero-star]\n"
        "          [--backend cpu] [--vae-decode-every N] [--vae-window]\n"
        "          [--enable-time-stretch | --disable-time-stretch] [--tempo F] [--raw-out path.wav] [--play]\n"
        "          [--parallel-vae | --serial-vae]\n"
        "  --timesteps N  默认 10 步；0 使用 GGUF 记录值\n"
        "  默认部署模型仅重排 DiT MLP（cpu_q4 + mlp），Prefill 和 LM 影子关闭；其他模型三项影子均关闭，须显式开启\n"
        "  Prefill 实验开关：VOXCPM_PREFILL_QC=repack_only（仅已有 Q8_0），"
        "VOXCPM_PREFILL_FMLAL=on，VOXCPM_PREFILL_AUDIO_ONLY=on\n"
        "  VAE "
        "实验开关：VOXCPM_VAE_REPACK=q8|q4|all，VOXCPM_VAE_STREAM_DW=on，VOXCPM_VAE_FUSE=on，VOXCPM_VAE_Q8_LANE=on\n"
        "  蒸馏 DiT 九列内核：VOXCPM_DIT_MATMUL9=off|f16|q8|all（QCS8550 默认 all，其他设备默认 off）\n"
        "  九列内核输出行按核加权：VOXCPM_DIT_ROW_SPLIT=off|even|auto（Linux 默认 auto，需绑核）\n"
        "  Android CPU 三线程 N=3 默认在 CPU5～7 串行执行 AR 和 VAE\n"
        "  --parallel-vae  CPU N=3 的独立 VAE 工作线程（sink 在该线程执行）\n"
        "  --serial-vae    回退原串行路径，跳过 Android 默认绑核线程池\n"
        "  --enable-time-stretch  开启 Sonic 变速不变调（合成默认开启，--x0-dir 默认关闭）\n"
        "  --disable-time-stretch  关闭变速，输出原速音频\n"
        "  --tempo F  0.75～1.00，默认 0.85；未开启时忽略，1.00 完全旁路\n"
        "  --raw-out  另存后处理之前的音频，不改变 --reference 对拍语义\n"
        "  --pcm-f32 PATH  只流式写入单声道 float32 PCM 文件或管道，关闭 WAV 和逐帧统计\n"
        "  --play     Android OpenSL ES 分块播放（最多缓存 3×320ms，可能背压）\n"
        "  --prompt-feat  参考音色 latent（npz 内含 prompt_feat [T_a,4,64]；端侧无\n"
        "                 VAE encoder，音色资产必须预录，如 assets/out/zero_shot_prompt_feat.npz）\n"
        "  --manifest     可选：text/prompt_text/use_cfg_zero_star 等默认值来源；\n"
        "                 不给则 --text/--prompt-text 必填\n"
        "  --vae-decode-every N  增量流式解码节奏（默认 3）：每 N 个 AR 帧一次 VAE 调用\n"
        "             （每次解码 4N 个 latent 帧，N=1 时逐帧解码）\n"
        "  --vae-window  回退旧滚动 3-patch 窗逐帧重解码（A/B 基线；窗口模式下 N 不生效）\n"
        "  --x0-dir   对拍模式：逐帧取录制 x0（缺失帧回退现采）\n"
        "  文本需已归一化（数字读法等），本工具不做 TN（与 tools.tts 同口径）\n",
        argv0);
}

// 仅合成入口设置默认值。保留显式 A/B 配置和 L2 工具的独立默认值。
// 只有编译期指定的部署产物默认重排 DiT MLP；其余模型（官方版、保留 F16 的候选、
// 改名或复制的部署产物）三影子全关，须显式开启。与 scripts/qc_env.sh 同以 CFG_DEPLOY 为键。
inline void apply_tts_qc_defaults(const std::filesystem::path& model) {
    const bool deploy = model.filename() == std::filesystem::path(VOXCPM_DEFAULT_MODEL).filename();
    const char* scope = std::getenv("VOXCPM_DIT_QC_SCOPE");
    const bool default_scope = !scope || !*scope;
    if (setenv("VOXCPM_DIT_QC", deploy ? "cpu_q4" : "off", 0) ||
        (default_scope && setenv("VOXCPM_DIT_QC_SCOPE", "mlp", 1)) || setenv("VOXCPM_PREFILL_QC", "off", 0) ||
        setenv("VOXCPM_LM_QC", "off", 0)) {
        vio::die("设置影子权重默认值失败");
    }
}

inline Options parse_args(int argc, char** argv) {
    Options opt;
    bool explicit_out = false;
    bool stretch_explicit = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc)
            opt.model_path = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc)
            opt.tokenizer_path = argv[++i];
        else if (a == "--prompt-feat" && i + 1 < argc)
            opt.prompt_feat_path = argv[++i];
        else if (a == "--manifest" && i + 1 < argc)
            opt.manifest_path = argv[++i];
        else if (a == "--x0-dir" && i + 1 < argc)
            opt.captures_dir = argv[++i];
        else if (a == "--reference" && i + 1 < argc)
            opt.reference_wav = argv[++i];
        else if (a == "--text" && i + 1 < argc)
            opt.text = argv[++i];
        else if (a == "--prompt-text" && i + 1 < argc)
            opt.prompt_text = argv[++i];
        else if (a == "--pcm-f32" && i + 1 < argc)
            opt.pcm_f32 = argv[++i];
        else if (a == "--out" && i + 1 < argc) {
            explicit_out = true;
            opt.out_wav = argv[++i];
        } else if (a == "--threads" && i + 1 < argc)
            opt.threads = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc)
            opt.seed = std::atoi(argv[++i]);
        else if (a == "--timesteps" && i + 1 < argc)
            opt.timesteps = std::atoi(argv[++i]);
        else if (a == "--cfg" && i + 1 < argc)
            opt.cfg = std::atof(argv[++i]);
        else if (a == "--min-len" && i + 1 < argc)
            opt.min_len = std::atoi(argv[++i]);
        else if (a == "--max-len" && i + 1 < argc)
            opt.max_len = std::atoi(argv[++i]);
        else if (a == "--max-frames" && i + 1 < argc)
            opt.max_frames = std::atoi(argv[++i]);
        else if (a == "--no-cfg-zero-star")
            opt.use_cfg_zero_star = false;
        else if (a == "--backend" && i + 1 < argc)
            opt.backend_name = argv[++i];
        else if (a == "--vae-decode-every" && i + 1 < argc)
            opt.vae_decode_every = std::atoi(argv[++i]);
        else if (a == "--vae-window")
            opt.vae_window = true;
        else if (a == "--parallel-vae") {
            opt.parallel_vae = true;
            opt.serial_vae = false;
        } else if (a == "--serial-vae") {
            opt.parallel_vae = false;
            opt.serial_vae = true;
        } else if (a == "--enable-time-stretch" || a == "--disable-time-stretch") {
            stretch_explicit = true;
            opt.enable_time_stretch = a == "--enable-time-stretch";
        } else if (a == "--tempo" && i + 1 < argc) {
            const char* value = argv[++i];
            char* end = nullptr;
            opt.tempo = std::strtof(value, &end);
            if (end == value || *end != '\0' || !std::isfinite(opt.tempo) || opt.tempo < 0.75f || opt.tempo > 1.0f)
                vio::die("--tempo 需为 0.75～1.00 的有限数值");
        } else if (a == "--raw-out" && i + 1 < argc)
            opt.raw_out_wav = argv[++i];
        else if (a == "--play")
            opt.play = true;
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            print_usage(argv[0]);
            vio::die("unknown arg: " + a);
        }
    }
#ifndef __ANDROID__
    if (opt.play) vio::die("--play 仅支持 Android；主机可使用 PcmSink 回调消费音频");
#endif
    if (opt.backend_name != "cpu") vio::die("--backend 仅支持 cpu，收到: " + opt.backend_name);
    if (!opt.pcm_f32.empty() && (explicit_out || opt.play || !opt.reference_wav.empty() || !opt.raw_out_wav.empty()))
        vio::die("--pcm-f32 与 --out/--raw-out/--play/--reference 互斥");
    if (!opt.raw_out_wav.empty() && std::filesystem::absolute(opt.raw_out_wav).lexically_normal() ==
                                        std::filesystem::absolute(opt.out_wav).lexically_normal())
        vio::die("--raw-out 与 --out 不能相同");
    if (!std::filesystem::exists(opt.model_path)) vio::die("模型不存在: " + opt.model_path);
    if (!std::filesystem::exists(opt.tokenizer_path)) vio::die("tokenizer gguf 不存在: " + opt.tokenizer_path);
    if (opt.vae_decode_every < 1) vio::die("--vae-decode-every 需 ≥ 1");
    if (opt.vae_decode_every > 64) vio::die("--vae-decode-every 过大（>64）");
    if (opt.prompt_feat_path.empty()) vio::die("缺少 --prompt-feat（参考音色 latent npz，必填）");
    if (!std::filesystem::exists(opt.prompt_feat_path)) vio::die("prompt-feat 不存在: " + opt.prompt_feat_path);
    if (!opt.manifest_path.empty() && !std::filesystem::exists(opt.manifest_path))
        vio::die("manifest 不存在: " + opt.manifest_path);
    if (!stretch_explicit && !opt.captures_dir.empty()) opt.enable_time_stretch = false;
    return opt;
}

#endif  // VOXCPM_TTS_CLI_H
