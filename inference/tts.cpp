/**
 * @file tts.cpp
 * @brief tts-bin：端到端语音合成入口
 *
 * 模块分工：
 *   - tts/tts_cli.h      CLI（Options + parse_args）
 *   - tts/tts_utils.h    计时统计 / x0 噪声 / KV 清零
 *   - tts/tts_engine.*   TtsEngine：§1–§10 编排（口径说明见其文件头注释）
 */

#include <fstream>

#include "tts/android_pcm_player.h"
#include "tts/tts_cli.h"
#include "tts/tts_engine.h"

int main(int argc, char** argv) {
    Options opt = parse_args(argc, argv);
    apply_tts_qc_defaults(opt.model_path);
#ifdef __ANDROID__
    if (!opt.serial_vae && opt.backend_name == "cpu" && opt.threads == 3 && opt.vae_decode_every == 3 &&
        !opt.vae_window) {
        // 客户 3 核约束：decode 全程限 CPU5/6/7。共享 3 核的单线程 VAE 与 3 线程 AR
        // 互相争抢（实测 RTF_output 1.07），劣于串行复用 3 线程（0.77），故 3 核默认
        // 走串行路径：AR/VAE 共享主 backend 的绑核 threadpool，不再开独立 VAE 线程。
        opt.cpu_threadpool = true;
        opt.ar_threads = 3;
        opt.ar_cpu_mask = 0xe0;  // CPU5/6/7：生成、预热与 VAE 解码全程
        std::fprintf(stderr, "[cpu-streaming] 3-core ar=3@5,6,7 vae=serial(pool)\n");
    }
#endif
    AndroidPcmPlayer player;
    PcmSink sink;
    std::ofstream stream;
    if (!opt.pcm_f32.empty()) {
        stream.open(opt.pcm_f32, std::ios::binary);
        if (!stream) vio::die("无法打开 PCM 输出");
        sink.write = [&](const float* data, size_t n, int) {
            return bool(stream.write(reinterpret_cast<const char*>(data), n * sizeof(float)).flush());
        };
        sink.finish = [&] {
            stream.close();
            return bool(stream);
        };
    }
    if (opt.play) {
        sink.write = [&](const float* pcm, size_t samples, int sample_rate) {
            return player.write(pcm, samples, sample_rate);
        };
        sink.finish = [&] { return player.finish(); };
    }
    return TtsEngine(std::move(opt), std::move(sink)).run();
}
