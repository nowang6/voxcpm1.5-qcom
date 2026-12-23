#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <thread>
#include <vector>

#include "tts/tts_engine.h"
#ifdef __linux__
#include <sys/resource.h>
#endif

int main(int argc, char** argv) {
    Options options = parse_args(argc, argv);
    if (std::getenv("PCM_TEST_SPLIT")) options.separate_vae = true;
    if (std::getenv("PCM_TEST_SERIAL")) {
        options.parallel_vae = false;
        options.separate_vae = true;
    }
    if (const char* v = std::getenv("PCM_TEST_AR_THREADS")) options.ar_threads = std::atoi(v);
    if (const char* v = std::getenv("PCM_TEST_VAE_THREADS")) options.vae_threads = std::atoi(v);
    if (const char* v = std::getenv("PCM_TEST_QUEUE_CAPACITY")) options.vae_queue_capacity = std::atoi(v);
    options.cpu_threadpool = std::getenv("PCM_TEST_CPU_POOL") != nullptr;
    options.vae_warmup_ar_team = std::getenv("PCM_TEST_VAE_WARMUP_AR_TEAM") != nullptr;
    options.vae_first_ar_team = std::getenv("PCM_TEST_VAE_FIRST_AR_TEAM") != nullptr;
    if (const char* v = std::getenv("PCM_TEST_AR_CPU_MASK")) options.ar_cpu_mask = std::strtoull(v, nullptr, 0);
    if (const char* v = std::getenv("PCM_TEST_VAE_CPU_MASK")) options.vae_cpu_mask = std::strtoull(v, nullptr, 0);
    int sleep_ms = 0;
    if (const char* v = std::getenv("PCM_TEST_SLEEP_MS")) sleep_ms = std::atoi(v);
    const bool throw_write = std::getenv("PCM_TEST_THROW_WRITE") != nullptr;
    const bool throw_finish = std::getenv("PCM_TEST_THROW_FINISH") != nullptr;
    const bool no_sink = std::getenv("PCM_TEST_NO_SINK") != nullptr;
    const auto caller = std::this_thread::get_id();
    const bool cancel = std::getenv("PCM_TEST_CANCEL") != nullptr;
    const bool fail_finish = std::getenv("PCM_TEST_FAIL_FINISH") != nullptr;
    const bool invalid_tempo = std::getenv("PCM_TEST_INVALID_TEMPO") != nullptr;
    if (invalid_tempo) {
        options.enable_time_stretch = true;
        options.tempo = 1.1f;  // 直接嵌入 C++ API 时也应拒绝非法值。
    }
    std::vector<float> captured;
    size_t writes = 0, ends = 0;
    int sink_rate = 0;  // 由引擎按 GGUF 推导；写盘须用同一采样率才能与引擎 WAV 逐字节比对
    apply_tts_qc_defaults(options.model_path);
    const bool recover = std::getenv("PCM_TEST_RECOVER") != nullptr;
    int fault = 0;
    uint64_t hash = 0;
    size_t delivered = 0;
    PcmSink sink;
    sink.write = [&](const float* pcm, size_t samples, int rate) {
        // VoxCPM1.5 输出 44.1 kHz：断言 GGUF 推导的采样率已传递到 sink
        if (rate != 44100 || samples == 0 || ends != 0) return false;
        sink_rate = rate;
        ++writes;
        if ((std::this_thread::get_id() != caller) != options.parallel_vae)
            throw std::runtime_error("wrong sink callback thread");
        if (sleep_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
        if (fault == 1 && writes == 1) return false;
        if (fault == 2 && writes == 3) return false;
        if (fault == 3 || throw_write) throw std::runtime_error("injected sink write error");
        if (cancel) return false;
        const auto* bytes = reinterpret_cast<const unsigned char*>(pcm);
        for (size_t i = 0; i < samples * sizeof(float); ++i) hash = (hash ^ bytes[i]) * 1099511628211ULL;
        delivered += samples;
        if (options.pcm_f32.empty()) captured.insert(captured.end(), pcm, pcm + samples);
        return true;
    };
    sink.finish = [&] {
        ++ends;
        if ((std::this_thread::get_id() != caller) != options.parallel_vae)
            throw std::runtime_error("wrong sink finish thread");
        if (fault == 4 || throw_finish) throw std::runtime_error("injected sink finish error");
        return !fail_finish;
    };
    int repeats = 1;
    if (const char* v = std::getenv("PCM_TEST_REPEAT")) repeats = std::max(1, std::atoi(v));
    int result = 0;
    const char* alternate = std::getenv("PCM_TEST_ALT_TEXT");
    const auto original = options.text;
    const auto start = std::chrono::steady_clock::now();
    int seconds = 0;
    if (const char* v = std::getenv("PCM_TEST_SECONDS")) seconds = std::atoi(v);
    uint64_t reference[2]{};
    if (recover) repeats = std::max(repeats, 5);
    auto run_request = [&] {
        captured.clear();
        writes = ends = delivered = 0;
        hash = 14695981039346656037ULL;
        return TtsEngine(options, no_sink ? PcmSink{} : sink).run();
    };
    for (int repeat = 0; repeat < repeats || std::chrono::steady_clock::now() - start < std::chrono::seconds(seconds);
         ++repeat) {
        if (recover && repeat >= 1 && repeat <= 4) {
            fault = repeat;
            if (run_request() != 1 ||
                writes != (fault == 2   ? 3u
                           : fault == 4 ? writes
                                        : 1u) ||
                ends != (fault == 4 ? 1u : 0u))
                return 1;
            fault = 0;
        }
        int slot = alternate ? repeat % 2 : 0;
        options.text = slot ? alternate : original;
        result = run_request();
        if (result != 0) break;
        if (!no_sink && (!delivered || ends != 1)) return 1;
        if (repeat == slot)
            reference[slot] = hash;
        else if (reference[slot] != hash)
            return 1;
        if (repeats > 1 || seconds > 0) {
            size_t fds = 0;
            for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
                (void)entry;
                ++fds;
            }
            std::fprintf(stderr, "[repeat] fd=%zu slot=%d samples=%zu\n", fds, slot, delivered);
            std::ifstream status("/proc/self/status");
            std::string line;
            std::fprintf(stderr, "[repeat] index=%d hash=%llu\n", repeat, static_cast<unsigned long long>(hash));
            while (std::getline(status, line))
                if (line.rfind("VmRSS:", 0) == 0 || line.rfind("Threads:", 0) == 0)
                    std::fprintf(stderr, "[repeat] %s\n", line.c_str());
        }
    }
#ifdef __linux__
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0)
        std::fprintf(
            stderr,
            "[process] peak_rss_kib=%ld user_cpu_ms=%.3f system_cpu_ms=%.3f voluntary_cs=%ld involuntary_cs=%ld\n",
            usage.ru_maxrss, usage.ru_utime.tv_sec * 1000.0 + usage.ru_utime.tv_usec / 1000.0,
            usage.ru_stime.tv_sec * 1000.0 + usage.ru_stime.tv_usec / 1000.0, usage.ru_nvcsw, usage.ru_nivcsw);
#endif
    if (no_sink) return result;
    if (invalid_tempo) return result == 1 && writes == 0 && ends == 0 ? 0 : 1;
    if (throw_write) return result == 1 && writes == 1 && ends == 0 ? 0 : 1;
    if (throw_finish) return result == 1 && writes > 0 && ends == 1 ? 0 : 1;
    if (cancel) return result == 1 && writes == 1 && ends == 0 ? 0 : 1;
    if (fail_finish) return result == 1 && writes > 0 && ends == 1 ? 0 : 1;
    if (result != 0 || writes == 0 || ends != 1) return 1;
    if (!options.pcm_f32.empty()) {
        std::fprintf(stderr, "PASS: sink writes=%zu samples=%zu hash=%llu\n", writes, delivered,
                     static_cast<unsigned long long>(hash));
        return 0;
    }
    const std::string sink_path = options.out_wav + ".sink.wav";
    vio::write_wav_pcm16(sink_path, captured, sink_rate);
    std::ifstream a(options.out_wav, std::ios::binary), b(sink_path, std::ios::binary);
    const std::vector<char> from_engine((std::istreambuf_iterator<char>(a)), {});
    const std::vector<char> from_sink((std::istreambuf_iterator<char>(b)), {});
    if (from_engine != from_sink) return 1;
    std::fprintf(stderr, "PASS: sink writes=%zu samples=%zu, WAV byte-exact\n", writes, captured.size());
    return 0;
}
