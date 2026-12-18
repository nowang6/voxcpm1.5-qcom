#include "android_pcm_player.h"

#ifdef __ANDROID__
#include <SLES/OpenSLES.h>
#include <SLES/OpenSLES_Android.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

struct AndroidPcmPlayer::Impl {
    SLObjectItf engine_object = nullptr, mix = nullptr, player = nullptr;
    SLEngineItf engine = nullptr;
    SLPlayItf play = nullptr;
    SLAndroidSimpleBufferQueueItf queue = nullptr;
    std::array<std::vector<int16_t>, 3> buffers;
    std::atomic<size_t> sent{0}, completed{0}, underruns{0};
    int sample_rate = 0;
    bool started = false;
    std::atomic<bool> finishing{false};
    size_t peak_blocks = 0;

    ~Impl() {
        if (play) (*play)->SetPlayState(play, SL_PLAYSTATE_STOPPED);
        if (queue) (*queue)->Clear(queue);
        if (player) (*player)->Destroy(player);
        if (mix) (*mix)->Destroy(mix);
        if (engine_object) (*engine_object)->Destroy(engine_object);
    }

    static void consumed(SLAndroidSimpleBufferQueueItf, void* context) {
        auto& self = *static_cast<Impl*>(context);
        // 同类回调不会并发；实时线程只更新计数，不加锁、不分配、不做 I/O。
        const size_t done = self.completed.load(std::memory_order_relaxed) + 1;
        if (done == self.sent.load(std::memory_order_acquire) && !self.finishing.load(std::memory_order_relaxed))
            self.underruns.fetch_add(1, std::memory_order_relaxed);
        self.completed.store(done, std::memory_order_release);
    }

    bool wait_below(size_t limit) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (sent.load(std::memory_order_relaxed) - completed.load(std::memory_order_acquire) >= limit) {
            if (std::chrono::steady_clock::now() >= deadline) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return true;
    }

    bool open(int rate) {
        sample_rate = rate;
        // 默认 240ms 输入在 tempo=0.75 时为 320ms，整块入队不产生人为等待。
        for (auto& buffer : buffers) buffer.resize(static_cast<size_t>(rate) * 320 / 1000);
        if (slCreateEngine(&engine_object, 0, nullptr, 0, nullptr, nullptr) != SL_RESULT_SUCCESS ||
            (*engine_object)->Realize(engine_object, SL_BOOLEAN_FALSE) != SL_RESULT_SUCCESS ||
            (*engine_object)->GetInterface(engine_object, SL_IID_ENGINE, &engine) != SL_RESULT_SUCCESS ||
            (*engine)->CreateOutputMix(engine, &mix, 0, nullptr, nullptr) != SL_RESULT_SUCCESS ||
            (*mix)->Realize(mix, SL_BOOLEAN_FALSE) != SL_RESULT_SUCCESS)
            return false;
        SLDataLocator_AndroidSimpleBufferQueue locator{SL_DATALOCATOR_ANDROIDSIMPLEBUFFERQUEUE, 3};
        SLDataFormat_PCM format{SL_DATAFORMAT_PCM,
                                1,
                                static_cast<SLuint32>(rate * 1000),
                                SL_PCMSAMPLEFORMAT_FIXED_16,
                                SL_PCMSAMPLEFORMAT_FIXED_16,
                                SL_SPEAKER_FRONT_CENTER,
                                SL_BYTEORDER_LITTLEENDIAN};
        SLDataSource source{&locator, &format};
        SLDataLocator_OutputMix output{SL_DATALOCATOR_OUTPUTMIX, mix};
        SLDataSink sink{&output, nullptr};
        const SLInterfaceID ids[]{SL_IID_ANDROIDSIMPLEBUFFERQUEUE};
        const SLboolean required[]{SL_BOOLEAN_TRUE};
        return (*engine)->CreateAudioPlayer(engine, &player, &source, &sink, 1, ids, required) == SL_RESULT_SUCCESS &&
               (*player)->Realize(player, SL_BOOLEAN_FALSE) == SL_RESULT_SUCCESS &&
               (*player)->GetInterface(player, SL_IID_PLAY, &play) == SL_RESULT_SUCCESS &&
               (*player)->GetInterface(player, SL_IID_ANDROIDSIMPLEBUFFERQUEUE, &queue) == SL_RESULT_SUCCESS &&
               (*queue)->RegisterCallback(queue, consumed, this) == SL_RESULT_SUCCESS;
    }
};

AndroidPcmPlayer::AndroidPcmPlayer() = default;
AndroidPcmPlayer::~AndroidPcmPlayer() = default;

bool AndroidPcmPlayer::write(const float* pcm, size_t samples, int sample_rate) {
    if (samples == 0) return true;
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
        if (!impl_->open(sample_rate)) {
            std::fprintf(stderr, "[play] OpenSL ES 初始化失败\n");
            return false;
        }
    }
    if (sample_rate != impl_->sample_rate || impl_->finishing.load()) return false;
    const size_t block_samples = impl_->buffers.front().size();
    for (size_t offset = 0; offset < samples;) {
        const size_t count = std::min(block_samples, samples - offset);
        if (!impl_->wait_below(3)) {
            std::fprintf(stderr, "[play] 等待消费超时\n");
            return false;
        }
        const size_t next = impl_->sent.load(std::memory_order_relaxed);
        auto& owned = impl_->buffers[next % impl_->buffers.size()];
        for (size_t i = 0; i < count; ++i)
            owned[i] = static_cast<int16_t>(std::lrint(std::clamp(pcm[offset + i], -1.0f, 1.0f) * 32767.0f));
        impl_->sent.store(next + 1, std::memory_order_release);
        impl_->peak_blocks = std::max(impl_->peak_blocks, next + 1 - impl_->completed.load(std::memory_order_acquire));
        if ((*impl_->queue)->Enqueue(impl_->queue, owned.data(), count * sizeof(int16_t)) != SL_RESULT_SUCCESS)
            return false;
        if (!impl_->started) {
            if ((*impl_->play)->SetPlayState(impl_->play, SL_PLAYSTATE_PLAYING) != SL_RESULT_SUCCESS) return false;
            impl_->started = true;
        }
        offset += count;
    }
    return true;
}

bool AndroidPcmPlayer::finish() {
    if (!impl_) return true;
    impl_->finishing.store(true);
    if (!impl_->wait_below(1)) return false;
    std::fprintf(stderr, "[play] 完成 queue_peak=%zu/3 underrun=%zu（生成期间队列耗尽次数）\n", impl_->peak_blocks,
                 impl_->underruns.load());
    return true;
}

#else
struct AndroidPcmPlayer::Impl {};
AndroidPcmPlayer::AndroidPcmPlayer() = default;
AndroidPcmPlayer::~AndroidPcmPlayer() = default;
bool AndroidPcmPlayer::write(const float*, size_t, int) {
    return false;
}
bool AndroidPcmPlayer::finish() {
    return false;
}
#endif
