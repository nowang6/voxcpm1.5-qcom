#ifndef VOXCPM_ANDROID_PCM_PLAYER_H
#define VOXCPM_ANDROID_PCM_PLAYER_H

#include <cstddef>
#include <memory>

// 同步消费；内部拥有至多三个 320ms PCM16 块，满队列时背压。
class AndroidPcmPlayer {
   public:
    AndroidPcmPlayer();
    ~AndroidPcmPlayer();
    AndroidPcmPlayer(const AndroidPcmPlayer&) = delete;
    AndroidPcmPlayer& operator=(const AndroidPcmPlayer&) = delete;
    bool write(const float* pcm, size_t samples, int sample_rate);
    bool finish();

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif
