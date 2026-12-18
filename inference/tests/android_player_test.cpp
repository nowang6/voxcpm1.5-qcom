#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "tts/android_pcm_player.h"

static void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

int main() {
    using Clock = std::chrono::steady_clock;
    std::vector<float> tone(64000);
    for (size_t i = 0; i < tone.size(); ++i) tone[i] = .05f * std::sin(2.0 * 3.141592653589793 * 220.0 * i / 16000.0);
    {
        AndroidPcmPlayer player;
        const auto start = Clock::now();
        require(player.write(tone.data(), tone.size(), 16000), "bounded playback");
        const double blocked = std::chrono::duration<double>(Clock::now() - start).count();
        require(blocked >= 2.0, "producer must wait when three buffers are full");
        require(player.finish(), "drain playback");
        std::fprintf(stderr, "PASS: four-second producer backpressure %.3f s\n", blocked);
    }
    {
        AndroidPcmPlayer player;
        require(player.write(tone.data(), 3840, 16000), "first block");
        std::this_thread::sleep_for(std::chrono::milliseconds(600));
        require(player.write(tone.data(), 3840, 16000), "resume after producer pause");
        require(player.finish(), "drain resumed playback");
    }
    for (int repeat = 0; repeat < 5; ++repeat) {
        AndroidPcmPlayer player;
        require(player.write(tone.data(), 10240, 16000), "cancel with queued audio");
        // 未 finish 就析构：停止、清队列并释放；下一次必须能够重新创建。
    }
    AndroidPcmPlayer empty;
    require(empty.finish(), "empty playback");
    std::puts("PASS: pause, resume, queued cancellation, reinitialization, empty playback");
}
