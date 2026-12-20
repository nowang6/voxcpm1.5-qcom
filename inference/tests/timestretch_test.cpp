#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "tts/streaming_timestretch.h"

static void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

static std::vector<float> stretch(int rate, const std::vector<float>& input, float tempo,
                                  const std::vector<int>& chunks) {
    StreamingTimeStretch stream;
    require(stream.init(rate, 1, tempo), "init");
    std::vector<float> result, output{123.0f};
    size_t offset = 0, chunk = 0;
    while (offset < input.size()) {
        const int count =
            static_cast<int>(std::min(input.size() - offset, static_cast<size_t>(chunks[chunk++ % chunks.size()])));
        require(stream.process(input.data() + offset, count, output), "process");
        result.insert(result.end(), output.begin(), output.end());
        offset += count;
    }
    require(stream.flush(output), "flush");
    result.insert(result.end(), output.begin(), output.end());
    require(stream.flush(output) && output.empty(), "flush must not duplicate tail");
    require(!stream.process(input.data(), 1, output), "process after flush");
    return result;
}

static std::vector<float> check_rate(int rate) {
    std::fprintf(stderr, "Testing %d Hz\n", rate);
    std::vector<float> input(3 * rate);
    for (size_t i = 0; i < input.size(); ++i) input[i] = 0.4f * std::sin(2.0 * 3.141592653589793 * 220.0 * i / rate);
    const auto original = input;
    for (float tempo : {0.75f, 0.80f, 0.85f, 0.90f, 1.0f}) {
        const auto whole = stretch(rate, input, tempo, {3 * rate});
        for (const auto& chunks :
             {std::vector<int>{rate * 80 / 1000}, std::vector<int>{rate * 240 / 1000},
              std::vector<int>{rate * 48 / 1000, rate * 240 / 1000}, std::vector<int>{1, 257, 5031, 7, 1280}}) {
            const auto output = stretch(rate, input, tempo, chunks);
            require(std::abs(static_cast<double>(output.size()) - input.size() / tempo) < rate / 20,
                    "duration differs by more than 50ms");
            require(std::abs(static_cast<long long>(output.size()) - static_cast<long long>(whole.size())) < rate / 50,
                    "chunk boundaries change duration by more than 20ms");
            for (float sample : output) require(std::isfinite(sample) && std::fabs(sample) <= 1.0f, "invalid output");
            // 稳态纯音零交叉：检查速度变化没有把 220Hz 音高一起改变。
            size_t crossings = 0;
            for (size_t i = rate + 1; i + rate < output.size(); ++i)
                if (output[i - 1] <= 0.0f && output[i] > 0.0f) ++crossings;
            const double hz = crossings * static_cast<double>(rate) / (output.size() - 2 * rate);
            require(std::fabs(hz - 220.0) < 3.0, "pitch changed");
        }
    }
    require(input == original, "input mutated");

    return input;
}

int main() {
    auto input = check_rate(16000);
    check_rate(44100);
    StreamingTimeStretch stream;
    std::vector<float> output{1.0f};
    require(!stream.process(input.data(), 1, output) && output.empty(), "uninitialized process");
    require(!stream.init(16000, 1, std::numeric_limits<float>::quiet_NaN()), "NaN tempo");
    require(!stream.init(16000, 1, 0.74f), "tempo range");
    require(!stream.init(0, 1, 0.85f), "sample rate");
    require(!stream.init(16000, 0, 0.85f), "channels");
    for (int repeat = 0; repeat < 20; ++repeat) {
        require(stream.init(16000, 1, 0.85f), "reinit");
        require(stream.process(nullptr, 0, output) && output.empty(), "empty process");
        require(!stream.process(nullptr, 1, output), "null input");
        require(!stream.process(input.data(), -1, output), "negative input size");
        const float tiny = 0.3f;
        require(stream.process(&tiny, 1, output) && output.empty(), "short chunk must buffer");
        require(stream.flush(output), "short flush");
        stream.reset();
        require(!stream.flush(output), "reset must destroy stream");
        require(stream.init(16000, 1, 0.85f) && stream.flush(output) && output.empty(), "empty utterance");
    }
    require(stream.init(16000, 1, 0.85f), "clamp init");
    const std::vector<float> clipped{2.0f, -2.0f, 0.0f};
    require(stream.process(clipped.data(), 3, output) && stream.flush(output), "clamp");
    require(clipped[0] == 2.0f && clipped[1] == -2.0f, "clamp mutated raw input");
    require(stream.init(16000, 1, 0.85f), "invalid input init");
    const float invalid = std::numeric_limits<float>::infinity();
    require(!stream.process(&invalid, 1, output), "nonfinite input");
    require(stream.init(16000, 1, 0.75f), "long stream init");
    size_t total = 0;
    for (int block = 0; block < 2000; ++block) {
        require(stream.process(input.data(), 3840, output), "long stream process");
        require(output.size() <= 8192, "drained output grows with utterance");
        total += output.size();
    }
    require(stream.flush(output), "long stream flush");
    total += output.size();
    require(std::abs(static_cast<double>(total) - 2000.0 * 3840 / .75) < 800, "long stream duration");
    require(stream.init(16000, 1, 0.85f) && stream.process(input.data(), 48000, output), "cancel init");
    stream.reset();  // 未 flush 的真实数据必须随取消释放，不污染下一句。
    require(stream.init(16000, 1, 0.85f) && stream.flush(output) && output.empty(), "cancel state leaked");
    std::puts("PASS: chunking, duration, pitch, input preservation, flush, reset, validation");
}
