#include "streaming_timestretch.h"

#include <algorithm>
#include <cmath>

#include "sonic.h"

StreamingTimeStretch::~StreamingTimeStretch() {
    reset();
}

bool StreamingTimeStretch::init(int sample_rate, int channels, float tempo) {
    reset();
    if (sample_rate < SONIC_MIN_SAMPLE_RATE || sample_rate > SONIC_MAX_SAMPLE_RATE || channels < 1 ||
        channels > SONIC_MAX_CHANNELS || !std::isfinite(tempo) || tempo < 0.75f || tempo > 1.0f)
        return false;
    stream_ = sonicCreateStream(sample_rate, channels);
    if (!stream_) return false;
    channels_ = channels;
    sonicSetSpeed(stream_, tempo);
    sonicSetPitch(stream_, 1.0f);
    sonicSetRate(stream_, 1.0f);
    return true;
}

bool StreamingTimeStretch::process(const float* input, int input_frames, std::vector<float>& output) {
    output.clear();
    if (!stream_ || finished_ || input_frames < 0 || (!input && input_frames > 0)) return false;
    if (input_frames > 0) {
        input_.resize(static_cast<size_t>(input_frames) * channels_);
        for (size_t i = 0; i < input_.size(); ++i) {
            if (!std::isfinite(input[i])) return false;
            input_[i] = std::clamp(input[i], -1.0f, 1.0f);
        }
        if (!sonicWriteFloatToStream(stream_, input_.data(), input_frames)) return false;
    }
    drain(output);
    return true;
}

bool StreamingTimeStretch::flush(std::vector<float>& output) {
    output.clear();
    if (!stream_) return false;
    if (finished_) return true;
    if (!sonicFlushStream(stream_)) return false;
    finished_ = true;
    drain(output);
    return true;
}

void StreamingTimeStretch::drain(std::vector<float>& output) {
    while (const int available = sonicSamplesAvailable(stream_)) {
        const size_t offset = output.size();
        output.resize(offset + static_cast<size_t>(available) * channels_);
        const int read = sonicReadFloatFromStream(stream_, output.data() + offset, available);
        output.resize(offset + static_cast<size_t>(read) * channels_);
        if (read == 0) break;
    }
}

void StreamingTimeStretch::reset() {
    if (stream_) sonicDestroyStream(stream_);
    stream_ = nullptr;
    channels_ = 0;
    finished_ = false;
    input_.clear();
}
