#ifndef VOXCPM_STREAMING_TIMESTRETCH_H
#define VOXCPM_STREAMING_TIMESTRETCH_H

#include <vector>

struct sonicStreamStruct;

// 一句一个实例；output 每次替换，零输出表示 Sonic 仍在缓存。
class StreamingTimeStretch {
   public:
    StreamingTimeStretch() = default;
    ~StreamingTimeStretch();
    StreamingTimeStretch(const StreamingTimeStretch&) = delete;
    StreamingTimeStretch& operator=(const StreamingTimeStretch&) = delete;

    bool init(int sample_rate, int channels, float tempo);
    bool process(const float* input, int input_frames, std::vector<float>& output);
    bool flush(std::vector<float>& output);
    void reset();

   private:
    void drain(std::vector<float>& output);
    sonicStreamStruct* stream_ = nullptr;
    int channels_ = 0;
    bool finished_ = false;
    std::vector<float> input_;
};

#endif
