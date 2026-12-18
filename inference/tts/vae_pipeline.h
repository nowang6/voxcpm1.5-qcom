#ifndef VOXCPM_VAE_PIPELINE_H
#define VOXCPM_VAE_PIPELINE_H

#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

struct VaeTask {
    size_t sequence = 0;
    int frames = 0;
    bool tail = false;  // 尾块（AR 循环已结束，可借 AR 线程池解码）
    std::vector<float> z;
    std::chrono::steady_clock::time_point snapshot_begin, snapshot_ready, enqueued;
};

// 单生产者、单消费者；任务自有输入。finish 正常排空，cancel 丢弃未执行任务。
// 所有回调均在工作线程执行；销毁前必须让回调合作式返回。
class VaePipeline {
   public:
    struct Stats {
        size_t peak_depth = 0, peak_frames = 0, peak_bytes = 0;
        double submit_wait_ms = 0.0;
    };
    VaePipeline(size_t capacity, std::function<void(VaeTask)> consume, std::function<void()> finish);
    ~VaePipeline();
    VaePipeline(const VaePipeline&) = delete;
    VaePipeline& operator=(const VaePipeline&) = delete;
    void submit(VaeTask task);
    void wait_idle();  // 等待已提交任务完成（含回调），取消／异常同样唤醒。
    void check();
    void finish();
    void cancel();
    Stats stats();

   private:
    void run();
    void check_locked();
    const size_t capacity_;
    std::function<void(VaeTask)> consume_;
    std::function<void()> finish_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<VaeTask> queue_;
    bool closed_ = false, cancelled_ = false;
    bool busy_ = false;
    std::exception_ptr error_;
    Stats stats_;
    size_t queued_frames_ = 0, queued_bytes_ = 0;
    std::thread worker_;
};

#endif
