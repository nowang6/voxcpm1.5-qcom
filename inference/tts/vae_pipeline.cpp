#include "vae_pipeline.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

VaePipeline::VaePipeline(size_t capacity, std::function<void(VaeTask)> consume, std::function<void()> finish)
    : capacity_(capacity), consume_(std::move(consume)), finish_(std::move(finish)) {
    if (capacity_ == 0 || !consume_) throw std::invalid_argument("invalid VAE pipeline");
    worker_ = std::thread([this] { run(); });
}

VaePipeline::~VaePipeline() {
    cancel();
    if (worker_.joinable()) worker_.join();
}

void VaePipeline::check_locked() {
    if (error_) std::rethrow_exception(error_);
    if (cancelled_) throw std::runtime_error("VAE pipeline cancelled");
}

void VaePipeline::check() {
    std::lock_guard<std::mutex> lock(mutex_);
    check_locked();
}

void VaePipeline::submit(VaeTask task) {
    const auto begin = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [this] { return cancelled_ || closed_ || queue_.size() < capacity_; });
    check_locked();
    if (closed_) throw std::logic_error("VAE pipeline already closed");
    task.enqueued = std::chrono::steady_clock::now();
    stats_.submit_wait_ms += std::chrono::duration<double, std::milli>(task.enqueued - begin).count();
    queued_frames_ += task.frames;
    queued_bytes_ += task.z.size() * sizeof(float);
    stats_.peak_frames = std::max(stats_.peak_frames, queued_frames_);
    stats_.peak_bytes = std::max(stats_.peak_bytes, queued_bytes_);
    queue_.push_back(std::move(task));
    stats_.peak_depth = std::max(stats_.peak_depth, queue_.size());
    changed_.notify_all();
}

void VaePipeline::finish() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        changed_.notify_all();
    }
    if (worker_.joinable()) worker_.join();
    check();
}

void VaePipeline::wait_idle() {
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [this] { return cancelled_ || error_ || (queue_.empty() && !busy_); });
    check_locked();
}

void VaePipeline::cancel() {
    std::lock_guard<std::mutex> lock(mutex_);
    cancelled_ = true;
    queue_.clear();
    queued_frames_ = queued_bytes_ = 0;
    changed_.notify_all();
}

VaePipeline::Stats VaePipeline::stats() {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

void VaePipeline::run() {
    try {
        while (true) {
            VaeTask task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                busy_ = false;
                changed_.notify_all();
                changed_.wait(lock, [this] { return cancelled_ || closed_ || !queue_.empty(); });
                if (cancelled_) return;
                if (queue_.empty()) break;
                busy_ = true;
                task = std::move(queue_.front());
                queued_frames_ -= task.frames;
                queued_bytes_ -= task.z.size() * sizeof(float);
                queue_.pop_front();
                changed_.notify_all();
            }
            consume_(std::move(task));
        }
        if (finish_) finish_();
    } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        error_ = std::current_exception();
        cancelled_ = true;
        queue_.clear();
        queued_frames_ = queued_bytes_ = 0;
        changed_.notify_all();
    }
}
