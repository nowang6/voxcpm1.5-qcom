#include "tts/vae_pipeline.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <stdexcept>
#include <string>

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// 超时后不能依赖栈展开，异步 future 的析构可能再次等待同一个阻塞操作。
template <typename T>
static void await_ready(const std::future<T>& signal, const char* stage) {
    if (signal.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
        std::fprintf(stderr, "FAIL vae-pipeline: timeout waiting for %s\n", stage);
        std::_Exit(1);
    }
}

int main() {
    try {
        // 稳态 z 尺寸随模型变化：C=64，6 帧历史 + 3 patch × patch_size 帧
        // （VoxCPM1.5 1152）。此处只验证队列所有权，尺寸取 1.5。
        constexpr size_t kSteadyZ = 64u * (6u + 3u * 4u);
        for (size_t capacity : {1u, 2u}) {
            size_t count = 0, finishes = 0;
            const auto caller = std::this_thread::get_id();
            VaePipeline pipeline(
                capacity,
                [&](VaeTask task) {
                    require(std::this_thread::get_id() != caller, "callback on caller");
                    require(task.sequence == count && task.z.size() == kSteadyZ, "task order/ownership");
                    require(task.z[100] == static_cast<float>(count), "input overwritten");
                    ++count;
                },
                [&] { ++finishes; });
            for (size_t i = 0; i < 1000; ++i) {
                VaeTask task;
                task.sequence = i;
                task.z.assign(kSteadyZ, static_cast<float>(i));
                pipeline.submit(std::move(task));
            }
            pipeline.finish();
            pipeline.finish();
            require(count == 1000 && finishes == 1, "drain/finish exactly once");
            require(pipeline.stats().peak_depth <= capacity, "queue unbounded");
        }
        for (bool fail : {false, true}) {
            std::promise<void> entered, started, release;
            auto released = release.get_future().share();
            std::atomic<size_t> finishes{0};
            VaePipeline pipeline(
                1,
                [&](VaeTask) {
                    entered.set_value();
                    released.wait();
                    if (fail) throw std::runtime_error("injected VAE failure");
                },
                [&] { ++finishes; });
            pipeline.submit({});
            await_ready(entered.get_future(), "consumer entry");
            pipeline.submit({});  // 队列满，第三次提交必须等待。
            auto blocked = std::async(std::launch::async, [&] {
                started.set_value();
                try {
                    pipeline.submit({});
                    return false;
                } catch (const std::runtime_error& error) {
                    return std::string(error.what()) == (fail ? "injected VAE failure" : "VAE pipeline cancelled");
                }
            });
            await_ready(started.get_future(), "producer start");
            const bool backpressure = blocked.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout;
            if (fail) {
                release.set_value();
            } else {
                pipeline.cancel();
            }
            // 取消须直接唤醒生产者，即使消费回调仍在等待。
            await_ready(blocked, "producer wakeup");
            if (!fail) release.set_value();
            const bool producer_error = blocked.get();
            bool caught = false;
            try {
                pipeline.finish();
            } catch (const std::runtime_error&) {
                caught = true;
            }
            require(backpressure, "full queue did not apply backpressure");
            require(producer_error, "blocked producer not woken with error");
            require(caught, "failure not propagated");
            require(finishes == 0, "cancel/error called normal finish");
        }
        {
            bool finished = false;
            VaePipeline pipeline(1, [](VaeTask) {}, [&] { finished = true; });
            pipeline.cancel();
            bool caught = false;
            try {
                pipeline.finish();
            } catch (const std::runtime_error&) {
                caught = true;
            }
            require(caught && !finished, "empty queue cancellation");
        }
        for (int outcome : {0, 1, 2}) {
            std::promise<void> entered, started, release;
            auto released = release.get_future().share();
            VaePipeline pipeline(
                1,
                [&](VaeTask) {
                    entered.set_value();
                    released.wait();
                    if (outcome == 2) throw std::runtime_error("first block failure");
                },
                [] {});
            pipeline.submit({});
            await_ready(entered.get_future(), "consumer entry");
            auto waiter = std::async(std::launch::async, [&] {
                started.set_value();
                try {
                    pipeline.wait_idle();
                    return outcome == 0;
                } catch (const std::runtime_error& e) {
                    return std::string(e.what()) == (outcome == 1 ? "VAE pipeline cancelled" : "first block failure");
                }
            });
            await_ready(started.get_future(), "idle waiter start");
            const bool blocked = waiter.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout;
            if (outcome == 1)
                pipeline.cancel();
            else
                release.set_value();
            await_ready(waiter, "idle waiter wakeup");
            if (outcome == 1) release.set_value();
            require(waiter.get() && blocked, "completion barrier/error/cancellation");
            bool caught = false;
            try {
                pipeline.finish();
            } catch (const std::runtime_error&) {
                caught = true;
            }
            require(caught == (outcome != 0), "unexpected barrier finish status");
        }
        {
            VaePipeline pipeline(1, [](VaeTask) {}, [] { throw std::runtime_error("finish failure"); });
            bool caught = false;
            try {
                pipeline.finish();
            } catch (const std::runtime_error& error) {
                caught = std::string(error.what()) == "finish failure";
            }
            require(caught, "finish failure lost");
        }
        for (int i = 0; i < 200; ++i) {
            size_t ends = 0;
            {
                VaePipeline pipeline(1, [](VaeTask) {}, [&] { ++ends; });
                pipeline.finish();
            }
            require(ends == 1, "empty/repeated request finish");
        }
        std::fprintf(stderr,
                     "PASS: ordered ownership, bounded backpressure, cancellation, errors, drain, 200 resets\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
