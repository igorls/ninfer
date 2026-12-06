#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer::serve {

// Non-blocking shared concurrency budget for in-process multi-branch fan-out (System One,
// /v1/rerank, /v1/score). Every HTTP handler always executes at least width 1 on its own thread;
// extra concurrent workers are granted only when idle Engine lanes and capacity headroom exist.
// Because acquisition never blocks, simultaneous multi-branch requests cannot deadlock and degrade
// cleanly to serial execution under load without starving external clients or triggering 429s.
class BranchFanoutLimiter {
public:
    class Lease {
    public:
        Lease() noexcept = default;
        Lease(BranchFanoutLimiter* owner, std::size_t extra) noexcept
            : owner_(owner), extra_(extra) {}
        ~Lease() { release(); }

        Lease(const Lease&)            = delete;
        Lease& operator=(const Lease&) = delete;

        Lease(Lease&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)),
              extra_(std::exchange(other.extra_, 0)) {}

        Lease& operator=(Lease&& other) noexcept {
            if (this != &other) {
                release();
                owner_ = std::exchange(other.owner_, nullptr);
                extra_ = std::exchange(other.extra_, 0);
            }
            return *this;
        }

        // Total wave width available to the caller (1 for caller thread + extra worker permits).
        [[nodiscard]] std::size_t width() const noexcept { return 1 + extra_; }
        [[nodiscard]] std::size_t extra() const noexcept { return extra_; }

        void release() noexcept {
            if (owner_ != nullptr && extra_ > 0) {
                owner_->release_extra(extra_);
            }
            owner_ = nullptr;
            extra_ = 0;
        }

    private:
        BranchFanoutLimiter* owner_ = nullptr;
        std::size_t extra_          = 0;
    };

    BranchFanoutLimiter(std::size_t max_concurrency, std::size_t max_capacity) noexcept
        : max_concurrency_(std::max<std::size_t>(1, max_concurrency)),
          max_capacity_(std::max<std::size_t>(max_concurrency_, max_capacity)) {}

    // Non-blocking. Reserves up to `desired_extra` additional concurrent workers given
    // `current_active` requests currently occupying the service capacity counter. Leaves headroom
    // for incoming external HTTP requests whenever pending queue capacity exists and never exceeds
    // `max_concurrency_` total concurrent lanes across active + reserved work.
    [[nodiscard]] Lease try_acquire_extra(std::size_t desired_extra,
                                          std::size_t current_active) noexcept {
        if (desired_extra == 0 || max_concurrency_ <= 1) { return {}; }
        std::lock_guard lock(mutex_);
        const std::size_t occupied = current_active + reserved_extra_ + 1;
        const std::size_t lane_room =
            max_concurrency_ > occupied ? max_concurrency_ - occupied : 0;
        const std::size_t pending_budget =
            max_capacity_ > max_concurrency_ ? max_capacity_ - max_concurrency_ : 0;
        const std::size_t external_headroom = std::min<std::size_t>(pending_budget, 4);
        const std::size_t capacity_ceiling =
            max_capacity_ > external_headroom ? max_capacity_ - external_headroom : max_capacity_;
        const std::size_t capacity_room =
            capacity_ceiling > occupied ? capacity_ceiling - occupied : 0;
        const std::size_t granted = std::min({desired_extra, lane_room, capacity_room});
        if (granted == 0) { return {}; }
        reserved_extra_ += granted;
        return Lease(this, granted);
    }

    [[nodiscard]] std::size_t reserved_extra() const noexcept {
        std::lock_guard lock(mutex_);
        return reserved_extra_;
    }

    [[nodiscard]] std::size_t max_concurrency() const noexcept { return max_concurrency_; }

private:
    void release_extra(std::size_t count) noexcept {
        std::lock_guard lock(mutex_);
        reserved_extra_ = reserved_extra_ >= count ? reserved_extra_ - count : 0;
    }

    const std::size_t max_concurrency_;
    const std::size_t max_capacity_;
    mutable std::mutex mutex_;
    std::size_t reserved_extra_ = 0;
};

// Executes `count` independent work items indexed [0, count) with up to `max_width` concurrent
// workers (caller thread is worker 0; at most `max_width - 1` helper threads are spawned and
// always joined before returning).
//
// `run_one(std::size_t index, bool is_extra_worker, const std::atomic<bool>& aborted)` performs
// item `index`. If an extra worker hits transient overload (e.g. a racing external HTTP request
// causing 429), `is_transient_overload(std::exception_ptr)` returns true: the item is deferred and
// retried serially on the caller thread after the parallel wave finishes rather than failing the
// parent request. Any other exception aborts sibling workers and rethrows the lowest-index error.
template <class RunOne, class IsOverload>
void run_branch_wave(std::size_t count, std::size_t max_width, RunOne&& run_one,
                     IsOverload&& is_transient_overload) {
    if (count == 0) { return; }
    const std::size_t workers = std::min(count, std::max<std::size_t>(1, max_width));
    std::atomic<bool> aborted{false};
    if (workers <= 1) {
        for (std::size_t i = 0; i < count; ++i) {
            run_one(i, false, aborted);
        }
        return;
    }

    std::atomic<std::size_t> next{0};
    std::mutex mutex;
    std::exception_ptr first_error;
    std::size_t first_error_index = count;
    std::vector<std::size_t> deferred;

    const auto worker_loop = [&](bool is_extra_worker) {
        while (!aborted.load(std::memory_order_acquire)) {
            const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) { break; }
            try {
                run_one(i, is_extra_worker, aborted);
            } catch (...) {
                std::exception_ptr current = std::current_exception();
                if (is_extra_worker && is_transient_overload(current)) {
                    std::lock_guard lock(mutex);
                    deferred.push_back(i);
                    continue;
                }
                {
                    std::lock_guard lock(mutex);
                    if (!first_error || i < first_error_index) {
                        first_error       = std::move(current);
                        first_error_index = i;
                    }
                }
                aborted.store(true, std::memory_order_release);
                break;
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(workers - 1);
    struct JoinGuard {
        std::vector<std::thread>& threads;
        ~JoinGuard() {
            for (std::thread& t : threads) {
                if (t.joinable()) { t.join(); }
            }
        }
    } join_guard{threads};

    for (std::size_t w = 1; w < workers; ++w) {
        try {
            threads.emplace_back([&] { worker_loop(true); });
        } catch (...) {
            // If OS thread creation fails, fall back cleanly to whatever workers already started.
            break;
        }
    }
    worker_loop(false);
    for (std::thread& t : threads) {
        if (t.joinable()) { t.join(); }
    }
    threads.clear();

    if (first_error) { std::rethrow_exception(first_error); }

    if (!deferred.empty()) {
        std::sort(deferred.begin(), deferred.end());
        for (const std::size_t i : deferred) {
            run_one(i, false, aborted);
        }
    }
}

} // namespace ninfer::serve
