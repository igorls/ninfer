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

// Executes `count` independent work items indexed [0, count) in waves of up to `max_width` items
// with deterministic caller-thread submission order:
//   1. `prepare_one(index, aborted)` runs CPU-only preparation across up to `max_width` workers
//      before any item in the wave enters the Engine queue (so tokenization/media prep never opens
//      a gap between consecutive submissions).
//   2. `submit_one(index, is_extra_worker, aborted)` runs strictly on the caller thread in
//      ascending index order `base .. base + chunk - 1`, guaranteeing deterministic Engine FIFO
//      and packed-prefill segment ordering. If an extra item (`index > base`) hits transient
//      overload (`is_transient_overload(err) == true`), submission stops for this wave without
//      failing the parent; already-submitted items drain in step 3 and the deferred index starts
//      the next wave as `is_extra_worker = false`.
//   3. `wait_one(index, is_extra_worker, aborted)` drains all submitted items in the wave
//      concurrently across up to `submitted` workers (caller + helper threads joined via RAII).
//      Any non-overload error aborts sibling workers and propagates the lowest-index error.
template <class PrepareOne, class SubmitOne, class WaitOne, class IsOverload>
void run_branch_wave(std::size_t count, std::size_t max_width, PrepareOne&& prepare_one,
                     SubmitOne&& submit_one, WaitOne&& wait_one,
                     IsOverload&& is_transient_overload) {
    if (count == 0) { return; }
    const std::size_t width = std::min(count, std::max<std::size_t>(1, max_width));
    std::atomic<bool> aborted{false};
    if (width <= 1) {
        for (std::size_t i = 0; i < count; ++i) {
            prepare_one(i, aborted);
            submit_one(i, false, aborted);
            wait_one(i, false, aborted);
        }
        return;
    }

    struct JoinGuard {
        std::vector<std::thread>& threads;
        ~JoinGuard() {
            for (std::thread& t : threads) {
                if (t.joinable()) { t.join(); }
            }
        }
    };

    std::vector<bool> prepared(count, false);
    std::vector<std::size_t> to_prepare;
    to_prepare.reserve(width);

    for (std::size_t base = 0; base < count;) {
        const std::size_t chunk = std::min(width, count - base);

        // Phase 0: prepare any unprepared items in [base, base + chunk) before submitting.
        to_prepare.clear();
        for (std::size_t j = 0; j < chunk; ++j) {
            if (!prepared[base + j]) { to_prepare.push_back(base + j); }
        }
        if (to_prepare.size() == 1) {
            prepare_one(to_prepare[0], aborted);
            prepared[to_prepare[0]] = true;
        } else if (to_prepare.size() > 1) {
            std::atomic<std::size_t> next_prep{0};
            std::mutex prep_mutex;
            std::exception_ptr prep_error;
            std::size_t prep_error_index = count;
            const auto prep_loop         = [&] {
                while (!aborted.load(std::memory_order_acquire)) {
                    const std::size_t pos = next_prep.fetch_add(1, std::memory_order_relaxed);
                    if (pos >= to_prepare.size()) { break; }
                    const std::size_t idx = to_prepare[pos];
                    try {
                        prepare_one(idx, aborted);
                    } catch (...) {
                        std::exception_ptr current = std::current_exception();
                        {
                            std::lock_guard lock(prep_mutex);
                            if (!prep_error || idx < prep_error_index) {
                                prep_error       = std::move(current);
                                prep_error_index = idx;
                            }
                        }
                        aborted.store(true, std::memory_order_release);
                        break;
                    }
                }
            };
            std::vector<std::thread> prep_threads;
            prep_threads.reserve(to_prepare.size() - 1);
            {
                JoinGuard guard{prep_threads};
                for (std::size_t w = 1; w < to_prepare.size(); ++w) {
                    try {
                        prep_threads.emplace_back(prep_loop);
                    } catch (...) { break; }
                }
                prep_loop();
            }
            if (prep_error) { std::rethrow_exception(prep_error); }
            for (const std::size_t idx : to_prepare) { prepared[idx] = true; }
        }

        // Phase 1: submit [base, base + chunk) strictly on the caller thread in index order.
        std::size_t submitted = 0;
        std::exception_ptr submit_error;
        for (std::size_t j = 0; j < chunk; ++j) {
            const std::size_t idx = base + j;
            const bool is_extra   = (j > 0);
            try {
                submit_one(idx, is_extra, aborted);
                ++submitted;
            } catch (...) {
                std::exception_ptr current = std::current_exception();
                if (is_extra && is_transient_overload(current)) {
                    // The item may have consumed its prepared payload before throwing 429;
                    // re-prepare it cleanly on the next wave while preserving later items.
                    prepared[idx] = false;
                    break;
                }
                submit_error = std::move(current);
                aborted.store(true, std::memory_order_release);
                break;
            }
        }
        if (submitted == 0) { std::rethrow_exception(submit_error); }

        // Phase 2: wait concurrently for all submitted items [base, base + submitted).
        std::exception_ptr wait_error;
        std::size_t wait_error_index = count;
        if (submitted == 1) {
            try {
                wait_one(base, false, aborted);
            } catch (...) {
                if (!submit_error) { wait_error = std::current_exception(); }
            }
        } else {
            std::atomic<std::size_t> next_wait{0};
            std::mutex wait_mutex;
            const auto wait_loop = [&] {
                while (true) {
                    const std::size_t j = next_wait.fetch_add(1, std::memory_order_relaxed);
                    if (j >= submitted) { break; }
                    const std::size_t idx = base + j;
                    try {
                        wait_one(idx, j > 0, aborted);
                    } catch (...) {
                        if (!submit_error) {
                            std::exception_ptr current = std::current_exception();
                            {
                                std::lock_guard lock(wait_mutex);
                                if (!wait_error || idx < wait_error_index) {
                                    wait_error       = std::move(current);
                                    wait_error_index = idx;
                                }
                            }
                            aborted.store(true, std::memory_order_release);
                        }
                    }
                }
            };
            std::vector<std::thread> wait_threads;
            wait_threads.reserve(submitted - 1);
            {
                JoinGuard guard{wait_threads};
                for (std::size_t w = 1; w < submitted; ++w) {
                    try {
                        wait_threads.emplace_back(wait_loop);
                    } catch (...) { break; }
                }
                wait_loop();
            }
        }

        if (submit_error) { std::rethrow_exception(submit_error); }
        if (wait_error) { std::rethrow_exception(wait_error); }
        base += submitted;
    }
}

template <class SubmitOne, class WaitOne, class IsOverload>
void run_branch_wave(std::size_t count, std::size_t max_width, SubmitOne&& submit_one,
                     WaitOne&& wait_one, IsOverload&& is_transient_overload) {
    run_branch_wave(
        count, max_width, [](std::size_t, const std::atomic<bool>&) {},
        std::forward<SubmitOne>(submit_one), std::forward<WaitOne>(wait_one),
        std::forward<IsOverload>(is_transient_overload));
}

} // namespace ninfer::serve
