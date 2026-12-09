#pragma once

#include "models/gemma_embedding2/program.h"
#include "ninfer/observability/snapshot.h"
#include "ninfer/types.h"
#include "runtime/executor/measurement.h"
#include "runtime/observability/snapshot.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// Lightweight instance wrapper for encoder-only embedding models: holds immutable definition,
// tokenizer frontend, and bucketed CUDA-Graph program with zero KV/Session/Scheduler state.
template <class Types>
struct EmbeddingInstance {
    using ModelContract = Types;

    const std::shared_ptr<const typename Types::ModelDefinition> definition;
    typename Types::Frontend frontend;
    std::unique_ptr<typename Types::Program> program;
    RankDescriptor rank_descriptor;
    std::vector<RankMemoryBudget> rank_budgets;
    std::string artifact_id_hex_str;

    EmbeddingInstance(std::shared_ptr<const typename Types::ModelDefinition> def,
                      typename Types::Frontend fe,
                      std::unique_ptr<typename Types::Program> prog,
                      RankDescriptor rank_desc, std::vector<RankMemoryBudget> budgets,
                      std::string artifact_hex = {})
        : definition(std::move(def)), frontend(std::move(fe)), program(std::move(prog)),
          rank_descriptor(std::move(rank_desc)), rank_budgets(std::move(budgets)),
          artifact_id_hex_str(std::move(artifact_hex)) {}

    ~EmbeddingInstance() {
        try {
            if (program) {
                program->bind_to_current_thread();
                program->synchronize();
            }
        } catch (...) {}
        program.reset();
    }

    EmbeddingInstance(const EmbeddingInstance&)            = delete;
    EmbeddingInstance& operator=(const EmbeddingInstance&) = delete;

    [[nodiscard]] const std::string& artifact_id_hex() const noexcept {
        return artifact_id_hex_str;
    }

    [[nodiscard]] std::optional<PhysicalMemorySample> sample_physical_memory_now() const {
        if constexpr (requires { program->device().device(); }) {
            return sample_physical_memory(program->device().device());
        } else {
            return std::nullopt;
        }
    }
};

template <class T>
struct IsEmbeddingInstance : std::false_type {};

template <class Types>
struct IsEmbeddingInstance<EmbeddingInstance<Types>> : std::true_type {};

template <class T>
inline constexpr bool kIsEmbeddingInstance = IsEmbeddingInstance<std::remove_cvref_t<T>>::value;

// Concurrent embedding execution core:
// - Zero-wait idle fast path (dispatches immediately when idle, zero artificial coalescing sleep).
// - Natural micro-batch coalescing under concurrent load up to (max_batch_tokens, max_batch_seqs).
// - Splits large multi-document requests cleanly across micro-batches while preserving exact order.
// - Routes oversized single sequences (> max_batch_tokens, <= max_context) solo to the eager path.
// - Caller-side tokenization in parallel; cancellation checks before queueing, while queued, and
//   between micro-batches.
template <class Instance>
class EmbeddingCore {
public:
    static constexpr EnginePurpose purpose = EnginePurpose::Embedding;

    using Clock = std::chrono::steady_clock;

    EmbeddingCore(Instance& instance, const EngineOptions& options)
        : instance_(instance),
          max_batch_tokens_(options.embedding.max_batch_tokens),
          max_batch_seqs_(
              std::min(options.embedding.max_batch_tokens, options.embedding.max_batch_seqs)),
          on_fatal_error_(options.on_fatal_error) {
        if (max_batch_tokens_ == 0 || max_batch_seqs_ == 0) {
            throw std::invalid_argument(
                "EmbeddingCore requires positive max_batch_tokens and max_batch_seqs");
        }

        std::promise<void> startup;
        std::future<void> started = startup.get_future();
        worker_                   = std::thread([this, startup = std::move(startup)]() mutable {
            try {
                instance_.program->bind_to_current_thread();
                publish(/*force_physical_sample=*/true);
                startup.set_value();
            } catch (...) {
                startup.set_exception(std::current_exception());
                return;
            }
            worker_loop();
        });
        try {
            started.get();
        } catch (...) {
            if (worker_.joinable()) { worker_.join(); }
            throw;
        }
    }

    ~EmbeddingCore() noexcept {
        request_stop();
        if (worker_.joinable()) { worker_.join(); }
    }

    EmbeddingCore(const EmbeddingCore&)            = delete;
    EmbeddingCore& operator=(const EmbeddingCore&) = delete;

    void request_stop() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
    }

    [[nodiscard]] bool is_available() const {
        std::lock_guard lock(queue_mutex_);
        return !stopping_ && !failed_;
    }

    [[nodiscard]] EmbeddingResult embed(EmbeddingRequest request,
                                        const CancellationView& cancellation = {}) {
        const auto t_start = Clock::now();
        if (cancellation.requested()) {
            throw RequestError(RequestErrorKind::Cancelled, "embedding request cancelled");
        }
        if (!is_available()) {
            throw RequestError(RequestErrorKind::Unavailable, "embedding engine is unavailable");
        }

        // Tokenize and validate on the caller thread so concurrent callers run in parallel.
        auto prepared      = instance_.frontend.prepare(request);
        const auto t_token = Clock::now();
        if (cancellation.requested()) {
            throw RequestError(RequestErrorKind::Cancelled, "embedding request cancelled");
        }

        auto pending              = std::make_shared<PendingRequest>();
        pending->sequences        = std::move(prepared.sequences);
        pending->input_tokens     = std::move(prepared.input_tokens);
        pending->total_tokens     = prepared.total_tokens;
        pending->dimensions       = prepared.dimensions;
        pending->normalize        = prepared.normalize;
        pending->embeddings.resize(pending->sequences.size() *
                                   static_cast<std::size_t>(pending->dimensions));
        pending->started_at       = t_start;
        pending->enqueued_at      = t_token;
        pending->tokenize_seconds = std::chrono::duration<double>(t_token - t_start).count();

        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                throw RequestError(RequestErrorKind::Unavailable,
                                   "embedding engine is unavailable");
            }
            ++stats_submitted_;
            queue_.push_back(pending);
        }
        queue_cv_.notify_one();

        // Wait for completion while polling cancellation cleanly (never invoking caller's
        // CancellationView from the worker thread).
        for (;;) {
            std::unique_lock req_lock(pending->mutex);
            if (pending->done) { break; }
            pending->cv.wait_for(req_lock, std::chrono::milliseconds(5),
                                 [&] { return pending->done; });
            if (pending->done) { break; }
            req_lock.unlock();

            bool cancel_now = false;
            try {
                cancel_now = cancellation.requested();
            } catch (...) {
                pending->cancelled.store(true, std::memory_order_release);
                cancel_queued_if_unstarted(pending);
                throw;
            }
            if (cancel_now) {
                pending->cancelled.store(true, std::memory_order_release);
                cancel_queued_if_unstarted(pending);
                throw RequestError(RequestErrorKind::Cancelled, "embedding request cancelled");
            }
        }

        if (pending->error) { std::rethrow_exception(pending->error); }
        return std::move(pending->result);
    }

    [[nodiscard]] std::optional<EngineSnapshot> try_snapshot(SnapshotOptions options = {}) const {
        std::unique_lock lock(stats_mutex_, std::try_to_lock);
        if (!lock.owns_lock()) { return std::nullopt; }
        auto result = published_snapshot_;
        if (options.include_requests) { result.requests.emplace(); }
        return result;
    }

    [[nodiscard]] EngineSnapshot snapshot(SnapshotOptions options = {}) const {
        std::lock_guard lock(stats_mutex_);
        auto result = published_snapshot_;
        if (options.include_requests) { result.requests.emplace(); }
        return result;
    }

    [[nodiscard]] EngineSnapshot measure(MeasurementCommand command) {
        auto req     = std::make_unique<MeasurementRequest>();
        req->command = command;
        auto fut     = req->completion.get_future();
        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                throw std::runtime_error("embedding engine is unavailable");
            }
            measurement_queue_.push_back(std::move(req));
        }
        queue_cv_.notify_one();
        return fut.get();
    }

private:
    struct PendingRequest {
        std::vector<std::vector<TokenId>> sequences;
        std::vector<std::uint32_t> input_tokens;
        std::uint64_t total_tokens = 0;
        std::uint32_t dimensions   = 0;
        bool normalize             = true;
        std::vector<float> embeddings;

        std::size_t next_index     = 0; // next sequence to pack
        std::size_t completed_seqs = 0; // sequences finished by GPU
        std::uint32_t batches      = 0;
        bool in_flight             = false;

        Clock::time_point started_at{};
        Clock::time_point enqueued_at{};
        Clock::time_point first_exec_at{};
        bool has_first_exec        = false;
        double tokenize_seconds    = 0.0;
        std::uint64_t execute_ns   = 0;

        std::atomic<bool> cancelled{false};
        std::mutex mutex;
        std::condition_variable cv;
        bool done = false;
        EmbeddingResult result;
        std::exception_ptr error;
    };

    struct BatchItem {
        std::shared_ptr<PendingRequest> request;
        std::size_t sequence_index = 0;
    };

    struct MeasurementRequest {
        MeasurementCommand command{};
        std::promise<EngineSnapshot> completion;
    };

    void cancel_queued_if_unstarted(const std::shared_ptr<PendingRequest>& pending) {
        bool removed = false;
        {
            std::lock_guard lock(queue_mutex_);
            if (!pending->in_flight) {
                const auto it = std::find(queue_.begin(), queue_.end(), pending);
                if (it != queue_.end()) {
                    queue_.erase(it);
                    removed = true;
                    ++stats_cancelled_;
                }
            }
        }
        if (removed) {
            {
                std::lock_guard req_lock(pending->mutex);
                pending->done = true;
            }
            pending->cv.notify_all();
        }
    }

    bool mark_error(const std::shared_ptr<PendingRequest>& req,
                    std::exception_ptr error) noexcept {
        std::lock_guard req_lock(req->mutex);
        if (req->done) { return false; }
        req->error = std::move(error);
        req->done  = true;
        return true;
    }

    bool complete_with_error(const std::shared_ptr<PendingRequest>& req,
                             std::exception_ptr error) noexcept {
        const bool transitioned = mark_error(req, std::move(error));
        req->cv.notify_all();
        return transitioned;
    }

    std::uint64_t fail_all_pending(std::exception_ptr error,
                                   std::vector<std::shared_ptr<PendingRequest>>* deferred_notify =
                                       nullptr) noexcept {
        std::deque<std::shared_ptr<PendingRequest>> remaining;
        std::deque<std::unique_ptr<MeasurementRequest>> remaining_meas;
        {
            std::lock_guard lock(queue_mutex_);
            remaining.swap(queue_);
            remaining_meas.swap(measurement_queue_);
        }
        std::uint64_t newly_failed = 0;
        for (const auto& req : remaining) {
            if (deferred_notify) {
                if (mark_error(req, error)) {
                    ++newly_failed;
                    deferred_notify->push_back(req);
                }
            } else if (complete_with_error(req, error)) {
                ++newly_failed;
            }
        }
        for (auto& m : remaining_meas) {
            try {
                m->completion.set_exception(error);
            } catch (...) {}
        }
        return newly_failed;
    }

    void publish(bool force_physical_sample = false) {
        const auto now_ns = observation_time_ns();
        EngineStatus status;
        std::uint64_t submitted = 0, completed = 0, cancelled = 0, failed = 0, tokens = 0;
        std::uint32_t waiting = 0, running = 0;
        {
            std::lock_guard lock(queue_mutex_);
            status    = stopping_ ? EngineStatus::Stopping
                        : failed_ ? EngineStatus::Failed
                                  : EngineStatus::Ready;
            submitted = stats_submitted_;
            completed = stats_completed_;
            cancelled = stats_cancelled_;
            failed    = stats_failed_;
            tokens    = stats_tokens_;
            waiting   = static_cast<std::uint32_t>(queue_.size());
            running   = active_requests_;
        }

        if (force_physical_sample || !last_physical_sample_ ||
            now_ns >= last_physical_sample_ns_ + kResourceSamplePeriodNs) {
            last_physical_sample_    = instance_.sample_physical_memory_now();
            last_physical_sample_ns_ = now_ns;
        }

        RankSnapshot rank{};
        rank.hardware                              = instance_.rank_descriptor.hardware;
        rank.rank                                  = instance_.rank_descriptor.rank;
        rank.node                                  = instance_.rank_descriptor.node;
        rank.stamp                                 = {snapshot_seq_ + 1U, now_ns};
        rank.received_ns                           = now_ns;
        rank.memory.allocations.device_weights_bytes   = instance_.program->device_weight_bytes();
        rank.memory.allocations.workspace_device_bytes = instance_.program->workspace_device_bytes();
        rank.memory.allocations.io_pinned_bytes        = instance_.program->io_pinned_bytes();
        rank.memory.workspace.required_peak_bytes      = instance_.program->workspace_device_bytes();
        rank.memory.workspace.measurement_peak_bytes   = instance_.program->peak_workspace_bytes();
        rank.compute_paths[static_cast<std::size_t>(ExecutionPath::Eager)] =
            instance_.program->eager_launches();
        rank.compute_paths[static_cast<std::size_t>(ExecutionPath::Graph)] =
            instance_.program->graph_launches();
        rank.physical_memory = last_physical_sample_;

        std::lock_guard lock(stats_mutex_);
        ++snapshot_seq_;
        published_snapshot_.stamp                        = {snapshot_seq_, now_ns};
        published_snapshot_.status                       = status;
        published_snapshot_.runtime.requests.submitted   = submitted;
        published_snapshot_.runtime.requests.completed   = completed;
        published_snapshot_.runtime.requests.cancelled   = cancelled;
        published_snapshot_.runtime.requests.failed      = failed;
        published_snapshot_.runtime.prompt_tokens        = tokens;
        published_snapshot_.runtime.waiting_requests     = waiting;
        published_snapshot_.runtime.running_requests     = running;
        published_snapshot_.ranks                        = {std::move(rank)};
    }

    void process_measurement(MeasurementRequest& req) noexcept {
        try {
            if (req.command.action == MeasurementAction::Begin ||
                req.command.action == MeasurementAction::Reset) {
                instance_.program->reset_peak_workspace_bytes();
            }
            instance_.program->synchronize();
            publish(/*force_physical_sample=*/true);
            req.completion.set_value(snapshot());
        } catch (...) {
            req.completion.set_exception(std::current_exception());
        }
    }

    // Packs the next micro-batch from `queue_` while holding `queue_mutex_`.
    // Preserves FIFO order, coalesces concurrent requests up to (max_batch_tokens_, max_batch_seqs_),
    // splits large multi-doc requests across batches, and isolates oversized single docs solo.
    std::vector<BatchItem> pack_next_batch_locked() {
        // Prune cancelled unstarted/remaining requests at queue head or anywhere in queue.
        for (auto it = queue_.begin(); it != queue_.end();) {
            if ((*it)->cancelled.load(std::memory_order_acquire)) {
                auto cancelled_req = *it;
                it                 = queue_.erase(it);
                ++stats_cancelled_;
                complete_with_error(
                    cancelled_req,
                    std::make_exception_ptr(RequestError(RequestErrorKind::Cancelled,
                                                         "embedding request cancelled")));
            } else {
                ++it;
            }
        }

        std::vector<BatchItem> batch;
        std::uint64_t batch_tokens = 0;
        std::uint32_t batch_seqs   = 0;

        while (!queue_.empty()) {
            auto& req = queue_.front();
            if (req->next_index >= req->sequences.size()) {
                queue_.pop_front();
                continue;
            }

            const std::size_t seq_len = req->sequences[req->next_index].size();
            if (seq_len > max_batch_tokens_) {
                // Oversized single document (<= max_context): must execute solo on the eager path.
                if (batch.empty()) {
                    req->in_flight = true;
                    batch.push_back({req, req->next_index++});
                    if (req->next_index >= req->sequences.size()) {
                        queue_.pop_front();
                    }
                }
                break;
            }

            if (batch_tokens + seq_len > max_batch_tokens_ || batch_seqs + 1U > max_batch_seqs_) {
                break;
            }

            req->in_flight = true;
            batch.push_back({req, req->next_index++});
            batch_tokens += seq_len;
            ++batch_seqs;

            if (req->next_index >= req->sequences.size()) {
                queue_.pop_front();
            }
        }
        return batch;
    }

    void worker_loop() noexcept {
        for (;;) {
            std::vector<BatchItem> batch;
            std::unique_ptr<MeasurementRequest> measurement;
            {
                std::unique_lock lock(queue_mutex_);
                queue_cv_.wait(lock, [&] {
                    return stopping_ || !queue_.empty() || !measurement_queue_.empty();
                });

                if (stopping_) {
                    lock.unlock();
                    fail_all_pending(std::make_exception_ptr(
                        RequestError(RequestErrorKind::Unavailable,
                                     "embedding engine is shutting down")));
                    publish(/*force_physical_sample=*/true);
                    return;
                }

                if (!measurement_queue_.empty()) {
                    measurement = std::move(measurement_queue_.front());
                    measurement_queue_.pop_front();
                } else {
                    batch = pack_next_batch_locked();
                    // Count unique active requests participating in this batch.
                    std::uint32_t active = 0;
                    const PendingRequest* last = nullptr;
                    for (const auto& item : batch) {
                        if (item.request.get() != last) {
                            ++active;
                            last = item.request.get();
                        }
                    }
                    active_requests_ = active;
                }
            }

            if (measurement) {
                process_measurement(*measurement);
                continue;
            }
            if (batch.empty()) { continue; }

            // Build non-owning sequence spans pointing directly into each request's storage.
            std::vector<models::gemma_embedding2::EmbeddingBatchSequence> seq_views;
            seq_views.reserve(batch.size());
            for (const auto& item : batch) {
                auto& req = *item.request;
                seq_views.push_back({
                    std::span<const TokenId>(req.sequences[item.sequence_index]),
                    req.dimensions,
                    req.normalize,
                    req.embeddings.data() +
                        item.sequence_index * static_cast<std::size_t>(req.dimensions),
                });
            }

            const auto t_exec_start = Clock::now();
            std::exception_ptr exec_error;
            try {
                (void)instance_.program->execute_batch(seq_views);
            } catch (...) {
                exec_error = std::current_exception();
            }
            const auto t_exec_end = Clock::now();
            const auto exec_ns =
                static_cast<std::uint64_t>(std::max<std::int64_t>(
                    0, std::chrono::duration_cast<std::chrono::nanoseconds>(t_exec_end -
                                                                            t_exec_start)
                           .count()));

            if (exec_error) {
                std::string error_text = "embedding execution failed";
                try {
                    std::rethrow_exception(exec_error);
                } catch (const std::exception& e) {
                    error_text = e.what();
                } catch (...) {}

                {
                    std::lock_guard lock(queue_mutex_);
                    failed_          = true;
                    active_requests_ = 0;
                }
                std::vector<std::shared_ptr<PendingRequest>> to_notify;
                to_notify.reserve(batch.size());
                std::uint64_t failed_requests = 0;
                for (const auto& item : batch) {
                    if (mark_error(item.request, exec_error)) {
                        ++failed_requests;
                        to_notify.push_back(item.request);
                    }
                }
                failed_requests += fail_all_pending(exec_error, &to_notify);
                {
                    std::lock_guard lock(queue_mutex_);
                    stats_failed_ += failed_requests;
                }
                publish(/*force_physical_sample=*/true);
                for (const auto& req : to_notify) { req->cv.notify_all(); }
                if (on_fatal_error_) {
                    try {
                        on_fatal_error_(exec_error, error_text);
                    } catch (...) {}
                }
                return;
            }

            // Commit completed sequences per participating request (preserving request order).
            std::vector<std::pair<std::shared_ptr<PendingRequest>, std::size_t>> touched;
            for (const auto& item : batch) {
                if (!touched.empty() && touched.back().first.get() == item.request.get()) {
                    ++touched.back().second;
                } else {
                    touched.emplace_back(item.request, std::size_t{1});
                }
            }

            {
                std::lock_guard lock(queue_mutex_);
                active_requests_ = 0;
                for (auto& [req, count] : touched) {
                    req->in_flight = false;
                    if (!req->has_first_exec) {
                        req->first_exec_at  = t_exec_start;
                        req->has_first_exec = true;
                    }
                    req->batches += 1U;
                    req->execute_ns += exec_ns;
                    req->completed_seqs += count;

                    if (req->cancelled.load(std::memory_order_acquire)) {
                        const auto it = std::find(queue_.begin(), queue_.end(), req);
                        if (it != queue_.end()) { queue_.erase(it); }
                        ++stats_cancelled_;
                        complete_with_error(
                            req,
                            std::make_exception_ptr(RequestError(RequestErrorKind::Cancelled,
                                                                 "embedding request cancelled")));
                    } else if (req->completed_seqs == req->sequences.size()) {
                        EmbeddingResult res;
                        res.embeddings   = std::move(req->embeddings);
                        res.dimensions   = req->dimensions;
                        res.input_tokens = std::move(req->input_tokens);
                        res.total_tokens = req->total_tokens;
                        res.batches      = req->batches;
                        res.timings.tokenize_seconds = req->tokenize_seconds;
                        res.timings.queue_seconds =
                            std::max(0.0, std::chrono::duration<double>(req->first_exec_at -
                                                                        req->enqueued_at)
                                              .count());
                        res.timings.execute_seconds =
                            static_cast<double>(req->execute_ns) * 1.0e-9;
                        res.timings.total_seconds =
                            std::max(0.0, std::chrono::duration<double>(t_exec_end -
                                                                        req->started_at)
                                              .count());

                        ++stats_completed_;
                        stats_tokens_ += res.total_tokens;

                        {
                            std::lock_guard req_lock(req->mutex);
                            req->result = std::move(res);
                            req->done   = true;
                        }
                        req->cv.notify_all();
                    }
                }
            }

            publish(/*force_physical_sample=*/false);
        }
    }

    Instance& instance_;
    std::uint32_t max_batch_tokens_ = 0;
    std::uint32_t max_batch_seqs_   = 0;
    std::function<void(std::exception_ptr, const std::string&)> on_fatal_error_;

    mutable std::mutex stats_mutex_;
    EngineSnapshot published_snapshot_;
    std::uint64_t snapshot_seq_            = 0;
    std::uint64_t last_physical_sample_ns_ = 0;
    std::optional<PhysicalMemorySample> last_physical_sample_;

    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<PendingRequest>> queue_;
    std::deque<std::unique_ptr<MeasurementRequest>> measurement_queue_;
    std::uint64_t stats_submitted_ = 0;
    std::uint64_t stats_completed_ = 0;
    std::uint64_t stats_cancelled_ = 0;
    std::uint64_t stats_failed_    = 0;
    std::uint64_t stats_tokens_    = 0;
    std::uint32_t active_requests_ = 0;
    bool stopping_                 = false;
    bool failed_                   = false;
    std::thread worker_;
};

} // namespace ninfer::runtime
