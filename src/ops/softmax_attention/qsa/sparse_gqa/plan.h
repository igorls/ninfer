#pragma once

#include "ops/softmax_attention/qsa/sparse_gqa/arguments.h"
#include "ninfer/ops/qsa.h"

namespace ninfer::ops::detail::qsa {

// Slabs bound grid.x. Scratch and output indexing stay global.
inline constexpr int kSparseGqaSlab              = 1 << 24;
inline constexpr int kSparseGqaPackedSkewQueries = 32;
// Decode and verification windows up to this many queries (8 lanes x 6 columns) take the
// one-query plan. FP16 probabilities depend on each partition's maximum, so a column's
// partitions, tile rows and softmax schedule must not change with the number of columns
// that share the launch (fork width-independence contract).
inline constexpr int kSparseGqaWidthIndependentQueries = 48;
// Prefill launches from this many queries take one plan, that of a launch too wide to split, for
// the same reason: a prompt's chunking must not change its columns (fork chunk-invariance
// contract). Narrower launches above the decode bound keep the cost model; they lie inside the
// small-chunk routes that the contract already excludes.
inline constexpr int kSparseGqaChunkIndependentQueries = 256;
// Sequence frames of the 16Q/2KV packages pass the bucket of the configured context limit, not
// of the prompt, so that a chunk boundary cannot select another plan. For that geometry no plan
// above K2 may depend on the bucket either: the same prompt must compute the same columns at
// every --max-context (fork capacity-independence contract). Launches up to the decode bound take
// the one-query plan and wider ones the L2-regime cost model, whatever the bucket; K2 keeps its
// prefix instance. The bucket still sizes the launch domain and the workspace.

std::int64_t sparse_gqa_direct_queries(int query_heads, int kv_heads, int sms);
enum class SparseGqaInstance { Mma, FullPrefix, Grouped };

struct SparseGqaPlan {
    int key_rows, splits;
    SparseGqaInstance instance;
    bool partial;
    int natural_splits  = 0; // Optional partition count for naturally aligned cache loads.
    int min_split_tiles = 1;
    bool direct_single  = false;
    bool delay_softmax  = false;
    bool merge_node     = false;
    bool reuse_buffer   = false;
};

SparseGqaPlan select_sparse_gqa_plan(KvCacheStorage storage, int tokens, int batch, int query_heads,
                                     int kv_heads, ContextBucket bucket, int sms);

// Packed windows are selected per contiguous run of short segments.
struct SparseGqaPackedWindows {
    static constexpr int kLongSegment = 128;
    int short_width;
    int long_width = short_width;

    [[nodiscard]] int limit(int tokens, int segments) const {
        return tokens >= std::int64_t(segments) * kLongSegment ? long_width : short_width;
    }
};

int sparse_gqa_long_direct_tokens(ContextBucket bucket);
SparseGqaPackedWindows sparse_gqa_packed_windows(KvCacheStorage storage, int query_heads,
                                                 int kv_heads, ContextBucket bucket,
                                                 bool peeled_run = false);
SparseGqaPlan select_sparse_gqa_packed_window_plan(KvCacheStorage storage, int width,
                                                   int total_tokens, int segments, int query_heads,
                                                   int kv_heads, ContextBucket bucket, int sms);

enum class SparseGqaKernel { Sequence, Columns16, Columns32, Columns32Wide, CompactLateSoftmax };

struct SparseGqaLaunchPlan {
    SparseGqaLoad load;
    bool vector_cache;
    int splits;
    SparseGqaKernel kernel = SparseGqaKernel::Sequence;
};

SparseGqaLaunchPlan select_sparse_gqa_launch(KvCacheStorage storage, int query_heads, int kv_heads,
                                             ContextBucket bucket, SparseGqaPlan plan, int queries,
                                             int batch, int sms, bool vector_cache);

struct SparseGqaWorkspace {
    Tensor numerator, maximum, sum;
};

template <class Arguments>
void launch_sparse_gqa_instance(Arguments arguments, KvCacheStorage storage, int query_heads,
                                int kv_heads, SparseGqaPlan plan, SparseGqaLaunchPlan launch,
                                int queries, CudaExecutionView execution);

void launch_sparse_gqa(const Tensor& query, const Tensor& gate,
                       const ConstPagedKVBatchLayerView& cache, const QsaBatchView& batch,
                       const QsaBlockSelection& selected, ContextBucket bucket, SparseGqaPlan plan,
                       const SparseGqaWorkspace& scratch, Tensor& out, CudaExecutionView execution,
                       const Tensor* token_to_seq = nullptr, std::int64_t window_begin = 0,
                       int window_queries = 0);

} // namespace ninfer::ops::detail::qsa
