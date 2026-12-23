#include "core/buffer.h"
#include "core/device.h"
#include "ninfer/ops/grouped_attention.h"

#if NINFER_BACKEND_CUDA
#include <cuda_fp16.h>
#endif
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace ninfer;

namespace {
using Word      = std::uint16_t;
constexpr int d = 128, q = 4096, width = 8704, kv = 256;

Word bits(float f) {
    const auto u = std::bit_cast<std::uint32_t>(f);
    return Word((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

float value(Word w) { return std::bit_cast<float>(std::uint32_t(w) << 16); }

float rounded(double x) { return value(bits(static_cast<float>(x))); }

Word fp16_bits_from_f32(float f) {
#if NINFER_BACKEND_CUDA
    return std::bit_cast<Word>(__float2half_rn(f));
#else
    const auto u          = std::bit_cast<std::uint32_t>(f);
    const std::uint32_t s = (u >> 16) & 0x8000u;
    const std::uint32_t a = u & 0x7fffffffu;
    if (a >= 0x47800000u) {
        if (a > 0x7f800000u) return static_cast<Word>(s | 0x7e00u);
        return static_cast<Word>(s | 0x7c00u);
    }
    if (a < 0x38800000u) {
        if (a < 0x33000000u) return static_cast<Word>(s);
        const std::uint32_t exp   = a >> 23;
        const std::uint32_t mant  = (a & 0x007fffffu) | 0x00800000u;
        const std::uint32_t shift = 126u - exp;
        const std::uint32_t half  = 1u << (shift - 1u);
        const std::uint32_t rem   = mant & ((1u << shift) - 1u);
        std::uint32_t r           = mant >> shift;
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return static_cast<Word>(s | r);
    }
    const std::uint32_t exp  = (a >> 23) - 112u;
    const std::uint32_t mant = a & 0x007fffffu;
    const std::uint32_t r    = mant + 0x00000fffu + ((mant >> 13) & 1u);
    return static_cast<Word>(s | ((exp << 10) + (r >> 13)));
#endif
}

float fp16_bits_to_f32(Word w) {
#if NINFER_BACKEND_CUDA
    return __half2float(std::bit_cast<__half>(w));
#else
    const std::uint32_t s    = static_cast<std::uint32_t>(w & 0x8000u) << 16;
    const std::uint32_t exp  = (w >> 10) & 0x1fu;
    const std::uint32_t mant = w & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(s);
        const float mag = static_cast<float>(mant) * 5.9604644775390625e-8f;
        return s ? -mag : mag;
    }
    if (exp == 31u) return std::bit_cast<float>(s | 0x7f800000u | (mant << 13));
    return std::bit_cast<float>(s | ((exp + 112u) << 23) | (mant << 13));
#endif
}

template <typename T>
DeviceBuffer upload(Device device, const std::vector<T>& host) {
    DeviceBuffer result(device, host.size() * sizeof(T));
    result.copy_from_host(host.data(), result.size());
    return result;
}

// Scalar reference uses the represented BF16 input words and double reductions.
// The reference never reads the normalized device projections or updated KV.
void normalize(Word* x, int p, bool rotate) {
    for (int h = 0; h < 34; ++h, x += d) {
        double sum = 0;
        for (int i = 0; i < d; ++i) sum += double(value(x[i])) * value(x[i]);
        const auto inv = 1.0 / std::sqrt(sum / d + 1.e-5);
        for (int i = 0; i < d; ++i) {
            x[i] = bits(float(value(x[i]) * inv));
            if (h < 32) x[i] = bits(value(x[i]) * 3.87f);
        }
        if (!rotate) continue;
        for (int i = 0; i < d / 2; ++i) {
            const float angle = p * (1.f / std::pow(500000.f, float(i) / 64));
            const auto c = rounded(std::cos(angle)), s = rounded(std::sin(angle));
            const auto a = value(x[i]), b = value(x[i + 64]);
            x[i]      = bits(rounded(a * c) - rounded(b * s));
            x[i + 64] = bits(rounded(a * s) + rounded(b * c));
        }
    }
}

void exercise(DeviceContext& context, bool sliding, int count, int past, bool defer) {
    constexpr int window = 2048;
    auto device          = context.device();
    auto cuda            = context.execution_view();
    std::mt19937 gen(91);
    std::uniform_real_distribution<float> uniform(-.75f, .75f);
    const auto randomize = [&](std::vector<Word>& v) {
        for (auto& word : v) word = bits(uniform(gen));
    };
    std::vector<Word> x(width * count), y(q * count);
    randomize(x);
    // Values near the FP16 subnormal boundary must round before attention,
    // including when the key and value are still inside the current chunk.
    x[q + kv]     = bits(0x1.4p-25f);
    x[q + kv + 1] = bits(-0x1.0p-26f);
    auto dx = upload(device, x), dy = upload(device, y);
    Tensor input(dx.span(), DType::BF16, {width, count}), out(dy.span(), DType::BF16, {q, count});
    std::vector<int> pos(count);
    for (int i = 0; i < count; ++i) {
        pos[i] = past + i;
        normalize(x.data() + i * width, pos[i], sliding);
        for (int j = 0; j < kv; ++j) {
            auto& word = x[i * width + q + kv + j];
            word       = bits(fp16_bits_to_f32(fp16_bits_from_f32(value(word))));
        }
    }
    auto dp = upload(device, pos);
    const std::vector<int> cu{0, count};
    auto dc = upload(device, cu);
    auto di = upload(device, std::vector<int>(count, 0));
    auto dl = upload(device, std::vector<int>{count});
    auto dt = upload(device, std::vector<int>{0});
    const Tensor positions(dp.span(), DType::I32, {count}), lengths(dl.span(), DType::I32, {1});
    const ops::RaggedSequenceView ragged{Tensor(dc.span(), DType::I32, {2}), lengths,
                                         Tensor(di.span(), DType::I32, {count}), cu};
    const ops::GroupedAttentionBatch batch{positions, lengths, count,
                                           count > 16 ? &ragged : nullptr};
    const ops::GroupedAttentionNorm norm{1.e-5f, 3.87f, sliding ? 500000.f : 0.f};
    DeviceBuffer storage(
        device, std::max<std::size_t>(
                    256, batch.ragged ? 0 : ops::grouped_attention_decode_workspace_bytes(count)));
    MemoryArena arena(storage.span());

    // Reverse the physical page order so linear addressing cannot pass.
    const int page  = kPagedKVPageSize;
    const int pages = (past + count + page - 1) / page;
    std::vector<std::int64_t> offsets(sliding ? 1 : pages);
    std::vector<Word> history;
    StateImageBuilder builder;
    const auto layout = plan_cyclic_kv_cache(builder, 1, window, 2, d);
    const auto state  = builder.finish();
    const auto pg =
        plan_kv_page_layout({page, {{DType::BF16, d, 2, 256, 1}, {DType::FP16, d, 2, 256, 1}}});
    if (!sliding)
        for (int i = 0; i < pages; ++i) offsets[i] = (pages - i - 1) * pg.page_bytes;
    history.resize((sliding ? state.image_bytes : pg.page_bytes * pages) / 2);
    randomize(history);
    const auto v_start = sliding ? std::size_t(window * kv) : pg.planes[1].tensor.region.offset / 2;
    const auto v_word  = [&](std::size_t i) {
        return (sliding ? i : i % (pg.page_bytes / 2)) >= v_start;
    };
    auto represented = history;
    for (std::size_t i = 0; i < represented.size(); ++i)
        if (v_word(i)) {
            represented[i] = fp16_bits_from_f32(value(history[i]));
            history[i]     = bits(fp16_bits_to_f32(represented[i]));
        }
    auto ds = upload(device, represented), mapping = upload(device, offsets);
    const Tensor ids(mapping.span(), DType::I64, {int(offsets.size())});
    DeviceBuffer pending(device, 2 * kv * count * sizeof(Word));
    CyclicKVCacheLayerView ring;
    const int accepted = defer ? 2 : count;
    if (sliding) {
        StateImageStorage image(ds.span(), state);
        ring = CyclicKVCacheView(image, layout).layer_view(0, ids);
        Tensor pk, pv;
        if (defer) {
            pk = Tensor(pending.span(), DType::BF16, {d, 2, count, 1});
            pv = Tensor(pending.span().subspan(pk.bytes(), pk.bytes()), DType::BF16,
                        {d, 2, count, 1});
        }
        ops::grouped_sliding_attention(input, batch, norm, ring, out, arena, cuda, pk, pv);
        if (defer) {
            context.synchronize();
            std::vector<Word> interim(history.size());
            ds.copy_to_host(interim.data(), ds.size());
            if (interim != represented)
                throw std::runtime_error("speculative suffix polluted ring");
            auto da = upload(device, std::vector<int>{accepted});
            ops::commit_sliding_kv(pk, pv, positions, Tensor(da.span(), DType::I32, {1}), ring,
                                   cuda);
            context.synchronize();
        }
    } else {
        const PagedRecordView records{ds.span(), ids.view({pages, 1}), page};
        const PagedKVBatchLayerView cache{
            {records, pg.planes[0]}, {records, pg.planes[1]}, {}, {}, d, 2,
            KvCacheStorage::BFloat16};
        ops::grouped_paged_attention(input, batch, norm, cache, Tensor(dt.span(), DType::I32, {1}),
                                     out, arena, cuda);
    }
    context.synchronize();
    dy.copy_to_host(y.data(), dy.size());
    std::vector<Word> normalized(x.size());
    dx.copy_to_host(normalized.data(), dx.size());
    for (int i = 0; i < count; ++i) {
        const auto v = i * width + q + kv;
        if (!std::equal(x.begin() + v, x.begin() + v + kv, normalized.begin() + v))
            throw std::runtime_error("current V differs from a round trip through the cache");
    }
    const auto index = [&](int p, int h, int channel, bool v) -> std::size_t {
        if (sliding)
            return (v ? ring.v : ring.k).field.tensor.region.offset / 2 +
                   (h * window + p % window) * d + channel;
        return offsets[p / page] / 2 + pg.planes[v].tensor.region.offset / 2 +
               (h * page + p % page) * d + channel;
    };
    const auto at = [&](int p, int h, int channel, bool v) {
        return value(p < past ? history[index(p, h, channel, v)]
                              : x[(p - past) * width + q + v * kv + h * d + channel]);
    };
    double error2 = 0, ref2 = 0, worst = 0;
    for (int t = 0; t < count; ++t) {
        if (count > 16 && t != 0 && t != count / 2 && t != count - 1) continue;
        const int end = past + t, begin = sliding ? std::max(0, end - window + 1) : 0;
        for (int h = 0; h < 32; ++h) {
            const auto* head = x.data() + t * width + h * d;
            std::vector<double> logits;
            for (int p = begin; p <= end; ++p) {
                double dot = 0;
                for (int i = 0; i < d; ++i) dot += double(value(head[i])) * at(p, h / 16, i, false);
                logits.push_back(dot / std::sqrt(double(d)));
            }
            const double high = *std::max_element(logits.begin(), logits.end());
            double z          = 0;
            for (auto& l : logits) z += l = std::exp(l - high);
            for (int i = 0; i < d; ++i) {
                double v = 0;
                for (int p = begin; p <= end; ++p) v += logits[p - begin] * at(p, h / 16, i, true);
                const double g        = value(head[q + 2 * kv + i]);
                const double expected = rounded(rounded(v / z) * rounded(1. / (1. + std::exp(-g))));
                const double diff     = value(y[t * q + h * d + i]) - expected;
                worst                 = std::max(worst, std::abs(diff));
                error2 += diff * diff;
                ref2 += expected * expected;
            }
        }
    }
    const double relative = std::sqrt(error2 / ref2);
    std::cout << (sliding ? "sliding" : "global") << " past=" << past << " count=" << count
              << " accepted=" << accepted << " max_abs=" << worst << " rel_l2=" << relative << '\n';
    if (!(relative < .012 && worst < .02)) throw std::runtime_error("attention mismatch");
    std::vector<Word> actual(history.size());
    ds.copy_to_host(actual.data(), ds.size());
    for (int t = 0; t < accepted; ++t)
        for (int v = 0; v < 2; ++v)
            for (int j = 0; j < kv; ++j)
                history[index(past + t, j / d, j % d, v)] = x[t * width + q + v * kv + j];
    for (std::size_t i = 0; i < history.size(); ++i)
        if (!(std::abs(value(history[i]) - (v_word(i)
                                                ? fp16_bits_to_f32(actual[i])
                                                : value(actual[i]))) <= .02f))
            throw std::runtime_error("key/value cache mismatch");
}

// Multi-sequence ragged prefill exercises CTA boundary fallback (where one
// 8-query CTA spans two sequences with different rows/histories/past offsets).
void exercise_ragged_multi(DeviceContext& context, bool sliding, std::size_t arena_bytes = 256) {
    constexpr int window = 2048;
    constexpr int c0 = 13, p0 = 2044, c1 = 21, p1 = 17;
    constexpr int count = c0 + c1;
    auto device         = context.device();
    auto cuda           = context.execution_view();
    std::mt19937 gen(137 + sliding);
    std::uniform_real_distribution<float> uniform(-.75f, .75f);
    const auto randomize = [&](std::vector<Word>& v) {
        for (auto& word : v) word = bits(uniform(gen));
    };
    std::vector<Word> x(width * count), y(q * count);
    randomize(x);
    auto dx = upload(device, x), dy = upload(device, y);
    Tensor input(dx.span(), DType::BF16, {width, count}), out(dy.span(), DType::BF16, {q, count});
    std::vector<int> pos(count), segs(count);
    for (int i = 0; i < c0; ++i) {
        pos[i]  = p0 + i;
        segs[i] = 0;
        normalize(x.data() + i * width, pos[i], sliding);
    }
    for (int i = 0; i < c1; ++i) {
        pos[c0 + i]  = p1 + i;
        segs[c0 + i] = 1;
        normalize(x.data() + (c0 + i) * width, pos[c0 + i], sliding);
    }
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < kv; ++j) {
            auto& word = x[i * width + q + kv + j];
            word       = bits(fp16_bits_to_f32(fp16_bits_from_f32(value(word))));
        }
    auto dp = upload(device, pos);
    const std::vector<int> cu{0, c0, count};
    const std::vector<int> lens{c0, c1};
    auto dc = upload(device, cu), dl = upload(device, lens), ds_idx = upload(device, segs);
    auto dt = upload(device, std::vector<int>{0, 1});
    const Tensor positions(dp.span(), DType::I32, {count}), lengths(dl.span(), DType::I32, {2});
    const ops::RaggedSequenceView ragged{Tensor(dc.span(), DType::I32, {3}), lengths,
                                         Tensor(ds_idx.span(), DType::I32, {count}), cu};
    const ops::GroupedAttentionBatch batch{positions, lengths, count, &ragged};
    const ops::GroupedAttentionNorm norm{1.e-5f, 3.87f, sliding ? 500000.f : 0.f};
    DeviceBuffer storage(device, arena_bytes);
    MemoryArena arena(storage.span());

    const int page       = kPagedKVPageSize;
    const int pages0     = (p0 + c0 + page - 1) / page;
    const int pages1     = (p1 + c1 + page - 1) / page;
    const int pitch      = std::max(pages0, pages1);
    const int total_page = pages0 + pages1;
    std::vector<std::int64_t> offsets(sliding ? 2 : 2 * pitch, 0);
    StateImageBuilder builder;
    const auto layout = plan_cyclic_kv_cache(builder, 1, window, 2, d);
    const auto state  = builder.finish();
    const auto pg =
        plan_kv_page_layout({page, {{DType::BF16, d, 2, 256, 1}, {DType::FP16, d, 2, 256, 1}}});
    if (sliding) {
        offsets[0] = state.image_bytes;
        offsets[1] = 0;
    } else {
        for (int i = 0; i < pages0; ++i) offsets[i] = (total_page - 1 - i) * pg.page_bytes;
        for (int i = 0; i < pages1; ++i)
            offsets[pitch + i] = (total_page - 1 - pages0 - i) * pg.page_bytes;
    }
    const std::size_t buf_words =
        (sliding ? 2 * state.image_bytes : std::size_t(total_page) * pg.page_bytes) / 2;
    std::vector<Word> history(buf_words);
    randomize(history);
    const auto v_start = sliding ? std::size_t(window * kv) : pg.planes[1].tensor.region.offset / 2;
    const auto v_word  = [&](std::size_t i) {
        const auto local = sliding ? i % (state.image_bytes / 2) : i % (pg.page_bytes / 2);
        return local >= v_start;
    };
    auto represented = history;
    for (std::size_t i = 0; i < represented.size(); ++i)
        if (v_word(i)) {
            represented[i] = fp16_bits_from_f32(value(history[i]));
            history[i]     = bits(fp16_bits_to_f32(represented[i]));
        }
    auto ds = upload(device, represented), mapping = upload(device, offsets);
    const Tensor ids = sliding ? Tensor(mapping.span(), DType::I64, {2})
                               : Tensor(mapping.span(), DType::I64, {pitch, 2});
    CyclicKVCacheLayerView ring{};
    if (sliding) {
        StateImageStorage image(ds.span(), state);
        ring = CyclicKVCacheView(image, layout).layer_view(0, ids);
        ops::grouped_sliding_attention(input, batch, norm, ring, out, arena, cuda);
    } else {
        const PagedRecordView records{ds.span(), ids, page};
        const PagedKVBatchLayerView cache{
            {records, pg.planes[0]}, {records, pg.planes[1]}, {}, {}, d, 2,
            KvCacheStorage::BFloat16};
        ops::grouped_paged_attention(input, batch, norm, cache, Tensor(dt.span(), DType::I32, {2}),
                                     out, arena, cuda);
    }
    context.synchronize();
    dy.copy_to_host(y.data(), dy.size());
    const auto index = [&](int r, int p, int h, int channel, bool v) -> std::size_t {
        if (sliding)
            return offsets[r] / 2 + (v ? ring.v : ring.k).field.tensor.region.offset / 2 +
                   (h * window + p % window) * d + channel;
        return offsets[r * pitch + p / page] / 2 + pg.planes[v].tensor.region.offset / 2 +
               (h * page + p % page) * d + channel;
    };
    double error2 = 0, ref2 = 0, worst = 0;
    for (int t = 0; t < count; ++t) {
        const int r = segs[t], first = cu[r], past = r == 0 ? p0 : p1;
        const int end = pos[t], begin = sliding ? std::max(0, end - window + 1) : 0;
        const auto at = [&](int p, int h, int channel, bool v) {
            return value(p < past ? history[index(r, p, h, channel, v)]
                                  : x[(first + p - past) * width + q + v * kv + h * d + channel]);
        };
        for (int h = 0; h < 32; ++h) {
            const auto* head = x.data() + t * width + h * d;
            std::vector<double> logits;
            for (int p = begin; p <= end; ++p) {
                double dot = 0;
                for (int i = 0; i < d; ++i) dot += double(value(head[i])) * at(p, h / 16, i, false);
                logits.push_back(dot / std::sqrt(double(d)));
            }
            const double high = *std::max_element(logits.begin(), logits.end());
            double z          = 0;
            for (auto& l : logits) z += l = std::exp(l - high);
            for (int i = 0; i < d; ++i) {
                double v = 0;
                for (int p = begin; p <= end; ++p) v += logits[p - begin] * at(p, h / 16, i, true);
                const double g        = value(head[q + 2 * kv + i]);
                const double expected = rounded(rounded(v / z) * rounded(1. / (1. + std::exp(-g))));
                const double diff     = value(y[t * q + h * d + i]) - expected;
                worst                 = std::max(worst, std::abs(diff));
                error2 += diff * diff;
                ref2 += expected * expected;
            }
        }
    }
    const double relative = std::sqrt(error2 / ref2);
    std::cout << "ragged_multi " << (sliding ? "sliding" : "global") << " arena=" << arena_bytes
              << " max_abs=" << worst << " rel_l2=" << relative << '\n';
    if (!(relative < .012 && worst < .02)) throw std::runtime_error("ragged_multi mismatch");
}

void exercise_split_invariance(DeviceContext& context, bool sliding, int cut, int tail,
                               std::size_t arena_bytes) {
    constexpr int window = 2048;
    const int total      = cut + tail;
    auto device          = context.device();
    auto cuda            = context.execution_view();
    std::mt19937 gen(313 + cut + (sliding ? 17 : 0));
    std::uniform_real_distribution<float> uniform(-.75f, .75f);
    std::vector<Word> x_all(std::size_t(width) * total);
    for (auto& word : x_all) word = bits(uniform(gen));

    const ops::GroupedAttentionNorm norm{1.e-5f, 3.87f, sliding ? 500000.f : 0.f};
    DeviceBuffer storage(device, arena_bytes);
    MemoryArena arena(storage.span());

    const int page  = kPagedKVPageSize;
    const int pages = (total + page - 1) / page;
    StateImageBuilder builder;
    const auto layout = plan_cyclic_kv_cache(builder, 1, window, 2, d);
    const auto state  = builder.finish();
    const auto pg =
        plan_kv_page_layout({page, {{DType::BF16, d, 2, 256, 1}, {DType::FP16, d, 2, 256, 1}}});
    std::vector<std::int64_t> offsets(sliding ? 1 : pages, 0);
    if (!sliding)
        for (int i = 0; i < pages; ++i) offsets[i] = (pages - i - 1) * pg.page_bytes;

    const auto run_chunk = [&](const std::vector<Word>& x_chunk, int past, int count,
                               DeviceBuffer& cache_buf) {
        auto dx = upload(device, x_chunk);
        DeviceBuffer dy(device, std::size_t(q) * count * sizeof(Word));
        Tensor input(dx.span(), DType::BF16, {width, count}),
            out(dy.span(), DType::BF16, {q, count});
        std::vector<int> pos(count);
        for (int i = 0; i < count; ++i) pos[i] = past + i;
        auto dp = upload(device, pos);
        const std::vector<int> cu{0, count};
        auto dc = upload(device, cu);
        auto di = upload(device, std::vector<int>(count, 0));
        auto dl = upload(device, std::vector<int>{count});
        auto dt = upload(device, std::vector<int>{0});
        const Tensor positions(dp.span(), DType::I32, {count}),
            lengths(dl.span(), DType::I32, {1});
        const ops::RaggedSequenceView ragged{Tensor(dc.span(), DType::I32, {2}), lengths,
                                             Tensor(di.span(), DType::I32, {count}), cu};
        const ops::GroupedAttentionBatch batch{positions, lengths, count, &ragged};
        auto mapping = upload(device, offsets);
        const Tensor ids(mapping.span(), DType::I64, {int(offsets.size())});
        if (sliding) {
            StateImageStorage image(cache_buf.span(), state);
            auto ring = CyclicKVCacheView(image, layout).layer_view(0, ids);
            ops::grouped_sliding_attention(input, batch, norm, ring, out, arena, cuda);
        } else {
            const PagedRecordView records{cache_buf.span(), ids.view({pages, 1}), page};
            const PagedKVBatchLayerView cache{
                {records, pg.planes[0]}, {records, pg.planes[1]}, {}, {}, d, 2,
                KvCacheStorage::BFloat16};
            ops::grouped_paged_attention(input, batch, norm, cache,
                                         Tensor(dt.span(), DType::I32, {1}), out, arena, cuda);
        }
        context.synchronize();
        std::vector<Word> y(std::size_t(q) * count);
        dy.copy_to_host(y.data(), dy.size());
        return y;
    };

    const std::size_t cache_bytes = sliding ? state.image_bytes : (pg.page_bytes * pages);
    DeviceBuffer whole_cache(device, cache_bytes), split_cache(device, cache_bytes);
    const auto y_whole = run_chunk(x_all, 0, total, whole_cache);

    std::vector<Word> x1(x_all.begin(), x_all.begin() + std::size_t(width) * cut);
    std::vector<Word> x2(x_all.begin() + std::size_t(width) * cut, x_all.end());
    (void)run_chunk(x1, 0, cut, split_cache);
    const auto y_split = run_chunk(x2, cut, tail, split_cache);

    const Word* whole_tail = y_whole.data() + std::size_t(cut) * q;
    if (!std::equal(y_split.begin(), y_split.end(), whole_tail)) {
        float worst = 0;
        for (std::size_t i = 0; i < y_split.size(); ++i)
            worst = std::max(worst, std::abs(value(y_split[i]) - value(whole_tail[i])));
        std::cerr << "split_invariance " << (sliding ? "sliding" : "global") << " cut=" << cut
                  << " tail=" << tail << " arena=" << arena_bytes << " max_abs=" << worst << '\n';
        throw std::runtime_error("grouped_attention prefill is not bit-exact across prefix cuts");
    }
    std::cout << "split_invariance " << (sliding ? "sliding" : "global") << " cut=" << cut
              << " tail=" << tail << " arena=" << arena_bytes << " EXACT\n";
}

void exercise_decode_width_invariance(DeviceContext& context, bool sliding, int past) {
    constexpr int window = 2048;
    auto device          = context.device();
    auto cuda            = context.execution_view();
    std::mt19937 gen(777 + past + (sliding ? 31 : 0));
    std::uniform_real_distribution<float> uniform(-.75f, .75f);
    std::vector<Word> x1(width), x8(std::size_t(width) * 8);
    for (auto& w : x1) w = bits(uniform(gen));
    for (auto& w : x8) w = bits(uniform(gen));
    std::copy(x1.begin(), x1.end(), x8.begin());

    const ops::GroupedAttentionNorm norm{1.e-5f, 3.87f, sliding ? 500000.f : 0.f};
    DeviceBuffer ws_buf(device, ops::grouped_attention_decode_workspace_bytes(8));
    MemoryArena arena(ws_buf.span());

    const int page  = kPagedKVPageSize;
    const int pages = (past + 8 + page - 1) / page;
    StateImageBuilder builder;
    const auto layout = plan_cyclic_kv_cache(builder, 1, window, 2, d);
    const auto state  = builder.finish();
    const auto pg =
        plan_kv_page_layout({page, {{DType::BF16, d, 2, 256, 1}, {DType::FP16, d, 2, 256, 1}}});
    std::vector<std::int64_t> offsets(sliding ? 1 : pages, 0);
    if (!sliding)
        for (int i = 0; i < pages; ++i) offsets[i] = (pages - i - 1) * pg.page_bytes;
    std::vector<Word> history((sliding ? state.image_bytes : pg.page_bytes * pages) / 2);
    for (auto& w : history) w = bits(uniform(gen));
    const auto v_start = sliding ? std::size_t(window * kv) : pg.planes[1].tensor.region.offset / 2;
    for (std::size_t i = 0; i < history.size(); ++i)
        if ((sliding ? i : i % (pg.page_bytes / 2)) >= v_start)
            history[i] = fp16_bits_from_f32(value(history[i]));

    const auto run_w = [&](const std::vector<Word>& x_in, int w) {
        auto dx = upload(device, x_in);
        DeviceBuffer dy(device, std::size_t(q) * w * sizeof(Word));
        Tensor input(dx.span(), DType::BF16, {width, w}), out(dy.span(), DType::BF16, {q, w});
        std::vector<int> pos(w, past);
        auto dp = upload(device, pos);
        auto dl = upload(device, std::vector<int>{1});
        auto dt = upload(device, std::vector<int>{0});
        const ops::GroupedAttentionBatch batch{
            Tensor(dp.span(), DType::I32, {w}), Tensor(dl.span(), DType::I32, {1}), w, nullptr};
        auto ds = upload(device, history), mapping = upload(device, offsets);
        const Tensor ids(mapping.span(), DType::I64, {int(offsets.size())});
        if (sliding) {
            StateImageStorage image(ds.span(), state);
            auto ring = CyclicKVCacheView(image, layout).layer_view(0, ids);
            ops::grouped_sliding_attention(input, batch, norm, ring, out, arena, cuda);
        } else {
            const PagedRecordView records{ds.span(), ids.view({pages, 1}), page};
            const PagedKVBatchLayerView cache{
                {records, pg.planes[0]}, {records, pg.planes[1]}, {}, {}, d, 2,
                KvCacheStorage::BFloat16};
            ops::grouped_paged_attention(input, batch, norm, cache,
                                         Tensor(dt.span(), DType::I32, {1}), out, arena, cuda);
        }
        context.synchronize();
        std::vector<Word> y(q);
        dy.copy_to_host(y.data(), q * sizeof(Word));
        return y;
    };

    const auto y1 = run_w(x1, 1);
    const auto y8 = run_w(x8, 8);
    if (y1 != y8)
        throw std::runtime_error("grouped_attention decode differs between width=1 and width=8");
    std::cout << "decode_width_invariance " << (sliding ? "sliding" : "global")
              << " past=" << past << " EXACT\n";
}
} // namespace

int main() {
    try {
        DeviceContext device;
        exercise(device, false, 1, 63, false);
        exercise(device, false, 6, 125, false);
        exercise(device, false, 3, 8191, false);
        exercise(device, false, 128, 3, false);
        exercise(device, true, 1, 2048, false);
        exercise(device, true, 8, 2046, true);
        exercise(device, true, 65, 2046, false);
        exercise(device, true, 2057, 2055, false);
        exercise_ragged_multi(device, false);
        exercise_ragged_multi(device, true);
        exercise_ragged_multi(device, true, 16ULL << 20);
        exercise_split_invariance(device, false, 385, 132, 16ULL << 20);
        exercise_split_invariance(device, true, 385, 132, 16ULL << 20);
        exercise_split_invariance(device, true, 416, 132, 16ULL << 20);
        exercise_split_invariance(device, true, 2100, 140, 16ULL << 20);
        exercise_split_invariance(device, true, 100, 2050, 16ULL << 20);
        exercise_split_invariance(device, true, 416, 132, 256);
        exercise_decode_width_invariance(device, false, 2179);
        exercise_decode_width_invariance(device, true, 2179);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
