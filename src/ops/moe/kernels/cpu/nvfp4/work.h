#pragma once

#include "ops/moe/kernels/cpu/invocation.h"

namespace ninfer::ops::detail::moe_cpu::nvfp4 {

struct Geometry {
    int hidden;
    int intermediate;
    int experts;
    int top_k;
};

inline constexpr Geometry h2560_i640_e512_k10{2560, 640, 512, 10};
inline constexpr Geometry h2048_i512_e256_k8{2048, 512, 256, 8};
inline constexpr int max_token_block = 256;

struct Matrix {
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    float divisor;
};

struct Group {
    Matrix gate_up;
    Matrix down;
    int first_member;
    int count;
};

struct Member {
    int token;
    int rank;
    float coefficient;
};

struct Task {
    int group_index;
    int first_member;
    int columns;
};

struct Scratch {
    Group* groups;
    Task* tasks;
    Member* members;
    float* activation;
};

struct Plan {
    CpuWork run;
    int token_block;
    int max_columns;
};

template <Geometry geometry>
struct Work {
    Invocation args;
    Plan plan;
    Scratch scratch;
    int group_count = 0;
    int task_count  = 0;
};

template <Geometry geometry>
std::size_t capacity(int tokens, int token_block);

template <Geometry geometry>
void prepare_chunk(Work<geometry>&, int begin, int columns) noexcept;

template <Geometry geometry>
void launch(const Invocation&, const Plan&, MemoryArena&, CpuExecutionView);

template <Geometry geometry>
void run_avx2(void*, const CpuWorkerContext&) noexcept;

template <Geometry geometry>
void run_avx512(void*, const CpuWorkerContext&) noexcept;

template <Geometry geometry>
void run_avx512_bf16(void*, const CpuWorkerContext&) noexcept;

} // namespace ninfer::ops::detail::moe_cpu::nvfp4
