#include "common/kernels/cuda_compat.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace cc = qe::cuda_compat;

#define CHECK_CUDA(call) do { \
    const cudaError_t error = (call); \
    if (error != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(error)); \
        return EXIT_FAILURE; \
    } \
} while (0)

__host__ __device__ int left(int row, int k) { return (row * 7 + k * 3 + k / 5) % 11 - 5; }
__host__ __device__ int right(int k, int col) { return (k * 5 + col * 3 + k / 3) % 9 - 4; }

enum class Format { FP16, FP16Packed, BF16, BF16Fast, INT8, MixedINT8 };

template<Format F>
constexpr bool is_int = F == Format::INT8 || F == Format::MixedINT8;

template<Format F, bool A>
__device__ uint32_t pack(int row, int col) {
    uint32_t result = 0;
    constexpr int width = is_int<F> ? 8 : 16;
    for (int i = 0; i < 32 / width; ++i) {
        const int v = A ? left(row, col + i) : right(row + i, col);
        uint32_t bits;
        if constexpr (is_int<F>) {
            bits = uint8_t(F == Format::MixedINT8 && !A ? v + 193 : v);
        } else if constexpr (F == Format::BF16 || F == Format::BF16Fast) {
            const float x = v * (F == Format::BF16Fast ? 0x1p-4f : (A ? 0x1p24f : 0x1p-24f));
            bits = __bfloat16_as_ushort(__float2bfloat16_rn(x));
        } else {
            bits = __half_as_ushort(__int2half_rn(v));
        }
        result |= bits << (width * i);
    }
    return result;
}

template<Format F>
__global__ void matrix(float* out) {
    const int group = threadIdx.x / 4;
    const int thread = threadIdx.x % 4;
    constexpr int pack_size = is_int<F> ? 4 : 2;
    const int k0 = thread * pack_size;
    const int k1 = k0 + 4 * pack_size;
    const uint32_t a0 = pack<F, true>(group, k0);
    const uint32_t a1 = pack<F, true>(group + 8, k0);
    const uint32_t a2 = pack<F, true>(group, k1);
    const uint32_t a3 = pack<F, true>(group + 8, k1);
    const uint32_t b0 = pack<F, false>(k0, group);
    const uint32_t b1 = pack<F, false>(k1, group);
    float c0 = 1, c1 = 2, c2 = 3, c3 = 4;
    if constexpr (is_int<F>) {
        int i0 = 1, i1 = 2, i2 = 3, i3 = 4;
        cc::mma_int8<F == Format::MixedINT8>(i0, i1, i2, i3, a0, a1, a2, a3, b0, b1);
        c0 = i0; c1 = i1; c2 = i2; c3 = i3;
    } else if constexpr (F == Format::BF16 || F == Format::BF16Fast) {
        cc::mma_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    } else if constexpr (F == Format::FP16Packed) {
        uint32_t top = 0x40003c00u, bottom = 0x44004200u;  // (1, 2) and (3, 4)
        cc::mma_fp16_packed(top, bottom, a0, a1, a2, a3, b0, b1);
        c0 = __half2float(__ushort_as_half(uint16_t(top)));
        c1 = __half2float(__ushort_as_half(uint16_t(top >> 16)));
        c2 = __half2float(__ushort_as_half(uint16_t(bottom)));
        c3 = __half2float(__ushort_as_half(uint16_t(bottom >> 16)));
    } else {
        cc::mma_fp16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    }
    out[group * 8 + thread * 2] = c0;
    out[group * 8 + thread * 2 + 1] = c1;
    out[(group + 8) * 8 + thread * 2] = c2;
    out[(group + 8) * 8 + thread * 2 + 1] = c3;
}

template<Format F>
int check_matrix(float* out) {
    matrix<F><<<1, 32>>>(out);
    float values[128];
    CHECK_CUDA(cudaMemcpy(values, out, sizeof(values), cudaMemcpyDeviceToHost));
    for (int row = 0; row < 16; ++row) {
        for (int col = 0; col < 8; ++col) {
            float expected = float(1 + col % 2 + (row >= 8 ? 2 : 0));
            float sum = 0.f;
            for (int k = 0; k < (is_int<F> ? 32 : 16); ++k) {
                sum += float(left(row, k) * (right(k, col) + (F == Format::MixedINT8 ? 193 : 0)));
            }
            expected += F == Format::BF16Fast ? sum * 0x1p-8f : sum;
            if (values[row * 8 + col] != expected) {
                std::fprintf(stderr, "format %d row %d col %d: expected %g, got %g\n",
                             int(F), row, col, expected, values[row * 8 + col]);
                return EXIT_FAILURE;
            }
        }
    }
    return EXIT_SUCCESS;
}

// A finite bf16 value above the fp16 range (65536) must take the FP32-FMA fallback, not become Inf.
// With a0 = {65536, 65536}, b0 = {1, 1} and the other fragments zero, each output is 8 * 65536.
__global__ void bf16_overflow_guard(float* out) {
    const int lane = threadIdx.x;
    const uint32_t a0 = 0x47804780u;  // 65536.0, 65536.0
    const uint32_t b0 = 0x3f803f80u;  // 1.0, 1.0
    float c[4] = {0, 0, 0, 0};
    cc::mma_bf16(c[0], c[1], c[2], c[3], a0, 0, 0, 0, b0, 0);
    for (int i = 0; i < 4; ++i) out[lane * 4 + i] = c[i];
}

// Reference copy of the FP32-FMA bf16 path, to compare against the fp16 tensor-core path on random data.
__device__ __forceinline__ float bf16_dot_pair_ref(float acc, uint32_t a, uint32_t b) {
    acc = fmaf(__uint_as_float(a << 16), __uint_as_float(b << 16), acc);
    return fmaf(__uint_as_float(a & 0xffff0000u), __uint_as_float(b & 0xffff0000u), acc);
}
__device__ __forceinline__ void mma_bf16_wide_ref(float& c0, float& c1, float& c2, float& c3,
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    unsigned lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    const int a_base = lane & ~3;
    const int b_base = 8 * (lane & 3);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t a_top = __shfl_sync(0xffffffff, k < 4 ? a0 : a2, a_base + (k & 3));
        const uint32_t a_bottom = __shfl_sync(0xffffffff, k < 4 ? a1 : a3, a_base + (k & 3));
        const uint32_t b = k < 4 ? b0 : b1;
        const uint32_t b_left = __shfl_sync(0xffffffff, b, b_base + (k & 3));
        const uint32_t b_right = __shfl_sync(0xffffffff, b, b_base + 4 + (k & 3));
        c0 = bf16_dot_pair_ref(c0, a_top, b_left);
        c1 = bf16_dot_pair_ref(c1, a_top, b_right);
        c2 = bf16_dot_pair_ref(c2, a_bottom, b_left);
        c3 = bf16_dot_pair_ref(c3, a_bottom, b_right);
    }
}

__device__ __forceinline__ uint32_t random_bf16x2(uint32_t& s, uint32_t exp_first, uint32_t exp_count) {
    uint32_t w = 0;
    for (int i = 0; i < 2; ++i) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        const uint32_t sign = (s >> 7) & 1u;
        const uint32_t exponent = exp_first + ((s >> 8) % exp_count);
        const uint32_t mantissa = (s >> 16) & 0x7fu;
        const uint16_t h = uint16_t((sign << 15) | (exponent << 7) | mantissa);
        w |= uint32_t(h) << (16 * i);
    }
    return w;
}

__global__ void bf16_random_compare(float* out) {
    const int lane = threadIdx.x;
    uint32_t s = 0x12345678u ^ (lane * 0x9e3779b9u);
    float max_abs = 0.f, max_rel = 0.f, max_abs_tiny = 0.f;
    for (int it = 0; it < 4096; ++it) {
        // |x| in [2^-6, 2^5] roughly: the range of activations/weights in the model
        const uint32_t a0 = random_bf16x2(s, 121, 11), a1 = random_bf16x2(s, 121, 11);
        const uint32_t a2 = random_bf16x2(s, 121, 11), a3 = random_bf16x2(s, 121, 11);
        const uint32_t b0 = random_bf16x2(s, 121, 11), b1 = random_bf16x2(s, 121, 11);
        float f[4] = {0, 0, 0, 0}, w[4] = {0, 0, 0, 0};
        cc::mma_bf16(f[0], f[1], f[2], f[3], a0, a1, a2, a3, b0, b1);
        mma_bf16_wide_ref(w[0], w[1], w[2], w[3], a0, a1, a2, a3, b0, b1);
        for (int i = 0; i < 4; ++i) {
            const float d = std::fabs(f[i] - w[i]);
            max_abs = std::fmax(max_abs, d);
            max_rel = std::fmax(max_rel, d / std::fmax(1.f, std::fabs(w[i])));
        }
        // tiny values: exponents 1..112 become fp16 subnormals or zero (absolute error <= 2^-25)
        const uint32_t ta0 = random_bf16x2(s, 1, 112), ta1 = random_bf16x2(s, 1, 112);
        const uint32_t ta2 = random_bf16x2(s, 1, 112), ta3 = random_bf16x2(s, 1, 112);
        const uint32_t tb0 = random_bf16x2(s, 1, 112), tb1 = random_bf16x2(s, 1, 112);
        float tf[4] = {0, 0, 0, 0}, tw[4] = {0, 0, 0, 0};
        cc::mma_bf16(tf[0], tf[1], tf[2], tf[3], ta0, ta1, ta2, ta3, tb0, tb1);
        mma_bf16_wide_ref(tw[0], tw[1], tw[2], tw[3], ta0, ta1, ta2, ta3, tb0, tb1);
        for (int i = 0; i < 4; ++i) max_abs_tiny = std::fmax(max_abs_tiny, std::fabs(tf[i] - tw[i]));
    }
    out[lane * 4] = max_abs;
    out[lane * 4 + 1] = max_rel;
    out[lane * 4 + 2] = max_abs_tiny;
}

// Inf/NaN fragments must stay Inf/NaN (no crash, no bogus finite result).
__global__ void bf16_nonfinite(float* out) {
    const int lane = threadIdx.x;
    const uint32_t a0 = blockIdx.x == 0 ? 0x7f807f80u : 0x7fc07fc0u;  // +Inf or NaN
    const uint32_t b0 = 0x3f803f80u;  // 1.0, 1.0
    float c[4] = {0, 0, 0, 0};
    cc::mma_bf16(c[0], c[1], c[2], c[3], a0, 0, 0, 0, b0, 0);
    for (int i = 0; i < 4; ++i) out[blockIdx.x * 128 + lane * 4 + i] = c[i];
}

__global__ void copy_and_arrive(const uint4* input, int* errors) {
    __shared__ uint4 rows[64];
    __shared__ alignas(8) uint32_t state[2];
    const unsigned addr = __cvta_generic_to_shared(state);
    const int thread = threadIdx.x;
    if (thread == 0) cc::barrier_init(addr, 64);
    __syncthreads();
    for (unsigned phase = 0; phase < 4; ++phase) {
        const int src = (thread + phase) % 64;
        cc::copy_to_shared<16>(__cvta_generic_to_shared(rows + thread), input + src, thread % 3 ? 16 : 0);
        cc::barrier_arrive_after_copy(addr);
        while (!cc::barrier_ready(addr, phase & 1u)) __nanosleep(32);
        const int peer = (thread + 32) % 64;
        const uint4 value = rows[peer];
        const unsigned x = 4u * ((peer + phase) % 64);
        if (peer % 3 ? value.x != x || value.y != x + 1 || value.z != x + 2 || value.w != x + 3
                     : value.x || value.y || value.z || value.w) {
            atomicAdd(errors, 1);
        }
        __syncthreads();
    }
    cc::barrier_arrive(addr);
    while (!cc::barrier_ready(addr, 0)) __nanosleep(32);
}

int main() {
    int count = 0;
    const cudaError_t devices = cudaGetDeviceCount(&count);
    if (devices == cudaErrorNoDevice || devices == cudaErrorInsufficientDriver || (devices == cudaSuccess && !count)) {
        std::puts("CUDA device unavailable");
        return 77;
    }
    CHECK_CUDA(devices);
    float* out;
    CHECK_CUDA(cudaMalloc(&out, 256 * sizeof(float)));
    const int failed = check_matrix<Format::FP16>(out) || check_matrix<Format::FP16Packed>(out) ||
                       check_matrix<Format::BF16>(out) || check_matrix<Format::BF16Fast>(out) ||
                       check_matrix<Format::INT8>(out) || check_matrix<Format::MixedINT8>(out);
    if (failed) { CHECK_CUDA(cudaFree(out)); return EXIT_FAILURE; }

    bf16_overflow_guard<<<1, 32>>>(out);
    float edge[256];
    CHECK_CUDA(cudaMemcpy(edge, out, sizeof(edge), cudaMemcpyDeviceToHost));
    for (int lane = 0; lane < 32; ++lane) {
        for (int i = 0; i < 4; ++i) {
            const float got = edge[lane * 4 + i];
            const float want = i < 2 ? 524288.f : 0.f;  // a0 feeds the top rows, a1 (= 0) the bottom rows
            if (got != want) {
                std::fprintf(stderr, "bf16 overflow guard lane %d i %d: got %g, want %g\n", lane, i, got, want);
                CHECK_CUDA(cudaFree(out));
                return EXIT_FAILURE;
            }
        }
    }
    bf16_random_compare<<<1, 32>>>(out);
    CHECK_CUDA(cudaMemcpy(edge, out, sizeof(edge), cudaMemcpyDeviceToHost));
    float max_abs = 0.f, max_rel = 0.f, max_abs_tiny = 0.f;
    for (int lane = 0; lane < 32; ++lane) {
        max_abs = std::fmax(max_abs, edge[lane * 4]);
        max_rel = std::fmax(max_rel, edge[lane * 4 + 1]);
        max_abs_tiny = std::fmax(max_abs_tiny, edge[lane * 4 + 2]);
    }
    std::printf("bf16 fp16-mma vs FP32-FMA: max_abs_diff %.3g, max_rel_diff %.3g, tiny_abs_diff %.3g\n",
                max_abs, max_rel, max_abs_tiny);
    if (!(max_abs < 1e-2f && max_rel < 1e-3f && max_abs_tiny < 1e-7f)) {
        std::fprintf(stderr, "bf16 fast path differs too much: abs %g rel %g\n", max_abs, max_rel);
        CHECK_CUDA(cudaFree(out));
        return EXIT_FAILURE;
    }
    bf16_nonfinite<<<2, 32>>>(out);
    CHECK_CUDA(cudaMemcpy(edge, out, sizeof(edge), cudaMemcpyDeviceToHost));
    for (int lane = 0; lane < 32; ++lane) {
        for (int i = 0; i < 4; ++i) {
            const float inf = edge[lane * 4 + i];
            const float nan = edge[128 + lane * 4 + i];
            const bool top = i < 2;  // a0 feeds the top rows; a1 (= 0) the bottom rows
            if (top ? (!std::isinf(inf) || inf <= 0.f || !std::isnan(nan)) : (inf != 0.f || nan != 0.f)) {
                std::fprintf(stderr, "bf16 nonfinite lane %d i %d: inf %g, nan %g\n", lane, i, inf, nan);
                CHECK_CUDA(cudaFree(out));
                return EXIT_FAILURE;
            }
        }
    }
    CHECK_CUDA(cudaFree(out));

    uint4 input[64];
    for (unsigned i = 0; i < 64; ++i) input[i] = make_uint4(4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3);
    uint4* gpu_input;
    int* errors;
    CHECK_CUDA(cudaMalloc(&gpu_input, sizeof(input)));
    CHECK_CUDA(cudaMalloc(&errors, sizeof(int)));
    CHECK_CUDA(cudaMemcpy(gpu_input, input, sizeof(input), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(errors, 0, sizeof(int)));
    copy_and_arrive<<<1, 64>>>(gpu_input, errors);
    int mismatches;
    CHECK_CUDA(cudaMemcpy(&mismatches, errors, sizeof(mismatches), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(gpu_input));
    CHECK_CUDA(cudaFree(errors));
    if (mismatches) std::fprintf(stderr, "shared copy: %d mismatches\n", mismatches);
    return mismatches ? EXIT_FAILURE : EXIT_SUCCESS;
}
