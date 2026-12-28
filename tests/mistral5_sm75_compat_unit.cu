// Unit test of the Turing (sm_75) fallbacks of the Mistral 5 kernels: the m16n8k16 fp16 / bf16 and m16n8k32 int8 rules
// against a reference matrix product, and the synchronous cp8/cp16 copies. Build:
//   nvcc -O2 -std=c++20 -gencode arch=compute_75,code=[sm_75,compute_75] -I src/models/mistral5 tests/mistral5_sm75_compat_unit.cu -o /tmp/m5_sm75_compat_unit
// (on sm_80+ the fallbacks are compiled out and the Ampere instructions are used instead: the test is a no-op there, run
// it on the sm_75 card). The layer is the shared one, src/common/kernels/cuda_compat.cuh.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#include "../src/common/kernels/cuda_compat.cuh"
namespace m5 {
namespace sm75 = qe::cuda_compat;
}
#define DI __device__ __forceinline__

#define CHECK_CUDA(call) do { \
    const cudaError_t error = (call); \
    if (error != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(error)); return EXIT_FAILURE; } \
} while (0)

__host__ __device__ int left(int row, int k) { return (row * 7 + k * 3 + k / 5) % 11 - 5; }     // -5..5
__host__ __device__ int right(int k, int col) { return (k * 5 + col * 3 + k / 3) % 9 - 4; }    // -4..4

enum class Format { FP16, BF16, U8S8, S8S8 };

template <Format F>
constexpr bool is_int = F == Format::U8S8 || F == Format::S8S8;

template <Format F, bool A>
__device__ unsigned pack(int row, int col) {
    unsigned result = 0;
    constexpr int width = is_int<F> ? 8 : 16;
    for (int i = 0; i < 32 / width; ++i) {
        const int v = A ? left(row, col + i) : right(row + i, col);
        unsigned bits;
        if constexpr (is_int<F>) bits = (unsigned)(unsigned char)(v & 0xff);
        else if constexpr (F == Format::BF16) bits = __bfloat16_as_ushort(__float2bfloat16_rn((float)v));
        else bits = __half_as_ushort(__int2half_rn(v));
        result |= bits << (width * i);
    }
    return result;
}

template <Format F>
__global__ void matrix(int* out) {
    const int lane = threadIdx.x & 31, group = lane >> 2, thread = lane & 3;
    constexpr int pack_size = is_int<F> ? 4 : 2;
    const int k0 = thread * pack_size, k1 = k0 + 4 * pack_size;
    const unsigned a0 = pack<F, true>(group, k0), a1 = pack<F, true>(group + 8, k0);
    const unsigned a2 = pack<F, true>(group, k1), a3 = pack<F, true>(group + 8, k1);
    const unsigned b0 = pack<F, false>(k0, group), b1 = pack<F, false>(k1, group);
    int c0 = 1, c1 = 2, c2 = 3, c3 = 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    if constexpr (is_int<F>) {
        int c[4] = {c0, c1, c2, c3};
        unsigned av[4] = {a0, a1, a2, a3};
        m5::sm75::mma_int8<F == Format::U8S8, false>(c, av, b0, b1);
        c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3];
    } else if constexpr (F == Format::BF16) {
        float cf[4] = {1.f, 2.f, 3.f, 4.f};
        unsigned av[4] = {a0, a1, a2, a3};
        m5::sm75::mma_bf16(cf, av, b0, b1);
        c0 = (int)cf[0], c1 = (int)cf[1], c2 = (int)cf[2], c3 = (int)cf[3];
    } else {
        float cf[4] = {1.f, 2.f, 3.f, 4.f};
        unsigned av[4] = {a0, a1, a2, a3};
        m5::sm75::mma_fp16(cf, av, b0, b1);
        c0 = (int)cf[0], c1 = (int)cf[1], c2 = (int)cf[2], c3 = (int)cf[3];
    }
#endif
    out[group * 8 + thread * 2] = c0;
    out[group * 8 + thread * 2 + 1] = c1;
    out[(group + 8) * 8 + thread * 2] = c2;
    out[(group + 8) * 8 + thread * 2 + 1] = c3;
}

template <Format F>
int check_matrix(int* out) {
    matrix<F><<<1, 32>>>(out);
    int values[128];
    CHECK_CUDA(cudaMemcpy(values, out, sizeof(values), cudaMemcpyDeviceToHost));
    for (int row = 0; row < 16; ++row)
        for (int col = 0; col < 8; ++col) {
            int expected = 1 + col % 2 + (row >= 8 ? 2 : 0);
            for (int k = 0; k < (is_int<F> ? 32 : 16); ++k) {
                const int a = F == Format::U8S8 ? (left(row, k) & 0xff) : left(row, k);   // the packed value: u8, not the signed one
                expected += a * right(k, col);
            }
            if (values[row * 8 + col] != expected) {
                std::fprintf(stderr, "format %d row %d col %d: expected %d, got %d\n", int(F), row, col, expected, values[row * 8 + col]);
                return EXIT_FAILURE;
            }
        }
    return EXIT_SUCCESS;
}

__global__ void copies(const unsigned* in, int* errors) {
    __shared__ __align__(16) unsigned char sm[1024];
    const int t = threadIdx.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    for (int i = t; i < 32; i += blockDim.x) m5::sm75::cp16((unsigned)__cvta_generic_to_shared(sm + i * 16), in + i * 4);
    for (int i = t; i < 64; i += blockDim.x) m5::sm75::cp8((unsigned)__cvta_generic_to_shared(sm + 512 + i * 8), in + i * 2);
#endif
    __syncthreads();
    for (int i = t; i < 128; i += blockDim.x) {
        if (((const unsigned*)sm)[i] != in[i]) atomicAdd(errors, 1);
        if (((const unsigned*)(sm + 512))[i] != in[i]) atomicAdd(errors, 1);
    }
}

int main() {
    int count = 0;
    const cudaError_t dev = cudaGetDeviceCount(&count);
    if (dev == cudaErrorNoDevice || dev == cudaErrorInsufficientDriver || (dev == cudaSuccess && !count)) {
        std::puts("CUDA device unavailable");
        return 77;
    }
    CHECK_CUDA(dev);
    int* out;
    CHECK_CUDA(cudaMalloc(&out, 128 * sizeof(int)));
    int failed = check_matrix<Format::FP16>(out) || check_matrix<Format::BF16>(out) || check_matrix<Format::U8S8>(out) ||
                 check_matrix<Format::S8S8>(out);
    unsigned in[128];
    for (unsigned i = 0; i < 128; ++i) in[i] = i * 3 + 1;
    unsigned* gin;
    int* errors;
    CHECK_CUDA(cudaMalloc(&gin, sizeof(in)));
    CHECK_CUDA(cudaMalloc(&errors, sizeof(int)));
    CHECK_CUDA(cudaMemcpy(gin, in, sizeof(in), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(errors, 0, sizeof(int)));
    copies<<<1, 64>>>(gin, errors);
    int mismatches = 0;
    CHECK_CUDA(cudaMemcpy(&mismatches, errors, sizeof(int), cudaMemcpyDeviceToHost));
    if (mismatches) std::fprintf(stderr, "copies: %d mismatches\n", mismatches);
    if (failed) std::fprintf(stderr, "matrix products: FAILED\n");
    else std::puts("matrix products (fp16, bf16, u8s8, s8s8): OK");
    if (!mismatches) std::puts("cp16 copies: OK");
    return failed || mismatches ? EXIT_FAILURE : EXIT_SUCCESS;
}
