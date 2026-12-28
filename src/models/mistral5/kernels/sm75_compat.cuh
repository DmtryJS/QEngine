// Turing (sm_75) fallbacks for the sm_80+ instructions of the Mistral 5 kernels. [m5-sm75]
// Adapted from rjohny55/QEngine, branch release/neithos-v2.3.0 (MIT), src/kernels/sm75_compat.cuh: the 2x m16n8k8 fp16
// fragment rule, the fp32-FMA bf16 emulation and the 4x m8n8k16 int8 rule. No includes here: kernels.cuh is included
// inside namespace m5 (engine.cu has cuda_fp16.h in scope already), so the namespace below is m5::sm75.
// Every caller keeps its Ampere path behind `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800`; on sm_80+ nothing of
// this file is compiled.
#pragma once

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
namespace sm75 {

// m16n8k16 fp16: the Ampere fragment is two consecutive Turing K=8 fragments (a0,a1 | a2,a3 and b0 | b1), so 2x m16n8k8
// gives the same bits with the weights in the same fragment order
DI void mma_fp16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[2]), "r"(a[3]), "r"(b1));
}

// m16n8k16 bf16: no bf16 tensor core on Turing, but the fragment layout is the fp16 one and every bf16 value in the fp16
// range is exact in fp16 (bf16 has 8 significant bits, fp16 11), so widen the bf16 pairs to fp16 and use the fp16 tensor
// core (2x m16n8k8, fp16 max 65504). A bf16 value too large for fp16 would become Inf; activations and weights stay far below.
DI unsigned bf16x2_to_f16x2(unsigned w) {
    const __half2 h = __floats2half2_rn(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
    return *reinterpret_cast<const unsigned*>(&h);
}
DI void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    const unsigned f[4] = {bf16x2_to_f16x2(a[0]), bf16x2_to_f16x2(a[1]), bf16x2_to_f16x2(a[2]), bf16x2_to_f16x2(a[3])};
    mma_fp16(c, f, bf16x2_to_f16x2(b0), bf16x2_to_f16x2(b1));
}
// B (activations) already in fp16 (converted once per chunk in the BF callers), A (weights) still bf16
DI void mma_bf16_f16b(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    const unsigned f[4] = {bf16x2_to_f16x2(a[0]), bf16x2_to_f16x2(a[1]), bf16x2_to_f16x2(a[2]), bf16x2_to_f16x2(a[3])};
    mma_fp16(c, f, b0, b1);
}


// Wide-range bf16 fallback (fp32 FMA): for operands that can exceed fp16 (the F4 prefill fragments carry a 2^63 scale,
// kept in bf16's exponent range; decoded weights are far beyond 65504). Same fragment, same sequential order as before.
DI float bf16_dot_pair_wide(float acc, unsigned a, unsigned b) {
    acc = fmaf(__uint_as_float(a << 16), __uint_as_float(b << 16), acc);
    return fmaf(__uint_as_float(a & 0xffff0000u), __uint_as_float(b & 0xffff0000u), acc);
}
DI void mma_bf16_wide(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    const int lane = threadIdx.x & 31, a_base = lane & ~3, b_base = 8 * (lane & 3);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const unsigned a_top = __shfl_sync(0xffffffffu, k < 4 ? a[0] : a[2], a_base + (k & 3));
        const unsigned a_bottom = __shfl_sync(0xffffffffu, k < 4 ? a[1] : a[3], a_base + (k & 3));
        const unsigned b = k < 4 ? b0 : b1;
        const unsigned b_left = __shfl_sync(0xffffffffu, b, b_base + (k & 3));
        const unsigned b_right = __shfl_sync(0xffffffffu, b, b_base + 4 + (k & 3));
        c[0] = bf16_dot_pair_wide(c[0], a_top, b_left);
        c[1] = bf16_dot_pair_wide(c[1], a_top, b_right);
        c[2] = bf16_dot_pair_wide(c[2], a_bottom, b_left);
        c[3] = bf16_dot_pair_wide(c[3], a_bottom, b_right);
    }
}

// m16n8k32 int8: four m8n8k16 tiles (a0,a1: rows 0-7, 8-15 of k 0..15; a2,a3: the same of k 16..31; b0, b1: k 0..15, 16..31)
template <bool UA, bool UB> DI void mma_int8_tile(unsigned& c0, unsigned& c1, unsigned a, unsigned b) {
    if constexpr (UA && !UB)
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
    else if constexpr (!UA && !UB)
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
    else if constexpr (UA && UB)
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.u8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
    else
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.u8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}
template <bool UA, bool UB> DI void mma_int8(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    unsigned c0 = (unsigned)c[0], c1 = (unsigned)c[1], c2 = (unsigned)c[2], c3 = (unsigned)c[3];
    mma_int8_tile<UA, UB>(c0, c1, a[0], b0);
    mma_int8_tile<UA, UB>(c2, c3, a[1], b0);
    mma_int8_tile<UA, UB>(c0, c1, a[2], b1);
    mma_int8_tile<UA, UB>(c2, c3, a[3], b1);
    c[0] = (int)c0, c[1] = (int)c1, c[2] = (int)c2, c[3] = (int)c3;
}

// cp.async -> synchronous copies: the same bytes, the data is in shared memory when the call returns, so the
// commit/wait calls of the pipelined callers become empty
DI void cp8(unsigned d, const void* g) { *reinterpret_cast<uint2*>(__cvta_shared_to_generic((size_t)d)) = *reinterpret_cast<const uint2*>(g); }
DI void cp16(unsigned d, const void* g) { *reinterpret_cast<uint4*>(__cvta_shared_to_generic((size_t)d)) = *reinterpret_cast<const uint4*>(g); }

}  // namespace sm75
#endif
