// Turing (sm_75) fallbacks for the sm_80+ instructions used by the shared kernels, the Flash-Next/Qwen4 engine (src/models/qfn)
// and the Mistral 5 engine (src/models/mistral5).
// Adapted from the port in DmtryJS/QEngine sm75-mistral5 and rjohny55/QEngine release/neithos-v2.3.0 (MIT).
// Every wrapper keeps the Ampere path verbatim behind `#if __CUDA_ARCH__ < 800`; on sm_80+ nothing changes.
// Include this file at file scope (not inside a namespace): call sites use `qe::cuda_compat::...`.
// (The Mistral 5 kernels sit inside `namespace m5` and reach this layer through `namespace sm75 = qe::cuda_compat;`.)
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <vector_types.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#include <cuda/atomic>
#endif

namespace qe::cuda_compat {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800

// m16n8k16 fp16: the Ampere fragment is two consecutive Turing K=8 fragments.
__device__ __forceinline__ void mma_fp16(float& c0, float& c1, float& c2, float& c3,
                                        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a2), "r"(a3), "r"(b1));
}

// m16n8k16 fp16 with the accumulator in half pairs (f16.f16.f16.f16).
__device__ __forceinline__ void mma_fp16_packed(uint32_t& c01, uint32_t& c23,
                                               uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                               uint32_t b0, uint32_t b1) {
    const float2 top = __half22float2(__half2_raw{uint16_t(c01), uint16_t(c01 >> 16)});
    const float2 bottom = __half22float2(__half2_raw{uint16_t(c23), uint16_t(c23 >> 16)});
    float c0 = top.x, c1 = top.y, c2 = bottom.x, c3 = bottom.y;
    mma_fp16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    const __half2_raw packed_top = __floats2half2_rn(c0, c1);
    const __half2_raw packed_bottom = __floats2half2_rn(c2, c3);
    c01 = uint32_t(packed_top.x) | (uint32_t(packed_top.y) << 16);
    c23 = uint32_t(packed_bottom.x) | (uint32_t(packed_bottom.y) << 16);
}

__device__ __forceinline__ float bf16_dot_pair(float acc, uint32_t a, uint32_t b) {
    acc = fmaf(__uint_as_float(a << 16), __uint_as_float(b << 16), acc);
    return fmaf(__uint_as_float(a & 0xffff0000u), __uint_as_float(b & 0xffff0000u), acc);
}

// Wide-range bf16 fallback (FP32 FMA): used when a fragment exceeds the fp16 range (large scales,
// Inf/NaN). Same fragment, same sequential order as before.
__device__ __forceinline__ void mma_bf16_wide(float& c0, float& c1, float& c2, float& c3,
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
        c0 = bf16_dot_pair(c0, a_top, b_left);
        c1 = bf16_dot_pair(c1, a_top, b_right);
        c2 = bf16_dot_pair(c2, a_bottom, b_left);
        c3 = bf16_dot_pair(c3, a_bottom, b_right);
    }
}

// bf16x2 -> fp16x2. A bf16 has 7 mantissa bits and fp16 has 10, so a bf16 value inside the fp16
// exponent range converts exactly; smaller magnitudes become fp16 subnormals (absolute error <= 2^-25).
// Keep the pair order: low 16 bits stay low.
__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t w) {
    const __half2 h = __floats2half2_rn(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Bit 15 of each half is set when the bf16 magnitude is >= 0x4780 (biased exponent >= 143: values above
// the fp16 range, Inf or NaN). __vadd2 keeps the two halves independent; no carry out of either half.
__device__ __forceinline__ uint32_t bf16x2_bad_mask(uint32_t w) {
    return __vadd2(w & 0x7fff7fffu, 0x38803880u) & 0x80008000u;
}

// m16n8k16 bf16: no bf16 tensor core on Turing, but the fragment layout is the fp16 one and the
// values are representable in fp16 unless they exceed its range, so use the fp16 tensor core
// (2x m16n8k8). The range test is warp-uniform: if any lane's fragment is too large (or Inf/NaN),
// the whole warp takes the wide FP32-FMA path (mma_bf16_wide) and keeps the full bf16 exponent range.
__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3,
                                        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
    const uint32_t bad = bf16x2_bad_mask(a0) | bf16x2_bad_mask(a1) | bf16x2_bad_mask(a2) |
                         bf16x2_bad_mask(a3) | bf16x2_bad_mask(b0) | bf16x2_bad_mask(b1);
    if (__all_sync(0xffffffffu, bad == 0u)) {
        mma_fp16(c0, c1, c2, c3,
                 bf16x2_to_f16x2(a0), bf16x2_to_f16x2(a1), bf16x2_to_f16x2(a2), bf16x2_to_f16x2(a3),
                 bf16x2_to_f16x2(b0), bf16x2_to_f16x2(b1));
        return;
    }
    mma_bf16_wide(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
}

// m16n8k32 int8: four m8n8k16 int8 tiles (Turing has m8n8k16 for every s8/u8 combination of the operands).
// UnsignedA / UnsignedB name the PTX type of the A rows and the B columns.
template <bool UnsignedA, bool UnsignedB, typename Acc>
__device__ __forceinline__ void mma_int8_tile(Acc& c0, Acc& c1, uint32_t a, uint32_t b) {
    if constexpr (UnsignedA && !UnsignedB) {
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 "
                     "{%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
    } else if constexpr (!UnsignedA && !UnsignedB) {
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                     "{%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
    } else if constexpr (UnsignedA && UnsignedB) {
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.u8.s32 "
                     "{%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
    } else {
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.u8.s32 "
                     "{%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
    }
}

template <bool UnsignedA, bool UnsignedB, typename Acc>
__device__ __forceinline__ void mma_int8(Acc& c0, Acc& c1, Acc& c2, Acc& c3,
                                        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
    mma_int8_tile<UnsignedA, UnsignedB>(c0, c1, a0, b0);
    mma_int8_tile<UnsignedA, UnsignedB>(c2, c3, a1, b0);
    mma_int8_tile<UnsignedA, UnsignedB>(c0, c1, a2, b1);
    mma_int8_tile<UnsignedA, UnsignedB>(c2, c3, a3, b1);
}

// ---- the fragment-array call shape of the Mistral 5 kernels: float (&c)[4], const uint32_t (&a)[4], b0, b1 ----

// m16n8k32 int8 with the accumulator as uint32 words (the Glimmer 1.5 form), and its form that starts from a register quad.
// Same four Turing tiles as mma_int8 above: a0/a1 rows 0..7 / 8..15 of k 0..15, a2/a3 the same of k 16..31.
template <bool UnsignedA, bool UnsignedB>
__device__ __forceinline__ void mma_int8_u(uint32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma_int8_tile<UnsignedA, UnsignedB>(c[0], c[1], a[0], b0);
    mma_int8_tile<UnsignedA, UnsignedB>(c[2], c[3], a[1], b0);
    mma_int8_tile<UnsignedA, UnsignedB>(c[0], c[1], a[2], b1);
    mma_int8_tile<UnsignedA, UnsignedB>(c[2], c[3], a[3], b1);
}

template <bool UnsignedA, bool UnsignedB>
__device__ __forceinline__ void mma_int8_u0(uint32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const uint4& m) {
    c[0] = m.x, c[1] = m.y, c[2] = m.z, c[3] = m.w;
    mma_int8_u<UnsignedA, UnsignedB>(c, a, b0, b1);
}

// the fragment-array form of mma_fp16 (the Glimmer 1.5 / Mistral 5 call shape)
__device__ __forceinline__ void mma_fp16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma_fp16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}

__device__ __forceinline__ void mma_bf16_wide(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma_bf16_wide(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}

// bf16 mma for fragments known to lie inside the fp16 range: the same conversion as mma_bf16 above without its
// warp-uniform range test (the Mistral 5 form: its activations and weights stay far below 65504). Same bits as
// mma_bf16 whenever that test would pass.
__device__ __forceinline__ void mma_bf16_fast(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    const uint32_t f[4] = {bf16x2_to_f16x2(a[0]), bf16x2_to_f16x2(a[1]), bf16x2_to_f16x2(a[2]), bf16x2_to_f16x2(a[3])};
    mma_fp16(c, f, bf16x2_to_f16x2(b0), bf16x2_to_f16x2(b1));
}

// B (activations) already in fp16 (converted once per chunk by the caller), A (weights) still bf16
__device__ __forceinline__ void mma_bf16_f16b(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    const uint32_t f[4] = {bf16x2_to_f16x2(a[0]), bf16x2_to_f16x2(a[1]), bf16x2_to_f16x2(a[2]), bf16x2_to_f16x2(a[3])};
    mma_fp16(c, f, b0, b1);
}

template <bool UnsignedA, bool UnsignedB>
__device__ __forceinline__ void mma_int8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    uint32_t c0 = uint32_t(c[0]), c1 = uint32_t(c[1]), c2 = uint32_t(c[2]), c3 = uint32_t(c[3]);
    mma_int8<UnsignedA, UnsignedB>(c0, c1, c2, c3, a[0], a[1], a[2], a[3], b0, b1);
    c[0] = int(c0), c[1] = int(c1), c[2] = int(c2), c[3] = int(c3);
}

// cp.async substitutes for the synchronous tail copies of the Mistral 5 kernels: one 8- or 16-byte shared store,
// the bytes are in shared memory when the call returns (the commit/wait of the caller become memory barriers)
__device__ __forceinline__ void cp8(unsigned dest, const void* g) {
    *reinterpret_cast<uint2*>(__cvta_shared_to_generic((size_t)dest)) = *reinterpret_cast<const uint2*>(g);
}
__device__ __forceinline__ void cp16(unsigned dest, const void* g) {
    *reinterpret_cast<uint4*>(__cvta_shared_to_generic((size_t)dest)) = *reinterpret_cast<const uint4*>(g);
}

// cp.async: synchronous shared store with the same zero-fill semantics; commit/wait become memory barriers.
// Whole 16- and 8-byte copies use one wide load/store (the cp.async sizes); partial copies keep the scalar tail.
template <int Bytes, typename Address>
__device__ __forceinline__ void copy_to_shared(unsigned dest, Address source, unsigned valid = Bytes) {
    char* const dst = reinterpret_cast<char*>(__cvta_shared_to_generic(dest));
    if constexpr (Bytes == 16) {
        if (valid == 16u) { *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(source); return; }
        if (valid == 0u) { *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u); return; }
    } else if constexpr (Bytes == 8) {
        if (valid == 8u) { *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(source); return; }
        if (valid == 0u) { *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u); return; }
    }
    auto* const d = reinterpret_cast<uint32_t*>(dst);
    const auto* const s = reinterpret_cast<const uint32_t*>(source);
    #pragma unroll
    for (int offset = 0; offset < Bytes; offset += sizeof(uint32_t)) {
        d[offset / sizeof(uint32_t)] =
            valid > unsigned(offset) ? s[offset / sizeof(uint32_t)] : 0;
    }
}

// the Glimmer 1.5 call shape of cp.async: 4 bytes, and 16 bytes that zero-fill when `ok` is false
__device__ __forceinline__ void cp4(unsigned dest, const void* g) { copy_to_shared<4>(dest, g); }
__device__ __forceinline__ void cp16_ok(unsigned dest, const void* g, bool ok) { copy_to_shared<16>(dest, g, ok ? 16u : 0u); }

__device__ __forceinline__ void copy_commit() { asm volatile("" ::: "memory"); }

template <int Groups>
__device__ __forceinline__ void copy_wait() { asm volatile("" ::: "memory"); }

__device__ __forceinline__ void copy_wait_all() { asm volatile("" ::: "memory"); }

// mbarrier: 8-byte slot per barrier, the low word holds the phase bit, arrival count and remaining arrivals.
using Barrier = cuda::atomic_ref<uint32_t, cuda::thread_scope_block>;

__device__ __forceinline__ Barrier barrier_at(unsigned addr) {
    return Barrier(*reinterpret_cast<uint32_t*>(__cvta_shared_to_generic(addr)));
}

__device__ __forceinline__ void barrier_init(unsigned addr, unsigned count) {
    barrier_at(addr).store((count << 16) | count, cuda::memory_order_relaxed);
}

__device__ __forceinline__ void barrier_arrive(unsigned addr) {
    constexpr uint32_t phase = 0x80000000u;
    auto barrier = barrier_at(addr);
    uint32_t state = barrier.load(cuda::memory_order_relaxed);
    uint32_t next;
    do {
        next = state - 1;
        if ((state & 0xffffu) == 1) {
            next = ((state ^ phase) & 0xffff0000u) | ((state >> 16) & 0x7fffu);
        }
    } while (!barrier.compare_exchange_weak(state, next, cuda::memory_order_acq_rel,
                                             cuda::memory_order_relaxed));
}

__device__ __forceinline__ bool barrier_ready(unsigned addr, unsigned parity) {
    return (barrier_at(addr).load(cuda::memory_order_acquire) >> 31) != parity;
}

__device__ __forceinline__ void barrier_arrive_after_copy(unsigned addr) { barrier_arrive(addr); }

// __reduce_max_sync / __reduce_min_sync: warp shuffle reduction.
template <bool Max, typename T>
__device__ __forceinline__ T warp_extreme(T value) {
    #pragma unroll
    for (int bit = 16; bit > 0; bit /= 2) {
        const T peer = __shfl_xor_sync(0xffffffffu, value, bit);
        value = Max ? max(value, peer) : min(value, peer);
    }
    return value;
}

__device__ __forceinline__ void prefetch_l2(const void* address) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(address));
}

#else  // sm_80+

__device__ __forceinline__ void mma_fp16(float& c0, float& c1, float& c2, float& c3,
                                        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_fp16_packed(uint32_t& c01, uint32_t& c23,
                                               uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                               uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(c01), "+r"(c23)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3,
                                        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool UnsignedA, bool UnsignedB, typename Acc>
__device__ __forceinline__ void mma_int8(Acc& c0, Acc& c1, Acc& c2, Acc& c3,
                                        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
    if constexpr (UnsignedA && !UnsignedB) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else if constexpr (UnsignedA && UnsignedB) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else if constexpr (UnsignedB) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
}

// m16n8k32 int8 with the accumulator as uint32 words, and its form that starts from a register quad (the Glimmer 1.5 form)
template <bool UnsignedA, bool UnsignedB>
__device__ __forceinline__ void mma_int8_u(uint32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (UnsignedA && !UnsignedB) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else if constexpr (UnsignedA && UnsignedB) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else if constexpr (UnsignedB) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

template <bool UnsignedA, bool UnsignedB>
__device__ __forceinline__ void mma_int8_u0(uint32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const uint4& m) {
    c[0] = m.x, c[1] = m.y, c[2] = m.z, c[3] = m.w;
    mma_int8_u<UnsignedA, UnsignedB>(c, a, b0, b1);
}

// the fragment-array forms of the Mistral 5 kernels, so that the engines build for both arches
__device__ __forceinline__ void mma_fp16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma_fp16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}
__device__ __forceinline__ void mma_bf16_wide(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}
__device__ __forceinline__ void mma_bf16_fast(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}
__device__ __forceinline__ void mma_bf16_f16b(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}
template <bool UnsignedA, bool UnsignedB>
__device__ __forceinline__ void mma_int8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    uint32_t c0 = uint32_t(c[0]), c1 = uint32_t(c[1]), c2 = uint32_t(c[2]), c3 = uint32_t(c[3]);
    mma_int8<UnsignedA, UnsignedB>(c0, c1, c2, c3, a[0], a[1], a[2], a[3], b0, b1);
    c[0] = int(c0), c[1] = int(c1), c[2] = int(c2), c[3] = int(c3);
}
template <int Bytes, typename Address>
__device__ __forceinline__ void copy_to_shared(unsigned dest, Address source, unsigned valid = Bytes) {
    if constexpr (Bytes == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dest), "l"(source), "r"(valid) : "memory");
    } else {
        static_assert(Bytes == 4 || Bytes == 8);
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;"
                     :: "r"(dest), "l"(source), "n"(Bytes), "r"(valid) : "memory");
    }
}

// the Mistral 5 and Glimmer 1.5 call shapes of cp.async: 8 bytes, 4 bytes, and 16 bytes that zero-fill when `ok` is false
__device__ __forceinline__ void cp8(unsigned dest, const void* g) { copy_to_shared<8>(dest, g); }
__device__ __forceinline__ void cp4(unsigned dest, const void* g) { copy_to_shared<4>(dest, g); }
__device__ __forceinline__ void cp16_ok(unsigned dest, const void* g, bool ok) { copy_to_shared<16>(dest, g, ok ? 16u : 0u); }

__device__ __forceinline__ void copy_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }

template <int Groups>
__device__ __forceinline__ void copy_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(Groups) : "memory"); }

__device__ __forceinline__ void copy_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }

template <bool Max, typename T>
__device__ __forceinline__ T warp_extreme(T value) {
    if constexpr (Max) return __reduce_max_sync(0xffffffffu, value);
    else return __reduce_min_sync(0xffffffffu, value);
}

__device__ __forceinline__ void prefetch_l2(const void* address) {
    asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(address));
}

__device__ __forceinline__ void barrier_init(unsigned addr, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void barrier_arrive(unsigned addr) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void barrier_arrive_after_copy(unsigned addr) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(addr) : "memory");
}

__device__ __forceinline__ bool barrier_ready(unsigned addr, unsigned parity) {
    unsigned ready;
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; "
                 "selp.u32 %0, 1, 0, p; }"
                 : "=r"(ready) : "r"(addr), "r"(parity) : "memory");
    return ready != 0;
}

#endif

// Arrival of one warp at a barrier: ALL 32 lanes call it, the barrier counts one arrival for the warp.
// Not per-thread: per-thread callers (asynchronous copies, `written`) keep barrier_arrive /
// barrier_arrive_after_copy (one arrival per call). On sm_75 only lane 0 does the arrival, so __syncwarp()
// orders the other lanes' memory accesses before lane 0's compare-exchange. On sm_80+ the native lane 0
// path is kept as is (no guarantee that mbarrier arrival is warp-uniform).
__device__ __forceinline__ void barrier_arrive_warp(unsigned addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __syncwarp();
#endif
    if ((threadIdx.x & 31) == 0) barrier_arrive(addr);
}

}  // namespace qe::cuda_compat
