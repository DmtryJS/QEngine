// spike_cpu.cpp — host (CPU) lane spike for the Qwen3.8-Flash-Next QEngine group format.
//
// One expert group (506,880 B): gate_up INT4 g128 (256 GLU-interleaved rows x H=2560) + down INT4 g128
// (H x 128), in the engine's repack_w4 word order (mma fragment layout) and repack_scales scale order.
//
// What a step of the host lane does per missed group and token (m = 4 tokens, MTP k=3):
//   phase A: gate[128] = W_gate . x , up[128] = W_up . x        (int4 x int16/int8, integer dots)
//   phase B: y[2560]   = W_down . act                            (partial contribution of this group)
//
// Two activation quantisations are measured:
//   i16: int16 activations, one scale per 128-group (matches the weight scale groups)  -> ~exact
//   i8 : int8 activations, one scale per 64-chunk                                      -> fast, ~5e-3
//
// modes:  --genx  <x.bin> <ngroups> <m>          write the fp16-rounded activations (shared with the GPU ref)
//         --check <groups.bin> <ngroups> <x.bin> <m> <out.bin>   dump gate/up/y of fp64/i16/i8
//         --bench <pool.bin|groups.bin> <pool_groups> <groups_per_step> <steps> <threads> <variant> [--huge]
#include <immintrin.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <algorithm>
#include <thread>
#include <vector>

static constexpr int H = 2560, GRP = 128, NGRP = 5, INTER = 640;
static constexpr size_t GG_Q = 327680, GG_S = 10240, GD_Q = 163840, GD_S = 5120;
static constexpr size_t GRP_BYTES = GG_Q + GG_S + GD_Q + GD_S;
static constexpr int CHUNKS = H / 64;      // 40 chunks of 64 k in gate_up
static constexpr int GROUPS = H / 128;     // 20 scale groups
static constexpr int TILES_GU = 2 * GRP / 16;   // 16
static constexpr int TILES_DN = H / 16;         // 160
static constexpr int DN_CHUNKS = GRP / 64;      // 2
static constexpr int MAXM = 8;                  // engine's MAXM for the acth stride (jw layout)

static inline float f16_to_f32(uint16_t h) {
    _Float16 f;
    memcpy(&f, &h, 2);
    return (float)f;
}

// k index of byte slot b (0..63) inside a 64-k chunk of the repack_w4 word order
static const int kOff[4] = {0, 8, 1, 9};
static inline int perm_k(int c, int b) {
    const int w = b >> 2, e = b & 3;
    const int t = w >> 2, j = w & 3;
    return c * 64 + 16 * j + 2 * t + kOff[e];
}

// ---------------------------------------------------------------- activations
struct Act16 {
    alignas(64) int16_t q[CHUNKS][64];   // permuted per chunk, per-128-group scale (weights unsigned: nibble bias at flush)
    float s[GROUPS];
    int32_t sumq[GROUPS];                // sum of the 128 int16 activations of the group
    alignas(64) int16_t dq[DN_CHUNKS][64];  // down input (the 128 act values), one scale for the 128
    float ds;
    int32_t dsumq;                       // sum of the 128 int16 down activations
};
// Split-half activation layout for the fast kernel: per chunk, 8 ymm, each holding 8 int16 values
// duplicated in both halves so one madd_epi16 covers row g (low half) and row g+8 (high half) at once.
struct Act16s {
    alignas(64) int16_t q[CHUNKS][128];
    float s[GROUPS];
    int32_t sumq[GROUPS];
    alignas(64) int16_t dq[DN_CHUNKS][128];
    float ds;
    int32_t dsumq;
};

struct Act8 {
    alignas(64) int8_t q[CHUNKS][64];    // permuted per chunk, per-64 scale
    float s[CHUNKS];
    int32_t corr[CHUNKS];                // 8 * sum(q) of the chunk (nibble bias)
    alignas(64) int8_t dq[DN_CHUNKS][64];
    float ds[DN_CHUNKS];
    int32_t dcorr[DN_CHUNKS];
};

static void prep16(Act16& a, const float* x) {
    for (int gi = 0; gi < GROUPS; gi++) {
        float amax = 0.f;
        for (int k = 0; k < 128; k++) amax = std::fmax(amax, std::fabs(x[gi * 128 + k]));
        const float s = amax > 0.f ? amax / 32767.f : 1.f;
        a.s[gi] = s;
        const float inv = 1.f / s;
        int32_t sum = 0;
        for (int c = 2 * gi; c < 2 * gi + 2; c++)
            for (int b = 0; b < 64; b++) {
                float v = x[perm_k(c, b)] * inv;
                int q = (int)std::lrintf(v);
                if (q > 32767) q = 32767;
                if (q < -32767) q = -32767;
                a.q[c][b] = (int16_t)q;
                sum += q;
            }
        a.sumq[gi] = sum;
    }
}
static void prep16_dn(Act16& a, const float* act) {
    float amax = 0.f;
    for (int k = 0; k < 128; k++) amax = std::fmax(amax, std::fabs(act[k]));
    const float s = amax > 0.f ? amax / 32767.f : 1.f;
    a.ds = s;
    const float inv = 1.f / s;
    int32_t sum = 0;
    for (int c = 0; c < DN_CHUNKS; c++)
        for (int b = 0; b < 64; b++) {
            int q = (int)std::lrintf(act[perm_k(c, b)] * inv);
            if (q > 32767) q = 32767;
            if (q < -32767) q = -32767;
            a.dq[c][b] = (int16_t)q;
            sum += q;
        }
    a.dsumq = sum;
}
static void prep16s(Act16s& a, const float* x) {
    for (int gi = 0; gi < GROUPS; gi++) {
        float amax = 0.f;
        for (int k = 0; k < 128; k++) amax = std::fmax(amax, std::fabs(x[gi * 128 + k]));
        const float s = amax > 0.f ? amax / 32767.f : 1.f;
        a.s[gi] = s;
        const float inv = 1.f / s;
        int32_t sum = 0;
        for (int c = 2 * gi; c < 2 * gi + 2; c++) {
            int16_t tmp[64];
            for (int b = 0; b < 64; b++) {
                int q = (int)std::lrintf(x[perm_k(c, b)] * inv);
                if (q > 32767) q = 32767;
                if (q < -32767) q = -32767;
                tmp[b] = (int16_t)q;
                sum += q;
            }
            for (int i = 0; i < 8; i++)   // 8 slots per ymm half
                for (int j = 0; j < 8; j++) {
                    a.q[c][i * 16 + j] = tmp[i * 8 + j];
                    a.q[c][i * 16 + 8 + j] = tmp[i * 8 + j];
                }
        }
        a.sumq[gi] = sum;
    }
}
static void prep16s_dn(Act16s& a, const float* act) {
    float amax = 0.f;
    for (int k = 0; k < 128; k++) amax = std::fmax(amax, std::fabs(act[k]));
    const float s = amax > 0.f ? amax / 32767.f : 1.f;
    a.ds = s;
    const float inv = 1.f / s;
    int32_t sum = 0;
    for (int c = 0; c < DN_CHUNKS; c++) {
        int16_t tmp[64];
        for (int b = 0; b < 64; b++) {
            int q = (int)std::lrintf(act[perm_k(c, b)] * inv);
            if (q > 32767) q = 32767;
            if (q < -32767) q = -32767;
            tmp[b] = (int16_t)q;
            sum += q;
        }
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 8; j++) {
                a.dq[c][i * 16 + j] = tmp[i * 8 + j];
                a.dq[c][i * 16 + 8 + j] = tmp[i * 8 + j];
            }
    }
    a.dsumq = sum;
}

static void prep8(Act8& a, const float* x) {
    for (int c = 0; c < CHUNKS; c++) {
        float amax = 0.f;
        for (int b = 0; b < 64; b++) amax = std::fmax(amax, std::fabs(x[perm_k(c, b)]));
        const float s = amax > 0.f ? amax / 127.f : 1.f;
        a.s[c] = s;
        const float inv = 1.f / s;
        int32_t sum = 0;
        for (int b = 0; b < 64; b++) {
            int q = (int)std::lrintf(x[perm_k(c, b)] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            a.q[c][b] = (int8_t)q;
            sum += q;
        }
        a.corr[c] = 8 * sum;
    }
}
static void prep8_dn(Act8& a, const float* act) {
    for (int c = 0; c < DN_CHUNKS; c++) {
        float amax = 0.f;
        for (int b = 0; b < 64; b++) amax = std::fmax(amax, std::fabs(act[perm_k(c, b)]));
        const float s = amax > 0.f ? amax / 127.f : 1.f;
        a.ds[c] = s;
        const float inv = 1.f / s;
        int32_t sum = 0;
        for (int b = 0; b < 64; b++) {
            int q = (int)std::lrintf(act[perm_k(c, b)] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            a.dq[c][b] = (int8_t)q;
            sum += q;
        }
        a.dcorr[c] = 8 * sum;
    }
}

// ---------------------------------------------------------------- helpers
static inline float hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
static inline void expand_u(const __m256i v8, __m256i& lo, __m256i& hi) {
    lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v8));
    hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v8, 1));
}
static inline __m256i lo_nib(const __m256i v, const __m256i m0f) { return _mm256_and_si256(v, m0f); }
static inline __m256i hi_nib(const __m256i v, const __m256i m0f) {
    return _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f);
}

// ---------------------------------------------------------------- phase A: gate/up, int16 activations
// Weights stay unsigned 0..15 int16 (madd_epi16 treats them as positive); the -8 nibble bias is removed at the
// flush as -8 * sum(x) of the 128-group (one broadcast subtract from the 8 int32 lanes).
// Loop order is (tile, row-pair, 128-group, chunk) so that a row pair's accumulators live in ymm registers:
//   variant A (2 tokens per pass, 4 int32 + 4 float accumulators in registers, the group read twice, L3 resident)
//   variant B (4 tokens, 8 int32 accumulators in registers, scalar float accumulators flushed per group)
static const int kAuxTok = 2;
static int g_pf = 2;
static int g_nosilu = 0;   // tokens per pass of variant A

template <int NT>
static void gu16_a(const char* g, const Act16* act, int t0, float* gate, float* up, int m) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const uint16_t* gs = (const uint16_t*)(g + GG_Q);
    for (int tile = 0; tile < TILES_GU; tile++) {
        const char* tb = g + (size_t)tile * (CHUNKS * 512);
        const uint16_t* sp = gs + (size_t)tile * (GROUPS * 16);
        for (int gp = 0; gp < 8; gp++) {
            __m256 fg[NT], fu[NT];
#pragma GCC unroll 4
            for (int t = 0; t < NT; t++) fg[t] = fu[t] = _mm256_setzero_ps();
            for (int gi = 0; gi < GROUPS; gi++) {
                __m256i ig[NT], iu[NT];
#pragma GCC unroll 4
                for (int t = 0; t < NT; t++) ig[t] = iu[t] = _mm256_setzero_si256();
                for (int cc = 0; cc < 2; cc++) {
                    const int c = 2 * gi + cc;
                    const char* p = tb + (size_t)c * 512 + gp * 64;
                    const __m256i v0 = _mm256_loadu_si256((const __m256i*)p);
                    const __m256i v1 = _mm256_loadu_si256((const __m256i*)(p + 32));
                    __m256i w0, w1, w2, w3;
                    expand_u(lo_nib(v0, m0f), w0, w1);
                    expand_u(lo_nib(v1, m0f), w2, w3);
#pragma GCC unroll 4
                    for (int t = 0; t < NT; t++) {
                        const __m256i* ap = (const __m256i*)act[t0 + t].q[c];
                        ig[t] = _mm256_add_epi32(ig[t], _mm256_madd_epi16(w0, ap[0]));
                        ig[t] = _mm256_add_epi32(ig[t], _mm256_madd_epi16(w1, ap[1]));
                        ig[t] = _mm256_add_epi32(ig[t], _mm256_madd_epi16(w2, ap[2]));
                        ig[t] = _mm256_add_epi32(ig[t], _mm256_madd_epi16(w3, ap[3]));
                    }
                    expand_u(hi_nib(v0, m0f), w0, w1);
                    expand_u(hi_nib(v1, m0f), w2, w3);
#pragma GCC unroll 4
                    for (int t = 0; t < NT; t++) {
                        const __m256i* ap = (const __m256i*)act[t0 + t].q[c];
                        iu[t] = _mm256_add_epi32(iu[t], _mm256_madd_epi16(w0, ap[0]));
                        iu[t] = _mm256_add_epi32(iu[t], _mm256_madd_epi16(w1, ap[1]));
                        iu[t] = _mm256_add_epi32(iu[t], _mm256_madd_epi16(w2, ap[2]));
                        iu[t] = _mm256_add_epi32(iu[t], _mm256_madd_epi16(w3, ap[3]));
                    }
                }
                const float wsg = f16_to_f32(sp[gi * 16 + gp]), wsu = f16_to_f32(sp[gi * 16 + gp + 8]);
#pragma GCC unroll 4
                for (int t = 0; t < NT; t++) {
                    const float sc = act[t0 + t].s[gi];
                    const __m256i bias = _mm256_set1_epi32(act[t0 + t].sumq[gi]);
                    fg[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ig[t], bias)), _mm256_set1_ps(wsg * sc), fg[t]);
                    fu[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(iu[t], bias)), _mm256_set1_ps(wsu * sc), fu[t]);
                }
            }
#pragma GCC unroll 4
            for (int t = 0; t < NT; t++) {
                if (t0 + t < m) {
                    gate[(tile * 8 + gp) * m + t0 + t] = hsum_ps(fg[t]);
                    up[(tile * 8 + gp) * m + t0 + t] = hsum_ps(fu[t]);
                }
            }
        }
    }
}

static void gu16_b(const char* g, const Act16* act, int m, float* gate, float* up) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const uint16_t* gs = (const uint16_t*)(g + GG_Q);
    for (int tile = 0; tile < TILES_GU; tile++) {
        const char* tb = g + (size_t)tile * (CHUNKS * 512);
        const uint16_t* sp = gs + (size_t)tile * (GROUPS * 16);
        for (int gp = 0; gp < 8; gp++) {
            float sg[4] = {}, su[4] = {};
            for (int gi = 0; gi < GROUPS; gi++) {
                __m256i ig[4], iu[4];
#pragma GCC unroll 4
                for (int t = 0; t < 4; t++) ig[t] = iu[t] = _mm256_setzero_si256();
                if (gi + g_pf < GROUPS) {
                    const char* q = tb + (size_t)(2 * (gi + g_pf)) * 512 + gp * 64;
                    _mm_prefetch(q, _MM_HINT_T0);
                    _mm_prefetch(q + 512, _MM_HINT_T0);
                }
                for (int cc = 0; cc < 2; cc++) {
                    const int c = 2 * gi + cc;
                    const char* p = tb + (size_t)c * 512 + gp * 64;
                    const __m256i v0 = _mm256_loadu_si256((const __m256i*)p);
                    const __m256i v1 = _mm256_loadu_si256((const __m256i*)(p + 32));
                    __m256i w0, w1, w2, w3;
                    expand_u(lo_nib(v0, m0f), w0, w1);
                    expand_u(lo_nib(v1, m0f), w2, w3);
#pragma GCC unroll 4
                    for (int t = 0; t < 4; t++) {
                        const __m256i* ap = (const __m256i*)act[t].q[c];
                        ig[t] = _mm256_add_epi32(ig[t], _mm256_madd_epi16(w0, ap[0]));
                        ig[t] = _mm256_add_epi32(ig[t], _mm256_madd_epi16(w1, ap[1]));
                        ig[t] = _mm256_add_epi32(ig[t], _mm256_madd_epi16(w2, ap[2]));
                        ig[t] = _mm256_add_epi32(ig[t], _mm256_madd_epi16(w3, ap[3]));
                    }
                    expand_u(hi_nib(v0, m0f), w0, w1);
                    expand_u(hi_nib(v1, m0f), w2, w3);
#pragma GCC unroll 4
                    for (int t = 0; t < 4; t++) {
                        const __m256i* ap = (const __m256i*)act[t].q[c];
                        iu[t] = _mm256_add_epi32(iu[t], _mm256_madd_epi16(w0, ap[0]));
                        iu[t] = _mm256_add_epi32(iu[t], _mm256_madd_epi16(w1, ap[1]));
                        iu[t] = _mm256_add_epi32(iu[t], _mm256_madd_epi16(w2, ap[2]));
                        iu[t] = _mm256_add_epi32(iu[t], _mm256_madd_epi16(w3, ap[3]));
                    }
                }
                const float wsg = f16_to_f32(sp[gi * 16 + gp]), wsu = f16_to_f32(sp[gi * 16 + gp + 8]);
#pragma GCC unroll 4
                for (int t = 0; t < 4; t++) {
                    const float sc = act[t].s[gi];
                    const __m256i bias = _mm256_set1_epi32(act[t].sumq[gi]);
                    sg[t] += hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ig[t], bias))) * (wsg * sc);
                    su[t] += hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(iu[t], bias))) * (wsu * sc);
                }
            }
            for (int t = 0; t < 4; t++) {
                if (t < m) {
                    gate[(tile * 8 + gp) * m + t] = sg[t];
                    up[(tile * 8 + gp) * m + t] = su[t];
                }
            }
        }
    }
}

static int g_kvariant = 0;   // 0: variant A (2 tokens x 2 passes), 1: variant B (4 tokens, scalar flush)
static void gu16s(const char* g, const Act16s* act, float* gate, float* up);
static void dn16s(const char* g, const Act16s* act, float* y);
static void gu16(const char* g, const Act16* act, int m, float* gate, float* up) {
    if (g_kvariant == 0) {
        gu16_a<2>(g, act, 0, gate, up, m);
        if (m > 2) gu16_a<2>(g, act, 2, gate, up, m);
    } else {
        gu16_b(g, act, m, gate, up);
    }
}


// ---------------------------------------------------------------- split-half int16 kernels (4 tokens, no spills)
// One madd_epi16 covers both rows of a 16-row tile pair (low half = row g, high half = row g+8): 4 int32 + 4 float
// accumulators per row pair stay in ymm registers, all pointers advance by constants.
static inline void unpack_split(const char* p, __m256i& w0, __m256i& w1, const __m128i m0f) {
    const __m128i v = _mm_loadu_si128((const __m128i*)p);
    const __m128i lo = _mm_and_si128(v, m0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), m0f);
    const __m256i a = _mm256_cvtepu8_epi16(lo), b = _mm256_cvtepu8_epi16(hi);
    w0 = _mm256_permute2x128_si256(a, b, 0x20);
    w1 = _mm256_permute2x128_si256(a, b, 0x31);
}
static inline __m256 scale_pair(float sg, float su) {
    return _mm256_set_m128(_mm_set1_ps(su), _mm_set1_ps(sg));
}
static inline float hsum_lo(__m256 v) {   // sum of lanes 0..3 (row g)
    __m128 s = _mm256_castps256_ps128(v);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
static inline float hsum_hi(__m256 v) {   // sum of lanes 4..7 (row g+8)
    __m128 s = _mm256_extractf128_ps(v, 1);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static void gu16s(const char* g, const Act16s* act, float* gate, float* up) {   // m == 4
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const char* gs = g + GG_Q;
    const int16_t* a0 = act[0].q[0];
    const int16_t* a1 = act[1].q[0];
    const int16_t* a2 = act[2].q[0];
    const int16_t* a3 = act[3].q[0];
    for (int tile = 0; tile < TILES_GU; tile++) {
        const char* tb = g + (size_t)tile * (CHUNKS * 512);
        const char* sb = gs + (size_t)tile * (GROUPS * 16) * 2;
        for (int gp = 0; gp < 8; gp++) {
            __m256 f0 = _mm256_setzero_ps(), f1 = f0, f2 = f0, f3 = f0;
            const char* p = tb + gp * 64;
            for (int gi = 0; gi < GROUPS; gi++) {
                const int16_t* pa0 = a0 + (size_t)2 * gi * 128;
                const int16_t* pa1 = a1 + (size_t)2 * gi * 128;
                const int16_t* pa2 = a2 + (size_t)2 * gi * 128;
                const int16_t* pa3 = a3 + (size_t)2 * gi * 128;
                __m256i i0 = _mm256_setzero_si256(), i1 = i0, i2 = i0, i3 = i0;
                for (int cc = 0; cc < 2; cc++, p += 512) {
#pragma GCC unroll 4
                    for (int q = 0; q < 4; q++) {
                        __m256i w0, w1;
                        unpack_split(p + q * 16, w0, w1, m0f);
                        const __m256i* ap = (const __m256i*)(pa0 + cc * 128 + q * 32);
                        i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(w0, ap[0]));
                        i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(w1, ap[1]));
                        ap = (const __m256i*)(pa1 + cc * 128 + q * 32);
                        i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(w0, ap[0]));
                        i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(w1, ap[1]));
                        ap = (const __m256i*)(pa2 + cc * 128 + q * 32);
                        i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(w0, ap[0]));
                        i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(w1, ap[1]));
                        ap = (const __m256i*)(pa3 + cc * 128 + q * 32);
                        i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(w0, ap[0]));
                        i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(w1, ap[1]));
                    }
                }
                const float wsg = f16_to_f32(*(const uint16_t*)(sb + (gi * 16 + gp) * 2));
                const float wsu = f16_to_f32(*(const uint16_t*)(sb + (gi * 16 + gp + 8) * 2));
                const __m256 sc[4] = {scale_pair(wsg * act[0].s[gi], wsu * act[0].s[gi]),
                                      scale_pair(wsg * act[1].s[gi], wsu * act[1].s[gi]),
                                      scale_pair(wsg * act[2].s[gi], wsu * act[2].s[gi]),
                                      scale_pair(wsg * act[3].s[gi], wsu * act[3].s[gi])};
                const __m256i b0 = _mm256_set1_epi32(2 * act[0].sumq[gi]), b1 = _mm256_set1_epi32(2 * act[1].sumq[gi]);
                const __m256i b2 = _mm256_set1_epi32(2 * act[2].sumq[gi]), b3 = _mm256_set1_epi32(2 * act[3].sumq[gi]);
                i0 = _mm256_sub_epi32(i0, b0);
                i1 = _mm256_sub_epi32(i1, b1); i2 = _mm256_sub_epi32(i2, b2); i3 = _mm256_sub_epi32(i3, b3);
                f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0), sc[0], f0);
                f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1), sc[1], f1);
                f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i2), sc[2], f2);
                f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i3), sc[3], f3);
            }
            const int col = tile * 8 + gp;
            gate[col * 4 + 0] = hsum_lo(f0); up[col * 4 + 0] = hsum_hi(f0);
            gate[col * 4 + 1] = hsum_lo(f1); up[col * 4 + 1] = hsum_hi(f1);
            gate[col * 4 + 2] = hsum_lo(f2); up[col * 4 + 2] = hsum_hi(f2);
            gate[col * 4 + 3] = hsum_lo(f3); up[col * 4 + 3] = hsum_hi(f3);
        }
    }
}

static void dn16s(const char* g, const Act16s* act, float* y) {   // m == 4
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const char* dq = g + GG_Q + GG_S;
    const char* ds = g + GG_Q + GG_S + GD_Q;
    const int16_t* a0 = act[0].dq[0];
    const int16_t* a1 = act[1].dq[0];
    const int16_t* a2 = act[2].dq[0];
    const int16_t* a3 = act[3].dq[0];
    for (int tile = 0; tile < TILES_DN; tile++) {
        const char* tb = dq + (size_t)tile * (DN_CHUNKS * 512);
        const char* sb = ds + (size_t)tile * 16 * 2;
        for (int gp = 0; gp < 8; gp++) {
            __m256i i0 = _mm256_setzero_si256(), i1 = i0, i2 = i0, i3 = i0;
            const char* p = tb + gp * 64;
            for (int cc = 0; cc < 2; cc++, p += 512) {
#pragma GCC unroll 4
                for (int q = 0; q < 4; q++) {
                    __m256i w0, w1;
                    unpack_split(p + q * 16, w0, w1, m0f);
                    const __m256i* ap = (const __m256i*)(a0 + cc * 128 + q * 32);
                    i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(w0, ap[0]));
                    i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(w1, ap[1]));
                    ap = (const __m256i*)(a1 + cc * 128 + q * 32);
                    i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(w0, ap[0]));
                    i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(w1, ap[1]));
                    ap = (const __m256i*)(a2 + cc * 128 + q * 32);
                    i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(w0, ap[0]));
                    i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(w1, ap[1]));
                    ap = (const __m256i*)(a3 + cc * 128 + q * 32);
                    i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(w0, ap[0]));
                    i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(w1, ap[1]));
                }
            }
            const float sg = f16_to_f32(*(const uint16_t*)(sb + gp * 2));
            const float su = f16_to_f32(*(const uint16_t*)(sb + (gp + 8) * 2));
            const float s0 = sg * act[0].ds, u0 = su * act[0].ds;
            const int col = tile * 16 + gp;
            __m256 t0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(i0, _mm256_set1_epi32(2 * act[0].dsumq)));
            y[col * 4 + 0] = hsum_lo(t0) * s0; y[(col + 8) * 4 + 0] = hsum_hi(t0) * u0;
            __m256 t1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(i1, _mm256_set1_epi32(2 * act[1].dsumq)));
            y[col * 4 + 1] = hsum_lo(t1) * (sg * act[1].ds); y[(col + 8) * 4 + 1] = hsum_hi(t1) * (su * act[1].ds);
            __m256 t2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(i2, _mm256_set1_epi32(2 * act[2].dsumq)));
            y[col * 4 + 2] = hsum_lo(t2) * (sg * act[2].ds); y[(col + 8) * 4 + 2] = hsum_hi(t2) * (su * act[2].ds);
            __m256 t3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(i3, _mm256_set1_epi32(2 * act[3].dsumq)));
            y[col * 4 + 3] = hsum_lo(t3) * (sg * act[3].ds); y[(col + 8) * 4 + 3] = hsum_hi(t3) * (su * act[3].ds);
        }
    }
}


// ---------------------------------------------------------------- tuned int16 kernels (m == 4, Act16)
// Numerically identical to gu16/dn16. Per row pair the two rows are walked in two passes (row g, then row g+8):
// each pass needs only 4 int32 + 4 float accumulators + 4 unpacked weight vectors, so nothing spills.
// ~98 instructions per 64 B block: 18 unpack + 32 vpmaddwd + 32 vpaddd + 16 flush.
static void gu16y(const char* g, const Act16* act, float* gate, float* up) {   // m == 4
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const char* gs = g + GG_Q;
    const int16_t* A[4] = {act[0].q[0], act[1].q[0], act[2].q[0], act[3].q[0]};
    const float* S[4] = {act[0].s, act[1].s, act[2].s, act[3].s};
    const int32_t* Q[4] = {act[0].sumq, act[1].sumq, act[2].sumq, act[3].sumq};
    for (int tile = 0; tile < TILES_GU; tile++) {
        const char* tb = g + (size_t)tile * (CHUNKS * 512);
        const char* sb = gs + (size_t)tile * (GROUPS * 16) * 2;
        for (int gp = 0; gp < 8; gp++) {
            for (int row = 0; row < 2; row++) {   // 0 = row g (low nibbles), 1 = row g+8 (high nibbles)
                __m256 f0 = _mm256_setzero_ps(), f1 = f0, f2 = f0, f3 = f0;
                const char* bp = tb + gp * 64;
                for (int gi = 0; gi < GROUPS; gi++) {
                    __m256i i0 = _mm256_setzero_si256(), i1 = i0, i2 = i0, i3 = i0;
                    const char* p = bp + (size_t)(2 * gi) * 512;
#pragma GCC unroll 2
                    for (int cc = 0; cc < 2; cc++, p += 512) {
                        const __m256i v0 = _mm256_loadu_si256((const __m256i*)p);
                        const __m256i v1 = _mm256_loadu_si256((const __m256i*)(p + 32));
                        __m256i nb0, nb1;
                        if (row == 0) {
                            nb0 = _mm256_and_si256(v0, m0f);
                            nb1 = _mm256_and_si256(v1, m0f);
                        } else {
                            nb0 = _mm256_and_si256(_mm256_srli_epi16(v0, 4), m0f);
                            nb1 = _mm256_and_si256(_mm256_srli_epi16(v1, 4), m0f);
                        }
                        __m256i w0, w1, w2, w3;
                        expand_u(nb0, w0, w1);
                        expand_u(nb1, w2, w3);
                        const int16_t* q0 = A[0] + (size_t)(2 * gi + cc) * 64;
                        const int16_t* q1 = A[1] + (size_t)(2 * gi + cc) * 64;
                        const int16_t* q2 = A[2] + (size_t)(2 * gi + cc) * 64;
                        const int16_t* q3 = A[3] + (size_t)(2 * gi + cc) * 64;
                        const __m256i* a;
                        a = (const __m256i*)q0;
                        i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(w0, a[0]));
                        i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(w1, a[1]));
                        i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(w2, a[2]));
                        i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(w3, a[3]));
                        a = (const __m256i*)q1;
                        i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(w0, a[0]));
                        i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(w1, a[1]));
                        i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(w2, a[2]));
                        i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(w3, a[3]));
                        a = (const __m256i*)q2;
                        i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(w0, a[0]));
                        i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(w1, a[1]));
                        i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(w2, a[2]));
                        i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(w3, a[3]));
                        a = (const __m256i*)q3;
                        i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(w0, a[0]));
                        i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(w1, a[1]));
                        i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(w2, a[2]));
                        i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(w3, a[3]));
                    }
                    const float wsc = f16_to_f32(*(const uint16_t*)(sb + ((gi * 16 + gp + row * 8) * 2)));
                    f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i0, _mm256_set1_epi32(Q[0][gi]))),
                                         _mm256_set1_ps(wsc * S[0][gi]), f0);
                    f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i1, _mm256_set1_epi32(Q[1][gi]))),
                                         _mm256_set1_ps(wsc * S[1][gi]), f1);
                    f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i2, _mm256_set1_epi32(Q[2][gi]))),
                                         _mm256_set1_ps(wsc * S[2][gi]), f2);
                    f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i3, _mm256_set1_epi32(Q[3][gi]))),
                                         _mm256_set1_ps(wsc * S[3][gi]), f3);
                }
                const int col = tile * 8 + gp;
                float* dst = row == 0 ? gate : up;
                dst[col * 4 + 0] = hsum_ps(f0);
                dst[col * 4 + 1] = hsum_ps(f1);
                dst[col * 4 + 2] = hsum_ps(f2);
                dst[col * 4 + 3] = hsum_ps(f3);
            }
        }
    }
}

static void dn16y(const char* g, const Act16* act, float* y) {   // m == 4
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const char* dq = g + GG_Q + GG_S;
    const char* ds = g + GG_Q + GG_S + GD_Q;
    const int16_t* A[4] = {act[0].dq[0], act[1].dq[0], act[2].dq[0], act[3].dq[0]};
    for (int tile = 0; tile < TILES_DN; tile++) {
        const char* tb = dq + (size_t)tile * (DN_CHUNKS * 512);
        const char* sb = ds + (size_t)tile * 16 * 2;
        for (int gp = 0; gp < 8; gp++) {
            for (int row = 0; row < 2; row++) {
                __m256i i0 = _mm256_setzero_si256(), i1 = i0, i2 = i0, i3 = i0;
                const char* p = tb + gp * 64;
#pragma GCC unroll 2
                for (int cc = 0; cc < 2; cc++, p += 512) {
                    const __m256i v0 = _mm256_loadu_si256((const __m256i*)p);
                    const __m256i v1 = _mm256_loadu_si256((const __m256i*)(p + 32));
                    __m256i nb0, nb1;
                    if (row == 0) {
                        nb0 = _mm256_and_si256(v0, m0f);
                        nb1 = _mm256_and_si256(v1, m0f);
                    } else {
                        nb0 = _mm256_and_si256(_mm256_srli_epi16(v0, 4), m0f);
                        nb1 = _mm256_and_si256(_mm256_srli_epi16(v1, 4), m0f);
                    }
                    __m256i w0, w1, w2, w3;
                    expand_u(nb0, w0, w1);
                    expand_u(nb1, w2, w3);
                    const __m256i* a;
                    a = (const __m256i*)(A[0] + cc * 64);
                    i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(w0, a[0]));
                    i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(w1, a[1]));
                    i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(w2, a[2]));
                    i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(w3, a[3]));
                    a = (const __m256i*)(A[1] + cc * 64);
                    i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(w0, a[0]));
                    i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(w1, a[1]));
                    i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(w2, a[2]));
                    i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(w3, a[3]));
                    a = (const __m256i*)(A[2] + cc * 64);
                    i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(w0, a[0]));
                    i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(w1, a[1]));
                    i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(w2, a[2]));
                    i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(w3, a[3]));
                    a = (const __m256i*)(A[3] + cc * 64);
                    i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(w0, a[0]));
                    i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(w1, a[1]));
                    i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(w2, a[2]));
                    i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(w3, a[3]));
                }
                const float wsc = f16_to_f32(*(const uint16_t*)(sb + (gp + row * 8) * 2));
                const int r = tile * 16 + gp + row * 8;
                const __m256i b0 = _mm256_set1_epi32(act[0].dsumq), b1 = _mm256_set1_epi32(act[1].dsumq);
                const __m256i b2 = _mm256_set1_epi32(act[2].dsumq), b3 = _mm256_set1_epi32(act[3].dsumq);
                y[r * 4 + 0] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i0, b0))) * (wsc * act[0].ds);
                y[r * 4 + 1] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i1, b1))) * (wsc * act[1].ds);
                y[r * 4 + 2] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i2, b2))) * (wsc * act[2].ds);
                y[r * 4 + 3] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i3, b3))) * (wsc * act[3].ds);
            }
        }
    }
}


// ---------------------------------------------------------------- 16-byte sub-block int16 kernels (m == 4, Act16)
// One 16-byte load gives 16 weight slots (row g in the low nibbles, row g+8 in the high); cvtepu8_epi16 needs no
// lane extraction, and 8 int32 accumulators + 2 weight vectors fit the registers with room to spare.
static void gu16z(const char* g, const Act16* act, float* gate, float* up) {   // m == 4
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const char* gs = g + GG_Q;
    const int16_t* A0 = act[0].q[0];
    const int16_t* A1 = act[1].q[0];
    const int16_t* A2 = act[2].q[0];
    const int16_t* A3 = act[3].q[0];
    for (int tile = 0; tile < TILES_GU; tile++) {
        const char* tb = g + (size_t)tile * (CHUNKS * 512);
        const char* sb = gs + (size_t)tile * (GROUPS * 16) * 2;
        for (int gp = 0; gp < 8; gp++) {
            __m256 fg0 = _mm256_setzero_ps(), fg1 = fg0, fg2 = fg0, fg3 = fg0;
            __m256 fu0 = fg0, fu1 = fg0, fu2 = fg0, fu3 = fg0;
            const char* bp = tb + gp * 64;
            for (int gi = 0; gi < GROUPS; gi++) {
                __m256i ig0 = _mm256_setzero_si256(), ig1 = ig0, ig2 = ig0, ig3 = ig0;
                __m256i iu0 = ig0, iu1 = ig0, iu2 = ig0, iu3 = ig0;
#pragma GCC unroll 2
                for (int cc = 0; cc < 2; cc++) {
                    const char* p = bp + (size_t)(2 * gi + cc) * 512;
                    const int16_t* q0 = A0 + (size_t)(2 * gi + cc) * 64;
                    const int16_t* q1 = A1 + (size_t)(2 * gi + cc) * 64;
                    const int16_t* q2 = A2 + (size_t)(2 * gi + cc) * 64;
                    const int16_t* q3 = A3 + (size_t)(2 * gi + cc) * 64;
#pragma GCC unroll 4
                    for (int sub = 0; sub < 4; sub++) {
                        const __m128i v = _mm_loadu_si128((const __m128i*)(p + sub * 16));
                        const __m256i wl = _mm256_cvtepu8_epi16(_mm_and_si128(v, m0f));
                        const __m256i wh = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(v, 4), m0f));
                        const __m256i a0 = *(const __m256i*)(q0 + sub * 16);
                        const __m256i a1 = *(const __m256i*)(q1 + sub * 16);
                        const __m256i a2 = *(const __m256i*)(q2 + sub * 16);
                        const __m256i a3 = *(const __m256i*)(q3 + sub * 16);
                        ig0 = _mm256_add_epi32(ig0, _mm256_madd_epi16(wl, a0));
                        ig1 = _mm256_add_epi32(ig1, _mm256_madd_epi16(wl, a1));
                        ig2 = _mm256_add_epi32(ig2, _mm256_madd_epi16(wl, a2));
                        ig3 = _mm256_add_epi32(ig3, _mm256_madd_epi16(wl, a3));
                        iu0 = _mm256_add_epi32(iu0, _mm256_madd_epi16(wh, a0));
                        iu1 = _mm256_add_epi32(iu1, _mm256_madd_epi16(wh, a1));
                        iu2 = _mm256_add_epi32(iu2, _mm256_madd_epi16(wh, a2));
                        iu3 = _mm256_add_epi32(iu3, _mm256_madd_epi16(wh, a3));
                    }
                }
                const float wsg = f16_to_f32(*(const uint16_t*)(sb + (gi * 16 + gp) * 2));
                const float wsu = f16_to_f32(*(const uint16_t*)(sb + (gi * 16 + gp + 8) * 2));
                fg0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ig0, _mm256_set1_epi32(act[0].sumq[gi]))),
                                      _mm256_set1_ps(wsg * act[0].s[gi]), fg0);
                fg1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ig1, _mm256_set1_epi32(act[1].sumq[gi]))),
                                      _mm256_set1_ps(wsg * act[1].s[gi]), fg1);
                fg2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ig2, _mm256_set1_epi32(act[2].sumq[gi]))),
                                      _mm256_set1_ps(wsg * act[2].s[gi]), fg2);
                fg3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ig3, _mm256_set1_epi32(act[3].sumq[gi]))),
                                      _mm256_set1_ps(wsg * act[3].s[gi]), fg3);
                fu0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(iu0, _mm256_set1_epi32(act[0].sumq[gi]))),
                                      _mm256_set1_ps(wsu * act[0].s[gi]), fu0);
                fu1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(iu1, _mm256_set1_epi32(act[1].sumq[gi]))),
                                      _mm256_set1_ps(wsu * act[1].s[gi]), fu1);
                fu2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(iu2, _mm256_set1_epi32(act[2].sumq[gi]))),
                                      _mm256_set1_ps(wsu * act[2].s[gi]), fu2);
                fu3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(iu3, _mm256_set1_epi32(act[3].sumq[gi]))),
                                      _mm256_set1_ps(wsu * act[3].s[gi]), fu3);
            }
            const int col = tile * 8 + gp;
            gate[col * 4 + 0] = hsum_ps(fg0); up[col * 4 + 0] = hsum_ps(fu0);
            gate[col * 4 + 1] = hsum_ps(fg1); up[col * 4 + 1] = hsum_ps(fu1);
            gate[col * 4 + 2] = hsum_ps(fg2); up[col * 4 + 2] = hsum_ps(fu2);
            gate[col * 4 + 3] = hsum_ps(fg3); up[col * 4 + 3] = hsum_ps(fu3);
        }
    }
}

static void dn16z(const char* g, const Act16* act, float* y) {   // m == 4
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const char* dq = g + GG_Q + GG_S;
    const char* ds = g + GG_Q + GG_S + GD_Q;
    const int16_t* A0 = act[0].dq[0];
    const int16_t* A1 = act[1].dq[0];
    const int16_t* A2 = act[2].dq[0];
    const int16_t* A3 = act[3].dq[0];
    for (int tile = 0; tile < TILES_DN; tile++) {
        const char* tb = dq + (size_t)tile * (DN_CHUNKS * 512);
        const char* sb = ds + (size_t)tile * 16 * 2;
        for (int gp = 0; gp < 8; gp++) {
            __m256i ig0 = _mm256_setzero_si256(), ig1 = ig0, ig2 = ig0, ig3 = ig0;
            __m256i iu0 = ig0, iu1 = ig0, iu2 = ig0, iu3 = ig0;
            const char* bp = tb + gp * 64;
#pragma GCC unroll 2
            for (int cc = 0; cc < 2; cc++) {
                const char* p = bp + (size_t)cc * 512;
#pragma GCC unroll 4
                for (int sub = 0; sub < 4; sub++) {
                    const __m128i v = _mm_loadu_si128((const __m128i*)(p + sub * 16));
                    const __m256i wl = _mm256_cvtepu8_epi16(_mm_and_si128(v, m0f));
                    const __m256i wh = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(v, 4), m0f));
                    const __m256i a0 = *(const __m256i*)(A0 + cc * 64 + sub * 16);
                    const __m256i a1 = *(const __m256i*)(A1 + cc * 64 + sub * 16);
                    const __m256i a2 = *(const __m256i*)(A2 + cc * 64 + sub * 16);
                    const __m256i a3 = *(const __m256i*)(A3 + cc * 64 + sub * 16);
                    ig0 = _mm256_add_epi32(ig0, _mm256_madd_epi16(wl, a0));
                    ig1 = _mm256_add_epi32(ig1, _mm256_madd_epi16(wl, a1));
                    ig2 = _mm256_add_epi32(ig2, _mm256_madd_epi16(wl, a2));
                    ig3 = _mm256_add_epi32(ig3, _mm256_madd_epi16(wl, a3));
                    iu0 = _mm256_add_epi32(iu0, _mm256_madd_epi16(wh, a0));
                    iu1 = _mm256_add_epi32(iu1, _mm256_madd_epi16(wh, a1));
                    iu2 = _mm256_add_epi32(iu2, _mm256_madd_epi16(wh, a2));
                    iu3 = _mm256_add_epi32(iu3, _mm256_madd_epi16(wh, a3));
                }
            }
            const float sg = f16_to_f32(*(const uint16_t*)(sb + gp * 2));
            const float su = f16_to_f32(*(const uint16_t*)(sb + (gp + 8) * 2));
            const int r = tile * 16 + gp;
            y[r * 4 + 0] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ig0, _mm256_set1_epi32(act[0].dsumq)))) * sg * act[0].ds;
            y[r * 4 + 1] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ig1, _mm256_set1_epi32(act[1].dsumq)))) * sg * act[1].ds;
            y[r * 4 + 2] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ig2, _mm256_set1_epi32(act[2].dsumq)))) * sg * act[2].ds;
            y[r * 4 + 3] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ig3, _mm256_set1_epi32(act[3].dsumq)))) * sg * act[3].ds;
            const int r8 = r + 8;
            y[r8 * 4 + 0] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(iu0, _mm256_set1_epi32(act[0].dsumq)))) * su * act[0].ds;
            y[r8 * 4 + 1] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(iu1, _mm256_set1_epi32(act[1].dsumq)))) * su * act[1].ds;
            y[r8 * 4 + 2] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(iu2, _mm256_set1_epi32(act[2].dsumq)))) * su * act[2].ds;
            y[r8 * 4 + 3] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(iu3, _mm256_set1_epi32(act[3].dsumq)))) * su * act[3].ds;
        }
    }
}


// ---------------------------------------------------------------- 2-token row-split int16 kernels (Act16)
// 2 int32 + 2 float accumulators + 2 weight vectors per pass: nothing spills. Two token pairs = two passes over the
// group (the second pass reads from L2/L3).
template <int NT>
static void gu16w_pass(const char* g, const Act16* act, int t0, float* gate, float* up) {
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const char* gs = g + GG_Q;
    const int16_t* A0 = act[t0].q[0];
    const int16_t* A1 = act[t0 + 1].q[0];
    const float *S0 = act[t0].s, *S1 = act[t0 + 1].s;
    const int32_t *Q0 = act[t0].sumq, *Q1 = act[t0 + 1].sumq;
    for (int tile = 0; tile < TILES_GU; tile++) {
        const char* tb = g + (size_t)tile * (CHUNKS * 512);
        const char* sb = gs + (size_t)tile * (GROUPS * 16) * 2;
        for (int gp = 0; gp < 8; gp++) {
            __m256 fg0 = _mm256_setzero_ps(), fg1 = fg0, fu0 = fg0, fu1 = fg0;
            const char* bp = tb + gp * 64;
            for (int gi = 0; gi < GROUPS; gi++) {
                __m256i ig0 = _mm256_setzero_si256(), ig1 = ig0, iu0 = ig0, iu1 = ig0;
#pragma GCC unroll 2
                for (int cc = 0; cc < 2; cc++) {
                    const char* p = bp + (size_t)(2 * gi + cc) * 512;
                    const int16_t* q0 = A0 + (size_t)(2 * gi + cc) * 64;
                    const int16_t* q1 = A1 + (size_t)(2 * gi + cc) * 64;
#pragma GCC unroll 4
                    for (int sub = 0; sub < 4; sub++) {
                        const __m128i v = _mm_loadu_si128((const __m128i*)(p + sub * 16));
                        const __m256i wl = _mm256_cvtepu8_epi16(_mm_and_si128(v, m0f));
                        const __m256i wh = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(v, 4), m0f));
                        const __m256i a0 = *(const __m256i*)(q0 + sub * 16);
                        const __m256i a1 = *(const __m256i*)(q1 + sub * 16);
                        ig0 = _mm256_add_epi32(ig0, _mm256_madd_epi16(wl, a0));
                        ig1 = _mm256_add_epi32(ig1, _mm256_madd_epi16(wl, a1));
                        iu0 = _mm256_add_epi32(iu0, _mm256_madd_epi16(wh, a0));
                        iu1 = _mm256_add_epi32(iu1, _mm256_madd_epi16(wh, a1));
                    }
                }
                const float wsg = f16_to_f32(*(const uint16_t*)(sb + (gi * 16 + gp) * 2));
                const float wsu = f16_to_f32(*(const uint16_t*)(sb + (gi * 16 + gp + 8) * 2));
                const __m256i b0 = _mm256_set1_epi32(Q0[gi]), b1 = _mm256_set1_epi32(Q1[gi]);
                fg0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ig0, b0)), _mm256_set1_ps(wsg * S0[gi]), fg0);
                fg1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ig1, b1)), _mm256_set1_ps(wsg * S1[gi]), fg1);
                fu0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(iu0, b0)), _mm256_set1_ps(wsu * S0[gi]), fu0);
                fu1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(iu1, b1)), _mm256_set1_ps(wsu * S1[gi]), fu1);
            }
            const int col = tile * 8 + gp;
            gate[col * 4 + 0 + t0] = hsum_ps(fg0);
            gate[col * 4 + 1 + t0] = hsum_ps(fg1);
            up[col * 4 + 0 + t0] = hsum_ps(fu0);
            up[col * 4 + 1 + t0] = hsum_ps(fu1);
        }
    }
}
template <int NT>
static void dn16w_pass(const char* g, const Act16* act, int t0, float* y) {
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const char* dq = g + GG_Q + GG_S;
    const char* ds = g + GG_Q + GG_S + GD_Q;
    const int16_t* A0 = act[t0].dq[0];
    const int16_t* A1 = act[t0 + 1].dq[0];
    for (int tile = 0; tile < TILES_DN; tile++) {
        const char* tb = dq + (size_t)tile * (DN_CHUNKS * 512);
        const char* sb = ds + (size_t)tile * 16 * 2;
        for (int gp = 0; gp < 8; gp++) {
            __m256i ig0 = _mm256_setzero_si256(), ig1 = ig0, iu0 = ig0, iu1 = ig0;
            const char* bp = tb + gp * 64;
#pragma GCC unroll 2
            for (int cc = 0; cc < 2; cc++) {
                const char* p = bp + (size_t)cc * 512;
#pragma GCC unroll 4
                for (int sub = 0; sub < 4; sub++) {
                    const __m128i v = _mm_loadu_si128((const __m128i*)(p + sub * 16));
                    const __m256i wl = _mm256_cvtepu8_epi16(_mm_and_si128(v, m0f));
                    const __m256i wh = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(v, 4), m0f));
                    const __m256i a0 = *(const __m256i*)(A0 + cc * 64 + sub * 16);
                    const __m256i a1 = *(const __m256i*)(A1 + cc * 64 + sub * 16);
                    ig0 = _mm256_add_epi32(ig0, _mm256_madd_epi16(wl, a0));
                    ig1 = _mm256_add_epi32(ig1, _mm256_madd_epi16(wl, a1));
                    iu0 = _mm256_add_epi32(iu0, _mm256_madd_epi16(wh, a0));
                    iu1 = _mm256_add_epi32(iu1, _mm256_madd_epi16(wh, a1));
                }
            }
            const float sg = f16_to_f32(*(const uint16_t*)(sb + gp * 2));
            const float su = f16_to_f32(*(const uint16_t*)(sb + (gp + 8) * 2));
            const int r = tile * 16 + gp, r8 = r + 8;
            y[r * 4 + 0 + t0] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ig0, _mm256_set1_epi32(act[t0].dsumq)))) * sg * act[t0].ds;
            y[r * 4 + 1 + t0] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ig1, _mm256_set1_epi32(act[t0 + 1].dsumq)))) * sg * act[t0 + 1].ds;
            y[r8 * 4 + 0 + t0] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(iu0, _mm256_set1_epi32(act[t0].dsumq)))) * su * act[t0].ds;
            y[r8 * 4 + 1 + t0] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(iu1, _mm256_set1_epi32(act[t0 + 1].dsumq)))) * su * act[t0 + 1].ds;
        }
    }
}
static void gu16w(const char* g, const Act16* act, float* gate, float* up) {
    gu16w_pass<2>(g, act, 0, gate, up);
    gu16w_pass<2>(g, act, 2, gate, up);
}
static void dn16w(const char* g, const Act16* act, float* y) {
    dn16w_pass<2>(g, act, 0, y);
    dn16w_pass<2>(g, act, 2, y);
}


// ---------------------------------------------------------------- hand-scheduled asm kernels (lane_asm.S)
struct ActP {
    alignas(64) int16_t q[CHUNKS][4][64];       // [chunk][token][64] permuted int16
    alignas(64) float s[GROUPS][4];             // [gi][token]
    alignas(64) int32_t sumq[GROUPS][4];
    alignas(64) int16_t dq[DN_CHUNKS][4][64];
    float ds[4];
    int32_t dsumq[4];
};
struct GuArgs {
    const char* p;
    const int16_t* act;
    const float* s;
    const int32_t* q;
    const char* sp;
    float* out;
    int ngi;
    int shift;
    const char* pf;
};
struct DnArgs {
    const char* p;
    const int16_t* act;
    const float* ds;
    const int32_t* dsumq;
    const char* sp;
    float* out;
    int shift;
    const char* pf;
};
extern "C" void gu_row_asm(const GuArgs* a);
extern "C" void dn_row_asm(const DnArgs* a);
struct DnTileArgs {
    const char* p;
    const int16_t* act;
    const float* ds;
    const int32_t* dsumq;
    const char* sp;
    float* out;
};
extern "C" void dn_tile_asm(const DnTileArgs* a);

static void prep_actp(ActP& a, const float* x) {
    for (int gi = 0; gi < GROUPS; gi++) {
        float amax = 0.f;
        for (int k = 0; k < 128; k++) amax = std::fmax(amax, std::fabs(x[gi * 128 + k]));
        const float s = amax > 0.f ? amax / 32767.f : 1.f;
        const float inv = 1.f / s;
        int32_t sum = 0;
        for (int t = 0; t < 4; t++) a.s[gi][t] = s;
        for (int c = 2 * gi; c < 2 * gi + 2; c++)
            for (int b = 0; b < 64; b++) {
                int q = (int)std::lrintf(x[perm_k(c, b)] * inv);
                if (q > 32767) q = 32767;
                if (q < -32767) q = -32767;
                for (int t = 0; t < 4; t++) a.q[c][t][b] = (int16_t)q;
                sum += q;
            }
        for (int t = 0; t < 4; t++) a.sumq[gi][t] = sum;
    }
}
// per-token activations (each token has its own x and thus its own quantisation / scales)
static void prep_actp_tok(ActP& a, const float* const* xs) {
    for (int gi = 0; gi < GROUPS; gi++) {
        float amax[4] = {}, sc[4];
        for (int t = 0; t < 4; t++)
            for (int k = 0; k < 128; k++) amax[t] = std::fmax(amax[t], std::fabs(xs[t][gi * 128 + k]));
        for (int t = 0; t < 4; t++) {
            sc[t] = amax[t] > 0.f ? amax[t] / 32767.f : 1.f;
            a.s[gi][t] = sc[t];
        }
        int32_t sum[4] = {};
        for (int c = 2 * gi; c < 2 * gi + 2; c++)
            for (int t = 0; t < 4; t++)
                for (int b = 0; b < 64; b++) {
                    int q = (int)std::lrintf(xs[t][perm_k(c, b)] * (1.f / sc[t]));
                    if (q > 32767) q = 32767;
                    if (q < -32767) q = -32767;
                    a.q[c][t][b] = (int16_t)q;
                    sum[t] += q;
                }
        for (int t = 0; t < 4; t++) a.sumq[gi][t] = sum[t];
    }
}
static void prep_actp_dn(ActP& a, const float* const* act) {
    for (int t = 0; t < 4; t++) {
        float amax = 0.f;
        for (int k = 0; k < 128; k++) amax = std::fmax(amax, std::fabs(act[t][k]));
        const float s = amax > 0.f ? amax / 32767.f : 1.f;
        a.ds[t] = s;
        const float inv = 1.f / s;
        int32_t sum = 0;
        for (int c = 0; c < DN_CHUNKS; c++)
            for (int b = 0; b < 64; b++) {
                int q = (int)std::lrintf(act[t][perm_k(c, b)] * inv);
                if (q > 32767) q = 32767;
                if (q < -32767) q = -32767;
                a.dq[c][t][b] = (int16_t)q;
                sum += q;
            }
        a.dsumq[t] = sum;
    }
}

static void gu16asm(const char* g, const ActP* act, float* gate, float* up) {   // m == 4
    const char* gs = g + GG_Q;
    float outg[4], outu[4];
    for (int tile = 0; tile < TILES_GU; tile++) {
        const char* tb = g + (size_t)tile * (CHUNKS * 512);
        const char* sb = gs + (size_t)tile * (GROUPS * 16) * 2;
        for (int gp = 0; gp < 8; gp++) {
            for (int row = 0; row < 2; row++) {
                GuArgs a;
                a.p = tb + gp * 64;
                a.act = act->q[0][0];
                a.s = act->s[0];
                a.q = act->sumq[0];
                a.sp = sb + (gp + row * 8) * 2;
                a.out = row == 0 ? outg : outu;
                a.ngi = GROUPS;
                a.shift = row;
                a.pf = gp < 7 ? tb + (gp + 1) * 64 : g + (size_t)((tile + 1) % TILES_GU) * (CHUNKS * 512);
                gu_row_asm(&a);
            }
            const int col = tile * 8 + gp;
            for (int t = 0; t < 4; t++) {
                gate[col * 4 + t] = outg[t];
                up[col * 4 + t] = outu[t];
            }
        }
    }
}
static void dn16asm(const char* g, const ActP* act, float* y) {   // m == 4, one call per 16-row tile
    const char* dq = g + GG_Q + GG_S;
    const char* ds = g + GG_Q + GG_S + GD_Q;
    for (int tile = 0; tile < TILES_DN; tile++) {
        DnTileArgs a;
        a.p = dq + (size_t)tile * (DN_CHUNKS * 512);
        a.act = act->dq[0][0];
        a.ds = act->ds;
        a.dsumq = act->dsumq;
        a.sp = ds + (size_t)tile * 16 * 2;
        a.out = y + (size_t)tile * 16 * 4;
        dn_tile_asm(&a);
    }
}


// ---------------------------------------------------------------- tile-parallel bench (variant i16t)
// Task granularity = one 20 KiB gate_up tile (or 20 down tiles) instead of a whole 507 KiB group, so many threads
// read one group at once in contiguous streams (the llama.cpp/ggml row-split idea) -> far more memory
// parallelism. Groups are handled in batches: [gu tiles] | barrier | [act + prep] | barrier | [down] | barrier.
struct TileBench {
    // per-batch state
    std::atomic<int> next{0};
    std::atomic<int> arrived{0};
    std::atomic<int> phase{0};
    int nthr = 0;
    void barrier(int n) {
        arrived.fetch_add(1);
        while (arrived.load() < n) _mm_pause();
    }
};

static void gu_tile_asm(const char* g, int tile, const ActP* act, float* gate, float* up) {
    const char* gs = g + GG_Q;
    const char* tb = g + (size_t)tile * (CHUNKS * 512);
    const char* sb = gs + (size_t)tile * (GROUPS * 16) * 2;
    float outg[4], outu[4];
    for (int gp = 0; gp < 8; gp++) {
        for (int row = 0; row < 2; row++) {
            GuArgs a;
            a.p = tb + gp * 64;
            a.act = act->q[0][0];
            a.s = act->s[0];
            a.q = act->sumq[0];
            a.sp = sb + (gp + row * 8) * 2;
            a.out = row == 0 ? outg : outu;
            a.ngi = GROUPS;
            a.shift = row;
            a.pf = gp < 7 ? tb + (gp + 1) * 64 : g + (size_t)((tile + 1) % TILES_GU) * (CHUNKS * 512);
            gu_row_asm(&a);
        }
        const int col = tile * 8 + gp;
        for (int t = 0; t < 4; t++) {
            gate[col * 4 + t] = outg[t];
            up[col * 4 + t] = outu[t];
        }
    }
}
static void dn_tiles_asm(const char* g, int t0, int t1, const ActP* act, float* y) {
    const char* dq = g + GG_Q + GG_S;
    const char* ds = g + GG_Q + GG_S + GD_Q;
    for (int tile = t0; tile < t1; tile++) {
        const char* tb = dq + (size_t)tile * (DN_CHUNKS * 512);
        const char* sb = ds + (size_t)tile * 16 * 2;
        for (int gp = 0; gp < 8; gp++)
            for (int row = 0; row < 2; row++) {
                DnArgs a;
                a.p = tb + gp * 64;
                a.act = act->dq[0][0];
                a.ds = act->ds;
                a.dsumq = act->dsumq;
                a.sp = sb + (gp + row * 8) * 2;
                a.out = y + (tile * 16 + gp + row * 8) * 4;
                a.shift = row;
                a.pf = gp < 7 ? tb + (gp + 1) * 64 : dq + (size_t)((tile + 1) % TILES_DN) * (DN_CHUNKS * 512);
                dn_row_asm(&a);
            }
    }
}
// ---------------------------------------------------------------- int8-activation kernels (maddubs), 4 tokens
// Same group bytes, activations int8 with one scale per 128-group. Numerics ~6e-3 vs the GPU path (the fp16 path
// itself is 3.3e-4); the weight codes stay exact. 61-65 instructions per 64-byte block instead of 116.
struct Act8P {
    alignas(64) int8_t q[CHUNKS][4][64];      // [chunk][token][64] permuted, signed
    alignas(64) float s[GROUPS][4];
    alignas(64) int32_t sumq[GROUPS][4];      // sum of the 128 int8 values of the group
    alignas(64) int8_t dq[DN_CHUNKS][4][64];
    float ds[4];
    int32_t dsumq[4];
};
static void prep_act8p(Act8P& a, const float* const* xs) {
    for (int gi = 0; gi < GROUPS; gi++) {
        float amax[4] = {}, sc[4];
        for (int t = 0; t < 4; t++)
            for (int k = 0; k < 128; k++) amax[t] = std::fmax(amax[t], std::fabs(xs[t][gi * 128 + k]));
        for (int t = 0; t < 4; t++) {
            sc[t] = amax[t] > 0.f ? amax[t] / 127.f : 1.f;
            a.s[gi][t] = sc[t];
        }
        int32_t sum[4] = {};
        for (int c = 2 * gi; c < 2 * gi + 2; c++)
            for (int t = 0; t < 4; t++)
                for (int b = 0; b < 64; b++) {
                    int q = (int)std::lrintf(xs[t][perm_k(c, b)] * (1.f / sc[t]));
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    a.q[c][t][b] = (int8_t)q;
                    sum[t] += q;
                }
        for (int t = 0; t < 4; t++) a.sumq[gi][t] = sum[t];
    }
}
static void prep_act8p_dn(Act8P& a, const float* const* act) {
    for (int t = 0; t < 4; t++) {
        float amax = 0.f;
        for (int k = 0; k < 128; k++) amax = std::fmax(amax, std::fabs(act[t][k]));
        const float sc = amax > 0.f ? amax / 127.f : 1.f;
        a.ds[t] = sc;
        const float inv = 1.f / sc;
        int32_t sum = 0;
        for (int c = 0; c < DN_CHUNKS; c++)
            for (int b = 0; b < 64; b++) {
                int q = (int)std::lrintf(act[t][perm_k(c, b)] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                a.dq[c][t][b] = (int8_t)q;
                sum += q;
            }
        a.dsumq[t] = sum;
    }
}
// 4 ymm (one per token, 8 float lanes each) -> their 4 sums in one xmm
static inline __m128 hsum4_ps(__m256 a, __m256 b, __m256 c, __m256 d) {
    const __m256 t0 = _mm256_hadd_ps(a, b);
    const __m256 t1 = _mm256_hadd_ps(c, d);
    const __m256 t2 = _mm256_hadd_ps(t0, t1);
    return _mm_add_ps(_mm256_castps256_ps128(t2), _mm256_extractf128_ps(t2, 1));
}

static void gu8x(const char* g, const Act8P* act, float* gate, float* up) {   // m == 4
    const __m256i m0f = _mm256_set1_epi8(0x0f), ones = _mm256_set1_epi16(1);
    const char* gs = g + GG_Q;
    for (int tile = 0; tile < TILES_GU; tile++) {
        const char* tb = g + (size_t)tile * (CHUNKS * 512);
        const char* sb = gs + (size_t)tile * (GROUPS * 16) * 2;
        for (int gp = 0; gp < 8; gp++) {
            for (int row = 0; row < 2; row++) {
                __m128 facc = _mm_setzero_ps();
                const char* bp = tb + gp * 64;
                for (int gi = 0; gi < GROUPS; gi++) {
                    if (g_pf >= 0 && gp < 7) {
                        _mm_prefetch(bp + (size_t)(2 * gi) * 512 + 64, _MM_HINT_T0);
                        _mm_prefetch(bp + (size_t)(2 * gi + 1) * 512 + 64, _MM_HINT_T0);
                    }
                    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
                    for (int cc = 0; cc < 2; cc++) {
                        const char* p = bp + (size_t)(2 * gi + cc) * 512;
                        const __m256i v0 = _mm256_loadu_si256((const __m256i*)p);
                        const __m256i v1 = _mm256_loadu_si256((const __m256i*)(p + 32));
                        __m256i w0, w1;
                        if (row == 0) {
                            w0 = _mm256_and_si256(v0, m0f);
                            w1 = _mm256_and_si256(v1, m0f);
                        } else {
                            w0 = _mm256_and_si256(_mm256_srli_epi16(v0, 4), m0f);
                            w1 = _mm256_and_si256(_mm256_srli_epi16(v1, 4), m0f);
                        }
                        const int8_t* q = act->q[2 * gi + cc][0];
                        a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(w0, *(const __m256i*)(q + 0)));
                        a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(w1, *(const __m256i*)(q + 32)));
                        a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(w0, *(const __m256i*)(q + 64)));
                        a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(w1, *(const __m256i*)(q + 96)));
                        a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(w0, *(const __m256i*)(q + 128)));
                        a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(w1, *(const __m256i*)(q + 160)));
                        a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(w0, *(const __m256i*)(q + 192)));
                        a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(w1, *(const __m256i*)(q + 224)));
                    }
                    __m256 f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(a0, ones), _mm256_set1_epi32(act->sumq[gi][0])));
                    __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(a1, ones), _mm256_set1_epi32(act->sumq[gi][1])));
                    __m256 f2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(a2, ones), _mm256_set1_epi32(act->sumq[gi][2])));
                    __m256 f3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(a3, ones), _mm256_set1_epi32(act->sumq[gi][3])));
                    const __m128 hs = hsum4_ps(f0, f1, f2, f3);
                    const float wsc = f16_to_f32(*(const uint16_t*)(sb + (gi * 16 + gp + row * 8) * 2));
                    const __m128 sc = _mm_mul_ps(_mm_set1_ps(wsc), _mm_load_ps(act->s[gi]));
                    facc = _mm_fmadd_ps(hs, sc, facc);
                }
                const int col = tile * 8 + gp;
                float* dst = row == 0 ? gate : up;
                _mm_storeu_ps(dst + col * 4, facc);
            }
        }
    }
}

static void dn8x(const char* g, const Act8P* act, float* y) {   // m == 4
    const __m256i m0f = _mm256_set1_epi8(0x0f), ones = _mm256_set1_epi16(1);
    const char* dq = g + GG_Q + GG_S;
    const char* ds = g + GG_Q + GG_S + GD_Q;
    for (int tile = 0; tile < TILES_DN; tile++) {
        const char* tb = dq + (size_t)tile * (DN_CHUNKS * 512);
        const char* sb = ds + (size_t)tile * 16 * 2;
        for (int gp = 0; gp < 8; gp++) {
            for (int row = 0; row < 2; row++) {
                __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
                const char* bp = tb + gp * 64;
                for (int cc = 0; cc < DN_CHUNKS; cc++) {
                    const char* p = bp + (size_t)cc * 512;
                    if (g_pf >= 0 && gp < 7 && cc == 0) _mm_prefetch(p + 64, _MM_HINT_T0);
                    const __m256i v0 = _mm256_loadu_si256((const __m256i*)p);
                    const __m256i v1 = _mm256_loadu_si256((const __m256i*)(p + 32));
                    __m256i w0, w1;
                    if (row == 0) {
                        w0 = _mm256_and_si256(v0, m0f);
                        w1 = _mm256_and_si256(v1, m0f);
                    } else {
                        w0 = _mm256_and_si256(_mm256_srli_epi16(v0, 4), m0f);
                        w1 = _mm256_and_si256(_mm256_srli_epi16(v1, 4), m0f);
                    }
                    const int8_t* q = act->dq[cc][0];
                    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(w0, *(const __m256i*)(q + 0)));
                    a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(w1, *(const __m256i*)(q + 32)));
                    a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(w0, *(const __m256i*)(q + 64)));
                    a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(w1, *(const __m256i*)(q + 96)));
                    a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(w0, *(const __m256i*)(q + 128)));
                    a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(w1, *(const __m256i*)(q + 160)));
                    a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(w0, *(const __m256i*)(q + 192)));
                    a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(w1, *(const __m256i*)(q + 224)));
                }
                __m256 f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(a0, ones), _mm256_set1_epi32(act->dsumq[0])));
                __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(a1, ones), _mm256_set1_epi32(act->dsumq[1])));
                __m256 f2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(a2, ones), _mm256_set1_epi32(act->dsumq[2])));
                __m256 f3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_madd_epi16(a3, ones), _mm256_set1_epi32(act->dsumq[3])));
                const __m128 hs2 = hsum4_ps(f0, f1, f2, f3);
                const float wsc = f16_to_f32(*(const uint16_t*)(sb + (gp + row * 8) * 2));
                const __m128 sc = _mm_mul_ps(_mm_set1_ps(wsc), _mm_loadu_ps(act->ds));
                _mm_storeu_ps(y + (tile * 16 + gp + row * 8) * 4, _mm_mul_ps(hs2, sc));
            }
        }
    }
}

// ---------------------------------------------------------------- phase A: gate/up, int8 activations (maddubs)
static void gu8(const char* g, const Act8* act, int m, float* gate, float* up) {
    const uint16_t* gs = (const uint16_t*)(g + GG_Q);
    const __m256i m0f = _mm256_set1_epi8(0x0f), ones = _mm256_set1_epi16(1);
    for (int tile = 0; tile < TILES_GU; tile++) {
        const char* tb = g + (size_t)tile * CHUNKS * 512;
        const uint16_t* sp = gs + (size_t)tile * GROUPS * 16;
        for (int gp = 0; gp < 8; gp++) {
            float fg[4][2] = {}, fu[4][2] = {};   // [token][chunk in 128-group]
            for (int c = 0; c < CHUNKS; c++) {
                const char* p = tb + (size_t)c * 512 + gp * 64;
                const __m256i v0 = _mm256_loadu_si256((const __m256i*)p);
                const __m256i v1 = _mm256_loadu_si256((const __m256i*)(p + 32));
                const __m256i lo0 = _mm256_and_si256(v0, m0f);
                const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(v0, 4), m0f);
                const __m256i lo1 = _mm256_and_si256(v1, m0f);
                const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(v1, 4), m0f);
                const int gi = c >> 1;
                const float wsg = f16_to_f32(sp[gi * 16 + gp]), wsu = f16_to_f32(sp[gi * 16 + gp + 8]);
                for (int t = 0; t < m; t++) {
                    const __m256i* ap = (const __m256i*)act[t].q[c];
                    const __m256i a0 = ap[0], a1 = ap[1];
                    __m256i ig = _mm256_madd_epi16(_mm256_maddubs_epi16(lo0, a0), ones);
                    ig = _mm256_add_epi32(ig, _mm256_madd_epi16(_mm256_maddubs_epi16(lo1, a1), ones));
                    __m256i iu = _mm256_madd_epi16(_mm256_maddubs_epi16(hi0, a0), ones);
                    iu = _mm256_add_epi32(iu, _mm256_madd_epi16(_mm256_maddubs_epi16(hi1, a1), ones));
                    const float sc = act[t].s[c];
                    const float vg = (hsum_ps(_mm256_cvtepi32_ps(ig)) - (float)act[t].corr[c]) * sc * wsg;
                    const float vu = (hsum_ps(_mm256_cvtepi32_ps(iu)) - (float)act[t].corr[c]) * sc * wsu;
                    fg[t][c & 1] += vg;
                    fu[t][c & 1] += vu;
                }
            }
            for (int t = 0; t < m; t++) {
                gate[(tile * 8 + gp) * m + t] = fg[t][0] + fg[t][1];
                up[(tile * 8 + gp) * m + t] = fu[t][0] + fu[t][1];
            }
        }
    }
}

// ---------------------------------------------------------------- phase B: down, int16 activations
static void dn16(const char* g, const Act16* act, int m, float* y) {
    const char* dq = g + GG_Q + GG_S;
    const uint16_t* ds = (const uint16_t*)(g + GG_Q + GG_S + GD_Q);
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    for (int tile = 0; tile < TILES_DN; tile++) {
        const char* tb = dq + (size_t)tile * DN_CHUNKS * 512;
        const uint16_t* sp = ds + (size_t)tile * 16;
        for (int gp = 0; gp < 8; gp++) {
            __m256i ig[4], iu[4];
            for (int t = 0; t < m; t++) ig[t] = iu[t] = _mm256_setzero_si256();
            for (int c = 0; c < DN_CHUNKS; c++) {
                const char* p = tb + (size_t)c * 512 + gp * 64;
                const __m256i v0 = _mm256_loadu_si256((const __m256i*)p);
                const __m256i v1 = _mm256_loadu_si256((const __m256i*)(p + 32));
                {
                    __m256i w0, w1, w2, w3;
                    expand_u(lo_nib(v0, m0f), w0, w1);
                    expand_u(lo_nib(v1, m0f), w2, w3);
                    for (int t = 0; t < m; t++) {
                        const __m256i* ap = (const __m256i*)act[t].dq[c];
                        ig[t] = _mm256_add_epi32(ig[t], _mm256_madd_epi16(w0, ap[0]));
                        ig[t] = _mm256_add_epi32(ig[t], _mm256_madd_epi16(w1, ap[1]));
                        ig[t] = _mm256_add_epi32(ig[t], _mm256_madd_epi16(w2, ap[2]));
                        ig[t] = _mm256_add_epi32(ig[t], _mm256_madd_epi16(w3, ap[3]));
                    }
                }
                {
                    __m256i w0, w1, w2, w3;
                    expand_u(hi_nib(v0, m0f), w0, w1);
                    expand_u(hi_nib(v1, m0f), w2, w3);
                    for (int t = 0; t < m; t++) {
                        const __m256i* ap = (const __m256i*)act[t].dq[c];
                        iu[t] = _mm256_add_epi32(iu[t], _mm256_madd_epi16(w0, ap[0]));
                        iu[t] = _mm256_add_epi32(iu[t], _mm256_madd_epi16(w1, ap[1]));
                        iu[t] = _mm256_add_epi32(iu[t], _mm256_madd_epi16(w2, ap[2]));
                        iu[t] = _mm256_add_epi32(iu[t], _mm256_madd_epi16(w3, ap[3]));
                    }
                }
            }
            const float sg = f16_to_f32(sp[gp]), su = f16_to_f32(sp[gp + 8]);
            for (int t = 0; t < m; t++) {
                const float sc = act[t].ds;
                const __m256i bias = _mm256_set1_epi32(act[t].dsumq);
                y[(tile * 16 + gp) * m + t] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ig[t], bias))) * sg * sc;
                y[(tile * 16 + gp + 8) * m + t] = hsum_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(iu[t], bias))) * su * sc;
            }
        }
    }
}

// ---------------------------------------------------------------- phase B: down, int8 activations
static void dn8(const char* g, const Act8* act, int m, float* y) {
    const char* dq = g + GG_Q + GG_S;
    const uint16_t* ds = (const uint16_t*)(g + GG_Q + GG_S + GD_Q);
    const __m256i m0f = _mm256_set1_epi8(0x0f), ones = _mm256_set1_epi16(1);
    for (int tile = 0; tile < TILES_DN; tile++) {
        const char* tb = dq + (size_t)tile * DN_CHUNKS * 512;
        const uint16_t* sp = ds + (size_t)tile * 16;
        for (int gp = 0; gp < 8; gp++) {
            float ag[4] = {}, au[4] = {};
            for (int c = 0; c < DN_CHUNKS; c++) {
                const char* p = tb + (size_t)c * 512 + gp * 64;
                const __m256i v0 = _mm256_loadu_si256((const __m256i*)p);
                const __m256i v1 = _mm256_loadu_si256((const __m256i*)(p + 32));
                const __m256i lo0 = _mm256_and_si256(v0, m0f);
                const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(v0, 4), m0f);
                const __m256i lo1 = _mm256_and_si256(v1, m0f);
                const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(v1, 4), m0f);
                for (int t = 0; t < m; t++) {
                    const __m256i* ap = (const __m256i*)act[t].dq[c];
                    const __m256i a0 = ap[0], a1 = ap[1];
                    __m256i ig = _mm256_madd_epi16(_mm256_maddubs_epi16(lo0, a0), ones);
                    ig = _mm256_add_epi32(ig, _mm256_madd_epi16(_mm256_maddubs_epi16(lo1, a1), ones));
                    __m256i iu = _mm256_madd_epi16(_mm256_maddubs_epi16(hi0, a0), ones);
                    iu = _mm256_add_epi32(iu, _mm256_madd_epi16(_mm256_maddubs_epi16(hi1, a1), ones));
                    ag[t] += (hsum_ps(_mm256_cvtepi32_ps(ig)) - (float)act[t].dcorr[c]) * act[t].ds[c];
                    au[t] += (hsum_ps(_mm256_cvtepi32_ps(iu)) - (float)act[t].dcorr[c]) * act[t].ds[c];
                }
            }
            for (int t = 0; t < m; t++) {
                y[(tile * 16 + gp) * m + t] = ag[t] * f16_to_f32(sp[gp]);
                y[(tile * 16 + gp + 8) * m + t] = au[t] * f16_to_f32(sp[gp + 8]);
            }
        }
    }
}

static inline float silu_f(float v) { return v / (1.f + std::exp(-v)); }

// ---------------------------------------------------------------- fp64 reference (dense decode)
static void decode_dense(const char* g, std::vector<int8_t>& wgu, std::vector<float>& sgu,
                         std::vector<int8_t>& wdn, std::vector<float>& sdn) {
    wgu.assign((size_t)2 * GRP * H, 0);
    sgu.assign((size_t)2 * GRP * GROUPS, 0.f);
    wdn.assign((size_t)H * GRP, 0);
    sdn.assign(H, 0.f);
    const uint32_t* gq = (const uint32_t*)g;
    const uint16_t* gs = (const uint16_t*)(g + GG_Q);
    const uint32_t* dq = (const uint32_t*)(g + GG_Q + GG_S);
    const uint16_t* ds = (const uint16_t*)(g + GG_Q + GG_S + GD_Q);
    // gate_up
    for (int tile = 0; tile < TILES_GU; tile++)
        for (int c = 0; c < CHUNKS; c++) {
            const uint32_t* words = gq + ((size_t)tile * CHUNKS + c) * 128;
            for (int gp = 0; gp < 8; gp++)
                for (int t = 0; t < 4; t++)
                    for (int j = 0; j < 4; j++) {
                        const uint32_t word = words[(4 * gp + t) * 4 + j];
                        const int k0 = c * 64 + j * 16 + 2 * t;
                        for (int b = 0; b < 4; b++) {
                            const int k = k0 + kOff[b];
                            wgu[(size_t)(tile * 16 + gp) * H + k] = (int8_t)((int)((word >> (8 * b)) & 0xf) - 8);
                            wgu[(size_t)(tile * 16 + gp + 8) * H + k] = (int8_t)((int)((word >> (8 * b + 4)) & 0xf) - 8);
                        }
                    }
        }
    for (int tile = 0; tile < TILES_GU; tile++)
        for (int gi = 0; gi < GROUPS; gi++)
            for (int i = 0; i < 16; i++) sgu[(size_t)(tile * 16 + i) * GROUPS + gi] = f16_to_f32(gs[(tile * GROUPS + gi) * 16 + i]);
    // down
    for (int tile = 0; tile < TILES_DN; tile++)
        for (int c = 0; c < DN_CHUNKS; c++) {
            const uint32_t* words = dq + ((size_t)tile * DN_CHUNKS + c) * 128;
            for (int gp = 0; gp < 8; gp++)
                for (int t = 0; t < 4; t++)
                    for (int j = 0; j < 4; j++) {
                        const uint32_t word = words[(4 * gp + t) * 4 + j];
                        const int k0 = c * 64 + j * 16 + 2 * t;
                        for (int b = 0; b < 4; b++) {
                            const int k = k0 + kOff[b];
                            wdn[(size_t)(tile * 16 + gp) * GRP + k] = (int8_t)((int)((word >> (8 * b)) & 0xf) - 8);
                            wdn[(size_t)(tile * 16 + gp + 8) * GRP + k] = (int8_t)((int)((word >> (8 * b + 4)) & 0xf) - 8);
                        }
                    }
        }
    for (int r = 0; r < H; r++) sdn[r] = f16_to_f32(ds[r]);
}

static void ref_gu(const std::vector<int8_t>& w, const std::vector<float>& s, const float* x, float* gate, float* up) {
    for (int tile = 0; tile < TILES_GU; tile++)
        for (int gp = 0; gp < 8; gp++) {
            double ag = 0, au = 0;
            for (int gi = 0; gi < GROUPS; gi++) {
                double sg = 0, su = 0;
                for (int k = gi * 128; k < gi * 128 + 128; k++) {
                    sg += (double)w[(size_t)(tile * 16 + gp) * H + k] * (double)x[k];
                    su += (double)w[(size_t)(tile * 16 + gp + 8) * H + k] * (double)x[k];
                }
                ag += sg * s[(size_t)(tile * 16 + gp) * GROUPS + gi];
                au += su * s[(size_t)(tile * 16 + gp + 8) * GROUPS + gi];
            }
            gate[tile * 8 + gp] = (float)ag;
            up[tile * 8 + gp] = (float)au;
        }
}
static void ref_dn(const std::vector<int8_t>& w, const std::vector<float>& s, const float* act, float* y) {
    for (int r = 0; r < H; r++) {
        double acc = 0;
        for (int k = 0; k < GRP; k++) acc += (double)w[(size_t)r * GRP + k] * (double)act[k];
        y[r] = (float)(acc * s[r]);
    }
}

// ---------------------------------------------------------------- deterministic activations
static uint64_t rng_state = 88172645463325252ull;
static inline uint32_t rnd32() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 32);
}
static inline float rnd_gauss() {   // Box-Muller
    const double u1 = ((double)rnd32() + 1.0) / 4294967297.0, u2 = ((double)rnd32() + 0.5) / 4294967296.0;
    return (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
}
static inline float rnd_f16(float v) {
    _Float16 h = (_Float16)v;
    return (float)h;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "modes: --genx | --check | --bench\n");
        return 1;
    }
    if (const char* k = getenv("SPIKE_K")) g_kvariant = atoi(k);
    if (const char* k = getenv("SPIKE_PF")) g_pf = atoi(k);
    if (const char* k = getenv("SPIKE_NOSILU")) g_nosilu = atoi(k);
    const std::string mode = argv[1];

    if (mode == "--genx") {   // --genx <x.bin> <ngroups> <m> [outlier]
        const char* outp = argv[2];
        const int ng = atoi(argv[3]), m = atoi(argv[4]);
        const bool outlier = argc > 5 && atoi(argv[5]) != 0;
        std::vector<float> xs((size_t)ng * m * H);
        for (size_t i = 0; i < xs.size(); i++) {
            float v = rnd_gauss();
            if (outlier && (i % 997) == 0) v *= 60.f;   // a few large channels
            xs[i] = rnd_f16(v);                        // the engine feeds the lane fp16 activations
        }
        FILE* f = fopen(outp, "wb");
        fwrite(xs.data(), 4, xs.size(), f);
        fclose(f);
        printf("wrote %s: %d groups x %d tokens x %d floats (outlier=%d)\n", outp, ng, m, H, (int)outlier);
        return 0;
    }

    if (mode == "--check") {   // --check <groups.bin> <ngroups> <x.bin> <m> <out.bin>
        const char* gp = argv[2];
        const int ng = atoi(argv[3]);
        const char* xp = argv[4];
        const int m = atoi(argv[5]);
        const char* outp = argv[6];
        std::vector<char> groups((size_t)ng * GRP_BYTES);
        FILE* f = fopen(gp, "rb");
        if (fread(groups.data(), GRP_BYTES, ng, f) != (size_t)ng) { fprintf(stderr, "groups read\n"); return 1; }
        fclose(f);
        std::vector<float> xs((size_t)ng * m * H);
        f = fopen(xp, "rb");
        if (fread(xs.data(), 4, xs.size(), f) != xs.size()) { fprintf(stderr, "x read\n"); return 1; }
        fclose(f);
        const size_t per = (size_t)128 + 128 + H;   // gate, up, y per (group, token)
        std::vector<float> out((size_t)3 * ng * m * per, 0.f);   // impl: 0 = fp64, 1 = i16, 2 = i8
        std::vector<int8_t> wgu, wdn;
        std::vector<float> sgu, sdn;
        std::vector<Act16> a16(m);
        std::vector<Act8> a8(m);
        std::vector<float> gate(128 * m), up(128 * m), y(H * m), act(GRP * m);
        for (int gidx = 0; gidx < ng; gidx++) {
            const char* g = groups.data() + (size_t)gidx * GRP_BYTES;
            decode_dense(g, wgu, sgu, wdn, sdn);
            for (int t = 0; t < m; t++) {
                const float* x = xs.data() + ((size_t)gidx * m + t) * H;
                // ---- fp64 reference
                std::vector<float> gr(128), ur(128);
                ref_gu(wgu, sgu, x, gr.data(), ur.data());
                for (int i = 0; i < 128; i++) act[(size_t)t * GRP + i] = silu_f(gr[i]) * ur[i];
                std::vector<float> yr(H);
                ref_dn(wdn, sdn, act.data() + (size_t)t * GRP, yr.data());
                float* o = out.data() + ((size_t)0 * ng * m + (size_t)gidx * m + t) * per;
                memcpy(o, gr.data(), 128 * 4);
                memcpy(o + 128, ur.data(), 128 * 4);
                memcpy(o + 256, yr.data(), H * 4);
            }
            // ---- i16 (m == 4: fast split-half kernel; else the generic one)
            if (m == 4) {
                std::vector<Act16s> a16s(m);
                for (int t = 0; t < m; t++) prep16s(a16s[t], xs.data() + ((size_t)gidx * m + t) * H);
                {
                    std::vector<Act16> a16y(m);
                    for (int t = 0; t < m; t++) prep16(a16y[t], xs.data() + ((size_t)gidx * m + t) * H);
                    if (g_kvariant == 1) gu16_b(g, a16y.data(), m, gate.data(), up.data());
                    else if (g_kvariant == 2) gu16z(g, a16y.data(), gate.data(), up.data());
                    else if (g_kvariant == 3) gu16w(g, a16y.data(), gate.data(), up.data());
                    else gu16y(g, a16y.data(), gate.data(), up.data());
                    for (int t = 0; t < m; t++)
                        for (int i = 0; i < 128; i++)
                            act[(size_t)t * GRP + i] = silu_f(gate[i * m + t]) * up[i * m + t];
                    for (int t = 0; t < m; t++) prep16_dn(a16y[t], act.data() + (size_t)t * GRP);
                    if (g_kvariant == 1) dn16(g, a16y.data(), m, y.data());
                    else if (g_kvariant == 2) dn16z(g, a16y.data(), y.data());
                    else if (g_kvariant == 3) dn16w(g, a16y.data(), y.data());
                    else dn16y(g, a16y.data(), y.data());
                }

                for (int t = 0; t < m; t++) {
                    float* o = out.data() + ((size_t)1 * ng * m + (size_t)gidx * m + t) * per;
                    for (int i = 0; i < 128; i++) { o[i] = gate[i * m + t]; o[128 + i] = up[i * m + t]; }
                    for (int r = 0; r < H; r++) o[256 + r] = y[r * m + t];
                }
            } else {
                for (int t = 0; t < m; t++) prep16(a16[t], xs.data() + ((size_t)gidx * m + t) * H);
                gu16(g, a16.data(), m, gate.data(), up.data());
                for (int t = 0; t < m; t++)
                    for (int i = 0; i < 128; i++)
                        act[(size_t)t * GRP + i] = silu_f(gate[i * m + t]) * up[i * m + t];
                for (int t = 0; t < m; t++) prep16_dn(a16[t], act.data() + (size_t)t * GRP);
                dn16(g, a16.data(), m, y.data());
                for (int t = 0; t < m; t++) {
                    float* o = out.data() + ((size_t)1 * ng * m + (size_t)gidx * m + t) * per;
                    for (int i = 0; i < 128; i++) { o[i] = gate[i * m + t]; o[128 + i] = up[i * m + t]; }
                    for (int r = 0; r < H; r++) o[256 + r] = y[r * m + t];
                }
            }
            // ---- i8 (m == 4: fast maddubs kernel; else the generic one)
            if (m == 4) {
                Act8P a8p;
                const float* xs4[4];
                for (int t = 0; t < 4; t++) xs4[t] = xs.data() + ((size_t)gidx * m + t) * H;
                prep_act8p(a8p, xs4);
                gu8x(g, &a8p, gate.data(), up.data());
                for (int t = 0; t < m; t++)
                    for (int i = 0; i < 128; i++)
                        act[(size_t)t * GRP + i] = silu_f(gate[i * m + t]) * up[i * m + t];
                const float* ac4[4];
                for (int t = 0; t < m; t++) ac4[t] = act.data() + (size_t)t * GRP;
                prep_act8p_dn(a8p, ac4);
                dn8x(g, &a8p, y.data());
                for (int t = 0; t < m; t++) {
                    float* o = out.data() + ((size_t)2 * ng * m + (size_t)gidx * m + t) * per;
                    for (int i = 0; i < 128; i++) { o[i] = gate[i * m + t]; o[128 + i] = up[i * m + t]; }
                    for (int r = 0; r < H; r++) o[256 + r] = y[r * m + t];
                }
                continue;
            }
            for (int t = 0; t < m; t++) prep8(a8[t], xs.data() + ((size_t)gidx * m + t) * H);
            gu8(g, a8.data(), m, gate.data(), up.data());
            for (int t = 0; t < m; t++)
                for (int i = 0; i < 128; i++)
                    act[(size_t)t * GRP + i] = silu_f(gate[i * m + t]) * up[i * m + t];
            for (int t = 0; t < m; t++) prep8_dn(a8[t], act.data() + (size_t)t * GRP);
            dn8(g, a8.data(), m, y.data());
            for (int t = 0; t < m; t++) {
                float* o = out.data() + ((size_t)2 * ng * m + (size_t)gidx * m + t) * per;
                for (int i = 0; i < 128; i++) { o[i] = gate[i * m + t]; o[128 + i] = up[i * m + t]; }
                for (int r = 0; r < H; r++) o[256 + r] = y[r * m + t];
            }
        }
        f = fopen(outp, "wb");
        fwrite(out.data(), 4, out.size(), f);
        fclose(f);
        printf("wrote %s: %d groups x %d tokens x 3 impls x %zu floats\n", outp, ng, m, per);
        return 0;
    }

    if (mode == "--bench") {   // --bench <pool.bin> <pool_groups> <gps> <steps> <threads> <i16|i8> [--huge]
        const char* pp = argv[2];
        const int pool_groups = atoi(argv[3]);
        const int gps = atoi(argv[4]);
        const int steps = atoi(argv[5]);
        const int nthr = atoi(argv[6]);
        const std::string variant = argv[7];
        const bool huge = argc > 8 && std::string(argv[8]) == "--huge";
        int m = 4;
        if (const char* mm = getenv("SPIKE_M")) m = atoi(mm);
        FILE* f = fopen(pp, "rb");
        if (!f) { perror("pool"); return 1; }
        fseek(f, 0, SEEK_END);
        const size_t fsz = (size_t)ftell(f);
        fseek(f, 0, SEEK_SET);
        const int file_groups = (int)(fsz / GRP_BYTES);
        char* pool = nullptr;
        const size_t bytes = (size_t)pool_groups * GRP_BYTES;
        if (posix_memalign((void**)&pool, 2 << 20, bytes)) { fprintf(stderr, "alloc\n"); return 1; }
#ifdef MADV_HUGEPAGE
        if (huge) madvise(pool, bytes, MADV_HUGEPAGE);
#endif
        std::vector<char> one(GRP_BYTES);
        for (int i = 0; i < pool_groups; i++) {
            fseek(f, (long)((size_t)(i % file_groups) * GRP_BYTES), SEEK_SET);
            if (fread(one.data(), GRP_BYTES, 1, f) != 1) { fprintf(stderr, "pool read\n"); return 1; }
            memcpy(pool + (size_t)i * GRP_BYTES, one.data(), GRP_BYTES);
        }
        fclose(f);
        printf("pool: %d groups = %.1f GB (file %d groups, huge=%d)\n", pool_groups,
               (double)bytes / 1e9, file_groups, (int)huge);

        // activations: one random activation set per step (m tokens)
        std::vector<float> xs((size_t)steps * m * H);
        for (size_t i = 0; i < xs.size(); i++) xs[i] = rnd_f16(rnd_gauss());
        std::vector<Act16> a16(steps * m);
        std::vector<Act8> a8(steps * m);
        for (int s = 0; s < steps; s++)
            for (int t = 0; t < m; t++) {
                prep16(a16[s * m + t], xs.data() + ((size_t)s * m + t) * H);
                prep8(a8[s * m + t], xs.data() + ((size_t)s * m + t) * H);
            }
        // per-step group index lists
        std::vector<int> idx((size_t)steps * gps);
        for (size_t i = 0; i < idx.size(); i++) idx[i] = (int)(rnd32() % (uint32_t)pool_groups);

        const bool use16 = variant == "i16";
        const bool use16s = variant == "i16s";
        const bool use16y = variant == "i16y";
        const bool use16z = variant == "i16z";
        const bool use16w = variant == "i16w";
        const bool use16a = variant == "i16a";
        const bool use8x = variant == "i8x";
        std::vector<Act8P> a8P(use8x ? (size_t)steps : 0);
        if (use8x)
            for (int st = 0; st < steps; st++) {
                const float* xs4[4];
                for (int t = 0; t < 4; t++) xs4[t] = xs.data() + ((size_t)st * m + t) * H;
                prep_act8p(a8P[st], xs4);
            }
        const bool use16t = variant == "i16t";
        std::vector<ActP> aP(use16a ? (size_t)steps : 0);
        if (use16a)
            for (int st = 0; st < steps; st++) {
                const float* xs4[4];
                for (int t = 0; t < 4; t++) xs4[t] = xs.data() + ((size_t)st * m + t) * H;
                prep_actp_tok(aP[st], xs4);
            }
        std::vector<Act16s> a16s(use16s ? (size_t)steps * m : 0);
        if (use16s)
            for (int st = 0; st < steps; st++)
                for (int t = 0; t < m; t++) prep16s(a16s[st * m + t], xs.data() + ((size_t)st * m + t) * H);
        const char* phase_env = getenv("SPIKE_PHASE");
        const int phase = phase_env ? (strcmp(phase_env, "gu") == 0 ? 1 : strcmp(phase_env, "dn") == 0 ? 2 : 0) : 0;
        double tot = 0;
        for (int s = 0; s < steps; s++) {
            std::atomic<int> next{0};
            const int* list = idx.data() + (size_t)s * gps;
            if (use16t) {
                // ---- tile-parallel path: batch of B groups, tasks = tiles
                const int B = 64;
                std::vector<ActP> aP(B);
                std::vector<float> gateB((size_t)B * 128 * 4), upB((size_t)B * 128 * 4), actB((size_t)B * 4 * GRP),
                    yB((size_t)B * H * 4);
                std::atomic<int> task{0};
                std::atomic<int> bar_count{0}, bar_gen{0};
                const int nbar = nthr;
                auto barrier = [&](std::atomic<int>& t) {   // generation barrier, resets the task counter
                    const int g = bar_gen.load();
                    if (bar_count.fetch_add(1) == nbar - 1) {
                        t.store(0);
                        bar_count.store(0);
                        bar_gen.fetch_add(1);
                    } else {
                        while (bar_gen.load() == g) _mm_pause();
                    }
                };
                ActP guAct;
                {
                    const float* xs4[4];
                    for (int t = 0; t < 4; t++) xs4[t] = xs.data() + (size_t)s * m * H + (size_t)t * H;
                    prep_actp_tok(guAct, xs4);
                }
                auto worker_t = [&](int tid) {
                    (void)tid;
                    float sink = 0.f;
                    for (int b0 = 0; b0 < gps; b0 += B) {
                        const int nb = std::min(B, gps - b0);
                        // phase 1: gate/up tiles
                        for (;;) {
                            const int k = task.fetch_add(1);
                            if (k >= nb * TILES_GU) break;
                            const int b = k / TILES_GU, tile = k % TILES_GU;
                            gu_tile_asm(pool + (size_t)list[b0 + b] * GRP_BYTES, tile, &guAct,
                                        gateB.data() + (size_t)b * 128 * 4, upB.data() + (size_t)b * 128 * 4);
                        }
                        barrier(task);
                        // phase 2: act + prep (one task per group)
                        for (;;) {
                            const int b = task.fetch_add(1);
                            if (b >= nb) break;
                            float* gt = gateB.data() + (size_t)b * 128 * 4;
                            float* uu = upB.data() + (size_t)b * 128 * 4;
                            float* ac = actB.data() + (size_t)b * 4 * GRP;
                            for (int t = 0; t < 4; t++)
                                for (int i = 0; i < 128; i++) ac[t * GRP + i] = silu_f(gt[i * 4 + t]) * uu[i * 4 + t];
                            const float* ac4[4] = {ac, ac + GRP, ac + 2 * GRP, ac + 3 * GRP};
                            prep_actp_dn(aP[b], ac4);
                        }
                        barrier(task);
                        // phase 3: down, 20 tiles per task
                        for (;;) {
                            const int k = task.fetch_add(1);
                            if (k >= nb * 8) break;
                            const int b = k / 8, seg = k % 8;
                            dn_tiles_asm(pool + (size_t)list[b0 + b] * GRP_BYTES, seg * 20, (seg + 1) * 20, &aP[b],
                                         yB.data() + (size_t)b * H * 4);
                        }
                        barrier(task);
                        sink += yB[0];
                        for (int b = 0; b < nb; b++) aP[b] = aP[b];   // (keeps aP alive; no-op)
                    }
                    if (sink == 1e30f) printf("impossible\n");
                };
                std::vector<std::thread> th;
                const auto t0 = std::chrono::steady_clock::now();
                for (int t = 0; t < nthr; t++) th.emplace_back(worker_t, t);
                for (auto& x : th) x.join();
                const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                tot += dt;
                if (s == 0) printf("  step0 %.2f ms\n", dt * 1e3);
                continue;
            }
            auto worker = [&](int tid) {
                std::vector<Act16> la16(a16.begin() + (size_t)s * m, a16.begin() + (size_t)(s + 1) * m);
                ActP laP;
                if (use16a) laP = aP[s];
                Act8P la8P;
                if (use8x) la8P = a8P[s];
                std::vector<Act16s> la16s;
                if (use16s) la16s.assign(a16s.begin() + (size_t)s * m, a16s.begin() + (size_t)(s + 1) * m);
                std::vector<Act8> la8(a8.begin() + (size_t)s * m, a8.begin() + (size_t)(s + 1) * m);
                std::vector<float> gate(128 * m), up(128 * m), act(GRP * m), y(H * m);
                for (int t = 0; t < m; t++)   // dn-only bench: a plausible act input
                    for (int k = 0; k < GRP; k++) act[(size_t)t * GRP + k] = silu_f(rnd_gauss()) * rnd_gauss();
                float sink = 0.f;
                for (;;) {
                    const int i = next.fetch_add(1);
                    if (i >= gps) break;
                    const char* g = pool + (size_t)list[i] * GRP_BYTES;
                    if (use8x) {
                        if (phase != 2) {
                            gu8x(g, &la8P, gate.data(), up.data());
                            if (phase == 0)
                                for (int t = 0; t < m; t++)
                                    for (int k = 0; k < GRP; k++)
                                        act[(size_t)t * GRP + k] = silu_f(gate[k * m + t]) * up[k * m + t];
                        }
                        if (phase != 1) {
                            if (phase == 0) {
                                const float* ac4[4];
                                for (int t = 0; t < m; t++) ac4[t] = act.data() + (size_t)t * GRP;
                                prep_act8p_dn(la8P, ac4);
                            }
                            dn8x(g, &la8P, y.data());
                            sink += y[0] + y[H * m - 1];
                        } else {
                            sink += gate[0] + up[0];
                        }
                    } else if (use16a) {
                        if (phase != 2) {
                            gu16asm(g, &laP, gate.data(), up.data());
                            if (phase == 0)
                                for (int t = 0; t < m; t++)
                                    for (int k = 0; k < GRP; k++)
                                        act[(size_t)t * GRP + k] = silu_f(gate[k * m + t]) * up[k * m + t];
                        }
                        if (phase != 1) {
                            if (phase == 0) {
                                const float* ac4[4];
                                for (int t = 0; t < m; t++) ac4[t] = act.data() + (size_t)t * GRP;
                                prep_actp_dn(laP, ac4);
                            }
                            dn16asm(g, &laP, y.data());
                            sink += y[0] + y[H * m - 1];
                        } else {
                            sink += gate[0] + up[0];
                        }
                    } else if (use16w) {
                        if (phase != 2) {
                            gu16w(g, la16.data(), gate.data(), up.data());
                            if (phase == 0)
                                for (int t = 0; t < m; t++)
                                    for (int k = 0; k < GRP; k++)
                                        act[(size_t)t * GRP + k] = silu_f(gate[k * m + t]) * up[k * m + t];
                        }
                        if (phase != 1) {
                            if (phase == 0)
                                for (int t = 0; t < m; t++) prep16_dn(la16[t], act.data() + (size_t)t * GRP);
                            dn16w(g, la16.data(), y.data());
                            sink += y[0] + y[H * m - 1];
                        } else {
                            sink += gate[0] + up[0];
                        }
                    } else if (use16z) {
                        if (phase != 2) {
                            gu16z(g, la16.data(), gate.data(), up.data());
                            if (phase == 0)
                                for (int t = 0; t < m; t++)
                                    for (int k = 0; k < GRP; k++)
                                        act[(size_t)t * GRP + k] = silu_f(gate[k * m + t]) * up[k * m + t];
                        }
                        if (phase != 1) {
                            if (phase == 0)
                                for (int t = 0; t < m; t++) prep16_dn(la16[t], act.data() + (size_t)t * GRP);
                            dn16z(g, la16.data(), y.data());
                            sink += y[0] + y[H * m - 1];
                        } else {
                            sink += gate[0] + up[0];
                        }
                    } else if (use16y) {
                        if (phase != 2) {
                            gu16y(g, la16.data(), gate.data(), up.data());
                            if (phase == 0)
                                for (int t = 0; t < m; t++)
                                    for (int k = 0; k < GRP; k++)
                                        act[(size_t)t * GRP + k] = silu_f(gate[k * m + t]) * up[k * m + t];
                        }
                        if (phase != 1) {
                            if (phase == 0 && !g_nosilu)
                                for (int t = 0; t < m; t++) prep16_dn(la16[t], act.data() + (size_t)t * GRP);
                            dn16y(g, la16.data(), y.data());
                            sink += y[0] + y[H * m - 1];
                        } else {
                            sink += gate[0] + up[0];
                        }
                    } else if (use16s) {
                        if (phase != 2) {
                            gu16s(g, la16s.data(), gate.data(), up.data());
                            if (phase == 0)
                                for (int t = 0; t < m; t++)
                                    for (int k = 0; k < GRP; k++)
                                        act[(size_t)t * GRP + k] = silu_f(gate[k * m + t]) * up[k * m + t];
                        }
                        if (phase != 1) {
                            if (phase == 0)
                                for (int t = 0; t < m; t++) prep16s_dn(la16s[t], act.data() + (size_t)t * GRP);
                            dn16s(g, la16s.data(), y.data());
                            sink += y[0] + y[H * m - 1];
                        } else {
                            sink += gate[0] + up[0];
                        }
                    } else if (use16) {
                        if (phase != 2) {
                            gu16(g, la16.data(), m, gate.data(), up.data());
                            if (phase == 0)
                                for (int t = 0; t < m; t++)
                                    for (int k = 0; k < GRP; k++)
                                        act[(size_t)t * GRP + k] = silu_f(gate[k * m + t]) * up[k * m + t];
                        }
                        if (phase != 1) {
                            if (phase == 0)
                                for (int t = 0; t < m; t++) prep16_dn(la16[t], act.data() + (size_t)t * GRP);
                            dn16(g, la16.data(), m, y.data());
                            sink += y[0] + y[H * m - 1];
                        } else {
                            sink += gate[0] + up[0];
                        }
                    } else {
                        if (phase != 2) {
                            gu8(g, la8.data(), m, gate.data(), up.data());
                            if (phase == 0)
                                for (int t = 0; t < m; t++)
                                    for (int k = 0; k < GRP; k++)
                                        act[(size_t)t * GRP + k] = silu_f(gate[k * m + t]) * up[k * m + t];
                        }
                        if (phase != 1) {
                            if (phase == 0)
                                for (int t = 0; t < m; t++) prep8_dn(la8[t], act.data() + (size_t)t * GRP);
                            dn8(g, la8.data(), m, y.data());
                            sink += y[0] + y[H * m - 1];
                        } else {
                            sink += gate[0] + up[0];
                        }
                    }
                }
                if (sink == 1e30f) printf("impossible\n");
            };
            std::vector<std::thread> th;
            const auto t0 = std::chrono::steady_clock::now();
            for (int t = 0; t < nthr; t++) th.emplace_back(worker, t);
            for (auto& x : th) x.join();
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            tot += dt;
            if (s == 0) printf("  step0 %.2f ms\n", dt * 1e3);
        }
        const double per_step_ms = tot / steps * 1e3;
        const double gb = (double)gps * GRP_BYTES / 1e9;
        printf("variant %s threads %d: %.2f ms/step, %.2f GB/step -> %.1f GB/s  (%d groups/step x %d tokens)\n",
               variant.c_str(), nthr, per_step_ms, gb, gb / (tot / steps), gps, m);
        free(pool);
        return 0;
    }
    fprintf(stderr, "unknown mode\n");
    return 1;
}
