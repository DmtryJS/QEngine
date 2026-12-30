// CPU lane for Qwen3.8-Flash-Next (AVX2+FMA): see cpu_lane.h. Derived from bench/flashnext_sm75/cpulane_spike
// (spike_cpu.cpp: Act8P, prep_act8p, gu8x, dn8x; the asm variants stay in the spike).
#include "cpu_lane.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#include <cstdio>
#include <cstdlib>

namespace qfl {
namespace lane {
namespace {

constexpr int CHUNKS = HID / 64;         // 40 chunks of 64 k in gate_up
constexpr int GROUPS = HID / 128;        // 20 scale groups
constexpr int TILES_GU = 2 * GRPD / 16;  // 16
constexpr int TILES_DN = HID / 16;       // 160
constexpr int DN_CHUNKS = GRPD / 64;     // 2
constexpr size_t GG_Q = 327680, GG_S = 10240, GD_Q = 163840, GD_S = 5120;
static_assert(GG_Q + GG_S + GD_Q + GD_S == REC_BYTES, "group record size");

inline float f16_to_f32(uint16_t h) {
    _Float16 f;
    std::memcpy(&f, &h, 2);
    return (float)f;
}
inline uint16_t f32_to_f16(float v) { return (uint16_t)_cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT); }

// The engine stores xh_ divided by this constant and returns the factor inside the weight scale (gemv_h16.cuh).
constexpr float kXhScale = 16.f;

// k index of byte slot b (0..63) inside a 64-k chunk of the repack_w4 word order (the engine's XH layout)
constexpr int kOff[4] = {0, 8, 1, 9};
inline int perm_k(int c, int b) {
    const int w = b >> 2, e = b & 3;
    const int t = w >> 2, j = w & 3;
    return c * 64 + 16 * j + 2 * t + kOff[e];
}

struct ActTile {  // the XH-layout activations of one 4-row tile, quantised to int8 per 128-k group
    alignas(64) int8_t q[CHUNKS][4][64];
    alignas(64) float s[GROUPS][4];
    alignas(64) int32_t sumq[GROUPS][4];
};
struct ActDn {  // the down projection's input: act = silu(gate) * up * w, one 128-group
    alignas(64) int8_t dq[DN_CHUNKS][4][64];
    alignas(64) float ds[4];
    alignas(64) int32_t dsumq[4];
};

// xh: fp16 [m][HID] in the XH layout; the tile's 4 rows are tile+0 .. tile+3 (>= m: zero)
void prep_tile(ActTile& a, const uint16_t* xh, int m, int tile) {
    const uint16_t* xr[4];
    for (int t = 0; t < 4; t++) xr[t] = tile + t < m ? xh + (size_t)(tile + t) * HID : nullptr;
    const __m256i absmask = _mm256_set1_epi32(0x7fffffff);
    const __m256i v127 = _mm256_set1_epi32(127), vn127 = _mm256_set1_epi32(-127);
    // xh_pos(perm_k(c, b)) swaps the two low bits of b: byte slot b must read physical lane [0,2,1,3,4,6,5,7].
    const __m256i qperm = _mm256_setr_epi32(0, 2, 1, 3, 4, 6, 5, 7);
    for (int gi = 0; gi < GROUPS; gi++) {
        float sc[4];
        for (int t = 0; t < 4; t++) {
            float amax = 0.f;
            if (xr[t]) {
                const uint16_t* p = xr[t] + gi * 128;
                __m256 vmax = _mm256_setzero_ps();
                for (int k = 0; k < 128; k += 8) {
                    const __m256 f = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(p + k)));
                    vmax = _mm256_max_ps(vmax, _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(f), absmask)));
                }
                __m128 lo = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
                lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
                lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 1));
                amax = _mm_cvtss_f32(lo);
            }
            sc[t] = amax > 0.f ? amax / 127.f : 1.f;
            a.s[gi][t] = sc[t];
        }
        int32_t sum[4] = {};
        for (int c = 2 * gi; c < 2 * gi + 2; c++)
            for (int t = 0; t < 4; t++) {
                if (!xr[t]) {
                    memset(a.q[c][t], 0, 64);
                    continue;
                }
                const uint16_t* p = xr[t] + c * 64;
                const __m256 vinv = _mm256_set1_ps(1.f / sc[t]);
                __m256i qsum = _mm256_setzero_si256();
                for (int b = 0; b < 64; b += 8) {
                    __m256 f = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(p + b)));
                    f = _mm256_permutevar8x32_ps(f, qperm);
                    __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(f, vinv));
                    q = _mm256_max_epi32(_mm256_min_epi32(q, v127), vn127);
                    qsum = _mm256_add_epi32(qsum, q);
                    const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
                    _mm_storel_epi64((__m128i*)(&a.q[c][t][b]), _mm_packs_epi16(p16, p16));
                }
                __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(qsum), _mm256_extracti128_si256(qsum, 1));
                s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
                s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
                sum[t] += _mm_cvtsi128_si32(s128);
            }
        for (int t = 0; t < 4; t++) a.sumq[gi][t] = sum[t];
    }
}

void prep_dn(ActDn& a, const float* const* act) {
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
inline __m128 hsum4_ps(__m256 a, __m256 b, __m256 c, __m256 d) {
    const __m256 t0 = _mm256_hadd_ps(a, b);
    const __m256 t1 = _mm256_hadd_ps(c, d);
    const __m256 t2 = _mm256_hadd_ps(t0, t1);
    return _mm_add_ps(_mm256_castps256_ps128(t2), _mm256_extractf128_ps(t2, 1));
}

// gate / up: [128][4] (column-major over the 4 tokens of the tile)
void gu8x(const char* g, const ActTile* act, float* gate, float* up) {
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
                    if (gp < 7) {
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
                    const float wsc = f16_to_f32(*(const uint16_t*)(sb + (gi * 16 + gp + row * 8) * 2)) * kXhScale;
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

// down: y [HID][4] (column-major over the 4 tokens of the tile)
void dn8x(const char* g, const ActDn* act, float* y) {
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
                    if (gp < 7 && cc == 0) _mm_prefetch(p + 64, _MM_HINT_T0);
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

inline float silu_f(float v) { return v / (1.f + std::exp(-v)); }

// one job: the group's gate/up, the activation (silu * up * w, pre-quantised for the down), the down projection;
// the tile's 4 rows are accumulated into acc[row][HID].
void run_job(const Job& j, const ActTile* xa, float* acc, int m) {
    alignas(64) float gate[GRPD * 4], up[GRPD * 4];
    alignas(64) float act[4][GRPD];
    alignas(64) ActDn dn;
    alignas(64) float y[HID * 4];
    gu8x((const char*)j.rec, xa, gate, up);
    const float* ac4[4];
    for (int t = 0; t < 4; t++) {
        ac4[t] = act[t];
        if (j.w[t] == 0.f) {
            for (int k = 0; k < GRPD; k++) act[t][k] = 0.f;
            continue;
        }
        for (int k = 0; k < GRPD; k++) {
            // match store_xh: clamp +-kXhClamp, divide by kXhScale, round to fp16, and restore the scale
            float v = silu_f(gate[k * 4 + t]) * up[k * 4 + t] * j.w[t];
            v = std::fmin(2047.f, std::fmax(-2047.f, v)) * (1.f / kXhScale);
            act[t][k] = f16_to_f32(f32_to_f16(v)) * kXhScale;
        }
    }
    prep_dn(dn, ac4);
    dn8x((const char*)j.rec, &dn, y);
    for (int t = 0; t < 4; t++) {
        const int row = j.tile + t;
        if (j.w[t] == 0.f || row >= m) continue;
        float* o = acc + (size_t)row * HID;
        const float* yt = y + t;
        for (int c = 0; c < HID; c++) o[c] += yt[c * 4];
    }
}

// ---------------------------------------------------------------- the pool
// Two card workers of one process submit their layers at the same time: two submission slots, every worker walks the
// active slots in order (slot 0 then 1). A job j of a submission always lands on worker j % T, so the per-worker sums
// and the reduction in worker order are deterministic for a fixed thread count.
constexpr int SLOTS = 2;
struct Sub {
    const Batch* b = nullptr;
    const ActTile* tiles[ROWS / 4] = {};
    int active = 0;                // workers taking part: min(T, njobs)
    std::atomic<int> done{0};      // workers that finished this submission
    // 0: free/being prepared; >0: a complete, immutable submission. Public fields are written before the release
    // store and read after the acquire load; the slot is not reused until release_slot() clears it.
    std::atomic<uint64_t> gen{0};
    bool busy = false;             // under subm_mu only (the submitters' free-slot bookkeeping)
};
struct Pool {
    int T = 0;                  // workers; 0: the caller does everything
    int spin = 40000;           // spin iterations before sleeping between submissions
    bool ok = false;
    std::vector<std::thread> th;
    std::vector<std::vector<float>> acc[SLOTS];  // [slot][worker][ROWS * HID]
    Sub subs[SLOTS];
    std::atomic<uint64_t> tick{0};   // bumped on every submission: wakes the workers
    std::atomic<bool> stop{false};
    std::mutex wake_mu;              // guards tick updates with cv checks/waits (no lost wake-ups)
    std::condition_variable cv;
    std::mutex subm_mu;              // serialises submitters claiming a slot
    std::condition_variable subm_cv;
    ActTile tiles[2][ROWS / 4];      // per slot, the step's tiles (<= ROWS / 4)
};

Pool* g = nullptr;
int g_refs = 0;  // one per Worker that called init(); the last shutdown() stops the pool
std::mutex g_mu;

void worker_body(int tid) {
    Pool& p = *g;
    uint64_t seen = 0;
    uint64_t seen_sl[SLOTS] = {};
    const int spin_n = p.spin;
    for (;;) {
        uint64_t t = p.tick.load(std::memory_order_acquire);
        if (t == seen) {
            int spins = 0;
            while (t == seen && spins < spin_n) {  // stay hot between the layers of a step
                if (p.stop.load(std::memory_order_acquire)) return;
                t = p.tick.load(std::memory_order_acquire);
                spins++;
            }
            if (t == seen) {
                std::unique_lock lk(p.wake_mu);
                p.cv.wait_for(lk, std::chrono::milliseconds(5), [&] {
                    return p.tick.load(std::memory_order_acquire) != seen || p.stop.load(std::memory_order_acquire);
                });
                t = p.tick.load(std::memory_order_acquire);
                if (p.stop.load(std::memory_order_acquire) && t == seen) return;
            }
        }
        seen = t;
        for (int sl = 0; sl < SLOTS; sl++) {
            Sub& s = p.subs[sl];
            const uint64_t gen = s.gen.load(std::memory_order_acquire);
            if (gen == 0 || gen == seen_sl[sl]) continue;
            seen_sl[sl] = gen;
            if (tid >= s.active) continue;
            const Batch& b = *s.b;  // valid until our done increment: the submitter waits for all active workers
            std::vector<float>& a = p.acc[sl][tid];
            std::memset(a.data(), 0, (size_t)b.m * HID * 4);
            for (int j = tid; j < b.njobs; j += p.T) run_job(b.jobs[j], s.tiles[(size_t)(b.jobs[j].tile >> 2)], a.data(), b.m);
            s.done.fetch_add(1, std::memory_order_release);
        }
    }
}

int claim_slot() {
    Pool& p = *g;
    std::unique_lock lk(p.subm_mu);
    for (;;) {
        for (int sl = 0; sl < SLOTS; sl++)
            if (!p.subs[sl].busy) {
                p.subs[sl].busy = true;
                p.subs[sl].gen.store(0, std::memory_order_release);  // no worker reads it while it is prepared
                return sl;
            }
        p.subm_cv.wait(lk);
    }
}

void release_slot(int sl) {
    Pool& p = *g;
    p.subs[sl].gen.store(0, std::memory_order_release);  // the Batch pointer is about to die; hide the slot first
    {
        std::lock_guard lk(p.subm_mu);
        p.subs[sl].busy = false;
    }
    p.subm_cv.notify_one();
}

}  // namespace

bool init(int threads) {
    std::lock_guard<std::mutex> ilk(g_mu);
    if (g) { g_refs++; return g->ok; }
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c")) return false;
    auto* p = new Pool();
    g_refs = 1;
    p->T = threads;
    if (const char* sp = std::getenv("FLASH_CPU_LANE_SPIN")) p->spin = std::atoi(sp);
    p->ok = true;
    g = p;
    const int nw = threads > 0 ? threads : 1;
    for (int sl = 0; sl < SLOTS; sl++) p->acc[sl].assign((size_t)nw, std::vector<float>((size_t)ROWS * HID, 0.f));
    if (threads > 0) {
        p->th.reserve((size_t)threads);
        for (int t = 0; t < threads; t++) p->th.emplace_back(worker_body, t);
    }
    return true;
}

int threads() { return g ? g->T : 0; }

void shutdown() {
    std::lock_guard<std::mutex> ilk(g_mu);
    if (!g) return;
    if (--g_refs > 0) return;
    Pool* p = g;
    {
        std::lock_guard lk(p->wake_mu);
        p->stop.store(true, std::memory_order_release);
        p->tick.fetch_add(1, std::memory_order_release);
    }
    p->cv.notify_all();
    for (auto& t : p->th) t.join();
    delete p;
    g = nullptr;
    g_refs = 0;
}

void add(const Batch& b) {
    Pool* p = g;
    if (!p || b.njobs <= 0 || b.m <= 0) return;
    static const bool timing = std::getenv("FLASH_LANE_TIME") && std::getenv("FLASH_LANE_TIME")[0] != '0';
    const auto t0 = std::chrono::steady_clock::now();
    const int m = std::min(b.m, ROWS);
    const int ntiles = (m + 3) / 4;
    const int sl = claim_slot();
    Sub& s = p->subs[sl];
    s.b = &b;
    for (int ti = 0; ti < ntiles; ti++) {
        prep_tile(p->tiles[sl][ti], (const uint16_t*)b.xh, m, ti * 4);
        s.tiles[ti] = &p->tiles[sl][ti];
    }
    std::vector<float>& out = p->acc[sl][0];
    const auto t1 = std::chrono::steady_clock::now();
    if (p->T <= 0) {
        std::memset(out.data(), 0, (size_t)m * HID * 4);
        for (int j = 0; j < b.njobs; j++) run_job(b.jobs[j], s.tiles[(size_t)(b.jobs[j].tile >> 2)], out.data(), m);
        for (size_t i = 0; i < (size_t)m * HID; i++) b.out[i] += out[i];
        release_slot(sl);
        return;
    }
    const int active = std::min(p->T, b.njobs);
    s.active = active;
    s.done.store(0, std::memory_order_relaxed);
    static std::atomic<uint64_t> gen_ctr{0};
    s.gen.store(gen_ctr.fetch_add(1) + 1, std::memory_order_release);
    {
        std::lock_guard lk(p->wake_mu);
        p->tick.fetch_add(1, std::memory_order_release);
    }
    p->cv.notify_all();
    while (s.done.load(std::memory_order_acquire) < active) _mm_pause();
    const auto t2 = std::chrono::steady_clock::now();
    {  // every worker stored its part (all workers walk the slots in order)
        const size_t n = (size_t)m * HID, n8 = n & ~(size_t)7;
        for (size_t i = 0; i < n8; i += 8) {
            __m256 v = _mm256_loadu_ps(b.out + i);
            for (int w = 0; w < active; w++) v = _mm256_add_ps(v, _mm256_loadu_ps(p->acc[sl][w].data() + i));
            _mm256_storeu_ps(b.out + i, v);
        }
        for (size_t i = n8; i < n; i++)
            for (int w = 0; w < active; w++) b.out[i] += p->acc[sl][w][i];
        release_slot(sl);
    }
    if (timing) {
        static thread_local double a_claim = 0, a_prep = 0, a_work = 0, a_red = 0; static thread_local int n = 0, nj = 0;
        const auto t3 = std::chrono::steady_clock::now();
        a_claim += std::chrono::duration<double, std::milli>(t1 - t0).count();
        a_work += std::chrono::duration<double, std::milli>(t2 - t1).count();
        a_red += std::chrono::duration<double, std::milli>(t3 - t2).count();
        nj += b.njobs;
        if (++n % 48 == 0) {
            fprintf(stderr, "[lane-add] %d calls: claim+prep %.1f ms, work %.1f ms, reduce %.1f ms, jobs/call %.1f\n",
                    n, a_claim, a_work, a_red, (double)nj / n);
            a_claim = a_work = a_red = 0; n = 0; nj = 0;
        }
    }
}

}  // namespace lane
}  // namespace qfl
