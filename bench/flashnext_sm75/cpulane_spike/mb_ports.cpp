// mb_ports.cpp — Haswell(-EP) throughput probe for the AVX2 ops the lane kernel leans on:
// vpmaddwd (int16 x int16 -> int32), vpmaddubs (u8 x i8 -> i16), vpaddd, vpmovzxbw, vpand.
// 8 independent accumulators, 1e8 iterations, reports cycles per instruction at 2.5 GHz (measured clock).
#include <immintrin.h>
#include <chrono>
#include <cstdio>

static inline double clk() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <typename F>
static double run(const char* name, int n, F f) {
    __m256i a[8];
    for (int i = 0; i < 8; i++) a[i] = _mm256_set1_epi32(i + 1);
    const __m256i b = _mm256_set1_epi32(0x01010101), c = _mm256_set1_epi16(3);
    auto t0 = std::chrono::steady_clock::now();
    f(a, b, c, n);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    long long s = 0;
    for (int i = 0; i < 8; i++) s += _mm256_extract_epi32(a[i], 0);
    const double per = dt / ((double)n * 8) * 2.5e9;   // cycles per instruction at 2.5 GHz
    printf("%-12s %6.2f cycles/instr (sink %lld)\n", name, per, s & 0xff);
    return per;
}

int main() {
    const int n = 100000000;
    run("vpaddd", n, [](__m256i* a, __m256i b, __m256i, int n) {
        for (int i = 0; i < n; i++)
#pragma GCC unroll 8
            for (int j = 0; j < 8; j++) a[j] = _mm256_add_epi32(a[j], b);
    });
    run("vpmaddwd", n, [](__m256i* a, __m256i b, __m256i, int n) {
        for (int i = 0; i < n; i++)
#pragma GCC unroll 8
            for (int j = 0; j < 8; j++) a[j] = _mm256_add_epi32(a[j], _mm256_madd_epi16(a[j], b));
    });
    run("vpmaddubsw", n, [](__m256i* a, __m256i b, __m256i, int n) {
        for (int i = 0; i < n; i++)
#pragma GCC unroll 8
            for (int j = 0; j < 8; j++) a[j] = _mm256_add_epi16(a[j], _mm256_maddubs_epi16(a[j], b));
    });
    run("vpmovzxbw", n, [](__m256i* a, __m256i, __m256i, int n) {
        for (int i = 0; i < n; i++)
#pragma GCC unroll 8
            for (int j = 0; j < 8; j++) a[j] = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(a[j]));
    });
    run("vpand", n, [](__m256i* a, __m256i b, __m256i, int n) {
        for (int i = 0; i < n; i++)
#pragma GCC unroll 8
            for (int j = 0; j < 8; j++) a[j] = _mm256_and_si256(a[j], b);
    });
    return 0;
}
