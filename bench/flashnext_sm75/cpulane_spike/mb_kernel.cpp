// mb_kernel.cpp — in-cache ceiling of the asm inner loops: one tile (20 KiB weights, 20 KiB acts) re-read many
// times, so nothing but L1/L2 matters. Reports cycles per 64-byte weight block and per instruction.
#include <immintrin.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct GuArgs {
    const char* p;
    const int16_t* act;
    const float* s;
    const int32_t* q;
    const char* sp;
    float* out;
    int ngi;
    int shift;
};
extern "C" void gu_row_asm(const GuArgs* a);

int main(int argc, char** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 200000;
    const int ngi = 20;
    // one 16-row tile of one chunk group: ngi * 1024 bytes of weights per row pair
    const size_t WB = (size_t)ngi * 1024 * 8;    // 8 row pairs
    char* w = (char*)aligned_alloc(64, WB);
    int16_t* act = (int16_t*)aligned_alloc(64, (size_t)ngi * 4 * 64 * 2);
    float* s = (float*)aligned_alloc(64, (size_t)ngi * 4 * 4);
    int32_t* q = (int32_t*)aligned_alloc(64, (size_t)ngi * 4 * 4);
    char* sp = (char*)aligned_alloc(64, (size_t)ngi * 32);
    float out[4];
    for (size_t i = 0; i < WB; i++) w[i] = (char)(i * 7);
    GuArgs a;
    a.p = w;
    a.act = act;
    a.s = s;
    a.q = q;
    a.sp = sp;
    a.out = out;
    a.ngi = ngi;
    a.shift = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; r++) gu_row_asm(&a);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double blocks = (double)reps * ngi * 2;   // 64-byte blocks per call: ngi * 2 chunks
    printf("gu_row_asm: %.2f s for %.1fM blocks -> %.2f ns/block (%.1f cycles at 3.3 GHz)\n", dt, blocks / 1e6,
           dt / blocks * 1e9, dt / blocks * 3.3e9);
    printf("  out %f (sink)\n", out[0]);
    return 0;
}
