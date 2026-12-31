// Compare the grouped gate/up kernels on synthetic INT4 data, including
// partial tiles, grid-stride jobs, inactive slots and host-mapped groups.
// nvcc -std=c++20 --expt-relaxed-constexpr --use_fast_math -O3 -arch=sm_75 -Isrc bench/flashnext_sm75/gu_tiles.cu src/common/kernels/watchdog.cu
#include "models/qfn/kernels.cuh"
#include <type_traits>
#include <random>
#include <vector>
#include <cstring>
using namespace flash;

#define GPU_CHECK(expr) do { auto err = (expr); if (err != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(err)); exit(1); } } while (0)

template<class T> T* device_copy(const std::vector<T>& src) {
    T* p;
    GPU_CHECK(cudaMalloc(&p, src.size() * sizeof(T)));
    GPU_CHECK(cudaMemcpy(p, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

int main(int argc, char** argv) {
    GPU_CHECK(cudaSetDevice(argc > 1 ? atoi(argv[1]) : 0));
    constexpr int jobs = 48;
    std::mt19937 gen(75);
    std::vector<unsigned char> packed(jobs * (GG_Q + GG_S));
    for (auto& b : packed) b = gen() & 255;
    for (int j = 0; j < jobs; ++j) {
        for (size_t s = 0; s < GG_S; s += 2) {
            __half scale = __float2half((1 + gen() % 15) / 1024.f);
            memcpy(packed.data() + j * (GG_Q + GG_S) + GG_Q + s, &scale, 2);
        }
    }
    auto dev = device_copy(packed);
    unsigned char *host, *mapped;
    GPU_CHECK(cudaHostAlloc(&host, packed.size(), cudaHostAllocMapped));
    memcpy(host, packed.data(), packed.size());
    GPU_CHECK(cudaHostGetDevicePointer(&mapped, host, 0));
    std::vector<MoeJob> table(jobs);
    std::vector<__half> x(24 * H);
    std::vector<float> weights(jobs * MAXM);
    for (auto& v : x) v = __float2half((int(gen() % 201) - 100) / 512.f);
    for (auto& v : weights) v = (1 + gen() % 15) / 32.f;
    auto dx = device_copy(x);
    auto dw = device_copy(weights);
    auto nj = device_copy(std::vector<int>{jobs});
    std::vector<int> rows(jobs * (MAXM + 1));
    std::vector<__half> ref(jobs * MAXM * GRP), got(ref.size());
    auto dst = device_copy(ref);
    for (int m : {9, 15, 16, 17, 23, 24}) {
        for (int j = 0; j < jobs; j++) {
            auto p = (j % 2 ? mapped : dev) + j * (GG_Q + GG_S);
            table[j] = {reinterpret_cast<uint4*>(p), reinterpret_cast<__half*>(p + GG_Q), nullptr, nullptr};
            auto r = rows.data() + j * (MAXM + 1);
            r[0] = 1 + (j / 2) % m;
            for (int i = 0; i < r[0]; i++) r[i + 1] = (i + j) % m;
        }
        auto dt = device_copy(table);
        auto dr = device_copy(rows);
        auto check = [&](auto& out, auto tiles) {
            GPU_CHECK(cudaMemset(dst, 0xa5, out.size() * 2));
            k_moe_gu_g<0, decltype(tiles)::value><<<dim3(2 * GRP / 16, 11), 128>>>(dt, nj, dr, dw, dx, dst);
            GPU_CHECK(cudaGetLastError());
            GPU_CHECK(cudaMemcpy(out.data(), dst, out.size() * 2, cudaMemcpyDeviceToHost));
        };
        check(ref, std::integral_constant<int, 4>{});
        if (m <= 16) check(got, std::integral_constant<int, 2>{});
        else check(got, std::integral_constant<int, 3>{});
        if (memcmp(ref.data(), got.data(), ref.size() * 2)) {
            fprintf(stderr, "mismatch m=%d\n", m);
            return 1;
        }
        // A paired microbenchmark, not a throughput estimate for full decoding.
        cudaEvent_t begin, end;
        GPU_CHECK(cudaEventCreate(&begin));
        GPU_CHECK(cudaEventCreate(&end));
        auto bench = [&](auto tiles) {
            GPU_CHECK(cudaEventRecord(begin));
            for (int rep = 0; rep < 40; ++rep)
                k_moe_gu_g<0, decltype(tiles)::value><<<dim3(2 * GRP / 16, jobs), 128>>>(dt, nj, dr, dw, dx, dst);
            GPU_CHECK(cudaGetLastError());
            GPU_CHECK(cudaEventRecord(end));
            GPU_CHECK(cudaEventSynchronize(end));
            float ms = 0;
            GPU_CHECK(cudaEventElapsedTime(&ms, begin, end));
            return ms * 1000 / 40;
        };
        auto candidate = [&]() {
            return m <= 16 ? bench(std::integral_constant<int, 2>{}) : bench(std::integral_constant<int, 3>{});
        };
        auto baseline = [&]() { return bench(std::integral_constant<int, 4>{}); };
        baseline();
        candidate();
        const float a = baseline();
        const float b = candidate();
        const float c = candidate();
        const float d = baseline();
        printf("m=%d identical, us baseline %.2f specialized %.2f\n", m, (a + d) / 2, (b + c) / 2);
        GPU_CHECK(cudaEventDestroy(begin));
        GPU_CHECK(cudaEventDestroy(end));
        GPU_CHECK(cudaFree(dt));
        GPU_CHECK(cudaFree(dr));
    }
    GPU_CHECK(cudaFreeHost(host));
    for (void* p : std::vector<void*>{dev, dx, dw, nj, dst}) GPU_CHECK(cudaFree(p));
}
