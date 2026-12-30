// spike_gpu.cu — GPU reference for the CPU lane spike: runs the engine's own decode kernels
// (flash::k_moe_gu<1,1>, flash::k_moe_dn<...,1>) on the same group bytes and activations as spike_cpu,
// plus a copy of the gate/up loop that stores the raw gate / up floats instead of the XH act.
//
// usage: spike_gpu <groups.bin> <ngroups> <x.bin> <m> <out.bin>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/models/qfn/kernels.cuh"

using namespace flash;   // H, GRP, MoeJob, MAXM, GRP_BYTES, the kernels

// ---- stubs for the host-side helpers the shared headers declare (watchdog.cu in the engine)
void qe_fatal_cuda(int err, const char* file, int line) {
    fprintf(stderr, "CUDA failure %d at %s:%d\n", err, file, line);
    abort();
}
void qe_fatal_check() {}
void qe_fatal_begin() {}
void qe_load_oom_exit(const char* reason) {
    fprintf(stderr, "load oom: %s\n", reason);
    abort();
}
void qe_set_load_oom_fallback(void (*)(), bool) {}
bool qe_load_oom_fallback_armed() { return false; }
void qe_load_oom_fallback() {}
void qe_ws_oom_throw() {}
void qe_wd_register(void (*)(const QeWdDev&)) {}

// pack fp32 x[m][H] -> XH fp16 layout exactly as the engine's producers do (store_xh)
__global__ void k_pack_xh(const float* __restrict__ x, __half* __restrict__ xh, int m) {
    const int tok = blockIdx.y, k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= H) return;
    store_xh(xh + (size_t)tok * H, k, x[(size_t)tok * H + k]);
}

// gate / up of one job, same arithmetic as flash::k_moe_gu<1,1>, stored as fp32 (no silu, no jw)
__global__ void __launch_bounds__(128, 4) k_ref_gu_raw(const MoeJob* __restrict__ jobs, const __half* __restrict__ x,
                                                      float* __restrict__ gate, float* __restrict__ up, int m) {
    constexpr int NT = 1, WF = 0;
    const int job = blockIdx.y;
    const MoeJob jb = jobs[job];
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = 4;
    const int g = lane >> 2, t4 = lane & 3;
    constexpr int groups = H >> 7, chunks = H >> 6;
    const int gb = warp * groups / nwarps, ge = (warp + 1) * groups / nwarps;
    const uint4* qp = jb.gq + (size_t)r * chunks * 32 + lane;
    const __half* sp = jb.gs + (size_t)r * groups * 16;
    const uint4* xr[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int tok = 8 * j + g < m ? 8 * j + g : 0;
        xr[j] = reinterpret_cast<const uint4*>(x + (size_t)tok * H + t4 * 16);
    }
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    constexpr int GW = groups / 4;
    uint4 wv[GW][2];
    float sgv[GW][2];
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        wv[a2][0] = __ldg(qp + (size_t)(2 * gi) * 32);
        wv[a2][1] = __ldg(qp + (size_t)(2 * gi + 1) * 32);
        sgv[a2][0] = __half2float(sp[gi * 16 + g]) * (kXhScale * wf_scale<WF>());
        sgv[a2][1] = __half2float(sp[gi * 16 + g + 8]) * (kXhScale * wf_scale<WF>());
    }
#pragma unroll
    for (int a2 = 0; a2 < GW; a2++) {
        const int gi = gb + a2;
        const float sg = sgv[a2][0], sg8 = sgv[a2][1];
        const uint4 w0 = wv[a2][0], w1 = wv[a2][1];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const int ch = 2 * gi + c;
            const uint4 wc = c ? w1 : w0;
            uint32_t hacc[NT][2];
            uint4 b0[NT], b1[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                hacc[j][0] = hacc[j][1] = 0u;
                b0[j] = xr[j][(size_t)ch * 8];
                b1[j] = xr[j][(size_t)ch * 8 + 1];
            }
            const uint32_t words[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                uint32_t a[4];
                xh_dequant(words[q], a);
#pragma unroll
                for (int j = 0; j < NT; j++) {
                    const uint4& bb = (q >> 1) ? b1[j] : b0[j];
                    xh_mma(hacc[j], a, (q & 1) ? bb.z : bb.x, (q & 1) ? bb.w : bb.y);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; j++) xh_flush(acc[j], hacc[j], sg, sg8);
        }
    }
    __shared__ float red[4][NT][32][4];
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) red[warp][j][lane][i] = acc[j][i];
    __syncthreads();
    if (warp != 0) return;
    const int col = r * 8 + g;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        for (int w2 = 1; w2 < nwarps; w2++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[j][i] += red[w2][j][lane][i];
        const int n0 = 8 * j + 2 * t4, n1 = n0 + 1;
        if (n0 < m) {
            gate[(size_t)job * m * GRP + (size_t)n0 * GRP + col] = acc[j][0];
            up[(size_t)job * m * GRP + (size_t)n0 * GRP + col] = acc[j][2];
        }
        if (n1 < m) {
            gate[(size_t)job * m * GRP + (size_t)n1 * GRP + col] = acc[j][1];
            up[(size_t)job * m * GRP + (size_t)n1 * GRP + col] = acc[j][3];
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: spike_gpu <groups.bin> <ngroups> <x.bin> <m> <out.bin>\n"); return 1; }
    const char* gp = argv[1];
    const int ng = atoi(argv[2]);
    const char* xp = argv[3];
    const int m = atoi(argv[4]);
    const char* outp = argv[5];
    std::vector<char> groups((size_t)ng * GRP_BYTES);
    FILE* f = fopen(gp, "rb");
    if (fread(groups.data(), GRP_BYTES, ng, f) != (size_t)ng) { fprintf(stderr, "groups read\n"); return 1; }
    fclose(f);
    std::vector<float> xs((size_t)ng * m * H);
    f = fopen(xp, "rb");
    if (fread(xs.data(), 4, xs.size(), f) != xs.size()) { fprintf(stderr, "x read\n"); return 1; }
    fclose(f);

    char* dgrp = nullptr;
    CUDA_CHECK(cudaMalloc(&dgrp, groups.size()));
    CUDA_CHECK(cudaMemcpy(dgrp, groups.data(), groups.size(), cudaMemcpyHostToDevice));
    MoeJob* djob = nullptr;
    CUDA_CHECK(cudaMalloc(&djob, sizeof(MoeJob)));
    int* dnj = nullptr;
    CUDA_CHECK(cudaMalloc(&dnj, 4));
    const int one = 1;
    CUDA_CHECK(cudaMemcpy(dnj, &one, 4, cudaMemcpyHostToDevice));
    float* djw = nullptr;
    CUDA_CHECK(cudaMalloc(&djw, (size_t)MAXM * 4));
    std::vector<float> jw((size_t)MAXM, 1.f);
    CUDA_CHECK(cudaMemcpy(djw, jw.data(), (size_t)MAXM * 4, cudaMemcpyHostToDevice));
    float* dx = nullptr;
    CUDA_CHECK(cudaMalloc(&dx, (size_t)m * H * 4));
    __half* dxh = nullptr;
    CUDA_CHECK(cudaMalloc(&dxh, (size_t)m * H * 2));
    __half* dacth = nullptr;
    CUDA_CHECK(cudaMalloc(&dacth, (size_t)MAXM * GRP * 2));
    float* dpart = nullptr;
    CUDA_CHECK(cudaMalloc(&dpart, (size_t)m * H * 4));
    float* dgate = nullptr;
    float* dup = nullptr;
    CUDA_CHECK(cudaMalloc(&dgate, (size_t)m * GRP * 4));
    CUDA_CHECK(cudaMalloc(&dup, (size_t)m * GRP * 4));

    const size_t per = (size_t)128 + 128 + H;
    std::vector<float> out((size_t)ng * m * per, 0.f);
    std::vector<float> actdump((size_t)ng * m * GRP, 0.f);
    std::vector<float> hgate((size_t)m * GRP), hup((size_t)m * GRP), hpart((size_t)m * H);
    std::vector<__half> hacth((size_t)MAXM * GRP);
    for (int gidx = 0; gidx < ng; gidx++) {
        const char* b = dgrp + (size_t)gidx * GRP_BYTES;
        MoeJob jb;
        jb.gq = reinterpret_cast<const uint4*>(b);
        jb.gs = reinterpret_cast<const __half*>(b + GG_Q);
        jb.dq = reinterpret_cast<const uint4*>(b + GG_Q + GG_S);
        jb.ds = reinterpret_cast<const __half*>(b + GG_Q + GG_S + GD_Q);
        CUDA_CHECK(cudaMemcpy(djob, &jb, sizeof(MoeJob), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx, xs.data() + (size_t)gidx * m * H, (size_t)m * H * 4, cudaMemcpyHostToDevice));
        k_pack_xh<<<dim3(H / 128, m), 128>>>(dx, dxh, m);
        // engine kernels
        flash::k_moe_gu<1, 0><<<dim3(2 * GRP / 16, 1), 128>>>(djob, dnj, djw, dxh, dacth, m);
        flash::k_moe_dn<1, false, false, 0><<<H / 16, 256>>>(djob, dnj, dacth, dpart, m);
        CUDA_CHECK(cudaDeviceSynchronize());
        // raw gate/up
        k_ref_gu_raw<<<dim3(2 * GRP / 16, 1), 128>>>(djob, dxh, dgate, dup, m);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hgate.data(), dgate, (size_t)m * GRP * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hup.data(), dup, (size_t)m * GRP * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hpart.data(), dpart, (size_t)m * H * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hacth.data(), dacth, (size_t)MAXM * GRP * 2, cudaMemcpyDeviceToHost));
        for (int t = 0; t < m; t++) {
            float* o = out.data() + ((size_t)gidx * m + t) * per;
            memcpy(o, hgate.data() + (size_t)t * GRP, GRP * 4);
            memcpy(o + 128, hup.data() + (size_t)t * GRP, GRP * 4);
            memcpy(o + 256, hpart.data() + (size_t)t * H, H * 4);
            // (act as the engine produced it, for a separate check)
            for (int k = 0; k < GRP; k++) {   // un-permute the XH layout and undo the 1/16 scale
                const int pos = (k & ~63) | (k & 1) | ((k >> 2) & 14) | ((k & 6) << 3);
                actdump[((size_t)gidx * m + t) * GRP + k] = __half2float(hacth[(size_t)t * GRP + pos]) * kXhScale;
            }
        }
    }
    // out.bin holds one impl per file but compare.py expects 3 impls: write the same impl 0,1,2
    std::vector<float> out3((size_t)3 * ng * m * per);
    for (int i = 0; i < 3; i++) memcpy(out3.data() + (size_t)i * ng * m * per, out.data(), out.size() * 4);
    f = fopen(outp, "wb");
    fwrite(out3.data(), 4, out3.size(), f);
    fclose(f);
    printf("wrote %s: %d groups x %d tokens\n", outp, ng, m);
    if (argc > 6) {
        FILE* fa = fopen(argv[6], "wb");
        fwrite(actdump.data(), 4, actdump.size(), fa);
        fclose(fa);
        printf("wrote %s: act dump\n", argv[6]);
    }
    return 0;
}
