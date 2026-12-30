// [cpu-lane] Host lane plumbing for the Flash-Next decode path (FLASH_CPU_LANE=1): the routing of the layer comes back
// to the host, the job list is split into resident groups (the GPU, uploaded as before) and expert-cache misses (the
// host, qfl::lane). A piece of engine.cu, included there inside namespace flash (after step_layer.cuh).

__global__ void k_add_lane(float* __restrict__ part, const float* __restrict__ lane, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) part[i] += lane[i];
}

void Worker::lane_init() {
    const int th = env_int("FLASH_CPU_LANE_T", 24);
    if (!qfl::lane::init(th)) {
        fprintf(stderr, "[cpu-lane] GPU%d: this CPU has no AVX2+FMA: the host lane stays off\n", dev_);
        cpu_lane_ = -1;
        return;
    }
    lane_gsel_h_.assign((size_t)MAXM * TOPK, 0);
    lane_gw_h_.assign((size_t)MAXM * TOPK, 0.f);
    lane_gsh_h_.assign((size_t)MAXM, 0.f);
    lane_xh_h_.assign((size_t)MAXM * H, 0);
    CUDA_CHECK(cudaHostAlloc((void**)&lane_out_h_, (size_t)MAXM * H * 4, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&lane_out_d_, lane_out_h_, 0));
    memset(lane_out_h_, 0, (size_t)MAXM * H * 4);
    cpu_lane_ok_ = true;
    cpu_lane_ = 1;
    fprintf(stderr, "[cpu-lane] GPU%d: host lane on: %d threads\n", dev_, qfl::lane::threads());
}

// Split the layer's routing into the GPU's job list (resident groups; uploaded to jobs_/jw_/njobs_) and the host lane's
// jobs (expert-cache misses: cold group, table entry = host address). Runs on the host: the step must be eager.
void Worker::lane_jobs(Layer& L, int m) {
    lane_jobs_.clear();
    lane_jobs_d_.clear();
    lane_jw_h_.clear();
    CUDA_CHECK(cudaMemcpyAsync(lane_gsel_h_.data(), gsel_, (size_t)m * TOPK * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(lane_gw_h_.data(), gw_, (size_t)m * TOPK * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(lane_gsh_h_.data(), gsh_, (size_t)m * 4, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaMemcpyAsync(lane_xh_h_.data(), xh_, (size_t)m * H * 2, cudaMemcpyDeviceToHost, st_));
    CUDA_CHECK(cudaStreamSynchronize(st_));
    std::unordered_map<int, int> gpu_ix, cpu_ix;
    auto gpu_add = [&](int lg, int t, float w) {
        const auto it = gpu_ix.find(lg);
        int j;
        if (it == gpu_ix.end()) {
            j = (int)lane_jobs_d_.size();
            gpu_ix.emplace(lg, j);
            const char* b;
            if (lg < L.ndev) b = L.groups + (size_t)lg * GRP_BYTES;
            else {
                const int ci = lg - L.ndev;
                if (ec_touch_h_ && ci >= 0 && ci < L.ncold) ec_touch_h_[L.coff + ci] = 1;
                b = (const char*)(ec_tab_h_[L.coff + ci] & ~(uintptr_t)1);
            }
            MoeJob jb;
            jb.gq = (const uint4*)b;
            jb.gs = (const __half*)(b + GG_Q);
            jb.dq = (const uint4*)(b + GG_Q + GG_S);
            jb.ds = (const __half*)(b + GG_Q + GG_S + GD_Q);
            lane_jobs_d_.push_back(jb);
            lane_jw_h_.resize((size_t)(j + 1) * MAXM, 0.f);
        } else {
            j = it->second;
        }
        lane_jw_h_[(size_t)j * MAXM + t] = w;
    };
    auto cpu_add = [&](int ci, int t, float w) {
        const int tile = (t / 4) * 4;
        const int key = (ci << 6) | tile;
        const auto it = cpu_ix.find(key);
        int j;
        if (it == cpu_ix.end()) {
            j = (int)lane_jobs_.size();
            cpu_ix.emplace(key, j);
            qfl::lane::Job job;
            job.rec = L.hgroups_h + (size_t)ci * GRP_BYTES;
            job.tile = tile;
            job.w[0] = job.w[1] = job.w[2] = job.w[3] = 0.f;
            lane_jobs_.push_back(job);
        } else {
            j = it->second;
        }
        lane_jobs_[j].w[t - tile] = w;
    };
    int d_nl = 0, d_dev = 0, d_res = 0, d_mis = 0, d_sh = 0;
    // [cpu-lane] FLASH_CPU_LANE_SHARE (0..100): percent of the cold misses computed on the host, the rest sent to the GPU
    // list (the kernels read the host group over PCIe) — the PCIe/CPU split of the plan. Deterministic per (ci, tile).
    static const int cpu_share = std::clamp(env_int("FLASH_CPU_LANE_SHARE", 100), 0, 100);
    auto on_cpu = [&](int ci, int tile) {
        if (cpu_share >= 100) return true;
        if (cpu_share <= 0) return false;
        unsigned h = (unsigned)ci * 2654435761u ^ (unsigned)tile * 40503u;
        h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
        return (int)(h % 100u) < cpu_share;
    };
    for (int t = 0; t < m; t++) {
        for (int k = 0; k < TOPK; k++) {
            const int e = lane_gsel_h_[t * TOPK + k];
            const float w = lane_gw_h_[t * TOPK + k];
            if (w == 0.f || e < 0 || e >= NE) continue;
            for (int g = 0; g < NGRP; g++) {
                const int lg = L.gmap_h[e * NGRP + g];
                if (lg < 0) { d_nl++; continue; }
                if (lg < L.ndev) { d_dev++; gpu_add(lg, t, w); continue; }
                const int ci = lg - L.ndev;
                if (ci < 0 || ci >= L.ncold) { d_nl++; continue; }
                // Every cold-group reference must reach ec_collect (frequency/LRU/statistics), hits included: the GPU
                // job builder's grp_ptr is not run on this path.
                if (ec_touch_h_) ec_touch_h_[L.coff + ci] = 1;
                if (ec_tab_h_[L.coff + ci] & 1) {  // cache miss: split between the host lane and the GPU's PCIe read
                    d_mis++;
                    const bool hc = on_cpu(ci, (t / 4) * 4);
                    if (!hc) d_sh++;
                    if (hc) cpu_add(ci, t, w); else gpu_add(lg, t, w);
                }
                else { d_res++; gpu_add(lg, t, w); }                              // resident slot
            }
        }
        for (int g = 0; g < NGRP; g++) {  // the shared expert
            const int lg = L.gmap_h[NE * NGRP + g];
            if (lg >= 0) gpu_add(lg, t, lane_gsh_h_[t]);
        }
    }
    static std::atomic<int> dbg_n{0};
    if (env_int("FLASH_LANE_DBG", 0) && dbg_n.fetch_add(1) < 12)
        fprintf(stderr, "[cpu-lane] GPU%d: layer %d m=%d lg: notlocal %d dev %d cold-res %d cold-miss %d (gpu %d); jobs gpu %d host %d (ndev %d ncold %d)\n",
                dev_, (int)(&L - L_.data()), m, d_nl, d_dev, d_res, d_mis, d_sh, (int)lane_jobs_d_.size(), (int)lane_jobs_.size(), L.ndev, L.ncold);
    const int nj = (int)lane_jobs_d_.size();
    CHECK(nj <= maxjob_, "flash lane: %d GPU jobs over %d", nj, maxjob_);
    if (nj > 0) {
        CUDA_CHECK(cudaMemcpyAsync(jobs_, lane_jobs_d_.data(), (size_t)nj * sizeof(MoeJob), cudaMemcpyHostToDevice, st_));
        CUDA_CHECK(cudaMemcpyAsync(jw_, lane_jw_h_.data(), (size_t)nj * MAXM * 4, cudaMemcpyHostToDevice, st_));
    }
    lane_njobs_h_ = nj;
    CUDA_CHECK(cudaMemcpyAsync(njobs_, &lane_njobs_h_, 4, cudaMemcpyHostToDevice, st_));
    memset(lane_out_h_, 0, (size_t)m * H * 4);
}
