// CPU lane for the Qwen3.8-Flash-Next QEngine engine: routed expert groups whose weights live in pinned host memory
// (expert-cache misses) are computed on the host instead of being copied over PCIe.
//
// A job is one expert group record (GRP_BYTES at its host address) for one 4-row tile of the step, with the routing
// weight of each of the tile's 4 tokens (0: the token does not use this group). Numerics: int8 activations, per
// 128-k group, symmetric, scale = amax / 127, exact weight codes -- the `i8x` kernel of
// bench/flashnext_sm75/cpulane_spike (gate/up 6.5e-3, down 1.67e-2 vs the fp16 GPU kernels; model KL delta in the
// noise, bench README section 6). No CUDA here; the callers keep everything a job points to until add() returns.
#pragma once
#include <cstddef>
#include <cstdint>

namespace qfl {
namespace lane {
constexpr int HID = 2560;              // hidden size: activations in, down-projection rows out
constexpr int GRPD = 128;              // intermediate width of one group
constexpr int NGRPD = 5;               // groups per expert (INTER / 128)
constexpr size_t REC_BYTES = 506880;   // GG_Q + GG_S + GD_Q + GD_S (INT4 g128 + fp16 scales, both matrices)
constexpr int ROWS = 64;               // the engine's MAXM: the largest step row count

struct Job {                           // one expert group for one tile of 4 rows
    const void* rec;                   // the group record at its host address
    int tile;                          // first token of the tile (0, 4, 8, ...)
    float w[4];                        // routing weights of the tile's 4 tokens
};
struct Batch {
    const void* xh;                    // fp16 [m][HID] in the engine's XH layout (the MoE input, xh_)
    int m;                             // rows of the step (1..ROWS)
    float* out;                        // [m][HID] float, zeroed by the caller; the sum of this batch is added to it
    const Job* jobs;
    int njobs;
};

// Create the pool of `threads` workers (0: the calling thread does the work). False: this CPU cannot run the AVX2+FMA
// form (the lane stays off). Deterministic for a fixed thread count: a job always lands on the same worker and the
// per-worker sums are reduced in worker order.
bool init(int threads);
int threads();
void shutdown();

// Compute the batch and add it into out. Blocks until done; the caller may run it while the GPU works on the rest.
void add(const Batch& b);
}  // namespace lane
}  // namespace qfl
