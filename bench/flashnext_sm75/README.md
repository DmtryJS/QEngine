# Qwen3.8-Flash-Next on Turing sm_75 (2× CMP 50 HX 20 GB) — port validation, baseline, tuning

**Current profile** · [R16 + EC64/128 results](R16.md) · [Build and launch](../../docs/models/qwen3.8-flash-next.md#turing-sm75).
The sections below document the initial port and earlier experiments.

Rig: 2× NVIDIA CMP 50 HX 20 GiB (sm_75, 56 SM, 64 KB shared opt-in, PCIe Gen3 x16, no P2P → host-staged),
Xeon E5-2678 v3 (12C/24T, AVX2), 125 GiB RAM, CUDA 13.0, g++-13.
Model: `bpx03/Qwen3.8-Flash-Next-QEngine` (INT4 experts ~4.25 bpw, DeltaNet INT8, `ngram_q6` 39 GB).
Build: `-DCMAKE_CUDA_ARCHITECTURES=75`, targets `flash_run qflash cuda_compat_unit` — **the sm_75 layer merged for
Qwen4 covered the non-Q35 Flash-Next engine with no code change**.

Scripts here run against the server paths of this bench (`/models/qengine/build_qfn_sm75/flash_run`,
`/models/qengine/qfn_test`, `/models/qengine/qfn_kl/ref`) — adjust `MODEL`/`RUN`/`OUT` in `smoke.py` and
`qfn_probe.py` for another host.

## 1. Numerical gate: next-token KL against the BF16 reference set

Reference: `jyohukuchan/qwen38-flash-next-bf16-logits` (rev `5294aa9a`), 4 cases (1.8 GB): `en_prose_129`,
`rust_code_257`, `python_code_513`, `sql_code_1025`. Upstream on this checkpoint (21 cases, 3×3090):
**KL 0.114, top-1 89.6 %**, WikiText-2 0.125; the set's own candidate-path noise floor ≈ 0.015.

| run | positions | macro KL | top-1 |
|---|---:|---:|---:|
| decode path (`tools/flash_kl_ref.py`), 2 cases | 386 | 0.0870 | 0.8990 |
| decode path, 4 cases | 1924 | **0.1248** | **0.8898** |
| prefill path (`kl_prefill.py --last 96`, context prefilled) | 384 | **0.0598** | **0.9141** |

Per case (decode / prefill-last-96 / decode-last-96):
en_prose 0.0850·0.876 / 0.0961·0.865 / 0.1002 · rust_code 0.0891·0.911 / 0.0299·0.958 / 0.0246 ·
python_code 0.1476·0.893 / 0.0379·0.948 / 0.0416 · sql_code 0.1777·0.885 / 0.0754·0.885 / 0.0853.
Prefill vs decode on the same 96 positions: −0.0041 / +0.0053 / −0.0036 / −0.0099 → the prefill path
(`k_qsa_attn_tc2<2>` + prefill GEMMs) is numerically equivalent to the decode path.
The KL cases are ≤ 1025 tokens, so the QSA indexer (block selection from ~2051 tokens) is covered by NIAH, not by KL.

## 2. Smoke, determinism, vision, long context

- `flash_run` greedy: EN (Rayleigh), RU (frost fog), code (`is_prime`) — all correct (`results/smoke.log`).
- Determinism `FLASH_DETERMINISTIC=1 FLASH_LOOKUP=0`, two runs: k=0 code/en identical (128 tok);
  k=3 (MTP) code 132/132, en 128/128 identical (`results/determinism*.log`).
- NIAH (CLI, k=0, depth 0.5, 24 generated): 32 837 → `QFN-32-50`; 131 141 → `QFN-131-50.40` (code found);
  250 070 → `QFN-250-50` — indexer + top-512 block selection work to 250K (`results/niah_*.log`).
- Server (`/home/llm/qfn_run.sh 8081`, `QE_LIB=build_qfn_sm75/libqflash.so`): `/health` →
  `{"status":"ok","vision":"ok"}`; model `qwen3.8-flash-next-qengine`, ctx 262144; API: text ok, **vision
  "Red"** (64×64 PNG), multi-turn prefix reuse cached_tokens 85 → 159, thinking on ok (17×23 → 391).

## 3. Speed baseline (2 cards, 40 GiB VRAM, host-backed experts)

Prefill (warm, `FLASH_PFREP`, gen 1):

| tokens | s | tok/s |
|---|---:|---:|
| 1 073 | 1.80 | 579 |
| 8 240 | 4.60 | 1 790 |
| 32 817 | 18.6 | 1 762 |
| 131 120 | 74.6 | 1 755 |
| 250 049 | 214.4 | 1 166 |

Decode, CLI, 1K prompt, 64 generated (greedy): k=0 ≈ 24 tok/s (40 ms/step); **MTP k=3: 32.9 → 30.6 tok/s**
(2.91 tokens/step, 83–85 ms); k=4/5/6/8 = 31.5/31.3/29.6/30.6 (accept stays at 2.91 tokens/step).
Server (1 seat): 300 tokens — EN/code 70/53 tok/s, RU 17 tok/s; MTP acceptance 64.2 %, mean acceptance length 4.09.

## 4. Tuning sweeps (decode, 1K prompt, k=3)

| config | tok/s | misses/step | note |
|---|---:|---:|---|
| baseline | 32.9 / 30.6 | 2 025 | resident 15 700/81 826, hit 39.1 % |
| `--ctx 32768` | 30.5 | 1 964 | cache slots come from the KV pool tail: fewer slots |
| `--ctx 32768`, `FLASH_KV_BITS=4` | 33.8 | 1 968 | noise |
| `--ctx 32768`, KV4, `FLASH_MAX_SEQS=1` | 30.9 | 1 968 | noise |
| `FLASH_KV=ram`, `--ctx 32768` | 29.9 | 1 972 | noise |
| `FLASH_MAX_SEQS=1` | 31.6 | 2 016 | noise |
| `FLASH_EC_MARGIN_MB=64`, `FLASH_GRAPH_MB=64` | 32.4 | 1 954 | noise |
| `FLASH_EC_PF_MIN_ROWS=4` | 32.3 | 2 025 | next-layer prefetch: no effect (single-sequence steps) |
| `FLASH_EC_PF_MIN_ROWS=4`, `FLASH_EC_PF_N=16` | 26.9 | — | worse |
| `FLASH_EC_PF_MIN_ROWS=4`, `FLASH_EC_PF_N=32` | 27.8 | — | worse |
| **new `expert_prior.bin` + `cold_experts.json`** | **39.4 / 39.4** | **1 612** | **+20–28 %** (hit 35.3 % of a smaller cold set) |
| same, Russian prompt | **18.7 vs 11.4 baseline** | 1 335 vs 2 372 | **+64 %** (hit 48.8 % vs 39.1 %) |
| server 1 stream, new prior | 43.7 vs 32.8 | — | +33 % |
| server 4 streams (aggregate) | 42.8 vs 33.6 (new prior vs base) | — | batching does not add throughput (bandwidth-bound) |

Expert prior/cold list rebuilt from our own traffic (`FLASH_STATS` over 26 RU/EN/code prompts, 4 906 decode tokens):

```bash
python3 make_stats_prompts.py                       # writes prompts.ids (fixed 26-prompt set)
FLASH_STATS=stats.bin flash_run --model <dir> --ids @first.ids --ids-file prompts.ids --gen 200 --dev 0,1 --k 0
python3 tools/flash_expert_prior.py stats.bin expert_prior_new.bin
python3 tools/flash_cold_experts.py  stats.bin 0.0390625 > cold_new.json
FLASH_EC_PRIOR=expert_prior_new.bin flash_run ... --cold cold_new.json    # CLI: --cold, NOT FLASH_COLD
```
5 601 tokens, 894 of 24 576 (layer, expert) never routed; top-200 overlap with the shipped prior 145/200.
Both inputs are kept in `results/` (`stats.bin` 100 KB from `make_stats_prompts.py`, `expert_prior_new.bin` 96 KB,
`cold_new.json`), so the +20–64 % numbers can be rebuilt and re-measured without the server.

## 5. Why decode is where it is

62.57 GiB of layer weights vs 40 GiB VRAM: 24 301 of 61 440 routed groups per card on the device (≈40 %),
the rest host-backed; ~2 000 group misses per step ≈ 1.0 GB over Gen3 (measured host→card 10.9 GB/s) ≈ 85 ms/step.
Prefill is at parity with the old Strata profile (1.1–1.8K tok/s); decode (25–33 tok/s, +20–60 % with the new
prior) is PCIe-bound. Upstream 2-card (all in VRAM) is 222 tok/s.

CPU ceiling for a hypothetical host-compute lane (measured on this box, 32 GiB pool, 2.46 MB random blocks):
55.5 GB/s streaming, 55.1 GB/s with INT4×INT8 dot (`maddubs`); 47.4 / 55.0 / 55.0 / 54.2 GB/s at 6 / 12 / 16 / 24
threads → a hybrid lane would need ~19 ms/step of CPU time for the current 1.03 GB/step of misses.

## 6. GPU floor of a decode step and the int8-activation KL gate (30.12, session 3)

`floor_run.py` drives `flash_run` with `FLASH_EC_STEPS=<file>` (main.cpp: one line per decode step,
`<misses all cards> <gpu_ms rank 0>`, the event around the spec graph includes the ec_tick H2D copies) and
fits `gpu_ms = a + b*misses` → the intercept `a` is the GPU floor at ~0 misses.

| run (`prior_new`, k=3) | steps | misses/step | b, ms/miss | a (floor), ms | r² |
|---|---:|---:|---:|---:|---:|
| std 1K, GEN=64, `FLASH_LOOKUP=0` | 23 | 763–3 066 | 0.0360 | **12.55** | 0.999 |
| std 1K, GEN=256 (lookup on, 5.4 tok/step) | 47 | 761–8 098 | 0.0371 | 9.42 | 0.997 |
| repeating prompt, GEN=256 | 25 | 2 813–8 812 | 0.0401 | −2.0 | 0.993 |

`b = 0.036 ms` per (both-card) miss = 0.072 ms/card = 7.0 GB/s per card, 14.1 GB/s aggregate. Residuals
≤0.6 ms per bin. A repeating prompt does **not** warm the cache (a miss is counted per request, not per
distinct group), so the floor comes from the fit, not from a zero-miss run. `FLASH_LOOKUP` steps raise the
rows per step and with them the misses (5.4 tok/step → 111 ms median vs 62 ms).
**Floor 12.5 ms ≤ 15–20 ms → the i8x host lane is worth it; i16 would add 10–15 ms per step for nothing.**

int8-activation KL gate: `FLASH_MOE_X8=1` (diagnostic, default off; `k_qdq_x8_xh` / `k_qdq_x8_acth` in
`src/models/qfn/kernels/moe.cuh`, hook in `Worker::moe()`) quantises the decode-MoE inputs `xh_` (gate/up)
and `acth_` (down) to the spike's i8x grid (per 128-group, symmetric, s = amax/127); router and shared
expert untouched — an upper bound, since only the host-backed share (~60 % of groups) would be int8.

| positions | off (KL / top-1) | `FLASH_MOE_X8=1` | Δ |
|---|---:|---:|---:|
| 384 (`kl_prefill.py --last 96`) | 0.05984 / 0.9141 | 0.06116 / 0.9193 | +0.0013 / +0.5 pp |
| 897 (`--last 256`) | 0.07996 / 0.9208 | 0.07897 / 0.9208 | −0.0010 / 0 |

Sign flips per case → noise (the off run reproduces the published 0.0598 / 0.9141 bit for bit).
**Decision: i8x** (24.0 ms / 42.7 GB/s; ≈19 ms for 1 612 misses) for the host lane;
`step ≈ max(12.5 + share*58, (1-share)*19) + syncs`, `share = L/(L+R) ≈ 0.08–0.12` → 25–35 ms → 83–116 tok/s.

### Reproduce

```bash
# 1) GPU floor (per-step misses / gpu_ms from FLASH_EC_STEPS; fit a + b*misses)
PROMPTS=std GEN=64 K=3 NO_LOOKUP=1 python3 floor_run.py      # a = 12.55 ms, b = 0.0360, r² 0.999
PROMPTS=std GEN=256 K=3            python3 floor_run.py      # lookup steps: a = 9.42, b = 0.0371
# 2) int8-activation KL gate: the same binary, flag off/on, --last 96 and --last 256
FLASH_MOE_X8=1 python3 kl_prefill.py --model <dir> --ref <bf16-logits-rev-5294aa9a> --work w_x8 \
    --flash-run <build>/flash_run --cases en_prose_129,rust_code_257,python_code_513,sql_code_1025 --last 96
```

The 30.12 numbers (§4 prior table, §6) were measured before this was noticed: the CLI had ignored `FLASH_COLD`,
so they ran with the new prior and the **shipped** `cold_experts.json` (bench_prior.log has prior+cold and
bench_prior2.log prior-only — both 1 612 misses / 35.3 %, identical). `floor_run.py` now passes `--cold`.

`floor_run.py` uses the same prior/cold (`results/expert_prior_new.bin`, `results/cold_new.json`) — the
prior via `FLASH_EC_PRIOR`, the cold list via `--cold` (the CLI ignores `FLASH_COLD`; the server/lib reads it) — and writes `floor_result.json` + `floor_steps_<prompt>.txt` next to them.
Raw data of this section is in `results/`: `floor_{std,rep}_{gen64_nolookup,gen256_lookup}.json`,
`floor_steps_{std,rep}_gen64_nolookup.txt`, `kl_x8_{off,on}_last{96,256}.json`.
`FLASH_MOE_X8` itself is a diagnostics flag in the engine (`src/models/qfn/kernels/moe.cuh`
`k_qdq_x8_xh` / `k_qdq_x8_acth`, hook in `Worker::moe()`): default off, the router and the shared expert
are untouched, so the delta isolates the int8 activation error only.
