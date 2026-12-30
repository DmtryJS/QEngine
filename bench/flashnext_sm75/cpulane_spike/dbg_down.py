#!/usr/bin/env python3
"""Debug: recompute the down partial in numpy from the group bytes and a given act vector,
compare with the dumps (gpu / cpu)."""
import sys

import numpy as np

from mk_groups import GG_Q, GG_S, GD_Q, GD_S

H, GRP = 2560, 128
kOff = [0, 8, 1, 9]


def perm_k(c, b):
    w, e = b >> 2, b & 3
    t, j = w >> 2, w & 3
    return c * 64 + 16 * j + 2 * t + kOff[e]


def decode_down(rec):
    dq = np.frombuffer(rec[GG_Q + GG_S:GG_Q + GG_S + GD_Q], dtype=np.uint32)
    ds = np.frombuffer(rec[GG_Q + GG_S + GD_Q:], dtype=np.float16).astype(np.float32)
    W = np.zeros((H, GRP), dtype=np.float32)
    for tile in range(H // 16):
        for c in range(GRP // 64):
            words = dq[(tile * 2 + c) * 128:(tile * 2 + c + 1) * 128]
            for gp in range(8):
                for t in range(4):
                    for j in range(4):
                        word = int(words[(4 * gp + t) * 4 + j])
                        k0 = c * 64 + j * 16 + 2 * t
                        for b in range(4):
                            k = k0 + kOff[b]
                            W[tile * 16 + gp, k] = ((word >> (8 * b)) & 0xF) - 8
                            W[tile * 16 + gp + 8, k] = ((word >> (8 * b + 4)) & 0xF) - 8
    return W, ds


ng, m = 40, int(sys.argv[1]) if len(sys.argv) > 1 else 1
recs = open("groups_real.bin", "rb").read()
act_gpu = np.fromfile("actgpu.bin", dtype=np.float32).reshape(ng, m, GRP)   # already un-permuted by spike_gpu
gpu = np.fromfile(sys.argv[2] if len(sys.argv) > 2 else "gpu1.bin", dtype=np.float32).reshape(3, ng, m, 128 + 128 + H)[0]
cpu = np.fromfile(sys.argv[3] if len(sys.argv) > 3 else "cpu1.bin", dtype=np.float32).reshape(3, ng, m, 128 + 128 + H)

print("act check: gpu act vs silu(gpu gate)*gpu up")
a2 = (gpu[:, :, 0:128] / (1 + np.exp(-gpu[:, :, 0:128]))) * gpu[:, :, 128:256]
print("   rel-L2", np.sqrt(((a2 - act_gpu) ** 2).mean()) / np.sqrt((act_gpu ** 2).mean()))

y_gpu = gpu[:, :, 256:]
y_cpu_ref = cpu[0, :, :, 256:]
y_cpu16 = cpu[1, :, :, 256:]
print("gpu y rms", np.sqrt((y_gpu ** 2).mean()), " cpu-fp64 y rms", np.sqrt((y_cpu_ref ** 2).mean()))
for g in range(3):
    rec = recs[g * 506880:(g + 1) * 506880]
    W, ds = decode_down(rec)
    for t in range(m):
        mine = (W @ act_gpu[g, t]) * ds
        rg = np.corrcoef(mine, y_gpu[g, t])[0, 1]
        rc = np.corrcoef(mine, y_cpu_ref[g, t])[0, 1]
        print(f"g{g} t{t}: corr(numpy, gpu) {rg:.5f}  corr(numpy, cpu-fp64) {rc:.5f}"
              f"  rms numpy {np.sqrt((mine**2).mean()):.4g}")
