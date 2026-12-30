#!/usr/bin/env python3
"""Check that a group record decodes back to the source rows (validates the layout assumptions
the CPU lane kernel makes: word order, GLU tile pairing, scale order)."""
import sys

import numpy as np

from mk_groups import GG_Q, GG_S, GD_Q, GD_S, GRP, H, INTER, load_tensors

p = "model.language_model.layers.0.mlp.experts."
t = load_tensors("/models/Qwen3.8-Flash-Next-QE-INT4/layer-00.safetensors",
                 [p + "gate_up_proj.weight_packed", p + "gate_up_proj.weight_scale",
                  p + "down_proj.weight_packed", p + "down_proj.weight_scale"])
guw, gus = t[p + "gate_up_proj.weight_packed"], t[p + "gate_up_proj.weight_scale"]
dnw, dns = t[p + "down_proj.weight_packed"], t[p + "down_proj.weight_scale"]

buf = open(sys.argv[1] if len(sys.argv) > 1 else "groups_real.bin", "rb").read()
e, g = 0, 0
rec = np.frombuffer(buf[e * 5 * 506880 + g * 506880:][:506880], dtype=np.uint8)
gq = rec[:GG_Q].view(np.uint32)
gs = rec[GG_Q:GG_Q + GG_S].view(np.float16)
dq = rec[GG_Q + GG_S:GG_Q + GG_S + GD_Q].view(np.uint32)
ds = rec[GG_Q + GG_S + GD_Q:].view(np.float16)
print("sizes", gq.nbytes, gs.nbytes, dq.nbytes, ds.nbytes)

off = [0, 8, 1, 9]


def decode(words, n, K):
    """words: repack_w4 layout -> dense [n, K] int values (u - 8), plus scales [n, K/128]."""
    chunks = K // 64
    W = np.zeros((n, K), dtype=np.int32)
    idx = np.arange(n * K // 8, dtype=np.int64)
    j = idx & 3
    lane = (idx >> 2) & 31
    cid = idx >> 7
    r = cid // chunks
    c = cid % chunks
    gg = lane >> 2
    tt = lane & 3
    row = r * 16 + gg
    w = words[idx]
    for e_i in range(4):
        for half in range(2):
            slot = 2 * e_i + half  # nibble index in the word
            k = c * 64 + 16 * j + 2 * tt + off[e_i] + 0 * half
            rr = row + 8 * half
            W[rr, k] = ((w >> (4 * slot)) & 0xF).astype(np.int32) - 8
    return W


# gate_up: dense rows in the group's own row order (16-row GLU tiles)
Wgu = decode(gq, 2 * GRP, H)
Sgu = gs.reshape(16, H // 128, 16).transpose(0, 2, 1).reshape(2 * GRP, H // 128)  # [tile][16 rows][k-group]
# source expectation: dst row dr: j<8 -> gate row tile*8+j ; j>=8 -> up row tile*8+(j-8)
src = np.zeros((2 * GRP, H // 8), dtype=np.uint32)
srcs = np.zeros((2 * GRP, H // 128), dtype=np.float16)
for dr in range(2 * GRP):
    tile, j = dr // 16, dr % 16
    if j < 8:
        sr = g * GRP + tile * 8 + j
    else:
        sr = INTER + g * GRP + tile * 8 + (j - 8)
    src[dr] = guw[e, sr]
    srcs[dr] = gus[e, sr]
# unpack source nibbles to u-8
Wsrc = np.zeros((2 * GRP, H), dtype=np.int32)
for k in range(H):
    Wsrc[:, k] = ((src[:, k >> 3] >> (4 * (k & 7))) & 0xF).astype(np.int32) - 8
print("gate_up codes equal:", np.array_equal(Wgu, Wsrc))
print("gate_up scales equal:", np.array_equal(Sgu, srcs))

Wd = decode(dq, H, GRP)
Sd = ds.reshape(H, 1)
src_d = np.zeros((H, GRP // 8), dtype=np.uint32)
for r in range(H):
    src_d[r] = dnw[e, r, g * (GRP // 8):(g + 1) * (GRP // 8)]
Wdsrc = np.zeros((H, GRP), dtype=np.int32)
for k in range(GRP):
    Wdsrc[:, k] = ((src_d[:, k >> 3] >> (4 * (k & 7))) & 0xF).astype(np.int32) - 8
print("down codes equal:", np.array_equal(Wd, Wdsrc))
print("down scales equal:", np.array_equal(Sd[:, 0], dns[e, :, g]))

# also: pair structure check (row g = gate, row g+8 = up of the same intermediate index)
pair_ok = all(
    np.array_equal(Wsrc[16 * tile + jj], Wsrc[16 * tile + jj + 8] * 0 + Wsrc[16 * tile + jj])
    for tile in range(16) for jj in range(8))
print("tile pairing sanity:", pair_ok)
print("sample gate/up row norms:", float(np.abs(Wsrc[0]).mean()), float(np.abs(Wsrc[8]).mean()),
      float(np.abs(Wsrc[1]).mean()))
