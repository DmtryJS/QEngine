#!/usr/bin/env python3
"""Extract real Qwen3.8-Flash-Next expert groups from the QEngine checkpoint into the
engine's in-memory group layout (GG_Q | GG_S | GD_Q | GD_S, 506,880 B per group).

The packing replicates, byte for byte, the loader path of src/models/qfn/load_weights.cuh:
  glu_interleave_rows (gate/up 16-row tiles) -> repack_w4 (mma fragment word order)
  + repack_scales (16-row tile x k-group scales), see src/common/kernels/gemv_w4h.cuh.

usage: mk_groups.py [layer_file] [out.bin] [first_expert] [n_experts]
"""
import json
import struct
import sys

import numpy as np

H, GRP, INTER = 2560, 128, 640
NGRP = INTER // GRP
NE = 512

GG_Q = 2 * GRP * H // 2        # 327680
GG_S = 2 * GRP * (H // 128) * 2  # 10240
GD_Q = H * GRP // 2            # 163840
GD_S = H * (GRP // 128) * 2    # 5120
assert GG_Q + GG_S + GD_Q + GD_S == 506880


def load_tensors(path, names):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for nm in names:
            e = hdr[nm]
            a, b = e["data_offsets"]
            f.seek(base + a)
            buf = f.read(b - a)
            dt = {"I32": np.int32, "F16": np.float16, "BF16": np.uint16}[e["dtype"]]
            out[nm] = np.frombuffer(buf, dtype=dt).reshape(e["shape"])
    return out


def repack_w4(src_words, n, K):
    """src_words: uint32 [n, K/8] (u = q + 8, LSB first) -> repack_w4_kernel word order."""
    chunks = K >> 6
    total = n * K // 8
    idx = np.arange(total, dtype=np.int64)
    j = idx & 3
    lane = (idx >> 2) & 31
    chunk_id = idx >> 7
    r = chunk_id // chunks
    c = chunk_id % chunks
    g = lane >> 2
    t = lane & 3
    k0 = c * 64 + j * 16 + 2 * t
    row = r * 16 + g

    def nib(rw, k):
        return (src_words[rw, k >> 3] >> (4 * (k & 7))) & 0xF

    a0 = nib(row, k0)
    a1 = nib(row, k0 + 1)
    a2 = nib(row + 8, k0)
    a3 = nib(row + 8, k0 + 1)
    a4 = nib(row, k0 + 8)
    a5 = nib(row, k0 + 9)
    a6 = nib(row + 8, k0 + 8)
    a7 = nib(row + 8, k0 + 9)
    dst = (a0 | (a2 << 4) | (a4 << 8) | (a6 << 12) | (a1 << 16) | (a3 << 20) | (a5 << 24) | (a7 << 28))
    return dst.astype(np.uint32)


def repack_scales(src_s, n, K):
    """src_s: [n, K/128] -> [tile][k-group][16 rows] order (repack_scales_kernel)."""
    groups = K >> 7
    idx = np.arange(n * groups)
    i = idx & 15
    rg = idx >> 4
    r = rg // groups
    gi = rg % groups
    return src_s[r * 16 + i, gi]


def glu_rows(rows_gate, rows_up):
    """256 GLU-interleaved rows out of the 128 gate + 128 up rows of one group (glu_rows_kernel)."""
    out = np.empty((256,) + rows_gate.shape[1:], dtype=rows_gate.dtype)
    for dr in range(256):
        tile, j = dr // 16, dr % 16
        if j < 8:
            out[dr] = rows_gate[tile * 8 + j]
        else:
            out[dr] = rows_up[tile * 8 + (j - 8)]
    return out


def group_bytes(gu_gate_words, gu_up_words, gu_gate_scale, gu_up_scale, dn_words, dn_scale):
    """One expert group (g) out of the checkpoint slices of that group."""
    guw = glu_rows(gu_gate_words, gu_up_words)                     # [256, H/8]
    gus = glu_rows(gu_gate_scale, gu_up_scale)                     # [256, H/128]
    q = repack_w4(guw.astype(np.uint32), 2 * GRP, H)
    s = repack_scales(gus, 2 * GRP, H)
    dq = repack_w4(dn_words.astype(np.uint32), H, GRP)
    ds = repack_scales(dn_scale, H, GRP)
    return q.tobytes() + s.tobytes() + dq.tobytes() + ds.tobytes()


def main():
    layer = sys.argv[1] if len(sys.argv) > 1 else "/models/Qwen3.8-Flash-Next-QE-INT4/layer-00.safetensors"
    out = sys.argv[2] if len(sys.argv) > 2 else "groups_real.bin"
    e0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    ne = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    p = "model.language_model.layers.0.mlp.experts."
    t = load_tensors(layer, [p + "gate_up_proj.weight_packed", p + "gate_up_proj.weight_scale",
                             p + "down_proj.weight_packed", p + "down_proj.weight_scale"])
    guw = t[p + "gate_up_proj.weight_packed"]      # [512, 1280, 320] int32 (gate rows then up rows)
    gus = t[p + "gate_up_proj.weight_scale"]       # [512, 1280, 20] fp16
    dnw = t[p + "down_proj.weight_packed"]         # [512, 2560, 80]
    dns = t[p + "down_proj.weight_scale"]          # [512, 2560, 5] fp16
    with open(out, "wb") as f:
        for e in range(e0, e0 + ne):
            for g in range(NGRP):
                rec = group_bytes(guw[e, g * GRP:(g + 1) * GRP], guw[e, INTER + g * GRP:INTER + (g + 1) * GRP],
                                  gus[e, g * GRP:(g + 1) * GRP], gus[e, INTER + g * GRP:INTER + (g + 1) * GRP],
                                  dnw[e, :, g * (GRP // 8):(g + 1) * (GRP // 8)], dns[e, :, g:g + 1])
                assert len(rec) == 506880, len(rec)
                f.write(rec)
    print(f"wrote {ne * NGRP} groups ({ne * NGRP * 506880 / 1e6:.1f} MB) of experts {e0}..{e0 + ne - 1} -> {out}")


if __name__ == "__main__":
    main()
