#!/usr/bin/env python3
"""Compare the per-group partial sums of two dump files (gate/up/down-partial per group and token).

usage: compare.py <ref.bin> <test.bin> [label]   (files: ngroups x m x 3 impls x (128+128+2560) floats)
The first impl of <ref.bin> is impl 0; the test impl is chosen with --impl (default 0).
"""
import sys

import numpy as np

H = 2560
PER = 128 + 128 + H


def load(p, ng, m, impl):
    a = np.fromfile(p, dtype=np.float32)
    a = a.reshape(3, ng, m, PER)
    return a[impl]


def rel(a, b):
    """relative L2 error and max abs / (rms of ref)"""
    d = a - b
    den = np.sqrt((b * b).mean()) + 1e-30
    return np.sqrt((d * d).mean()) / den, np.abs(d).max() / (np.abs(b).max() + 1e-30)


def main():
    ref_p, test_p = sys.argv[1], sys.argv[2]
    label = sys.argv[3] if len(sys.argv) > 3 else ""
    impl = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    nref = np.fromfile(ref_p, dtype=np.float32).size
    ntest = np.fromfile(test_p, dtype=np.float32).size
    per_file = nref if nref < ntest else ntest
    ng_m = per_file // (3 * PER)
    ref = np.fromfile(ref_p, dtype=np.float32)[:per_file].reshape(3, ng_m, PER)
    test = np.fromfile(test_p, dtype=np.float32)[:per_file].reshape(3, ng_m, PER)
    print(f"{label}: {ng_m} (group,token) records, test impl {impl}")
    names = ["gate", "up", "y(down partial)"]
    for i, nm in enumerate(names):
        sl = slice(0, 128) if i == 0 else (slice(128, 256) if i == 1 else slice(256, PER))
        r = ref[0][:, sl]
        t = test[impl][:, sl]
        rl2, rmax = rel(t, r)
        print(f"  {nm:16s} rel-L2 {rl2:.3e}  max/|ref|max {rmax:.3e}  rms(ref) {np.sqrt((r*r).mean()):.4g}")
    # cosine / correlation of y
    r = ref[0][:, 256:].ravel()
    t = test[impl][:, 256:].ravel()
    print(f"  y correlation {np.corrcoef(r, t)[0,1]:.8f}")


if __name__ == "__main__":
    main()
