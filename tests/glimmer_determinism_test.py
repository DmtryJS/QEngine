#!/usr/bin/env python3
"""Muse Glimmer 1.5 regression: repeated `--nll` runs on the same text must give the same full logits hash (needs the cards free).

  python3 tests/glimmer_determinism_test.py EXE MODEL IDS [--devices 0] [--tokens 256] [--runs 3]
256 hashed rows = four full 64-row steps, 255 NLL targets (256 tokens): several steps for little time."""
import argparse
import os
import pathlib
import re
import subprocess
import sys

LINE = re.compile(r"NLL \S+ over (\d+) tokens, top-1 = next token \d+ of (\d+); logits ([0-9a-f]{16})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exe")
    ap.add_argument("model")
    ap.add_argument("ids")
    ap.add_argument("--devices", default="0")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()

    if a.runs < 2:
        print(f"FAILED --runs {a.runs}: at least 2 runs needed", flush=True)
        sys.exit(1)
    if a.tokens < 2:
        print(f"FAILED --tokens {a.tokens}: --nll needs at least 2 tokens", flush=True)
        sys.exit(1)
    try:
        have = len(pathlib.Path(a.ids).read_text().split())
    except OSError as e:
        print(f"FAILED {a.ids}: {e}", flush=True)
        sys.exit(1)
    if have < a.tokens:
        print(f"FAILED {a.ids}: {have} token ids, --tokens {a.tokens} needs {a.tokens}", flush=True)
        sys.exit(1)

    want, env, hashes, bad = a.tokens - 1, dict(os.environ, GLIMMER_DRAFTER="off", QE_P2P="0"), [], 0
    for run in range(1, a.runs + 1):
        cmd = [a.exe, "--model", a.model, "--ids", a.ids, "--devices", a.devices, "--tokens", str(a.tokens), "--nll"]
        try:
            p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        except OSError as e:
            print(f"FAILED run {run}/{a.runs}: {e}", flush=True)
            bad += 1
            continue
        m = LINE.search(p.stdout) if p.returncode == 0 else None
        ok = p.returncode == 0 and m is not None and int(m.group(1)) == want and int(m.group(2)) == want
        if m is not None:
            hashes.append(m.group(3))
        print(f"{'OK    ' if ok else 'FAILED'} run {run}/{a.runs}: hash {m.group(3) if m else '-'}, {m.group(1) if m else '-'} positions of {want}, exit {p.returncode}", flush=True)
        if not ok:
            bad += 1
            print("        " + (p.stdout + p.stderr).strip().replace("\n", "\n        ")[-2000:], flush=True)

    if len(set(hashes)) > 1:
        print(f"FAILED logits hashes differ: {' '.join(hashes)}", flush=True)
        bad += 1
    if bad or len(hashes) != a.runs:
        sys.exit(1)
    print(f"OK     {a.runs} runs, same full logits hash {hashes[0]} over {want} positions", flush=True)


if __name__ == "__main__":
    main()
