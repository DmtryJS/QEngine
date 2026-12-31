"""Check TP2 staging traces, with and without FLASH_PFS_RECLAIM.

On sm_75 TP2 without P2P use FLASH_PF_STAGE_MB=64, FLASH_PF_STAGE_XMB=1024
and FLASH_PFS_TRACE_BATCH=1. Feed both profiles fresh prompts of each size
in REQUIRED (count tokens after templating). Pass each server log separately.
"""
import argparse
import re
from pathlib import Path

REQUIRED = {2047, 2048, 2049, 2090, 2560, 2561}
TRACE = re.compile(r"\[pfs-batch\] gpu=(\d+) n=(\d+) base=(\d+) staged=(\d+) "
                   r"taken=(\d+) full=(\d+) cap=(\d+)")


def check(path, enabled):
    seen = set()
    caps = {}
    for match in TRACE.finditer(path.read_text()):
        gpu, n, base, staged, taken, full, cap = map(int, match.groups())
        if n not in REQUIRED:
            continue
        expect = n > 2560 or (enabled and n >= 2048)
        if (base, staged, taken, full) != (2560, int(n >= 2048), int(expect), int(expect)):
            raise ValueError(f"{path}: unexpected transition: {match.group()}")
        if cap <= 0 or caps.setdefault((gpu, full), cap) != cap:
            raise ValueError(f"{path}: inconsistent capacity: {match.group()}")
        seen.add((gpu, n))
    missing = {(gpu, n) for gpu in (0, 1) for n in REQUIRED} - seen
    if missing:
        raise ValueError(f"{path}: missing GPU/rows {sorted(missing)}")
    if any(caps[g, 0] >= caps[g, 1] for g in (0, 1)):
        raise ValueError(f"{path}: expected a larger ring when reclaimed")
    return caps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("reclaimed", type=Path)
    args = parser.parse_args()
    base = check(args.baseline, False)
    if base != check(args.reclaimed, True):
        raise SystemExit("Ring capacities changed between runs")
    print("TP2 prefill boundaries passed", base)
