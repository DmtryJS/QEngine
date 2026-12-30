#!/usr/bin/env python3
"""Determinism check: same prompt twice, FLASH_DETERMINISTIC=1 FLASH_LOOKUP=0, compare generated ids."""
import json, os, sys
sys.path.insert(0, "/models/qengine/qfn_test")
from smoke import tokenizer, encode, run

tk = tokenizer()
texts = [("code", "Write a Python function that checks whether a number is prime. Answer with the code only.\n\ndef is_prime(n):"),
         ("en", "Explain in three sentences why the sky is blue.")]
gen = int(os.environ.get("GEN", "128"))
k = int(os.environ.get("K", "0"))
env = {"FLASH_DETERMINISTIC": "1", "FLASH_LOOKUP": "0"}
res = {}
failed = False
for name, text in texts:
    ids = encode(tk, text)
    a, rc1 = run(ids, gen, env, tag="_det_a", k=k)
    b, rc2 = run(ids, gen, env, tag="_det_b", k=k)
    # Both runs must succeed and produce output: None==None / []==[] must not count as determinism.
    same = rc1 == 0 and rc2 == 0 and bool(a) and bool(b) and a == b
    failed |= not same
    first_diff = next((i for i, (x, y) in enumerate(zip(a or [], b or [])) if x != y), None)
    if first_diff is None and (a or []) != (b or []):
        first_diff = min(len(a or []), len(b or []))
    print(f"{name}: k={k} gen={gen} rc={rc1}/{rc2} identical={same} first_diff={first_diff} len={len(a or [])}/{len(b or [])}", flush=True)
    res[name] = {"identical": same, "first_diff": first_diff, "a": a, "b": b}
json.dump(res, open("/models/qengine/qfn_test/determinism.json", "w"))
sys.exit(1 if failed else 0)
