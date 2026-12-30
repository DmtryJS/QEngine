#!/usr/bin/env python3
"""Prefill baseline sweep (FLASH_PFREP repeated prompts, gen 1 => no decode)."""
import json, os, re, subprocess, sys, time
sys.path.insert(0, "/models/qengine/qfn_test")
from smoke import tokenizer
import qfn_probe as P

tk = tokenizer()
corpus = P.corpus_ids(tk)
REPS = int(os.environ.get("REPS", "3"))
out_rows = []
for c in [int(x) for x in os.environ.get("CTX", "1024,8192").split(",")]:
    text = P.make_long_prompt(tk, corpus, c, 0.5, None)
    ids = tk.encode(text, add_special_tokens=False).ids
    idf = "/models/qengine/qfn_test/prefill_ids.txt"
    open(idf, "w").write(",".join(map(str, ids)))
    env = dict(os.environ, TMPDIR="/models/qengine/tmp", FLASH_PFREP=str(REPS))
    t0 = time.time()
    p = subprocess.run([P.RUN, "--model", P.MODEL, "--ids", "@" + idf, "--gen", "1", "--dev", "0,1", "--k", "0"],
                       env=env, capture_output=True, text=True)
    wall = time.time() - t0
    runs = [float(x[1]) for x in re.findall(r"prefill run \d+: (\d+) tokens in ([\d.]+) ms", p.stdout)]
    rec = {"ctx": c, "tokens": len(ids), "rc": p.returncode, "wall_s": round(wall, 1), "prefill_ms": runs}
    if runs:
        warm = runs[1:] if len(runs) > 1 else runs
        rec["warm_tok_s"] = round(len(ids) / (sum(warm) / len(warm) / 1000.0), 1)
        rec["cold_tok_s"] = round(len(ids) / (runs[0] / 1000.0), 1)
    out_rows.append(rec)
    print(json.dumps(rec), flush=True)
    open("/models/qengine/qfn_test/last_prefill.log", "w").write(p.stdout[-8000:] + "\n--stderr--\n" + p.stderr[-4000:])
json.dump(out_rows, open("/models/qengine/qfn_test/bench_prefill.json", "w"), indent=1)
