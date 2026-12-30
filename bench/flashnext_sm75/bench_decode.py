#!/usr/bin/env python3
"""Decode benchmark sweep for the sm_75 Flash-Next port (flash_run CLI, greedy, MTP k)."""
import json, os, re, subprocess, sys, time
sys.path.insert(0, "/models/qengine/qfn_test")
from smoke import tokenizer, render
import qfn_probe as P

MODEL = P.MODEL
RUN = P.RUN
tk = tokenizer()
corpus = P.corpus_ids(tk)
CTX = int(os.environ.get("CTX", "1024"))
GEN = int(os.environ.get("GEN", "64"))
K = int(os.environ.get("K", "3"))
bt = os.environ.get("BENCH_TEXT")
text = render([{"role": "user", "content": bt}]) if bt else P.make_long_prompt(tk, corpus, CTX, 0.5, None)
ids = tk.encode(text, add_special_tokens=False).ids
idf = "/models/qengine/qfn_test/bench_ids.txt"
open(idf, "w").write(",".join(map(str, ids)))

CONFIGS = json.loads(os.environ.get("CONFIGS", "[{}]"))
rows = []
for cfg in CONFIGS:
    extra_args = list(cfg.get("args", []))
    kk = cfg.get("k", K)
    env_over = dict(cfg.get("env", {}))
    # flash_run CLI reads the cold list only as --cold (FLASH_COLD is the server/library env name)
    if env_over.get("FLASH_COLD") and "--cold" not in extra_args:
        extra_args += ["--cold", env_over["FLASH_COLD"]]
    env = dict(os.environ, TMPDIR="/models/qengine/tmp")
    env.update(env_over)
    t0 = time.time()
    p = subprocess.run([RUN, "--model", MODEL, "--ids", "@" + idf, "--gen", str(GEN), "--dev", "0,1", "--k", str(kk)] + extra_args,
                       env=env, capture_output=True, text=True)
    wall = time.time() - t0
    out = p.stdout
    rec = {"cfg": cfg, "args": extra_args, "rc": p.returncode, "wall_s": round(wall, 1)}
    if p.returncode != 0:
        rec["err"] = (p.stderr or out)[-400:]
    for name, pat in [
        ("prefill", r"prompt (\d+) tokens in ([\d.]+) s"),
        ("gpu_step", r"GPU step time \(rank 0 graph\): mean ([\d.]+) ms, median ([\d.]+), p90 ([\d.]+) -> ([\d.]+) tok/s"),
        ("mtp", r"MTP k=(\d+) \([^)]*\): (\d+) steps, ([\d.]+) tokens/step, ([\d.]+) tok/s"),
        ("mtp2", r"MTP k=(\d+): (\d+) steps, ([\d.]+) tokens/step \(accepted drafts ([\d.]+)\), ([\d.]+) tok/s"),
        ("host_step", r"decode step \(host-timed, CUDA graph per step\): median ([\d.]+) ms"),
        ("dmiss", r"decode expert cache: (\d+) decode steps, misses/step mean ([\d.]+)"),
        ("dhit", r"cold-group hit rate ([\d.]+)% decode"),
        ("dhit_dec", r"decode expert cache:.*?misses/step mean ([\d.]+).*?cold-group hit rate ([\d.]+)% decode"),
        ("resident", r"resident (\d+)/(\d+) cold groups"),
        ("slots", r"live slots (\d+)/(\d+)"),
        ("vram", r"GPU0: allocated ([\d.]+) GB \(\+([\d.]+) GB cold experts in host memory\), free ([\d.]+) GiB"),
    ]:
        m = re.search(pat, out)
        if m:
            rec[name] = [float(x) for x in m.groups()]
    rows.append(rec)
    print(json.dumps(rec), flush=True)
    open("/models/qengine/qfn_test/last_bench.log", "w").write(out[-20000:] + "\n--stderr--\n" + p.stderr[-8000:])
json.dump(rows, open("/models/qengine/qfn_test/bench_decode_%d.json" % int(time.time()), "w"), indent=1)
