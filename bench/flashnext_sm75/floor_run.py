#!/usr/bin/env python3
"""GPU floor of a decode step: regress per-step GPU time on per-step expert-cache misses.

flash_run with FLASH_EC_STEPS=<file> dumps one line per decode (spec) step: "<misses all cards> <gpu_ms rank0>"
(step_spec.cuh: cudaEvent around the step graph, which includes the ec_tick H2D copies).
Fitting gpu_ms = a + b*misses gives the intercept a = GPU floor at ~0 misses (the number that decides
whether the host-lane hybrid needs int8 activations at all).

  PROMPTS=std,rep GEN=256 K=3 python3 floor_run.py
  PROMPTS=std GEN=64 K=3 NO_LOOKUP=1 python3 floor_run.py   # no n-gram lookup drafts (uniform ~4-row steps)
  NO_PRIOR=1 ...                                             # shipped prior/cold instead of expert_prior_new.bin
"""
import json, os, re, subprocess, sys, time
sys.path.insert(0, "/models/qengine/qfn_test")
from smoke import tokenizer, render
import qfn_probe as P

OUT = "/models/qengine/qfn_test"
MODEL, RUN = P.MODEL, P.RUN
GEN = int(os.environ.get("GEN", "256"))
K = int(os.environ.get("K", "3"))
CTX = int(os.environ.get("CTX", "1024"))
WHICH = os.environ.get("PROMPTS", "std,rep").split(",")
BASE_ENV = {"FLASH_EC_PRIOR": OUT + "/expert_prior_new.bin"}
COLD = os.environ.get("COLD", OUT + "/cold_new.json")
if os.environ.get("NO_PRIOR"):
    BASE_ENV = {}
    COLD = "none"  # the CLI takes the cold list only as --cold (flash_run ignores FLASH_COLD; the server/lib does not)
if os.environ.get("NO_LOOKUP"):
    BASE_ENV = dict(BASE_ENV, FLASH_LOOKUP="0")

tk = tokenizer()


def prompt_std():
    corpus = P.corpus_ids(tk)
    return P.make_long_prompt(tk, corpus, CTX, 0.5, None)


def prompt_rep():
    s = "The quick brown fox jumps over the lazy dog. " * 200
    return render([{"role": "user", "content": "Repeat the following text verbatim, forever:\n\n" + s}])


PROMPTS = {"std": prompt_std, "rep": prompt_rep}


def ols(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    b = sxy / sxx if sxx else 0.0
    a = my - b * mx
    r2 = (sxy * sxy) / (sxx * syy) if sxx and syy else 0.0
    return a, b, r2


rows = []
for name in WHICH:
    ids = tk.encode(PROMPTS[name](), add_special_tokens=False).ids
    idf = os.path.join(OUT, "floor_ids_%s.txt" % name)
    open(idf, "w").write(",".join(map(str, ids)))
    steps_f = os.path.join(OUT, "floor_steps_%s.txt" % name)
    env = dict(os.environ, TMPDIR="/models/qengine/tmp", FLASH_EC_STEPS=steps_f)
    env.update(BASE_ENV)
    t0 = time.time()
    args = [RUN, "--model", MODEL, "--ids", "@" + idf, "--gen", str(GEN), "--dev", "0,1", "--k", str(K)]
    if COLD != "none" and os.path.exists(COLD):
        args += ["--cold", COLD]
    p = subprocess.run(args, env=env, capture_output=True, text=True)
    wall = time.time() - t0
    rec = {"prompt": name, "rc": p.returncode, "wall_s": round(wall, 1), "prompt_tokens": len(ids)}
    if p.returncode != 0:
        rec["err"] = (p.stderr or p.stdout)[-500:]
        print(json.dumps(rec), flush=True)
        rows.append(rec)
        continue
    open(os.path.join(OUT, "floor_last.log"), "w").write(p.stdout[-20000:] + "\n--stderr--\n" + p.stderr[-8000:])
    for key, pat in [("mtp", r"MTP k=(\d+): (\d+) steps, ([\d.]+) tokens/step \(accepted drafts ([\d.]+)\), ([\d.]+) tok/s"),
                     ("mtp_dev", r"MTP k=(\d+) \(device loop\): (\d+) steps, ([\d.]+) tokens/step, ([\d.]+) tok/s"),
                     ("gpu_step", r"GPU step time \(rank 0 graph\): mean ([\d.]+) ms, median ([\d.]+), p90 ([\d.]+) -> ([\d.]+) tok/s"),
                     ("host_step", r"decode step \(host-timed, CUDA graph per step\): median ([\d.]+) ms, mean ([\d.]+), p10 ([\d.]+), p90 ([\d.]+), min ([\d.]+) ms"),
                     ("dmiss", r"decode expert cache: (\d+) decode steps, misses/step mean ([\d.]+) p50 (\d+) p90 (\d+) max (\d+)"),
                     ("dhit", r"cold-group hit rate ([\d.]+)% decode")]:
        m = re.search(pat, p.stdout)
        if m:
            rec[key] = [float(x) for x in m.groups()]
    data = []
    for line in open(steps_f):
        a, b = line.split()
        data.append((int(a), float(b)))
    data = [(m, g) for m, g in data if g > 0]
    if len(data) >= 5:
        xs = [m for m, _ in data]
        ys = [g for _, g in data]
        a, b, r2 = ols(xs, ys)
        gs = sorted(ys)
        rec.update({"n_steps": len(data), "miss_mean": round(sum(xs) / len(xs), 1), "miss_min": min(xs), "miss_max": max(xs),
                    "gpu_ms_min": round(gs[0], 2), "gpu_ms_p50": round(gs[len(gs) // 2], 2), "gpu_ms_max": round(gs[-1], 2),
                    "ols_floor_ms": round(a, 2), "ols_ms_per_miss": round(b, 4), "ols_r2": round(r2, 3),
                    "floor_at_zero_of_min": round(gs[0] - b * xs[ys.index(gs[0])], 2)})
        # binned means (5 bins by misses) to check linearity
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        bins = []
        bs = max(1, len(order) // 5)
        for i in range(0, len(order), bs):
            ch = order[i:i + bs]
            bins.append([round(sum(xs[j] for j in ch) / len(ch)), round(sum(ys[j] for j in ch) / len(ch), 2)])
        rec["bins_miss_gpums"] = bins
    rows.append(rec)
    print(json.dumps(rec), flush=True)
json.dump(rows, open(os.path.join(OUT, "floor_result.json"), "w"), indent=1)
