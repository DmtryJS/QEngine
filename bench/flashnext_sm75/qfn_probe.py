#!/usr/bin/env python3
"""Flash-Next sm_75 port probe: NIAH (long context) and speed baseline, purely through the flash_run CLI.

  python3 qfn_probe.py niah  --ctx 32768,131072,262144 [--depth 0.5] [--gen 24] [--k 0]
  python3 qfn_probe.py speed --ctx 1024,8192,32768,131072,262144 [--gen 32] [--k 3]

Greedy generation; prints the decoded answer / timings and appends a JSON line per run to probe_results.jsonl.
"""
import argparse, glob, json, os, re, subprocess, sys, time

MODEL = "/models/Qwen3.8-Flash-Next-QE-INT4"
RUN = "/models/qengine/build_qfn_sm75/flash_run"
OUT = "/models/qengine/qfn_test"
CORPUS_CACHE = os.path.join(OUT, "corpus_ids.json")
CORPUS_SRC = "/models/qengine/QEngine-qfn"

sys.path.insert(0, OUT)
from smoke import tokenizer, render  # noqa: E402


def corpus_ids(tk):
    if os.path.exists(CORPUS_CACHE):
        return json.load(open(CORPUS_CACHE))
    files = []
    for pat in ["README.md", "AGENTS.md", "docs/*.md", "docs/models/*.md", "docs/**/*.md", "src/models/qfn/*.cuh"]:
        files += sorted(glob.glob(os.path.join(CORPUS_SRC, pat)))
    texts, seen = [], set()
    for f in files:
        if f in seen:
            continue
        seen.add(f)
        try:
            t = open(f, errors="replace").read()
        except OSError:
            continue
        if len(t) > 200:
            texts.append(t)
    big = "\n\n<<<SECTION>>>\n\n".join(texts)
    ids = tk.encode(big, add_special_tokens=False).ids
    os.makedirs(OUT, exist_ok=True)
    json.dump(ids, open(CORPUS_CACHE, "w"))
    print(f"corpus: {len(texts)} files, {len(ids)} tokens", flush=True)
    return ids


def make_long_prompt(tk, corpus, n, depth, code=None):
    reps = n // len(corpus) + 2
    corp = corpus * reps
    start = (n * 131 + int(depth * 1000)) % max(1, len(corp) - n - 10)
    seg = corp[start:start + n]
    pre = tk.decode(seg[:int(n * depth)], skip_special_tokens=True)
    post = tk.decode(seg[int(n * depth):], skip_special_tokens=True)
    doc = pre + (f" Important note: the secret access code for the vault is {code}." if code else "") + post
    text = ("Below is a long reference document. Read it carefully.\n\n" + doc + "\n\n[END OF DOCUMENT]\n\n"
            + ("Question: What is the secret access code for the vault? Reply with the code only."
               if code else "Question: in one sentence, what is this document about? Reply with one sentence only."))
    return render([{"role": "user", "content": text}])


def run(ids, gen, k, extra_env=None):
    os.makedirs(OUT, exist_ok=True)
    idf = os.path.join(OUT, "probe_ids.txt")
    open(idf, "w").write(",".join(map(str, ids)))
    env = dict(os.environ, TMPDIR="/models/qengine/tmp")
    if extra_env:
        env.update(extra_env)
    t0 = time.time()
    p = subprocess.run([RUN, "--model", MODEL, "--ids", "@" + idf, "--gen", str(gen), "--dev", "0,1", "--k", str(k)],
                       env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if p.returncode != 0:
        sys.stderr.write(p.stdout[-4000:] + "\n" + p.stderr[-4000:] + "\n")
        return None, dt
    m = re.search(r"^generated:(.*)$", p.stdout, re.M)
    toks = [int(x) for x in m.group(1).split()] if m else []
    info = {"wall_s": round(dt, 1), "tokens": toks}
    pm = re.search(r"prompt (\d+) tokens in ([\d.]+) s", p.stdout)
    if pm:
        info["prompt_tokens"] = int(pm.group(1))
        info["prefill_s"] = float(pm.group(2))
        info["prefill_tok_s"] = round(int(pm.group(1)) / float(pm.group(2)), 1)
    dm = re.search(r"decode step \(host-timed, CUDA graph per step\): median ([\d.]+) ms", p.stdout)
    if dm:
        info["decode_step_ms"] = float(dm.group(1))
        info["decode_tok_s"] = round(1000.0 / float(dm.group(1)), 1)
    mm = re.search(r"MTP k=(\d+): (\d+) steps, ([\d.]+) tokens/step \(accepted drafts ([\d.]+)\), ([\d.]+) tok/s", p.stdout)
    if mm:
        info["mtp"] = {"k": int(mm.group(1)), "steps": int(mm.group(2)), "tok_per_step": float(mm.group(3)),
                       "accepted": float(mm.group(4)), "tok_s": float(mm.group(5))}
    open(os.path.join(OUT, "last_probe.log"), "w").write(p.stdout[-20000:] + "\n---stderr---\n" + p.stderr[-8000:])
    return info, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["niah", "speed"])
    ap.add_argument("--ctx", default="32768")
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--gen", type=int, default=24)
    ap.add_argument("--k", type=int, default=0)
    a = ap.parse_args()
    tk = tokenizer()
    corpus = corpus_ids(tk)
    res_file = os.path.join(OUT, "probe_results.jsonl")
    for c in [int(x) for x in a.ctx.split(",")]:
        code = "QFN-" + str(c // 1000) + "-" + str(int(a.depth * 100)) if a.cmd == "niah" else None
        text = make_long_prompt(tk, corpus, c, a.depth, code)
        ids = tk.encode(text, add_special_tokens=False).ids
        info, wall = run(ids, a.gen, a.k)
        rec = {"cmd": a.cmd, "ctx": c, "ctx_tokens": len(ids), "depth": a.depth, "k": a.k, "code": code}
        if info is None:
            rec["error"] = True
        else:
            rec.update({k: v for k, v in info.items() if k != "tokens"})
            if code:
                ans = tk.decode(info["tokens"], skip_special_tokens=False)
                rec["answer"] = ans[:400]
                rec["ok"] = code in ans
            print(json.dumps(rec, ensure_ascii=False), flush=True)
        with open(res_file, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
