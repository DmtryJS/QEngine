#!/usr/bin/env python3
"""KL of the sm_75 Flash-Next port with the CONTEXT GOING THROUGH THE PREFILL PATH.

Same reference set as tools/flash_kl_ref.py (jyohukuchan/qwen38-flash-next-bf16-logits), but instead of scoring
every position through decode-only forwards (FLASH_TF_ROW0=1, N=n: no prefill), the first n-N tokens are prefilled
in batches and only the last N positions are scored with decode forwards (FLASH_TF_ROW0=1 with "N:ids" lines) --
the harness behind the published "KL, context by batched prefill (last 512 positions)" column.

  python3 qfn_kl_prefill.py --model <dir> --ref <dataset> --work <scratch> --flash-run <flash_run> \
      --cases en_prose_129 --last 96
"""
import argparse, hashlib, json, os, subprocess, sys
import numpy as np

V = 248320
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--flash-run", required=True)
ap.add_argument("--devices", default="0,1")
ap.add_argument("--cases", default="", help="comma-separated case ids")
ap.add_argument("--last", type=int, default=512, help="positions scored per case (the rest is prefilled)")
ap.add_argument("--keep", action="store_true")
ap.add_argument("--cold", default=os.environ.get("FLASH_COLD", ""),
                help="cold_experts.json for the CLI (flash_run ignores FLASH_COLD)")
a = ap.parse_args()

os.makedirs(a.work, exist_ok=True)
man_ref = {x["path"]: x["sha256"] for x in json.load(open(os.path.join(a.ref, "manifest.json")))["files"]}
need = ["compare.py", "vocab.json", "corpus/all-cases.json", "reference/manifest.json"]
ref_cases = json.load(open(os.path.join(a.ref, "reference", "manifest.json")))["cases"]
pick = [x for x in a.cases.split(",") if x]
assert pick, "--cases is required (a slice, not the full set)"
unknown = sorted(set(pick) - {c["id"] for c in ref_cases})
assert not unknown, f"--cases: not in the set: {', '.join(unknown)}"
sel = [c for c in ref_cases if c["id"] in pick]
need += ["reference/" + c["logits_file"] for c in sel]
for rel in need:
    h = hashlib.sha256()
    with open(os.path.join(a.ref, rel), "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    assert man_ref.get(rel) == h.hexdigest(), f"{rel}: sha256 does not match the dataset manifest"

all_cases = {c["id"]: c for c in json.load(open(os.path.join(a.ref, "corpus", "all-cases.json")))["cases"]}
cases, scored = [], {}
for c in sel:
    src = all_cases[c["id"]]
    ids = src["token_ids"]
    n = len(ids)
    N = min(a.last, n)
    scored[c["id"]] = N
    cases.append({"id": c["id"], "token_ids": ids, "positions": list(range(n - N, n))})
    print(f"{c['id']}: {n} tokens, prefill {n - N}, score {N}", flush=True)

corpus = os.path.join(a.work, "cases.json")
json.dump({"cases": cases}, open(corpus, "w"))

# reference slice: the last N rows of each case's logits file + a manifest that matches
refdir = os.path.join(a.work, "reference")
os.makedirs(refdir, exist_ok=True)
rm = json.load(open(os.path.join(a.ref, "reference", "manifest.json")))
rm["cases"] = []
for c in sel:
    N = scored[c["id"]]
    shape = c["shape"]
    src = np.memmap(os.path.join(a.ref, "reference", c["logits_file"]), dtype="<f4", mode="r", shape=tuple(shape))
    sl = np.asarray(src[shape[0] - N:shape[0]])
    assert sl.shape == (N, shape[1])
    name = c["id"] + ".f32"
    sl.tofile(os.path.join(refdir, name))
    rm["cases"].append({"id": c["id"], "logits_file": name, "shape": [N, shape[1]],
                        "nonfinite_count": int((~np.isfinite(sl)).sum()),
                        "positions": list(range(shape[0] - N, shape[0])),
                        "input_token_ids_sha256": c["input_token_ids_sha256"]})
    del src
json.dump(rm, open(os.path.join(refdir, "manifest.json"), "w"))

tot = sum(scored.values())
tf = os.path.join(a.work, "tf.txt")
with open(tf, "w") as f:
    for c in cases:
        f.write(f"{scored[c['id']]}:" + ",".join(map(str, c["token_ids"])) + "\n")
out = os.path.join(a.work, "engine.f32")
env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.devices, FLASH_TF=tf, FLASH_TF_OUT=out, FLASH_TF_ROW0="1")
cmd = [a.flash_run, "--model", a.model, "--ids", "1,2", "--gen", "1", "--k", "3", "--dev", a.devices]
if a.cold:
    cmd += ["--cold", a.cold]
r = subprocess.run(cmd, env=env)
assert r.returncode == 0, r.returncode

x = np.memmap(out, dtype="<f4", mode="r")
assert x.size == tot * V, (x.size, tot * V)
x = x.reshape(tot, V)
cand = os.path.join(a.work, "candidate")
os.makedirs(cand, exist_ok=True)
man = {"model": os.path.basename(os.path.normpath(a.model)), "engine": "QEngine flash_run (teacher-forced, prefilled)",
       "dtype": "log-softmax fp32 (full vocabulary)", "cases": []}
off = 0
for c in cases:
    n = scored[c["id"]]
    nf = 0
    with open(os.path.join(cand, c["id"] + ".f32"), "wb") as f:
        for b in range(0, n, 256):
            rr = np.asarray(x[off + b:off + min(n, b + 256)])
            nf += int((~np.isfinite(rr)).sum())
            f.write(rr.tobytes())
    off += n
    h = hashlib.sha256(json.dumps(c["token_ids"], separators=(",", ":")).encode()).hexdigest()
    man["cases"].append({"id": c["id"], "logits_file": c["id"] + ".f32", "shape": [n, V], "nonfinite_count": nf,
                         "positions": c["positions"], "input_token_ids_sha256": "sha256:" + h})
json.dump(man, open(os.path.join(cand, "manifest.json"), "w"))
del x

res = os.path.join(a.work, "compare.json")
subprocess.run([sys.executable, os.path.join(a.ref, "compare.py"), "--reference", refdir,
                "--candidate", cand, "--inputs", corpus, "--vocab", os.path.join(a.ref, "vocab.json"),
                "--output", res], check=True, stdout=subprocess.DEVNULL)
r = json.load(open(res))
summary = {"macro_case_mean_kl": r["primary_macro_case_mean_kld"], "top1_agreement": r["primary_top1_agreement"],
           "positions": r["primary_excluding_repeat_control"]["count"], "cases": pick, "last": a.last}
json.dump(summary, open(os.path.join(a.work, "summary.json"), "w"), indent=1)
print(json.dumps(summary))
for c in r["cases"]:
    print("  %-18s n=%-5d kld=%.4f top1=%.4f" % (c["id"], len(c["positions"]), c["kld"]["mean"], c["top1_agreement"]))
if not a.keep:
    os.remove(out)
    for c in cases:
        os.remove(os.path.join(cand, c["id"] + ".f32"))
        os.remove(os.path.join(refdir, c["id"] + ".f32"))
