#!/usr/bin/env python3
"""4 parallel requests through the server: aggregate decode throughput."""
import json, sys, threading, time, urllib.request
URL = "http://127.0.0.1:8081/v1/chat/completions"
MODEL = "qwen3.8-flash-next-qengine"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
GEN = int(sys.argv[2]) if len(sys.argv) > 2 else 300
PROMPTS = [
 "Write a Python function that parses a CSV file with a header row and returns a list of dicts.",
 "Explain in detail how TCP congestion control works, with examples of Reno and CUBIC.",
 "Напиши связный текст на 250 слов о истории навигации человечества.",
 "Describe how a transformer attention layer works, step by step, with the math.",
]
res = [None] * N
def one(i):
    body = {"model": MODEL, "messages": [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}],
            "max_tokens": GEN, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=1800).read())
        res[i] = (d["usage"]["completion_tokens"], time.time() - t0, None)
    except Exception as e:
        res[i] = (0, time.time() - t0, str(e))
t0 = time.time()
th = [threading.Thread(target=one, args=(i,)) for i in range(N)]
[t.start() for t in th]; [t.join() for t in th]
wall = time.time() - t0
toks = sum(r[0] for r in res)
print("conc=%d  wall=%.1f s  tokens=%d  aggregate=%.1f tok/s" % (N, wall, toks, toks / wall))
for r in res: print("   ", r)
