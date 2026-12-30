#!/usr/bin/env python3
"""API smoke for the Qwen3.8-Flash-Next sm_75 server: text, vision, and a long-context probe."""
import base64, json, struct, sys, time, urllib.request, zlib

URL = "http://127.0.0.1:8081/v1/chat/completions"
MODEL = "qwen3.8-flash-next-qengine"


def png(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def ask(messages, max_tokens=64, extra=None):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    if extra:
        body.update(extra)
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read())
    dt = time.time() - t0
    ch = d["choices"][0]
    return {"content": ch["message"].get("content"), "reasoning": (ch["message"].get("reasoning_content") or "")[:200],
            "finish": ch.get("finish_reason"), "usage": d.get("usage"), "wall_s": round(dt, 2)}


print("== text")
r = ask([{"role": "user", "content": "In one sentence: why is the sky blue?"}])
print(json.dumps(r, ensure_ascii=False))
print("== vision")
b64 = base64.b64encode(png(64, 64, (255, 0, 0))).decode()
r = ask([{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
    {"type": "text", "text": "What colour is this image? Reply with one word."}]}], max_tokens=32)
print(json.dumps(r, ensure_ascii=False))
print("== chat stats")
try:
    with urllib.request.urlopen("http://127.0.0.1:9393/api/stats", timeout=10) as h:
        print(h.read()[:600].decode())
except Exception as e:
    print("stats err", e)
