#!/usr/bin/env python3
"""Smoke test for the sm_75 Qwen3.8-Flash-Next port: chat-templated prompts -> flash_run greedy -> text."""
import json, os, re, subprocess, sys

MODEL = "/models/Qwen3.8-Flash-Next-QE-INT4"
RUN = "/models/qengine/build_qfn_sm75/flash_run"
OUT = "/models/qengine/qfn_test"

PROMPTS = [
    ("en", "Explain in three sentences why the sky is blue."),
    ("ru", "Кратко: почему зимой на рельсах возникает морозный туман и чем он опасен?"),
    ("code", "Write a Python function that checks whether a number is prime."
             " Answer with the code only.\n\ndef is_prime(n):"),
]

from tokenizers import Tokenizer
import jinja2


def tokenizer():
    return Tokenizer.from_file(os.path.join(MODEL, "tokenizer.json"))


def _raise(msg):
    raise ValueError(msg)


def render(messages, enable_thinking=False):
    """Render the model's chat_template.jinja the way transformers does (defaults for every optional variable)."""
    tmpl = open(os.path.join(MODEL, "chat_template.jinja"), encoding="utf-8").read()
    env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False)
    env.globals["raise_exception"] = _raise
    return env.from_string(tmpl).render(
        messages=messages, add_generation_prompt=True, add_vision_id=False, enable_thinking=enable_thinking,
        preserve_thinking=False, reasoning_instructions=None, resolved_reasoning_effort=None,
        tools=None, tool_call=None, ns=None, loop=None, message=None, content=None, do_vision_count=False,
        is_system_content=False)


def encode(tk, text, enable_thinking=False):
    s = render([{"role": "user", "content": text}], enable_thinking=enable_thinking)
    return tk.encode(s, add_special_tokens=False).ids

def run(ids, gen, extra_env=None, tag="", k=0):
    os.makedirs(OUT, exist_ok=True)
    idf = os.path.join(OUT, "ids%s.txt" % tag)
    open(idf, "w").write(",".join(map(str, ids)))
    env = dict(os.environ, TMPDIR="/models/qengine/tmp")
    if extra_env:
        env.update(extra_env)
    p = subprocess.run([RUN, "--model", MODEL, "--ids", "@" + idf, "--gen", str(gen),
                        "--dev", "0,1", "--k", str(k)], env=env, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stdout[-3000:] + "\n" + p.stderr[-3000:] + "\n")
        return None, p.returncode
    m = re.search(r"^generated:(.*)$", p.stdout, re.M)
    toks = [int(x) for x in m.group(1).split()] if m else []
    return toks, 0

def main():
    tk = tokenizer()
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    gen = int(os.environ.get("GEN", "96"))
    res = {}
    for name, text in PROMPTS:
        if only and only != name:
            continue
        ids = encode(tk, text)
        toks, rc = run(ids, gen, tag="_" + name)
        print("== %s: prompt %d tokens, rc=%d" % (name, len(ids), rc))
        if toks:
            print(tk.decode(toks, skip_special_tokens=False))
        res[name] = toks
    json.dump(res, open(os.path.join(OUT, "smoke_out.json"), "w"))

if __name__ == "__main__":
    main()
