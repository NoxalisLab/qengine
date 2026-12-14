#!/usr/bin/env python3
"""End-to-end checks of a running qengine service (standard library only).

  python3 tests/api_test.py [http://127.0.0.1:8000] [--key KEY]

1. /health and /v1/models
2. chat completion, non-streaming and streaming: same text (greedy decoding is deterministic)
3. exactness: the same prompt with 1, 2 and 3 MTP drafts per step gives the same tokens
   (speculative decoding must never change the output)
4. reasoning separated from content with thinking on (non-streaming and streaming agree), token_ids
   after a stop string, stop strings, max_tokens, an over-long prompt (HTTP 400), a client that disconnects mid-stream
   (the next request must still be served)
5. single-stream decode speed
"""
import json
import socket
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"
KEY = ""
args = sys.argv[1:]
while args:
    a = args.pop(0)
    if a == "--key":
        KEY = args.pop(0)
    else:
        BASE = a.rstrip("/")

failures = 0


def check(name, ok, detail=""):
    global failures
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
    failures += not ok


def req(path, body=None, stream=False, timeout=900):
    h = {"Content-Type": "application/json"}
    if KEY:
        h["Authorization"] = "Bearer " + KEY
    r = urllib.request.Request(BASE + path, data=json.dumps(body).encode() if body is not None else None, headers=h)
    return urllib.request.urlopen(r, timeout=timeout)


def chat(content, **kw):
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 200,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    body.update(kw)
    return json.load(req("/v1/chat/completions", body))


def chat_stream(content, **kw):
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 200, "stream": True,
            "temperature": 0,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    body.update(kw)
    text, finish, usage = "", None, None
    for line in req("/v1/chat/completions", body):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        c = json.loads(line[6:])
        if c.get("usage"):
            usage = c["usage"]
        for ch in c.get("choices", []):
            text += ch["delta"].get("content") or ""
            finish = ch.get("finish_reason") or finish
    return text, finish, usage


h = json.load(req("/health"))
check("health", h.get("status") == "ok", h)
models = json.load(req("/v1/models"))["data"]
MODEL = models[0]["id"]
CTX = models[0].get("max_model_len", 0)
check("models", bool(MODEL), f"{MODEL}, context {CTX}")

q = "Explique en cinq phrases ce qu'est une attaque par injection SQL et comment s'en protéger."
r = chat(q)
t1 = r["choices"][0]["message"]["content"]
check("chat", len(t1) > 50 and r["usage"]["completion_tokens"] > 10, f"{r['usage']['completion_tokens']} tokens")
t2, fin, usage = chat_stream(q)
check("stream equals non-stream", t1 == t2, f"finish {fin}, usage {usage}")

outs = {}
for k in (1, 2, 3):
    rr = chat("Écris une fonction Python qui vérifie la robustesse d'un mot de passe, avec des commentaires.",
              max_tokens=300, qengine={"drafts": k})
    outs[k] = rr["choices"][0]["message"]["content"]
check("exactness across draft counts", outs[1] == outs[2] == outs[3],
      "identical" if outs[1] == outs[2] == outs[3] else "outputs differ")

# sampling: same seed and settings -> same text; another seed -> (almost surely) different text
sp = dict(temperature=0.8, top_p=0.95, top_k=40, max_tokens=120)
a = chat("Invente un nom de domaine pour un laboratoire de cybersécurité et justifie-le.", seed=7, qengine={"drafts": 1}, **sp)
b = chat("Invente un nom de domaine pour un laboratoire de cybersécurité et justifie-le.", seed=7, qengine={"drafts": 1}, **sp)
c = chat("Invente un nom de domaine pour un laboratoire de cybersécurité et justifie-le.", seed=8, qengine={"drafts": 1}, **sp)
ta, tb, tc = (x["choices"][0]["message"]["content"] for x in (a, b, c))
check("sampling reproducible for a seed", ta == tb and len(ta) > 20)
check("sampling varies with the seed", ta != tc)
d = chat("Invente un nom de domaine pour un laboratoire de cybersécurité et justifie-le.", seed=7, qengine={"drafts": 3}, **sp)
check("sampling for a seed does not depend on the draft count", ta == d["choices"][0]["message"]["content"])

r = chat("Compte de 1 à 50 en chiffres, séparés par des virgules.", stop=["17"])
c = r["choices"][0]["message"]["content"]
check("stop string", "17" not in c and r["choices"][0]["finish_reason"] == "stop", repr(c[-30:]))
# thinking on (template default): reasoning and content separated, the same for the non-streaming reply (built
# from the token ids) and the stream (built from the text); token_ids after a stop string stop before it
THINK = {"chat_template_kwargs": {"enable_thinking": True}}
q = "Combien font 17 fois 23 ? Réponds en une phrase."
r = chat(q, max_tokens=1500, **THINK)
m = r["choices"][0]["message"]
text, reasoning = "", ""
body = {"model": MODEL, "messages": [{"role": "user", "content": q}], "max_tokens": 1500, "stream": True,
        "temperature": 0, **THINK}
for line in req("/v1/chat/completions", body):
    line = line.decode().strip()
    if line.startswith("data: ") and line != "data: [DONE]":
        for ch in json.loads(line[6:]).get("choices", []):
            text += ch["delta"].get("content") or ""
            reasoning += ch["delta"].get("reasoning_content") or ""
ok = (r["choices"][0]["finish_reason"] == "stop" and bool(m.get("reasoning_content")) and "</think>" not in (m.get("content") or "")
      and "</think>" not in (m.get("reasoning_content") or "") and bool(m.get("content")))
check("reasoning separated from content (thinking on)", ok, repr((m.get("content") or "")[:60]))
check("reasoning and content: stream equals non-stream", text.strip() == (m.get("content") or "").strip()
      and reasoning.strip() == (m.get("reasoning_content") or "").strip())
q = "Compte de 1 à 30 en chiffres, séparés par des virgules."
full = chat(q, max_tokens=200, return_token_ids=True)["choices"][0]
r = chat(q, max_tokens=200, return_token_ids=True, stop=["12"])
cut = r["choices"][0]
i0, i1 = full.get("token_ids") or [], cut.get("token_ids") or []
check("token_ids end before a stop string", cut["finish_reason"] == "stop" and 0 < len(i1) < len(i0) and i0[:len(i1)] == i1
      and r["usage"]["completion_tokens"] == len(i1) and full["message"]["content"].startswith(cut["message"]["content"]),
      f"{len(i1)} of {len(i0)} ids")
r = chat("Écris un long poème sur la mer.", max_tokens=20)
check("max_tokens", r["usage"]["completion_tokens"] <= 20 and r["choices"][0]["finish_reason"] == "length", r["usage"])

if CTX:
    try:
        req("/v1/completions", {"model": MODEL, "prompt": list(range(1000, 1000 + CTX)), "max_tokens": 10})
        check("over-long prompt rejected", False, "accepted")
    except urllib.error.HTTPError as e:
        check("over-long prompt rejected", e.code == 400, e.code)

# client that disconnects in the middle of a stream
host, port = BASE.split("://")[1].split(":")
s = socket.create_connection((host, int(port)))
body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": "Raconte une très longue histoire."}],
                   "max_tokens": 2000, "stream": True}).encode()
auth = f"Authorization: Bearer {KEY}\r\n" if KEY else ""
s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n{auth}"
          f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
s.recv(4096)
time.sleep(2)
s.close()
t0 = time.time()
r = chat("Dis bonjour.", max_tokens=10)
check("served after a client disconnect", bool(r["choices"][0]["message"]["content"]), f"{time.time() - t0:.1f} s")

t0 = time.time()
r = chat("Décris en détail le fonctionnement du protocole TLS 1.3, étape par étape.", max_tokens=600)
tm = r.get("timing", {})
n = r["usage"]["completion_tokens"]
if tm.get("decode_ms"):
    print(f"     decode {n} tokens: {n / (tm['decode_ms'] / 1000):.1f} tok/s (prefill {tm['prefill_ms']:.0f} ms)")
else:
    print(f"     {n} tokens in {time.time() - t0:.1f} s")

print("all checks passed" if not failures else f"{failures} check(s) failed")
sys.exit(1 if failures else 0)
