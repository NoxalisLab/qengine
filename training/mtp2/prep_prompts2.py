#!/usr/bin/env python3
"""Collect public prompts for draft-head training data: prompts.jsonl (one {"src","messages"} per line)."""
import json, random, time, urllib.parse, urllib.request
API = "https://datasets-server.huggingface.co"
def get(path, **q):
    url = f"{API}/{path}?" + urllib.parse.urlencode(q)
    for i in range(6):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "qengine-data"}), timeout=60))
        except Exception as e:
            time.sleep(3 + 5 * i); err = e
    raise err
def rows(ds, split, n, where=None, offset0=0):
    out = []; off = offset0
    while len(out) < n:
        q = dict(dataset=ds, config="default", split=split, offset=off, length=100)
        r = get("filter", where=where, **q) if where else get("rows", **q)
        rr = [x["row"] for x in r["rows"]]
        if not rr: break
        out += rr; off += 100
    return out[:n]
random.seed(2)
P = []
old = set(json.dumps(json.loads(l)["messages"], ensure_ascii=False) for l in open("prompts.jsonl"))
for off in (random.randrange(0, 60000), random.randrange(70000, 130000), random.randrange(140000, 195000)):
    for r in rows("HuggingFaceH4/ultrachat_200k", "train_gen", 2500, offset0=off):
        P.append({"src": "ultrachat", "messages": [{"role": "user", "content": r["prompt"]}]})
import gzip, os
F = "oasst2_prompts.jsonl.gz"
by = {}
for l in gzip.open(F, "rt"):
    m = json.loads(l)
    if m.get("role") == "prompter" and m.get("parent_id") is None and len(m.get("text", "")) > 20:
        by.setdefault(m.get("lang"), []).append(m["text"])
for lang, n in (("en", 4000), ("es", 1500), ("de", 800), ("ru", 400), ("it", 300), ("fr", 3000)):
    for t in by.get(lang, [])[:n]:
        P.append({"src": f"oasst2-{lang}", "messages": [{"role": "user", "content": t}]})
for r in rows("ise-uiuc/Magicoder-OSS-Instruct-75K", "train", 1500, offset0=random.randrange(0, 70000)):
    P.append({"src": "magicoder", "messages": [{"role": "user", "content": r["problem"]}]})
seen = set(old); Q = []
for p in P:
    k = json.dumps(p["messages"], ensure_ascii=False)
    if k in seen: continue
    seen.add(k); Q.append(p)
random.shuffle(Q)
with open("prompts2.jsonl", "w") as f:
    for p in Q: f.write(json.dumps(p, ensure_ascii=False) + "\n")
from collections import Counter
print(len(Q), Counter(p["src"] for p in Q))
