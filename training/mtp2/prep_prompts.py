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
random.seed(1)
P = []
for r in rows("HuggingFaceH4/ultrachat_200k", "train_gen", 3000, offset0=random.randrange(0, 200000)):
    P.append({"src": "ultrachat", "messages": [{"role": "user", "content": r["prompt"]}]})
import gzip, os
F = "oasst2_prompts.jsonl.gz"
if not os.path.exists(F):
    urllib.request.urlretrieve("https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/main/2023-11-05_oasst2_prompts.messages.jsonl.gz", F)
by = {}
for l in gzip.open(F, "rt"):
    m = json.loads(l)
    if m.get("role") == "prompter" and m.get("parent_id") is None and len(m.get("text", "")) > 20:
        by.setdefault(m.get("lang"), []).append(m["text"])
for lang, n in (("fr", 1500), ("en", 1000), ("de", 150), ("es", 300)):
    xs = by.get(lang, []); random.shuffle(xs)
    for t in xs[:n]:
        P.append({"src": f"oasst2-{lang}", "messages": [{"role": "user", "content": t}]})
for r in rows("ise-uiuc/Magicoder-OSS-Instruct-75K", "train", 2500, offset0=random.randrange(0, 70000)):
    P.append({"src": "magicoder", "messages": [{"role": "user", "content": r["problem"]}]})
random.shuffle(P)
with open("prompts.jsonl", "w") as f:
    for p in P: f.write(json.dumps(p, ensure_ascii=False) + "\n")
from collections import Counter
print(len(P), Counter(p["src"] for p in P))
