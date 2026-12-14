#!/usr/bin/env python3
"""Outputs of a running qengine service on the 24 prompts of prompts.py, with their exact token ids.

  outputs.py greedy --url URL --model NAME --out q_greedy.json
        24 greedy generations (temperature 0, 400 tokens)
  outputs.py seeded --url URL --model NAME --out q_seeded.json
        24 sampled generations (temperature 0.6, top-k 20, top-p 0.95, seed 4242 + prompt index, 300 tokens)
  outputs.py dist --url URL --model NAME --out q_dist.json [--samples 1000]
        samples for the sampling-distribution test (dist.py): prompts 0, 10 and 16, 8 tokens each,
        temperature 0.8, top-k 20, top-p 0.95; four sets per prompt: 1 draft per step and 4 drafts per
        step, each with seeds 0..N-1 and 1000000..1000000+N-1; four requests at a time
  outputs.py diff A.json B.json
        compare two greedy or seeded captures token by token (exit 1 when they differ)

What the captures are for:
  - "the output does not depend on the build / the settings / the number of drafts": capture with
    each, then `diff`. Greedy captures are meant to be identical whatever the draft head and the
    number of drafts (measured on 13 December 2026 between builds 56d2b9a, 72b9fb3 and 09d3f9b and
    between two draft heads). Seeded captures at commit 09d3f9b are identical only with the same
    draft head, the same draft settings (QE_DRAFTS, QE_PREFIX_GATE, QE_GATE_*) and the same load:
    the drafts decide which random draw each token consumes, so another draft schedule gives
    another, equally valid, sample (tests/seeded_test.py measures exactly this).
  - q_greedy.json is also the input of reread.py (a reference engine re-reads the tokens).

Needs "return_token_ids" in the server (a non-streaming chat reply then carries "prompt_token_ids"
and "token_ids") (present in this release). vLLM is captured by reread.py.
"""
import argparse
import concurrent.futures as cf
import json
import sys
import time

from common import ids_digest, post
from prompts import DIST_PROMPTS, PROMPTS


def gen(url, model, prompt, n, temp, seed=0, drafts=None, top_k=None, top_p=None, key=None):
    b = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": temp,
         "seed": seed, "return_token_ids": True, "chat_template_kwargs": {"enable_thinking": False}}
    if drafts:
        b["qengine"] = {"drafts": drafts}
    if top_k is not None:
        b["top_k"] = top_k
    if top_p is not None:
        b["top_p"] = top_p
    t = time.time()
    r = post(url.rstrip("/") + "/v1/chat/completions", b, key)
    c = r["choices"][0]
    if "token_ids" not in c:
        raise RuntimeError("the server did not return token ids (it does not implement \"return_token_ids\")")
    return {"prompt_ids": c["prompt_token_ids"], "ids": c["token_ids"], "text": c["message"]["content"], "dt": time.time() - t}


def greedy(url, model, key=None):
    return [gen(url, model, p, 400, 0, key=key) for p in PROMPTS]


def seeded(url, model, key=None):
    return [gen(url, model, p, 300, 0.6, 4242 + i, None, 20, 0.95, key) for i, p in enumerate(PROMPTS)]


def dist(url, model, n, out_path, key=None, log=print):
    out = {}
    for pi in DIST_PROMPTS:
        for tag, drafts, off in (("d1", 1, 0), ("d4", 4, 0), ("d1b", 1, 1000000), ("d4b", 4, 1000000)):
            t = time.time()
            with cf.ThreadPoolExecutor(4) as ex:
                rows = list(ex.map(lambda s: gen(url, model, PROMPTS[pi], 8, 0.8, s + off, drafts, 20, 0.95, key)["ids"], range(n)))
            out["%d/%s" % (pi, tag)] = rows
            log(f"prompt {pi} set {tag}: {n} samples in {time.time() - t:.0f} s")
            with open(out_path, "w", encoding="utf-8") as f:   # saved after every set: the run is long
                json.dump(out, f)
    return out


def summary(rows):
    return {"generations": len(rows), "tokens": sum(len(r["ids"]) for r in rows), "ids_sha256": ids_digest([r["ids"] for r in rows])}


def diff(a, b, log=print):
    """Number of prompts whose ids differ between two captures."""
    if len(a) != len(b):
        log(f"different number of generations: {len(a)} and {len(b)}")
        return max(len(a), len(b))
    bad = 0
    for i, (x, y) in enumerate(zip(a, b)):
        if x["prompt_ids"] != y["prompt_ids"]:
            log(f"prompt {i}: the prompt tokens differ (another tokenizer or chat template)")
            bad += 1
        elif x["ids"] != y["ids"]:
            k = next((j for j in range(min(len(x["ids"]), len(y["ids"]))) if x["ids"][j] != y["ids"][j]), min(len(x["ids"]), len(y["ids"])))
            log(f"prompt {i}: first difference at generated token {k} of {len(x['ids'])} / {len(y['ids'])}")
            bad += 1
    log(f"{len(a) - bad} of {len(a)} outputs identical, {sum(len(r['ids']) for r in a)} tokens compared")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for m in ("greedy", "seeded", "dist"):
        p = sub.add_parser(m)
        p.add_argument("--url", required=True)
        p.add_argument("--model", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--key")
        if m == "dist":
            p.add_argument("--samples", type=int, default=1000, help="samples per set (published run: 1000)")
    p = sub.add_parser("diff")
    p.add_argument("a")
    p.add_argument("b")
    a = ap.parse_args()
    if a.mode == "diff":
        return 1 if diff(json.load(open(a.a, encoding="utf-8")), json.load(open(a.b, encoding="utf-8"))) else 0
    if a.mode == "dist":
        dist(a.url, a.model, a.samples, a.out, a.key)
        print("wrote", a.out)
        return 0
    res = greedy(a.url, a.model, a.key) if a.mode == "greedy" else seeded(a.url, a.model, a.key)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f)
    print(a.mode, json.dumps(summary(res)), "wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
