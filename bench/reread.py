#!/usr/bin/env python3
"""A reference engine re-reads what qengine generated greedily, token by token, and samples.

  reread.py reread --url URL --model NAME --greedy q_greedy.json --out reread.json
  reread.py sample --url URL --model NAME --greedy q_greedy.json --out v_dist.json [--samples 1000]

URL is an OpenAI-compatible server that supports "prompt_logprobs" on /v1/completions with token-id
prompts (vLLM does; qengine's own front does not). q_greedy.json comes from `outputs.py greedy`.
The two engines cannot run at the same time on the pair: capture with qengine, stop it, start the
reference engine, then run this.

reread: for every token qengine generated, is it the reference engine's first choice at that position,
given the same preceding tokens? A different choice is "decisive" when the reference preferred its own
token by more than 0.5 nat; below that it is a near-tie that rounding alone flips. Baseline: the
reference engine generates greedily from the same prompts and re-reads its own output the same way
(an engine whose prompt pass and decode pass round differently disagrees with itself; that figure is
the floor against which qengine's is read).

sample: samples of the reference engine on prompts 0, 10 and 16 with the settings of
`outputs.py dist` (8 tokens, temperature 0.8, top-k 20, top-p 0.95, two seed sets), for dist.py --native.
"""
import argparse
import concurrent.futures as cf
import json
import math
import sys

from common import post
from prompts import DIST_PROMPTS


def reread(url, model, prompt_ids, ids, key=None):
    r = post(url + "/v1/completions", {"model": model, "prompt": prompt_ids + ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 5}, key)
    pl = r["choices"][0]["prompt_logprobs"]
    assert len(pl) == len(prompt_ids) + len(ids), (len(pl), len(prompt_ids), len(ids))
    rows = []
    for j, tok in enumerate(ids):
        pos = pl[len(prompt_ids) + j]
        top = min(pos.items(), key=lambda kv: kv[1]["rank"])
        act = pos[str(tok)]
        rows.append({"tok": tok, "first": int(top[0]), "gap": top[1]["logprob"] - act["logprob"], "lp": act["logprob"], "rank": act["rank"]})
    return rows


def native_greedy(url, model, prompt_ids, n, key=None):
    r = post(url + "/v1/completions", {"model": model, "prompt": prompt_ids, "max_tokens": n, "temperature": 0, "logprobs": 1,
                                       "return_tokens_as_token_ids": True, "skip_special_tokens": False, "repetition_penalty": 1.0}, key)
    return [int(t.split(":")[1]) for t in r["choices"][0]["logprobs"]["tokens"]]


def stats(rows):
    miss = [r for r in rows if r["first"] != r["tok"]]
    return {"n": len(rows), "not_first": len(miss), "decisive": sum(1 for r in miss if r["gap"] > 0.5),
            "worst_gap": max([r["gap"] for r in miss], default=0.0), "nll": -sum(r["lp"] for r in rows)}


def do_reread(url, model, src, key=None):
    zero = {"n": 0, "not_first": 0, "decisive": 0, "worst_gap": 0.0, "nll": 0.0}
    res, tq, tn = [], dict(zero), dict(zero)
    same = 0
    print(f"{'#':>2s} {'qengine tok':>11s} {'not first':>9s} {'decisive':>8s} {'worst':>6s} | {'native tok':>10s} {'not first':>9s} {'decisive':>8s} {'worst':>6s} | first divergence")
    for i, g in enumerate(src):
        q = stats(reread(url, model, g["prompt_ids"], g["ids"], key))
        nat = native_greedy(url, model, g["prompt_ids"], len(g["ids"]), key)
        nst = stats(reread(url, model, g["prompt_ids"], nat, key))
        div = next((k for k in range(min(len(nat), len(g["ids"]))) if nat[k] != g["ids"][k]), None)
        if div is None and len(nat) == len(g["ids"]):
            same += 1
        for tot, s in ((tq, q), (tn, nst)):
            for k in ("n", "not_first", "decisive", "nll"):
                tot[k] += s[k]
            tot["worst_gap"] = max(tot["worst_gap"], s["worst_gap"])
        res.append({"prompt": i, "qengine": q, "native": nst, "first_divergence": div, "native_ids": nat})
        print(f"{i:2d} {q['n']:11d} {q['not_first']:9d} {q['decisive']:8d} {q['worst_gap']:6.3f} | {nst['n']:10d} {nst['not_first']:9d} {nst['decisive']:8d} {nst['worst_gap']:6.3f} | {div}", flush=True)
    for label, t in (("qengine", tq), ("native", tn)):
        t["ppl"] = math.exp(t["nll"] / max(t["n"], 1))
        print(f"{label}: {t['n']} tokens, not the reference's first choice: {t['not_first']} ({100 * t['not_first'] / max(t['n'], 1):.3f} %), decisive: {t['decisive']}, "
              f"worst gap {t['worst_gap']:.3f} nat, perplexity under the reference engine {t['ppl']:.4f}")
    print(f"identical greedy outputs (whole length): {same}/{len(src)}")
    return {"qengine": tq, "native": tn, "identical": same, "rows": res}


def do_sample(url, model, src, n, out_path, workers=16, key=None):
    def sample(pids, seed):
        r = post(url + "/v1/completions", {"model": model, "prompt": pids, "max_tokens": 8, "temperature": 0.8, "top_k": 20, "top_p": 0.95, "seed": seed,
                                           "logprobs": 1, "return_tokens_as_token_ids": True, "skip_special_tokens": False, "repetition_penalty": 1.0}, key)
        return [int(t.split(":")[1]) for t in r["choices"][0]["logprobs"]["tokens"]]
    dist = {}
    for pi in DIST_PROMPTS:
        for tag, off in (("va", 0), ("vb", 1000000)):
            with cf.ThreadPoolExecutor(workers) as ex:
                dist["%d/%s" % (pi, tag)] = list(ex.map(lambda s: sample(src[pi]["prompt_ids"], s + off), range(n)))
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(dist, f)
            print("sampled prompt", pi, "set", tag, flush=True)
    return dist


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("reread", "sample"))
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--greedy", required=True, help="q_greedy.json from outputs.py greedy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16, help="concurrent sampling requests")
    ap.add_argument("--key")
    a = ap.parse_args()
    src = json.load(open(a.greedy, encoding="utf-8"))
    url = a.url.rstrip("/")
    if a.mode == "reread":
        res = do_reread(url, a.model, src, a.key)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f)
    else:
        do_sample(url, a.model, src, a.samples, a.out, a.workers, a.key)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
