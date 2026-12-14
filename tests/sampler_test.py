#!/usr/bin/env python3
"""The sampler in isolation: frequencies of sampled tokens against the probabilities computed from
the engine's own logits.

Three steps (the engine cannot serve and dump at the same time):

  1. service running:
       sampler_test.py sample --url URL --model NAME --out S.json [--seeds 10000] [--depth 32]
                              [--drafts 4] [--prompts 0,10,16] [--mode chat|prefix] [--workers 1]
     For each prompt: the greedy continuation of --depth tokens (the "path"), then --seeds sampled
     requests (temperature 0.8, top-k 20, top-p 0.95, seeds 0..N-1, --drafts drafts per step, one
     request at a time by default). Writes S.json and S.tok (prompt + path, one line per prompt).
  2. service stopped:
       bench/offline_tp2.sh dump S.tok D          -> D.top: the top-20 logits at every position
  3. anywhere:
       sampler_test.py analyse S.json D [--out report.json] [--min-count 200]

What is compared. At depth j the samples that followed the path for their first j tokens were all
drawn from the same distribution: the model's next-token distribution after prompt + path[:j], cut
to top-k and top-p. The analysis rebuilds that distribution from the dumped logits with the engine's
rule (logits divided by the temperature, the k largest, lowest ids first on a tie; then the smallest
prefix whose weight reaches top_p of the kept weight) and compares it with the observed frequencies:
total variation distance, chi-square goodness of fit, tokens observed although their probability
is zero ("impossible"), tokens expected at least 10 times and never observed ("missing").

--mode chat (default): one block per prompt, each sample is --depth tokens long; the number of
samples still on the path shrinks with the depth, and depths with fewer than --min-count are not
tested. --mode prefix: the path is fed back as prompt in steps of 4 tokens (prompt + path[:0], [:4],
[:8], ...) and each sample is 5 tokens long, so that every depth up to --depth keeps a large sample;
it needs a server that returns "token_ids" for /v1/completions with a token-id prompt.
In both modes the first token of a block comes from the prompt pass (no draft is involved) and the
following ones from speculative steps: these are the positions that test acceptance and residual
sampling.

Two kinds of positions, two verdicts.
  - The first token of a block is sampled from the logits of the service's prompt pass, and S.tok
    holds one line per block that ends exactly there, so `dump` recomputes those logits over the same
    rows (prompts shorter than dump's chunk of 512 tokens; that the two passes then agree bit for
    bit follows from reading the sources, it was not measured): "exact reference". Verdict FAIL on an impossible token, a missing token, or a chi-square
    p-value under 0.01 / (number of such tests). No draft is involved at these positions: they test
    the plain sampler (temperature, top-k, top-p, random numbers).
  - The following tokens come from speculative steps (acceptance of the draft, residual sampling).
    Their logits were computed by the decode kernels, but `dump` computes its logits through the
    prompt path, and no mode of the engine writes decode-path logits. The two paths differ at the
    level of BF16 rounding (how much that moves a probability was not measured): "approximate
    reference".
    Verdict FAIL only beyond --tv-tolerance (default 0.05 of total variation, plus the distance
    sampling noise explains), or when a token expected in more than that share of the samples never
    appears. This catches a grossly wrong acceptance rule; it cannot certify exactness to better
    than the tolerance. The complement is
    bench/dist.py: 1 draft against 4 drafts must give the same distribution, with no tolerance.
Positions where the top-p cut falls within --fragile (default 0.01) of a token boundary are listed as
"fragile cut" and decide nothing: rounding can move a token in or out of the kept set there. Neither
do positions where a sample ended (the server does not report the end-of-text token it drew).
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import struct
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
import common  # noqa: E402
from dist import chi2_sf  # noqa: E402
from prompts import PROMPTS  # noqa: E402

STOP = -1  # appended to a sample that ended on an end-of-text token (the server does not return that token)
REC = struct.Struct("<20i21f")  # k_top20: 20 ids, 20 logits (bf16-rounded, as the sampler sees them), log-sum-exp


def sample(a):
    a.url = a.url.rstrip("/")
    sp = {"temperature": a.temperature, "top_k": a.top_k, "top_p": a.top_p}
    if a.top_k > 20 or a.top_k < 1:
        sys.exit("top_k must be 1..20: the dump holds the 20 largest logits of each position")
    out = {"settings": {**sp, "drafts": a.drafts, "depth": a.depth, "seeds": a.seeds, "mode": a.mode, "workers": a.workers}, "prompts": []}
    lines = []
    for pi in [int(x) for x in a.prompts.split(",")]:
        g = common.complete(a.url, a.model, PROMPTS[pi], a.depth, 0, a.key, drafts=a.drafts)
        if g["ids"] is None:
            sys.exit("the server returned no token ids: this test needs \"return_token_ids\"")
        pids, path = g["prompt_ids"], g["ids"]
        blocks = []
        offsets = [0] if a.mode == "chat" else list(range(0, len(path), 4))
        for off in offsets:
            t0 = time.time()

            def one(seed, off=off):
                if a.mode == "chat":
                    r = common.complete(a.url, a.model, PROMPTS[pi], a.depth, a.temperature, a.key, seed=seed, drafts=a.drafts,
                                        top_k=a.top_k, top_p=a.top_p)
                    return r["ids"] + ([STOP] if r["finish"] == "stop" else [])
                r = common.post(a.url + "/v1/completions", {"model": a.model, "prompt": pids + path[:off], "max_tokens": 5, "seed": seed,
                                                           "return_token_ids": True, "qengine": {"drafts": a.drafts}, **sp}, a.key)
                ids = r["choices"][0].get("token_ids")
                if ids is None:
                    raise SystemExit("--mode prefix needs \"token_ids\" in /v1/completions replies; use --mode chat")
                return ids + ([STOP] if r["choices"][0].get("finish_reason") == "stop" else [])
            with cf.ThreadPoolExecutor(a.workers) as ex:
                rows = list(ex.map(one, range(a.seeds)))
            blocks.append({"offset": off, "samples": rows})
            print(f"prompt {pi} offset {off}: {a.seeds} samples in {time.time() - t0:.0f} s", flush=True)
        out["prompts"].append({"index": pi, "name": f"p{pi}", "prompt_ids": pids, "path": path, "blocks": blocks})
        lines.append(f"p{pi} " + " ".join(map(str, pids + path)))
        # one line per block, ending where the block's prompt ends: `dump` then computes the logits of
        # the block's first token over exactly the rows the service's prompt pass computed
        lines += [f"p{pi}@{off} " + " ".join(map(str, pids + path[:off])) for off in offsets]
        with open(a.out, "w", encoding="utf-8") as f:   # saved after every prompt: the run is long
            json.dump(out, f)
    tok = os.path.splitext(a.out)[0] + ".tok"
    with open(tok, "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {a.out} and {tok}; next: stop the service, then bench/offline_tp2.sh dump {tok} <prefix>")
    return 0


def analytic(ids, logits, temperature, top_k, top_p):
    """The engine's filtered distribution from the top-20 logits of a row: ({token: probability},
    margin of the top-p cut as a share of the kept weight, None when top-p cuts nothing)."""
    cand = sorted(zip(ids, logits), key=lambda x: (-x[1], x[0]))[:top_k]
    mx = cand[0][1] / temperature
    w = [math.exp(z / temperature - mx) for _, z in cand]
    zc = sum(w)
    kept, margin = len(cand), None
    if top_p < 1.0:
        acc, target = 0.0, top_p * zc
        for j, x in enumerate(w):
            before = acc
            acc += x
            if acc >= target:
                kept = j + 1
                margin = min(acc - target, target - before) / zc
                break
    zk = sum(w[:kept])
    return {cand[j][0]: w[j] / zk for j in range(kept)}, margin


def fit(counts, probs):
    n = sum(counts.values())
    keys = set(counts) | set(probs)
    tv = 0.5 * sum(abs(counts[k] / n - probs.get(k, 0.0)) for k in keys)
    impossible = {k: v for k, v in counts.items() if k not in probs}
    missing = {k: round(p * n, 1) for k, p in probs.items() if p * n >= 10 and counts[k] == 0}
    x, cells, po, pe = 0.0, 0, 0, 0.0
    for k, p in probs.items():
        e = p * n
        if e >= 5:
            x += (counts[k] - e) ** 2 / e
            cells += 1
        else:
            po += counts[k]
            pe += e
    if pe > 0:
        x += (po - pe) ** 2 / pe
        cells += 1
    return {"n": n, "tv": round(tv, 5), "p": chi2_sf(x, cells - 1) if cells > 1 else None,
            "impossible": impossible, "missing_expected": missing}


def analyse(a):
    s = json.load(open(a.samples, encoding="utf-8"))
    st = s["settings"]
    first = {}
    for line in open(a.dump + ".idx", encoding="utf-8"):
        name, row, _rows = line.split()
        first[name] = int(row)
    top = open(a.dump + ".top", "rb").read()

    def row(r):
        v = REC.unpack_from(top, r * REC.size)
        return v[:20], v[20:40]

    tests = []
    for p in s["prompts"]:
        base = first[p["name"]] + len(p["prompt_ids"]) - 1   # row whose logits give the first generated token
        exact = {}                                           # block offset -> last row of the line that ends there
        for off in [b["offset"] for b in p["blocks"]]:
            key = f"{p['name']}@{off}"
            if key in first:
                exact[off] = first[key] + len(p["prompt_ids"]) + off - 1
        for b in p["blocks"]:
            off = b["offset"]
            alive = b["samples"]
            for i in range(max(len(x) for x in alive)):
                d = off + i   # depth: tokens of the path that precede this position
                pool = [x for x in alive if len(x) > i]
                if d > len(p["path"]) or len(pool) < a.min_count:
                    break
                same_pass = i == 0 and off in exact   # logits computed as the service computed them
                probs, margin = analytic(*row(exact[off] if same_pass else base + d), st["temperature"], st["top_k"], st["top_p"])
                counts = Counter(x[i] for x in pool)
                t = fit(counts, probs)
                t.update({"prompt": p["index"], "depth": d, "block_offset": off, "from_prompt_pass": i == 0, "exact_reference": same_pass,
                          "fragile_cut": margin is not None and margin < a.fragile, "cut_margin": margin, "kept_tokens": len(probs),
                          "ended_here": counts.get(STOP, 0)})
                tests.append(t)
                if d == len(p["path"]):
                    break
                alive = [x for x in pool if x[i] == p["path"][d]]
    solid = [t for t in tests if not t["fragile_cut"] and not t["ended_here"]]
    nexact = max(1, sum(1 for t in solid if t["exact_reference"] and t["p"] is not None))
    for t in tests:
        if t["ended_here"]:   # the end-of-text token's id is not reported: its share cannot be matched to a logit
            t["verdict"] = "not tested (a sample ended here)"
        elif t["fragile_cut"]:
            t["verdict"] = "fragile cut"
        elif t["exact_reference"]:
            bad = t["impossible"] or t["missing_expected"] or (t["p"] is not None and t["p"] < 0.01 / nexact)
            t["verdict"] = "FAIL" if bad else "ok"
        else:
            # reference logits from another numeric path: a tolerance on the distance, plus the
            # distance that sampling noise alone produces with this many samples and tokens
            limit = a.tv_tolerance + math.sqrt(t["kept_tokens"] / t["n"])
            gone = {k: e for k, e in t["missing_expected"].items() if e >= max(10.0, a.tv_tolerance * t["n"])}
            stray = sum(t["impossible"].values()) / t["n"]
            t["tv_limit"] = round(limit, 4)
            t["verdict"] = "FAIL" if t["tv"] > limit or gone or stray > a.tv_tolerance else "ok (within tolerance)"
    print(f"{'prompt':>6s} {'depth':>5s} {'pass':>7s} {'samples':>7s} {'kept':>4s} {'TV':>7s} {'p':>7s}  verdict")
    for t in tests:
        print(f"{t['prompt']:6d} {t['depth']:5d} {'prompt' if t['from_prompt_pass'] else 'decode':>7s} {t['n']:7d} {t['kept_tokens']:4d} {t['tv']:7.4f} "
              f"{('%.4f' % t['p']) if t['p'] is not None else '    n/a':>7s}  {t['verdict']}{'' if t['exact_reference'] else ' [approximate reference]' if not t['ended_here'] else ''}"
              + (f"  impossible {t['impossible']}" if t["impossible"] else "") + (f"  missing {t['missing_expected']}" if t["missing_expected"] else ""))
    failed = [t for t in tests if t["verdict"] == "FAIL"]
    decode = [t for t in solid if not t["from_prompt_pass"]]
    summary = {"tests": len(tests), "fragile_cut": len(tests) - len(solid), "failed": len(failed),
               "decode_positions_tested": len(decode), "deepest_depth_tested": max((t["depth"] for t in tests), default=None),
               "max_tv": max((t["tv"] for t in solid), default=None), "settings": st}
    print(json.dumps(summary))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "tests": tests}, f, indent=1)
    if not decode:
        print("FAIL: no position sampled in a speculative step was tested (too few samples: raise --seeds or lower --min-count)")
        return 2
    print("FAIL" if failed else "PASS")
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--key")
    p.add_argument("--out", required=True)
    p.add_argument("--prompts", default="0,10,16", help="indices in bench/prompts.py PROMPTS")
    p.add_argument("--seeds", type=int, default=10000)
    p.add_argument("--depth", type=int, default=32)
    p.add_argument("--drafts", type=int, default=4)
    p.add_argument("--mode", choices=("chat", "prefix"), default="chat")
    p.add_argument("--workers", type=int, default=1, help="concurrent requests (1 = the sequence is always alone in the engine)")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--top-p", type=float, default=0.95)
    p = sub.add_parser("analyse")
    p.add_argument("samples")
    p.add_argument("dump", help="prefix given to offline_tp2.sh dump")
    p.add_argument("--out")
    p.add_argument("--min-count", type=int, default=200)
    p.add_argument("--fragile", type=float, default=0.01)
    p.add_argument("--tv-tolerance", type=float, default=0.05, help="allowed distance at positions whose reference logits come from another numeric path")
    a = ap.parse_args()
    return sample(a) if a.cmd == "sample" else analyse(a)


if __name__ == "__main__":
    sys.exit(main())
