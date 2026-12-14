#!/usr/bin/env python3
"""Shipped exactness check: 24 greedy and 24 seeded generations must equal the recorded references.

  reference_test.py --url http://127.0.0.1:8010 [--model qengine] [--key KEY] [--streams 1,4] [--out report.json]

For each of the 24 prompts of bench/prompts.py (PROMPTS), with thinking disabled:
  greedy   temperature 0, 400 tokens
  seeded   temperature 0.6, top_k 20, top_p 0.95, seed 4242 + prompt index, 300 tokens
The token ids returned by the server ("return_token_ids") must equal tests/references/*_24.json,
token for token, both one request at a time and with --streams requests in flight (each stream a
different prompt). The references were recorded on 13 December 2026 and matched by every build since,
whatever the number of drafts and of concurrent requests: that is the claim this test checks on your
machines. Prompt token ids are compared too, so a different tokenizer or chat template is reported
as such, not as an engine fault.

Exit status: 0 when every generation matches, 1 otherwise. Also prints the aggregate decode rate of
each pass (tokens / wall time, prefill included), as a quick speed indication.
Duration: about 3 to 4 minutes per pass on two DGX Spark.
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bench"))
from common import post  # noqa: E402
from prompts import PROMPTS  # noqa: E402


def request(mode, i):
    b = {"messages": [{"role": "user", "content": PROMPTS[i]}], "return_token_ids": True,
         "chat_template_kwargs": {"enable_thinking": False}}
    if mode == "greedy":
        b.update(max_tokens=400, temperature=0, seed=0)
    else:
        b.update(max_tokens=300, temperature=0.6, top_k=20, top_p=0.95, seed=4242 + i)
    return b


def run_pass(a, mode, streams, ref):
    url = a.url.rstrip("/") + "/v1/chat/completions"

    def one(i):
        body = request(mode, i)
        body["model"] = a.model
        c = post(url, body, a.key)["choices"][0]
        if "token_ids" not in c:
            sys.exit("the server returned no token ids (\"return_token_ids\"): is this qengine v0.1.0 or later?")
        return {"prompt_ids": c["prompt_token_ids"], "ids": c["token_ids"]}

    t0 = time.time()
    with cf.ThreadPoolExecutor(streams) as ex:
        res = list(ex.map(one, range(len(PROMPTS))))
    wall = time.time() - t0
    same, diffs = 0, []
    for i, (x, y) in enumerate(zip(res, ref)):
        if x["prompt_ids"] != y["prompt_ids"]:
            diffs.append(f"{i}:prompt-differs")
        elif x["ids"] == y["ids"]:
            same += 1
        else:
            k = next((k for k in range(min(len(x["ids"]), len(y["ids"]))) if x["ids"][k] != y["ids"][k]), "length")
            diffs.append(f"{i}@{k}")
    tok = sum(len(x["ids"]) for x in res)
    return {"mode": mode, "streams": streams, "same": same, "total": len(ref), "tokens": tok,
            "ref_tokens": sum(len(y["ids"]) for y in ref), "wall_s": round(wall, 1),
            "aggregate_tok_s": round(tok / wall, 1), "differ": diffs}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="qengine")
    ap.add_argument("--key", default=os.environ.get("QE_API_KEY"))
    ap.add_argument("--streams", default="1,4", help="concurrency of each pass (default: 1 then 4)")
    ap.add_argument("--modes", default="greedy,seeded")
    ap.add_argument("--out")
    a = ap.parse_args()
    # warm-up (the first requests after a start are slow; see README, known limits)
    post(a.url.rstrip("/") + "/v1/chat/completions", dict(request("greedy", 0), model=a.model, max_tokens=8), a.key)
    report, ok = [], True
    for mode in a.modes.split(","):
        ref = json.load(open(os.path.join(HERE, "references", f"{mode}_24.json")))["rows"]
        for s in [int(x) for x in a.streams.split(",")]:
            r = run_pass(a, mode, s, ref)
            report.append(r)
            ok &= r["same"] == r["total"]
            print(f"{mode:6s} streams {s}: identical to reference {r['same']}/{r['total']} | {r['tokens']} tokens "
                  f"(reference {r['ref_tokens']}) | {r['wall_s']} s | {r['aggregate_tok_s']} tok/s aggregate"
                  f" | differ: {' '.join(r['differ']) or '-'}", flush=True)
    if a.out:
        json.dump({"date": time.strftime("%Y-%m-%d %H:%M:%S"), "passes": report, "ok": ok}, open(a.out, "w"), indent=1)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
