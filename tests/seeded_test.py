#!/usr/bin/env python3
"""Seeded sampling under load: does a seed give the same tokens whatever else the engine is doing?

  seeded_test.py --url http://127.0.0.1:8010 --model qengine --out seeded.json
        [--prompts 48] [--max-tokens 200] [--drafts 1,4,7] [--streams 4] [--schedule-dependent]

For each prompt: temperature 0.6, top-k 20, top-p 0.95, one fixed seed per prompt. Conditions:
  repeat      alone, server-default drafts, twice               -> must always be identical
  drafts=N    alone, each draft count of --drafts                -> identical if the output does not
  concurrent  among --streams simultaneous requests, default        depend on the draft schedule
              drafts, then with mixed draft counts
Exit status 0 when every condition reproduces the first run.

State of the engine. At commit 09d3f9b a sampled token depends on whether a draft exists at its
position and which one, and the number of drafts depends on what else is running: `repeat` holds,
the other conditions do not (results/2026-12-12-seed-replay-tp2.json in the development tree shows
different hashes alone and in a batch). The distribution is unaffected; only the mapping from seed
to sample changes. A fix (draw from the target distribution with the position's random number and
accept the draft only if it equals the draw) makes every condition hold. Run with
--schedule-dependent on an engine without the fix: only `repeat` then decides the exit status and
the other conditions are reported as information.
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
import common  # noqa: E402
import prompt_sets  # noqa: E402

MIX = (4, 2, 7, 3, 1, 5, 6)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--key")
    ap.add_argument("--out")
    ap.add_argument("--prompts", type=int, default=48, help="number of prompts (taken across the set of tests/prompt_sets.py)")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--drafts", default="1,4,7")
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--schedule-dependent", action="store_true", help="engine without the sampling fix: only `repeat` decides the exit status")
    a = ap.parse_args()
    a.url = a.url.rstrip("/")
    allp = prompt_sets.build(long_per_size=2)
    step = max(1, len(allp) // a.prompts)
    prompts = allp[::step][:a.prompts]
    drafts = [int(x) for x in a.drafts.split(",") if x.strip()]

    def gen(i, k=None):
        return common.identity(common.complete(a.url, a.model, prompts[i]["prompt"], a.max_tokens, 0.6, a.key, seed=7000 + i, drafts=k, top_k=20, top_p=0.95))

    t0 = time.time()
    n = len(prompts)
    ref = [gen(i) for i in range(n)]
    basis = ref[0][0]
    conds = {"repeat": [gen(i) for i in range(n)]}
    print(f"{n} prompts, reference and repeat done ({time.time() - t0:.0f} s)", flush=True)
    for k in drafts:
        conds[f"alone, drafts={k}"] = [gen(i, k) for i in range(n)]
    with cf.ThreadPoolExecutor(a.streams) as ex:
        conds[f"{a.streams} concurrent, default drafts"] = list(ex.map(gen, range(n)))
        conds[f"{a.streams} concurrent, mixed drafts"] = list(ex.map(lambda i: gen(i, MIX[i % len(MIX)]), range(n)))
    # distinct seeds must give distinct samples, or the test compares nothing
    other = common.identity(common.complete(a.url, a.model, prompts[0]["prompt"], a.max_tokens, 0.6, a.key, seed=999999, top_k=20, top_p=0.95))
    seed_matters = other != ref[0]

    report = {"date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": a.model, "prompts": n, "max_tokens": a.max_tokens,
              "sampling": {"temperature": 0.6, "top_k": 20, "top_p": 0.95, "seed": "7000 + prompt index"},
              "compared_on": "token ids" if basis == "ids" else "text and token count (the server returned no token ids)",
              "another_seed_gives_another_sample": seed_matters, "conditions": {}}
    print(f"\n{'condition':40s} identical to the first run")
    hard_fail = not seed_matters
    soft_fail = False
    for label, outs in conds.items():
        same = sum(1 for x, y in zip(ref, outs) if x == y)
        report["conditions"][label] = {"identical": same, "of": n, "different_prompts": [prompts[i]["name"] for i in range(n) if ref[i] != outs[i]]}
        print(f"{label:40s} {same}/{n}")
        if same != n:
            if label == "repeat":
                hard_fail = True
            else:
                soft_fail = True
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
    if not seed_matters:
        print("FAIL: another seed gave the same output (the seed is ignored?)")
    if hard_fail:
        print("FAIL: the same request twice did not give the same tokens")
        return 1
    if soft_fail and not a.schedule_dependent:
        print("FAIL: a seed does not determine the output under load or across draft counts")
        return 1
    print("PASS" + (" (repeat only; the other conditions are informative with --schedule-dependent)" if a.schedule_dependent else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
