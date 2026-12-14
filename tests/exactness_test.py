#!/usr/bin/env python3
"""Decode exactness: drafts and concurrency must not change a greedy output.

  exactness_test.py run --url http://127.0.0.1:8010 --model qengine --out exactness.json
        [--drafts 4,7] [--max-tokens 400] [--limit N] [--streams 4] [--write-generate DIR]
  exactness_test.py check-generate DIR

`run` needs a running service (package/start.sh) and compares, for each of 214 prompts
(tests/prompt_sets.py, 16 of them long), at temperature 0:
  reference   the prompt alone with "qengine": {"drafts": 1}
  solo        the prompt alone with each draft count of --drafts (default 4 and 7)
  concurrent  the prompt among --streams (default 4) simultaneous requests with different prompts and
              different draft counts (1 to 7), with sampled requests (temperature 0.8) mixed in
Every output must equal its reference: exit status 0 only then. The comparison is on token ids when
the server returns them ("return_token_ids"), otherwise on the text and the token count; the report
says which. The report also gives the number of prompts whose real length exceeded 2051 and 4096
tokens; fewer than --min-long of each is a failure of coverage (exit status 2), not of exactness.

What the reference is, and is not. The HTTP service has no mode without drafts (1 draft is the
minimum), so the reference is the least speculative request it can serve. The engine's own
non-speculative decode is the offline mode `qengine generate`, which loads the model for one prompt
at a time (about 3 minutes each): --write-generate DIR saves the prompt ids and the expected ids of
a few prompts (it needs "return_token_ids"); for each g<i>.tok run
    bench/offline_tp2.sh generate DIR/g<i>.tok DIR/g<i>.out <N from DIR/g<i>.n>
with the service stopped, then `exactness_test.py check-generate DIR`. A difference there is not by
itself a fault of the drafts: `generate` reads the prompt through the decode kernels in steps of 8,
the service through its prompt path, and the two round BF16 differently.

Passing proves identity on these prompts at this length. --max-tokens 2000 is the stricter run the
13 December 2026 review asked for (about five times longer).
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
import common  # noqa: E402
import prompt_sets  # noqa: E402
from prompts import PROMPTS  # noqa: E402

MIX = (4, 2, 7, 3, 1, 5, 6)


def first_difference(a, b):
    if a[0] != b[0]:
        return "not comparable"
    x, y = a[1], b[1]
    n = min(len(x), len(y))
    k = next((i for i in range(n) if x[i] != y[i]), n)
    return f"{'token' if a[0] == 'ids' else 'character'} {k} (lengths {len(x)} and {len(y)})"


def run(a):
    prompts = prompt_sets.build()
    if a.limit:
        longs = [p for p in prompts if p.get("long")]
        prompts = prompts[:a.limit] + longs[:max(2, a.limit // 10)] + longs[-max(2, a.limit // 10):]
        prompts = list({p["name"]: p for p in prompts}.values())
    drafts = [int(x) for x in a.drafts.split(",") if x.strip()]
    t0 = time.time()

    def gen(p, k):
        return common.complete(a.url, a.model, p["prompt"], a.max_tokens, 0, a.key, drafts=k)

    rows, basis = [], None
    print(f"{len(prompts)} prompts, {a.max_tokens} tokens each; reference: 1 draft, alone", flush=True)
    for i, p in enumerate(prompts):
        r = gen(p, 1)
        basis = basis or common.identity(r)[0]
        rows.append({"name": p["name"], "long": p.get("long"), "prompt_tokens": r["prompt_tokens"], "tokens": r["tokens"],
                     "finish": r["finish"], "_ref": common.identity(r), "_ids": r["ids"], "_prompt_ids": r["prompt_ids"], "checks": {}})
        if (i + 1) % 20 == 0:
            print(f"  reference {i + 1}/{len(prompts)} ({time.time() - t0:.0f} s)", flush=True)
    failures = []

    def record(row, label, r):
        same = common.identity(r) == row["_ref"]
        row["checks"][label] = same
        if not same:
            d = first_difference(row["_ref"], common.identity(r))
            failures.append({"prompt": row["name"], "check": label, "first_difference": d})
            print(f"  MISMATCH {row['name']} [{label}]: first difference at {d}", flush=True)

    for k in drafts:
        print(f"solo, {k} drafts per step", flush=True)
        for p, row in zip(prompts, rows):
            record(row, f"solo drafts={k}", gen(p, k))

    # concurrent: every greedy request runs next to other prompts with other draft counts, and next
    # to sampled requests whose results are discarded
    jobs = [("greedy", i, MIX[i % len(MIX)]) for i in range(len(prompts))]
    jobs += [("noise", i, MIX[(i + 3) % len(MIX)]) for i in range(max(1, len(prompts) // 4))]
    random.Random(20261213).shuffle(jobs)
    print(f"concurrent, {a.streams} streams, draft counts mixed, {sum(1 for j in jobs if j[0] == 'noise')} sampled requests mixed in", flush=True)

    def job(j):
        kind, i, k = j
        if kind == "noise":
            common.complete(a.url, a.model, PROMPTS[i % len(PROMPTS)], min(a.max_tokens, 300), 0.8, a.key, seed=i, drafts=k, top_k=20, top_p=0.95)
            return None
        return i, k, gen(prompts[i], k)
    with cf.ThreadPoolExecutor(a.streams) as ex:
        for res in ex.map(job, jobs):
            if res:
                i, k, r = res
                record(rows[i], f"concurrent drafts={k}", r)

    over = {t: sum(1 for r in rows if (r["prompt_tokens"] or 0) > t) for t in (2051, 4096)}
    coverage_ok = bool(a.limit) or all(v >= a.min_long for v in over.values())
    if a.write_generate:
        write_generate(a.write_generate, rows, a.generate_count)
    report = {"date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": a.model, "max_tokens": a.max_tokens,
              "compared_on": "token ids" if basis == "ids" else "text and token count (the server returned no token ids)",
              "prompts": len(rows), "checks_per_prompt": len(drafts) + 1, "comparisons": sum(len(r["checks"]) for r in rows),
              "mismatches": failures, "prompts_over_2051_tokens": over[2051], "prompts_over_4096_tokens": over[4096],
              "generated_tokens_reference": sum(r["tokens"] or 0 for r in rows), "limited_run": bool(a.limit), "seconds": round(time.time() - t0),
              "rows": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
    print(f"\n{report['comparisons']} comparisons on {len(rows)} prompts ({report['compared_on']}): {len(failures)} mismatch(es)")
    print(f"prompts over 2051 tokens: {over[2051]}, over 4096 tokens: {over[4096]}" + ("" if coverage_ok else f"  (fewer than {a.min_long}: coverage FAILED)"))
    if failures:
        print("FAIL: drafts or concurrency changed a greedy output")
        return 1
    if not coverage_ok:
        return 2
    print("PASS" + (" (limited run: not the full proof)" if a.limit else ""))
    return 0


def write_generate(d, rows, count):
    os.makedirs(d, exist_ok=True)
    short = [r for r in rows if r["_ids"] is not None and not r["long"]][:count]
    if not short:
        print("--write-generate: the server returned no token ids, nothing written")
        return
    for i, r in enumerate(short):
        with open(os.path.join(d, f"g{i}.tok"), "w", newline="\n") as f:
            f.write(" ".join(map(str, r["_prompt_ids"])) + "\n")
        with open(os.path.join(d, f"g{i}.expect"), "w", newline="\n") as f:
            f.write(" ".join(map(str, r["_ids"])) + "\n")
        with open(os.path.join(d, f"g{i}.n"), "w", newline="\n") as f:
            f.write(f"{len(r['_ids'])}\n")
    print(f"--write-generate: {len(short)} prompts in {d} (g<i>.tok, g<i>.expect, g<i>.n)")


def check_generate(d):
    bad = n = 0
    for name in sorted(os.listdir(d)):
        if not name.endswith(".expect"):
            continue
        base = os.path.join(d, name[:-7])
        if not os.path.isfile(base + ".out"):
            print(f"{name[:-7]}: no .out file (run bench/offline_tp2.sh generate)")
            bad += 1
            continue
        want = open(base + ".expect").read().split()
        got = open(base + ".out").read().split()[:len(want)]   # generate does not stop at the end-of-text token
        n += 1
        if got == want:
            print(f"{name[:-7]}: {len(want)} tokens identical")
        else:
            k = next((i for i in range(min(len(got), len(want))) if got[i] != want[i]), min(len(got), len(want)))
            print(f"{name[:-7]}: DIFFERENT at token {k} of {len(want)}")
            bad += 1
    print(f"{n - bad if n >= bad else 0} of {n} prompts identical to `qengine generate`")
    return 1 if bad or not n else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("run")
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--key")
    p.add_argument("--out", help="write the report as JSON")
    p.add_argument("--drafts", default="4,7", help="draft counts of the solo passes (1..7)")
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--streams", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="keep the first N prompts and a few long ones (a smoke run, not the proof)")
    p.add_argument("--min-long", type=int, default=4, help="prompts that must exceed 2051 and 4096 tokens (default 4 of each)")
    p.add_argument("--write-generate", metavar="DIR", help="save inputs and expected ids for `qengine generate`")
    p.add_argument("--generate-count", type=int, default=3)
    p = sub.add_parser("check-generate")
    p.add_argument("dir")
    a = ap.parse_args()
    if a.mode == "check-generate":
        return check_generate(a.dir)
    a.url = a.url.rstrip("/")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
