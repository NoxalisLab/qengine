#!/usr/bin/env python3
"""Speed of an OpenAI-compatible endpoint, measured the same way for every engine.

  speed.py --url http://127.0.0.1:8010 --model qengine --conf ../package/qengine.conf --out q.json
  speed.py --url http://127.0.0.1:8000 --model Qwen4-35B-A3B --engine-note "vLLM tuned: ..." --out v.json

The script knows nothing about the engine behind the URL: run it unchanged against qengine and
against the engine you compare with, on the same machines, the same day.

One timer for everything (common.stream_chat): streaming chat completions, thinking disabled;
  decode speed = completion_tokens (usage block) / seconds from the first content piece to the last;
  TTFT         = seconds from sending the request to the first content piece.
Every statistic is a median with its inter-quartile range, minimum and maximum, over distinct prompts.

Sections (all on by default; --only / --skip select):
  single     one request at a time: 30 held-out prompts per category (French prose, English prose,
             code), at each --temperatures and each --max-tokens (default 500 and 4000). A reply that
             ends early keeps its real token count; the share of replies that reached max_tokens is
             reported, because short replies weigh the start of generation more.
  sweep      --concurrency clients at once (default 1,2,4,8: the last one exceeds qengine's four
             slots and shows queueing), every stream with a different prompt, mixed categories,
             500 tokens: total tokens / wall time, per-stream decode speed, TTFT.
  ttft       time to first token for prompts of about --ttft-tokens prompt tokens (default 1000,
             8000, 32000), each repeat with a different text from its first word on, so that no
             prompt or prefix cache helps. A size the server refuses (context limit) is recorded
             as refused, not as a failure of the benchmark.
  multiturn  one conversation of 10 turns, each reply appended to the history: TTFT and decode
             speed per turn (shows what the engine reuses from the previous turn).
  legacy     only with --legacy: the method of the figures published on 13 December 2026 (one prose
             and one code prompt, two runs each, then N streams of the SAME prose prompt). At
             temperature 0 the N streams are then identical sequences that share their expert reads:
             that multi-stream figure does not measure N independent users and must not be quoted
             as such. Kept so that the published numbers can be re-measured as they were.

Seeds: request i uses seed i, so a run can be repeated; at temperature 0 the seed has no effect.
Recorded with the results: date, every argument, --engine-note, and with --conf the QE_* settings
of package/qengine.conf, the sha256 of the engine binary and of the draft-head file.
The whole run is long (single: 90 prompts x 2 lengths x temperatures). --limit N keeps N prompts per
category; a result with a limit says so.
"""
import argparse
import concurrent.futures as cf
import datetime
import json
import sys
import time
import urllib.error

import common
from common import quartiles, stream_chat
from prompts import CATEGORIES, FOLLOW_UPS, LEGACY_PROMPTS, WARMUP_PROMPT, speed_prompts

SECTIONS = ("single", "sweep", "ttft", "multiturn")


def brief(r):
    return {k: r[k] for k in ("tokens", "prompt_tokens", "ttft_s", "decode_s", "tok_s", "finish")}


def stats(runs, max_tokens=None):
    s = {"decode_tok_s": quartiles([r["tok_s"] for r in runs]), "ttft_s": quartiles([r["ttft_s"] for r in runs]),
         "completion_tokens": quartiles([r["tokens"] for r in runs])}
    if max_tokens:
        s["reached_max_tokens"] = sum(1 for r in runs if r["tokens"] >= max_tokens)
    return s


def fmt(q, unit=""):
    if not q.get("n"):
        return "no data"
    d = 2 if unit.strip() == "s" else 1
    return f"median {q['median']:.{d}f}{unit} (IQR {q['q1']:.{d}f}-{q['q3']:.{d}f}, range {q['min']:.{d}f}-{q['max']:.{d}f}, n={q['n']})"


def single(c, log):
    out = []
    for temp in c.temperatures:
        for mt in c.max_tokens:
            for cat in c.categories:
                prompts = speed_prompts(cat, long=mt > 1000)[:c.limit]
                runs = []
                for i, p in enumerate(prompts):
                    r = stream_chat(c.url, c.model, p, mt, temp, c.key, seed=i)
                    runs.append({"prompt_index": i, **brief(r)})
                row = {"temperature": temp, "max_tokens": mt, "category": cat, "prompts": len(prompts), **stats(runs, mt), "runs": runs}
                out.append(row)
                log(f"single T={temp:g} {mt:5d} tok {cat:8s}: {fmt(row['decode_tok_s'], ' tok/s')}; reached max_tokens {row['reached_max_tokens']}/{len(runs)}")
    return out


def mixed_prompts(n, offset=0):
    """n distinct prompts, categories interleaved."""
    pools = [speed_prompts(cat) for cat in CATEGORIES]
    flat = [pools[i % len(pools)][i // len(pools)] for i in range(len(pools) * len(pools[0]))]
    return [flat[(offset + i) % len(flat)] for i in range(n)]


def sweep(c, log):
    out = []
    for temp in c.temperatures:
        offset = 0
        for n in c.concurrency:
            total = max(c.sweep_requests, 2 * n)
            prompts = mixed_prompts(total, offset)
            offset += total
            t0 = time.time()
            with cf.ThreadPoolExecutor(n) as ex:
                runs = list(ex.map(lambda ip: brief(stream_chat(c.url, c.model, ip[1], c.sweep_tokens, temp, c.key, seed=ip[0])), enumerate(prompts)))
            wall = time.time() - t0
            tokens = sum(r["tokens"] for r in runs)
            row = {"temperature": temp, "concurrency": n, "requests": total, "max_tokens": c.sweep_tokens, "distinct_prompts": len(set(prompts)) == total,
                   "wall_s": round(wall, 2), "total_tokens": tokens, "aggregate_tok_s": round(tokens / wall, 2), **stats(runs), "runs": runs}
            out.append(row)
            log(f"sweep T={temp:g} {n:2d} clients, {total} requests: {row['aggregate_tok_s']:.1f} tok/s in total; per stream {fmt(row['decode_tok_s'], ' tok/s')}; TTFT {fmt(row['ttft_s'], ' s')}")
    return out


def ttft(c, log):
    # Characters per prompt token of the filler text, from the server's own count.
    probe = stream_chat(c.url, c.model, common.filler(6000, 999983), 1, 0, c.key)
    cpt = 6000 / max(1, probe["prompt_tokens"] or 1500)
    out = []
    for target in c.ttft_tokens:
        runs, refused = [], None
        for rep in range(c.ttft_repeats):
            text = common.filler(int(target * cpt), salt=target * 100 + rep + c.salt) + "\n\nIn one sentence, what is this log about?"
            try:
                r = stream_chat(c.url, c.model, text, 16, 0, c.key)
                runs.append(brief(r))
            except urllib.error.HTTPError as e:
                refused = f"HTTP {e.code}: {e.read()[:200].decode('utf-8', 'replace')}"
                break
            except RuntimeError as e:
                refused = str(e)[:200]
                break
        row = {"target_prompt_tokens": target, "prompt_tokens": quartiles([r["prompt_tokens"] for r in runs]),
               "ttft_s": quartiles([r["ttft_s"] for r in runs]), "refused": refused, "runs": runs}
        out.append(row)
        log(f"ttft ~{target} prompt tokens: " + (f"refused ({refused})" if refused and not runs else
            f"{fmt(row['ttft_s'], ' s')}, prompt tokens {row['prompt_tokens'].get('median')}"))
    return out


def multiturn(c, log):
    out = []
    for temp in c.temperatures:
        messages, turns = [], []
        for i, q in enumerate(FOLLOW_UPS[:c.turns]):
            content = q if i else f"(conversation {c.salt}) {q}"   # a new conversation every run
            messages.append({"role": "user", "content": content})
            r = stream_chat(c.url, c.model, messages, c.turn_tokens, temp, c.key, seed=i)
            messages.append({"role": "assistant", "content": r["text"]})
            turns.append({"turn": i + 1, **brief(r)})
            log(f"multiturn T={temp:g} turn {i + 1:2d}: prompt {r['prompt_tokens']} tok, TTFT {r['ttft_s']:.2f} s, {r['tok_s']} tok/s over {r['tokens']} tok")
        out.append({"temperature": temp, "max_tokens": c.turn_tokens, **stats(turns), "turns": turns})
    return out


def legacy(c, log, streams=4, max_tokens=500, repeats=2):
    out = []
    for temp in c.temperatures:
        row = {"temperature": temp, "max_tokens": max_tokens, "single_stream": {}}
        for cat, p in LEGACY_PROMPTS.items():
            runs = [brief(stream_chat(c.url, c.model, p, max_tokens, temp, c.key)) for _ in range(repeats)]
            v = [r["tok_s"] for r in runs]
            row["single_stream"][cat] = {"tok_s_range": [min(v), max(v)], "runs": runs}
            log(f"legacy T={temp:g} {cat:5s} 1 stream: {min(v):.1f}-{max(v):.1f} tok/s")
        t0 = time.time()
        with cf.ThreadPoolExecutor(streams) as ex:
            runs = list(ex.map(lambda _: brief(stream_chat(c.url, c.model, LEGACY_PROMPTS["prose"], max_tokens, temp, c.key)), range(streams)))
        wall = time.time() - t0
        row["same_prompt_streams"] = {
            "streams": streams, "aggregate_tok_s": round(sum(r["tokens"] for r in runs) / wall, 2), "wall_s": round(wall, 2), "runs": runs,
            "valid_as_independent_streams": temp > 0,
            "caveat": "all streams send the same prompt; at temperature 0 they are identical sequences sharing their expert reads"}
        log(f"legacy T={temp:g} {streams} streams, same prompt: {row['same_prompt_streams']['aggregate_tok_s']:.1f} tok/s"
            + ("" if temp > 0 else "  (NOT a figure for independent streams)"))
        out.append(row)
    return out


def engine_record(conf_path):
    """QE_* settings and file hashes behind the endpoint, from package/qengine.conf (qengine only)."""
    conf = common.load_conf(conf_path)
    if not conf:
        return None
    env = {"QE_WORLD": "2", "QE_SLOTS": conf.get("SLOTS"), "QE_MAX_CONTEXT": conf.get("MAX_CONTEXT"), "QE_DRAFTS": conf.get("DRAFTS"),
           "QE_BATCH_ROWS": conf.get("BATCH_ROWS"), "QE_PREFIX_GATE": conf.get("PREFIX_GATE"), "QE_RDMA": conf.get("RDMA"),
           "QE_MOE_WHOLE": conf.get("MOE_WHOLE"), "QE_RDMA_DEV": conf.get("RDMA_DEV") or (conf.get("IB_HCA") or "").split(",")[0]}
    for kv in (conf.get("EXTRA_ENV") or "").split():
        if "=" in kv:
            k, v = kv.split("=", 1)
            env[k] = v
    draft = conf.get("DRAFT_HEAD")
    qe_dir = conf.get("QE_DIR") or ""
    info = common.sh("cat %s/BUILD_INFO" % qe_dir) if qe_dir else None
    return {"settings": env, "cpus": conf.get("CPUS"),
            "draft_head": {"file": draft.rsplit("/", 1)[-1], "sha256": common.sha256_file(draft)} if draft else "the checkpoint's own MTP head",
            "binary_sha256": common.sha256_file(qe_dir + "/qengine") if qe_dir else None,
            "build_info": dict(l.split("=", 1) for l in info.splitlines() if "=" in l) if info else None,
            "checkout": common.git_commit()}


def run(c, log=print):
    res = {"date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "model": c.model, "engine_note": c.engine_note, "engine": engine_record(c.conf) if c.conf else None,
           "method": {"timer": "client side, streaming; decode tok/s = usage.completion_tokens / seconds from first to last content piece; "
                               "TTFT = seconds from request to first content piece", "thinking": False, "statistics": "median, quartiles, min, max over distinct prompts"},
           "arguments": {k: v for k, v in vars(c).items() if k not in ("key", "url")}}
    stream_chat(c.url, c.model, WARMUP_PROMPT, 8, 0, c.key)
    for name, fn in (("single", single), ("sweep", sweep), ("ttft", ttft), ("multiturn", multiturn)):
        if name in c.sections:
            res[name] = fn(c, log)
    if c.legacy:
        res["legacy"] = legacy(c, log)
    return res


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True, help="base URL of the server, e.g. http://127.0.0.1:8010")
    ap.add_argument("--model", required=True, help="model name the server expects")
    ap.add_argument("--key", help="bearer key, if the server requires one")
    ap.add_argument("--out", help="write the results as JSON to this file")
    ap.add_argument("--conf", help="package/qengine.conf of the engine behind --url: records its settings and file hashes")
    ap.add_argument("--engine-note", default="", help="free text stored with the results: the exact configuration of the engine measured")
    ap.add_argument("--temperatures", default="0,0.6")
    ap.add_argument("--max-tokens", default="500,4000")
    ap.add_argument("--categories", default=",".join(CATEGORIES))
    ap.add_argument("--limit", type=int, default=30, help="prompts per category in `single` (default: all 30)")
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--sweep-requests", type=int, default=16, help="requests per concurrency level (at least twice the level)")
    ap.add_argument("--sweep-tokens", type=int, default=500)
    ap.add_argument("--ttft-tokens", default="1000,8000,32000")
    ap.add_argument("--ttft-repeats", type=int, default=3)
    ap.add_argument("--turns", type=int, default=10)
    ap.add_argument("--turn-tokens", type=int, default=300)
    ap.add_argument("--only", help="comma-separated sections to run: " + ", ".join(SECTIONS))
    ap.add_argument("--skip", default="", help="comma-separated sections to skip")
    ap.add_argument("--legacy", action="store_true", help="also re-measure the 13 December 2026 figures with their original method")
    ap.add_argument("--salt", type=int, default=int(time.time()) % 1000000, help="makes the long prompts of this run unique (default: from the clock)")
    return ap


def configure(a):
    a.url = a.url.rstrip("/")
    a.temperatures = [float(x) for x in a.temperatures.split(",") if x.strip()]
    a.max_tokens = [int(x) for x in a.max_tokens.split(",") if x.strip()]
    a.categories = [x for x in a.categories.split(",") if x.strip()]
    a.concurrency = [int(x) for x in a.concurrency.split(",") if x.strip()]
    a.ttft_tokens = [int(x) for x in a.ttft_tokens.split(",") if x.strip()]
    only = [x for x in (a.only or "").split(",") if x.strip()]
    skip = [x for x in a.skip.split(",") if x.strip()]
    for x in only + skip:
        if x not in SECTIONS:
            sys.exit(f"unknown section {x!r} (sections: {', '.join(SECTIONS)})")
    for x in a.categories:
        if x not in CATEGORIES:
            sys.exit(f"unknown category {x!r} (categories: {', '.join(CATEGORIES)})")
    a.sections = [s for s in (only or SECTIONS) if s not in skip]
    return a


def main():
    a = configure(parser().parse_args())
    res = run(a)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
