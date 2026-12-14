"""Aggregate the raw bench files into summary JSON, Markdown tables and replay captures.
usage: analyze.py RAWDIR OUTDIR"""
import json, os, re, statistics as stt, sys, glob

RAW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SCRUB = [(re.compile(r"/home/[A-Za-z0-9_.-]+"), "~"), (re.compile(r"\b(10|192\.168|172\.(1[6-9]|2\d|3[01]))\.\d+\.\d+(\.\d+)?\b"), "<ip>"),
         (re.compile(r"<host>|<host>|<worker-host>|<host>", re.I), "<host>")]


def scrub(o):
    if isinstance(o, str):
        for r, s in SCRUB:
            o = r.sub(s, o)
        return o
    if isinstance(o, list):
        return [scrub(x) for x in o]
    if isinstance(o, dict):
        return {k: scrub(v) for k, v in o.items()}
    return o


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if os.path.exists(path) else []


def med_rng(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"median": round(stt.median(xs), 2), "min": round(min(xs), 2), "max": round(max(xs), 2), "n": len(xs)}


ENG_ORDER = ["qengine", "vllm-opt", "vllm-bf16", "vllm-nospec"]
ENG_NAME = {"qengine": "qengine (int2)", "vllm-opt": "vLLM optimise (FP8 KV)", "vllm-bf16": "vLLM meme precision (BF16 KV)", "vllm-nospec": "vLLM sans speculation (annexe)"}
md = []

# ---------------- single stream
single = jl(os.path.join(RAW, "single.jsonl"))
groups = {}
for r in single:
    groups.setdefault((r["kind"], r["max_tokens"], r["temperature"]), {}).setdefault(r["engine"], []).append(r)
ss = []
for (k, n, t), by in sorted(groups.items(), key=lambda x: (x[0][2], x[0][1], x[0][0])):
    row = {"kind": k, "max_tokens": n, "temperature": t, "engines": {}}
    for e, rs in by.items():
        row["engines"][e] = {"decode_tok_s": med_rng([x["decode_tok_s"] for x in rs]), "ttft_s": med_rng([x["ttft_s"] for x in rs]),
                             "total_s": med_rng([x["total_s"] for x in rs]), "completion_tokens": med_rng([x["completion_tokens"] for x in rs]),
                             "passes": sorted(x["pass_no"] for x in rs), "finish": sorted(set(str(x["finish_reason"]) for x in rs)),
                             "distinct_outputs": len(set(x["text_sha1"] for x in rs))}
    ss.append(row)
json.dump(ss, open(os.path.join(OUT, "single_stream_summary.json"), "w"), indent=1)
engs = [e for e in ENG_ORDER if any(e in r["engines"] for r in ss)]
md.append("### Flux unique (medianes, [min-max], n passes)\n")
md.append("| cas | tokens max | T | graine | " + " | ".join(f"{ENG_NAME[e]} tok/s" for e in engs) + " | " + " | ".join(f"{ENG_NAME[e]} TTFT s" for e in engs) + " | " + " | ".join(f"{ENG_NAME[e]} total s / tokens" for e in engs) + " | qengine / vLLM opt |")
md.append("|" + "---|" * (5 + 3 * len(engs)))
for r in ss:
    def f(e, key, nd=1):
        v = r["engines"].get(e, {}).get(key)
        return "-" if not v else f"{v['median']:.{nd}f} [{v['min']:.{nd}f}-{v['max']:.{nd}f}] n={v['n']}"
    def tt(e):
        v = r["engines"].get(e)
        return "-" if not v else f"{v['total_s']['median']:.1f} / {v['completion_tokens']['median']:.0f}"
    q, o = r["engines"].get("qengine"), r["engines"].get("vllm-opt")
    ratio = f"x{q['decode_tok_s']['median'] / o['decode_tok_s']['median']:.2f}" if q and o else "-"
    seeds = "glouton" if r['temperature'] == 0 else "7001/7002/7003 (passe 1/2/3)"
    md.append(f"| {r['kind']} | {r['max_tokens']} | {r['temperature']} | {seeds} | " + " | ".join(f(e, 'decode_tok_s') for e in engs) + " | " +
              " | ".join(f(e, 'ttft_s', 2) for e in engs) + " | " + " | ".join(tt(e) for e in engs) + f" | {ratio} |")

# ---------------- concurrency
conc = jl(os.path.join(RAW, "conc.jsonl"))
cs = {}
for r in conc:
    cs.setdefault((r["temperature"], r["concurrency"]), {}).setdefault(r["engine"], []).append(r)
csum = []
for (t, c), by in sorted(cs.items()):
    row = {"temperature": t, "concurrency": c, "engines": {}}
    for e, rs in by.items():
        row["engines"][e] = {"aggregate_tok_s": med_rng([x["aggregate_tok_s"] for x in rs]), "per_request_tok_s": med_rng([x["mean_decode_tok_s_per_request"] for x in rs]),
                             "mean_ttft_s": med_rng([x["mean_ttft_s"] for x in rs]), "wall_s": med_rng([x["wall_s"] for x in rs]),
                             "total_tokens": med_rng([x["total_completion_tokens"] for x in rs]), "runs": len(rs)}
    csum.append(row)
json.dump(csum, open(os.path.join(OUT, "concurrency_summary.json"), "w"), indent=1)
md.append("\n### Concurrence (16 invites distinctes, 400 tokens max ; debit total / par requete en tok/s ; TTFT moyen s)\n")
md.append("| T | requetes simultanees | " + " | ".join(f"{ENG_NAME[e]}" for e in engs) + " | qengine / vLLM opt (total) |")
md.append("|" + "---|" * (3 + len(engs)))
for r in csum:
    cells = []
    for e in engs:
        v = r["engines"].get(e)
        cells.append("-" if not v else f"{v['aggregate_tok_s']['median']:.1f} total / {v['per_request_tok_s']['median']:.1f} par req / TTFT {v['mean_ttft_s']['median']:.2f} (n={v['aggregate_tok_s']['n']}, {v['total_tokens']['median']:.0f} tk)")
    q, o = r["engines"].get("qengine"), r["engines"].get("vllm-opt")
    ratio = f"x{q['aggregate_tok_s']['median'] / o['aggregate_tok_s']['median']:.2f}" if q and o else "-"
    md.append(f"| {r['temperature']} | {r['concurrency']} | " + " | ".join(cells) + f" | {ratio} |")

# ---------------- projects
runs = []
for p in sorted(glob.glob(os.path.join(RAW, "proj", "*", "*", "t*", "run.json"))):
    d = json.load(open(p, encoding="utf-8"))
    tr = int(os.path.basename(os.path.dirname(p))[1:])
    d["summary"]["trial"] = tr
    runs.append((p, d))
psum = []
for p, d in runs:
    s = d["summary"]
    psum.append({k: s.get(k) for k in ("engine", "project", "project_title", "trial", "seed", "success", "wall_seconds", "parallel_seconds", "completion_tokens",
                                        "prompt_tokens", "requests", "agent_rounds", "integration_rounds", "tokens_per_second_parallel_phase", "lines_written", "wall_clock_start_epoch")}
                | {"final_tests_passed": s["final_suite"]["passed"], "final_tests_failed": s["final_suite"]["failed"], "final_suite_ok": s["final_suite"]["ok"],
                   "smoke_ok": (s.get("integration_last") or {}).get("smoke_ok"),
                   "gpu_util_mean": {k: (round(stt.mean(x[k]["util"] for x in d["samples"] if x.get(k) and x[k]["util"] is not None and s["start"] <= x["t"] <= s["end"]), 1) if any(x.get(k) and s["start"] <= x["t"] <= s["end"] for x in d["samples"]) else None) for k in ("head", "worker")},
                   "gpu_power_mean_w": {k: (round(stt.mean(x[k]["power_w"] for x in d["samples"] if x.get(k) and x[k]["power_w"] is not None and s["start"] <= x["t"] <= s["end"]), 1) if any(x.get(k) and s["start"] <= x["t"] <= s["end"] for x in d["samples"]) else None) for k in ("head", "worker")}})
json.dump(scrub(psum), open(os.path.join(OUT, "projects_runs.json"), "w"), indent=1)
md.append("\n### Projets de bout en bout (4 agents simultanes, T=0,6, graines 101/202/303)\n")
md.append("| projet | moteur | essai | reussi | temps total s | tokens generes | tests (passes/echoues) | iterations agents + integration | s / 1000 tokens | tok/s phase parallele | GPU moyen tete/worker % | puissance moy. W |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in sorted(psum, key=lambda x: (x["project"], ENG_ORDER.index(x["engine"]) if x["engine"] in ENG_ORDER else 9, x["trial"])):
    if r["trial"] == 0:
        continue
    g, pw = r["gpu_util_mean"], r["gpu_power_mean_w"]
    md.append(f"| {r['project_title']} | {ENG_NAME.get(r['engine'], r['engine'])} | {r['trial']} | {'oui' if r['success'] else 'NON'} | {r['wall_seconds']} | {r['completion_tokens']} | {r['final_tests_passed']}/{r['final_tests_failed']} | {r['agent_rounds']} + {r['integration_rounds']} | {1000 * r['wall_seconds'] / max(1, r['completion_tokens']):.2f} | {r['tokens_per_second_parallel_phase']} | {g['head']}/{g['worker']} | {pw['head']}/{pw['worker']} |")
agg = {}
for r in psum:
    if r["trial"] == 0:
        continue
    agg.setdefault((r["project"], r["engine"]), []).append(r)
md.append("\n| projet | moteur | essais reussis | temps total median [min-max] s | tokens medians [min-max] | s / 1000 tokens median | tok/s phase parallele median [min-max] | tests passes (somme) |")
md.append("|---|---|---|---|---|---|---|---|")
pagg = []
for (pj, e), rs in sorted(agg.items(), key=lambda x: (x[0][0], ENG_ORDER.index(x[0][1]) if x[0][1] in ENG_ORDER else 9)):
    w = med_rng([x["wall_seconds"] for x in rs]); tk = med_rng([x["completion_tokens"] for x in rs]); tp = med_rng([x["tokens_per_second_parallel_phase"] for x in rs])
    sp = med_rng([1000 * x["wall_seconds"] / max(1, x["completion_tokens"]) for x in rs])
    pagg.append({"project": pj, "engine": e, "success": sum(1 for x in rs if x["success"]), "trials": len(rs), "wall_s": w, "tokens": tk, "s_per_1000_tokens": sp, "tok_s_parallel": tp, "tests_passed_sum": sum(x["final_tests_passed"] for x in rs)})
    md.append(f"| {rs[0]['project_title']} | {ENG_NAME.get(e, e)} | {sum(1 for x in rs if x['success'])}/{len(rs)} | {w['median']} [{w['min']}-{w['max']}] | {tk['median']:.0f} [{tk['min']:.0f}-{tk['max']:.0f}] | {sp['median']:.2f} | {tp['median']} [{tp['min']}-{tp['max']}] | {sum(x['final_tests_passed'] for x in rs)} |")
json.dump(pagg, open(os.path.join(OUT, "projects_summary.json"), "w"), indent=1)

# ---------------- replay captures
rep_dir = os.path.join(OUT, "replay"); os.makedirs(rep_dir, exist_ok=True)
for p, d in runs:
    s = d["summary"]
    if s["trial"] == 0:
        continue
    t0, t1 = s["start"], s["end"]
    agents = list(s["per_agent"].keys())
    # exact tokens over time: each reply's (time, chars) trace scaled to its exact token count
    def tokens_at(agent, t):
        tot = 0.0
        for r in d["replies"]:
            if r["agent"] != agent or r["t_start"] > t:
                continue
            if t >= r["t_end"]:
                tot += r["completion_tokens"]; continue
            ch = 0
            for tt, c in r["trace"]:
                if tt <= t:
                    ch = c
            tot += r["completion_tokens"] * ch / max(1, r["chars"])
        return int(round(tot))
    status_ev = sorted(d["events"], key=lambda e: e["t"])
    def status(agent, t):
        st = "idle"
        for e in status_ev:
            if e["agent"] != agent or e["t"] > t:
                continue
            k = e["kind"]
            if k == "start": st = "thinking"
            elif k == "reply": st = "testing"
            elif k == "wait": st = "waiting"
            elif k in ("tests_fail", "fail", "missing_files"): st = "fixing"
            elif k == "end": st = "done" if e.get("ok") else "failed"
            elif k == "all_pass": st = "done"
        for r in d["replies"]:
            if r["agent"] == agent and r["t_start"] <= t < r["t_end"]:
                st = "writing"
        return st
    frames = []
    samples = {round(x["t"]): x for x in d["samples"]}
    t = t0
    while t <= t1 + 0.01:
        g = samples.get(round(t)) or {}
        frames.append({"t": round(t - t0, 1), "agents": {a: {"tokens": tokens_at(a, t), "status": status(a, t)} for a in agents},
                       "gpu": {"node_a": g.get("head"), "node_b": g.get("worker")}, "active_agents": g.get("active_agents"),
                       "generating": g.get("generating")})
        t += 1.0
    ev = [{"t": round(e["t"] - t0, 2), "agent": e["agent"], "kind": e["kind"], **{k: v for k, v in e.items() if k in ("tokens", "round", "passed", "ok", "seconds", "tok_s")}} for e in d["events"]]
    out = {"engine": s["engine"], "engine_name": ENG_NAME.get(s["engine"], s["engine"]), "project": s["project"], "project_title": s["project_title"], "trial": s["trial"],
           "seed": s["seed"], "success": s["success"], "wall_seconds": s["wall_seconds"], "completion_tokens": s["completion_tokens"],
           "final_tests": {"passed": s["final_suite"]["passed"], "failed": s["final_suite"]["failed"]},
           "note": "t in seconds from the start of the build; agents.tokens = exact completion tokens, interpolated inside a reply from the streamed characters; gpu = nvidia-smi 1 s samples (util %, power W, temperature C, SM clock MHz) of the two machines; status: writing (streaming a reply), testing (running its tests), fixing, waiting (for a dependency), done, failed",
           "frames": frames, "events": ev, "smoke_output": (s.get("integration_last") or {}).get("smoke", "")}
    json.dump(scrub(out), open(os.path.join(rep_dir, f"{s['project']}_{s['engine']}_t{s['trial']}.json"), "w"))

# ---------------- fixed-seed project runs (seed = crc32(project/agent/round), 2 runs per engine)
fx = {}
for p in sorted(glob.glob(os.path.join(RAW, "projfix", "*", "*", "r*", "run.json"))):
    d = json.load(open(p, encoding="utf-8")); s = d["summary"]
    fx.setdefault((s["project"], s["engine"]), []).append((int(os.path.basename(os.path.dirname(p))[1:]), d))
md.append("\n### Projets, graines fixes par agent et par tour (2 executions par moteur)\n")
md.append("| projet | moteur | exec. | reussi | temps total s | tokens | s / 1000 tokens | tok/s phase parallele | tests passes/echoues | requetes | sorties identiques a l'exec. 1 |")
md.append("|---|---|---|---|---|---|---|---|---|---|---|")
fsum = []
for (pj, e), runs_ in sorted(fx.items(), key=lambda x: (x[0][0], ENG_ORDER.index(x[0][1]) if x[0][1] in ENG_ORDER else 9)):
    runs_.sort(key=lambda x: x[0])
    def seq(d):
        return [(r["agent"], r["seed"], r.get("text_sha1")) for r in sorted(d["replies"], key=lambda r: (r["agent"], r["t_start"]))]
    base = seq(runs_[0][1])
    for n, d in runs_:
        s = d["summary"]; sq = seq(d)
        same = sum(1 for a, b in zip(base, sq) if a == b)
        ident = "ref" if n == runs_[0][0] else f"{'oui' if sq == base else 'non'} ({same}/{max(len(base), len(sq))} reponses)"
        row = {"project": pj, "engine": e, "run": n, "success": s["success"], "wall_seconds": s["wall_seconds"], "completion_tokens": s["completion_tokens"],
               "s_per_1000_tokens": round(1000 * s["wall_seconds"] / max(1, s["completion_tokens"]), 2), "tok_s_parallel": s["tokens_per_second_parallel_phase"],
               "tests_passed": s["final_suite"]["passed"], "tests_failed": s["final_suite"]["failed"], "requests": s["requests"],
               "identical_to_run1": None if n == runs_[0][0] else sq == base, "same_replies": same, "replies": len(sq), "reply_sha1": sq}
        fsum.append(row)
        md.append(f"| {s['project_title']} | {ENG_NAME.get(e, e)} | {n} | {'oui' if s['success'] else 'NON'} | {s['wall_seconds']} | {s['completion_tokens']} | {row['s_per_1000_tokens']} | {row['tok_s_parallel']} | {row['tests_passed']}/{row['tests_failed']} | {row['requests']} | {ident} |")
json.dump(fsum, open(os.path.join(OUT, "projects_fixed_seed.json"), "w"), indent=1)

# ---------------- runs replaced because of the qengine cold start (kept, not in the medians)
cold = []
for p in sorted(glob.glob(os.path.join(RAW, "proj_cold", "*", "*", "t*", "run.json")) + sorted(glob.glob(os.path.join(RAW, "projfix_v1", "*", "*", "r*", "run.json")))):
    d = json.load(open(p, encoding="utf-8")); s = d["summary"]
    rs = sorted(d["replies"], key=lambda r: r["t_start"])[:4]
    cold.append({"set": "seeds 101/202/303" if "proj_cold" in p else "graines fixes, harnais v1", "project": s["project_title"], "engine": s["engine"],
                 "run": os.path.basename(os.path.dirname(p)), "wall_seconds": s["wall_seconds"], "completion_tokens": s["completion_tokens"],
                 "first_round_ttft_s": [round(r["t_first"] - r["t_start"], 1) for r in rs], "success": s["success"]})
json.dump(cold, open(os.path.join(OUT, "projects_excluded_runs.json"), "w"), indent=1)
md.append("\n### Executions ecartees (conservees dans les donnees brutes)\n")
md.append("| lot | projet | moteur | exec. | reussi | temps total s | tokens | TTFT 1er tour des 4 agents (s) |")
md.append("|---|---|---|---|---|---|---|---|")
for c in cold:
    md.append(f"| {c['set']} | {c['project']} | {ENG_NAME.get(c['engine'], c['engine'])} | {c['run']} | {'oui' if c['success'] else 'NON'} | {c['wall_seconds']} | {c['completion_tokens']} | {c['first_round_ttft_s']} |")

open(os.path.join(OUT, "tables.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
