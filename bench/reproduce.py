#!/usr/bin/env python3
"""Re-measure the published table on a running qengine service and write one results file.

  reproduce.py [--conf ../package/qengine.conf] [--out results.json] [--full]
               [--agents-runs N --sandbox-image IMAGE [--pylib DIR]]
               [--fidelity-scores score.txt --fidelity-reference cap_fp32.json]
               [--skip-speed] [--skip-outputs] [--outputs-dir DIR] [--published SET]

Run on the head, with the service started by package/start.sh. It neither starts nor stops anything.
Steps:
  1. description of both machines, engine commit, sha256 of the binary on each node and of the
     draft-head file, every QE_* setting in use;
  2. speed, twice (speed.py):
       a. the published method (one prose and one code prompt, two runs each, four streams of the
          same prompt), to compare with the published figures as they were obtained. The four-stream
          figure at temperature 0 is printed but flagged: identical prompts give identical
          sequences, it is not a figure for four independent streams;
       b. the sound method: distinct held-out prompts, median and inter-quartile range, concurrency
          sweep 1, 2, 4, 8, time to first token, multi-turn. By default 10 prompts per category and
          500-token runs; --full runs all 30 prompts and the 4000-token runs (several hours);
  3. outputs: 24 greedy and 24 seeded generations with their token ids, and one digest of each
     (outputs.py); kept in --outputs-dir so that two builds can be compared with `outputs.py diff`;
  4. optional, --agents-runs N: the four-agent build, N times (agents.py; the published row is 5 runs);
  5. optional, --fidelity-*: the comparison of `qengine score` lines with the FP32 capture
     (fidelity.py compare). Scoring needs the service stopped, so it is a separate step done before
     or after (bench/README.md); this runner only folds its result into the file.
The file holds every raw measurement, the published figures (published.json) and what was skipped.
Speeds depend on the draft head: with DRAFT_HEAD empty the result is not comparable to the table.
To measure another engine with the same code, run speed.py against it (bench/README.md).
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import tempfile

import common
import outputs
import speed

HERE = os.path.dirname(os.path.abspath(__file__))


def rng(v):
    return "%.1f-%.1f" % (min(v), max(v))


def agents_runs(n, url, model, image, pylib, worker, key, workdir, log):
    rows = []
    for i in range(n):
        out = os.path.join(workdir, "agents_%d" % (i + 1))
        cmd = [sys.executable, os.path.join(HERE, "agents.py"), "--url", url, "--model", model, "--out", out,
               "--temperature", "0.6", "--sandbox-image", image]
        if pylib:
            cmd += ["--pylib", pylib]
        if worker:
            cmd += ["--worker-ssh", worker]
        if key:
            cmd += ["--key", key]
        log(f"four-agent build {i + 1}/{n} ...")
        with open(os.path.join(workdir, "agents_%d.log" % (i + 1)), "w", encoding="utf-8") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
        run = os.path.join(out, "run.json")
        if not os.path.isfile(run):
            rows.append({"run": i + 1, "error": "no run.json (exit status %d)" % rc})
            continue
        d = json.load(open(run, encoding="utf-8"))
        s = d["summary"]
        # first reply of each agent: the four write at the same time until the shortest one ends
        first = {}
        for e in d["events"]:
            if e["kind"] == "reply" and e["agent"] not in first and e["agent"] != "integrate":
                first[e["agent"]] = round(e["tokens"] / max(1e-6, e["seconds"] - e["ttft"]), 1)
        rows.append({"run": i + 1, "success": s["success"], "wall_seconds": s["wall_seconds"], "tests_passed": s["tests_passed"],
                     "completion_tokens": s["completion_tokens"], "first_reply_tok_s_per_agent": first, "run_json": run})
        log(f"  success {s['success']}, wall {s['wall_seconds']} s, first replies {first}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conf", default=common.DEFAULT_CONF, help="site configuration (default: package/qengine.conf)")
    ap.add_argument("--url", help="base URL of the service (default: from the configuration)")
    ap.add_argument("--model", help="served model name (default: SERVED_NAME of the configuration)")
    ap.add_argument("--key", help="bearer key (default: API_KEY_FILE of the configuration)")
    ap.add_argument("--out", help="results file (default: reproduce-<UTC date>.json in the current directory)")
    ap.add_argument("--outputs-dir", help="directory for q_greedy.json, q_seeded.json and the agents' runs (default: a new temporary directory)")
    ap.add_argument("--skip-speed", action="store_true")
    ap.add_argument("--full", action="store_true", help="speed: all 30 prompts per category and the 4000-token runs")
    ap.add_argument("--skip-outputs", action="store_true")
    ap.add_argument("--agents-runs", type=int, default=0, help="four-agent builds to run (default 0: skipped)")
    ap.add_argument("--sandbox-image", help="docker image the agents' tests run in (required with --agents-runs)")
    ap.add_argument("--pylib", default="", help="directory holding pytest for the sandbox, if the image has none")
    ap.add_argument("--fidelity-scores", help="output of offline_tp2.sh score")
    ap.add_argument("--fidelity-reference", help="FP32 capture (fidelity/hf_reference.py capture)")
    ap.add_argument("--published", help="row set of published.json to print next to the measurements (default: the first)")
    a = ap.parse_args()
    if a.agents_runs and not a.sandbox_image:
        ap.error("--agents-runs needs --sandbox-image")
    if bool(a.fidelity_scores) != bool(a.fidelity_reference):
        ap.error("--fidelity-scores and --fidelity-reference go together")

    conf = common.load_conf(a.conf)
    if not conf and not (a.url and a.model):
        sys.exit(f"no configuration at {a.conf}: give --conf, or --url and --model (the machine description is then partial)")
    url = (a.url or common.conf_url(conf)).rstrip("/")
    model = a.model or conf.get("SERVED_NAME", "qengine")
    key = common.read_key(conf, a.key)
    now = datetime.datetime.now(datetime.timezone.utc)
    out_path = a.out or "reproduce-%s.json" % now.strftime("%Y%m%dT%H%MZ")
    workdir = a.outputs_dir or tempfile.mkdtemp(prefix="qengine-reproduce-")
    os.makedirs(workdir, exist_ok=True)
    log = lambda *x: print(*x, flush=True)

    try:
        health = common.get(url + "/health", key)
        models = common.get(url + "/v1/models", key)
    except Exception as e:  # noqa: BLE001 - any failure here means the same thing to the user
        sys.exit(f"the service does not answer at {url} ({e}): start it with package/start.sh")

    published = json.load(open(os.path.join(HERE, "published.json"), encoding="utf-8"))
    pset = a.published or next(iter(published["sets"]))
    if pset not in published["sets"]:
        sys.exit(f"published.json has no set {pset!r} (sets: {', '.join(published['sets'])})")
    pub = published["sets"][pset]

    worker = conf.get("WORKER_SSH") or None
    res = {
        "date_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "engine": common.git_commit(),
        "service": {"model_name": model, "health": health,
                    "max_model_len": (models.get("data") or [{}])[0].get("max_model_len"),
                    "settings": (speed.engine_record(a.conf) or {}).get("settings"), "cpus": conf.get("CPUS"),
                    "draft_head": "set" if conf.get("DRAFT_HEAD") else "checkpoint's own MTP head (speeds not comparable to the published table)"},
        "machines": {
            "head": common.describe_node(None, conf.get("IFNAME"), conf.get("QE_DIR"), conf.get("DRAFT_HEAD")),
            "worker": common.describe_node(worker, conf.get("IFNAME"), conf.get("WORKER_QE_DIR"), conf.get("WORKER_DRAFT_HEAD")) if worker else None,
        },
        "published": {"set": pset, **pub},
        "skipped": [],
    }
    hb = res["machines"]["head"].get("binary_sha256")
    wb = (res["machines"]["worker"] or {}).get("binary_sha256")
    res["engine"]["binary_sha256"] = hb
    res["engine"]["same_binary_on_both_nodes"] = bool(hb) and hb == wb
    built = (res["machines"]["head"].get("build_info") or {}).get("commit")
    res["engine"]["binary_built_from_commit"] = built
    log(f"engine commit {res['engine']['commit']} (binary built from {built}), binary sha256 {hb}")
    if built and res["engine"]["commit"] and built != res["engine"]["commit"]:
        log("WARNING: the installed binary was built from another commit than this checkout")

    table = []
    if a.skip_speed:
        res["skipped"].append("speed")
    else:
        argv = ["--url", url, "--model", model, "--conf", a.conf, "--legacy"]
        argv += [] if a.full else ["--limit", "10", "--max-tokens", "500"]
        c = speed.configure(speed.parser().parse_args(argv))
        c.key = key
        log("== speed" + ("" if a.full else " (10 prompts per category, 500 tokens; --full for the complete run)"))
        res["speed"] = sp = speed.run(c, log)
        for leg in sp["legacy"]:
            tag = "T0" if leg["temperature"] == 0 else "T06"
            t = leg["temperature"]
            for cat in ("prose", "code"):
                table.append((f"{cat.capitalize()}, 1 stream, temperature {t:g} (published method)", rng(leg["single_stream"][cat]["tok_s_range"]), pub.get(f"{cat}_1_{tag}")))
            same = leg["same_prompt_streams"]
            table.append((f"4 streams, same prompt, temperature {t:g}" + ("" if t > 0 else " [void: identical streams]"),
                          "%.1f" % same["aggregate_tok_s"], pub.get(f"four_streams_{tag}")))
        for row in sp.get("single", []):
            q = row["decode_tok_s"]
            if q.get("n"):
                table.append((f"{row['category']}, 1 stream, T={row['temperature']:g}, {row['max_tokens']} tok: median (IQR)",
                              "%.1f (%.1f-%.1f)" % (q["median"], q["q1"], q["q3"]), None))
        for row in sp.get("sweep", []):
            table.append((f"{row['concurrency']} distinct streams, T={row['temperature']:g}: total tok/s", "%.1f" % row["aggregate_tok_s"], None))

    if a.skip_outputs:
        res["skipped"].append("outputs")
    else:
        log("== outputs: 24 greedy, 24 seeded")
        res["outputs"] = {}
        for name, fn in (("greedy", outputs.greedy), ("seeded", outputs.seeded)):
            try:
                rows = fn(url, model, key)
            except RuntimeError as e:   # a server without "return_token_ids"
                res["outputs"] = {"error": str(e)}
                res["skipped"].append("outputs (no token ids from the server)")
                log("  skipped: " + str(e))
                break
            path = os.path.join(workdir, f"q_{name}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(rows, f)
            res["outputs"][name] = {**outputs.summary(rows), "file": path}
            log(f"  {name}: {res['outputs'][name]['tokens']} tokens, ids sha256 {res['outputs'][name]['ids_sha256']}")
        if "greedy" in res["outputs"]:
            # greedy twice: the same service must give the same tokens again
            again = outputs.summary(outputs.greedy(url, model, key))
            res["outputs"]["greedy_repeat_identical"] = again["ids_sha256"] == res["outputs"]["greedy"]["ids_sha256"]
            table.append(("Greedy outputs identical on a second pass", str(res["outputs"]["greedy_repeat_identical"]), pub.get("outputs")))

    if a.agents_runs:
        log("== four-agent build")
        rows = agents_runs(a.agents_runs, url, model, a.sandbox_image, a.pylib, worker, key, workdir, log)
        res["four_agent_build"] = {"temperature": 0.6, "runs": rows}
        walls = sorted(r["wall_seconds"] for r in rows if "wall_seconds" in r)
        table.append(("4-agent build, wall time (s)", " / ".join("%.0f" % w for w in walls) or "failed",
                      " / ".join("%.0f" % w for w in pub.get("four_agent_build_wall_s", [])) or None))
        table.append(("4-agent build, working project", "%d of %d" % (sum(1 for r in rows if r.get("success")), len(rows)), pub.get("four_agent_build_success")))
    else:
        res["skipped"].append("four_agent_build")

    if a.fidelity_scores:
        sys.path.insert(0, os.path.join(HERE, "fidelity"))
        import fidelity
        log("== fidelity against the FP32 reference")
        rep = fidelity.compare(a.fidelity_reference, a.fidelity_scores, 1698, log)
        res["fidelity_vs_fp32"] = rep
        if "ALL" in rep:
            m = rep["ALL"]
            pf = pub.get("fidelity_vs_fp32")
            table.append(("Fidelity vs FP32: top-1 agreement / decisive / mean |dlp|",
                          "%.2f %% / %d / %.4f" % (m["top1_agree_pct"], m["decisive"], m["mean_abs_dlp"]),
                          "%.2f %% / %d / %.4f" % (pf["top1_agree_pct"], pf["decisive"], pf["mean_abs_dlp"]) if isinstance(pf, dict) else pf))
    else:
        res["skipped"].append("fidelity_vs_fp32")

    res["table"] = [{"row": r, "measured": m, "published_%s" % pset: p if p is not None else "no published figure"} for r, m, p in table]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    log("")
    log(f"{'':66s} {'measured':>22s}   published ({pset})")
    for r, m, p in table:
        log(f"{r:66s} {m:>22s}   {p if p is not None else 'no published figure'}")
    if res["skipped"]:
        log("skipped: " + ", ".join(res["skipped"]))
    log(f"wrote {out_path}; raw outputs in {workdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
