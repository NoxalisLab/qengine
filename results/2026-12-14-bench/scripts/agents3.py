#!/usr/bin/env python3
"""Four agents build one project end to end through an OpenAI-compatible endpoint (derived from the 13/12 tasklite demo).

usage: agents2.py URL MODEL ENGINE_LABEL PROJECT OUTDIR SEED [TEMPERATURE]

Each agent owns one module of the project, writes it with its tests, runs its tests in a container without network,
reads the failures and fixes them (at most MAX_ROUNDS replies). Then an integration step runs the whole suite and a
smoke test of the real program (at most 4 rounds). Everything is timed and written to OUTDIR/run.json: events,
every streamed reply as a (time, characters) trace with its exact token count, and 1 s samples of the GPU of both
machines (nvidia-smi: utilization, power, temperature, SM clock) with the number of active agents.
Fixed-seed variant: seed of a request = crc32("<project>/<agent>/<round>") (SEED argument only labels the run); every reply text is hashed.
"""
import hashlib, json, os, re, subprocess, sys, threading, time, urllib.request, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from projects import PROJECTS

URL, MODEL, LABEL, PNAME, OUT, SEED = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3], sys.argv[4], os.path.abspath(sys.argv[5]), int(sys.argv[6])
TEMP = float(sys.argv[7]) if len(sys.argv) > 7 else 0.6
P = PROJECTS[PNAME]
AGENTS = P["agents"]
WORKER = os.environ.get("WORKER_SSH", "<host>@<ip>")
IMAGE = os.environ.get("SANDBOX_IMAGE", "vllm/vllm-openai:qwen4")
PYLIB = os.environ.get("PYLIB", os.path.expanduser("~/work/pub/pylib"))
MAX_ROUNDS, INT_ROUNDS = 6, 4
WALL_CAP = float(os.environ.get("WALL_CAP", "900"))  # same cap for every engine: no new request after this many seconds
PROJ = os.path.join(OUT, "project")
T0 = time.time()
LOCK = threading.Lock()
EVENTS, GPU, REPLIES = [], [], []
STATE = {}
T_BUILD = [None]
WARMUP_S = [None]

SYSTEM = """You are a senior Python engineer working in a team. Write complete, working files.
Output format, strictly: for every file, a line `=== FILE: <path> ===`, then the full file content, then a line `=== END ===`.
No markdown fences around the files, no partial files, no placeholders. Only the files you were asked for."""


def now():
    return round(time.time() - T0, 2)


def over_cap():
    return T_BUILD[0] is not None and now() - T_BUILD[0] > WALL_CAP


def event(agent, kind, **kw):
    with LOCK:
        EVENTS.append({"t": now(), "agent": agent, "kind": kind, **kw})
    print(f"[{now():7.1f}s] {agent:10s} {kind} {str(kw)[:200] if kw else ''}", flush=True)


def hseed(agent, rnd):
    return zlib.crc32(f"{PNAME}/{agent}/{rnd}".encode()) & 0x7fffffff


def chat(agent, messages, seed, max_tokens=7000):
    body = json.dumps({"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": TEMP,
                       "top_k": 20, "top_p": 0.95, "seed": seed,
                       "stream": True, "stream_options": {"include_usage": True},
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    text, usage, t_start, first = [], None, now(), None
    trace, chars, last_tr = [], 0, -1.0
    st = STATE[agent]
    prompt_sha = hashlib.sha1(json.dumps(messages, sort_keys=True).encode()).hexdigest()[:16]
    with LOCK:
        st["in_flight"] = True
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            if d.get("choices"):
                piece = (d["choices"][0].get("delta") or {}).get("content") or ""
                if piece:
                    t = now()
                    if first is None:
                        first = t
                    text.append(piece)
                    chars += len(piece)
                    with LOCK:
                        st["live_chars"] = chars
                    if t - last_tr >= 0.25:
                        trace.append([t, chars]); last_tr = t
    t_end = now()
    trace.append([t_end, chars])
    ct = (usage or {}).get("completion_tokens", 0)
    pt = (usage or {}).get("prompt_tokens", 0)
    with LOCK:
        st["tokens"] += ct
        st["prompt_tokens"] += pt
        st["live_chars"] = 0
        st["in_flight"] = False
        st["gen_time"] += t_end - t_start
        REPLIES.append({"agent": agent, "seed": seed, "t_start": t_start, "t_first": first, "t_end": t_end,
                        "completion_tokens": ct, "prompt_tokens": pt, "chars": chars, "prompt_sha1": prompt_sha, "text_sha1": hashlib.sha1("".join(text).encode()).hexdigest()[:16], "trace": trace})
    event(agent, "reply", tokens=ct, prompt_tokens=pt, seconds=round(t_end - t_start, 2),
          ttft=round((first or t_end) - t_start, 2), tok_s=round(ct / max(1e-6, t_end - (first or t_start)), 1))
    return "".join(text)


FILE_RE = re.compile(r"^=== FILE: (.+?) ===[ \t]*\n(.*?)^=== END ===", re.S | re.M)


def write_files(agent, reply, allowed):
    written = []
    for path, content in FILE_RE.findall(reply):
        path = path.strip().lstrip("./")
        if path not in allowed:
            continue
        content = re.sub(r"\A```[a-z]*\n", "", content)
        content = re.sub(r"\n```\s*\Z", "\n", content)
        full = os.path.join(PROJ, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)
        written.append(path)
    return written


def sandbox(cmd, timeout=180):
    """Run a command in the project directory, in a container without network."""
    full = ["docker", "run", "--rm", "--network", "none", "--memory", "2g", "--cpus", "2", "--cpuset-cpus", "0-3",
            "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONPATH=/pylib", "-v", PYLIB + ":/pylib:ro", "-v", PROJ + ":/w", "-w", "/w",
            "--entrypoint", "bash", IMAGE, "-c", cmd]
    try:
        p = subprocess.run(full, capture_output=True, text=True, timeout=timeout)
        out = p.stdout + p.stderr
        # timing-dependent text removed so that the feedback given to the model is reproducible
        out = re.sub(r"\bin \d+\.\d+s\b", "in N.NNs", out)
        out = re.sub(r"/tmp/pytest-of-[^/\s]+/pytest-\d+/", "/tmp/pytest/", out)
        out = re.sub(r"0x[0-9a-f]{6,}", "0xADDR", out)
        return p.returncode, out[-6000:]
    except subprocess.TimeoutExpired:
        return 124, "timeout after %d s (a test probably hangs: a process never shut down or a blocking call)" % timeout


DONE = {name: threading.Event() for name in AGENTS}
RESULT = {}
PYTEST = "timeout 150 python3 -m pytest -q -p no:cacheprovider -x %s 2>&1 | tail -60"


def tests_ok(rc, out):
    passed = re.search(r"(\d+) passed", out)
    return rc == 0 and passed and not re.search(r"\d+ (failed|error)", out), int(passed.group(1)) if passed else 0


def run_agent(idx, name):
    a = AGENTS[name]
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": P["spec"] + "\nYour part: " + a["task"] + "\nFiles to output: " + ", ".join(a["files"])}]
    ok, rounds, passed, why = False, 0, 0, "rounds"
    event(name, "start")
    for rounds in range(1, MAX_ROUNDS + 1):
        if over_cap():
            why = "wall_cap"; rounds -= 1; break
        reply = chat(name, msgs, hseed(name, rounds))
        written = write_files(name, reply, a["files"])
        msgs.append({"role": "assistant", "content": reply})
        missing = [f for f in a["files"] if not os.path.isfile(os.path.join(PROJ, f))]
        if missing:
            event(name, "missing_files", round=rounds, files=missing)
            msgs.append({"role": "user", "content": "These files are missing or not in the required format: " + ", ".join(missing) + ". Output them again, complete, in the required format."})
            continue
        for dep in a["deps"]:
            if not DONE[dep].is_set():
                event(name, "wait", dep=dep)
                with LOCK:
                    STATE[name]["waiting"] = True
                DONE[dep].wait()
                with LOCK:
                    STATE[name]["waiting"] = False
        rc, out = sandbox(PYTEST % a["test"])
        good, passed = tests_ok(rc, out)
        if good:
            ok = True
            event(name, "tests_pass", round=rounds, passed=passed, files=written)
            break
        event(name, "tests_fail", round=rounds, tail=out[-300:])
        msgs.append({"role": "user", "content": "The tests do not pass. Output of pytest:\n\n" + out[-4000:] + "\n\nFix the problem and output the corrected files, complete, in the required format (only the files that change)."})
    RESULT[name] = {"ok": ok, "rounds": rounds, "tests_passed": passed, "stop": "tests_pass" if ok else why}
    with LOCK:
        STATE[name]["status"] = "done" if ok else "failed"
        STATE[name]["end"] = now()
    DONE[name].set()
    event(name, "end", ok=ok, rounds=rounds)


def integrate():
    name = "integrate"
    event(name, "start")
    files = sorted(f for a in AGENTS.values() for f in a["files"])
    want = P["want"]
    msgs, last = None, {}
    for rounds in range(1, INT_ROUNDS + 1):
        rc1, out1 = sandbox(PYTEST.replace("-x %s", "") % ())
        rc2, out2 = sandbox(P["smoke"] + " 2>&1 | tail -60", timeout=120)
        good, passed = tests_ok(rc1, out1)
        smoke_ok = all(w in out2 for w in want)
        last = {"round": rounds, "suite_ok": bool(good), "tests_passed": passed, "smoke_ok": smoke_ok,
                "pytest_tail": out1[-400:], "smoke": out2[-1200:]}
        if good and smoke_ok:
            event(name, "all_pass", round=rounds, passed=passed)
            return True, rounds, last
        event(name, "fail", round=rounds, passed=passed, suite_ok=bool(good), smoke_ok=smoke_ok, smoke=out2[-300:])
        if rounds == INT_ROUNDS or over_cap():
            break
        if msgs is None:
            src = "".join("=== FILE: %s ===\n%s\n=== END ===\n" % (f, open(os.path.join(PROJ, f), encoding="utf-8").read())
                          for f in files if os.path.isfile(os.path.join(PROJ, f)))
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": P["spec"] + "\nThe modules were written by four engineers. Current files:\n\n" + src}]
        msgs.append({"role": "user", "content": "Integration check. Full test suite:\n\n" + out1[-3000:] + "\n\nSmoke test of the real program (expected in its output: " + " | ".join(want) + "):\n\n" + out2[-2500:] + "\n\nFix what is wrong and output only the files that change, complete, in the required format."})
        reply = chat(name, msgs, hseed(name, rounds), 9000)
        write_files(name, reply, files)
        msgs.append({"role": "assistant", "content": reply})
    return False, last.get("round", 0), last


def gpu_sampler(stop):
    q = "nvidia-smi --query-gpu=utilization.gpu,power.draw,temperature.gpu,clocks.sm --format=csv,noheader,nounits -lms 1000"
    procs = {"head": subprocess.Popen(q.split(), stdout=subprocess.PIPE, text=True),
             "worker": subprocess.Popen(["ssh", "-o", "BatchMode=yes", WORKER, q + " & p=$!; echo PID $p; wait"], stdout=subprocess.PIPE, text=True)}
    last = {"head": None, "worker": None}
    rpid = [None]

    def num(x):
        try:
            return float(x)
        except ValueError:
            return None

    def rd(k):
        for line in procs[k].stdout:
            if line.startswith("PID "):
                rpid[0] = line.split()[1]; continue
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 4:
                last[k] = {"util": num(p[0]), "power_w": num(p[1]), "temp_c": num(p[2]), "sm_mhz": num(p[3])}
    for k in procs:
        threading.Thread(target=rd, args=(k,), daemon=True).start()
    while not stop.is_set():
        time.sleep(1)
        with LOCK:
            GPU.append({"t": now(), "head": last["head"], "worker": last["worker"],
                        "active_agents": sum(1 for s in STATE.values() if s["status"] == "running"),
                        "generating": sum(1 for s in STATE.values() if s["in_flight"]),
                        "tokens_done": sum(s["tokens"] for s in STATE.values()),
                        "live_chars": {k: s["live_chars"] for k, s in STATE.items() if s["in_flight"]}})
    for p in procs.values():
        p.terminate()
    if rpid[0]:
        subprocess.run(["ssh", "-o", "BatchMode=yes", WORKER, "kill " + rpid[0]], capture_output=True)


def main():
    pkg = P["package"]
    os.makedirs(os.path.join(PROJ, pkg), exist_ok=True)
    os.makedirs(os.path.join(PROJ, "tests"), exist_ok=True)
    open(os.path.join(PROJ, pkg, "__init__.py"), "w").close()
    for path, content in P["files"].items():
        full = os.path.join(PROJ, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        open(full, "w", encoding="utf-8").write(content)
    for n in list(AGENTS) + ["integrate"]:
        STATE[n] = {"status": "idle", "tokens": 0, "prompt_tokens": 0, "live_chars": 0, "in_flight": False, "waiting": False, "gen_time": 0.0, "end": None}
    stop = threading.Event()
    threading.Thread(target=gpu_sampler, args=(stop,), daemon=True).start()
    # untimed warm-up, identical for every engine: 4 concurrent requests with a ~1500-token neutral prompt
    # (not the project text, so that no prefix of the real prompts is cached), 8 tokens each
    import concurrent.futures as _cf
    def _warm(i):
        body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": ("Warm-up %d. " % i) + "The quick brown fox jumps over the lazy dog. " * 150 + "Reply with OK."}],
                           "max_tokens": 8, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode()
        urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=600).read()
    _w0 = time.time()
    with _cf.ThreadPoolExecutor(4) as _ex:
        list(_ex.map(_warm, range(4)))
    WARMUP_S[0] = round(time.time() - _w0, 2)
    print("warm-up %.1f s" % WARMUP_S[0], flush=True)
    time.sleep(3)  # a few idle samples first
    T_BUILD[0] = t_build = now()
    wall_clock_start = time.time()
    threads = []
    for i, n in enumerate(AGENTS):
        STATE[n]["status"] = "running"
        th = threading.Thread(target=run_agent, args=(i, n))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    t_parallel = now()
    STATE["integrate"]["status"] = "running"
    ok, int_rounds, last = integrate()
    STATE["integrate"]["status"] = "done" if ok else "failed"
    STATE["integrate"]["end"] = now()
    t_end = now()
    time.sleep(3)
    stop.set()
    time.sleep(1.5)
    total = sum(s["tokens"] for s in STATE.values())
    loc = 0
    for root, _, fs in os.walk(PROJ):
        for f in fs:
            if f.endswith((".py", ".md", ".json")):
                loc += sum(1 for _ in open(os.path.join(root, f), encoding="utf-8", errors="replace"))
    # independent final check: whole suite once more, no fixing
    rc, out = sandbox("timeout 170 python3 -m pytest -q -p no:cacheprovider 2>&1 | tail -15")
    fgood, fpassed = tests_ok(rc, out)
    ffailed = re.search(r"(\d+) failed", out)
    summary = {"engine": LABEL, "endpoint_model": MODEL, "project": PNAME, "project_title": P["title"], "seed": SEED, "seed_mode": "crc32(project/agent/round)", "harness": "agents3 v2 (normalized pytest timings)",
               "warmup_s": WARMUP_S[0], "temperature": TEMP, "top_k": 20, "top_p": 0.95, "agents": len(AGENTS), "wall_cap_s": WALL_CAP,
               "success": bool(ok), "wall_clock_start_epoch": round(wall_clock_start, 2),
               "start": t_build, "parallel_end": t_parallel, "end": t_end, "wall_seconds": round(t_end - t_build, 1),
               "parallel_seconds": round(t_parallel - t_build, 1), "completion_tokens": total,
               "prompt_tokens": sum(s["prompt_tokens"] for s in STATE.values()), "requests": len(REPLIES),
               "agent_rounds": sum(r["rounds"] for r in RESULT.values()), "integration_rounds": int_rounds,
               "tokens_per_second_parallel_phase": round(sum(STATE[n]["tokens"] for n in AGENTS) / max(1e-6, t_parallel - t_build), 1),
               "lines_written": loc,
               "final_suite": {"ok": bool(fgood), "passed": fpassed, "failed": int(ffailed.group(1)) if ffailed else 0, "tail": out[-500:]},
               "integration_last": last,
               "per_agent": {n: {**RESULT.get(n, {}), "tokens": STATE[n]["tokens"], "end": STATE[n]["end"]} for n in STATE}}
    json.dump({"summary": summary, "events": EVENTS, "replies": REPLIES, "samples": GPU}, open(os.path.join(OUT, "run.json"), "w"))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("integration_last",)}, indent=1)[:3000])
    print("AGENTSDONE")


main()
