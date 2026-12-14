#!/usr/bin/env python3
"""Four agents build one small project end to end through an OpenAI-compatible endpoint.

  agents.py --url URL --model NAME --out OUTDIR --sandbox-image IMAGE [--temperature 0.6]
            [--pylib DIR] [--worker-ssh USER@HOST] [--key KEY]

Each agent owns one module of `tasklite` (storage, HTTP API, CLI, web page), writes it with its tests,
runs the tests in a container without network, reads the failures and fixes them. A last step runs the
whole test suite and a live smoke test (server + CLI). Everything is timed and recorded in OUTDIR/run.json:
per-agent token counts over time and the GPU load of the machines.

The generated code runs only inside `docker run --network none` containers of --sandbox-image, which
must provide bash, python3 (3.12 or later) and pytest. If the image has no pytest, install it once in
a directory (`python3 -m pip install --target DIR pytest`, with the image's Python version) and pass
--pylib DIR: it is mounted read-only and put on PYTHONPATH. --worker-ssh adds the second machine's GPU
load to the record (nvidia-smi over SSH); without it only the local GPU is sampled.

This is a demonstration of four concurrent code streams doing real work, not a speed benchmark: at
temperature 0.6 the agents never write the same code twice, and the wall time follows the number of
correction rounds (published qengine runs: 119 to 678 s for the same task).
"""
import argparse, json, os, re, subprocess, sys, threading, time, urllib.request

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--url", required=True)
_ap.add_argument("--model", required=True)
_ap.add_argument("--out", required=True, help="output directory (run.json and the generated project)")
_ap.add_argument("--temperature", type=float, default=0.6)
_ap.add_argument("--sandbox-image", required=True, help="docker image the generated tests run in (no network)")
_ap.add_argument("--pylib", default="", help="directory holding pytest, mounted on PYTHONPATH in the sandbox")
_ap.add_argument("--worker-ssh", default="", help="user@host of the second machine, to record its GPU load")
_ap.add_argument("--key", default="", help="bearer key, if the server requires one")
_a = _ap.parse_args()
URL, MODEL, OUT, TEMP = _a.url.rstrip("/"), _a.model, os.path.abspath(_a.out), _a.temperature
WORKER, IMAGE, PYLIB, KEY = _a.worker_ssh, _a.sandbox_image, os.path.abspath(_a.pylib) if _a.pylib else "", _a.key
MAX_ROUNDS = 6
PROJ = os.path.join(OUT, "project")
T0 = time.time()
LOCK = threading.Lock()
EVENTS, GPU = [], []
STATE = {}


def now():
    return round(time.time() - T0, 2)


def event(agent, kind, **kw):
    with LOCK:
        EVENTS.append({"t": now(), "agent": agent, "kind": kind, **kw})
    print(f"[{now():7.1f}s] {agent:10s} {kind} {kw if kw else ''}", flush=True)


SPEC = """Project `tasklite`: a small task manager. Python 3 (3.12 or later), standard library only (pytest for tests).

Shared contract (do not change it; other engineers write the other modules against it):

tasklite/storage.py
  class Storage(path=":memory:")   # sqlite3, connection opened with check_same_thread=False, a threading.Lock around every access
    add(title, priority=2, tags=None) -> dict      # ValueError if title is empty/blank or priority not in 1..3
    get(task_id) -> dict | None
    list(done=None, tag=None) -> list[dict]        # filter by done (bool) and/or tag; ordered by priority, then id
    update(task_id, **fields) -> dict | None       # fields among title, priority, done, tags; same validation as add; None if unknown id
    delete(task_id) -> bool
    stats() -> {"total": int, "done": int, "open": int}
  A task is {"id": int, "title": str, "priority": int, "done": bool, "tags": list[str], "created": str (ISO 8601)}.

tasklite/api.py
  make_server(storage, host="127.0.0.1", port=0) -> http.server.ThreadingHTTPServer   # port 0 = any free port; not started
  JSON routes: GET /tasks (optional query done=true|false and tag=NAME) -> 200 list
               POST /tasks {"title", "priority"?, "tags"?} -> 201 task, 400 {"error": ...} on invalid input or invalid JSON
               GET /tasks/<id> -> 200 task or 404 {"error": ...}
               PATCH /tasks/<id> {fields} -> 200 task, 400, 404
               DELETE /tasks/<id> -> 204 (empty body) or 404
               GET /stats -> 200 stats
               GET / -> 200 text/html, the file tasklite/static/index.html
  The handler must not print request logs. main(argv=None): argparse --db (default tasks.db), --host, --port (default 8080); serves forever.
  `python -m tasklite.api` must call main().

tasklite/cli.py
  main(argv=None) -> int      # exit code; talks to the API with urllib; option --url (default http://127.0.0.1:8080)
  commands: add TITLE [--priority N] [--tag T ...]   prints "added #<id>"
            list [--open | --done] [--tag T]          prints one line per task: "#<id> [x] P<priority> <title>" ("[ ]" when not done)
            done ID                                   prints "done #<id>"
            rm ID                                     prints "removed #<id>"
            stats                                     prints "total=<n> done=<n> open=<n>"
  On an HTTP error or unreachable server: print "error: <reason>" on stderr and return 1.
  `python -m tasklite.cli` must call sys.exit(main()).

tasklite/static/index.html
  One self-contained page (inline CSS and JS, no external resource) using fetch on the routes above:
  a form with id "new-task" (input id "title", select id "priority", button), a list with id "tasks" where each
  task can be ticked done and deleted, a filter with id "filter" (all / open / done) and a counter with id "stats".
"""

AGENTS = {
    "storage": {
        "files": ["tasklite/storage.py", "tests/test_storage.py"], "deps": [],
        "test": "tests/test_storage.py",
        "task": "Write tasklite/storage.py and tests/test_storage.py (at least 10 tests: validation, ordering, filters, update, delete, stats, persistence in a file under tmp_path).",
    },
    "api": {
        "files": ["tasklite/api.py", "tests/test_api.py"], "deps": ["storage"],
        "test": "tests/test_api.py",
        "task": "Write tasklite/api.py and tests/test_api.py. The tests start make_server(Storage()) on port 0 in a daemon thread and call it with urllib (at least 10 tests: every route, the 400 and 404 cases, the query filters). storage.py is written by a colleague following the contract; import it, do not rewrite it.",
    },
    "cli": {
        "files": ["tasklite/cli.py", "tests/test_cli.py"], "deps": ["storage", "api"],
        "test": "tests/test_cli.py",
        "task": "Write tasklite/cli.py and tests/test_cli.py. The tests start the real API (make_server(Storage()) on port 0, daemon thread), call main([...,'--url', url]) and check the printed lines with capsys (at least 8 tests, including the error path with an unreachable URL). storage.py and api.py are written by colleagues following the contract; import them, do not rewrite them.",
    },
    "web": {
        "files": ["tasklite/static/index.html", "README.md", "tests/test_static.py"], "deps": [],
        "test": "tests/test_static.py",
        "task": "Write tasklite/static/index.html, README.md (what it is, how to run the server, the CLI and the tests, the routes) and tests/test_static.py, which parses the page with html.parser and checks the required ids, that no external resource is referenced (no http:// or https:// in src/href) and that the script calls /tasks and /stats.",
    },
}

SYSTEM = """You are a senior Python engineer working in a team. Write complete, working files.
Output format, strictly: for every file, a line `=== FILE: <path> ===`, then the full file content, then a line `=== END ===`.
No markdown fences around the files, no partial files, no placeholders. Only the files you were asked for."""


def chat(agent, messages, max_tokens=7000):
    body = json.dumps({"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": TEMP,
                       "stream": True, "stream_options": {"include_usage": True},
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    hdr = {"Content-Type": "application/json"}
    if KEY:
        hdr["Authorization"] = "Bearer " + KEY
    req = urllib.request.Request(URL + "/v1/chat/completions", body, hdr)
    text, usage, t_start, first = [], None, time.time(), None
    st = STATE[agent]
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
                    if first is None:
                        first = time.time()
                    text.append(piece)
                    with LOCK:
                        st["live"] += 1  # streamed pieces, replaced by the exact count at the end of the call
    ct = (usage or {}).get("completion_tokens", 0)
    pt = (usage or {}).get("prompt_tokens", 0)
    with LOCK:
        st["tokens"] += ct
        st["prompt_tokens"] += pt
        st["live"] = 0
        st["gen_time"] += time.time() - t_start
    event(agent, "reply", tokens=ct, prompt_tokens=pt, seconds=round(time.time() - t_start, 2),
          ttft=round((first or time.time()) - t_start, 2))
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
    # cores 0-3: away from the cores the engine is pinned to (5-9,15-19 on GB10)
    name = "agents-sandbox-%d-%d" % (os.getpid(), threading.get_ident())
    full = ["docker", "run", "--rm", "--name", name, "--network", "none", "--memory", "2g", "--cpus", "2", "--cpuset-cpus", "0-3",
            "-e", "PYTHONDONTWRITEBYTECODE=1"]
    if PYLIB:
        full += ["-e", "PYTHONPATH=/pylib", "-v", PYLIB + ":/pylib:ro"]
    full += ["-v", PROJ + ":/w", "-w", "/w", "--entrypoint", "bash", IMAGE, "-c", "set -o pipefail; " + cmd]
    try:
        p = subprocess.run(full, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr)[-6000:]
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)  # do not leave the sandbox running
        return 124, "timeout after %d s (a test probably hangs: a server never shut down or a blocking call)" % timeout


DONE = {name: threading.Event() for name in AGENTS}
RESULT = {}


def run_agent(name):
    a = AGENTS[name]
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": SPEC + "\nYour part: " + a["task"] + "\nFiles to output: " + ", ".join(a["files"])}]
    ok, rounds = False, 0
    event(name, "start")
    for rounds in range(1, MAX_ROUNDS + 1):
        reply = chat(name, msgs)
        written = write_files(name, reply, a["files"])
        msgs.append({"role": "assistant", "content": reply})
        missing = [f for f in a["files"] if not os.path.isfile(os.path.join(PROJ, f))]
        if missing:
            event(name, "missing_files", files=missing)
            msgs.append({"role": "user", "content": "These files are missing or not in the required format: " + ", ".join(missing) + ". Output them again, complete, in the required format."})
            continue
        for dep in a["deps"]:
            if not DONE[dep].is_set():
                event(name, "wait", dep=dep)
                DONE[dep].wait()
        rc, out = sandbox("timeout 150 python3 -m pytest -q -x " + a["test"] + " 2>&1 | tail -60")
        passed = re.search(r"(\d+) passed", out)
        if rc == 0 and passed and "failed" not in out and "error" not in out.lower().split("passed")[-1]:
            ok = True
            event(name, "tests_pass", round=rounds, passed=int(passed.group(1)), files=written)
            break
        event(name, "tests_fail", round=rounds, tail=out[-300:])
        msgs.append({"role": "user", "content": "The tests do not pass. Output of pytest:\n\n" + out[-4000:] + "\n\nFix the problem and output the corrected files, complete, in the required format (only the files that change)."})
    RESULT[name] = {"ok": ok, "rounds": rounds}
    with LOCK:
        STATE[name]["status"] = "done" if ok else "failed"
        STATE[name]["end"] = now()
    DONE[name].set()
    event(name, "end", ok=ok, rounds=rounds)


SMOKE = r"""
set -e
python3 -m tasklite.api --db /tmp/t.db --port 8080 & SRV=$!
for i in $(seq 1 50); do python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/stats')" 2>/dev/null && break; sleep 0.2; done
python3 -m tasklite.cli add "write the report" --priority 1 --tag work
python3 -m tasklite.cli add "buy bread" --priority 3
python3 -m tasklite.cli done 1
python3 -m tasklite.cli list
python3 -m tasklite.cli stats
python3 -c "import urllib.request;b=urllib.request.urlopen('http://127.0.0.1:8080/').read().decode();assert 'id=\"tasks\"' in b or \"id='tasks'\" in b;print('page ok', len(b), 'bytes')"
kill $SRV
"""


def integrate():
    name = "integrate"
    event(name, "start")
    files = sorted(f for a in AGENTS.values() for f in a["files"])
    msgs = None
    for rounds in range(1, 5):
        rc1, out1 = sandbox("timeout 170 python3 -m pytest -q 2>&1 | tail -60")
        rc2, out2 = sandbox(SMOKE + " 2>&1 | tail -40", timeout=90) if rc1 == 0 else (1, "(not run)")
        want = ["added #1", "done #1", "total=2 done=1 open=1", "page ok"]
        smoke_ok = rc2 == 0 and all(w in out2 for w in want)
        passed = re.search(r"(\d+) passed", out1)
        if rc1 == 0 and passed and smoke_ok:
            event(name, "all_pass", round=rounds, passed=int(passed.group(1)), smoke=out2[-600:])
            return True, int(passed.group(1)), out2
        event(name, "fail", round=rounds, pytest=out1[-300:], smoke=out2[-300:])
        if rounds == 4:
            break
        if msgs is None:
            src = "".join("=== FILE: %s ===\n%s\n=== END ===\n" % (f, open(os.path.join(PROJ, f), encoding="utf-8").read())
                          for f in files if os.path.isfile(os.path.join(PROJ, f)))
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": SPEC + "\nThe modules were written by four engineers. Current files:\n\n" + src}]
        msgs.append({"role": "user", "content": "Integration check. Full test suite:\n\n" + out1[-3000:] + "\n\nSmoke test (server + CLI, expected lines: " + ", ".join(want) + "):\n\n" + out2[-2000:] + "\n\nFix what is wrong and output only the files that change, complete, in the required format."})
        reply = chat(name, msgs, 9000)
        write_files(name, reply, files)
        msgs.append({"role": "assistant", "content": reply})
    return False, 0, ""


def gpu_sampler(stop):
    q = "nvidia-smi --query-gpu=utilization.gpu,power.draw,temperature.gpu --format=csv,noheader,nounits -l 1"
    procs = {"head": subprocess.Popen(q.split(), stdout=subprocess.PIPE, text=True)}
    if WORKER:
        procs["worker"] = subprocess.Popen(["ssh", "-o", "BatchMode=yes", WORKER, q], stdout=subprocess.PIPE, text=True)
    last = {"head": None, "worker": None}

    def rd(k):
        for line in procs[k].stdout:
            p = [x.strip() for x in line.split(",")]
            try:
                last[k] = [float(p[0]), float(p[1]) if p[1] not in ("[N/A]", "N/A") else None, float(p[2])]
            except (ValueError, IndexError):
                pass
    for k in procs:
        threading.Thread(target=rd, args=(k,), daemon=True).start()
    prev = 0
    while not stop.is_set():
        time.sleep(1)
        with LOCK:
            tot = sum(s["tokens"] + s["live"] for s in STATE.values())
            GPU.append({"t": now(), "head": last["head"], "worker": last["worker"],
                        "active": sum(1 for s in STATE.values() if s["status"] == "running"),
                        "tokens": tot, "rate": tot - prev,
                        "agents": {k: s["tokens"] + s["live"] for k, s in STATE.items()}})
            prev = tot
    for p in procs.values():
        p.terminate()  # ends the local nvidia-smi and the ssh client; the remote nvidia-smi ends on its next write


def main():
    os.makedirs(os.path.join(PROJ, "tasklite", "static"), exist_ok=True)
    os.makedirs(os.path.join(PROJ, "tests"), exist_ok=True)
    open(os.path.join(PROJ, "tasklite", "__init__.py"), "w").close()
    for n in list(AGENTS) + ["integrate"]:
        STATE[n] = {"status": "idle", "tokens": 0, "prompt_tokens": 0, "live": 0, "gen_time": 0.0, "end": None}
    stop = threading.Event()
    threading.Thread(target=gpu_sampler, args=(stop,), daemon=True).start()
    time.sleep(3)  # a few idle samples first
    t_build = now()
    threads = []
    for n in AGENTS:
        STATE[n]["status"] = "running"
        th = threading.Thread(target=run_agent, args=(n,))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    t_parallel = now()
    STATE["integrate"]["status"] = "running"
    ok, passed, smoke = integrate()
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
            if f.endswith((".py", ".html", ".md")):
                loc += sum(1 for _ in open(os.path.join(root, f), encoding="utf-8", errors="replace"))
    summary = {"endpoint_model": MODEL, "temperature": TEMP, "agents": len(AGENTS), "success": ok, "tests_passed": passed,
               "start": t_build, "parallel_end": t_parallel, "end": t_end, "wall_seconds": round(t_end - t_build, 1),
               "parallel_seconds": round(t_parallel - t_build, 1), "completion_tokens": total,
               "prompt_tokens": sum(s["prompt_tokens"] for s in STATE.values()),
               "tokens_per_second_parallel_phase": round(sum(STATE[n]["tokens"] for n in AGENTS) / max(1e-6, t_parallel - t_build), 1),
               "lines_written": loc, "per_agent": {n: {**RESULT.get(n, {}), "tokens": STATE[n]["tokens"], "end": STATE[n]["end"]} for n in STATE},
               "smoke": smoke[-800:]}
    json.dump({"summary": summary, "events": EVENTS, "samples": GPU}, open(os.path.join(OUT, "run.json"), "w"))
    print(json.dumps(summary, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
