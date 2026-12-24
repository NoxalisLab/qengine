#!/usr/bin/env python3
"""An answer cut by the end of the service must never pass for a finished one (server/qengine_server.py).

  python3 tests/server_stop_test.py [path of qengine_server.py]

Real server process, false engine and false tokenizer: standard library only, no model, no GPU. Linux.
The false engine speaks the protocol of `qengine serve` and gives one token every 20 ms.
"""
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

SERVER = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else str(Path(__file__).parents[1] / "server/qengine_server.py")

ENGINE = r'''#!/usr/bin/env python3
import os, signal, sys, threading, time
D = os.path.dirname(os.path.abspath(__file__)); run = {}; lock = threading.Lock(); log = open(D + "/seen", "a", buffering=1)
def out(*a):
    with lock: print(*a, flush=True)
def leave(why):
    for r in list(run): out("END", r, "cancel", run[r][0], 3, 1.0, 1.0, 0)
    os._exit(0)
def read():
    for l in sys.stdin:
        w = l.split(); log.write(" ".join(w[:2]) + "\n")
        if w[0] == "GEN": run[w[1]] = [0, int(w[2])]
        elif w[0] == "CANCEL" and w[1] in run: n = run.pop(w[1])[0]; out("END", w[1], "cancel", n, 3, 1.0, 1.0, 0)
    leave("eof")
while os.path.exists(D + "/loading"): time.sleep(.02)
threading.Thread(target=read, daemon=True).start(); out("READY 100000", os.environ["QE_SLOTS"])
while True:
    time.sleep(.02)
    if os.path.exists(D + "/end"): leave("end")
    if os.path.exists(D + "/crash"): os._exit(7)
    for r in list(run):
        q = run.get(r)
        if q is None: continue
        q[0] += 1; out("TOK", r, 100 + q[0])
        if q[0] >= q[1] and run.pop(r, None): out("END", r, "length", q[0], 3, 1.0, 1.0, 0)
'''
TRANSFORMERS = {
    "__init__.py": '''
class AutoTokenizer:
    eos_token_id = 1; unk_token_id = 0
    from_pretrained = classmethod(lambda c, *a, **k: c())
    def convert_tokens_to_ids(self, t): return None
    def decode(self, ids, **k): return "".join("w%d " % i for i in ids)
    def encode(self, s, **k): return [5, 6, 7]
    def apply_chat_template(self, m, **k): return [5, 6, 7]
''',
    "dynamic_module_utils.py": "def check_imports(f): return []\ndef get_relative_imports(f): return []\n"}
failures = 0


def check(name, ok, detail=""):
    global failures
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""), flush=True)
    failures += not ok


class Service:
    def __init__(self, slots=8, loading=False):
        self.dir = tempfile.TemporaryDirectory()
        d = Path(self.dir.name)
        (d / "engine").write_text(ENGINE)
        (d / "engine").chmod(0o755)
        (d / "lib/transformers").mkdir(parents=True)
        (d / "model").mkdir()
        if loading:
            (d / "loading").touch()  # the engine never becomes ready
        for n, t in TRANSFORMERS.items():
            (d / "lib/transformers" / n).write_text(t)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        env = {k: v for k, v in os.environ.items() if not k.startswith("QE_")}
        env.update(PYTHONPATH=str(d / "lib"), QE_MODEL_DIR=str(d / "model"), QE_ENGINE=str(d / "engine"),
                   QE_PORT=str(self.port), QE_SLOTS=str(slots), PYTHONDONTWRITEBYTECODE="1")
        self.err = open(d / "log", "w+")
        self.p = subprocess.Popen([sys.executable, SERVER], env=env, stderr=self.err, stdout=self.err)
        self.d = d
        for _ in range(200):
            try:
                if self.call(None, path="/health")[0] == (503 if loading else 200):
                    return
            except OSError:
                pass
            time.sleep(.05)
        raise SystemExit("the server did not start:\n" + (d / "log").read_text())

    def call(self, n, stream=False, chat=False, path=None, **more):
        """(status, body) or (status, events, clean): the events of the stream; [DONE] is kept as it is."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        if path:
            c.request("GET", path)
        else:
            b = dict(max_tokens=n, temperature=0, stream=stream, return_token_ids=True, **more)
            b.update({"messages": [{"role": "user", "content": "x"}]} if chat else {"prompt": [5, 6, 7]})
            c.request("POST", "/v1/chat/completions" if chat else "/v1/completions", json.dumps(b))
        r = c.getresponse()
        data = r.read()
        c.close()
        if stream and r.status == 200:
            return r.status, [e[6:] if e == "data: [DONE]" else json.loads(e[6:]) for e in data.decode().split("\n\n") if e]
        return r.status, json.loads(data)

    def later(self, *a, **k):
        box = []

        def go():
            try:
                box.append(self.call(*a, **k))
            except (OSError, http.client.HTTPException) as e:
                box.append((type(e).__name__, None))
        t = threading.Thread(target=go)
        t.start()
        return lambda: (t.join(20), box[0] if box else ("no answer in 20 s", None))[1]

    def close(self):
        if self.p.poll() is None:
            self.p.kill()
        self.p.wait()
        self.err.close()
        self.dir.cleanup()


def finishes(ev):
    return [c["finish_reason"] for e in ev if isinstance(e, dict) for c in e.get("choices", []) if c["finish_reason"]]


def cut_plain(name, r):
    check(name + ": 503, the request can be sent again", r[0] == 503 and r[1]["error"]["type"] == "unavailable"
          and "choices" not in r[1], str(r)[:200])


def cut_stream(name, r):
    ok = r[0] == 200 and r[1] and isinstance(r[1][-1], dict) and r[1][-1].get("error", {}).get("code") == 503
    check(name + ": ends with an error event", bool(ok), str(r)[-200:])
    check(name + ": no finish_reason and no [DONE]", bool(r[0] == 200 and not finishes(r[1]) and "[DONE]" not in r[1] and r[1]), str(r)[-200:])


def normal(s):
    r = s.call(10)
    check("whole answer", r[0] == 200 and r[1]["choices"][0]["finish_reason"] == "length" and len(r[1]["choices"][0]["token_ids"]) == 10)
    for chat in (False, True):
        r = s.call(10, stream=True, chat=chat)
        check(f"whole stream, chat {chat}", finishes(r[1]) == ["length"] and r[1][-1] == "[DONE]", str(r)[-200:])
    r = s.call(10 ** 4, stop="w105 ")
    check("stop string: finished", r[0] == 200 and r[1]["choices"][0]["finish_reason"] == "stop"
          and r[1]["choices"][0]["token_ids"] == [101, 102, 103, 104], str(r)[:200])
    r = s.call(10 ** 4, stream=True, stop="w105 ")
    check("stop string, stream: finished", finishes(r[1]) == ["stop"] and r[1][-1] == "[DONE]")
    c = socket.create_connection(("127.0.0.1", s.port))
    b = json.dumps(dict(prompt=[5], max_tokens=10 ** 4, stream=True, temperature=0)).encode()
    c.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(b) + b)
    c.recv(100)
    c.close()
    for _ in range(100):
        if s.call(None, path="/health")[1]["waiting"] == 0:
            break
        time.sleep(.05)
    check("client gone: its generation is cancelled", (s.d / "seen").read_text().count("CANCEL") == 3)
    r = s.call(5)
    check("client gone: the next one is served", r[0] == 200 and len(r[1]["choices"][0]["token_ids"]) == 5)


def ending(name, act, code):
    s = Service(slots=4)
    try:
        run = [s.later(10 ** 4), s.later(10 ** 4, stream=True), s.later(10 ** 4, chat=True), s.later(10 ** 4, stream=True, chat=True)]
        time.sleep(.6)
        queued = s.later(5), s.later(5, stream=True)  # behind four running ones
        time.sleep(.3)
        act(s)
        cut_plain(f"{name}, plain", run[0]())
        cut_stream(f"{name}, stream", run[1]())
        cut_plain(f"{name}, chat", run[2]())
        cut_stream(f"{name}, chat stream", run[3]())
        cut_plain(f"{name}, waiting", queued[0]())
        cut_stream(f"{name}, waiting stream", queued[1]())
        try:
            r = s.p.wait(12)
        except subprocess.TimeoutExpired:
            r = "still running"
        check(f"{name}: exit code {code}", r == code, str(r))
    finally:
        s.close()



def loading():
    s = Service(loading=True)
    try:
        r = s.call(5)
        check("loading: 503", r[0] == 503 and r[1]["error"]["message"] == "model loading", str(r)[:200])
        s.p.send_signal(signal.SIGTERM)
        try:
            r = s.p.wait(5)
        except subprocess.TimeoutExpired:
            r = "still running"
        check("loading, SIGTERM: stops at once, exit code 0", r == 0, str(r))
    finally:
        s.close()


s = Service()
try:
    normal(s)
finally:
    s.close()
ending("engine ends", lambda s: (s.d / "end").touch(), 1)
ending("engine crashes", lambda s: (s.d / "crash").touch(), 1)
ending("SIGTERM", lambda s: s.p.send_signal(signal.SIGTERM), 0)
loading()
print("FAILED: %d" % failures if failures else "ALL OK")
sys.exit(bool(failures))
