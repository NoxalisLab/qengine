#!/usr/bin/env python3
"""OpenAI-compatible HTTP front for qengine.

Starts `qengine serve` (rank 0) as a child process, tokenises requests with the model's own tokenizer
and chat template, and streams the results. Up to QE_SLOTS generations are decoded together; further
requests wait in a FIFO queue (bounded by QE_MAX_QUEUE, then HTTP 503).

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions
(both with "stream": true or false).

An answer that the server cannot finish (it stops, or its engine ends) is never returned as a finished one:
  - nothing sent yet: HTTP 503, "type": "unavailable"; the request can be sent again
  - stream already open: a last event {"error": {"type": "unavailable", "code": 503, ...}}, then the connection
    closes: no "finish_reason", no [DONE]
SIGTERM stops the service that way: new requests get 503, running ones are interrupted, the engine then exits.

Environment:
  QE_MODEL_DIR      checkpoint directory (required)
  QE_ENGINE         path of the qengine binary (default: qengine next to this file, then PATH)
  QE_HOST, QE_PORT  listen address (default 127.0.0.1:8000)
  QE_SERVED_NAME    model name reported by /v1/models (default: the directory name)
  QE_API_KEY        if set, requests must send "Authorization: Bearer <key>"
  QE_MAX_QUEUE      waiting requests before 503 (default 64)
  QE_DEFAULT_MAX_TOKENS  when the request gives none (default 4096)
  QE_AUTO_SEED      1 (default): a sampled request without "seed" gets a seed derived from the request; 0: random
  QE_DRAFTS         MTP drafts per step when the request gives none (default 4, the measured
                    configuration; with 1 the confidence gate of the draft chain never applies)
  QE_SLOTS          sequences decoded together (default 4 here, the measured configuration; the bare
                    engine's own default is 1). Must be the same on both ranks: the worker's
                    entrypoint applies the same default, and the ranks compare it at start-up.
  plus the engine's own variables (QE_WORLD, QE_RANK, QE_CTRL_HOST, QE_CTRL_PORT, QE_MAX_CONTEXT, ...)

Request parameters that would change the output and that qengine does not implement are refused with
HTTP 400 instead of being ignored. A request may still send them with their neutral value (in brackets):
  repetition_penalty [1], presence_penalty [0], frequency_penalty [0], min_p [0], logit_bias [none or {}],
  logprobs [false], top_logprobs [0], n [1], best_of [1], response_format [none or {"type": "text"}],
  echo [false], suffix [none], min_tokens [0], ignore_eos [false], stop_token_ids [none or empty],
  use_beam_search [false], tool_choice [none or "auto"],
  guided_json / guided_regex / guided_choice / guided_grammar / structured_outputs [none]
Non-standard request fields: "qengine": {"drafts": K} (MTP drafts per step, 1..7) and
"return_token_ids": true (non-streaming replies then carry "prompt_token_ids" and "token_ids" in the
choice; after a stop string, "token_ids" and completion_tokens cover only the tokens whose text lies entirely
before it). Other unknown fields are ignored.

Sampling: temperature, top_k, top_p and seed are honoured; defaults come from the checkpoint's
generation_config.json, as in vLLM. temperature 0 is greedy decoding, bit-identical to the BF16 model's
greedy sequence (the engine's own BF16 arithmetic). Speculative decoding (MTP drafts) does not change
the output. Greedy outputs are identical with and without drafts. A sampled token is drawn from the
model's filtered distribution with a random number that depends only on (seed, position), and a draft is
accepted when it equals that token: sampled outputs follow the model's distribution exactly, and for a
given prompt, sampling parameters and seed the output is the same whatever the number of drafts
("qengine": {"drafts": K}, QE_DRAFTS, the adaptive schedule), the number of concurrent requests and the
draft head. Exception: QE_SAMPLED_DRAFTS=1 (off by default) draws the drafts from the draft head's
distribution; the output still follows the model's distribution, but a seed then no longer fixes it
across schedules.

Without "seed" in a sampled request (temperature > 0), QE_AUTO_SEED=1 (default) derives the seed from the
request itself: sha256 of the prompt token ids and of the effective temperature, top_p, top_k, max_tokens and
stop, first 63 bits. The same request therefore returns the same output, and two different requests get
different seeds. Only the seed is chosen this way: the sampling rule and the distribution of the tokens are
unchanged. QE_AUTO_SEED=0: a random seed, as before. An explicit "seed" always wins. Every reply carries the
seed used in "qengine": {"seed": N, "seed_source": "request" | "auto" | "random"} (non-streaming replies and
every streamed chunk): sending that seed back replays the output.

Sampler limits:
  - top_k above 1024 is silently treated as 1024.
  - top_p < 1 without top_k (top_k 0 or absent): only the 1024 most probable tokens are candidates. The
    nucleus is cut where their cumulated probability, relative to the whole vocabulary, reaches top_p; if
    1024 tokens do not reach it, the nucleus is truncated to those 1024.
  - with top_k and top_p together, top_p is applied to the distribution renormalised after top_k.
  - logits tied at the top_k boundary: exactly top_k tokens are kept, the lowest token ids among the
    tied ones first (no extra token is admitted for a tie).
  - temperature 0 with top_k / top_p set is plain greedy decoding.
"""
import bisect
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from transformers import AutoTokenizer

MODEL_DIR = os.environ["QE_MODEL_DIR"]
SERVED = os.environ.get("QE_SERVED_NAME") or os.path.basename(MODEL_DIR.rstrip("/"))
API_KEY = os.environ.get("QE_API_KEY", "")
MAX_QUEUE = int(os.environ.get("QE_MAX_QUEUE", "64"))
DEFAULT_MAX = int(os.environ.get("QE_DEFAULT_MAX_TOKENS", "4096"))
DRAFTS = int(os.environ.get("QE_DRAFTS", "4"))
SLOTS_DEFAULT = "4"
STALL_S = float(os.environ.get("QE_STALL_SECONDS", "600"))  # no engine output for this long: restart
FINGERPRINT = "qengine-bf16"
AUTO_SEED = os.environ.get("QE_AUTO_SEED", "1") != "0"  # sampled request without "seed": seed derived from the request


def auto_seed(prompt_ids, temp, top_p, top_k, max_new, stops):
    """Seed of a sampled request that gives none: the first 63 bits of sha256 over the prompt token ids and the
    effective sampling parameters (temperature, top_p, top_k, max_tokens, stop). The same request then gives the
    same output; any change of prompt or parameters gives another seed."""
    key = json.dumps({"prompt": list(prompt_ids), "temperature": repr(float(temp)), "top_p": repr(float(top_p)),
                      "top_k": int(top_k), "max_tokens": int(max_new), "stop": list(stops)},
                     sort_keys=True, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") & ((1 << 63) - 1)


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, file=sys.stderr, flush=True)


# tokenization_qwen4.py imports xgrammar inside init_xgrammar() (grammar-constrained decoding, which
# qengine does not use). transformers scans every import statement of remote code and refuses to load
# it when a module is missing, and xgrammar would pull in torch (+5 GB). Tolerate that one module only.
import transformers.dynamic_module_utils as _dmu

_check_imports = _dmu.check_imports


def _check_imports_optional(filename):
    try:
        return _check_imports(filename)
    except ImportError as e:
        missing = str(e).split("environment:", 1)[-1].split(". Run", 1)[0].replace(",", " ").split()
        if missing == ["xgrammar"]:
            return _dmu.get_relative_imports(filename)
        raise


_dmu.check_imports = _check_imports_optional
tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
gen_cfg = {}
try:
    gen_cfg = json.load(open(os.path.join(MODEL_DIR, "generation_config.json")))
except OSError:
    pass
eos = gen_cfg.get("eos_token_id", tok.eos_token_id)
DEF_TEMP = float(gen_cfg.get("temperature", 1.0)) if gen_cfg.get("do_sample", True) else 0.0
DEF_TOPK = int(gen_cfg.get("top_k", 0) or 0)
DEF_TOPP = float(gen_cfg.get("top_p", 1.0) or 1.0)
STOP_IDS = set(eos if isinstance(eos, list) else [eos])
THINK_END = "</think>"

# The checkpoint ships its own output parser (reasoning, content, tool calls).
_enc_path = os.path.join(MODEL_DIR, "encoding_qwen4.py")
parse_ids = None
if os.path.exists(_enc_path):
    _spec = importlib.util.spec_from_file_location("encoding_qwen4", _enc_path)
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["encoding_qwen4"] = _mod  # its @dataclass definitions look the module up there
    _spec.loader.exec_module(_mod)
    parse_ids = getattr(_mod, "parse_assistant_response_ids", None)


def _single_id(t):
    v = tok.convert_tokens_to_ids(t)
    return v if isinstance(v, int) and v != tok.unk_token_id else None


THINK_O_ID, THINK_C_ID, IM_START_ID = _single_id("<think>"), _single_id(THINK_END), _single_id("<|im_start|>")


# ------------------------------------------------------------------------------------------------
# Engine process
# ------------------------------------------------------------------------------------------------
class Interrupted(Exception):
    """The engine ended this answer before its end, and neither the client nor this server had asked for it."""


INTERRUPTED = "the server is stopping: this answer was interrupted before its end"
LEAVE_S = 5.0  # once the engine has exited, time left to tell the clients


class Engine:
    def __init__(self):
        exe = os.environ.get("QE_ENGINE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "qengine")
        if not os.path.exists(exe):
            exe = shutil.which("qengine") or exe
        env = dict(os.environ)
        env.setdefault("QE_SLOTS", SLOTS_DEFAULT)
        self.p = subprocess.Popen([exe, "serve", MODEL_DIR], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1, env=env)
        self.max_context = 0
        self.slots = 1                        # sequences the engine decodes together (QE_SLOTS)
        self.ready = threading.Event()
        self.wlock = threading.Lock()         # engine stdin
        self.ticket = 0                       # FIFO order among waiters
        self.started = 0                      # tickets already handed to the engine
        self.active = 0                       # generations running in the engine
        self.turn = threading.Condition()
        self.waiting = 0                      # requests admitted by the HTTP layer (running or queued)
        self.waiting_lock = threading.Lock()
        self.queues = {}                      # request id -> list of events + condition
        self.stopping = False                 # the engine has exited or is told to: nothing more is accepted
        self.asked = False                    # stop() was called: a normal exit
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        for line in self.p.stdout:
            parts = line.split()
            if not parts:
                continue
            kind = parts[0]
            if kind == "READY":
                self.max_context = int(parts[1])
                self.slots = int(parts[2]) if len(parts) > 2 else 1
                self.ready.set()
                log(f"engine ready, context {self.max_context} tokens, {self.slots} sequence(s) at a time")
                continue
            if kind == "PONG":
                continue
            rid = parts[1] if len(parts) > 1 else "-"
            q = self.queues.get(rid)
            if q is None:
                continue
            with q["cv"]:
                q["events"].append(parts)
                q["cv"].notify()
        self.stopping = True
        for q in list(self.queues.values()):
            with q["cv"]:
                q["events"].append(["GONE"])
                q["cv"].notify()
        with self.turn:
            self.turn.notify_all()
        log("engine exited, code", self.p.wait())
        end = time.monotonic() + LEAVE_S
        while self.waiting and time.monotonic() < end:
            time.sleep(.01)
        os._exit(0 if self.asked else 1)  # the supervisor restarts the whole service

    def stop(self):
        """End of input: the engine cancels what runs and exits, then _reader ends this process."""
        self.stopping = self.asked = True
        with self.turn:
            self.turn.notify_all()
        if not self.ready.is_set():
            self.p.terminate()  # still loading: it reads its input only once the model is loaded
        with self.wlock:
            try:
                self.p.stdin.close()
            except OSError:
                pass

    def cancel(self, rid):
        try:
            self.send(f"CANCEL {rid}")
        except (OSError, ValueError):
            pass  # the engine is gone: its last event is on its way

    def send(self, line):
        with self.wlock:
            self.p.stdin.write(line + "\n")
            self.p.stdin.flush()

    def generate(self, prompt_ids, max_new, drafts=DRAFTS, sampling=(0.0, 0, 1.0, 0)):
        """Yields lists of new token ids; finally returns (reason, n_generated, prefill_ms, decode_ms)."""
        with self.turn:  # first come, first served, up to `slots` generations at once
            my = self.ticket
            self.ticket += 1
            while self.started != my or self.active >= self.slots:
                if self.stopping:
                    raise Interrupted
                self.turn.wait()
            self.started += 1
            self.active += 1
            self.turn.notify_all()
        rid = uuid.uuid4().hex[:16]
        q = {"cv": threading.Condition(), "events": []}
        self.queues[rid] = q
        cancelled = finished = False

        def next_event():
            # A peer that died in the middle of an exchange leaves the engine blocked forever: give up
            # and let the supervisor restart both ranks.
            with q["cv"]:
                deadline = time.monotonic() + STALL_S
                while not q["events"]:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        log(f"engine silent for {STALL_S:.0f} s during a generation: exiting for a restart")
                        self.p.kill()
                        os._exit(1)
                    q["cv"].wait(left)
                return q["events"].pop(0)
        try:
            temp, top_k, top_p, seed = sampling
            try:
                if self.stopping:
                    raise OSError
                self.send(f"GEN {rid} {max_new} {drafts} {temp:.6g} {top_k} {top_p:.6g} {seed} {len(prompt_ids)} "
                          + " ".join(map(str, prompt_ids)))
            except (OSError, ValueError):  # engine gone, or its input already closed
                finished = True
                raise Interrupted from None
            while True:
                ev = next_event()
                if ev[0] == "TOK":
                    stop = yield [int(x) for x in ev[2:]]
                    if stop and not cancelled:
                        cancelled = True
                        self.cancel(rid)
                elif ev[0] == "GONE":
                    finished = True
                    raise Interrupted
                elif ev[0] == "END":
                    finished = True
                    if ev[2] == "cancel" and not cancelled:
                        raise Interrupted
                    return ev[2], int(ev[3]), float(ev[5]), float(ev[6])
                elif ev[0] == "ERR":
                    finished = True
                    raise ValueError(" ".join(ev[2:]))
        finally:
            if not finished:  # client gone or error on our side: stop the engine and wait for it to finish
                if not cancelled:
                    self.cancel(rid)
                while next_event()[0] not in ("END", "ERR", "GONE"):
                    pass
            self.queues.pop(rid, None)
            with self.turn:
                self.active -= 1
                self.turn.notify_all()


engine = Engine()


# ------------------------------------------------------------------------------------------------
# Incremental detokenisation and stop handling
# ------------------------------------------------------------------------------------------------
class Detok:
    """Text of the generated ids, emitted only once complete (no partial UTF-8 sequences)."""

    def __init__(self):
        self.ids = []
        self.prefix = 0   # start of the window decoded for context
        self.read = 0     # ids already emitted as text

    def add(self, new):
        self.ids.extend(new)
        prev = tok.decode(self.ids[self.prefix:self.read], skip_special_tokens=False)
        full = tok.decode(self.ids[self.prefix:], skip_special_tokens=False)
        if full.endswith("�"):
            return ""
        delta = full[len(prev):]
        self.prefix, self.read = self.read, len(self.ids)
        return delta


def run(prompt_ids, max_new, stops, on_text, drafts=DRAFTS, sampling=(0.0, 0, 1.0, 0)):
    """Generates; calls on_text(delta) as text arrives. Returns (text, finish_reason, n_tokens, timing)."""
    max_new = min(max_new, engine.max_context - len(prompt_ids) - 16)
    if max_new < 1:
        raise ValueError(f"prompt of {len(prompt_ids)} tokens leaves no room in the {engine.max_context}-token context")
    d = Detok()
    gen_ids = []
    ends = []         # len(text) after each token of gen_ids
    text = ""
    sent = 0          # characters already passed to on_text
    hold = max((len(s) for s in stops), default=0)
    finish = None
    cut_by_string = False  # a stop string ended the text: the token ids then go beyond it
    n = 0
    g = engine.generate(prompt_ids, max_new, drafts, sampling)
    stop = None
    try:
        new = g.send(None)
        while True:
            cut = False
            if finish is not None:
                # Tokens of a step the engine ran after the stop, before its cancel took effect: not part of
                # the answer (they used to be appended when the cancel arrived one step late).
                new = g.send(False)
                continue
            for t in new:
                n += 1
                if t in STOP_IDS:
                    finish = "stop"
                    cut = True
                    break
                gen_ids.append(t)
                text += d.add([t])
                ends.append(len(text))
            if not cut:
                for s in stops:
                    i = text.find(s)
                    if i >= 0:
                        text = text[:i]
                        # token ids (return_token_ids) and the token count: only the tokens whose text lies
                        # entirely before the stop string
                        keep = bisect.bisect_right(ends, i)
                        n -= len(gen_ids) - keep
                        del gen_ids[keep:], ends[keep:]
                        finish = "stop"
                        cut = cut_by_string = True
                        break
            safe = len(text) if cut else max(sent, len(text) - hold)
            if safe > sent:
                on_text(text[sent:safe])
                sent = safe
            new = g.send(cut)
    except StopIteration as e:
        reason, gen, pre, dec = e.value
        if finish is None:
            finish = "length" if reason == "length" else "stop"
        if len(text) > sent:
            on_text(text[sent:])
        return text, finish, n, {"prefill_ms": pre, "decode_ms": dec, "engine_tokens": gen, "ids": gen_ids,
                                 "stop_string": cut_by_string}
    finally:
        g.close()  # if we leave early (client gone), the engine is cancelled and drained before the next request


def _think_prefill(prompt_ids):
    """Ids of the assistant body already in the prompt: the chat template opens thinking ("<think>\n") in the
    generation prompt, and the checkpoint's parser expects the body from its start."""
    if THINK_O_ID is None or not prompt_ids:
        return []
    k = len(prompt_ids) - 1
    while k >= 0 and prompt_ids[k] != THINK_O_ID:
        if prompt_ids[k] in (THINK_C_ID, IM_START_ID):
            return []
        k -= 1
    return list(prompt_ids[k:]) if k >= 0 else []


def assistant_message(text, ids, prompt_ids):
    """OpenAI assistant message from the generated text: reasoning, content and tool calls."""
    if parse_ids is not None and ids is not None:
        try:
            r = parse_ids(_think_prefill(prompt_ids) + list(ids), tok)
            if r.get("reasoning_content"):
                r["reasoning_content"] = r["reasoning_content"].strip("\n")
            if r.get("content"):
                r["content"] = r["content"].lstrip("\n")
            msg = {"role": "assistant", "content": r.get("content") or ("" if r.get("tool_calls") else r.get("content"))}
            if r.get("reasoning_content"):
                msg["reasoning_content"] = r["reasoning_content"]
            if r.get("tool_calls"):
                calls = []
                for i, c in enumerate(r["tool_calls"]):
                    f = c.get("function", c)
                    args = f.get("arguments", {})
                    calls.append({"id": c.get("id") or f"call_{uuid.uuid4().hex[:24]}", "type": "function", "index": i,
                                  "function": {"name": f.get("name"), "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
                msg["tool_calls"] = calls
            return msg
        except Exception as e:  # unparseable output: return it as plain content
            log("output parser:", repr(e))
    if THINK_END in text:
        r, c = text.split(THINK_END, 1)
        return {"role": "assistant", "content": c.lstrip("\n"), "reasoning_content": r.replace("<think>", "").strip("\n")}
    return {"role": "assistant", "content": text}


# ------------------------------------------------------------------------------------------------
# Parameters qengine does not implement: refused unless they carry their neutral value
# ------------------------------------------------------------------------------------------------
def _is_num(v, neutral):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) == neutral


# name -> (test "the value changes nothing", what a client may send instead)
UNSUPPORTED = {
    "repetition_penalty": (lambda v: _is_num(v, 1.0), "1"),
    "presence_penalty": (lambda v: _is_num(v, 0.0), "0"),
    "frequency_penalty": (lambda v: _is_num(v, 0.0), "0"),
    "min_p": (lambda v: _is_num(v, 0.0), "0"),
    "logit_bias": (lambda v: v == {}, "an empty object"),
    "logprobs": (lambda v: v is False, "false"),
    "top_logprobs": (lambda v: _is_num(v, 0), "0"),
    "n": (lambda v: _is_num(v, 1), "1"),
    "best_of": (lambda v: _is_num(v, 1), "1"),
    "response_format": (lambda v: isinstance(v, dict) and v.get("type") == "text" and len(v) == 1, '{"type": "text"}'),
    "echo": (lambda v: v is False, "false"),
    "suffix": (lambda v: v == "", "nothing"),
    "min_tokens": (lambda v: _is_num(v, 0), "0"),
    "ignore_eos": (lambda v: v is False, "false"),
    "stop_token_ids": (lambda v: v == [], "an empty list"),
    "use_beam_search": (lambda v: v is False, "false"),
    "tool_choice": (lambda v: v == "auto", '"auto"'),
    "guided_json": (lambda v: False, "nothing"),
    "guided_regex": (lambda v: False, "nothing"),
    "guided_choice": (lambda v: False, "nothing"),
    "guided_grammar": (lambda v: False, "nothing"),
    "structured_outputs": (lambda v: False, "nothing"),
}


def unsupported_params(body):
    """Message naming the request parameters that would be ignored, or None."""
    bad = []
    for name, (neutral, hint) in UNSUPPORTED.items():
        v = body.get(name)
        if v is None:
            continue
        try:
            ok = neutral(v)
        except Exception:
            ok = False
        if not ok:
            bad.append(f"{name} (omit it or send {hint})")
    if not bad:
        return None
    return "not supported by qengine, and not ignored silently: " + ", ".join(bad)


# ------------------------------------------------------------------------------------------------
# HTTP
# ------------------------------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        log(self.address_string(), fmt % a)

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _err(self, code, msg, typ="invalid_request_error"):
        self._json(code, {"error": {"message": msg, "type": typ, "code": code}})

    def _auth(self):
        if not API_KEY:
            return True
        if self.headers.get("Authorization", "") == "Bearer " + API_KEY:
            return True
        self._err(401, "invalid API key", "authentication_error")
        return False

    def do_GET(self):
        if self.path == "/health":
            ok = engine.ready.is_set() and engine.p.poll() is None and not engine.stopping
            state = "ok" if ok else "stopping" if engine.stopping else "loading"
            return self._json(200 if ok else 503, {"status": state, "waiting": engine.waiting})
        if not self._auth():
            return
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": SERVED, "object": "model", "owned_by": "qengine",
                                                                 "max_model_len": engine.max_context}]})
        self._err(404, "not found")

    def do_POST(self):
        if not self._auth():
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        except ValueError:
            return self._err(400, "invalid JSON")
        if engine.stopping:
            return self._err(503, INTERRUPTED, "unavailable")
        if not engine.ready.is_set():
            return self._err(503, "model loading", "unavailable")
        chat = self.path == "/v1/chat/completions"
        if not chat and self.path != "/v1/completions":
            return self._err(404, "not found")
        if not isinstance(body, dict):
            return self._err(400, "the request body must be a JSON object")
        msg = unsupported_params(body)
        if msg:
            return self._err(400, msg)
        try:
            if chat:
                kwargs = dict(body.get("chat_template_kwargs") or {})
                ids = tok.apply_chat_template(body["messages"], tools=body.get("tools"), add_generation_prompt=True,
                                              tokenize=True, **kwargs)
                if isinstance(ids, dict):
                    ids = ids["input_ids"]
            else:
                p = body["prompt"]
                ids = p if isinstance(p, list) and all(isinstance(x, int) for x in p) else tok.encode(p, add_special_tokens=False)
        except (KeyError, TypeError, ValueError) as e:
            return self._err(400, f"bad request: {e}")
        max_new = int(body.get("max_completion_tokens") or body.get("max_tokens") or DEFAULT_MAX)
        stops = body.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        stream = bool(body.get("stream"))
        drafts = int((body.get("qengine") or {}).get("drafts", DRAFTS))  # MTP drafts per step (1..7); output unchanged
        if not 1 <= drafts <= 7:
            return self._err(400, "qengine.drafts must be 1..7")
        body["_drafts"] = drafts
        try:
            temp = float(body["temperature"]) if body.get("temperature") is not None else DEF_TEMP
            top_p = float(body["top_p"]) if body.get("top_p") is not None else DEF_TOPP
            top_k = int(body["top_k"]) if body.get("top_k") is not None else DEF_TOPK
            if body.get("seed") is not None:
                seed, seed_src = int(body["seed"]), "request"
            elif AUTO_SEED:
                seed, seed_src = auto_seed(ids, temp, top_p, top_k if top_k > 0 else 0, max_new, stops), "auto"
            else:
                seed, seed_src = int.from_bytes(os.urandom(6), "little"), "random"
        except (TypeError, ValueError):
            return self._err(400, "bad sampling parameters")
        if temp < 0 or not 0 < top_p <= 1 or not 0 <= seed < 1 << 64:
            return self._err(400, "bad sampling parameters")
        body["_seed"] = {"seed": seed, "seed_source": seed_src}
        body["_sampling"] = (temp, top_k if top_k > 0 else 0, top_p, seed)
        with engine.waiting_lock:
            if engine.waiting >= MAX_QUEUE:
                return self._err(503, "server busy", "unavailable")
            engine.waiting += 1
        try:
            self._complete(chat, ids, max_new, stops, stream, body)
        finally:
            with engine.waiting_lock:
                engine.waiting -= 1

    def _complete(self, chat, ids, max_new, stops, stream, body):
        cid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
        created = int(time.time())
        obj = "chat.completion" if chat else "text_completion"
        if not stream:
            try:
                text, finish, n, timing = run(ids, max_new, stops, lambda _: None, body["_drafts"], body["_sampling"])
            except ValueError as e:
                return self._err(400, str(e))
            except Interrupted:
                return self._err(503, INTERRUPTED, "unavailable")
            usage = {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n}
            ids_out = timing.pop("ids")
            cut_by_string = timing.pop("stop_string")
            if chat:
                # After a stop string the text is cut but the ids are not: parse the text, not the ids.
                msg = assistant_message(text, None if cut_by_string else ids_out, ids)
                if msg.get("tool_calls") and finish == "stop":
                    finish = "tool_calls"
                choice = {"index": 0, "message": msg, "finish_reason": finish}
            else:
                choice = {"index": 0, "text": text, "finish_reason": finish}
            if body.get("return_token_ids"):  # exact ids (data collection for draft-head training)
                choice["prompt_token_ids"] = list(ids)
                choice["token_ids"] = list(ids_out)
            return self._json(200, {"id": cid, "object": obj, "created": created, "model": SERVED,
                                    "system_fingerprint": FINGERPRINT, "choices": [choice], "usage": usage, "timing": timing,
                                    "qengine": body["_seed"]})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        state = {"seen_end": False, "buf": ""}

        def send(data):
            self.wfile.write(b"data: " + json.dumps(data).encode() + b"\n\n")
            self.wfile.flush()

        def chunk(delta=None, text=None, finish=None, usage=None):
            c = {"id": cid, "object": obj + ".chunk", "created": created, "model": SERVED, "system_fingerprint": FINGERPRINT,
                 "qengine": body["_seed"]}
            if chat:
                c["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish}]
            else:
                c["choices"] = [{"index": 0, "text": text or "", "finish_reason": finish}]
            if usage:
                c["usage"] = usage
            send(c)

        # chat: text before </think> streams as reasoning_content (thinking opened by the template or the model)
        state["opened"] = chat and tok.decode(ids[-4:]).rstrip().endswith("<think>")
        state["start"] = True
        tools = chat and bool(body.get("tools"))

        def on_text(delta):
            if not chat:
                return chunk(text=delta)
            if tools:
                return  # tool calls are parsed from the whole output, sent at the end
            if state["start"]:
                state["start"] = False
                if delta.lstrip().startswith("<think>"):
                    state["opened"] = True
                    delta = delta.lstrip()[len("<think>"):]
            if not state["opened"] or state["seen_end"]:
                return chunk(delta={"content": delta})
            state["buf"] += delta
            if THINK_END in state["buf"]:
                r, c = state["buf"].split(THINK_END, 1)
                state["seen_end"] = True
                if r:
                    chunk(delta={"reasoning_content": r})
                if c.lstrip("\n"):
                    chunk(delta={"content": c.lstrip("\n")})
                state["buf"] = ""
            else:
                keep = len(THINK_END) - 1
                if len(state["buf"]) > keep:
                    chunk(delta={"reasoning_content": state["buf"][:-keep]})
                    state["buf"] = state["buf"][-keep:]

        try:
            if chat:
                chunk(delta={"role": "assistant", "content": ""})
            text, finish, n, timing = run(ids, max_new, stops, on_text, body["_drafts"], body["_sampling"])
            if tools:
                msg = assistant_message(text, None if timing.get("stop_string") else timing["ids"], ids)
                if msg.get("reasoning_content"):
                    chunk(delta={"reasoning_content": msg["reasoning_content"]})
                if msg.get("content"):
                    chunk(delta={"content": msg["content"]})
                if msg.get("tool_calls"):
                    chunk(delta={"tool_calls": msg["tool_calls"]})
                    if finish == "stop":
                        finish = "tool_calls"
            elif state["buf"]:
                chunk(delta={"reasoning_content" if not state["seen_end"] else "content": state["buf"]})
            usage = {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n}
            so = body.get("stream_options") or {}
            chunk(finish=finish, usage=usage if so.get("include_usage") else None)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except ValueError as e:
            send({"error": {"message": str(e), "type": "invalid_request_error"}})
        except Interrupted:
            # Neither finish_reason nor [DONE]: what was streamed must not pass for a finished answer.
            try:
                send({"error": {"message": INTERRUPTED, "type": "unavailable", "code": 503}})
            except OSError:
                log("client went away")
        except (BrokenPipeError, ConnectionResetError):
            log("client went away")


def main():
    host = os.environ.get("QE_HOST", "127.0.0.1")
    port = int(os.environ.get("QE_PORT", "8000"))
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=engine.stop, daemon=True).start())
    log(f"listening on {host}:{port}, model {SERVED}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
