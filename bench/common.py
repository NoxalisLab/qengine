"""Shared by the benchmark scripts: HTTP calls, the site configuration, a description of the machines.

Standard library only, so the scripts run with the Python of DGX OS.
"""
import hashlib
import json
import os
import shlex
import subprocess
import time
import urllib.request

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
ENGINE_DIR = os.path.dirname(BENCH_DIR)
REPO_DIR = ENGINE_DIR
DEFAULT_CONF = os.path.join(ENGINE_DIR, "package", "qengine.conf")


def headers(key=None):
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
    return h


def post(url, body, key=None, timeout=900):
    """POST a JSON body, return the decoded JSON reply."""
    req = urllib.request.Request(url, json.dumps(body).encode(), headers(key))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get(url, key=None, timeout=30):
    req = urllib.request.Request(url, headers=headers(key))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def stream_chat(base_url, model, prompt, max_tokens, temperature, key=None, extra=None, timeout=3600, seed=None):
    """One streaming chat completion with thinking disabled; the single timer of every speed figure.

    prompt: a string (one user message) or a list of messages.
    Returns {"tokens", "prompt_tokens", "ttft_s", "decode_s", "tok_s", "finish", "text"}:
      tokens    completion_tokens of the server's usage block
      ttft_s    from sending the request to the first content piece (queueing and prompt included)
      decode_s  from the first content piece to the last one
      tok_s     tokens / decode_s (the tokens carried by the first piece are counted; at 500 tokens
                the bias is under 1 % and it is the same for every engine)
    The same code times every engine: nothing here is specific to qengine.
    """
    messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    if seed is not None:
        body["seed"] = seed
    if extra:
        body.update(extra)
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), headers(key))
    t0 = time.time()
    first = last = None
    usage = None
    finish = None
    text = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for line in resp:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("error"):
                raise RuntimeError(d["error"].get("message", str(d["error"])))
            if d.get("usage"):
                usage = d["usage"]
            choice = d["choices"][0] if d.get("choices") else {}
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            delta = choice.get("delta") or {}
            piece = delta.get("content") or delta.get("reasoning_content") or ""
            if piece:
                last = time.time()
                if first is None:
                    first = last
                text.append(piece)
    t1 = time.time()
    if usage is None:
        raise RuntimeError("the server sent no usage block (stream_options.include_usage is required)")
    tokens = usage.get("completion_tokens", 0)
    decode = (last - first) if first is not None else 0.0
    return {"tokens": tokens, "prompt_tokens": usage.get("prompt_tokens"), "ttft_s": round((first or t1) - t0, 3),
            "decode_s": round(decode, 3), "tok_s": round(tokens / decode, 2) if decode > 0 else None,
            "finish": finish, "text": "".join(text)}


def complete(base_url, model, messages, max_tokens, temperature, key=None, seed=None, drafts=None, top_k=None, top_p=None, timeout=3600):
    """One non-streaming chat completion with thinking disabled, asking for the exact token ids.

    Returns {"ids", "prompt_ids", "text", "tokens", "prompt_tokens", "finish"}; ids and prompt_ids are
    None when the server does not implement "return_token_ids". identity() gives what to compare.
    """
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    b = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
         "return_token_ids": True, "chat_template_kwargs": {"enable_thinking": False}}
    if seed is not None:
        b["seed"] = seed
    if drafts:
        b["qengine"] = {"drafts": drafts}
    if top_k is not None:
        b["top_k"] = top_k
    if top_p is not None:
        b["top_p"] = top_p
    r = post(base_url.rstrip("/") + "/v1/chat/completions", b, key, timeout)
    c = r["choices"][0]
    u = r.get("usage") or {}
    return {"ids": c.get("token_ids"), "prompt_ids": c.get("prompt_token_ids"), "text": c["message"].get("content") or "",
            "tokens": u.get("completion_tokens"), "prompt_tokens": u.get("prompt_tokens"), "finish": c.get("finish_reason")}


def identity(r):
    """What two generations are compared on: the token ids when the server returns them, otherwise
    the text and the token count (weaker: two id sequences can decode to the same text)."""
    return ("ids", tuple(r["ids"])) if r.get("ids") is not None else ("text", r["text"], r["tokens"])


def quartiles(values):
    """{"n", "median", "q1", "q3", "min", "max"} of a list of numbers (None entries dropped)."""
    v = sorted(x for x in values if x is not None)
    if not v:
        return {"n": 0}

    def q(f):
        pos = f * (len(v) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(v) - 1)
        return round(v[lo] + (v[hi] - v[lo]) * (pos - lo), 3)
    return {"n": len(v), "median": q(0.5), "q1": q(0.25), "q3": q(0.75), "min": v[0], "max": v[-1]}


_SUBJECTS = ["the harbour master", "a night nurse", "the surveyor", "an old printer", "the station clerk", "a young welder",
             "the librarian", "a river pilot", "the orchard keeper", "a telegraph operator", "the glassblower", "a district judge"]
_VERBS = ["recorded", "repaired", "counted", "described", "measured", "carried", "compared", "inspected", "sketched", "weighed"]
_OBJECTS = ["the tide tables", "a broken pump", "every lantern on the quay", "the winter stores", "a ledger of small debts",
            "the bridge cables", "three crates of seed", "the clock mechanism", "a map of the lower fields", "the signal flags"]
_ENDS = ["before the fog came in", "while the others slept", "as the bells rang noon", "without telling anyone", "for the third time that week",
         "under a failing lamp", "because the inspector was due", "long after the market closed", "with unusual care", "and wrote nothing down"]


def filler(n_chars, salt=0):
    """Deterministic English text of about n_chars characters: numbered sentences that never repeat
    exactly, so that neither a prefix cache nor n-gram drafting gets a free ride. `salt` changes
    the text from its first sentence on."""
    out, size, i = [], 0, 0
    x = (salt * 2654435761 + 12345) & 0xFFFFFFFF
    while size < n_chars:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        a, b, c, d = x % len(_SUBJECTS), (x >> 5) % len(_VERBS), (x >> 9) % len(_OBJECTS), (x >> 13) % len(_ENDS)
        s = f"Entry {salt}-{i}: {_SUBJECTS[a]} {_VERBS[b]} {_OBJECTS[c]} {_ENDS[d]}. "
        out.append(s)
        size += len(s)
        i += 1
    return "".join(out)


def load_conf(path=None):
    """KEY=value lines of package/qengine.conf (the same file the shell scripts source). {} if absent."""
    path = path or DEFAULT_CONF
    conf = {}
    if not os.path.isfile(path):
        return conf
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        conf[k.strip()] = v.strip().strip('"').strip("'")
    for k, d in (("WORKER_QE_DIR", conf.get("QE_DIR", "")), ("WORKER_MODEL_DIR", conf.get("MODEL_DIR", "")),
                 ("WORKER_DRAFT_HEAD", conf.get("DRAFT_HEAD", "")), ("API_HOST", "127.0.0.1"), ("API_PORT", "8010"),
                 ("SERVED_NAME", "qengine")):
        if not conf.get(k):
            conf[k] = d
    return conf


def conf_url(conf):
    host = conf.get("API_HOST", "127.0.0.1")
    return "http://%s:%s" % ("127.0.0.1" if host == "0.0.0.0" else host, conf.get("API_PORT", "8010"))


def read_key(conf, key=None):
    if key:
        return key
    f = conf.get("API_KEY_FILE")
    if f and os.path.isfile(f):
        return open(f, encoding="utf-8").readline().strip()
    return None


def sha256_file(path):
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def sh(cmd, ssh=None, timeout=60):
    """Output of a shell command, locally or on `ssh` (user@host); None when it fails."""
    full = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh, cmd] if ssh else ["bash", "-c", cmd]
    try:
        p = subprocess.run(full, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout.strip() if p.returncode == 0 else None


def describe_node(ssh=None, ifname=None, qe_dir=None, draft=None):
    """Hardware and software of one node. No host name, no address: only what bears on the numbers."""
    q = "nvidia-smi --query-gpu=%s --format=csv,noheader | head -1"
    d = {
        "gpu": sh(q % "name", ssh),
        "gpu_compute_capability": sh(q % "compute_cap", ssh),
        "nvidia_driver": sh(q % "driver_version", ssh),
        "cpu": sh("lscpu | awk -F: '/Model name/ {gsub(/^ +/, \"\", $2); print $2}' | paste -sd, -", ssh),
        "cpu_count": sh("nproc --all", ssh),
        "memory_gib": sh("awk '/MemTotal/ {printf \"%.0f\", $2 / 1048576}' /proc/meminfo", ssh),
        "kernel": sh("uname -r", ssh),
        "os": sh(". /etc/os-release && echo \"$PRETTY_NAME\"", ssh),
    }
    if ifname:
        d["link_speed_mbps"] = sh("cat /sys/class/net/%s/speed" % shlex.quote(ifname), ssh)
        d["link_mtu"] = sh("cat /sys/class/net/%s/mtu" % shlex.quote(ifname), ssh)
    if qe_dir:
        q = shlex.quote(qe_dir)
        d["binary_sha256"] = sh("sha256sum %s/qengine | cut -d' ' -f1" % q, ssh)
        d["nccl_sha256"] = sh("sha256sum %s/nccl/libnccl.so.2 | cut -d' ' -f1" % q, ssh)
        info = sh("cat %s/BUILD_INFO" % q, ssh)
        if info:
            d["build_info"] = dict(l.split("=", 1) for l in info.splitlines() if "=" in l)
    if draft:
        d["draft_head_sha256"] = sh("sha256sum %s | cut -d' ' -f1" % shlex.quote(draft), ssh, timeout=300)
    return d


def git_commit():
    c = sh("git -C %s rev-parse HEAD" % shlex.quote(REPO_DIR))
    dirty = sh("git -C %s status --porcelain -- src server" % shlex.quote(REPO_DIR))
    return {"commit": c, "engine_sources_modified": bool(dirty) if dirty is not None else None}


def ids_digest(rows):
    """sha256 over the token ids of a list of generations (order kept): one value to compare two captures."""
    h = hashlib.sha256()
    for r in rows:
        h.update((" ".join(map(str, r)) + "\n").encode())
    return h.hexdigest()
