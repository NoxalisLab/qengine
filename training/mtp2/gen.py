#!/usr/bin/env python3
"""Self-distillation data: the BF16 target answers public prompts; exact token ids saved in seqs.jsonl.
usage: gen.py URL prompts.jsonl out.jsonl threads [stop_epoch]"""
import json, random, sys, threading, time, urllib.request
url, pin, pout, nth = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
stop_at = float(sys.argv[5]) if len(sys.argv) > 5 else 1e18
P = [json.loads(l) for l in open(pin)]
done = set()
try:
    for l in open(pout): done.add(json.loads(l)["i"])
except FileNotFoundError: pass
todo = [i for i in range(len(P)) if i not in done]
lock = threading.Lock(); out = open(pout, "a"); stats = {"n": 0, "tok": 0, "t0": time.time()}
def work():
    while time.time() < stop_at:
        with lock:
            if not todo: return
            i = todo.pop(0)
        rnd = random.Random(i)
        temp = rnd.choice([0.6, 0.6, 1.0, 0.0]); think = rnd.random() < 0.15
        body = {"model": "qengine", "messages": P[i]["messages"], "max_tokens": 1200 if think else 700,
                "temperature": temp, "top_k": 20, "top_p": 0.95, "seed": i, "return_token_ids": True,
                "chat_template_kwargs": {"enable_thinking": think}}
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                                                       {"Content-Type": "application/json"}), timeout=900))
            c = r["choices"][0]
            rec = {"i": i, "src": P[i]["src"], "temp": temp, "think": think, "finish": c["finish_reason"],
                   "prompt_ids": c["prompt_token_ids"], "ids": c["token_ids"]}
        except Exception as e:
            print("ERR", i, repr(e)[:200], flush=True); time.sleep(5); continue
        with lock:
            out.write(json.dumps(rec) + "\n"); out.flush()
            stats["n"] += 1; stats["tok"] += len(rec["ids"])
            if stats["n"] % 50 == 0:
                dt = time.time() - stats["t0"]
                print(f"{time.strftime('%H:%M:%S')} {stats['n']} done, {stats['tok']} tokens, {stats['tok']/dt:.0f} tok/s", flush=True)
th = [threading.Thread(target=work) for _ in range(nth)]
[t.start() for t in th]; [t.join() for t in th]
print("GENDONE", stats, flush=True)
