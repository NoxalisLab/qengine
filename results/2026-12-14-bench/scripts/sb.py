# single-stream speed. usage: sb.py ENGINE_LABEL URL MODEL PASS OUT.jsonl
import json, sys, time
from common import stream
LABEL, URL, MODEL, PASS, OUT = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
PROMPTS = {
 'prose_fr': "Ecris un essai detaille d'environ 1200 mots sur l'histoire des phares en Bretagne, avec une introduction, cinq parties titrees et une conclusion.",
 'prose_en': "Write a detailed essay of about 1200 words on how the printing press changed European society, with an introduction, five titled sections and a conclusion.",
 'code': "Write a complete Python module implementing an LRU cache with TTL expiry, thread safety, type hints and docstrings, followed by a full pytest test suite with at least 15 tests. Output only code.",
}
cases = [(k, n, t) for t in (0.0, 0.6) for n in (500, 1000) for k in PROMPTS]
if PASS % 2 == 0:
    cases.reverse()
stream(URL, MODEL, 'Bonjour', 8, 0.0, 0)
stream(URL, MODEL, PROMPTS['prose_en'], 64, 0.0, 0)
with open(OUT, 'a') as f:
    for k, n, t in cases:
        r = stream(URL, MODEL, PROMPTS[k], n, t, 7000 + PASS)
        r.update(engine=LABEL, pass_no=PASS, kind=k, max_tokens=n, temperature=t, seed=(7000 + PASS) if t > 0 else None)
        f.write(json.dumps(r) + '\n'); f.flush()
        print(f"SB {LABEL} p{PASS} {k:8s} n={n} T={t} ct={r['completion_tokens']} ttft={r['ttft_s']}s dec={r['decode_tok_s']} tot={r['total_s']}s fin={r['finish_reason']}", flush=True)
print('SBDONE', flush=True)
