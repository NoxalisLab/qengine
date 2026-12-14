# concurrency: 16 distinct prompts, CONC at a time. usage: cb.py ENGINE_LABEL URL MODEL TEMP OUT.jsonl [CONCS]
import json, sys, time, concurrent.futures as cf
sys.path.insert(0, '~/work/pub')
from prompts import PROMPTS
from common import stream
LABEL, URL, MODEL, TEMP, OUT = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
CONCS = [int(x) for x in (sys.argv[6] if len(sys.argv) > 6 else '1,2,4,8').split(',')]
N = 16; MAXN = 400
stream(URL, MODEL, 'Bonjour', 8, 0.0, 0)
with open(OUT, 'a') as f:
    for c in CONCS:
        t0 = time.time()
        with cf.ThreadPoolExecutor(c) as ex:
            res = list(ex.map(lambda i: dict(stream(URL, MODEL, PROMPTS[i], MAXN, TEMP, 4242 + i), prompt=i), range(N)))
        wall = time.time() - t0; tot = sum(r['completion_tokens'] for r in res)
        rec = {'engine': LABEL, 'concurrency': c, 'temperature': TEMP, 'requests': N, 'max_tokens': MAXN, 'wall_s': round(wall, 2),
               'total_completion_tokens': tot, 'aggregate_tok_s': round(tot / wall, 2),
               'mean_decode_tok_s_per_request': round(sum(r['decode_tok_s'] for r in res) / N, 2),
               'mean_ttft_s': round(sum(r['ttft_s'] for r in res) / N, 3), 'max_ttft_s': max(r['ttft_s'] for r in res),
               't_start': round(t0, 3), 'per_request': res}
        f.write(json.dumps(rec) + '\n'); f.flush()
        print(f"CB {LABEL} T={TEMP} conc={c}: wall {wall:.1f}s tok {tot} aggregate {tot/wall:.1f} tok/s, per request {rec['mean_decode_tok_s_per_request']} tok/s, ttft mean {rec['mean_ttft_s']}s max {rec['max_ttft_s']}s", flush=True)
print('CBDONE', flush=True)
