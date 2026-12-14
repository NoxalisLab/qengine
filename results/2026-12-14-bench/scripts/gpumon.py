# 1 s GPU samples of both nodes -> JSONL (epoch time). usage: gpumon.py OUT.jsonl  (stop with SIGTERM)
import json, subprocess, sys, threading, time, signal
W = '<host>@<ip>'
Q = 'nvidia-smi --query-gpu=utilization.gpu,power.draw,temperature.gpu,clocks.sm --format=csv,noheader,nounits -lms 1000'
procs = {'head': subprocess.Popen(Q.split(), stdout=subprocess.PIPE, text=True),
         'worker': subprocess.Popen(['ssh', '-o', 'BatchMode=yes', W, Q + ' & p=$!; echo PID $p; wait'], stdout=subprocess.PIPE, text=True)}
last = {'head': None, 'worker': None}; rpid = [None]
def num(x):
    try: return float(x)
    except ValueError: return None
def rd(k):
    for line in procs[k].stdout:
        if line.startswith('PID '): rpid[0] = line.split()[1]; continue
        p = [x.strip() for x in line.split(',')]
        if len(p) >= 4: last[k] = {'util': num(p[0]), 'power_w': num(p[1]), 'temp_c': num(p[2]), 'sm_mhz': num(p[3])}
for k in procs: threading.Thread(target=rd, args=(k,), daemon=True).start()
stop = threading.Event()
signal.signal(signal.SIGTERM, lambda *a: stop.set())
with open(sys.argv[1], 'a') as f:
    while not stop.is_set():
        time.sleep(1)
        f.write(json.dumps({'t': round(time.time(), 2), 'head': last['head'], 'worker': last['worker']}) + '\n'); f.flush()
for p in procs.values(): p.terminate()
if rpid[0]: subprocess.run(['ssh', '-o', 'BatchMode=yes', W, 'kill ' + rpid[0]], capture_output=True)
