# bench1 helpers (sourced). Only our own processes/containers are stopped, by pid or by our own container names.
B=~/work/bench1; O=$B/out; W=<host>@<ip>; SE=~/work
M=~/models/Qwen4-35B-A3B; MTPW=drafts/mtp2.safetensors
QBIN=int2/qengine.int2; QSRV=$SE/int2/qengine_server.py; QX="QE_STEP_AHEAD=1 QE_LAZY_HEAD=1"
QU=http://127.0.0.1:8010; VU=http://127.0.0.1:8893
mkdir -p $O
log() { echo "$(date '+%F %T') $*" | tee -a $O/journal.log; }
lock() { log "lock wait"; timeout ${1:-3600} bash $SE/gpu_lock.sh acquire bench1 && { LOCKT=$(date +%s); log "lock ACQUIRED"; return 0; }; log "lock TIMEOUT"; return 1; }
unlock() { bash $SE/gpu_lock.sh release bench1 >/dev/null; log "lock released"; }
held() { echo $(( $(date +%s) - LOCKT )); }
anyengine() {  # prints anything that looks like a BF16 engine on either node
  { pgrep -a qengine; pgrep -a qengine.sc; docker ps --format '{{.Names}}' | grep -E '^(qe-|qwen4|vb1-|codex-|mtp-train)'; } | sed 's/^/head: /'
  ssh -n -o BatchMode=yes $W "pgrep -a qengine | grep -v defunct; docker ps --format '{{.Names}}' | grep -E '^(qe-|qwen|vb1-|codex-)'" | sed 's/^/worker: /'
}
qup() {
  local e; e=$(anyengine); [ -n "$e" ] && { log "BUSY, refusing qup: $e"; return 1; }
  cd $SE; log "qup $QBIN [$QX]"
  local ENVS="$QX QE_BATCH_ROWS=8 NCCL_SOCKET_IFNAME=<nic> NCCL_IB_HCA=<nic> QE_WORLD=2 QE_SLOTS=4 QE_MAX_CONTEXT=32768 QE_CTRL_HOST=<ip> NCCL_DEBUG=WARN"
  scp -q $QBIN $W:work/qengine.b1 || { sleep 3; scp -q $QBIN $W:work/qengine.b1; }
  ssh -n -o BatchMode=yes $W "cd ~/work && rm -f b1.pid && (setsid nohup env LD_LIBRARY_PATH=\$HOME/work/nccl $ENVS QE_MTP_WEIGHTS=\$HOME/work/$MTPW QE_RANK=1 taskset -c 5-9,15-19 ./qengine.b1 serve $M > b1.err1 2>&1 < /dev/null & echo \$! > b1.pid)" > /dev/null 2>&1
  sleep 3
  docker run -d --rm --name qe-bench --network host --ipc host --cpuset-cpus 5-9,15-19 --device /dev/infiniband:/dev/infiniband \
    --cap-add IPC_LOCK --ulimit memlock=-1 --ulimit stack=67108864 --gpus all \
    -v $M:/model:ro -v $SE:/se:ro -v $QSRV:/opt/qengine/qengine_server.py:ro \
    -e QE_MODEL_DIR=/model -e QE_ENGINE=/se/$QBIN -e LD_LIBRARY_PATH=/se/nccl -e QE_HOST=127.0.0.1 -e QE_PORT=8010 -e QE_SERVED_NAME=qengine \
    -e QE_MTP_WEIGHTS=/se/$MTPW -e QE_DRAFTS=4 -e QE_RANK=0 \
    $(for v in $ENVS; do printf -- "-e %s " "$v"; done) qengine:dev server > /dev/null || { log "docker run failed"; return 1; }
  (docker logs -f qe-bench > $O/q_live.err0 2>&1 &)
  for i in $(seq 1 90); do
    curl -fsS $QU/health >/dev/null 2>&1 && { log "qengine UP after $((i*4)) s"; return 0; }
    docker ps --format '{{.Names}}' | grep -qx qe-bench || { log "qe-bench GONE"; return 2; }
    sleep 4
  done; log "qengine NOTUP"; return 1
}
qdown() {
  local tag=${1:-q}; cp $O/q_live.err0 $O/$tag.err0 2>/dev/null
  docker ps --format '{{.Names}}' | grep -qx qe-bench && docker stop qe-bench >/dev/null 2>&1
  ssh -n -o BatchMode=yes $W 'cd ~/work; p=$(cat b1.pid 2>/dev/null); if [ -n "$p" ] && [ "$(ps -o comm= -p $p)" = qengine.b1 ]; then kill $p; for i in 1 2 3 4 5 6; do sleep 1; kill -0 $p 2>/dev/null || break; done; kill -0 $p 2>/dev/null && kill -9 $p; fi; rm -f b1.pid; tail -30 b1.err1' > $O/$tag.err1 2>/dev/null
  sleep 3; log "qengine DOWN $tag"
}
# vup MODE: opt (serve.py defaults) | bf16 (BF16 cache) | nospec (annex)
vup() {
  local mode=$1 e; e=$(anyengine); [ -n "$e" ] && { log "BUSY, refusing vup: $e"; return 1; }
  local extra=""
  case $mode in opt) ;; bf16) extra="--drop=--kv-cache-dtype --drop=--attention-config.indexer_kv_dtype";; nospec) extra="--no-patch --spec none";; esac
  cd ~/qengine/baselines/vllm; log "vup $mode: serve.py start $extra"
  QPERF_CONFIG=$B/vb1.env python3 bin/serve.py start $extra > $O/vstart_$mode.log 2>&1 || { log "serve.py failed"; tail -5 $O/vstart_$mode.log; return 1; }
  (docker logs -f vb1-r0 > $O/v_live.log 2>&1 &)
  for i in $(seq 1 150); do
    curl -fsS $VU/health >/dev/null 2>&1 && { log "vllm $mode UP after $((i*5)) s"; return 0; }
    docker ps --format '{{.Names}}' | grep -qx vb1-r0 || { log "vb1-r0 GONE"; return 2; }
    sleep 5
  done; log "vllm NOTUP"; return 1
}
vdown() {
  local tag=${1:-v}; cp $O/v_live.log $O/$tag.vlog 2>/dev/null
  docker rm -f vb1-r0 >/dev/null 2>&1; ssh -n -o BatchMode=yes $W "docker rm -f vb1-r1" >/dev/null 2>&1
  sleep 5; log "vllm DOWN $tag"
}
