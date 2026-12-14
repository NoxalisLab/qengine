#!/bin/bash
# usage: sess.sh TAG ENGINE(q|opt|bf16|nospec) STEP...   STEP = sb<N> | cb<T0|T6> | p:<project>:<seed>:<trial>
# Holds the shared GPU lock for the whole life of the engine (<= 25 min), stops only our own engine, releases on exit.
. ~/work/bench1/lib.sh
TAG=$1; EN=$2; shift 2; cd $B
LIMIT=1500; START_MARGIN=60
case $EN in q) URL=$QU; MODEL=qengine; LABEL=qengine;; *) URL=$VU; MODEL=Qwen4-35B-A3B; LABEL=vllm-$EN;; esac
est() { case $1 in sb*) [ $EN = q ] && echo 170 || echo 240;; cb*) [ $EN = q ] && echo 200 || echo 320;; p:*|r:*) echo 660;; esac; }
GP=""
cleanup() {
  [ -n "$GP" ] && kill $GP 2>/dev/null
  if [ $EN = q ]; then qdown $TAG; else vdown $TAG; fi
  unlock; log "SESSION END $TAG"; echo SESSDONE >> $O/$TAG.state
}
log "SESSION $TAG $EN: $*"
lock 7200 || exit 1
trap cleanup EXIT; trap 'exit 1' INT TERM
if [ $EN = q ]; then qup || exit 1; else vup $EN || exit 1; fi
cd $B; UPT=$(held); log "engine ready after ${UPT}s of lock"
python3 gpumon.py $O/gpu_$TAG.jsonl & GP=$!
for s in "$@"; do
  e=$(est $s); h=$(held)
  if [ $((h + e + START_MARGIN)) -gt $LIMIT ]; then log "SKIP $s (held ${h}s, est ${e}s)"; echo "SKIP $s" >> $O/$TAG.state; continue; fi
  log "STEP $s (held ${h}s)"
  case $s in
    sb*) timeout 400 python3 -u sb.py $LABEL $URL $MODEL ${s#sb} $O/single.jsonl >> $O/$TAG.out 2>&1;;
    cbT0) timeout 600 python3 -u cb.py $LABEL $URL $MODEL 0 $O/conc.jsonl >> $O/$TAG.out 2>&1;;
    cbT6) timeout 600 python3 -u cb.py $LABEL $URL $MODEL 0.6 $O/conc.jsonl >> $O/$TAG.out 2>&1;;
    p:*) IFS=: read -r _ pj sd tr <<< "$s"; d=$O/proj/$LABEL/$pj/t$tr; rm -rf $d; mkdir -p $d
         WALL_CAP=600 timeout 1000 python3 -u agents2.py $URL $MODEL $LABEL $pj $d $sd 0.6 > $d/log.txt 2>&1
         echo "$(date +%T) $s $(grep -c AGENTSDONE $d/log.txt)" >> $O/$TAG.out;;
    r:*) IFS=: read -r _ pj tr <<< "$s"; d=$O/projfix/$LABEL/$pj/r$tr; rm -rf $d; mkdir -p $d
         WALL_CAP=600 timeout 1000 python3 -u agents3.py $URL $MODEL $LABEL $pj $d $tr 0.6 > $d/log.txt 2>&1
         echo "$(date +%T) $s $(grep -c AGENTSDONE $d/log.txt)" >> $O/$TAG.out;;
  esac
  echo "DONE $s rc=$?" >> $O/$TAG.state
done
log "steps finished $TAG"
