#!/usr/bin/env bash
# Run the installed qengine binary in one of its offline modes on both nodes (rank 0 here, rank 1 on
# the worker). Run on the head, with the service stopped.
#
#   offline_tp2.sh score    TOKENS OUT          teacher-forced scores: OUT gets one line per position,
#                                               "name pos target lp id1 lp1 id2 lp2" (fidelity.py compare)
#   offline_tp2.sh dump     TOKENS PREFIX       PREFIX.top (top-20 logits of every position), PREFIX.idx,
#                                               PREFIX.hid (tests/sampler_test.py analyse reads .top and .idx)
#   offline_tp2.sh generate TOKENS OUT N        N greedy tokens without drafts after the single prompt of
#                                               TOKENS (ids only, no name); OUT gets the ids on one line
# Engine variables for both ranks can be added in the environment: QE_OFFLINE_ENV="QE_RDMA=0 QE_SCORE_CHUNK=512"
#
# TOKENS for score and dump: "name id id ..." per line (fidelity.py tokens, sampler_test.py sample).
# Which arithmetic each mode exercises (they differ, and the differences are rounding-level):
#   score     steps of 8 positions through the decode kernels (QE_SCORE_CHUNK above 8: the prompt path)
#   dump      chunks of 512 positions through the prompt path (tensor-core GEMM)
#   generate  the prompt in steps of 8 through the decode kernels, then one token per step
# The service reads prompts through the prompt path and decodes 1 to 8 rows per sequence and step.
#
# Uses package/qengine.conf (QE_CONF overrides). Like start.sh it refuses to run while another engine
# or a vLLM container occupies the machines. No draft head is loaded.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/../package/lib.sh"
usage() { sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }
[ $# -ge 3 ] || usage
MODE=$1; TOKENS=$2; OUT=$3; N=${4:-}
case "$MODE" in
  score|dump) ;;
  generate) [ -n "$N" ] || usage ;;
  *) usage ;;
esac
qe_load_config
[ -f "$TOKENS" ] || die "no token file $TOKENS"
[ -x "$QE_DIR/qengine" ] || die "no binary at $QE_DIR/qengine: run package/install.sh"
if ! busy=$(qe_busy); then
  echo "refusing to run: the machines are not free" >&2; echo "$busy" >&2; exit 3
fi
hb=$(sha_of "$QE_DIR/qengine")
wb=$(W "sha256sum '$WORKER_QE_DIR/qengine' 2>/dev/null | cut -d' ' -f1") || die "cannot reach $WORKER_SSH"
[ "$hb" = "$wb" ] || die "the binaries differ between the nodes: run package/install.sh"

ENVS="NCCL_SOCKET_IFNAME=$IFNAME NCCL_IB_HCA=$IB_HCA NCCL_DEBUG=${NCCL_DEBUG:-WARN} QE_WORLD=2 QE_NCCL_ID=nccl.id"
ENVS="$ENVS QE_RDMA=$RDMA QE_MOE_WHOLE=$MOE_WHOLE QE_RDMA_DEV=$RDMA_DEV $EXTRA_ENV ${QE_OFFLINE_ENV:-}"
OUT=$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")
TOKENS=$(cd "$(dirname "$TOKENS")" && pwd)/$(basename "$TOKENS")
case "$MODE" in
  score)    A0="score '$MODEL_DIR' '$TOKENS'";          A1="score '$WORKER_MODEL_DIR' offline.tok";         SINK=$OUT ;;
  dump)     A0="dump '$MODEL_DIR' '$TOKENS' '$OUT'";    A1="dump '$WORKER_MODEL_DIR' offline.tok offline";  SINK=$OUT.stdout ;;
  generate) A0="generate '$MODEL_DIR' '$TOKENS' $N";    A1="generate '$WORKER_MODEL_DIR' offline.tok $N";   SINK=$OUT ;;
esac

# Rank 0 creates the NCCL id file; rank 1 needs a copy of it and of the tokens.
rm -f "$QE_DIR/nccl.id"
W "rm -f '$WORKER_QE_DIR/nccl.id'" && scp -q -o BatchMode=yes "$TOKENS" "$WORKER_SSH:$WORKER_QE_DIR/offline.tok" || die "cannot copy the tokens to the worker"
( cd "$QE_DIR" && eval "exec env LD_LIBRARY_PATH='$QE_DIR/nccl' $ENVS QE_RANK=0 taskset -c $CPUS ./qengine $A0" ) > "$SINK" 2> "$OUT.err0" &
P=$!
for _ in $(seq 1 300); do [ -f "$QE_DIR/nccl.id" ] && break; sleep 0.1; done
[ -f "$QE_DIR/nccl.id" ] || { kill "$P" 2>/dev/null; die "rank 0 did not write the NCCL id: see $OUT.err0"; }
scp -q -o BatchMode=yes "$QE_DIR/nccl.id" "$WORKER_SSH:$WORKER_QE_DIR/nccl.id" || { kill "$P" 2>/dev/null; die "cannot copy nccl.id"; }
Wn "cd '$WORKER_QE_DIR' || exit 1; mkdir -p log; setsid nohup env LD_LIBRARY_PATH=$WORKER_QE_DIR/nccl $ENVS QE_RANK=1 taskset -c $CPUS ./qengine $A1 > /dev/null 2> log/offline.err1 < /dev/null &" >/dev/null 2>&1
( sleep "${OFFLINE_TIMEOUT:-3600}"; kill "$P" 2>/dev/null ) &
WATCH=$!
wait "$P"; rc=$?
kill "$WATCH" 2>/dev/null
# rank 1 ends with rank 0; remove what is left of it (only this package's binary, see lib.sh)
sleep 2
pids=$(qe_worker_pids) && [ -n "$pids" ] && W "kill $(echo $pids) 2>/dev/null; true"
rm -f "$QE_DIR/nccl.id"
case "$MODE" in
  dump) echo "rank 0 exit status $rc; $OUT.top holds $(( $(stat -c %s "$OUT.top" 2>/dev/null || echo 0) / 164 )) rows (messages in $OUT.err0)" ;;
  *)    echo "rank 0 exit status $rc; $(wc -l < "$SINK") line(s) in $SINK (messages in $OUT.err0)" ;;
esac
exit $rc
