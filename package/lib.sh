#!/usr/bin/env bash
# Shared by install.sh, start.sh, stop.sh and status.sh (sourced, not executed).
# Everything runs on the head node; the worker is reached over SSH (WORKER_SSH).

PKG_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ENGINE_DIR=$(dirname "$PKG_DIR")
REPO_DIR=$ENGINE_DIR
QE_CONF=${QE_CONF:-$PKG_DIR/qengine.conf}

# Exit codes: 1 = error, 2 = configuration, 3 = the machines are busy (another engine is running).
die() { echo "error: $*" >&2; exit 1; }

qe_load_config() {
  if [ ! -f "$QE_CONF" ]; then
    echo "error: missing $QE_CONF: copy qengine.conf.example to qengine.conf and edit it" >&2
    exit 2
  fi
  # shellcheck disable=SC1090
  . "$QE_CONF"
  : "${RDMA_DEV:=${IB_HCA%%,*}}"
  : "${WORKER_MODEL_DIR:=$MODEL_DIR}" "${WORKER_QE_DIR:=$QE_DIR}"
  : "${NVCC:=/usr/local/cuda/bin/nvcc}" "${NCCL_WHEEL:=nvidia-nccl-cu13==2.31.2}" "${QE_IMAGE:=qengine:runtime}"
  : "${CPUS:=5-9,15-19}" "${API_HOST:=127.0.0.1}" "${API_PORT:=8010}" "${SERVED_NAME:=qengine}"
  : "${CTRL_PORT:=18600}" "${HEAD_CONTAINER:=qengine}" "${LOAD_TIMEOUT:=900}"
  : "${SLOTS:=4}" "${MAX_CONTEXT:=32768}" "${DRAFTS:=4}" "${BATCH_ROWS:=8}"
  : "${PREFIX_GATE:=2}" "${RDMA:=1}" "${MOE_WHOLE:=1}"
  : "${NCCL_QPS:=4}" "${NCCL_NET_CHANNELS:=4}" "${NGRAM:=0}"
  : "${BUSY_NAME_RE:=^(qengine|qe-|qwen4-)}" "${BUSY_IMAGE_RE:=vllm}"
  : "${DRAFT_HEAD=auto}" "${NCCL_IMAGE:=}" "${API_KEY_FILE:=}" "${EXTRA_ENV:=}"
  : "${HF_MODEL_REPO=Qwen/Qwen4-35B-A3B}" "${HF_MODEL_REVISION:=main}" "${MODEL_MIN_FREE_GB:=120}"
  : "${DRAFT_HF_REPO=noxalis/qengine-mtp2}" "${DRAFT_FILE:=mtp2.safetensors}"
  : "${DRAFT_SHA256=71a1065b019f47a0741557b68a26c988e5f1ecb05fac6757275dc457d0c03985}"
  : "${SYNC_MODEL:=1}" "${X12_CHECK:=quick}"
  local k v
  for k in HEAD_IP WORKER_IP WORKER_SSH IFNAME IB_HCA RDMA_DEV MODEL_DIR WORKER_MODEL_DIR QE_DIR WORKER_QE_DIR; do
    v=${!k:-}
    case "$v" in
      "")              echo "error: $QE_CONF: $k is empty" >&2; exit 2 ;;
      *CHANGE_ME*)     echo "error: $QE_CONF: $k still holds CHANGE_ME" >&2; exit 2 ;;
      *[[:space:]\']*) echo "error: $QE_CONF: $k must not contain spaces or quotes" >&2; exit 2 ;;
    esac
  done
  if [ "$DRAFT_HEAD" = auto ]; then
    DRAFT_HEAD=$QE_DIR/drafts/$DRAFT_FILE; : "${WORKER_DRAFT_HEAD:=$WORKER_QE_DIR/drafts/$DRAFT_FILE}"
  fi
  : "${WORKER_DRAFT_HEAD:=$DRAFT_HEAD}"
  [ -n "$DRAFT_HEAD" ] || WORKER_DRAFT_HEAD=
  for k in DRAFT_HEAD WORKER_DRAFT_HEAD NCCL_IMAGE API_KEY_FILE NVCC QE_IMAGE CPUS; do
    case "${!k:-}" in
      *CHANGE_ME*)     echo "error: $QE_CONF: $k still holds CHANGE_ME (leave it empty if unused)" >&2; exit 2 ;;
      *[[:space:]\']*) echo "error: $QE_CONF: $k must not contain spaces or quotes" >&2; exit 2 ;;
    esac
  done
  case "$NGRAM" in 0|1) ;; *) echo "error: $QE_CONF: NGRAM must be 0 or 1" >&2; exit 2 ;; esac
  case "$BUSY_NAME_RE$BUSY_IMAGE_RE" in *\'*) echo "error: $QE_CONF: no quote in BUSY_*_RE" >&2; exit 2 ;; esac
  if [ "$API_HOST" = 0.0.0.0 ]; then HEALTH_URL="http://127.0.0.1:$API_PORT/health"; else HEALTH_URL="http://$API_HOST:$API_PORT/health"; fi
}

# Run a command line on the worker. Wn: same, with stdin detached (for commands that start a daemon).
W()  { ssh -o BatchMode=yes -o ConnectTimeout=10 "$WORKER_SSH" "$@"; }
Wn() { ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$WORKER_SSH" "$@"; }

# Engine variables that both ranks must share, as space-separated K=V.
qe_engine_env() {
  echo "NCCL_SOCKET_IFNAME=$IFNAME NCCL_IB_HCA=$IB_HCA NCCL_DEBUG=${NCCL_DEBUG:-WARN}" \
       "NCCL_IB_QPS_PER_CONNECTION=$NCCL_QPS NCCL_NCHANNELS_PER_NET_PEER=$NCCL_NET_CHANNELS" \
       "QE_WORLD=2 QE_SLOTS=$SLOTS QE_MAX_CONTEXT=$MAX_CONTEXT QE_CTRL_HOST=$HEAD_IP QE_CTRL_PORT=$CTRL_PORT" \
       "QE_BATCH_ROWS=$BATCH_ROWS QE_PREFIX_GATE=$PREFIX_GATE QE_RDMA=$RDMA QE_MOE_WHOLE=$MOE_WHOLE QE_NGRAM=$NGRAM" \
       "QE_RDMA_DEV=$RDMA_DEV $EXTRA_ENV"
}

# What occupies a node: every process named qengine, every running container whose name or image
# matches the BUSY_* expressions. One line per finding, nothing when the node is free.
QE_PROBE='
for p in $(pgrep -x qengine 2>/dev/null); do
  echo "process qengine, pid $p, binary $(readlink -f /proc/$p/exe 2>/dev/null || echo unknown)"
done
if command -v docker >/dev/null 2>&1; then
  docker ps --format "{{.Names}} {{.Image}}" 2>/dev/null | while read -r n i; do
    if echo "$n" | grep -Eq "$NAME_RE" || echo "$i" | grep -Eiq "$IMAGE_RE"; then echo "container $n (image $i)"; fi
  done
fi
true'
qe_busy_head()   { NAME_RE=$BUSY_NAME_RE IMAGE_RE=$BUSY_IMAGE_RE bash -c "$QE_PROBE"; }
qe_busy_worker() { W "NAME_RE='$BUSY_NAME_RE' IMAGE_RE='$BUSY_IMAGE_RE' bash -s" <<<"$QE_PROBE" 2>/dev/null; }

# Prints the findings of both nodes ("head: ..." / "worker: ...") and returns 1 when there is one.
qe_busy() {
  local h w
  h=$(qe_busy_head) || true
  if ! w=$(qe_busy_worker); then w="cannot reach $WORKER_SSH over ssh (state unknown)"; fi
  [ -z "$h" ] || echo "$h" | sed 's/^/head:   /'
  [ -z "$w" ] || echo "$w" | sed 's/^/worker: /'
  [ -z "$h$w" ]
}

# Pids on the worker of the engine this package started: processes of the SSH user whose binary is
# WORKER_QE_DIR/qengine. stop.sh kills these and nothing else.
QE_OURS='
want=$(readlink -f "$BIN")
for p in $(pgrep -x qengine -u "$(id -u)" 2>/dev/null); do
  [ "$(readlink -f /proc/$p/exe 2>/dev/null)" = "$want" ] && echo "$p"
done
true'
qe_worker_pids() { W "BIN='$WORKER_QE_DIR/qengine' bash -s" <<<"$QE_OURS"; }

qe_head_running() { docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$HEAD_CONTAINER"; }

sha_of() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
