#!/usr/bin/env bash
# Start the two-node qengine service. Run on the head.
#
#   start.sh               start rank 1 on the worker (SSH), rank 0 and the HTTP front in a container on
#                          the head, wait for GET /health, return.
#   start.sh --foreground  same, but the head container runs in the foreground and this script becomes
#                          it (for systemd: see qengine-head.service.in). No wait for /health.
#
# Refuses to start (exit 3) when a process named qengine or a container matching BUSY_NAME_RE /
# BUSY_IMAGE_RE runs on either node: the model in BF16 needs both machines entirely, and two engines
# at once end in an out-of-memory kill of one of them. It stops nothing by itself.
set -u
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
qe_load_config
FOREGROUND=0
case "${1:-}" in
  --foreground) FOREGROUND=1 ;;
  "") ;;
  *) echo "usage: start.sh [--foreground]" >&2; exit 2 ;;
esac

# ---- nothing else may be running ------------------------------------------------------------------
if ! busy=$(qe_busy); then
  echo "refusing to start: the machines are not free" >&2
  echo "$busy" >&2
  echo "Free them first (package/stop.sh stops only what this package started)." >&2
  exit 3
fi

# ---- same binary, same draft head on both nodes ---------------------------------------------------
[ -x "$QE_DIR/qengine" ] || die "no binary at $QE_DIR/qengine: run package/install.sh"
[ -f "$MODEL_DIR/config.json" ] || die "no config.json in $MODEL_DIR"
hb=$(sha_of "$QE_DIR/qengine")
wb=$(W "sha256sum '$WORKER_QE_DIR/qengine' 2>/dev/null | cut -d' ' -f1") || die "cannot reach $WORKER_SSH"
[ -n "$wb" ] || die "no binary at $WORKER_QE_DIR/qengine on the worker: run package/install.sh"
[ "$hb" = "$wb" ] || die "the binaries differ (head $hb, worker $wb): run package/install.sh"
hn=$(sha_of "$QE_DIR/nccl/libnccl.so.2")
wn=$(W "sha256sum '$WORKER_QE_DIR/nccl/libnccl.so.2' 2>/dev/null | cut -d' ' -f1")
[ -n "$hn" ] && [ "$hn" = "$wn" ] || die "NCCL library missing or different on the two nodes: run package/install.sh"
if [ -n "$DRAFT_HEAD" ]; then
  [ -f "$DRAFT_HEAD" ] || die "draft head $DRAFT_HEAD not found"
  hd=$(sha_of "$DRAFT_HEAD")
  wd=$(W "sha256sum '$WORKER_DRAFT_HEAD' 2>/dev/null | cut -d' ' -f1")
  [ "$hd" = "$wd" ] || die "the draft head differs or is missing on the worker ($WORKER_DRAFT_HEAD)"
fi
docker image inspect "$QE_IMAGE" >/dev/null 2>&1 || die "image $QE_IMAGE missing: run package/install.sh"
[ -z "$API_KEY_FILE" ] || [ -r "$API_KEY_FILE" ] || die "cannot read API_KEY_FILE $API_KEY_FILE"
# A stopped container of ours with the same name (kept for its logs) is removed below; a running one
# was refused above; one that is not ours is not touched.
if docker ps -a --format '{{.Names}}' | grep -qx "$HEAD_CONTAINER"; then
  old=$(docker inspect --format '{{.Config.Image}}' "$HEAD_CONTAINER" 2>/dev/null)
  [ "$old" = "$QE_IMAGE" ] || die "a stopped container named $HEAD_CONTAINER (image $old) is not ours: remove it or change HEAD_CONTAINER"
fi

# ---- rank 1 on the worker ---------------------------------------------------------------------------
ENVS=$(qe_engine_env)
WENV="LD_LIBRARY_PATH=$WORKER_QE_DIR/nccl $ENVS"
[ -z "$WORKER_DRAFT_HEAD" ] || WENV="$WENV QE_MTP_WEIGHTS=$WORKER_DRAFT_HEAD"
# Only the last command is put in the background (separators ";", not "&&"): a backgrounded "&&" list
# would keep the SSH session's output open and this script would wait for ever.
Wn "cd '$WORKER_QE_DIR' || exit 1; mkdir -p log; [ ! -f log/worker.log ] || mv -f log/worker.log log/worker.log.1; \
    setsid nohup env $WENV QE_RANK=1 taskset -c $CPUS ./qengine serve '$WORKER_MODEL_DIR' > log/worker.log 2>&1 < /dev/null &" \
  >/dev/null 2>&1 || die "could not start rank 1 on the worker"
sleep 3
[ -n "$(qe_worker_pids)" ] || die "rank 1 exited at once: see $WORKER_QE_DIR/log/worker.log on the worker"
echo "worker: rank 1 started (it waits for rank 0 at $HEAD_IP:$CTRL_PORT)"

# ---- rank 0 and the HTTP front on the head ------------------------------------------------------------
docker rm "$HEAD_CONTAINER" >/dev/null 2>&1 || true
args=(--name "$HEAD_CONTAINER" --network host --ipc host --cpuset-cpus "$CPUS"
      --device /dev/infiniband:/dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 --ulimit stack=67108864
      --gpus all
      -v "$MODEL_DIR:/model:ro" -v "$QE_DIR:/se:ro"
      -v "$ENGINE_DIR/server/qengine_server.py:/opt/qengine/qengine_server.py:ro"
      -e QE_MODEL_DIR=/model -e QE_ENGINE=/se/qengine -e LD_LIBRARY_PATH=/se/nccl -e QE_RANK=0
      -e "QE_HOST=$API_HOST" -e "QE_PORT=$API_PORT" -e "QE_SERVED_NAME=$SERVED_NAME" -e "QE_DRAFTS=$DRAFTS")
for kv in $ENVS; do args+=(-e "$kv"); done
if [ -n "$DRAFT_HEAD" ]; then
  args+=(-v "$(dirname "$DRAFT_HEAD"):/drafts:ro" -e "QE_MTP_WEIGHTS=/drafts/$(basename "$DRAFT_HEAD")")
fi
if [ -n "$API_KEY_FILE" ]; then
  QE_API_KEY=$(head -n 1 "$API_KEY_FILE")
  export QE_API_KEY   # passed by name: the key does not appear on the docker command line
  args+=(-e QE_API_KEY)
fi

if [ "$FOREGROUND" = 1 ]; then
  exec docker run --rm "${args[@]}" "$QE_IMAGE" server
fi

docker run -d "${args[@]}" "$QE_IMAGE" server >/dev/null || { "$PKG_DIR/stop.sh" >/dev/null 2>&1; die "docker run failed"; }
echo "head:   container $HEAD_CONTAINER started, loading the model and warming up (about 4-5 minutes)"
deadline=$((SECONDS + LOAD_TIMEOUT))
while [ "$SECONDS" -lt "$deadline" ]; do
  if curl -fsS -m 5 "$HEALTH_URL" >/dev/null 2>&1; then
    echo "ready: $HEALTH_URL answers after $SECONDS s"
    exit 0
  fi
  if ! qe_head_running; then
    echo "error: the head container exited while loading. Last lines of its log:" >&2
    docker logs --tail 40 "$HEAD_CONTAINER" >&2 2>&1 || true
    "$PKG_DIR/stop.sh" >/dev/null 2>&1
    exit 1
  fi
  sleep 5
done
echo "error: no answer from $HEALTH_URL after $LOAD_TIMEOUT s; stopping" >&2
docker logs --tail 40 "$HEAD_CONTAINER" >&2 2>&1 || true
"$PKG_DIR/stop.sh" >/dev/null 2>&1
exit 1
