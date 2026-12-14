#!/usr/bin/env bash
# Stop the two-node qengine service. Run on the head.
# Stops only what start.sh started: the container named HEAD_CONTAINER on the head, and on the worker
# the processes of the SSH user whose binary is WORKER_QE_DIR/qengine. Other engines, vLLM containers
# and anything else on the machines are left alone. The head's log is saved to QE_DIR/log first.
set -u
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
qe_load_config

if docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx "$HEAD_CONTAINER"; then
  image=$(docker inspect --format '{{.Config.Image}}' "$HEAD_CONTAINER" 2>/dev/null)
  if [ "$image" != "$QE_IMAGE" ]; then
    echo "head:   a container named $HEAD_CONTAINER exists but runs image $image, not $QE_IMAGE: left alone" >&2
  else
    mkdir -p "$QE_DIR/log" 2>/dev/null && docker logs "$HEAD_CONTAINER" > "$QE_DIR/log/head.log" 2>&1
    docker stop -t 20 "$HEAD_CONTAINER" >/dev/null 2>&1
    docker rm "$HEAD_CONTAINER" >/dev/null 2>&1
    echo "head:   container $HEAD_CONTAINER stopped (log in $QE_DIR/log/head.log)"
  fi
else
  echo "head:   no container $HEAD_CONTAINER"
fi

if ! pids=$(qe_worker_pids); then
  echo "worker: cannot reach $WORKER_SSH: rank 1 not checked" >&2
  exit 1
fi
if [ -z "$pids" ]; then
  echo "worker: no engine of this package is running"
  exit 0
fi
# Rank 1 exits by itself when rank 0 closes the control connection; give it a moment, then signal it.
for _ in 1 2 3 4 5; do sleep 1; pids=$(qe_worker_pids); [ -z "$pids" ] && break; done
if [ -n "$pids" ]; then
  W "kill $(echo $pids) 2>/dev/null; true"
  for _ in 1 2 3 4 5 6 7 8 9 10; do sleep 1; pids=$(qe_worker_pids); [ -z "$pids" ] && break; done
fi
if [ -n "$pids" ]; then
  W "kill -9 $(echo $pids) 2>/dev/null; true"
  sleep 1
  pids=$(qe_worker_pids)
fi
if [ -n "$pids" ]; then
  echo "worker: rank 1 still running (pid $(echo $pids))" >&2
  exit 1
fi
echo "worker: rank 1 stopped"
