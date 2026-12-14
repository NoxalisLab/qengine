#!/usr/bin/env bash
# State of the two-node qengine service. Run on the head. Changes nothing.
#
#   status.sh            print the state; exit 0 when the service answers /health, 1 otherwise
#   status.sh --wait N   poll /health for up to N seconds, quietly (for systemd ExecStartPost)
set -u
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
qe_load_config

if [ "${1:-}" = --wait ]; then
  n=${2:-$LOAD_TIMEOUT}
  deadline=$((SECONDS + n))
  while [ "$SECONDS" -lt "$deadline" ]; do
    curl -fsS -m 5 "$HEALTH_URL" >/dev/null 2>&1 && exit 0
    sleep 5
  done
  echo "no answer from $HEALTH_URL after $n s" >&2
  exit 1
fi

rc=1
if qe_head_running; then
  echo "head:   container $HEAD_CONTAINER running since $(docker inspect --format '{{.State.StartedAt}}' "$HEAD_CONTAINER" 2>/dev/null)"
else
  echo "head:   container $HEAD_CONTAINER not running"
fi
if health=$(curl -fsS -m 5 "$HEALTH_URL" 2>/dev/null); then
  echo "api:    $HEALTH_URL -> $health"
  rc=0
elif qe_head_running; then
  echo "api:    $HEALTH_URL does not answer 200 yet (model loading, or the engine is stuck)"
else
  echo "api:    $HEALTH_URL does not answer"
fi
if pids=$(qe_worker_pids); then
  if [ -n "$pids" ]; then echo "worker: rank 1 running (pid $(echo $pids))"; else echo "worker: rank 1 not running"; fi
else
  echo "worker: cannot reach $WORKER_SSH"
fi

hb=$(sha_of "$QE_DIR/qengine")
wb=$(W "sha256sum '$WORKER_QE_DIR/qengine' 2>/dev/null | cut -d' ' -f1" 2>/dev/null)
echo "binary: head ${hb:-missing}"
echo "        worker ${wb:-missing}$([ -n "$hb" ] && [ "$hb" = "$wb" ] && echo ' (same)' || echo ' (DIFFERENT)')"
[ -f "$QE_DIR/BUILD_INFO" ] && sed 's/^/build:  /' "$QE_DIR/BUILD_INFO"

# Everything that occupies the machines, ours included, so that a foreign engine is visible.
echo "occupying the machines (processes named qengine, containers matching BUSY_NAME_RE / BUSY_IMAGE_RE):"
if busy=$(qe_busy); then echo "  nothing"; else echo "$busy" | sed 's/^/  /'; fi
exit $rc
