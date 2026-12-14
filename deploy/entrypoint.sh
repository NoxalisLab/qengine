#!/bin/bash
# Container entrypoint.
#   server : rank 0 (head). Starts the OpenAI-compatible HTTP front, which runs `qengine serve`.
#   worker : rank 1 (second node). Runs `qengine serve`, connects to rank 0, exits when it goes away.
#   health : container health check.
#   any other command is executed as is (qengine score|bench|spec ..., bash).
set -e
: "${QE_MODEL_DIR:=/model}"
export QE_MODEL_DIR
# Sequences decoded together: 4 is the measured configuration. Both ranks must use the same value
# (they compare it at start-up and refuse to run otherwise).
: "${QE_SLOTS:=4}"
export QE_SLOTS
case "${1:-server}" in
  server)
    export QE_RANK=0
    exec python3 /opt/qengine/qengine_server.py ;;
  worker)
    export QE_RANK=1
    exec qengine serve "$QE_MODEL_DIR" ;;
  health)
    if [ "${QE_RANK:-0}" = 1 ] || [ "${QE_ROLE:-}" = worker ]; then pgrep -x qengine >/dev/null; exit; fi
    exec curl -fsS "http://${QE_HOST:-127.0.0.1}:${QE_PORT:-8000}/health" >/dev/null ;;
  *)
    exec "$@" ;;
esac
