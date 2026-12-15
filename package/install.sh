#!/usr/bin/env bash
# Install qengine on a pair of DGX Spark. Run on the head, from a checkout of this repository.
#
#   install.sh --check         only the checks (changes nothing on either machine)
#   install.sh                 fetch.sh first (checkpoint and draft head on both nodes, downloaded from
#                              Hugging Face when missing, sha256 and x12 verification), then the checks, then
#                              copy NCCL out of NCCL_IMAGE (or from NVIDIA's wheel) to both nodes, build
#                              the binary on the head and copy it to the worker (both ranks must run the
#                              very same binary: nvcc does not produce byte-identical binaries across two
#                              builds of the same sources), compare the two copies, build the head's runtime image if it is missing
#   install.sh --no-fetch      as install.sh, without fetch.sh (model and draft head already in place)
#   install.sh --build-both    as install.sh, but the worker builds its own binary from the same sources
#                              (start.sh then requires the two builds to be byte-identical)
#
# It starts no service and stops none. It refuses to rebuild while an engine runs on either node.
# One line per check: "ok", "FAIL" (must be fixed) or "note".
set -u
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
MODE=copy FETCH=1
for arg in "$@"; do
  case "$arg" in
    --check) MODE=check ;;
    --copy-binary) MODE=copy ;;
    --build-both) MODE=build ;;
    --no-fetch) FETCH=0 ;;
    *) echo "usage: install.sh [--check | --build-both] [--no-fetch]" >&2; exit 2 ;;
  esac
done
qe_load_config
if [ "$MODE" != check ] && [ "$FETCH" = 1 ]; then
  "$PKG_DIR/fetch.sh" || { echo "fetch.sh failed: fix the FAIL line above, then run install.sh again." >&2; exit 1; }
  echo
fi

NVCC_FLAGS="-O3 -std=c++17 -arch=sm_121a --extended-lambda"
fail=0
ok()   { echo "  ok    $*"; }
bad()  { echo "  FAIL  $*"; fail=1; }
note() { echo "  note  $*"; }

# Checks that are the same on both nodes. Runs locally (head) or through SSH (worker).
# Arguments arrive as environment variables: NVCC IFNAME IP HCAS MODEL DRAFT.
NODE_CHECK='
ok()  { echo "  ok    $*"; }
bad() { echo "  FAIL  $*"; }
if [ -x "$NVCC" ]; then ok "nvcc: $("$NVCC" --version | grep -i release | head -1)"; else bad "nvcc not found at $NVCC (CUDA toolkit; set NVCC in qengine.conf)"; fi
if gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) && [ -n "$gpu" ]; then
  cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)
  if [ "$cap" = 12.1 ]; then ok "GPU $gpu, compute capability 12.1 (sm_121a)"
  elif [ -z "$cap" ] && echo "$gpu" | grep -q GB10; then ok "GPU $gpu (compute capability not reported by this nvidia-smi; GB10 is sm_121)"
  else bad "GPU $gpu, compute capability ${cap:-unknown}: the engine is built for sm_121a (GB10) only"; fi
else bad "nvidia-smi failed"; fi
[ -f /usr/include/infiniband/verbs.h ] && ok "libibverbs headers" || bad "no /usr/include/infiniband/verbs.h (package libibverbs-dev)"
if [ -d "/sys/class/net/$IFNAME" ]; then
  ok "interface $IFNAME: $(cat /sys/class/net/$IFNAME/speed 2>/dev/null) Mb/s, mtu $(cat /sys/class/net/$IFNAME/mtu 2>/dev/null)"
  ip -o -4 addr show dev "$IFNAME" | grep -q " $IP/" && ok "address $IP on $IFNAME" || bad "$IP is not configured on $IFNAME"
else bad "interface $IFNAME missing"; fi
for h in $(echo "$HCAS" | tr , " "); do
  if [ -d "/sys/class/infiniband/$h" ]; then
    st=$(cat /sys/class/infiniband/$h/ports/1/state 2>/dev/null)
    ll=$(cat /sys/class/infiniband/$h/ports/1/link_layer 2>/dev/null)
    case "$st" in *ACTIVE*) ok "RoCE device $h: $st, link layer $ll" ;; *) bad "RoCE device $h: port 1 is \"$st\", not ACTIVE" ;; esac
  else bad "RoCE device $h missing (ls /sys/class/infiniband)"; fi
done
[ -d /dev/infiniband ] && ok "/dev/infiniband" || bad "/dev/infiniband missing (RDMA kernel modules)"
if [ -f "$MODEL/config.json" ] && [ -f "$MODEL/model.safetensors.index.json" ]; then
  ok "model $MODEL ($(ls "$MODEL" | grep -c "\.safetensors$") safetensors files)"
else bad "no config.json / model.safetensors.index.json in $MODEL"; fi
if [ -n "$DRAFT" ]; then [ -f "$DRAFT" ] && ok "draft head $DRAFT" || bad "draft head $DRAFT not found"; fi
mem=$(awk "/MemTotal/ {printf \"%d\", \$2 / 1048576}" /proc/meminfo)
[ "$mem" -ge 110 ] && ok "memory $mem GiB" || bad "only $mem GiB of memory (the published setup has 121 GiB per node)"
command -v taskset >/dev/null && ok "taskset" || bad "taskset missing (util-linux)"
echo "MODELSUM $(cat "$MODEL/config.json" "$MODEL/model.safetensors.index.json" 2>/dev/null | sha256sum | cut -d" " -f1)"
true'

echo "== head"
hout=$(NVCC=$NVCC IFNAME=$IFNAME IP=$HEAD_IP HCAS=$IB_HCA MODEL=$MODEL_DIR DRAFT=$DRAFT_HEAD bash -c "$NODE_CHECK")
echo "$hout" | grep -v '^MODELSUM'
echo "$hout" | grep -q '^  FAIL' && fail=1
echo ",$IB_HCA," | grep -q ",$RDMA_DEV," && ok "RDMA_DEV $RDMA_DEV is one of IB_HCA" || bad "RDMA_DEV $RDMA_DEV is not in IB_HCA ($IB_HCA)"
if command -v docker >/dev/null && docker ps >/dev/null 2>&1; then ok "docker usable by $(id -un)"; else bad "docker not usable by $(id -un)"; fi
if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia; then ok "docker has the nvidia runtime"; else bad "docker has no nvidia runtime (--gpus all will fail)"; fi
command -v curl >/dev/null && ok "curl" || bad "curl missing"
if [ -n "$NCCL_IMAGE" ]; then
  docker image inspect "$NCCL_IMAGE" >/dev/null 2>&1 && ok "NCCL source image $NCCL_IMAGE" || bad "image $NCCL_IMAGE (NCCL_IMAGE) is not present on the head"
else
  note "NCCL_IMAGE is empty: NCCL comes from the wheel $NCCL_WHEEL (the published numbers used the NCCL of the vLLM image)"
fi

echo "== worker"
if W true 2>/dev/null; then
  ok "ssh $WORKER_SSH"
  wout=$(W "NVCC='$NVCC' IFNAME='$IFNAME' IP='$WORKER_IP' HCAS='$IB_HCA' MODEL='$WORKER_MODEL_DIR' DRAFT='$WORKER_DRAFT_HEAD' bash -s" <<<"$NODE_CHECK")
  echo "$wout" | grep -v '^MODELSUM'
  echo "$wout" | grep -q '^  FAIL' && fail=1
  if ping -c 3 -q -I "$IFNAME" "$WORKER_IP" >/dev/null 2>&1; then ok "ping $WORKER_IP through $IFNAME"; else bad "no ping to $WORKER_IP through $IFNAME"; fi
  hm=$(echo "$hout" | awk '/^MODELSUM/ {print $2}'); wm=$(echo "$wout" | awk '/^MODELSUM/ {print $2}')
  [ -n "$hm" ] && [ "$hm" = "$wm" ] && ok "same checkpoint index on both nodes" || bad "config.json / model.safetensors.index.json differ between the nodes"
  if [ -n "$DRAFT_HEAD" ]; then
    hd=$(sha_of "$DRAFT_HEAD"); wd=$(W "sha256sum '$WORKER_DRAFT_HEAD' 2>/dev/null | cut -d' ' -f1")
    [ -n "$hd" ] && [ "$hd" = "$wd" ] && ok "same draft head on both nodes (sha256 $hd)" || bad "the draft head differs between the nodes"
  else
    note "DRAFT_HEAD is empty: the checkpoint's own MTP head proposes the drafts (the published speeds use a retrained head)"
  fi
else
  bad "ssh $WORKER_SSH (key-based, BatchMode) does not work"
fi

echo "== machines"
# Building uses no GPU: other engines may run meanwhile (start.sh refuses to start beside them).
# Only this installation's own engine must be stopped, since its binary is about to be replaced.
if busy=$(qe_busy); then ok "no engine running on either node"
else
  echo "$busy" | sed 's/^/  note  running: /'
fi
if [ "$MODE" != check ]; then
  if qe_head_running || [ -n "$(qe_worker_pids 2>/dev/null)" ] || \
     pgrep -x qengine 2>/dev/null | while read -r p; do [ "$(readlink -f /proc/$p/exe 2>/dev/null)" = "$(readlink -f "$QE_DIR/qengine" 2>/dev/null)" ] && echo y; done | grep -q y; then
    bad "this installation's engine is running: package/stop.sh first"
  fi
fi

if [ "$fail" != 0 ]; then
  echo; echo "Fix the FAIL lines above, then run install.sh again."; exit 1
fi
if [ "$MODE" = check ]; then echo; echo "All checks passed."; exit 0; fi

# ---- NCCL -------------------------------------------------------------------------------------------
echo "== NCCL"
mkdir -p "$QE_DIR/nccl" "$QE_DIR/src" "$QE_DIR/log" || die "cannot create $QE_DIR"
tmp=$(mktemp -d) || die "mktemp failed"
trap 'rm -rf "$tmp"; [ -z "${cid:-}" ] || docker rm "$cid" >/dev/null 2>&1' EXIT
if [ -n "$NCCL_IMAGE" ]; then
  paths=$(docker run --rm --network none --entrypoint /bin/sh "$NCCL_IMAGE" -c \
          'find / -xdev \( -name nccl.h -o -name "libnccl.so.2" \) -not -path "/proc/*" 2>/dev/null') || die "cannot search $NCCL_IMAGE"
  hdr=$(echo "$paths" | grep '/nccl\.h$' | head -1); lib=$(echo "$paths" | grep '/libnccl\.so\.2$' | head -1)
  [ -n "$hdr" ] && [ -n "$lib" ] || die "nccl.h or libnccl.so.2 not found in $NCCL_IMAGE"
  cid=$(docker create "$NCCL_IMAGE") || die "docker create failed"
  docker cp -L "$cid:$hdr" "$tmp/nccl.h" && docker cp -L "$cid:$lib" "$tmp/libnccl.so.2" || die "docker cp failed"
  ok "copied $hdr and $lib out of $NCCL_IMAGE"
else
  python3 -m pip install --quiet --no-deps --target "$tmp/wheel" "$NCCL_WHEEL" || die "pip install $NCCL_WHEEL failed"
  cp "$tmp/wheel/nvidia/nccl/include/nccl.h" "$tmp/nccl.h" && cp "$tmp/wheel/nvidia/nccl/lib/libnccl.so.2" "$tmp/libnccl.so.2" || die "unexpected wheel layout"
  ok "NCCL from the wheel $NCCL_WHEEL"
fi
cp "$tmp/nccl.h" "$tmp/libnccl.so.2" "$QE_DIR/nccl/" && ln -sf libnccl.so.2 "$QE_DIR/nccl/libnccl.so" || die "cannot write $QE_DIR/nccl"
nccl_ver=$(awk '/define NCCL_MAJOR/ {a=$3} /define NCCL_MINOR/ {b=$3} /define NCCL_PATCH/ {c=$3} END {print a "." b "." c}' "$QE_DIR/nccl/nccl.h")
nccl_sum=$(sha_of "$QE_DIR/nccl/libnccl.so.2")
ok "NCCL $nccl_ver, libnccl.so.2 sha256 $nccl_sum"
W "mkdir -p '$WORKER_QE_DIR/nccl' '$WORKER_QE_DIR/src' '$WORKER_QE_DIR/log'" || die "cannot create $WORKER_QE_DIR on the worker"
scp -q -o BatchMode=yes "$QE_DIR/nccl/nccl.h" "$QE_DIR/nccl/libnccl.so.2" "$WORKER_SSH:$WORKER_QE_DIR/nccl/" \
  && W "ln -sf libnccl.so.2 '$WORKER_QE_DIR/nccl/libnccl.so'" || die "cannot copy NCCL to the worker"
[ "$(W "sha256sum '$WORKER_QE_DIR/nccl/libnccl.so.2' | cut -d' ' -f1")" = "$nccl_sum" ] && ok "same NCCL library on the worker" || die "NCCL copy on the worker differs"

# ---- sources and build --------------------------------------------------------------------------------
echo "== build"
SRC_SUM='cd "$D/src" && cat $(ls *.cu *.cuh *.hpp | LC_ALL=C sort) | sha256sum | cut -d" " -f1'
rm -f "$QE_DIR"/src/*.cu "$QE_DIR"/src/*.cuh "$QE_DIR"/src/*.hpp
cp "$ENGINE_DIR"/src/*.cu "$ENGINE_DIR"/src/*.cuh "$ENGINE_DIR"/src/*.hpp "$QE_DIR/src/" || die "cannot copy the sources"
W "rm -f '$WORKER_QE_DIR'/src/*.cu '$WORKER_QE_DIR'/src/*.cuh '$WORKER_QE_DIR'/src/*.hpp" \
  && scp -q -o BatchMode=yes "$QE_DIR"/src/* "$WORKER_SSH:$WORKER_QE_DIR/src/" || die "cannot copy the sources to the worker"
# data files read by the engine next to its binary (data/mtp_hot64.txt: the MTP draft head's hot vocabulary)
mkdir -p "$QE_DIR/data" && cp "$ENGINE_DIR"/data/*.txt "$QE_DIR/data/" || die "cannot copy the data files"
W "mkdir -p '$WORKER_QE_DIR/data'" && scp -q -o BatchMode=yes "$QE_DIR"/data/*.txt "$WORKER_SSH:$WORKER_QE_DIR/data/" || die "cannot copy the data files to the worker"
hs=$(D=$QE_DIR bash -c "$SRC_SUM"); ws=$(W "D='$WORKER_QE_DIR' bash -s" <<<"$SRC_SUM")
[ -n "$hs" ] && [ "$hs" = "$ws" ] && ok "same sources on both nodes (sha256 $hs)" || die "the sources differ between the nodes"

# QE_BUILD_ID: hash of the sources, compiled in. The ranks compare it at start-up (src/handshake.cuh); without
# it the binary carries its compilation time, which differs between two builds of the same sources.
BUILD="cd src && nice -n 19 \"\$NVCC\" $NVCC_FLAGS '-DQE_BUILD_ID=\"src-${hs:0:16}\"' -I../nccl -L../nccl -lnccl -libverbs -o ../qengine.new engine.cu > ../log/build.log 2>&1 && mv -f ../qengine.new ../qengine || { tail -20 ../log/build.log; exit 1; }"
t=$SECONDS
( cd "$QE_DIR" && NVCC=$NVCC bash -c "$BUILD" ) || die "build failed on the head (log: $QE_DIR/log/build.log)"
ok "head built in $((SECONDS - t)) s"
if [ "$MODE" = copy ]; then
  scp -q -o BatchMode=yes "$QE_DIR/qengine" "$WORKER_SSH:$WORKER_QE_DIR/qengine.new" \
    && W "chmod +x '$WORKER_QE_DIR/qengine.new' && mv -f '$WORKER_QE_DIR/qengine.new' '$WORKER_QE_DIR/qengine'" || die "cannot copy the binary to the worker"
  ok "head binary copied to the worker"
else
  t=$SECONDS
  W "cd '$WORKER_QE_DIR' && NVCC='$NVCC' bash -s" <<<"$BUILD" || die "build failed on the worker"
  ok "worker built in $((SECONDS - t)) s"
fi
hb=$(sha_of "$QE_DIR/qengine"); wb=$(W "sha256sum '$WORKER_QE_DIR/qengine' | cut -d' ' -f1")
if [ "$hb" = "$wb" ]; then
  ok "same binary on both nodes (sha256 $hb)"
else
  bad "the two builds differ (head $hb, worker $wb)"
  echo "        Same sources and same NCCL were used, so the toolchains differ (compare nvcc --version and gcc --version"
  echo "        on both nodes) or the build is not reproducible byte for byte. Align the toolchains, or run"
  echo "        install.sh without --build-both to give the worker the head's binary. start.sh refuses two different binaries."
fi

commit=$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo unknown)
dirty=$(git -C "$REPO_DIR" status --porcelain -- src 2>/dev/null | grep -q . && echo yes || echo no)
{
  echo "commit=$commit"
  echo "sources_modified=$dirty"
  echo "sources_sha256=$hs"
  echo "binary_sha256=$hb"
  echo "nvcc=$("$NVCC" --version | grep -i release | head -1)"
  echo "nvcc_flags=$NVCC_FLAGS -DQE_BUILD_ID=src-${hs:0:16} -lnccl -libverbs"
  echo "nccl=$nccl_ver sha256 $nccl_sum (from ${NCCL_IMAGE:-$NCCL_WHEEL})"
  echo "built=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$QE_DIR/BUILD_INFO"
ok "wrote $QE_DIR/BUILD_INFO (commit $commit)"

# ---- runtime image of the head -----------------------------------------------------------------------
echo "== runtime image"
if docker image inspect "$QE_IMAGE" >/dev/null 2>&1; then
  ok "image $QE_IMAGE already present (remove it to rebuild)"
else
  docker build -q -t "$QE_IMAGE" -f "$PKG_DIR/Dockerfile.runtime" "$ENGINE_DIR" >/dev/null && ok "built image $QE_IMAGE" || bad "docker build of $QE_IMAGE failed"
fi

echo
if [ "$fail" = 0 ]; then
  echo "Installed. Next:"
  echo "  $PKG_DIR/start.sh        # about 3 minutes (load + warm-up) until GET /health answers"
  echo "  python3 $ENGINE_DIR/tests/reference_test.py --url http://127.0.0.1:$API_PORT --model $SERVED_NAME"
else
  echo "Fix the FAIL lines above, then run install.sh again."
fi
exit $fail
