#!/usr/bin/env bash
# Get the model and the draft head onto both machines, and verify them. Run on the head.
# install.sh runs it first; it can also be run alone. It starts no engine.
#
#   fetch.sh            1. checkpoint: use MODEL_DIR if it already holds the model (a local copy you made
#                          earlier: nothing is downloaded), otherwise download HF_MODEL_REPO into MODEL_DIR;
#                       2. verify every file's sha256 (tools/verify_model.py checksums) and write
#                          MODEL_DIR/SHA256SUMS;
#                       3. verify that the 12-bit weight format is lossless on these weights
#                          (tools/verify_model.py x12; X12_CHECK=quick|full|off);
#                       4. copy the checkpoint to the worker if its copy is missing or differs (SYNC_MODEL=1),
#                          and verify the worker's copy against the same SHA256SUMS;
#                       5. draft head: download DRAFT_HF_REPO/mtp2.safetensors into DRAFT_HEAD if missing,
#                          check DRAFT_SHA256, copy it to the worker.
#   fetch.sh --no-verify   skip steps 2, 3 and the worker verification (not recommended)
#
# Downloads go through huggingface_hub in a private virtual environment (QE_DIR/venv). Set HF_TOKEN in
# the environment if the repository requires a login. Nothing secret is written anywhere.
set -u
. "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
VERIFY=1
case "${1:-}" in
  --no-verify) VERIFY=0 ;;
  "") ;;
  *) echo "usage: fetch.sh [--no-verify]" >&2; exit 2 ;;
esac
qe_load_config
ok()   { echo "  ok    $*"; }
note() { echo "  note  $*"; }
fail() { echo "  FAIL  $*"; exit 1; }
VM="$ENGINE_DIR/tools/verify_model.py"
VENV="$QE_DIR/venv"

venv() {  # private Python environment of the head with numpy and huggingface_hub
  if [ ! -x "$VENV/bin/python" ]; then
    mkdir -p "$QE_DIR" || fail "cannot create $QE_DIR"
    python3 -m venv "$VENV" || fail "python3 -m venv failed (package python3-venv)"
  fi
  "$VENV/bin/python" -c "import numpy, huggingface_hub" 2>/dev/null \
    || "$VENV/bin/pip" install --quiet --disable-pip-version-check "numpy>=1.26" "huggingface_hub>=0.30" \
    || fail "pip install numpy huggingface_hub failed"
}
free_gb() { df -P -BG "$1" 2>/dev/null | awk 'NR==2 {gsub("G","",$4); print $4}'; }
has_model() { [ -f "$1/config.json" ] && [ -f "$1/model.safetensors.index.json" ] && ls "$1"/*.safetensors >/dev/null 2>&1; }

echo "== checkpoint (head)"
venv
if has_model "$MODEL_DIR"; then
  ok "using the local checkpoint $MODEL_DIR (no download)"
else
  [ -n "$HF_MODEL_REPO" ] || fail "no model in $MODEL_DIR and HF_MODEL_REPO is empty"
  mkdir -p "$MODEL_DIR" || fail "cannot create $MODEL_DIR"
  f=$(free_gb "$MODEL_DIR"); [ "${f:-0}" -ge "$MODEL_MIN_FREE_GB" ] || fail "only ${f:-?} GB free under $MODEL_DIR; the download needs about $MODEL_MIN_FREE_GB GB"
  echo "  ...   downloading $HF_MODEL_REPO@$HF_MODEL_REVISION into $MODEL_DIR (about 106 GiB; resumable: rerun on failure)"
  "$VENV/bin/python" -c 'import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' \
    "$HF_MODEL_REPO" "$HF_MODEL_REVISION" "$MODEL_DIR" || fail "download failed (rerun to resume; set HF_TOKEN if the repository needs a login)"
  has_model "$MODEL_DIR" || fail "the download did not produce config.json, model.safetensors.index.json and *.safetensors"
  ok "downloaded $HF_MODEL_REPO"
fi
if [ "$VERIFY" = 1 ]; then
  nice -n 19 "$VENV/bin/python" "$VM" checksums "$MODEL_DIR" ${HF_MODEL_REPO:+--hf-repo "$HF_MODEL_REPO" --revision "$HF_MODEL_REVISION"} --write-manifest \
    || fail "checksum verification of $MODEL_DIR failed: re-download the files listed above"
  case "$X12_CHECK" in
    off)   note "X12_CHECK=off: losslessness of the 12-bit format not re-checked on these weights" ;;
    full)  OMP_NUM_THREADS=2 nice -n 19 "$VENV/bin/python" "$VM" x12 "$MODEL_DIR" || fail "x12 check failed" ;;
    *)     OMP_NUM_THREADS=2 nice -n 19 "$VENV/bin/python" "$VM" x12 "$MODEL_DIR" --files 2 || fail "x12 check failed"
           note "X12_CHECK=quick: 2 files checked; X12_CHECK=full checks every weight (minutes)" ;;
  esac
fi

echo "== checkpoint (worker)"
W true 2>/dev/null || fail "ssh $WORKER_SSH (key-based, BatchMode) does not work"
same_index() {
  local h w
  h=$(cat "$MODEL_DIR/config.json" "$MODEL_DIR/model.safetensors.index.json" | sha256sum | cut -d' ' -f1)
  w=$(W "cat '$WORKER_MODEL_DIR/config.json' '$WORKER_MODEL_DIR/model.safetensors.index.json' 2>/dev/null | sha256sum | cut -d' ' -f1")
  [ "$h" = "$w" ]
}
# Same storage on both nodes (the worker mounts the head's directory over NFS, for instance): nothing to copy.
mark=".qengine-shared-$$-$RANDOM"
shared=0
if touch "$MODEL_DIR/$mark" 2>/dev/null; then
  W "test -e '$WORKER_MODEL_DIR/$mark'" 2>/dev/null && shared=1
  rm -f "$MODEL_DIR/$mark"
fi
if [ "$shared" = 1 ]; then
  ok "the worker sees the head's checkpoint directory itself (shared storage): nothing to copy"
elif [ "$SYNC_MODEL" = 1 ]; then
  if same_index && [ "$VERIFY" = 1 ] && [ -f "$MODEL_DIR/SHA256SUMS" ] && \
     scp -q -o BatchMode=yes "$MODEL_DIR/SHA256SUMS" "$WORKER_SSH:$WORKER_MODEL_DIR/SHA256SUMS" 2>/dev/null && \
     W "cd '$WORKER_MODEL_DIR' && nice -n 19 sha256sum --quiet -c SHA256SUMS" >/dev/null 2>&1; then
    ok "the worker already holds the same checkpoint ($WORKER_MODEL_DIR, every sha256 verified)"
  else
    command -v rsync >/dev/null && W "command -v rsync" >/dev/null || fail "rsync is needed on both nodes to copy the checkpoint"
    W "mkdir -p '$WORKER_MODEL_DIR'" || fail "cannot create $WORKER_MODEL_DIR on the worker"
    need=$(du -s -BG --exclude=.cache "$MODEL_DIR" | awk '{gsub("G","",$1); print $1}')
    wf=$(W "df -P -BG '$WORKER_MODEL_DIR' | awk 'NR==2 {gsub(\"G\",\"\",\$4); print \$4}'")
    echo "  ...   copying the checkpoint to $WORKER_SSH:$WORKER_MODEL_DIR (${need} GB; worker has ${wf} GB free)"
    rsync -a --partial --inplace --exclude=.cache -e "ssh -o BatchMode=yes" "$MODEL_DIR/" "$WORKER_SSH:$WORKER_MODEL_DIR/" \
      || fail "rsync to the worker failed (rerun to resume)"
    if [ "$VERIFY" = 1 ]; then
      W "cd '$WORKER_MODEL_DIR' && nice -n 19 sha256sum --quiet -c SHA256SUMS" || fail "the worker's copy does not match SHA256SUMS"
      ok "checkpoint copied to the worker and verified"
    else
      ok "checkpoint copied to the worker (not verified: --no-verify)"
    fi
  fi
else
  same_index && ok "the worker holds a checkpoint with the same index (SYNC_MODEL=0: not copied, files not hashed)" \
             || fail "SYNC_MODEL=0 and the worker's $WORKER_MODEL_DIR differs from the head's (config.json / index)"
fi

echo "== draft head"
if [ -z "$DRAFT_HEAD" ]; then
  note "DRAFT_HEAD is empty: the checkpoint's own MTP head will propose the drafts (slower; same outputs)"
else
  if [ ! -f "$DRAFT_HEAD" ]; then
    [ -n "$DRAFT_HF_REPO" ] || fail "draft head $DRAFT_HEAD missing and DRAFT_HF_REPO is empty"
    mkdir -p "$(dirname "$DRAFT_HEAD")" || fail "cannot create $(dirname "$DRAFT_HEAD")"
    tmpd=$(mktemp -d "$(dirname "$DRAFT_HEAD")/.dl.XXXXXX") || fail "mktemp failed"
    "$VENV/bin/python" -c 'import sys; from huggingface_hub import hf_hub_download as d; print(d(sys.argv[1], sys.argv[2], local_dir=sys.argv[3]))' \
      "$DRAFT_HF_REPO" "$DRAFT_FILE" "$tmpd" >/dev/null || { rm -rf "$tmpd"; fail "download of $DRAFT_HF_REPO/$DRAFT_FILE failed"; }
    mv -f "$tmpd/$DRAFT_FILE" "$DRAFT_HEAD" && rm -rf "$tmpd" || fail "cannot write $DRAFT_HEAD"
    ok "downloaded $DRAFT_HF_REPO/$DRAFT_FILE"
  fi
  got=$(sha_of "$DRAFT_HEAD")
  if [ -n "$DRAFT_SHA256" ]; then
    [ "$got" = "$DRAFT_SHA256" ] || fail "draft head sha256 $got differs from DRAFT_SHA256 $DRAFT_SHA256"
    ok "draft head $DRAFT_HEAD (sha256 verified)"
  else
    note "draft head $DRAFT_HEAD sha256 $got (DRAFT_SHA256 empty: not compared with a published value)"
  fi
  wd=$(W "sha256sum '$WORKER_DRAFT_HEAD' 2>/dev/null | cut -d' ' -f1")
  if [ "$wd" != "$got" ]; then
    W "mkdir -p '$(dirname "$WORKER_DRAFT_HEAD")'" && scp -q -o BatchMode=yes "$DRAFT_HEAD" "$WORKER_SSH:$WORKER_DRAFT_HEAD" || fail "cannot copy the draft head to the worker"
    [ "$(W "sha256sum '$WORKER_DRAFT_HEAD' | cut -d' ' -f1")" = "$got" ] || fail "draft head copy on the worker differs"
    ok "draft head copied to the worker"
  else
    ok "the worker already holds the same draft head"
  fi
fi
echo
echo "Model and draft head ready on both nodes."
