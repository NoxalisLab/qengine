# qengine

An inference engine for one model on one kind of machine: **Qwen4-35B-A3B in strict BF16 on two NVIDIA
DGX Spark (GB10)** joined by their ConnectX-7 port. Written from scratch in C++/CUDA (no PyTorch, no vLLM
in the serving path), it splits every layer across the two machines (tensor parallelism 2 over RoCE
RDMA), and serves an OpenAI-compatible HTTP API.

- **Strict BF16.** The checkpoint's BF16 weights are used as they are, with no quantisation. While loading,
  they are repacked into a lossless 12-bit form ("x12": sign and mantissa in one byte, a 4-bit exponent
  code, the rare weights outside the exponent window kept verbatim), which cuts the memory traffic of a
  decode step by a quarter while the GPU computes with exactly the checkpoint's values.
- **Exact speculative decoding.** A small draft head (MTP) proposes up to 7 tokens per step and the full
  model verifies them. Drafting never changes the output: greedy outputs are identical with any number of
  drafts and any load, and a sampled output is fixed by its seed whatever the drafts and the load. The
  published speeds use **mtp2**, a draft head we retrained for this engine (downloaded by the installer from
  Hugging Face, [noxalis/qengine-mtp2](https://huggingface.co/noxalis/qengine-mtp2)). Optional prompt-lookup
  drafts (`NGRAM=1`) copy continuations from earlier text: faster on answers that repeat the prompt (code
  edits), off by default; same verification, same outputs.
- **Reproducible by default.** A sampled request without a seed gets one derived from the request
  (`QE_AUTO_SEED=1`), so the same request gives the same answer; the seed used is returned.

Status: v0.1.4 (first public release v0.1.0 on 14/12/2026). Measured on one pair of machines by the author; not yet reproduced
by a third party. Every figure below carries its conditions.

## Results (14 December 2026, same day, same machines, one engine at a time)

Qwen4-35B-A3B BF16, 2 DGX Spark, tensor parallel 2 for both engines, same prompts, sampling parameters and
seeds, thinking disabled, measured client-side over the streaming API. vLLM "tuned" is the best vLLM
configuration we found (MTP speculation with 2 tokens, NVFP4 draft head, FP8 KV cache, our GEMM patches;
see [`bench/README.md`](bench/README.md) and [`baselines/vllm/`](baselines/vllm)). Full data, scripts,
excluded runs and their reasons: [`results/2026-12-14-bench/`](results/2026-12-14-bench) (report in French,
tables in [`tables.md`](results/2026-12-14-bench/tables.md)).

**Single stream, decode tokens/s** (median of 3 runs, [min-max]):

| Case | qengine | vLLM tuned (FP8 KV) | vLLM, BF16 KV | qengine / vLLM tuned |
|---|---|---|---|---|
| Code, T=0, 1000 tokens | 130.8 [130.1-131.3] | 83.5 [83.2-83.6] | 80.9 | 1.57x |
| Code, T=0.6, 1000 tokens | 123.8 [116.2-129.3] | 81.5 [80.2-81.6] | 80.3 | 1.52x |
| French prose, T=0, 1000 tokens | 91.7 [91.1-92.3] | 60.6 [59.8-61.1] | 61.4 | 1.51x |
| English prose, T=0, 1000 tokens | 88.5 [88.1-89.0] | 63.2 [62.8-63.5] | 61.6 | 1.40x |
| English prose, T=0.6, 1000 tokens | 82.9 [80.7-86.5] | 62.2 [60.6-62.5] | 60.1 | 1.33x |

Across the 12 single-stream cases (3 kinds of text, 500 and 1000 tokens, T=0 and 0.6): **1.28x to 1.57x**.

**Concurrency** (16 distinct prompts, 400 tokens, total tokens/s): 1.50x at 1 request, 1.38x at 2,
1.20-1.21x at 4 (177 against 146 tok/s at T=0), 1.21-1.23x at 8 (both engines serve 4 at a time).

**Reproducibility.** With fixed seeds, qengine re-produced three multi-agent coding projects identically
(every answer byte for byte, 3 pairs of runs out of 3). vLLM did not reproduce its outputs with the same
seeds once several requests ran together (0 identical answers out of 32).

**End-to-end projects** (4 agents writing and testing code at once, then integration; median wall time
of 3 runs, all runs successful on both engines): Eval Arena 76.7 s against 121.5 s, RAG Pocket 133.8 s
against 144.1 s, **MCP Forge: vLLM faster**, 104.3 s against 119.9 s.

### Honest limits

- **Cold start.** About 150-170 s from `start.sh` to a ready `/health` in the v0.1.3 install test (149 and
  170 s; v0.1.2: 164 s, v0.1.1: about 265 s): the weights are repacked to x12 at load (rank 0 loaded in
  68-84 s from its local disk, rank 1 in 131-151 s with the checkpoint read over NFS), then the start-up warm-up (`QE_WARMUP=1`, default) makes
  both ranks wait for each other and run one untimed prompt (3 s). Without it (`QE_WARMUP=0`, or the build measured on 14/12) the first
  burst of long requests after a start stalled for 50-80 s (first-token latency 45-65 s); with it, the
  first-burst first-token latency fell from 66.6 s to 3.2 s (median) in our validation. vLLM has no such
  stall (1.3-2.1 s).
- **Concurrent prefill.** qengine computes prompts one after the other: when 4 agents send ~1200-token
  prompts at once, the first token arrives later than with vLLM (median 2.64 s, max 4.68 s, against
  1.09 s and 4.03 s).
- **Power.** At comparable GPU utilisation (88-92 %), qengine draws ~55 W per GB10 against ~34 W for vLLM
  (nvidia-smi averages during the projects): it gets its speed by keeping the GPU busier.
- **Wall time of a project** depends first on how many tokens the agents write and how many correction
  rounds they need, not only on the engine: the raw speed advantage does not always show (MCP Forge).
- **Scope.** Four sequences at a time (`QE_SLOTS=4`, the sources allow 8), 32768 tokens of context per
  sequence as configured (the model allows more; nothing above 32768 was measured), text only, GB10
  (`sm_121a`) only, exactly two machines. The single-node mode (`QE_WORLD=1`) exists but is not
  packaged or tested.
- The 14/12 figures were measured on the `integration` build. The releases add the fused MoE kernels
  (level 3 since v0.1.1), the sparse sampler, the start-up warm-up, the hot-vocabulary draft head
  (v0.1.2) and faster prompt kernels for the GDN layers (v0.1.3), all on by default, and the opt-in
  prompt-lookup drafts (v0.1.3); their own install-test figures are in [CHANGELOG.md](CHANGELOG.md).

## Requirements

| | |
|---|---|
| Machines | 2 NVIDIA DGX Spark (GB10, 128 GB unified memory each; the engine uses both GPUs entirely) |
| Link | one direct ConnectX-7 QSFP cable between them, RoCE, an IPv4 address on each end of that link (published setup: 200 Gb/s, MTU 9000) |
| OS / driver | DGX OS (Ubuntu 24.04); tested with NVIDIA driver 580.178.04 |
| CUDA | CUDA toolkit 13.0 (`nvcc` V13.0.88 tested; it must accept `-arch=sm_121a`) on both nodes |
| Packages | `libibverbs-dev`, `rsync`, `python3-venv`, `taskset` (util-linux) on both nodes; Docker with the NVIDIA runtime and `curl` on the head |
| Access | key-based SSH from the head to the worker (`ssh -o BatchMode=yes` must work) |
| Disk | about 110 GB per node for the checkpoint, 2 GB for the draft head and the build |
| Network | Hugging Face (checkpoint and draft head) and PyPI (NCCL wheel, `huggingface_hub`), unless you provide the files |

## Quickstart

On the head node:

```bash
git clone https://github.com/NoxalisLab/qengine && cd qengine
cp package/qengine.conf.example package/qengine.conf && $EDITOR package/qengine.conf   # replace every CHANGE_ME
package/install.sh       # checks, model + mtp2 download and verification, copy to the worker, build on both nodes
package/start.sh         # starts both ranks; returns when GET /health answers (about 3 minutes: load + warm-up)
python3 tests/reference_test.py --url http://127.0.0.1:8010   # 24 greedy + 24 seeded outputs vs references
```

What `install.sh` does, in order (each step prints `ok` / `FAIL` / `note` lines and can be re-run):

1. `package/fetch.sh`: if `MODEL_DIR` already holds the checkpoint, it is used as is (**already have the
   model? point `MODEL_DIR` at it: nothing is downloaded**); otherwise `Qwen/Qwen4-35B-A3B` is downloaded
   into it (about 106 GiB, resumable). Every file's sha256 is checked against Hugging Face's published
   hashes and recorded in `MODEL_DIR/SHA256SUMS`; the x12 packing is checked lossless on the real weights
   (`tools/verify_model.py x12`, `X12_CHECK=quick|full|off`); the checkpoint is copied to the worker with
   rsync if its copy is missing or differs, and the worker's copy is verified against the same sums; the
   draft head `mtp2.safetensors` is downloaded from `DRAFT_HF_REPO`, checked against `DRAFT_SHA256`, and
   copied to the worker.
2. Checks on both nodes: `nvcc`, GPU compute capability 12.1, libibverbs headers, link interface and
   address, RoCE devices and port state, `/dev/infiniband`, memory, same checkpoint index and same draft
   head on both nodes.
3. NCCL (`nccl.h`, `libnccl.so.2`) from NVIDIA's wheel `nvidia-nccl-cu13==2.31.2` (or out of a Docker
   image, `NCCL_IMAGE`) into `QE_DIR/nccl` on both nodes. NCCL is not redistributed by this repository.
4. The engine is built on the head (`nvcc -O3 -std=c++17 -arch=sm_121a --extended-lambda ... -lnccl -libverbs`,
   about a minute; log in `QE_DIR/log/build.log`) and the binary is copied to the worker: both ranks
   must run the very same binary, and two nvcc builds of the same sources are not byte-identical.
   A hash of the sources is compiled in as the build id. `--build-both` builds on each node instead.
5. The head's runtime image (`package/Dockerfile.runtime`: CUDA runtime base, Python HTTP front and its
   pinned libraries; binary, NCCL and model are mounted at run time) unless `QE_IMAGE` already exists.

`install.sh --check` runs only the checks and changes nothing. `install.sh --no-fetch` skips step 1.

## Production

**systemd** (recommended): [`package/qengine-head.service.in`](package/qengine-head.service.in) is a unit
template for the head (instructions in its header). It starts rank 1 on the worker over SSH and rank 0
with the HTTP front in a container on the head, restarts both when either exits, and does not retry
when the machines are occupied by another engine (`start.sh` exit status 3).

```bash
sed -e "s|@PKG_DIR@|$PWD/package|g" -e "s|@USER@|$USER|g" package/qengine-head.service.in \
  | sudo tee /etc/systemd/system/qengine-head.service
sudo systemctl daemon-reload && sudo systemctl enable --now qengine-head
```

`package/status.sh` shows the containers, processes, `/health`, binary hashes and anything else that
occupies the machines; `package/stop.sh` stops only what `start.sh` started.

The HTTP front listens on `API_HOST:API_PORT` (default `127.0.0.1:8010`). Keep it on 127.0.0.1 behind a
reverse proxy, or set `API_KEY_FILE` (a file holding one bearer key, `chmod 600`) before binding it to
another address. An alternative container-only path (Docker Compose, binary built inside the image) is
in [`deploy/`](deploy) and [`Dockerfile`](Dockerfile); it is not the configuration that was measured.

## Configuration

`package/qengine.conf` (from [`package/qengine.conf.example`](package/qengine.conf.example), every key
commented there) holds the site values; the scripts turn them into the engine's environment.

| Key | Default | Meaning |
|---|---|---|
| `HEAD_IP`, `WORKER_IP` | required | addresses of the two ends of the direct ConnectX-7 link |
| `WORKER_SSH` | required | `user@host` of the worker as seen from the head |
| `IFNAME`, `IB_HCA` | required | link interface and its RoCE devices (on DGX Spark typically `enp1s0f1np1` and `rocep1s0f1,roceP2p1s0f1`) |
| `RDMA_DEV` | first of `IB_HCA` | RoCE device of the engine's own RDMA exchange |
| `MODEL_DIR`, `WORKER_MODEL_DIR` | required, same | checkpoint directory on each node |
| `HF_MODEL_REPO`, `HF_MODEL_REVISION` | `Qwen/Qwen4-35B-A3B`, `main` | where `fetch.sh` downloads the checkpoint when `MODEL_DIR` is empty |
| `SYNC_MODEL` | 1 | copy and verify the checkpoint on the worker; 0: you provide it (NFS, own copy) |
| `X12_CHECK` | quick | x12 losslessness check at install: quick (2 files), full, off |
| `QE_DIR`, `WORKER_QE_DIR` | required, same | install directory (binary, NCCL, sources, logs, Python venv) |
| `DRAFT_HEAD`, `WORKER_DRAFT_HEAD` | auto | `auto`: `QE_DIR/drafts/mtp2.safetensors`, downloaded; a path; empty: the checkpoint's own MTP head |
| `DRAFT_HF_REPO`, `DRAFT_SHA256` | `noxalis/qengine-mtp2`, published hash | source and expected sha256 of mtp2 |
| `NCCL_IMAGE`, `NCCL_WHEEL` | empty, `nvidia-nccl-cu13==2.31.2` | where NCCL comes from |
| `NVCC` | `/usr/local/cuda/bin/nvcc` | compiler |
| `QE_IMAGE` | `qengine:runtime` | head runtime image (built if missing) |
| `CPUS` | `5-9,15-19` | cores both ranks are pinned to (the GB10's Cortex-X925 cores) |
| `API_HOST`, `API_PORT`, `SERVED_NAME`, `API_KEY_FILE` | `127.0.0.1`, 8010, `qengine`, none | HTTP front |
| `CTRL_PORT` | 18600 | TCP control connection between the ranks |
| `SLOTS`, `MAX_CONTEXT`, `DRAFTS`, `BATCH_ROWS` | 4, 32768, 4, 8 | sequences at once, context per sequence, drafts per step, rows per shared step |
| `PREFIX_GATE`, `RDMA`, `MOE_WHOLE` | 2, 1, 1 | draft gate mode, direct RDMA exchange, whole-expert placement |
| `NCCL_QPS`, `NCCL_NET_CHANNELS` | 4, 4 | NCCL queue pairs per connection and channels per peer for the prompt exchanges (NCCL's own defaults: 1, 2) |
| `NGRAM` | 0 | 1: prompt-lookup (n-gram) drafts (`QE_NGRAM`): faster when the answer copies long parts of the prompt, slightly slower otherwise; outputs unchanged |
| `EXTRA_ENV` | empty | any other engine variable, `K=V K=V`, applied to both ranks |

Every engine and HTTP-front variable (`QE_*`), with its default and meaning, is documented in
[`docs/CONFIGURATION.md`](docs/CONFIGURATION.md). The most useful ones:

| Variable | Default | Meaning |
|---|---|---|
| `QE_AUTO_SEED` | 1 | sampled request without `seed`: seed derived from the request (same request, same output); 0: random |
| `QE_DRAFTS` | 4 | drafts per step when the request names none (1-7) |
| `QE_WARMUP` | 1 | warm-up before READY (the ranks wait for each other, then one untimed prompt of about 3 s; removes the cold-start stall of the first requests); 0 disables |
| `QE_STEP_AHEAD` | 1 | rank 0 sends the next step's control line during the current step |
| `QE_MTP_HOT` | `data/mtp_hot64.txt` | hot vocabulary of the draft head (65.5k token ids): faster drafts, same outputs; 0 disables |
| `QE_NGRAM` | 0 (package: `NGRAM`) | 1: prompt-lookup drafts while one request is active (same verification, same outputs) |
| `QE_GDN_PREP`, `QE_GEMM_F2B` | 1, 1 | faster prompt kernels for the GDN layers and the bf16-output GEMMs (same bits; 0 selects the previous ones) |
| `QE_LOAD_THREADS`, `QE_LOAD_PREFETCH` | 4, 1 | parallel x12 packing and read-ahead at load (same packed bytes) |
| `QE_LAZY_HEAD` | 1 (serve) | exact LM head through a low-precision pre-pass and a proven error bound |
| `QE_SPARSE_SAMPLE`, `QE_TRIM`, `QE_DEPTH_GATE`, `QE_FUSE_MOE` | 1, 1, 1, 3 | sparse sampler, trimmed grids, depth gate, fused MoE kernels (same outputs; 0 turns each off) |
| `QE_MAX_QUEUE`, `QE_DEFAULT_MAX_TOKENS`, `QE_STALL_SECONDS` | 64, 4096, 600 | HTTP front limits |
| `QE_RDMA_TIMEOUT_MS`, `QE_PEER_GRACE_MS` | 5000, 2000 | exit when the peer stops answering, so a supervisor restarts both |

## API

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, streaming
(`"stream": true`, SSE) or not.

```bash
curl http://127.0.0.1:8010/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qengine","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

Any OpenAI client works with `base_url="http://127.0.0.1:8010/v1"` (and `api_key` set to your key, or any
string without one).

| Parameter | Status |
|---|---|
| `messages`, `prompt`, `model`, `stream`, `stream_options.include_usage` | supported |
| `max_tokens`, `max_completion_tokens`, `stop` | supported |
| `temperature`, `top_p`, `top_k`, `seed` | supported; defaults from the checkpoint's `generation_config.json`; `top_k` capped at 1024; `top_p` without `top_k` considers the 1024 most likely tokens |
| `tools` (tool calls parsed with the checkpoint's own parser), `chat_template_kwargs` (passed to the chat template, e.g. `enable_thinking`), `reasoning_content` in replies | supported |
| `"qengine": {"drafts": K}` | extension: drafts per step for this request (1-7) |
| `"return_token_ids": true` | extension: `prompt_token_ids` and `token_ids` in a non-streaming choice |
| reply field `"qengine": {"seed": N, "seed_source": "request" \| "auto" \| "random"}` | extension: send `"seed": N` back to replay a sampled output |
| `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `min_p`, `logit_bias`, `logprobs`, `top_logprobs`, `n` > 1, `best_of`, `response_format`, `echo`, `suffix`, `min_tokens`, `ignore_eos`, `stop_token_ids`, `use_beam_search`, `tool_choice` other than `auto`, guided / structured outputs | **not supported: refused with HTTP 400**, never silently ignored; their neutral values (penalties 0, `repetition_penalty` 1, `n` 1, ...) are accepted |
| images, audio, video | not supported (text only) |

Beyond `QE_MAX_QUEUE` waiting requests the front answers 503. An answer cut because the server stops or its
engine ends is never returned as a finished one: 503 if nothing was sent, otherwise a last `error` event in
the stream, without `finish_reason` or `[DONE]`.

## Exactness and reproducibility

"Exact" here means: **drafting, batching and expert placement never change what the engine's own BF16
arithmetic outputs.** It does not mean bit-identical to another implementation (all BF16 engines round
differently).

- **Weights:** x12 is lossless by construction; `tools/verify_model.py x12` re-checks it on your copy of
  the weights, with the decoding rule of the GPU kernels (on the published checkpoint: all 1019 BF16
  matrices, 56.82 G weights, decoded exactly; 0.0221 % of them stored as escapes).
- **Greedy:** a draft is kept only if it equals the model's own first choice, so the output is the same
  with 1 or 7 drafts, alone or among other requests, with mtp2 or with the checkpoint's head.
- **Sampling:** the token at a position is drawn from the model's filtered distribution with that
  position's random number (from the seed), and a draft is accepted when it equals that token: sampled
  outputs follow the model's distribution exactly, and a seed fixes the output whatever the load and the
  draft schedule. `QE_AUTO_SEED=1` gives seedless requests a seed derived from their content.
- **Against other implementations:** teacher-forced on 8 texts (1698 positions) against the Hugging Face
  implementation in FP32, qengine agrees on the first token at 96.11 %, Hugging Face BF16 at 96.35 %,
  vLLM BF16 cache at 95.76 %, vLLM FP8 cache at 95.52 %: all BF16 computations sit at the same distance
  from FP32 ([`results/2026-12-13-fidelity-fp32.json`](results/2026-12-13-fidelity-fp32.json)).

The guarantee rests on both ranks running the same binary with the same settings: at start-up they
compare the build id, the exchange protocol, every setting that must match, the draft-head file and the
checkpoint's file list, and refuse to serve on any difference.

## Tests

With the service running:

```bash
python3 tests/reference_test.py --url http://127.0.0.1:8010              # shipped references, ~8 min
python3 tests/api_test.py http://127.0.0.1:8010                           # API behaviour, refusals, streaming
python3 tests/server_stop_test.py                                         # cut answers; needs no engine, no GPU
python3 tests/exactness_test.py run --url http://127.0.0.1:8010 --model qengine --out exactness.json   # 214 prompts, drafts and concurrency
python3 tests/seeded_test.py --url http://127.0.0.1:8010 --model qengine --out seeded.json             # seeds under load
```

`reference_test.py` sends the 24 prompts of `bench/prompts.py` greedily (400 tokens) and with fixed seeds
(T=0.6, top_k 20, top_p 0.95, 300 tokens), one at a time and four at a time, and requires every token id
to equal [`tests/references/`](tests/references) (recorded on 13 December 2026 and matched by every
build since). It exits 0 only if all 96 generations match, and prints the aggregate rate of each pass.

## Benchmarks

```bash
python3 bench/speed.py --url http://127.0.0.1:8010 --model qengine --conf package/qengine.conf --out q.json
python3 bench/speed.py --url http://127.0.0.1:8010 --model qengine --only single --limit 3 --max-tokens 500   # 2-minute check
```

Run the same script unchanged against any other OpenAI-compatible engine on the same machines to compare.
[`bench/README.md`](bench/README.md) covers the concurrency sweep, time to first token, multi-turn, the
four-agent build, the fidelity pipeline and the exact vLLM configurations; the scripts of the 14/12
comparison are in [`results/2026-12-14-bench/scripts/`](results/2026-12-14-bench/scripts).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `start.sh` exits 3, "refusing to start: the machines are not free" | another engine (a `qengine` process, a vLLM container, anything matching `BUSY_NAME_RE` / `BUSY_IMAGE_RE`) runs on a node: the BF16 model needs both machines entirely. Stop it first |
| Both ranks log `handshake mismatch: <item>: rank 0 has ..., rank 1 has ...` then `FATAL: the two ranks do not match ... refusing to start` | the two ranks do not run the same binary, settings, draft head or checkpoint file list. The message names the item: rerun `install.sh` (same sources on both nodes), put engine variables in `EXTRA_ENV` (applied to both ranks), check `DRAFT_HEAD` |
| `both ranks fall back to the NCCL exchange; whole-expert placement (QE_MOE_WHOLE) is off` in the logs | the direct RDMA exchange could not be set up or failed its start-up self-test on one node (device name, GID, `/dev/infiniband`, memlock limit): both ranks then use NCCL for the exchanges. The service works, slower, and whole-expert placement is off. Check `RDMA_DEV` (`ls /sys/class/infiniband`), the port state (`ibv_devinfo`), and that `QE_RDMA_GID` is not set to a wrong index |
| `install.sh --build-both`: "the two builds differ" | expected with nvcc: run `install.sh` without `--build-both` (the head's binary is copied to the worker) |
| A rank exits during serving with a peer timeout | the other rank died or the link dropped; the survivor exits within `QE_RDMA_TIMEOUT_MS` so that systemd restarts both |
| The first requests after a start are very slow | `QE_WARMUP=0` was set (cold start, see limits): leave the warm-up on, or send a short request first |
| HTTP 400 "not supported by qengine, and not ignored silently" | the request uses a parameter from the unsupported list; omit it or send its neutral value |
| HTTP 503 | more than `QE_MAX_QUEUE` requests are waiting, the model is still loading, or the server is stopping (`the server is stopping: ...`): send the request again |
| A stream ends with an `error` event of code 503, without `finish_reason` or `[DONE]` | the server stopped, or its engine ended, before the end of this answer: the text received is incomplete, send the request again |
| `fetch.sh`: checksum FAIL | a file of the checkpoint is corrupt or incomplete: delete it and rerun (downloads resume) |
| Logs | head: `docker logs qengine` (container `HEAD_CONTAINER`); worker: `WORKER_QE_DIR/log/worker.log` |

## Repository layout

| Path | Content |
|---|---|
| `src/` | the engine: `engine.cu` (single translation unit: loading, tensor-parallel split, forward pass, CUDA graphs, modes `serve`, `score`, `dump`, `generate`, `bench`), kernels (`kernels.cuh`, `blocks.cuh`, `gemm_x12.cuh`, `fuse1.cuh`), sampling (`sampling.cuh`, `sparse14.cuh`, `depth14.cuh`), serving loop (`serve.cuh`), RDMA exchange (`rdma.cuh`, `whole.cuh`), start-up handshake and watchdog |
| `server/` | OpenAI-compatible HTTP front (starts rank 0 as a child process) |
| `package/` | configuration template, `install.sh`, `fetch.sh`, `start.sh`, `stop.sh`, `status.sh`, runtime image, systemd unit |
| `tools/` | `verify_model.py` (checkpoint sha256 verification and x12 losslessness check), `mtp_hot_corpus.py` and `mtp_hot_list.py` (how `data/mtp_hot64.txt` was built) |
| `data/` | `mtp_hot64.txt`: the draft head's hot vocabulary, one token id per line |
| `tests/` | `reference_test.py` and its references, `api_test.py`, `server_stop_test.py` (cut answers; no GPU, no model, Linux), `exactness_test.py`, `seeded_test.py`, `sampler_test.py`, `test_sparse.cu` |
| `bench/` | speed benchmark, four-agent build, output captures, fidelity pipeline, distribution tests |
| `results/` | the 14/12 benchmark (raw data, summaries, scripts) and the 13/12 fidelity measurement |
| `baselines/vllm/` | how the vLLM baseline was launched (launcher, configuration template, patches) |
| `training/mtp2/` | how the mtp2 draft head was trained (data collection, generation, training script) |
| `hf/mtp2/` | model card of the draft head on Hugging Face |
| `spec/` | reference semantics of each block of the model, with every BF16 rounding point |
| `deploy/`, `Dockerfile`, `Makefile` | container-only build and Compose deployment; developer build |
| `docs/` | full configuration reference, development log (history) |

## Licence and acknowledgements

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Qwen4-35B-A3B is a model by the Qwen team
(Alibaba Cloud) under Apache-2.0; it is not part of this repository and its licence applies to your copy.
The mtp2 draft head is derived from it and published under the same licence.

The sparse sampler, the trimmed state-kernel grids, the draft depth gate and the fused MoE kernels
(`src/sparse14.cuh`, `src/depth14.cuh`, `src/fuse1.cuh`, the `QE_TRIM` path) are patches by Codex
(OpenAI's coding agent), reviewed, measured and integrated by the author.
