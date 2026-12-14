# Changelog

## Upcoming

Validated on the development machines (24 greedy + 24 seeded references identical, alone and with 4
streams) but not part of this release (committed after its install test, or not yet committed):

- Warm-up barrier (`integration` 00cbb3f): the start-up wait uses an all-reduce barrier, so the log splits
  the time correctly between waiting for the peer and the warm-up; same READY timing, outputs unchanged.
- `QE_FUSE_MOE=3` as default and a configurable draft-depth threshold (`QE_DEPTH_THR`), bit-exact.

## v0.1.0 (2026-12-14)

First public release.

- Engine: Qwen4-35B-A3B in strict BF16 on two DGX Spark (GB10), tensor parallel 2, direct RoCE RDMA
  exchange with NCCL fallback, whole-expert placement for steps of 2-5 rows, lossless 12-bit ("x12")
  weight packing at load time, CUDA graphs, 4 concurrent sequences, 32768-token context as packaged.
- Exact speculative decoding with the MTP head (up to 7 drafts, adaptive draft count and confidence
  gate); greedy outputs and seeded samples independent of drafts, load and draft head.
- Reproducible sampling by default (`QE_AUTO_SEED=1`); the seed used is returned with every reply.
- On by default: step-ahead control lines (`QE_STEP_AHEAD`), exact lazy LM head (`QE_LAZY_HEAD`),
  sparse sampler (`QE_SPARSE_SAMPLE`), trimmed state-kernel grids (`QE_TRIM`), draft depth gate
  (`QE_DEPTH_GATE`) and fused MoE kernels (`QE_FUSE_MOE=2`); each can be turned off with 0, none
  changes an output.
- Start-up warm-up before READY (`QE_WARMUP=1`): about 45-70 s more at start-up, and the first burst of
  requests no longer stalls (first-token latency of the first burst 66.6 s -> 3.2 s median).
- Robustness: start-up handshake of build, settings, draft head and checkpoint between the ranks; peer
  watchdog; per-step consistency check of rank 1 against rank 0; unsupported request parameters refused
  with HTTP 400.
- OpenAI-compatible HTTP front (chat and completions, streaming, tools, `return_token_ids`).
- Packaging: `package/install.sh` (download and sha256 verification of the checkpoint and of the mtp2
  draft head, x12 losslessness check, copy to the worker, build once and copy the binary), `start.sh`,
  `stop.sh`, `status.sh`, systemd unit; Compose alternative in `deploy/`.
- Tests: `tests/reference_test.py` with recorded references (24 greedy + 24 seeded generations),
  `exactness_test.py`, `seeded_test.py`, `sampler_test.py`, `api_test.py`.
- Benchmarks and data of the 14 December 2026 comparison with vLLM (`results/2026-12-14-bench/`).

### Install test of this release

Fresh install from this tree on two DGX Spark (DGX OS, driver 580.178.04, CUDA 13.0.88), local
checkpoint reused through `MODEL_DIR` (no download), `X12_CHECK=quick`, NCCL 2.31.2 from the wheel:

- `fetch.sh`: 54/54 checkpoint files verified against the Hugging Face hashes (190 s); x12 lossless on
  the quick sample, and in a separate full run on all 1019 BF16 matrices (56.82 G weights, 0.0221 %
  escapes, 1467 s on 2 cores); the worker's view of the checkpoint (shared over NFS in this setup)
  detected, nothing copied; mtp2 sha256 verified on both nodes.
- Build on the head in 72 s, binary copied to the worker, same sha256 on both nodes.
- `start.sh`: ready after 281 s (load, then a warm-up of 82.6 s); handshake ok (60 settings and files);
  RDMA exchange up, self-test passed.
- `tests/reference_test.py`: **96/96 generations identical to the references** (24 greedy and 24
  seeded, each alone and 4 at a time). Aggregate rates: greedy 105.9 tok/s alone, 184.9 with 4
  streams; seeded 105.4 and 174.9.
- `bench/speed.py` (3 prompts per category, 1000 tokens, median decode tok/s): French prose 88.2 (T=0) /
  95.5 (T=0.6), English prose 87.8 / 85.6, code 127.8 / 124.3; 4 concurrent clients 174.3 (T=0) and
  165.9 (T=0.6) tok/s in total, first-token latency median 0.19 s.
- `tests/api_test.py`: all 12 checks pass after the stop-string fix below (re-run with the fixed front:
  ready after 271 s, references again 96/96, api_test "all checks passed").

Fixed during the install test: `start.sh` hung while starting rank 1 (a backgrounded `&&` list kept the
SSH session open); a non-streaming chat reply ignored a stop string (the message was rebuilt from the
token ids, which go past the stop); `install.sh` now builds once and copies the binary (two nvcc builds
of the same sources are not byte-identical); `fetch.sh` detects a checkpoint shared between the nodes.
