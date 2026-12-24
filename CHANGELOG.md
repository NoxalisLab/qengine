# Changelog

## v0.1.4 (2026-12-24)

Fix in the HTTP front (`server/qengine_server.py`) only. The engine, its settings, its outputs and its speed
are those of v0.1.3.

- **An answer cut by the end of the service is no longer returned as a finished one.** When the engine ended
  while requests were running, v0.1.3 could return the part already generated with `finish_reason: "stop"`
  (and `[DONE]` in a stream), exactly like a complete answer; in the other cases the connection closed without
  a message. Now a request with nothing sent yet gets HTTP 503 (`"type": "unavailable"`) and can be sent again;
  an open stream ends with an `error` event of code 503, without `finish_reason` or `[DONE]`. The same holds
  for requests still waiting for their turn. Answers ended by the model, by a stop string or by `max_tokens`
  are unchanged.
- SIGTERM (`docker stop`, systemd) now stops the service cleanly: new requests get 503, running ones are told
  as above, the engine exits, exit code 0. While the model is loading, the stop is immediate.
- `/health` answers 503 with `"status": "stopping"` during the stop.
- New `tests/server_stop_test.py`: the real front with a fake engine; no model, no GPU, about 20 seconds.

If you use v0.1.3: only `server/qengine_server.py` changed in what the image runs; run `package/install.sh`
again, or copy that file into your own deployment.

### Test of this release

Two DGX Spark, engine built from these sources (identical to v0.1.3), package configuration (4 slots, 32768 tokens,
mtp2). The front ran in the runtime container; `fetch.sh` and `install.sh` were not run again.

- `tests/server_stop_test.py`: 39/39 checks; the v0.1.3 front fails 24 of them.
- `tests/reference_test.py --streams 1,4`: 96/96 generations identical. `tests/api_test.py`: 15/15.
- `docker stop` with 4 answers running and 2 waiting: the 3 plain requests got 503, the 3 streams ended with
  the error event, all within 0.11 s; the text already received was the exact start of the whole answer; exit
  code 0; both ranks ended after 2.5 s.
- SIGTERM while the model was loading, at two moments: head ended after 1.2 and 2.2 s, worker after 3.3 and 3.9 s.
- Speed, v0.1.3 front then this one (French prose and code, 1 and 4 clients, 2 runs each): -0.1 % to +0.4 %,
  same answers.

## v0.1.3 (2026-12-15)

- Prompt processing of the GDN layers rescheduled (`QE_GDN_PREP`, on by default): the causal conv of a
  prompt chunk runs in 16-token tiles of each channel in parallel, the normalised q/k of each key head and
  the alpha/beta gates of each value head are computed once per row, and the state update of token t and
  the decay of token t+1 run as one loop (two independent fma chains, each in the same order as before).
  Same expressions, same order of operations, so the same bits; decode steps keep their kernels.
- bf16-output prompt GEMMs add each row's x12 escapes and round to bf16 in one pass (`QE_GEMM_F2B`, on by
  default; same bits). `QE_GDN_PREP=0` / `QE_GEMM_F2B=0` select the previous kernels.
- Prompt-lookup (n-gram) drafts, **opt-in** (`NGRAM=1` in `qengine.conf`, engine variable `QE_NGRAM`;
  tuning `QE_NGRAM_MIN`, `QE_NGRAM_MAXM`, `QE_NGRAM_WIN`, `QE_NGRAM_K`, `QE_NGRAM_COST`). While one
  request is active, the longest suffix of the sequence that occurred earlier in the prompt or the output
  gives a candidate continuation; it replaces the draft head's chain when its first token is the head's
  own first draft and its expected gain is higher. These are ordinary drafts under the same verification:
  outputs are unchanged (greedy and seeded), only speed changes. Off by default because it is slightly
  slower on requests that do not copy their prompt (see the measurements). The settings are part of the
  start-up handshake.
- Package: new `NGRAM` setting (0 or 1, default 0), passed to both ranks as `QE_NGRAM`.

### Measurements

Development A/B against v0.1.2 on the same pair of machines, one stream, a fresh server per run, the
builds alternated in both orders (v0.1.2, v0.1.3, v0.1.3 + `QE_NGRAM=1`, the same reversed), medians of
the per-request decode rates (6 prompts of 500 tokens per prose/code category, 4 per edit/quote
category), tok/s:

| Build | FR T=0 | FR T=0.6 | EN T=0 | code T=0.6 | edit T=0 | edit T=0.6 | quote T=0 |
|---|---|---|---|---|---|---|---|
| v0.1.2 | 93.5 | 92.5 | 90.9 | 119.2 | 157.6 | 151.5 | 112.0 |
| v0.1.3 | 93.7 | 92.5 | 91.0 | 119.1 | 157.9 | 151.6 | 112.2 |
| v0.1.3, `NGRAM=1` | 93.7 | 92.1 (-0.4 %) | 91.3 | 119.3 | **192.6 (+22.2 %)** | **191.5 (+26.4 %)** | 111.1 (-0.9 %) |

edit: a 3-7 kB Python file in the prompt and the complete modified file asked back (2200 tokens);
quote: a 7000-character technical section summarised with verbatim quotes (700 tokens). 0 text
mismatches between the three configurations. Decode speed is unchanged by the new prompt kernels; the
n-gram drafts gain on edits and lose up to about 1 % elsewhere (up to 1.4 % in earlier runs), which is why
they are not a default.

First-token latency (same prompts in every run, medians of 6, fresh server, both orders): ~2,030-token
prompts 1.232 s -> 1.215 s (-1.4 %), ~5,410-token prompts 3.566 s -> 3.510 s (-1.6 %).

Exactness: offline prompt-path dumps (11 sequences, 18,165 rows up to 7,637 tokens, chunks of 1024 and
512 tokens): hidden states and top-20 logits bit-identical to v0.1.2. Served, with every internal check
on (`QE_LAZY_CHECK=1 QE_FUSE_CHECK=1 QE_SPARSE_SAMPLE=2`), with `QE_NGRAM=0` and with `QE_NGRAM=1`: 24
greedy + 24 seeded references identical alone and with 4 streams, `tests/reference_test.py --streams
1,4` 96/96, 0 check failures.

The install-test benchmark below is the same command as for the earlier releases (see v0.1.2 for which
numbers compare with which).

### Install test of this release

Fresh install from this tree on the same two DGX Spark (driver 580.178.04, CUDA 13.0.88, NCCL 2.31.2 from
the wheel), local checkpoint through `MODEL_DIR` (shared with the worker over NFS), `X12_CHECK=quick`,
`DRAFT_HEAD=auto`:

- `fetch.sh`: 54/54 checkpoint files verified (175 s); x12 lossless on the quick sample (24 matrices,
  3.84 G weights, 0.0176 % escapes); shared checkpoint detected; **mtp2 downloaded from
  huggingface.co/noxalis/qengine-mtp2**, sha256 verified, copied to the worker.
- `install.sh` (464 s including `fetch.sh`): built on the head in 78 s, binary and `data/mtp_hot64.txt`
  copied, same binary sha256 on both nodes.
- `start.sh`: **ready after 149 s** (v0.1.2: 164 s; the second start below: 170 s). Rank 0 loaded in
  67.5 s, rank 1 in 131.0 s (checkpoint read over NFS); warm-up 2.1 s. Handshake ok (71 settings and
  files, including the hot list and the `QE_NGRAM` settings); hot head loaded on both ranks; RDMA exchange
  up, self-test passed.
- `tests/reference_test.py`: **96/96 generations identical to the references**; greedy 107.7 tok/s
  alone, 187.6 with 4 streams; seeded 106.4 and 176.4.
- `tests/api_test.py`: all 15 checks passed.
- `bench/speed.py` (same command as for the earlier releases; median decode tok/s, v0.1.2 in brackets):
  French prose T=0 91.3 (90.7), T=0.6 99.3 (98.5); English prose 91.2 (90.4) / 88.0 (87.7); code
  130.5 (129.5) / 129.2 (128.1); 4 concurrent clients 176.6 (175.4) and 166.5 (165.6) tok/s in total;
  first-token latency median 0.18 / 0.17 s (short prompts). These differences are within the run-to-run
  spread of this benchmark (3 prompts per category).
- Second start with `NGRAM=1` in `qengine.conf`: ready after 170 s, handshake ok on both ranks;
  `tests/reference_test.py` 96/96 identical (greedy 107.1 / 187.0 tok/s, seeded 105.4 / 175.3),
  `tests/api_test.py` 15/15; edit requests (the edit prompts of the A/B above) 191.7 tok/s at T=0 and
  191.0 at T=0.6, French prose T=0 91.9 (4 prompts).

## v0.1.2 (2026-12-15)

- Hot-vocabulary draft head, on by default (`QE_MTP_HOT`): the MTP draft head computes only the logits
  of the 65,569 token ids of `data/mtp_hot64.txt` (the 65,536 most frequent ids of a public corpus plus
  every special token; `tools/mtp_hot_corpus.py` and `tools/mtp_hot_list.py` rebuild it). Drafts only:
  the target and its sampling are unchanged, so outputs are identical; about 0.25 ms less per draft.
  `QE_MTP_HOT=0` turns it off; the list's hash is part of the start-up handshake.
- Faster load: x12 packing on 4 host threads per matrix (`QE_LOAD_THREADS`, same packed bytes) and a
  read-ahead of the next layers (`QE_LOAD_PREFETCH`); the per-layer n-gram (PLE) heads are copied in
  parallel.
- Prompt processing: NCCL transport defaults for the prompt exchanges (`NCCL_QPS=4`,
  `NCCL_NET_CHANNELS=4` in the package), heavy expert lists of the prompt MoE GEMM split in 128-token
  chunks, more independent work per thread in split attention, and the HC mix of prompt chunks without
  the bf16 round trip (`QE_HC_FINISH`). Every change keeps the same bits.
- `Dockerfile`: the image-built target ships `data/mtp_hot64.txt` next to the binary.

### Measurements

Development A/B against v0.1.1 on the same pair of machines, a fresh server per run, the two builds
alternated in both orders, 0 text mismatches between the builds (median decode tok/s): French prose
T=0 93.6 -> 96.5, French prose T=0.6 92.5 -> 95.4, English prose T=0 90.3 -> 93.6, code T=0.6
128.9 -> 133.2; first-token latency of a 1.5k-token prompt 0.87 s (v0.1.1: 0.93 s); time from start to
a ready `/health` about 160 s (v0.1.1: about 259 s). Exactness: 24 greedy + 24 seeded references
identical alone and with 4 streams, with every internal check on (0 failures).

Which numbers are which: the A/B above and the install-test benchmark below use different prompts and
lengths, so their absolute rates differ; compare each with its own column. The install-test benchmark
is always the same command (`bench/speed.py --only single,sweep --limit 3 --max-tokens 1000
--temperatures 0,0.6 --concurrency 1,4 --sweep-requests 8`: 3 prompts per category, 1000 tokens), so
its figures compare across releases. The README's results tables come from the 14/12 comparison with
vLLM (`results/2026-12-14-bench/`), a third protocol.

### Install test of this release

Fresh install from this tree on the same two DGX Spark (driver 580.178.04, CUDA 13.0.88, NCCL 2.31.2 from
the wheel), local checkpoint through `MODEL_DIR` (shared with the worker over NFS), `X12_CHECK=quick`,
`DRAFT_HEAD=auto`:

- `fetch.sh`: 54/54 checkpoint files verified (192 s); x12 lossless on the quick sample; shared
  checkpoint detected; **mtp2 downloaded from huggingface.co/noxalis/qengine-mtp2**, sha256 verified,
  copied to the worker.
- `install.sh`: built on the head in 77 s, binary and `data/mtp_hot64.txt` copied, same binary sha256 on
  both nodes.
- `start.sh`: **ready after 164 s** (v0.1.1: 265 s). Rank 0 loaded in 77.4 s (checkpoint copies 24.9 s,
  x12 packing 15.3 s on 4 threads, PLE heads 13.9 s), rank 1 in 146.1 s (checkpoint read over NFS 86.0 s);
  warm-up 3.1 s. Handshake ok (65 settings and files, including the hot list); hot head loaded on both
  ranks; RDMA exchange up, self-test passed.
- `tests/reference_test.py`: **96/96 generations identical to the references**; greedy 107.0 tok/s
  alone, 186.9 with 4 streams; seeded 105.4 and 174.5.
- `tests/api_test.py`: all 15 checks passed.
- `bench/speed.py` (same command as for v0.1.0 and v0.1.1; median decode tok/s, v0.1.1 in brackets):
  French prose T=0 90.7 (88.2), T=0.6 98.5 (95.4); English prose 90.4 (88.0) / 87.7 (85.6); code
  129.5 (128.0) / 128.1 (123.9); 4 concurrent clients 175.4 (174.5) and 165.6 (166.2) tok/s in total;
  first-token latency median 0.19 / 0.17 s (short prompts).

## v0.1.1 (2026-12-14)

- MoE fusion level 3 on by default (`QE_FUSE_MOE=3`): the shared expert's activation and down
  projection run in the routed down-projection launch. Bit-exact: every element keeps the same
  expression and order (`QE_FUSE_CHECK=1` compares against the unfused kernels).
- Draft depth gate threshold configurable (`QE_DEPTH_THR`, default 2.5, checked by the handshake);
  `QE_MOE_STATS=1` prints expert-usage statistics.
- Warm-up barrier: the ranks wait for each other with an all-reduce before the warm-up, so the log
  separates the wait for the peer from the warm-up itself; READY timing and outputs unchanged.
- Server: after a stop string, `token_ids` (`return_token_ids`) and `completion_tokens` now cover only
  the tokens whose text lies entirely before the stop string (they used to include the tokens past it).
- Server: replies built from the token ids (non-streaming chat, streaming with tools) left the reasoning in
  `content` when the chat template opened thinking in the prompt; the prompt's `<think>` is now passed to
  the checkpoint's parser, and both paths give the same `reasoning_content` and `content`.
- `tests/api_test.py`: new checks with thinking on (reasoning separated from content, streaming equals
  non-streaming) and for `token_ids` after a stop string.
- The v0.1.0 install-test fixes (`start.sh` SSH hang, stop string in non-streaming chat, build once and
  copy, shared-checkpoint detection) are now also in the development branch this release is built from.

### Install test of this release

Fresh install from this tree on the same two DGX Spark (driver 580.178.04, CUDA 13.0.88, NCCL 2.31.2 from
the wheel), local checkpoint through `MODEL_DIR`, `X12_CHECK=quick`, `DRAFT_HEAD=auto`:

- `fetch.sh`: 54/54 checkpoint files verified (173 s); x12 lossless on the quick sample; shared
  checkpoint detected; **mtp2 downloaded from huggingface.co/noxalis/qengine-mtp2**, sha256 verified,
  copied to the worker.
- Build on the head in 80 s, binary copied, same sha256 on both nodes.
- `start.sh`: ready after 265 s; handshake ok (64 settings and files); RDMA exchange up, self-test passed.
- `tests/reference_test.py`: **96/96 generations identical to the references**; greedy 106.0 tok/s
  alone, 185.5 with 4 streams; seeded 105.5 and 174.6.
- `tests/api_test.py`: all 15 checks passed, including the new reasoning and `token_ids` checks.
- `bench/speed.py` (3 prompts per category, 1000 tokens, median decode tok/s): French prose 88.2 (T=0) /
  95.4 (T=0.6), English prose 88.0 / 85.6, code 128.0 / 123.9; 4 concurrent clients 174.5 (T=0) and
  166.2 (T=0.6) tok/s in total, first-token latency median 0.19 / 0.17 s. Same as v0.1.0 within noise (same command as the v0.1.0 install test).

The reasoning fix above was found by this test: a first run of the same tree without it passed the
references and the previous api_test (96/96, same speeds) but showed the reasoning in `content`.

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
