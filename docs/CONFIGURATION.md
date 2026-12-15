# Configuration reference

All variables below are read from the environment. With the package (`package/`), set the site values in
`package/qengine.conf` (see `package/qengine.conf.example`): the scripts turn them into the variables of
the first table and pass them to both ranks; put any other engine variable in `EXTRA_ENV` (space-separated
`K=V`, applied to both ranks). Rank 0's node also runs the HTTP front, which reads the `(front)` variables.

The defaults of the bare engine are not the measured configuration (1 slot, a 262144-token context, the
checkpoint's own draft head): the package always sets the first block explicitly. The two ranks compare
every setting that must match at start-up (`src/handshake.cuh`) and refuse to serve on a difference.

Set by the package:

| Variable | Default in the sources | Package | Meaning |
|---|---|---|---|
| `QE_WORLD` | 1 | 2 | number of machines |
| `QE_RANK` | 0 | 0 head, 1 worker | which half of the split this process holds |
| `QE_CTRL_HOST` | none (rank 0 listens on every address; rank 1 requires it) | `HEAD_IP` | control connection between the ranks |
| `QE_CTRL_PORT` | 18600 | `CTRL_PORT` | its TCP port |
| `QE_SLOTS` | 1 (maximum 8; the HTTP front and the container entrypoint default to 4) | 4 | sequences decoded together; each has its own caches |
| `QE_MAX_CONTEXT` | 262144 (rounded up to a multiple of 1024) | 32768 | context capacity per sequence, in tokens |
| `QE_BATCH_ROWS` | 8 | 8 | rows (tokens being verified) per shared step when several sequences run |
| `QE_MTP_WEIGHTS` | unset: the checkpoint's head | `DRAFT_HEAD` | safetensors file of the draft head |
| `QE_MTP_HOT` | `data/mtp_hot64.txt` next to the binary, when present | copied by `install.sh` | hot vocabulary of the draft head: it computes only the logits of the listed token ids (one id per line; the shipped list holds the 65,536 most frequent ids of a public corpus plus every special token, built by `tools/mtp_hot_corpus.py` and `tools/mtp_hot_list.py`), every other draft logit is -inf. Drafts only: the target and its sampling are unchanged, so outputs are identical; acceptance and speed change. `0`: off; a path: another list. The list's hash is part of the handshake |
| `NCCL_IB_QPS_PER_CONNECTION`, `NCCL_NCHANNELS_PER_NET_PEER` | NCCL's (1, 2) | 4, 4 (`NCCL_QPS`, `NCCL_NET_CHANNELS`) | NCCL transport of the prompt exchanges (send/receive of fp32 partial sums, the same sums whatever the values): 4/4 cut the exchange of an 1800-token prompt from 140 to 118 ms |
| `QE_PREFIX_GATE` | 2 | 2 | 0: fixed draft count. 1: a greedy 4-draft chain stops when the head's own confidence falls under 0.4. 2: one active sequence drafts as long as the expected gain is positive |
| `QE_RDMA` | 1 | 1 | direct RDMA exchange between the ranks; 0: NCCL send/receive |
| `QE_RDMA_DEV` | first device of `NCCL_IB_HCA`, else `rocep1s0f1` | `RDMA_DEV` | RoCE device of that exchange (may differ between the nodes) |
| `QE_MOE_WHOLE` | 1 | 1 | steps of 2 to 5 rows: each routed expert is computed by one rank (needs `QE_RDMA=1`) |
| `QE_NGRAM` | 0 | 0 (`NGRAM`) | 1: prompt-lookup (n-gram) drafts while one sequence is active. After the draft head's first pass of a step, the longest suffix of the sequence (prompt and generated tokens) that occurred earlier gives a candidate continuation, the tokens that followed its most recent occurrence; it replaces the head's chain when its first token is the head's own first draft and its expected gain is higher. Ordinary drafts under the same verification: outputs are unchanged, only speed changes. Faster when the answer copies long parts of the prompt (code edits: +21 % at T=0, +26 % at T=0.6 in our measurements), about 0.5-1.4 % slower on other requests, hence off by default. Part of the handshake |
| `QE_DRAFTS` (front) | 4 | 4 | drafts per step when a request names none (1 to 7) |
| `QE_MODEL_DIR` (front) | required | `/model` | checkpoint directory |
| `QE_ENGINE` (front) | `qengine` beside the front, then `PATH` | `/se/qengine` | engine binary |
| `QE_HOST`, `QE_PORT` (front) | 127.0.0.1, 8000 | `API_HOST`, `API_PORT` | HTTP address |
| `QE_SERVED_NAME` (front) | name of the model directory | `SERVED_NAME` | model id in the API |
| `QE_API_KEY` (front) | empty: no authentication | from `API_KEY_FILE` | bearer key |

Other variables of the HTTP front: `QE_MAX_QUEUE` (64; waiting requests before HTTP 503),
`QE_DEFAULT_MAX_TOKENS` (4096), `QE_STALL_SECONDS` (600; no engine output for this long during a
request: the front exits so that the supervisor restarts both ranks), `QE_AUTO_SEED` (1: a sampled
request without `seed` gets a seed derived from the request, sha256 of the prompt token ids and of the
effective temperature, top_p, top_k, max_tokens and stop, so the same request gives the same output;
only the seed is chosen this way, the sampling rule and the distribution are unchanged; 0: a random
seed; an explicit `seed` always wins; the seed used is returned in `"qengine": {"seed", "seed_source"}`).

Other engine variables (put them in `EXTRA_ENV`; they apply to both ranks):

| Variable | Default | Meaning |
|---|---|---|
| `QE_NCCL_ID` | unset | file through which rank 0 hands the NCCL id to rank 1; unset: over the control connection |
| `QE_GATE_CONT`, `QE_GATE_KEEP`, `QE_GATE_KMAX` | 0.4, 0.25, 7 | gate mode 2: continue drafting while the chain's confidence is at least CONT, do not verify a draft under KEEP, at most KMAX drafts |
| `QE_NGRAM_MIN`, `QE_NGRAM_MAXM`, `QE_NGRAM_WIN` | 3, 16, 16384 | with `QE_NGRAM=1`: shortest and longest suffix looked up, and how many of the last tokens are searched |
| `QE_NGRAM_K`, `QE_NGRAM_COST` | 7, `16.5,2.15,1.04` | with `QE_NGRAM=1`: longest n-gram continuation, and the step cost model in ms (fixed part, per draft row, per chained head pass) from which its length is chosen with the request's measured n-gram acceptance |
| `QE_GATE_SAMPLED` | 0 | 1: gate mode 2 also for sampled requests (measured slower) |
| `QE_ADAPTIVE` | 1 | choose the draft count per step from the measured acceptance |
| `QE_KCOST` | `19.5,4.6` | cost model of a step in ms (fixed part, per draft row) used by that choice |
| `QE_SAMPLED_DRAFTS` | 0 | 1: draw drafts from the head's distribution instead of its first choice (no gain measured) |
| `QE_RDMA_GID` | automatic (the IPv4-mapped entry) | GID index of the RoCE port |
| `QE_RDMA_BLOCKS` | 8 | GPU blocks of the RDMA exchange kernel |
| `QE_RDMA_CPU` | unset | pin the RDMA proxy thread to this core |
| `QE_RDMA_TIMEOUT_MS` | 5000 | an exchange not answered by the peer for this long: exit with an error (0: wait for ever) |
| `QE_PEER_GRACE_MS` | 2000 | the peer closed the control connection: exit after this long |
| `QE_RDMA_SELFTEST_FAIL`, `QE_RDMA_FAULT_SEQ` | unset | fault injection: that rank fails its RDMA self-test / that exchange is announced with a wrong format |
| `QE_EXCHANGE` | 1 | 0: NCCL all-reduce instead of send/receive for two ranks |
| `QE_PREFILL_CHUNK` | 1024 | prompt tokens per step through the tensor-core path; 8 or less: decode kernels |
| `QE_LOAD_THREADS` | 4 | host threads packing each matrix to x12 at load (rows split in contiguous ranges; the same bytes as one thread, checked with `QE_LOAD_SUM=1`, which prints a checksum of the packed weights). Load only, per rank (1 to 16) |
| `QE_LOAD_PREFETCH` | 1 | a helper thread reads the next two layers' tensors into the page cache while the current one is packed (overlaps disk or NFS reads with packing). Reads only, per rank; 0: off |
| `QE_WARMUP` | 1 | before READY: both ranks synchronise, then run one untimed prompt (a full chunk and a tail) and reset the slot. The ranks wait for each other with an all-reduce barrier, so the log tells the wait for the peer from the warm-up itself. Without it the first requests after a start waited 45-70 s for rank 1 to finish setting up. Outputs unchanged; 0 turns it off |
| `QE_PROMPT_CACHE`, `QE_PROMPT_CACHE_LEN` | 4, 4096 | prompts whose end state is kept, and their maximum length; reused only by a request with exactly the same prompt tokens |
| `QE_SHARE_PROMPT` | 1 | a prompt equal to the one just computed starts from it |
| `QE_GEMM_ROWS` | 16 | prompt chunks above this many rows use tensor-core GEMM for the dense matrices |
| `QE_GEMV_ROWS` | 64 | prompt chunks above this many rows use the grouped expert GEMM |
| `QE_PROMPT_PARITY_ROWS`, `QE_PARITY_ROWS` | 6, off | row counts from which experts are placed by parity, for prompts and for decode steps |
| `QE_PROMPT_OWN` | 0 | 1: prompt experts given to the GPUs by load |
| `QE_BALANCE` | 1 | per-step balancing of expert groups between the ranks |
| `QE_FUSE_UP`, `QE_FUSE_NORM`, `QE_HC_W`, `QE_HC_FINISH`, `QE_SPLIT_ATTN`, `QE_PDL` | 1 | kernel variants, same bits; 0 selects the previous kernel of each (`QE_HC_FINISH=0`: prompt chunks round the HC up projection to bf16 before the mix, as before) |
| `QE_GDN_PREP`, `QE_GEMM_F2B` | 1 | prompt-chunk kernels, same bits: `QE_GDN_PREP` runs the GDN causal conv in 16-token tiles, prepares the normalised q/k and the alpha/beta gates once per row and fuses the two loops of the recurrence (same expressions, same order of operations); `QE_GEMM_F2B` makes the bf16-output prompt GEMMs add each row's x12 escapes and round to bf16 in one pass. Decode steps keep their kernels. 0 selects the previous kernels |
| `QE_PDL_LINES` | unset | restrict programmatic dependent launch to source-line ranges (diagnosis) |
| `QE_LAZY_HEAD` | 1 in `serve`, 0 in the other modes | exact LM head through a low-precision pre-pass and an anchored threshold shared by the ranks: only the tokens a selection can keep get exact logits, the same bits as the full head (4 then 6 bits; `4` / `6`: both passes at that width) |
| `QE_LAZY_MAXROWS` | 8 | the lazy head serves target steps of at most this many rows; larger steps (several streams) take the full head. Speed only |
| `QE_LAZY_KMAX` | 63 | a larger `top_k`, and top-p without top-k, use the full head for that row |
| `QE_LAZY_CHECK` | 0 | 1: also computes the full head and stops the engine at the first difference (test) |
| `QE_LAZY_STATS`, `QE_LAZY_AB` | off | survivor statistics; per-request on/off schedule of the lazy head (tests) |
| `QE_SPARSE_SAMPLE` | 1 | solo sampled rows served by the lazy head draw from the exact survivors only (32 score/id pairs per rank) instead of the whole vocabulary; same draws. 2: also run the full sampler and exit on any difference (test). 0: off |
| `QE_TRIM` | 1 | a step of one non-prompt segment launches the GDN/PLE state kernels with one grid row instead of the maximum, and with whole experts the shared SiLU activation and the BF16 pack share one launch. Same arithmetic per element. 0: off |
| `QE_DEPTH_GATE` | 1 | solo sampled requests with 4 drafts draft further only while the draft head's top-1/top-2 logit gap is at least `QE_DEPTH_THR` (2: a draw-aware threshold). Speed only: the verified tokens are unchanged. 0: off |
| `QE_DEPTH_THR` | 2.5 | threshold of `QE_DEPTH_GATE=1` on the draft head's top-1/top-2 logit gap. Speed only; must match on both ranks (handshake) |
| `QE_FUSE_MOE` | 3 | whole-expert MoE path (steps of 2-5 rows): 1 fuses router top-k with placement and the expert up projection with its activation; 2 also computes the shared expert's projection in the same launch; 3 also computes the shared expert's activation and down projection in the routed down-projection launch. Every element is computed by the same expression in the same order. 0: unfused kernels |
| `QE_FUSE_CHECK` | 0 | 1: the unfused kernels also run on shadow buffers and every fused result is compared bit for bit; exit on any difference (test) |
| `QE_MOE_STATS` | 0 | diagnostics: counts the distinct experts per layer used by steps of 2-5 rows and prints the averages at exit (rank 0). Outputs unchanged |
| `QE_STEP_AHEAD` | 1 | rank 0 sends the next step's control line while the current step computes (rank 1 no longer starts each step 0.45 ms late); admissions and cancels take effect one step later; outputs unchanged. Read by rank 0 only |
| `QE_ALLOC` | 2 | drafts of a step shared by several sequences: 2 = per-sequence confidence gate (`QE_BGATE_CONT` 0.8, `QE_BGATE_KEEP` 0.65) within `QE_ALLOC_ROWS` (16) rows; 1 = cost-model allocation (`QE_STEP_COST`, `QE_CHAIN_COST`); 0 = as before. Speed only |
| `QE_BALANCE_ROWS`, `QE_HC_FUSE_ROWS` | 16 | steps of up to this many rows use the expert-group balancing / the fused HC kernel (same bits) |
| `QE_GRAPH_RX` | 0 | 1: a step of 2 to 5 rows runs as one CUDA graph with its RDMA exchanges inside |
| `QE_COUPLED_DRAFTS` | 0 | Gumbel-coupled drafts (experiment; with it a seed no longer fixes the output across schedules) |
| `QE_STEP_STATS`, `QE_ROWSTAT`, `QE_DRAFT_STATS` | off | step timing, step cost by rows, per-request draft statistics |
| `QE_PREFETCH_MB` | 0 | weight prefetch (no gain measured) |
| `QENGINE_NO_GRAPHS` | unset | set: no CUDA graphs |
| `QE_SCORE_CHUNK` | 8 in `score`, 512 in `dump` | positions per step of the offline modes |
| `QE_PROF`, `QE_PROF_ROWS`, `QE_SEGTIME`, `QE_AUX_LAYERS`, `QE_ATT_EXACT`, `QE_GEMM_BENCH`, `QE_BENCH_T` | off | profiling and measurement switches |
| `QE_NO_COMM` | unset | timing experiment: skips the exchanges and gives wrong results. Never set it |

`QE_ROLE`, `QE_CPUS`, `QE_IMAGE`, `QE_MODEL_DIR_HOST` are read by the container-only path in `deploy/`
(Compose), `QE_OFFLINE_ENV` by `bench/offline_tp2.sh`.

