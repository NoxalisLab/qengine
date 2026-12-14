# qengine development log (history, 10-12 December 2026)

> Historical notes kept as they were written. Figures, file names and the "not done yet" list below are
> superseded: the current state is in the top-level README.md and in CHANGELOG.md.

A dedicated inference engine for Qwen4-35B-A3B in BF16, written from scratch in CUDA (no vLLM, no PyTorch).
It runs on one DGX Spark or tensor-parallel over both Sparks (NCCL over the ConnectX-7 RoCE link).

## Layout

- `spec/`: the reference semantics of each block (hyper-connections, MoE, Gated DeltaNet, QSA, PLE, MTP),
  established from the reference implementation, including every bf16 rounding point.
- `src/`: `engine.cu` (loading, tensor-parallel split, forward pass, CUDA graphs, modes),
  `blocks.cuh` and `kernels.cuh` (kernels), `safetensors.hpp` (mmap checkpoint reader).
- (tools of that time, since replaced by `bench/fidelity/` and `package/`, are not part of this release)
- `bench/gemv_bw.cu`: memory bandwidth probe.

## Build (on a Spark)

    nvcc -O3 -std=c++17 -arch=sm_121a --extended-lambda -I../nccl -L../nccl -lnccl -o ../qengine engine.cu

The NCCL library and header are copied out of the vLLM image into a local `nccl/` directory.

## Results (2026-12-10, greedy, prompt of 8 tokens)

| Setup | Decode | Quality vs vLLM BF16 (1698 positions) |
|---|---|---|
| 1 Spark | 27.8 tok/s | top-1 94.6 %, 10 decisive, ppl 2.866 (ref 2.860) |
| 2 Sparks, TP2 | 37.7–42.7 tok/s | top-1 95.1 %, 11 decisive, ppl 2.866 |
| 2 Sparks, TP2, x12 weights, fast cores | 49.5 tok/s over 800 tokens (19.6–21 ms) | top-1 95.05 %, 8 decisive, ppl 2.862 |

| 2 Sparks, TP2, x12, MTP drafts (K=2) | **65.1 tok/s** (1.88 tokens per step, 28.8 ms per step) | output identical to greedy decoding (401/401 tokens) |

| 2 Sparks, + segmented graphs, expert ownership, PLE table on GPU | plain 54.3 tok/s; **spec K=1 72.6 tok/s, K=2 71.4 tok/s** | output identical to greedy decoding (401/401) |

**Exchanges outside graphs**: an NCCL allreduce captured in a CUDA graph measured 43 us for 8 KB against
18 us issued on the stream, whatever the NCCL settings; a step is replayed as graph segments with the
exchanges issued in between.

**Expert ownership**: each GPU holds every routed expert and computes 4 of each token's 8 (whole
experts); the exchange carries one partial routed sum and the shared-expert partial per token (16 KB)
instead of one vector per expert (72 KB). 73 GB of device memory per node with the PLE table.

**PLE table on the GPU**: each node keeps 8 of the 16 n-gram heads in device memory (20.5 GB), gathers
its rows on the GPU and exchanges them (2 KB per token). The worker reads the model over NFS, and cold
rows cost up to 23 ms per step when the table was only memory-mapped.

**Speculative decoding (`qengine spec MODEL PROMPT N K`)**: the MTP head drafts K tokens, the target
verifies K+1 tokens in one step and keeps the longest matching prefix. Every kernel computes a token
the same way whatever the number of tokens in the step, so the output is bit-for-bit the target's own
greedy sequence (checked against plain decoding). Rejected tokens are rolled back from per-token
snapshots of the recurrent states (GDN state and conv history, PLE history). The draft head is a
4-bit copy of the LM head used only for proposals: it changes nothing in the output, and measured
acceptance is the same as with the BF16 head (44 % per position at K=2, 63 % at K=1).

Step cost (two Sparks, distinct tokens): 18.5 ms for 1 token, +3.3 ms per extra token; one MTP row 1.5 ms.

**x12 weights**: in every tensor of this model, 15 consecutive exponent values hold about 99.97 % of
the weights. Each weight is stored as one byte (sign and mantissa) plus a 4-bit exponent code, and the
0.025 % outside the window are kept in a per-row list and added exactly. The weights are bit-identical
to the checkpoint; the GPU reads 1.5 bytes per weight instead of 2.

**Fast cores**: the GB10 CPU mixes Cortex-X925 (cores 5-9, 15-19) and slower A725 cores. If the host
thread or NCCL's proxy thread lands on a slow core, a step goes from 20 to 29 ms; `run_tp2.sh` pins both
ranks with `taskset` (override with `QE_CPUS`).

vLLM's own prefill-versus-decode disagreement on the same probe is about 4.7 % not-first, so both setups
are within the reference's own numerical noise.

## Not done yet

- QSA indexer: attention is exact only while the context stays within 2048 tokens; longer contexts are refused.
- Fused MoE kernel, lower-latency exchanges than NCCL, PLE table on the GPU.
