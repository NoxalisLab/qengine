# vLLM baseline

How vLLM was run for the comparisons of `results/` and `bench/README.md`: the same model, the same two
machines, tensor parallel 2 over the same link. Not needed to run qengine.

| File | Purpose |
|---|---|
| `bin/serve.py` | starts vLLM on both nodes (Docker, image `vllm/vllm-openai:qwen4`), `start` / `stop`; reads `config.env` in this directory |
| `config.example.env` | site values: copy to `config.env` and replace every `CHANGE_ME` (`WORKER_REPO` = this directory on the worker) |
| `patches/` | modified vLLM files mounted read-only over the image's own (`manifest.json` maps each to its target) |

The configurations of the published tables:

```bash
python3 bin/serve.py start                                   # "vLLM tuned": patches, MTP 2 tokens (NVFP4 draft head), FP8 KV cache
python3 bin/serve.py start --drop=--kv-cache-dtype --drop=--attention-config.indexer_kv_dtype   # same, BF16 KV cache
python3 bin/serve.py start --no-patch --spec none            # stock vLLM, no speculative decoding
python3 bin/serve.py stop
```

The patches (Apache-2.0, upstream SPDX headers kept, changes described at the top of each file):
`low_latency_gemm.py` adds skinny-GEMM plans for hidden size 2048 (tuned on GB10); `model.py` and
`ngram_speculator.py` differ from stock only when `QPERF_EMPTY_SLOTS=1` is set, `mtp_speculator.py` only
when `QPERF_HYBRID_NGRAM` is set (neither was set for the published comparisons). The image tag
`vllm/vllm-openai:qwen4` was the vLLM build available for this model at the time (reported version
`0.1.dev26393+gf247de72b`, image digest prefix `sha256:b20a53a612d5`).
