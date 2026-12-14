# How mtp2 was trained

Self-distillation of the checkpoint's MTP head on Qwen4-35B-A3B's own outputs. The resulting file is
published on Hugging Face ([dschaerer/qengine-mtp2](https://huggingface.co/dschaerer/qengine-mtp2), model
card in `hf/mtp2/README.md`); these scripts are the recipe, kept as they were run.

| Step | Script | What it does |
|---|---|---|
| 1 | `prep_prompts.py`, then `prep_prompts2.py` | collect public prompts (UltraChat 200k, OASST2, Magicoder-OSS-Instruct) through the Hugging Face datasets server into `prompts.jsonl` / `prompts2.jsonl` (fixed seeds; round 2 drops prompts of round 1) |
| 2 | `gen.py URL prompts.jsonl seqs.jsonl THREADS` | the target answers them through a running qengine service (`return_token_ids`), temperature from {0, 0.6, 0.6, 1.0}, top_k 20, top_p 0.95, 15 % with thinking; exact token ids saved |
| 3 | `bench/offline_tp2.sh dump TOKENS PREFIX` | with the service stopped: prompt + answer ids (cut at 2048 tokens, one `name id id ...` line per sequence) through `qengine dump`, which writes the target's hidden states (`PREFIX.hid`, BF16, 16 KB per position) and top-20 logits (`PREFIX.top`) |
| 4 | `mtp_train.py MODEL_DIR PREFIX OUT_DIR --steps 4 --epochs 2` | stage 1 from the checkpoint's head (gives mtp1) |
| 5 | `mtp_train.py MODEL_DIR d1/d,d2/d OUT_DIR --steps 4 --epochs 1.5 --lr 3e-5 --init mtp1.safetensors` | stage 2 on both data sets (gives mtp2) |

Requirements: PyTorch with CUDA and a Transformers build that contains the Qwen4 model code
(`transformers.models.qwen4_exp`; the published run used the Python environment of the
`vllm/vllm-openai:qwen4` image, `docker run --gpus all --ipc host ... --entrypoint python3`), about 70 GB
of GPU memory, and disk for the dumps: **about 16 KB per position** (the second data set alone took
119 GB). The weights of the target are read from the checkpoint and stay frozen; only `mtp.*` tensors
are written.

Held-out top-1 agreement per draft rank after stage 2: 0.765, 0.680, 0.630, 0.595.
