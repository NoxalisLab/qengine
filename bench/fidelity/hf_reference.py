#!/usr/bin/env python3
"""FP32 reference: the Hugging Face Transformers implementation of the model, on CPU, one layer at a time.

  hf_reference.py capture --model MODEL_DIR --tokens probe.tok --dtype fp32 --out cap_fp32.json
        teacher-forced next-token predictions at every position of the token file (fidelity.py tokens),
        in the capture format fidelity.py compare reads
  hf_reference.py probs --model MODEL_DIR --greedy q_greedy.json --dtype fp32 --out reference.json
        exact sampling probabilities (temperature 0.8, top-k 20, top-p 0.95 by default) of the first
        generated token of prompts 0, 10, 16 and 4, and of the second one given qengine's first
        greedy token, for dist.py --fp32

--dtype fp32: the checkpoint's BF16 parameters cast to FP32, FP32 activations: no rounding of
activations anywhere; this is the arbiter the BF16 engines are measured against.
--dtype bf16: the same code with BF16 parameters and activations: the distance of a straightforward
BF16 implementation to the FP32 reference, i.e. the noise floor of BF16 arithmetic itself.

Environment: PyTorch, safetensors and a Transformers build that contains the model
(transformers.models.qwen4_exp). The published run used the Python environment of the vLLM image, on
CPU, with the checkpoint mounted read-only; no GPU and no engine is involved. The model is never
loaded whole: one decoder layer at a time, only the embedding rows needed, eager attention, a full
causal forward pass per text. Expect tens of minutes on the 20 cores of a GB10 (not measured precisely).

Derived from the capture and reference scripts written for the 13 December 2026 comparison
(an earlier internal experiment); paths and sampling settings became arguments.
"""
import argparse
import json
import sys
from pathlib import Path


def run_layers(model_dir, token_lists, dtype_name, threads, log):
    """Final hidden states (after the hyper-connection mixer), one [length, hidden] tensor per token list,
    and the output head matrix."""
    import torch
    from safetensors import safe_open
    from transformers.models.qwen4_exp import configuration_qwen4_exp as C
    from transformers.models.qwen4_exp import modeling_qwen4_exp as M

    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)
    root = Path(model_dir)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    config = json.loads((root / "config.json").read_text())["text_config"]
    config.pop("model_type", None)
    cfg = C.Qwen4ExpTextConfig(**config)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    prefix = "model.language_model."

    def get(key):
        with safe_open(root / index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    class SparseLookup(torch.nn.Module):
        # The checkpoint splits the PLE table into contiguous shards; read only the rows needed.
        def __init__(self, base):
            super().__init__()
            self.weight = torch.empty(0)
            self.base = base

        def forward(self, ids):
            def read(i):
                return get(self.base + f".shard_{i}.weight")
            count, width = read(0).shape
            out = torch.empty(*ids.shape, width, dtype=dtype)
            for i in torch.unique(ids // count).tolist():
                mask = (ids // count) == i
                out[mask] = read(i)[ids[mask] % count].to(dtype)
            return out

    def load(layer, base):
        weights = {}
        for key in layer.state_dict():
            w = get(base + key)
            weights[key] = w.to(dtype) if w.is_floating_point() else w
        layer.load_state_dict(weights, assign=True, strict=True)
        for k, v in layer.named_buffers():
            if v.is_meta:
                raise RuntimeError(k)
        return layer.eval()

    states = []
    rot = M.Qwen4ExpTextRotaryEmbedding(cfg)
    embed = get(prefix + "embed_tokens.weight")
    for t in token_lists:
        ids = torch.tensor([t])
        length = len(t)
        h = embed[ids].to(dtype).repeat(1, 1, cfg.hc_count)
        pos = torch.arange(length).view(1, 1, -1).expand(3, 1, -1)
        mask = torch.full((1, 1, length, length), torch.finfo(dtype).min, dtype=dtype).triu(1)
        states.append([h, rot(h, pos), mask, ids])
    del embed

    for i in range(cfg.num_hidden_layers):
        name = prefix + f"layers.{i}."
        with torch.device("meta"):
            layer = M.Qwen4ExpTextDecoderLayer(cfg, i)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = SparseLookup(name + "ple.ple_embedding.ngram_embedding")
        load(layer, name)
        for state in states:
            h, rope, mask, ids = state
            y = layer(h, position_embeddings=rope, attention_mask=mask, conv_mask=None, cache=None, ple_input_ids=ids)
            assert y.isfinite().all() and y.dtype == dtype, y.dtype
            state[0] = y
        del layer
        log(f"layer {i + 1}/{cfg.num_hidden_layers}")

    mix = load(M.Qwen4ExpTextGatedResidual(cfg, use_combine=False), prefix + "hyper_connection_mixer.")
    lm = get("lm_head.weight").to(dtype)
    return [mix(state[0])[0] for state in states], lm


def capture(a, log):
    import torch
    items = [line.split() for line in Path(a.tokens).read_text().splitlines() if line.strip()]
    names = [x[0] for x in items]
    tokens = [list(map(int, x[1:])) for x in items]
    assert len(set(names)) == len(names), "duplicate text names in the token file"
    log(f"{len(names)} texts, {sum(len(t) - 1 for t in tokens)} positions")
    hidden, lm = run_layers(a.model, tokens, a.dtype, a.threads, log)
    out = {}
    for name, h, sequence in zip(names, hidden, tokens):
        x = h[:-1]
        rows = []
        for lo in range(0, len(x), 64):
            lp = torch.log_softmax((x[lo:lo + 64] @ lm.T).float(), dim=-1)
            vals, keys = lp.topk(2, dim=-1)
            for j in range(len(lp)):
                tok = sequence[lo + j + 1]
                rows.append(dict(actual=str(tok), lp=float(lp[j, tok]),
                                 top=[[str(int(keys[j, k])), float(vals[j, k])] for k in range(2)]))
        assert len(rows) == len(sequence) - 1
        out[name] = rows
    return out


def probs(a, log):
    import torch
    qs = json.load(open(a.greedy, encoding="utf-8"))
    idx = [int(x) for x in a.prompts.split(",")]
    tokens = [qs[i]["prompt_ids"] + qs[i]["ids"][:1] for i in idx]
    hidden, lm = run_layers(a.model, tokens, a.dtype, a.threads, log)
    out = {}
    for p, h, t in zip(idx, hidden, tokens):
        z = (h[-2:] @ lm.T).float()
        for j in (0, 1):
            v, k = z[j].topk(a.top_k)
            prob = torch.softmax(v / a.temperature, 0)
            keep = int((prob.cumsum(0) < a.top_p).sum()) + 1
            out[f"{p}/{j + 1}"] = dict(ids=k.tolist(), logits=v.tolist(), kept=keep,
                                      prob=torch.softmax(v[:keep] / a.temperature, 0).tolist())
        out[f"{p}/2"]["given"] = t[-1]  # position 2 is conditional on this first token
    out["settings"] = dict(dtype=a.dtype, temperature=a.temperature, top_k=a.top_k, top_p=a.top_p)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for m in ("capture", "probs"):
        p = sub.add_parser(m)
        p.add_argument("--model", required=True, help="checkpoint directory")
        p.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
        p.add_argument("--threads", type=int, default=6)
        p.add_argument("--out", required=True)
        if m == "capture":
            p.add_argument("--tokens", required=True, help="token file from fidelity.py tokens")
        else:
            p.add_argument("--greedy", required=True, help="q_greedy.json from outputs.py greedy")
            p.add_argument("--prompts", default="0,10,16,4")
            p.add_argument("--temperature", type=float, default=0.8)
            p.add_argument("--top-k", type=int, default=20)
            p.add_argument("--top-p", type=float, default=0.95)
    a = ap.parse_args()

    def log(msg):
        print(msg, file=sys.stderr, flush=True)
    out = capture(a, log) if a.mode == "capture" else probs(a, log)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, allow_nan=False)
    log("wrote " + a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
