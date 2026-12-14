#!/usr/bin/env python3
"""Self-distillation of Qwen4's MTP draft head on the target's own outputs.

Only the draft head changes: qengine verifies every draft against the BF16 target, so the generated
text is the target's whatever the head proposes. The head is trained the way qengine chains it
(training-time test): step 1 reads the target's hidden state, step k > 1 reads step k-1's output state,
and each step's attention sees the step-1 entries of earlier positions and the entries the chain itself
wrote, exactly as the MTP cache holds them during drafting.

Data (qengine dump): PREFIX.hid bf16 [rows][4*2048], PREFIX.top [rows] x (20 int32 ids, 20 fp32 logits,
lse fp32), PREFIX.idx "name first_row rows", PREFIX.tok "name id id ...".

usage: mtp_train.py MODEL_DIR PREFIX OUT_DIR [--steps K] [--epochs E] [--lr LR] [--eval-only]
"""
import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.qwen4_exp import modeling_qwen4_exp as M
from transformers.models.qwen4_exp import configuration_qwen4_exp as C

H, HC = 2048, 4
HH = H * HC
DK = 20

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("prefix"); ap.add_argument("out")
ap.add_argument("--steps", type=int, default=3)
ap.add_argument("--epochs", type=float, default=2.0)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--maxlen", type=int, default=2048)
ap.add_argument("--eval-frac", type=float, default=0.03)
ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--init", default=None, help="safetensors with mtp.* weights to start from (default: checkpoint)")
ap.add_argument("--step-weights", default="1,0.8,0.64,0.5")
ap.add_argument("--log-every", type=int, default=25)
ap.add_argument("--aux-lr", type=float, default=0.0, help="learning rate of the new aux parameters (default: --lr)")
ap.add_argument("--aux", action="store_true", help="also feed the target's PREFIX.aux layer inputs (zero-initialised projection)")
args = ap.parse_args()
dev = torch.device("cuda")
torch.manual_seed(0); random.seed(0)

# ---------------------------------------------------------------- weights
idx = json.load(open(os.path.join(args.model, "model.safetensors.index.json")))["weight_map"]
def load(names):
    out, by = {}, {}
    for n in names: by.setdefault(idx[n], []).append(n)
    for f, ns in by.items():
        with safe_open(os.path.join(args.model, f), "pt") as g:
            for n in ns: out[n] = g.get_tensor(n)
    return out
cfgd = json.load(open(os.path.join(args.model, "config.json")))["text_config"]
cfgd = {k: v for k, v in cfgd.items() if k not in ("model_type",)}
cfg = C.Qwen4ExpTextConfig(**cfgd)
cfg._attn_implementation = "sdpa"
cfg._experts_implementation = os.environ.get("EXPERTS_IMPL", "grouped_mm")  # one grouped GEMM for all experts


class Attn(nn.Module):
    """Gated full attention of the MTP layer (QSA's indexer selects every token below its 2048 budget)."""
    def __init__(self):
        super().__init__()
        nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.nh, self.nkv, self.hd = nh, nkv, hd
        self.q_proj = nn.Linear(H, nh * hd * 2, bias=False)
        self.k_proj = nn.Linear(H, nkv * hd, bias=False)
        self.v_proj = nn.Linear(H, nkv * hd, bias=False)
        self.o_proj = nn.Linear(nh * hd, H, bias=False)
        self.q_norm = M.Qwen4ExpTextRMSNorm(hd, eps=cfg.rms_norm_eps)
        self.k_norm = M.Qwen4ExpTextRMSNorm(hd, eps=cfg.rms_norm_eps)

    def qkv(self, x, cos, sin):
        B, T, _ = x.shape
        q, gate = torch.chunk(self.q_proj(x).view(B, T, -1, self.hd * 2), 2, dim=-1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, -1, self.hd)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, -1, self.hd).transpose(1, 2)
        q, k = M.apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v, gate.reshape(B, T, -1)

    def out(self, q, ks, vs, mask, gate):
        B, _, T, _ = q.shape
        k = torch.cat(ks, dim=2).repeat_interleave(self.nh // self.nkv, dim=1)
        v = torch.cat(vs, dim=2).repeat_interleave(self.nh // self.nkv, dim=1)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        o = o.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate)
        return self.o_proj(o)


class MTP(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_fc_norm_embedding = M.Qwen4ExpTextRMSNorm(H, eps=cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = M.Qwen4ExpTextRMSNorm(HH, eps=cfg.rms_norm_eps)
        self.fc_embedding = nn.Linear(H, H, bias=False)
        self.fc_hidden = nn.Linear(H, H, bias=False)
        self.attn_hyper_connection = M.Qwen4ExpTextGatedResidual(cfg)
        self.mlp_hyper_connection = M.Qwen4ExpTextGatedResidual(cfg)
        self.self_attn = Attn()
        self.mlp = M.Qwen4ExpTextSparseMoeBlock(cfg)
        self.hyper_connection_mixer = M.Qwen4ExpTextGatedResidual(cfg, use_combine=False)
        if args.aux:
            self.aux_norm0 = M.Qwen4ExpTextRMSNorm(H, eps=cfg.rms_norm_eps)
            self.aux_norm1 = M.Qwen4ExpTextRMSNorm(H, eps=cfg.rms_norm_eps)
            self.fc_aux = nn.Linear(2 * H, H, bias=False)
            nn.init.zeros_(self.fc_aux.weight)

    def names(self):
        """checkpoint name -> parameter"""
        m = {}
        for n, p in self.named_parameters():
            if n.startswith(("pre_fc", "fc_", "hyper_connection_mixer", "aux_")):
                m["mtp." + n] = p
            elif n.startswith("self_attn."):
                m["mtp.layers.0." + n] = p
            else:
                m["mtp.layers.0." + n] = p
        return m

    def pre(self, emb, hid, aux=None):
        """state entering the layer: per stream bf16(fc_hidden(norm(h))_s + fc_embedding(norm(e)) [+ fc_aux(norms of aux)])"""
        e = self.fc_embedding(self.pre_fc_norm_embedding(emb))
        if aux is not None:
            e = e + self.fc_aux(torch.cat([self.aux_norm0(aux[..., 0, :]), self.aux_norm1(aux[..., 1, :])], dim=-1))
        h = self.pre_fc_norm_hidden(hid).unflatten(-1, (HC, H))
        return (self.fc_hidden(h) + e.unsqueeze(-2)).flatten(-2)

    def attn_in(self, S):
        x, hyper, inj = self.attn_hyper_connection(S)
        return x, hyper, inj

    def post(self, attn_out, hyper, inj):
        S = hyper + (attn_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        x, hyper, inj = self.mlp_hyper_connection(S)
        y = self.mlp(x)
        return hyper + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

    def head_in(self, S):
        return self.hyper_connection_mixer(S)


mtp = MTP()
names = mtp.names()
init = {}
if args.init:
    with safe_open(args.init, "pt") as g:
        for n in g.keys(): init[n] = g.get_tensor(n)
else:
    init = load([n for n in names])
missing = [n for n in names if n not in init]
assert all(".aux_" in n or ".fc_aux" in n for n in missing), missing
with torch.no_grad():
    for n, p in names.items():
        if n in missing: print("new parameter (default init):", n, flush=True); continue
        assert tuple(p.shape) == tuple(init[n].shape), (n, p.shape, init[n].shape)
        p.copy_(init[n].float())
mtp = mtp.to(dev).float()
fixed = load(["model.language_model.embed_tokens.weight", "lm_head.weight"])
embed = fixed["model.language_model.embed_tokens.weight"].to(dev)  # bf16 [V][H]
lm_head = fixed["lm_head.weight"].to(dev)                            # bf16 [V][H]
rot = M.Qwen4ExpTextRotaryEmbedding(cfg).to(dev)

# ---------------------------------------------------------------- data
# PREFIX may list several dumps separated by commas; each keeps its own held-out split (same split as when used alone)
PFX = args.prefix.split(",")
HID, TOP, AUX, TOKS = [], [], [], []
ev, tr = [], []
for pi, pf in enumerate(PFX):
    HID.append(np.memmap(pf + ".hid", dtype=np.uint16, mode="r").reshape(-1, HH))
    TOP.append(np.memmap(pf + ".top", dtype=np.uint8, mode="r").reshape(-1, 164))
    AUX.append(np.memmap(pf + ".aux", dtype=np.uint16, mode="r").reshape(-1, 2, H) if args.aux else None)
    tk = {}
    for l in open(pf + ".tok"):
        p = l.split(); tk[p[0]] = [int(x) for x in p[1:]]
    TOKS.append(tk)
    seqs = []
    for l in open(pf + ".idx"):
        n, r0, nr = l.split(); r0, nr = int(r0), int(nr)
        if nr >= 64: seqs.append((n, r0, nr, pi))
    random.Random(1).shuffle(seqs)
    ne = max(8, int(len(seqs) * args.eval_frac)) if args.eval_frac > 0 else 0
    ev += seqs[:ne]; tr += seqs[ne:]
print(f"{len(tr)} training sequences, {len(ev)} held out, {sum(s[2] for s in tr)} training rows", flush=True)


def batch(s):
    n, r0, nr, pi = s
    hid, top, auxm, toks = HID[pi], TOP[pi], AUX[pi], TOKS[pi]
    T = min(nr, args.maxlen)
    h = torch.from_numpy(np.array(hid[r0:r0 + T])).view(torch.bfloat16).to(dev, non_blocking=True)
    tp = np.array(top[r0:r0 + T])
    ids = torch.from_numpy(tp[:, :DK * 4].copy().view(np.int32)).to(dev).long()
    lg = torch.from_numpy(tp[:, DK * 4:DK * 8].copy().view(np.float32)).to(dev)
    lse = torch.from_numpy(tp[:, DK * 8:].copy().view(np.float32)).to(dev)
    t = torch.tensor(toks[n][:T], device=dev)
    ax = torch.from_numpy(np.array(auxm[r0:r0 + T])).view(torch.bfloat16).to(dev)[None] if args.aux else None
    return h.unsqueeze(0), t, ids, lg, lse.squeeze(-1), ax


def masks(T, K):
    """mask[k] [T, k*T]: query (k, p) sees step-1 keys r <= p-k+1 and step-j keys r == p-k+j (j = 2..k)."""
    p = torch.arange(T, device=dev)
    out = []
    for k in range(1, K + 1):
        parts = [(p[None, :] <= (p[:, None] - k + 1))]
        for j in range(2, k + 1):
            parts.append(p[None, :] == (p[:, None] - k + j))
        mk = torch.cat(parts, dim=1)
        mk[:, 0] |= ~mk.any(dim=1)  # rows without any key (never scored) stay finite
        out.append(mk)
    return out


def forward_steps(h, t, K, ax=None):
    """returns per step k: u_k [T][H] (mixer output feeding the LM head), rows valid for scoring."""
    T = h.shape[1]
    pos = torch.arange(T, device=dev)[None]
    cos, sin = rot(h, pos)
    mk = masks(T, K)
    ks, vs, us = [], [], []
    prev = None
    for k in range(1, K + 1):
        # step k row at position p: token t[p+1]; hidden: target h[p] (k = 1) or step k-1's state at p-1
        tok_in = torch.cat([t[1:], t[-1:]])
        emb = embed[tok_in].float()[None]
        hin = h.float() if k == 1 else torch.cat([torch.zeros_like(prev[:, :1]), prev[:, :-1]], dim=1)
        a = None
        if ax is not None:  # features of the chain's base row p-k+1
            a = ax.float() if k == 1 else torch.cat([torch.zeros_like(ax[:, :k - 1]), ax[:, :-(k - 1)]], dim=1).float()
        S = mtp.pre(emb, hin, a)
        x, hyper, inj = mtp.attn_in(S)
        q, kk, vv, gate = mtp.self_attn.qkv(x, cos, sin)
        ks.append(kk); vs.append(vv)
        a = mtp.self_attn.out(q, ks, vs, mk[k - 1], gate)
        S = mtp.post(a, hyper, inj)
        us.append(mtp.head_in(S)[0])
        prev = S
    return us


def step_loss(u, k, t, ids, lg, lse, T):
    """soft cross-entropy against the target's top-20 at row p+1 (predicting t[p+2]); rows p in [k-1, T-3]."""
    lo, hi = k - 1, T - 2
    if hi <= lo: return None, None
    rows = torch.arange(lo, hi, device=dev)
    tot, n, agree, pdraft = 0.0, 0, 0, 0.0
    cov = [0.0] * len(TOPM)
    loss = torch.zeros((), device=dev)
    for c0 in range(0, len(rows), 512):
        r = rows[c0:c0 + 512]
        logits = (u[r].to(torch.bfloat16) @ lm_head.T).float()           # [n][V]
        logq = torch.log_softmax(logits, dim=-1)
        pt = torch.exp(lg[r + 1] - lse[r + 1, None])                       # target probs of its top-20
        pt = pt / pt.sum(-1, keepdim=True)
        loss = loss - (pt * logq.gather(1, ids[r + 1])).sum()
        with torch.no_grad():
            d = logits.argmax(-1)
            agree += (d == ids[r + 1, 0]).sum().item()
            hit = (ids[r + 1] == d[:, None]).float()
            pdraft += (hit * torch.exp(lg[r + 1] - lse[r + 1, None])).sum().item()
            if TOPM and not mtp.training:
                tm = logits.topk(max(1, max(TOPM)), dim=-1).indices
                ptr = torch.exp(lg[r + 1] - lse[r + 1, None])
                for i, m in enumerate(TOPM):
                    if m <= -100:  # greedy drafts, target sampled at temperature (-m-100)/10, top-k 20
                        pT = torch.softmax(lg[r + 1] / ((-m - 100) / 10.0), dim=-1)
                        cov[i] += (hit * pT).sum().item()
                        continue
                    if m < 0:  # sampled drafts at temperature -m/10, top-k 20: acceptance sum_i min(p_i, q_i)
                        tt = -m / 10.0
                        pT = torch.softmax(lg[r + 1] / tt, dim=-1)
                        ql = logits / tt
                        qk = ql.topk(20, dim=-1)
                        qT = torch.zeros_like(ql).scatter_(1, qk.indices, torch.softmax(qk.values, dim=-1))
                        cov[i] += torch.minimum(pT, qT.gather(1, ids[r + 1])).sum().item()
                        continue
                    hm = (ids[r + 1][:, :, None] == tm[:, None, :m]).any(-1).float()
                    cov[i] += (hm * ptr).sum().item()
        n += len(r)
    return loss / n, (n, agree, pdraft, cov)


sw = [float(x) for x in args.step_weights.split(",")]


TOPM = [int(x) for x in os.environ.get("EVAL_TOPM", "").split(",") if x]
SRC = {}
if os.environ.get("EVAL_SRC") and os.path.exists(os.environ["EVAL_SRC"]):
    for l in open(os.environ["EVAL_SRC"]):
        d = json.loads(l); SRC["s%d" % d["i"]] = "%s/t%s" % (d["src"].split("-")[0], d["temp"])


def evaluate():
    mtp.eval(); st = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in ev:
            g = SRC.get(s[0], "all") if s[3] == 0 else "set%d" % (s[3] + 1)
            h, t, ids, lg, lse, ax = batch(s)
            us = forward_steps(h, t, args.steps, ax)
            for k in range(1, args.steps + 1):
                _, m = step_loss(us[k - 1], k, t, ids, lg, lse, h.shape[1])
                if not m: continue
                for key in ({g, "all"}):
                    a = st.setdefault((key, k), [0, 0, 0.0, [0.0] * len(TOPM)])
                    a[0] += m[0]; a[1] += m[1]; a[2] += m[2]
                    for i in range(len(TOPM)): a[3][i] += m[3][i]
    mtp.train()
    lines = []
    for key in sorted({k for k, _ in st}):
        parts = []
        for k in range(1, args.steps + 1):
            n, a, p, c = st.get((key, k), [0, 0, 0.0, []])
            parts.append(f"s{k} top1 {a / max(1, n):.3f} p {p / max(1, n):.3f}" + "".join(f" c{m} {x / max(1, n):.3f}" for m, x in zip(TOPM, c)))
        lines.append(f"[{key} n={st[(key, 1)][0]}] " + " | ".join(parts))
    return "\n".join(lines)


if ev: print("before:", evaluate(), flush=True)
if args.eval_only: raise SystemExit
params = [p for p in mtp.parameters()]
p_aux = [p for n, p in mtp.named_parameters() if n.startswith(("aux_", "fc_aux"))]
p_main = [p for n, p in mtp.named_parameters() if not n.startswith(("aux_", "fc_aux"))]
opt = torch.optim.AdamW([{"params": p_main, "lr": args.lr}] + ([{"params": p_aux, "lr": args.aux_lr or args.lr}] if p_aux else []), betas=(0.9, 0.95), weight_decay=0.0)
total = int(len(tr) * args.epochs / args.accum)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(i, total) / total)))
os.makedirs(args.out, exist_ok=True)
it, t0, run = 0, time.time(), 0.0
order = []
while len(order) < total * args.accum:
    o = tr[:]; random.shuffle(o); order += o
order = order[:total * args.accum]
for i, s in enumerate(order):
    h, t, ids, lg, lse, ax = batch(s)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        us = forward_steps(h, t, args.steps, ax)
        loss = 0.0
        for k in range(1, args.steps + 1):
            l, _ = step_loss(us[k - 1], k, t, ids, lg, lse, h.shape[1])
            if l is not None: loss = loss + sw[k - 1] * l
    (loss / args.accum).backward()
    run += float(loss.detach())
    if (i + 1) % args.accum == 0:
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True); sched.step(); it += 1
        if it % args.log_every == 0:
            print(f"{time.strftime('%H:%M:%S')} update {it}/{total}, loss {run / (args.log_every * args.accum):.4f}, lr {sched.get_last_lr()[0]:.2e}, {time.time() - t0:.0f} s", flush=True)
            run = 0.0
        if it % 400 == 0 or it == total:
            if ev: print("eval:", evaluate(), flush=True)
            sd = {n: p.detach().to(torch.bfloat16).cpu().contiguous() for n, p in mtp.names().items()}
            save_file(sd, os.path.join(args.out, "mtp.safetensors"))
print("TRAINDONE", flush=True)
