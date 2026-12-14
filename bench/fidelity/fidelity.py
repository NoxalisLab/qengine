#!/usr/bin/env python3
"""Per-token fidelity on fixed texts (teacher forcing): token files, comparison, paired bootstrap.

  fidelity.py tokens MODEL_DIR OUT.tok [--texts TEXTS.jsonl] [--thinking]
        tokenise texts with the checkpoint's tokenizer: one line per text, "name id id id ...".
        Default: the 8 probe texts of quality_probe.py (this directory) (1698 predicted positions, the published
        measurement). --texts: any number of texts, one JSON object per line, either
          {"name": "x", "text": "..."}                       plain text
          {"name": "x", "messages": [{"role": ..., ...}]}    a conversation, put through the chat
                                                             template (--thinking: with thinking enabled)
        Needs `transformers` and the checkpoint (run it in the head's runtime image, bench/README.md).
  fidelity.py texts OUT.jsonl --from-dir DIR [--chunk-chars 4000] [--max-texts 200]
        build a TEXTS.jsonl from your own corpus: every text file under DIR, cut into chunks.
  fidelity.py from-outputs CAPTURE.json OUT.tok
        token file from the sequences a service really produced (bench/outputs.py greedy or seeded):
        chat-templated prompt plus generated tokens, no tokenizer needed.
  fidelity.py compare REFERENCE OTHER [--json OUT.json] [--expect-positions 1698]
        how far OTHER is from REFERENCE. Each side is a capture JSON (hf_reference.py capture, or
        baselines/vllm/bin/quality_probe.py capture for an OpenAI endpoint with prompt_logprobs) or the text output
        of `qengine score` (lines: name pos target lp id1 lp1 id2 lp2).
  fidelity.py paired REFERENCE A B [--resamples 10000] [--json OUT.json]
        is A closer to REFERENCE than B? Paired bootstrap over texts: texts are resampled with
        replacement (positions inside a text are not independent), and the difference A - B of
        top-1 agreement, decisive disagreements per 1000 positions and mean |dlp| is reported with
        its 95 % interval. An interval that contains 0 means the data do not separate A from B.

Every engine reads the same tokens, so each position is a separate measurement of the same
next-token prediction. Reported for OTHER against REFERENCE:
  top-1 agreement   share of positions where both rank the same token first
  decisive          positions where they differ although REFERENCE preferred its own first token by
                    more than 0.5 nat (a factor 1.65 in probability); the rest are near-ties
  mean / worst |dlp| absolute difference of the log-probability given to the actual next token
  ppl               perplexity of each side on the texts
A position where the two sides do not hold the same actual token is a misalignment (different
tokenisation): the comparison is then void and the exit status is 1.

Scale. The published comparison (8 texts, 1698 positions) cannot separate engines that differ by a
few positions: 96.11 % against 95.76 % is 6 positions. Use 100 texts or more (20000 positions and
up), plain and chat-templated, and `paired`, before ranking engines.
"""
import argparse
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def probe_texts():
    sys.path.insert(0, HERE)
    from quality_probe import TEXTS
    return TEXTS


def load_tokenizer(model_dir):
    # The checkpoint's tokenizer code imports xgrammar inside a function qengine never calls;
    # transformers refuses remote code with a missing import. Tolerate that one module (as the server does).
    import transformers.dynamic_module_utils as dmu
    from transformers import AutoTokenizer
    check = dmu.check_imports

    def check_optional(filename):
        try:
            return check(filename)
        except ImportError as e:
            missing = str(e).split("environment:", 1)[-1].split(". Run", 1)[0].replace(",", " ").split()
            if missing == ["xgrammar"]:
                return dmu.get_relative_imports(filename)
            raise
    dmu.check_imports = check_optional
    return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)


def read_texts(path):
    """[(name, text or message list)] from a JSONL file; the 8 probe texts when path is None."""
    if not path:
        return list(probe_texts().items())
    items = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f):
            if not line.strip():
                continue
            d = json.loads(line)
            name = str(d.get("name") or f"t{n:04d}")
            if any(c.isspace() for c in name):
                sys.exit(f"{path}: name {name!r} contains white space")
            items.append((name, d["messages"] if "messages" in d else d["text"]))
    if len({n for n, _ in items}) != len(items):
        sys.exit(f"{path}: duplicate names")
    return items


def tokens(model_dir, out, texts=None, thinking=False):
    tok = load_tokenizer(model_dir)
    total = 0
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for name, text in read_texts(texts):
            if isinstance(text, list):   # a conversation: the chat template, ending where the last message ends
                gen = text[-1]["role"] != "assistant"
                ids = tok.apply_chat_template(text, add_generation_prompt=gen, tokenize=True, enable_thinking=thinking)
                if isinstance(ids, dict):
                    ids = ids["input_ids"]
            else:
                ids = tok(text, add_special_tokens=True)["input_ids"]
            f.write(name + " " + " ".join(map(str, ids)) + "\n")
            total += len(ids) - 1
            print(f"{name:12s} {len(ids)} tokens")
    print(f"{total} predicted positions")


def build_texts(out, from_dir, chunk_chars, max_texts):
    n = 0
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for root, _, files in sorted(os.walk(from_dir)):
            for name in sorted(files):
                try:
                    text = open(os.path.join(root, name), encoding="utf-8").read()
                except (UnicodeDecodeError, OSError):
                    continue
                for k in range(0, len(text), chunk_chars):
                    chunk = text[k:k + chunk_chars]
                    if len(chunk) < chunk_chars // 4 or n >= max_texts:
                        continue
                    f.write(json.dumps({"name": f"t{n:04d}", "source": name, "text": chunk}, ensure_ascii=False) + "\n")
                    n += 1
    print(f"{n} texts in {out}")


def from_outputs(capture, out):
    rows = json.load(open(capture, encoding="utf-8"))
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(rows):
            f.write(f"g{i:04d} " + " ".join(map(str, r["prompt_ids"] + r["ids"])) + "\n")
    print(f"{len(rows)} sequences, {sum(len(r['prompt_ids']) + len(r['ids']) - 1 for r in rows)} predicted positions in {out}")


def per_text(ref, other):
    """{name: (positions, top-1 agreements, decisive, sum |dlp|)} of one side against the reference."""
    out = {}
    for name, rows in ref.items():
        o = other.get(name)
        if not o or len(o) != len(rows):
            sys.exit(f"{name}: missing or of another length on one side")
        m = metrics(list(zip(rows, o)))
        if m["misaligned"]:
            sys.exit(f"{name}: {m['misaligned']} positions do not hold the same actual token")
        out[name] = (m["positions"], m["top1_agree"], m["decisive"], m["mean_abs_dlp"] * m["positions"])
    return out


def paired(ref_path, a_path, b_path, resamples=10000, seed=20261213, log=print):
    ref = load_side(ref_path)
    pa, pb = per_text(ref, load_side(a_path)), per_text(ref, load_side(b_path))
    names = sorted(ref)

    def diff(sample):
        n = sum(pa[t][0] for t in sample)
        d = [sum(pa[t][k] - pb[t][k] for t in sample) / n for k in (1, 2, 3)]
        return 100 * d[0], 1000 * d[1], d[2]
    point = diff(names)
    rng = random.Random(seed)
    boot = [diff([names[rng.randrange(len(names))] for _ in names]) for _ in range(resamples)]
    report = {"texts": len(names), "positions": sum(pa[t][0] for t in names), "resamples": resamples, "difference": "A minus B"}
    for k, label in enumerate(("top1_agree_pct", "decisive_per_1000", "mean_abs_dlp")):
        v = sorted(b[k] for b in boot)
        lo, hi = v[int(0.025 * resamples)], v[min(resamples - 1, int(0.975 * resamples))]
        report[label] = {"a_minus_b": round(point[k], 5), "ci95": [round(lo, 5), round(hi, 5)], "separated": lo > 0 or hi < 0}
        log(f"{label:18s} A - B = {point[k]:+.4f}   95 % interval [{lo:+.4f}, {hi:+.4f}]   {'separated' if lo > 0 or hi < 0 else 'not separated'}")
    log(f"{len(names)} texts, {report['positions']} positions, {resamples} resamples by text"
        + ("" if len(names) >= 30 else "  (fewer than 30 texts: the interval is unreliable)"))
    return report


def load_side(path):
    """{name: [{"actual": "id", "lp": x, "top": [["id", lp], ["id", lp]]}]} from a capture or a score file."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    lines = [l for l in text.splitlines() if l.strip()]
    # a capture is one JSON object: the whole file, or its last line when progress lines precede it
    for cand in (text, lines[-1] if lines else ""):
        if cand.lstrip().startswith("{"):
            try:
                return json.loads(cand)
            except ValueError:
                pass
    d = {}
    for line in lines:
        p = line.split()
        if len(p) != 8:
            continue
        name, _pos, target, lp, t1, l1, t2, l2 = p
        d.setdefault(name, []).append({"actual": target, "lp": float(lp), "top": [[t1, float(l1)], [t2, float(l2)]]})
    if not d:
        sys.exit(f"{path}: neither a capture JSON nor `qengine score` output")
    return d


def metrics(pairs):
    n = len(pairs)
    agree = decisive = mis = 0
    d = []
    nr = no = 0.0
    for a, b in pairs:
        if str(a["actual"]) != str(b["actual"]):
            mis += 1
        same = str(a["top"][0][0]) == str(b["top"][0][0])
        agree += same
        if not same and a["top"][0][1] - a["top"][1][1] > 0.5:
            decisive += 1
        d.append(abs(a["lp"] - b["lp"]))
        nr -= a["lp"]
        no -= b["lp"]
    return {"positions": n, "top1_agree": agree, "top1_agree_pct": round(100 * agree / n, 3), "decisive": decisive,
            "mean_abs_dlp": round(sum(d) / n, 6), "worst_abs_dlp": round(max(d), 6),
            "ppl_reference": round(math.exp(nr / n), 6), "ppl_other": round(math.exp(no / n), 6), "misaligned": mis}


def compare(ref_path, other_path, expect=None, log=print):
    ref, other = load_side(ref_path), load_side(other_path)
    report, allp, problems = {}, [], []
    log(f"{'text':12s} {'positions':>9s} {'top-1 agree':>12s} {'decisive':>9s} {'mean |dlp|':>11s} {'worst':>7s} {'ppl ref':>8s} {'ppl other':>10s} {'misaligned':>10s}")

    def line(name, m):
        log(f"{name:12s} {m['positions']:9d} {m['top1_agree_pct']:11.2f}% {m['decisive']:9d} {m['mean_abs_dlp']:11.4f} "
            f"{m['worst_abs_dlp']:7.3f} {m['ppl_reference']:8.3f} {m['ppl_other']:10.3f} {m['misaligned']:10d}")
    for name, rows in ref.items():
        o = other.get(name)
        if not o:
            problems.append(f"{name}: missing on the other side")
            continue
        if len(o) != len(rows):
            problems.append(f"{name}: {len(rows)} positions in the reference, {len(o)} on the other side")
        pairs = list(zip(rows, o))
        report[name] = metrics(pairs)
        allp += pairs
        line(name, report[name])
    if allp:
        report["ALL"] = metrics(allp)
        line("ALL", report["ALL"])
        if report["ALL"]["misaligned"]:
            problems.append(f"{report['ALL']['misaligned']} positions do not hold the same actual token")
        if expect and report["ALL"]["positions"] != expect:
            problems.append(f"{report['ALL']['positions']} positions compared, {expect} expected")
    else:
        problems.append("nothing to compare")
    for p in problems:
        log("PROBLEM: " + p)
    report["problems"] = problems
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("tokens")
    p.add_argument("model_dir")
    p.add_argument("out")
    p.add_argument("--texts", help="JSONL of texts or conversations (default: the 8 probe texts)")
    p.add_argument("--thinking", action="store_true", help="chat template with thinking enabled")
    p = sub.add_parser("texts")
    p.add_argument("out")
    p.add_argument("--from-dir", required=True)
    p.add_argument("--chunk-chars", type=int, default=4000)
    p.add_argument("--max-texts", type=int, default=200)
    p = sub.add_parser("from-outputs")
    p.add_argument("capture")
    p.add_argument("out")
    p = sub.add_parser("compare")
    p.add_argument("reference")
    p.add_argument("other")
    p.add_argument("--json", help="write the metrics as JSON")
    p.add_argument("--expect-positions", type=int, default=None, help="fail unless this many positions were compared (probe texts: 1698)")
    p = sub.add_parser("paired")
    p.add_argument("reference")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--json")
    a = ap.parse_args()
    if a.mode == "tokens":
        tokens(a.model_dir, a.out, a.texts, a.thinking)
        return 0
    if a.mode == "texts":
        build_texts(a.out, a.from_dir, a.chunk_chars, a.max_texts)
        return 0
    if a.mode == "from-outputs":
        from_outputs(a.capture, a.out)
        return 0
    if a.mode == "paired":
        rep = paired(a.reference, a.a, a.b, a.resamples)
        if a.json:
            with open(a.json, "w", encoding="utf-8") as f:
                json.dump(rep, f, indent=1)
        return 0
    rep = compare(a.reference, a.other, a.expect_positions)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
    return 1 if rep["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
