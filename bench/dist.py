#!/usr/bin/env python3
"""Are sampled tokens drawn from the same distribution? Homogeneity tests on samples of 8 tokens.

  dist.py Q_DIST.json [--native V_DIST.json] [--fp32 REFERENCE.json] [--out REPORT.json]

Q_DIST.json comes from `outputs.py dist` (qengine), V_DIST.json from `reread.py sample` (another
engine), REFERENCE.json from `fidelity/hf_reference.py` (exact probabilities of the FP32 reference).

For every prompt and every position 1..8, the tokens seen in two independent sets of samples are
compared: total variation distance (TV) between the two histograms and a chi-square homogeneity test
(tokens with a small expected count are pooled). Two sets drawn from the same distribution give
p-values spread uniformly over [0, 1]; a real difference gives p-values near 0 at several positions.

Reported:
  1. qengine, same draft setting, two seed sets: the noise floor of the test at this sample size.
  2. qengine, 1 draft per step against 4 drafts per step: speculative sampling must not change the
     distribution, so this line must look like line 1. This is the claim the test checks.
  3. with --native: the other engine against itself (its noise floor), then qengine against it. Two
     engines round BF16 arithmetic differently, so their distributions are close, not equal: expect a
     larger TV than the noise floor at positions where a token sits at the top-p cut.
  4. with --fp32: frequency of the first sampled token (and of the second, among the samples whose
     first token is the reference's context token) against the reference's exact probabilities.
     Informative, not a pass/fail test, for the same reason as 3.

What it cannot show: a test on 3 prompts and 8 positions bounds the difference it would detect (a TV
of a few percent at 1000 samples per set); it is not a proof of equality on every prompt.
"""
import argparse
import json
import math
import sys
from collections import Counter

LEN = 8


def chi2_sf(x, k):
    """Upper tail of the chi-square law, Wilson-Hilferty approximation."""
    if k <= 0:
        return 1.0
    z = ((x / k) ** (1.0 / 3) - (1 - 2.0 / (9 * k))) / math.sqrt(2.0 / (9 * k))
    return 0.5 * math.erfc(z / math.sqrt(2))


def compare(a, b, j):
    ca, cb = Counter(r[j] for r in a if len(r) > j), Counter(r[j] for r in b if len(r) > j)
    na, nb = sum(ca.values()), sum(cb.values())
    if na == 0 or nb == 0:
        return 0.0, 1.0, 0
    keys = set(ca) | set(cb)
    tv = 0.5 * sum(abs(ca[k] / na - cb[k] / nb) for k in keys)
    cells, rest = [], [0, 0]
    for k in keys:
        if (ca[k] + cb[k]) * min(na, nb) / (na + nb) >= 5:
            cells.append((ca[k], cb[k]))
        else:
            rest[0] += ca[k]; rest[1] += cb[k]
    if sum(rest) > 0:
        cells.append(tuple(rest))
    x = 0.0
    for oa, ob in cells:
        ea, eb = (oa + ob) * na / (na + nb), (oa + ob) * nb / (na + nb)
        if ea > 0:
            x += (oa - ea) ** 2 / ea
        if eb > 0:
            x += (ob - eb) ** 2 / eb
    df = len(cells) - 1
    return tv, (chi2_sf(x, df) if df > 0 else 1.0), len(keys)


def report(label, pairs):
    ps, tvs = [], []
    for a, b in pairs:
        for j in range(LEN):
            tv, p, _ = compare(a, b, j)
            ps.append(p); tvs.append(tv)
    ps.sort()
    print(f"{label:58s} tests {len(ps):3d} | mean TV {sum(tvs) / len(tvs):.4f} max TV {max(tvs):.4f} | "
          f"min p {ps[0]:.4f} median p {ps[len(ps) // 2]:.3f} | p<0.01: {sum(p < 0.01 for p in ps)}")
    return {"tests": len(ps), "mean_tv": sum(tvs) / len(tvs), "max_tv": max(tvs), "min_p": ps[0], "median_p": ps[len(ps) // 2],
            "below_0.01": sum(p < 0.01 for p in ps)}


def against_exact(samples, ref):
    """Empirical frequencies against exact probabilities: TV, chi-square p-value, share outside the kept set."""
    probs = dict(zip(ref["ids"][:ref["kept"]], ref["prob"]))
    c = Counter(samples)
    n = sum(c.values())
    if n == 0:
        return None
    keys = set(c) | set(probs)
    tv = 0.5 * sum(abs(c[k] / n - probs.get(k, 0.0)) for k in keys)
    outside = sum(v for k, v in c.items() if k not in probs)
    x, df, pooled_o, pooled_e = 0.0, -1, outside, 0.0
    for k, pr in probs.items():
        if pr * n >= 5:
            x += (c[k] - pr * n) ** 2 / (pr * n); df += 1
        else:
            pooled_o += c[k]; pooled_e += pr * n
    if pooled_e > 0:
        x += (pooled_o - pooled_e) ** 2 / pooled_e; df += 1
    elif pooled_o > 0:
        df = 0  # tokens the reference gives probability 0: no chi-square, see "outside"
    return {"samples": n, "tv": tv, "p": chi2_sf(x, df) if df > 0 else None, "outside_reference_set": outside / n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("q_dist")
    ap.add_argument("--native", help="samples of another engine (reread.py sample)")
    ap.add_argument("--fp32", help="exact reference probabilities (fidelity/hf_reference.py)")
    ap.add_argument("--out", help="write the report as JSON")
    a = ap.parse_args()
    q = json.load(open(a.q_dist, encoding="utf-8"))
    P = sorted({int(k.split("/")[0]) for k in q})
    out = {"prompts": P, "samples_per_set": len(q[f"{P[0]}/d1"])}
    out["q_same_schedule"] = report("qengine, same schedule, different seeds (noise floor)",
                                    [(q[f"{p}/d1"], q[f"{p}/d1b"]) for p in P] + [(q[f"{p}/d4"], q[f"{p}/d4b"]) for p in P])
    out["q_1_vs_4"] = report("qengine, 1 draft per step against 4 drafts per step",
                             [(q[f"{p}/d1"], q[f"{p}/d4b"]) for p in P] + [(q[f"{p}/d4"], q[f"{p}/d1b"]) for p in P])
    if a.native:
        v = json.load(open(a.native, encoding="utf-8"))
        out["native_noise"] = report("other engine, different seeds (noise floor)", [(v[f"{p}/va"], v[f"{p}/vb"]) for p in P])
        out["q_vs_native"] = report("qengine (4 drafts) against the other engine",
                                    [(q[f"{p}/d4"] + q[f"{p}/d4b"], v[f"{p}/va"] + v[f"{p}/vb"]) for p in P])
        for p in P:
            x, y = q[f"{p}/d4"] + q[f"{p}/d4b"], v[f"{p}/va"] + v[f"{p}/vb"]
            print(f"  prompt {p}: " + " ".join("pos%d TV %.3f p %.2f (%d tok)" % ((j + 1,) + compare(x, y, j)) for j in range(LEN)))
    if a.fp32:
        ref = json.load(open(a.fp32, encoding="utf-8"))
        out["q_vs_fp32"] = {}
        for p in P:
            rows = q[f"{p}/d1"] + q[f"{p}/d1b"] + q[f"{p}/d4"] + q[f"{p}/d4b"]
            for pos in (1, 2):
                r = ref.get(f"{p}/{pos}")
                if r is None:
                    continue
                if pos == 1:
                    s = [x[0] for x in rows if x]
                elif "given" in r:
                    s = [x[1] for x in rows if len(x) > 1 and x[0] == r["given"]]
                else:
                    continue
                m = against_exact(s, r)
                if m is None:
                    continue
                out["q_vs_fp32"][f"{p}/{pos}"] = m
                print(f"  FP32 reference, prompt {p} position {pos}: {m['samples']} samples, TV {m['tv']:.4f}, "
                      f"p {('%.3f' % m['p']) if m['p'] is not None else 'n/a'}, outside the reference's kept set {100 * m['outside_reference_set']:.2f} %")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
