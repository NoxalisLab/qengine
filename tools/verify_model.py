#!/usr/bin/env python3
"""Checks of a BF16 checkpoint before qengine loads it.

  verify_model.py checksums MODEL_DIR [--hf-repo REPO] [--revision REV] [--write-manifest]
      sha256 (git blob id for small files) of every file of the checkpoint against an expected value, taken from (first found):
        1. MODEL_DIR/SHA256SUMS (written by an earlier successful run, `sha256sum -c` format);
        2. the Hugging Face download metadata kept by huggingface_hub in MODEL_DIR/.cache/huggingface/download
           (the "etag" of a large file is its sha256, that of a small file its git blob id), i.e. what the hub announced when the file was fetched;
        3. the Hugging Face API (--hf-repo, network; set HF_TOKEN for a gated repository).
      Large files (*.safetensors) must all have an expected value; small files without one are reported
      ("unverified") but do not fail. --write-manifest writes MODEL_DIR/SHA256SUMS after a full success, so
      that the copy on the worker can be checked offline with the same command.

  verify_model.py x12 MODEL_DIR [--files N] [--tensors N]
      Losslessness of qengine's 12-bit weight format ("x12"), checked on the CPU on the real weights.
      qengine repacks every BF16 matrix to x12 while loading (src/engine.cu, pack(); there is no converted
      copy on disk): per matrix, a window of 15 consecutive exponents is chosen; a weight inside the window
      is stored as 1 byte (sign + 7 mantissa bits) and a 4-bit exponent code, any other non-zero weight is
      kept verbatim in a per-row escape list. This command applies the same rule to each BF16 matrix and
      decodes it the way the GPU kernels do (src/kernels.cuh, x12_unpack8: code 15 decodes to 0, escapes
      then supply their exact value), and requires every decoded value to equal the checkpoint's value
      (as an fp32 number; the only bit-level change is -0 -> +0, which is reported). It also reports the
      share of escapes (0.0221 % on Qwen4-35B-A3B: 12 552 265 of 56.82 G weights in 1019 matrices). --files / --tensors limit the run (a full pass
      reads the whole checkpoint: minutes of CPU on a DGX Spark).

Needs Python 3 and numpy (x12 only). Exit status 0 when every check passes, 1 otherwise.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import time
import urllib.request


def sha256(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_blob_sha1(path):
    """Git object id of a file, what the hub reports for files not stored in LFS."""
    h = hashlib.sha1()
    h.update(b"blob %d\0" % os.path.getsize(path))
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def digest_like(path, want):
    return git_blob_sha1(path) if len(want) == 40 else sha256(path)


def model_files(d):
    out = []
    for root, dirs, files in os.walk(d):
        dirs[:] = [x for x in dirs if not x.startswith(".")]
        for f in files:
            if f.startswith(".") or f == "SHA256SUMS":
                continue
            out.append(os.path.relpath(os.path.join(root, f), d).replace(os.sep, "/"))
    return sorted(out)


def expected_from_manifest(d):
    p = os.path.join(d, "SHA256SUMS")
    exp = {}
    if os.path.exists(p):
        for line in open(p):
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                exp[parts[1].lstrip("*")] = parts[0]
    return exp


def expected_from_hf_cache(d):
    exp = {}
    base = os.path.join(d, ".cache", "huggingface", "download")
    if not os.path.isdir(base):
        return exp
    for root, _, files in os.walk(base):
        for f in files:
            if not f.endswith(".metadata"):
                continue
            lines = open(os.path.join(root, f)).read().split("\n")
            etag = lines[1].strip().strip('"') if len(lines) > 1 else ""
            if len(etag) in (40, 64) and all(c in "0123456789abcdef" for c in etag):
                rel = os.path.relpath(os.path.join(root, f[: -len(".metadata")]), base).replace(os.sep, "/")
                exp[rel] = etag
    return exp


def expected_from_hf_api(repo, revision):
    url = f"https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=1"
    req = urllib.request.Request(url, headers={"User-Agent": "qengine-verify"})
    tok = os.environ.get("HF_TOKEN")
    if tok:
        req.add_header("Authorization", "Bearer " + tok)
    exp = {}
    for e in json.load(urllib.request.urlopen(req, timeout=60)):
        if e.get("type") != "file":
            continue
        if e.get("lfs", {}).get("oid"):
            exp[e["path"]] = e["lfs"]["oid"]  # sha256 of the content
        elif e.get("oid"):
            exp[e["path"]] = e["oid"]  # git blob sha1 of a small file
    return exp


def cmd_checksums(a):
    d = a.model_dir
    files = model_files(d)
    if not any(f.endswith(".safetensors") for f in files):
        sys.exit(f"no *.safetensors in {d}")
    sources = [("manifest SHA256SUMS", expected_from_manifest(d)), ("Hugging Face download metadata", expected_from_hf_cache(d))]
    if a.hf_repo:
        try:
            sources.append((f"Hugging Face API {a.hf_repo}@{a.revision}", expected_from_hf_api(a.hf_repo, a.revision)))
        except Exception as e:  # network or permission problem: say so, the other sources may suffice
            print(f"  note  Hugging Face API not reachable ({e.__class__.__name__}: {e})")
    bad = missing = unverified = 0
    sums = {}
    t0 = time.time()
    for f in files:
        src, want = next(((n, s[f]) for n, s in sources if f in s), (None, None))
        large = f.endswith(".safetensors")
        if want is None:
            if large:
                print(f"  FAIL  {f}: no expected sha256 (no SHA256SUMS, no download metadata; pass --hf-repo)")
                missing += 1
            else:
                unverified += 1
            sums[f] = sha256(os.path.join(d, f))
            continue
        got = digest_like(os.path.join(d, f), want)
        sums[f] = got if len(want) == 64 else sha256(os.path.join(d, f))
        if got != want:
            print(f"  FAIL  {f}: sha256 {got}, expected {want} ({src})")
            bad += 1
        elif a.verbose:
            print(f"  ok    {f} ({src})")
    n = len(files)
    print(f"  {'ok  ' if not (bad or missing) else 'FAIL'}  checksums: {n - bad - missing - unverified} of {n} files verified,"
          f" {bad} differ, {missing} without reference, {unverified} small files unverified ({time.time() - t0:.0f} s)")
    if bad or missing:
        return 1
    if a.write_manifest:
        with open(os.path.join(d, "SHA256SUMS"), "w") as fh:
            for f in files:
                fh.write(f"{sums[f]}  {f}\n")
        print(f"  ok    wrote {os.path.join(d, 'SHA256SUMS')}")
    return 0


def safetensors_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def x12_base(np, v, rows_per_chunk):
    """Exponent window of a matrix, as pack() chooses it: the first 15 consecutive exponents holding the most weights."""
    hist = np.zeros(256, dtype=np.int64)
    for r in range(0, v.shape[0], rows_per_chunk):
        hist += np.bincount(((v[r: r + rows_per_chunk] >> 7) & 0xFF).ravel(), minlength=256)
    win = np.convolve(hist, np.ones(15, dtype=np.int64), mode="valid")  # win[b] = sum hist[b .. b+14]
    return int(np.argmax(win))


def x12_check_rows(np, v, base):
    """v: uint16 array [rows, K] of BF16 bits. Returns (escapes, negative zeros) or raises AssertionError."""
    e = (v >> 7) & 0xFF
    inwin = (e >= base) & (e < base + 15)
    code = np.where(inwin, e - base, 15).astype(np.uint32)
    sm = np.where(inwin, ((v >> 8) & 0x80) | (v & 0x7F), 0).astype(np.uint32)
    esc = (~inwin) & ((v & 0x7FFF) != 0)
    # decode like x12_unpack8, then the escape list overwrites its entries with their exact BF16 value
    bits = np.where(code < 15, ((sm & 0x80) << 24) | ((base + code) << 23) | ((sm & 0x7F) << 16), 0).astype(np.uint32)
    bits = np.where(esc, v.astype(np.uint32) << 16, bits)
    dec = bits.view(np.float32)
    ref = (v.astype(np.uint32) << 16).view(np.float32)
    ok = (dec == ref) | (np.isnan(dec) & np.isnan(ref))
    if not bool(ok.all()):
        i = int(np.flatnonzero(~ok.ravel())[0])
        raise AssertionError(f"element {i}: checkpoint 0x{int(v.ravel()[i]):04x} decodes to {float(dec.ravel()[i])!r}")
    assert int(code.max()) <= 15
    return int(esc.sum()), int((v == 0x8000).sum())


def cmd_x12(a):
    try:
        import numpy as np
    except ImportError:
        sys.exit("numpy is required (pip install numpy)")
    d = a.model_dir
    shards = sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))
    if a.files:
        shards = shards[: a.files]
    n_w = n_esc = n_negz = n_t = 0
    t0 = time.time()
    for sh in shards:
        hdr, off = safetensors_header(os.path.join(d, sh))
        mm = np.memmap(os.path.join(d, sh), dtype=np.uint8, mode="r")
        for name, info in sorted(hdr.items()):
            if name == "__metadata__" or info["dtype"] != "BF16" or len(info["shape"]) < 2:
                continue
            if a.tensors and n_t >= a.tensors:
                break
            K = info["shape"][-1]
            b0, b1 = info["data_offsets"]
            v = mm[off + b0: off + b1].view(np.uint16).reshape(-1, K)
            rpc = max(1, (1 << 24) // K)  # about 16 M weights per chunk: bounded memory
            base = x12_base(np, v, rpc)
            try:
                esc = negz = 0
                for r in range(0, v.shape[0], rpc):
                    e1, z1 = x12_check_rows(np, np.ascontiguousarray(v[r: r + rpc]), base)
                    esc += e1; negz += z1
            except AssertionError as ex:
                print(f"  FAIL  {sh} {name}: {ex}")
                return 1
            n_w += v.size; n_esc += esc; n_negz += negz; n_t += 1
        del mm
    if not n_t:
        sys.exit("no BF16 matrix found")
    print(f"  ok    x12 lossless on {n_t} BF16 matrices of {len(shards)} files: {n_w / 1e9:.2f} G weights,"
          f" {n_esc} escapes ({100.0 * n_esc / n_w:.4f} %), {n_negz} negative zeros stored as +0 ({time.time() - t0:.0f} s)")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("checksums")
    c.add_argument("model_dir")
    c.add_argument("--hf-repo")
    c.add_argument("--revision", default="main")
    c.add_argument("--write-manifest", action="store_true")
    c.add_argument("-v", "--verbose", action="store_true")
    x = sub.add_parser("x12")
    x.add_argument("model_dir")
    x.add_argument("--files", type=int, default=0, help="only the first N safetensors files")
    x.add_argument("--tensors", type=int, default=0, help="only the first N matrices")
    a = ap.parse_args()
    sys.exit(cmd_checksums(a) if a.cmd == "checksums" else cmd_x12(a))


if __name__ == "__main__":
    main()
