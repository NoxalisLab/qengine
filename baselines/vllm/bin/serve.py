#!/usr/bin/env python3
"""Serve Qwen4-35B-A3B in native BF16 across two DGX Spark (GB10) nodes, TP=2 over RoCE.

Usage: serve.py [--spec JSON|none] [--arg FLAG[=VALUE]]... [--drop FLAG]... [--env K=V]...
Reads config.env next to the repository root (see config.example.env).
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SPEC = '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"}'


def load_config(path=None):
    path = path or os.environ.get("QPERF_CONFIG") or os.path.join(ROOT, "config.env")
    if not os.path.isfile(path):
        sys.exit(f"missing {path}: copy config.example.env to config.env and edit it")
    cfg = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        cfg[key.strip()] = value.strip().strip('"').strip("'")
    for key in ("IMAGE", "MODEL_DIR", "HEAD_IP", "WORKER_IP", "WORKER_SSH", "IFNAME", "IB_HCA"):
        if not cfg.get(key):
            sys.exit(f"config.env: {key} is required")
    cfg.setdefault("PORT", "8000")
    cfg.setdefault("SERVED_NAMES", "Qwen4-35B-A3B")
    cfg.setdefault("CACHE_DIR", os.path.expanduser("~/qwen4-cache"))
    cfg.setdefault("MEMORY_LIMIT", "116g")
    cfg.setdefault("HEAD_NAME", "qwen4-r0")
    cfg.setdefault("WORKER_NAME", "qwen4-r1")
    cfg.setdefault("MASTER_PORT", "29501")
    cfg.setdefault("GUARD_FILE", "")
    cfg.setdefault("STOP_HEAD", "")
    cfg.setdefault("STOP_WORKER", "")
    cfg.setdefault("WORKER_REPO", "")
    return cfg


class Cluster:
    def __init__(self, cfg):
        self.cfg = cfg

    def _wrap(self, cmd, remote):
        if remote:
            return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", self.cfg["WORKER_SSH"], shlex.join(cmd)]
        return cmd

    def run(self, cmd, remote=False, check=True, quiet=False):
        full = self._wrap(cmd, remote)
        if not quiet:
            print("+", shlex.join(full), flush=True)
        return subprocess.run(full, check=check, capture_output=quiet, text=True)

    def capture(self, cmd, remote=False):
        return subprocess.run(self._wrap(cmd, remote), check=True, text=True, capture_output=True).stdout.strip()


def env_flags(cfg, ip, extra_env):
    pairs = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_USE_RUST_FRONTEND": "1",
        "VLLM_ENGINE_READY_TIMEOUT_S": "1800",
        "VLLM_HOST_IP": ip,
        "NCCL_SOCKET_IFNAME": cfg["IFNAME"],
        "GLOO_SOCKET_IFNAME": cfg["IFNAME"],
        "NCCL_IB_HCA": cfg["IB_HCA"],
        "NCCL_IB_GID_INDEX": "-1",
        "NCCL_IB_DISABLE": "0",
        "CUDA_CACHE_PATH": "/root/.cache/cuda",
        "TRITON_CACHE_DIR": "/root/.cache/triton",
    }
    pairs.update(extra_env)
    flags = []
    for key, value in pairs.items():
        flags += ["-e", f"{key}={value}"]
    return flags


def serve_args(cfg, rank, spec, add, drop):
    args = [
        "--host", "127.0.0.1",
        "--port", cfg["PORT"],
    ]
    # One flag with several values: repeating the flag keeps only the last name.
    args += ["--served-model-name"] + [n.strip() for n in cfg["SERVED_NAMES"].split(",") if n.strip()]
    args += [
        "--trust-remote-code",
        "--tensor-parallel-size", "2",
        "--distributed-executor-backend", "mp",
        "--data-parallel-backend", "mp",
        "--nnodes", "2",
        "--node-rank", str(rank),
        "--master-addr", cfg["HEAD_IP"],
        "--master-port", cfg["MASTER_PORT"],
        "--max-model-len", "1048576",
        "--max-num-seqs", "4",
        "--max-num-batched-tokens", "8192",
        "--enable-chunked-prefill",
        "--gpu-memory-utilization", "0.68",
        "--kv-cache-memory", "27917287424",
        "--kv-cache-dtype", "fp8",
        "--attention-config.indexer_kv_dtype", "fp8",
        "--disable-flashinfer-autotune",
        "--enable-prefix-caching",
        "--language-model-only",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen4",
        "--reasoning-parser", "qwen4",
        "--engram-config",
        '{"cpu_offload":true,"disk_offload":false,"use_thp":true,"dp_shared_memory":false}',
    ]
    if spec and spec != "none":
        args += ["--speculative-config", spec]
    for flag in drop:
        while flag in args:
            i = args.index(flag)
            has_value = i + 1 < len(args) and not args[i + 1].startswith("--")
            del args[i:i + (2 if has_value else 1)]
    for item in add:
        if "=" in item and item.startswith("--"):
            flag, value = item.split("=", 1)
            args += [flag, value]
        else:
            args.append(item)
    if rank == 1:
        args.append("--headless")
    return [cfg["IMAGE"], "/model"] + args


def docker_cmd(cfg, name, ip, rank, spec, add, drop, extra_env, patch_dir, docker_args=(), only_patches=None):
    cmd = [
        "docker", "run", "-d",
        "--name", name,
        "--restart", "no",
        "--gpus", "all",
        "--network", "host",
        "--ipc", "host",
        "--privileged",
        "--device", "/dev/infiniband",
        "--ulimit", "memlock=-1",
        "--memory", cfg["MEMORY_LIMIT"],
        "--memory-swap", cfg["MEMORY_LIMIT"],
        "--shm-size", "16g",
        "-v", cfg["MODEL_DIR"] + ":/model:ro",
        "-v", cfg["CACHE_DIR"] + ":/root/.cache",
    ]
    if patch_dir:
        # patches/manifest.json maps each patch file to the engine file it replaces.
        manifest = json.load(open(os.path.join(ROOT, "patches", "manifest.json"), encoding="utf-8"))
        for name, target in manifest.items():
            if only_patches is None or name in only_patches:
                cmd += ["-v", f"{patch_dir}/{name}:{target}:ro"]
    return cmd + list(docker_args) + env_flags(cfg, ip, extra_env) + serve_args(cfg, rank, spec, add, drop)


def enable_thp(cl, remote):
    # Transparent huge pages in madvise mode, set from a privileged throwaway container (no sudo needed).
    cl.run([
        "docker", "run", "--rm", "--privileged", "--pid", "host", "--network", "none",
        "--memory", "256m", "--user", "0", "--entrypoint", "nsenter", cl.cfg["IMAGE"],
        "--target", "1", "--mount", "--", "sh", "-c",
        "printf madvise > /sys/kernel/mm/transparent_hugepage/enabled; cat /sys/kernel/mm/transparent_hugepage/enabled",
    ], remote=remote, check=False)


def stop(cl):
    cfg = cl.cfg
    cl.run(["docker", "rm", "-f", cfg["WORKER_NAME"]], remote=True, check=False, quiet=True)
    cl.run(["docker", "rm", "-f", cfg["HEAD_NAME"]], check=False, quiet=True)


def start(cfg, spec=DEFAULT_SPEC, add=(), drop=(), extra_env=None, use_patch=True, docker_args=(), only_patches=None):
    cl = Cluster(cfg)
    extra_env = dict(extra_env or {})
    if cfg["GUARD_FILE"] and not os.path.isfile(cfg["GUARD_FILE"]):
        sys.exit(f"guard file {cfg['GUARD_FILE']} missing: refusing to start")
    for remote in (False, True):
        cl.capture(["docker", "image", "inspect", "--format", "{{.Id}}", cfg["IMAGE"]], remote=remote)
        cl.capture(["test", "-f", cfg["MODEL_DIR"] + "/config.json"], remote=remote)
    head_patch = os.path.join(ROOT, "patches") if use_patch else ""
    worker_patch = (cfg["WORKER_REPO"].rstrip("/") + "/patches") if use_patch and cfg["WORKER_REPO"] else ""
    if use_patch and not worker_patch:
        sys.exit("config.env: WORKER_REPO is required to mount the patch on the worker (run install.sh)")
    enable_thp(cl, False)
    enable_thp(cl, True)
    cl.run(["mkdir", "-p", cfg["CACHE_DIR"]])
    cl.run(["mkdir", "-p", cfg["CACHE_DIR"]], remote=True)
    for name in cfg["STOP_HEAD"].split():
        cl.run(["docker", "rm", "-f", name], check=False, quiet=True)
    for name in cfg["STOP_WORKER"].split():
        cl.run(["docker", "rm", "-f", name], remote=True, check=False, quiet=True)
    stop(cl)
    cl.run(docker_cmd(cfg, cfg["WORKER_NAME"], cfg["WORKER_IP"], 1, spec, add, drop, extra_env, worker_patch, docker_args, only_patches), remote=True)
    cl.run(docker_cmd(cfg, cfg["HEAD_NAME"], cfg["HEAD_IP"], 0, spec, add, drop, extra_env, head_patch, docker_args, only_patches))
    print("STARTED", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", default="start", choices=["start", "stop"])
    ap.add_argument("--spec", default=DEFAULT_SPEC, help="speculative config JSON, or 'none'")
    ap.add_argument("--arg", action="append", default=[], help="extra engine flag, '--flag=value' or '--flag'")
    ap.add_argument("--drop", action="append", default=[], help="engine flag to remove from the defaults")
    ap.add_argument("--env", action="append", default=[], help="extra container environment, K=V")
    ap.add_argument("--docker-arg", action="append", default=[], help="extra docker run argument, e.g. --cpuset-cpus=5-9,15-19")
    ap.add_argument("--no-patch", action="store_true", help="do not mount any engine patch")
    ap.add_argument("--patch", action="append", default=None, help="mount only this patch file (repeatable); default: all in patches/manifest.json")
    ns = ap.parse_args()
    cfg = load_config()
    if ns.action == "stop":
        stop(Cluster(cfg))
        return
    start(cfg, ns.spec, ns.arg, ns.drop, dict(e.split("=", 1) for e in ns.env), not ns.no_patch, ns.docker_arg, ns.patch)


if __name__ == "__main__":
    main()
