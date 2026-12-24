"""Capture benchmark provenance without guessing remote server state."""
from __future__ import annotations

import datetime as dt
import hashlib
from importlib import metadata
import json
import math
import platform
import re
import subprocess
from pathlib import Path

VERSIONS = {"rocm", "vllm", "torch", "gfx_target"}
MODEL = {"revision", "dtype", "quantization", "num_hidden_layers",
         "num_key_value_heads", "num_attention_heads", "head_dim", "hidden_size",
         "max_position_embeddings", "architecture"}
SERVING = {"tensor_parallel_size", "pipeline_parallel_size", "max_model_len",
           "max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization",
           "kv_cache_dtype", "attention_backend", "enable_prefix_caching",
           "enable_chunked_prefill"}


def add_manifest_args(parser):
    parser.add_argument("--environment", metavar="JSON",
                        help="allowlisted server environment reported by operator")
    parser.add_argument("--server-local", action="store_true",
                        help="probe local software and GPU: use ONLY in server's own environment")


def _version(dist):
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def probe_local():
    try:
        with Path("/opt/rocm/.info/version").open(encoding="utf8") as stream:
            rocm = stream.readline(256).strip() or None
    except (OSError, UnicodeError):
        rocm = None
    try:
        p = subprocess.run(["rocminfo"], capture_output=True, text=True,
                           errors="replace", timeout=4, check=False)
        gfx = sorted(set(re.findall(r"^\s*Name:\s*(gfx[0-9a-f]+)\s*$", p.stdout, re.M)))
        targets = ",".join(gfx) if p.returncode == 0 and gfx else None
    except (OSError, subprocess.TimeoutExpired):
        targets = None
    return {"rocm": rocm, "vllm": _version("vllm"), "torch": _version("torch"),
            "gfx_target": targets}


def load_operator(path):
    """Only explicit config fields; do not dump env, CLI, headers or endpoint."""
    try:
        with open(path, "rb") as stream:
            data = stream.read(65537)
        if len(data) > 65536:
            raise ValueError("environment JSON exceeds 64 KiB")
        doc = json.loads(data)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("cannot read environment JSON: " + str(exc)) from exc
    if not isinstance(doc, dict) or set(doc) - (VERSIONS | {"model_config", "serving"}):
        raise ValueError("unknown environment field or expected a JSON object")
    for key, value in doc.items():
        if key in ("model_config", "serving"):
            allowed = MODEL if key == "model_config" else SERVING
            if not isinstance(value, dict) or set(value) - allowed:
                raise ValueError("unknown or malformed " + key + " field")
            values = value.values()
        else:
            if not isinstance(value, str):
                raise ValueError(key + " must be a string")
            values = [value]
        for val in values:
            if not isinstance(val, (str, bool, int, float)):
                raise ValueError("configuration values must be scalars")
            if isinstance(val, str) and (not val.strip() or len(val) > 256 or not val.isprintable()):
                raise ValueError("configuration strings must be 1–256 printable characters")
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError("configuration number must be finite")
    return doc


def collect_manifest(args):
    supplied = load_operator(args.environment) if args.environment else {}
    stack = probe_local() if args.server_local else {}
    fields = {}
    provenance = {}
    for key in sorted(VERSIONS | {"model_config", "serving"}):
        if key in supplied:
            fields[key], provenance[key] = supplied[key], "operator"
        elif stack.get(key) is not None:
            fields[key], provenance[key] = stack[key], "server_local"
        else:
            fields[key], provenance[key] = None, "unknown"
    workload = {key: getattr(args, key) for key in (
        "model", "requests", "concurrency", "max_tokens", "warmup", "timeout", "no_usage")}
    for key in ("token_timing", "profile_vram", "vram_interval", "vram_same_host"):
        if hasattr(args, key):
            workload[key] = getattr(args, key)
    workload.update(temperature=0.0, stream=True, prompt_sha256=hashlib.sha256(
        args.prompt.encode("utf8")).hexdigest())
    return {"schema_version": 1, "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "client": {"python": platform.python_version(), "os": platform.system()},
            "workload": workload, "server": fields, "server_field_sources": provenance}
