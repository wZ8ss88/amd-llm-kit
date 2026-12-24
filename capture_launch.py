#!/usr/bin/env python3
"""Save an allowlisted *intended* launch manifest before exec, not proof of a running server."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from repro import MODEL, SERVING, probe_local

INTS = {"tensor_parallel_size", "pipeline_parallel_size", "max_model_len",
        "max_num_seqs", "max_num_batched_tokens"}
BOOLS = {"enable_prefix_caching", "enable_chunked_prefill"}


def capture(model, args, config_path=None):
    """Ignore unspecified options and unknown flags; never log raw argv."""
    stack = {k: v for k, v in probe_local().items() if v is not None}
    conf = {}
    if config_path is None and Path(model).is_dir():
        config_path = Path(model) / "config.json"
        if not config_path.exists():
            config_path = None
    if config_path is not None:
        with open(config_path, "rb") as f:
            raw = f.read(1048577)
        if len(raw) > 1048576:
            raise ValueError("config.json exceeds 1 MiB")
        doc = json.loads(raw)
        if not isinstance(doc, dict):
            raise ValueError("config.json must contain an object")
        conf = {k: v for k, v in doc.items() if k in MODEL
                and isinstance(v, (str, int, float, bool))}
        arch = doc.get("architectures")
        if isinstance(arch, list) and arch and isinstance(arch[0], str):
            conf["architecture"] = arch[0]
        if isinstance(doc.get("torch_dtype"), str):
            conf.setdefault("dtype", doc["torch_dtype"])
    serving = {}
    i = 0
    while i < len(args):
        token = args[i]
        i += 1
        if not token.startswith("--"):
            continue
        name, sep, val = token[2:].partition("=")
        name = name.replace("-", "_")
        if name in BOOLS or (name.startswith("no_") and name[3:] in BOOLS):
            if sep:
                raise ValueError("unrecognized explicit boolean serving option")
            serving[name.removeprefix("no_")] = not name.startswith("no_")
            continue
        if name not in SERVING | {"revision", "dtype", "quantization"}:
            continue
        if not sep:
            if i == len(args) or args[i].startswith("--"):
                raise ValueError("missing value for recognized serving option")
            val = args[i]
            i += 1
        if name in {"revision", "dtype", "quantization"}:
            conf[name] = val
        elif name in INTS:
            serving[name] = int(val)
        elif name == "gpu_memory_utilization":
            serving[name] = float(val)
        else:
            serving[name] = val
    return dict(stack, model_config=conf, serving=serving)


def main():
    import sys
    if len(sys.argv) < 4 or sys.argv[2] != "serve":
        raise SystemExit("usage: capture_launch.py OUTPUT serve MODEL [vLLM flags...]")
    out = Path(sys.argv[1])
    data = capture(sys.argv[3], sys.argv[4:], os.getenv("MODEL_CONFIG_PATH") or None)
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    # Atomic final write, with restrictive access. Do not emit supplied arguments.
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=out.parent,
                                         prefix=".launch-", delete=False) as f:
            temp_path = f.name
            f.write(payload)
        os.replace(temp_path, out)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
    print("wrote allowlisted intended server environment")


if __name__ == "__main__":
    main()
