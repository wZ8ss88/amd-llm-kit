#!/usr/bin/env python3
"""Offline single-GPU planning for conventional decoder-only, dense-attention models.

Reads a local config.json, not model weights. No downloads, server launches,
or GPU allocations. --kv-budget-gib is space left for KV *after* weights,
runtime workspace and user-chosen headroom. Not total board memory.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

from gfxmap import advice
from kvcalc import DTYPES, GIB, plan_capacity
from repro import probe_local


def integer(doc, key):
    n = doc[key]
    if type(n) is not int or n < 1:
        raise ValueError(key + " must be a positive integer")
    return n


def run(args):
    with open(args.config, "rb") as f:
        raw = f.read(1048577)
    if len(raw) > 1048576:
        raise ValueError("model config exceeds 1 MiB")
    model = json.loads(raw)
    if not isinstance(model, dict):
        raise ValueError("expected a model config object")
    if (model.get("model_type") not in ("llama", "mistral", "qwen2")
        or model.get("sliding_window") or model.get("use_sliding_window")
        or model.get("kv_lora_rank") or model.get("layer_types")
        or model.get("is_encoder_decoder")):
        raise ValueError("preflight supports only conventional uniform full-attention llama/mistral/qwen2 configs; other layouts require model-specific planning")
    layers = integer(model, "num_hidden_layers")
    heads = integer(model, "num_attention_heads")
    kv_heads = integer(model, "num_key_value_heads") if "num_key_value_heads" in model else heads
    if heads % kv_heads:
        raise ValueError("attention heads must be divisible by KV heads")
    if "head_dim" in model:
        dim = integer(model, "head_dim")
    else:
        hidden = integer(model, "hidden_size")
        if hidden % heads:
            raise ValueError("hidden_size not divisible by num_attention_heads")
        dim = hidden // heads
    max_len = integer(model, "max_position_embeddings")
    if args.context > max_len:
        raise ValueError("--context exceeds declared max_position_embeddings")
    if not math.isfinite(args.kv_budget_gib) or not 0 < args.kv_budget_gib <= 1048576:
        raise ValueError("--kv-budget-gib must be >0 and <=1048576")
    target = args.target
    if target == "auto":
        target = probe_local()["gfx_target"]
        if not target or "," in target:
            raise ValueError("one unambiguous gfx architecture required; pass --target")
    hw = advice(target)
    kv = plan_capacity(layers, kv_heads, dim, args.context, args.batch, args.kv_dtype, args.concurrency)
    budget = int(args.kv_budget_gib * GIB)
    cap = min(kv["resident_sequences"], budget // kv["per_sequence_bytes"])
    fit = cap >= kv["resident_sequences"]
    flags = []
    complete_requests = cap // args.batch
    if (hw["known"] and hw["status"] != "unknown" and complete_requests
            and args.kv_dtype in ("fp16", "bf16")):
        flags = ["--max-model-len", str(args.context), "--max-num-seqs", str(complete_requests * args.batch)]
    return {"schema_version": 1, "hardware": hw, "kv": kv,
            "kv_budget_bytes": budget, "requested_sequences_fit_cache_budget": fit,
            "modeled_resident_limit": cap, "modeled_complete_requests": complete_requests, "candidate_scheduler_args": flags,
            "notes": ["Single GPU; no runtime or ground-truth benchmark was performed.",
                      "Cache-only projection: supply a net budget after all other allocations.",
                      "Scheduler hints require a two-byte FP16/BF16 KV cache matching the planned dtype; verify actual cache dtype in the server logs. Other dtypes are arithmetic estimates only.",
                      "Candidate flags only limit the scheduler. Verify dtype, checkpoint and backend on the actual stack; no launch is executed."]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="local Hugging Face-style config.json")
    p.add_argument("--target", default="auto", help="gfx target, or auto to probe local rocminfo")
    p.add_argument("--context", required=True, type=int)
    p.add_argument("--kv-budget-gib", required=True, type=float)
    p.add_argument("--batch", type=int, default=1, help="resident sequences per request")
    p.add_argument("--concurrency", type=int, default=1, help="simultaneously resident requests")
    p.add_argument("--kv-dtype", default="fp16", choices=sorted(DTYPES))
    a = p.parse_args(argv)
    try:
        result = run(a)
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["candidate_scheduler_args"] and result["requested_sequences_fit_cache_budget"] else 1


if __name__ == "__main__":
    sys.exit(main())
