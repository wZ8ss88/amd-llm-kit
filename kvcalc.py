#!/usr/bin/env python3
"""KV-cache size calculator for transformer inference on AMD GPUs.

Answers one question before you launch a server: how much VRAM will the
KV cache eat for this model, this context length and this batch?

For conventional full-attention MHA/GQA/MQA with unsharded dense KV tensors:

    bytes = 2 * layers * kv_heads * head_dim * bytes_per_element
            * seq_len * batch * concurrency

`2` is for K and V, `kv_heads` is the *key/value* head count, not the
attention head count, so grouped-query attention (GQA) and multi-query
attention (MQA) are handled by construction: a model with 32 attention
heads and 8 KV heads only pays for 8.

For one sequence per active request, set batch=1 and concurrency to the
number of active requests. Do not multiply two counts of the same users.
Weights are NOT included -- this is the cache only (see --weights).

Stdlib only. No ROCm needed to run it.

Examples
--------
    # 70B-class GQA model, 8k context, batch 4, on a 192 GiB card
    python kvcalc.py --layers 80 --kv-heads 8 --head-dim 128 \
        --seq 8192 --batch 4 --vram 192

    # how many concurrent 32k sequences fit into 120 GiB of free VRAM?
    python kvcalc.py --layers 80 --kv-heads 8 --head-dim 128 \
        --seq 32768 --fit 120
"""

from __future__ import annotations

import argparse
import json
import math
import sys

# bytes per element for the dtypes that actually show up in KV caches
DTYPES = {
    "fp32": 4,
    "fp16": 2,
    "bf16": 2,
    "fp8": 1,
    "int8": 1,
    "fp8_e4m3": 1,
    "fp8_e5m2": 1,
}

GIB = 1024 ** 3


ASSUMPTIONS = (
    "Full-length independent sequences; context includes prompt and generated tokens.",
    "Batch means independent sequences per request; concurrency counts resident requests. "
    "Do not count the same in-flight sequences twice. Scheduler token budget is not a multiplier.",
    "Unsharded, dense full-attention KV only (MHA/GQA/MQA); not MLA, sliding-window or hybrid.",
    "Excludes prefix sharing, block rounding, quantization scales, weights and runtime overhead. "
    "Dtype size is arithmetic only, not a claim of hardware support.",
)


def _positive_int(name: str, value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def kv_cache_bytes(
    layers: int,
    kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch: int = 1,
    dtype: str = "fp16",
) -> int:
    """Logical cache bytes for `batch` independent resident sequences."""
    for name, value in (("layers", layers), ("kv_heads", kv_heads), ("head_dim", head_dim),
                        ("seq_len", seq_len), ("batch", batch)):
        _positive_int(name, value)
    if not isinstance(dtype, str) or dtype not in DTYPES:
        raise ValueError(f"unknown dtype {dtype!r}; pick one of {sorted(DTYPES)}")
    return 2 * layers * kv_heads * head_dim * DTYPES[dtype] * seq_len * batch


def plan_capacity(
    layers: int, kv_heads: int, head_dim: int, seq_len: int,
    batch: int = 1, dtype: str = "fp16", concurrency: int = 1,
) -> dict:
    """Homogeneous workload estimate; see ASSUMPTIONS for scope."""
    _positive_int("batch", batch)
    _positive_int("concurrency", concurrency)
    per = kv_cache_bytes(layers, kv_heads, head_dim, seq_len, 1, dtype)
    return {
        "layers": layers, "kv_heads": kv_heads, "head_dim": head_dim,
        "seq_len": seq_len, "dtype": dtype, "batch": batch,
        "concurrency": concurrency, "resident_sequences": batch * concurrency,
        "per_sequence_bytes": per, "total_cache_bytes": per * batch * concurrency,
        "assumptions": list(ASSUMPTIONS),
    }


def _gib_bytes(value: float) -> int:
    # Integer conversion avoids a float overflow for large but finite budgets.
    num, den = value.as_integer_ratio()
    return (num * GIB) // den


def human(n: float) -> str:
    """Format a byte count with binary units."""
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:,.2f} {unit}" if unit != "B" else f"{int(n):,} B"
        n /= 1024
    return f"{n:,.2f} TiB"  # pragma: no cover


def max_sequences(
    layers: int, kv_heads: int, head_dim: int, seq_len: int,
    dtype: str, budget_bytes: int,
) -> int:
    """How many concurrent sequences of `seq_len` fit into `budget_bytes`."""
    if type(budget_bytes) is not int or budget_bytes < 0:
        raise ValueError("budget_bytes must be a non-negative integer")
    per_seq = kv_cache_bytes(layers, kv_heads, head_dim, seq_len, 1, dtype)
    return budget_bytes // per_seq


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Estimate KV-cache VRAM for a transformer on AMD hardware.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--layers", type=int, required=True,
                   help="decoder layer count (num_hidden_layers)")
    p.add_argument("--kv-heads", type=int, required=True,
                   help="key/value head count (num_key_value_heads; use 1 for MQA)")
    p.add_argument("--head-dim", type=int, default=128,
                   help="dimension per head (hidden_size / num_attention_heads)")
    p.add_argument("--heads", type=int, default=None,
                   help="optional attention head count, shown as the GQA ratio")
    p.add_argument("--seq", "--context-length", type=int, default=8192,
                   help="total prompt + generated tokens retained per sequence")
    p.add_argument("--batch", type=int, default=1,
                   help="independent sequences per active request; with concurrency=1, legacy total batch")
    p.add_argument("--concurrency", type=int, default=1,
                   help="simultaneously resident requests (not queued requests)")
    p.add_argument("--json", action="store_true", help="print machine-readable capacity estimate")
    p.add_argument("--dtype", default="fp16", choices=sorted(DTYPES),
                   help="KV-cache dtype")
    p.add_argument("--vram", type=float, default=None,
                   help="VRAM budget in GiB; prints how much of it the cache takes")
    p.add_argument("--weights", type=float, default=None,
                   help="model weights in GiB, added to the total for a sanity check")
    p.add_argument("--fit", type=float, default=None, metavar="GIB",
                   help="instead of --vram: how many sequences fit in this many GiB")
    args = p.parse_args(argv)

    for key in ("vram", "weights", "fit"):
        value = getattr(args, key)
        if value is not None and (not math.isfinite(value) or value < 0
                                  or (key == "vram" and _gib_bytes(value) == 0)):
            p.error(f"--{key} must be finite and non-negative (--vram must be at least one byte)")
    if args.heads is not None and (args.heads <= 0 or args.kv_heads <= 0
                                   or args.heads % args.kv_heads):
        p.error("--heads must be positive and divisible by --kv-heads")
    try:
        plan = plan_capacity(args.layers, args.kv_heads, args.head_dim, args.seq,
                             args.batch, args.dtype, args.concurrency)
    except ValueError as exc:
        p.error(str(exc))

    total = plan["total_cache_bytes"]
    per_seq = plan["per_sequence_bytes"]
    if args.weights is not None:
        plan["weights_bytes"] = _gib_bytes(args.weights)
        plan["weights_and_cache_bytes"] = total + plan["weights_bytes"]
    if args.vram is not None:
        plan["vram_budget_bytes"] = _gib_bytes(args.vram)
        plan["over_budget"] = plan.get("weights_and_cache_bytes", total) > plan["vram_budget_bytes"]
    if args.fit is not None:
        plan["free_kv_budget_bytes"] = _gib_bytes(args.fit)
        plan["max_sequences"] = plan["free_kv_budget_bytes"] // per_seq
        plan["max_requests"] = plan["max_sequences"] // args.batch
    if args.json:
        print(json.dumps(plan, indent=2, allow_nan=False))
        return 0

    print(f"layers          {args.layers}")
    print(f"kv heads        {args.kv_heads}"
          + (f"  (GQA ratio {args.heads / args.kv_heads:.1f}:1 vs {args.heads} attention heads)"
             if args.heads else ""))
    print(f"head dim        {args.head_dim}")
    print(f"context         {args.seq:,} tokens")
    print(f"batch           {args.batch}")
    print(f"concurrency     {args.concurrency} resident request(s)")
    print(f"total sequences {plan['resident_sequences']}")
    print(f"dtype           {args.dtype} ({DTYPES[args.dtype]} B/element)")
    print("-" * 46)
    print(f"per sequence    {human(per_seq)}")
    print(f"total cache     {human(total)}")

    if args.weights is not None:
        served = plan["weights_and_cache_bytes"]
        print(f"weights         {args.weights:.2f} GiB")
        print(f"weights + cache {human(served)}")

    if args.vram is not None:
        budget = plan["vram_budget_bytes"]
        pct = 100.0 * (total / budget)
        print(f"share of {args.vram:g} GiB   {pct:.1f}%")
        if plan["over_budget"]:
            print("VERDICT: does not fit within budget (includes supplied weights)")

    if args.fit is not None:
        print(f"fits in {args.fit:g} GiB {plan['max_sequences']} sequence(s) of {args.seq:,} tokens")
        print(f"                {plan['max_requests']} complete request(s) at batch {args.batch}")
    print("Estimate: dense unsharded KV, excluding allocator/runtime overhead.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
