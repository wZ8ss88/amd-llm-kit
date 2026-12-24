#!/usr/bin/env python3
"""Map an AMD GPU target (gfx arch) to what it actually is.

Handy when a log line, a container tag or a support thread says `gfx1030`
and you need to know whether the box can run a given precision, what its
wavefront size is, and whether mainstream serving stacks target it.

Data is descriptive, not aspirational: CDNA parts are the ones with
matrix cores (MFMA) and the ones vLLM/ROCm ship kernels for; RDNA parts
are consumer/graphics oriented and mostly lack MFMA.

Stdlib only.

    python gfxmap.py gfx942
    python gfxmap.py gfx1100 gfx1201
    python gfxmap.py --all
"""

from __future__ import annotations

import argparse
import json
import sys

# target -> (family, product examples, wavefront, matrix cores, precisions, note)
ARCH = {
    "gfx900": ("Vega 10", "Vega 56/64", 64, "no MFMA",
               "fp32, fp16", "legacy, ROCm support frozen"),
    "gfx906": ("Vega 20", "Radeon VII, MI50, MI60", 64, "MFMA (fp32/fp16)",
               "fp32, fp16", "legacy HPC, dropped from recent ROCm"),
    "gfx908": ("CDNA 1", "MI100", 64, "MFMA",
               "fp32, fp16, bf16", "first CDNA; no fp8"),
    "gfx90a": ("CDNA 2", "MI210, MI250, MI250X", 64, "MFMA",
               "fp32, fp16, bf16", "bf16 support; still widely deployed"),
    "gfx940": ("CDNA 3", "MI300A (A0 silicon)", 64, "MFMA",
               "fp32, fp16, bf16, fp8, fp6",
               "A0 stepping; production MI300A enumerates as gfx942"),
    "gfx941": ("CDNA 3", "MI300X (A0 silicon)", 64, "MFMA",
               "fp32, fp16, bf16, fp8, fp6",
               "A0 stepping; production MI300X enumerates as gfx942"),
    "gfx942": ("CDNA 3", "MI300A, MI300X, MI325X", 64, "MFMA",
               "fp32, fp16, bf16, fp8, fp6",
               "shipping MI300/MI325 target; FP8 KV cache depends on runtime"),
    "gfx950": ("CDNA 4", "MI350X, MI355X", 64, "MFMA",
               "fp32, fp16, bf16, fp8, fp6, fp4",
               "MI350 series only; fp4 tensor ops, 256 GiB class HBM"),
    "gfx1010": ("RDNA 1", "RX 5700", 32, "no MFMA",
               "fp32, fp16", "graphics first"),
    "gfx1030": ("RDNA 2", "RX 6800/6900", 32, "no MFMA",
               "fp32, fp16", "consumer; ROCm works, no matrix cores"),
    "gfx1031": ("RDNA 2", "RX 6700", 32, "no MFMA", "fp32, fp16", "consumer"),
    "gfx1032": ("RDNA 2", "RX 6600", 32, "no MFMA", "fp32, fp16", "consumer"),
    "gfx1100": ("RDNA 3", "RX 7900 XTX", 32, "WMMA",
               "fp32, fp16, bf16", "wave32; consumer"),
    "gfx1101": ("RDNA 3", "RX 7800/7700", 32, "WMMA", "fp32, fp16, bf16", "consumer"),
    "gfx1102": ("RDNA 3", "RX 7600", 32, "WMMA", "fp32, fp16", "consumer"),
    "gfx1103": ("RDNA 3", "integrated RDNA3", 32, "WMMA", "fp32, fp16", "iGPU"),
    "gfx1150": ("RDNA 3.5", "Strix Point", 32, "WMMA",
                "fp32, fp16, bf16", "mobile APU, unified memory"),
    "gfx1151": ("RDNA 3.5", "Strix Halo", 32, "WMMA",
                "fp32, fp16, bf16", "large unified memory APU"),
    "gfx1200": ("RDNA 4", "RX 9060, RX 9060 XT", 32, "WMMA",
                "fp32, fp16, bf16, fp8", "Navi 44; newest consumer, needs recent ROCm"),
    "gfx1201": ("RDNA 4", "RX 9070, RX 9070 XT", 32, "WMMA",
                "fp32, fp16, bf16, fp8", "Navi 48; newest consumer, needs recent ROCm"),
}


def lookup(target: str) -> tuple[str, ...] | None:
    """Return the tuple for `target`, or None when unknown."""
    return ARCH.get(target.strip().lower())


def describe(target: str) -> str:
    row = lookup(target)
    if row is None:
        return (f"{target:<9} unknown target\n"
                f"{'':<9} not in the table -- check `rocminfo` for the real "
                f"gfx string, or run --all")
    family, products, wave, mfma, prec, note = row
    return "\n".join((
        f"{target:<9} {family}  ({products})",
        f"{'':<9} wavefront {wave}, matrix cores: {mfma}",
        f"{'':<9} supported precisions: {prec}",
        f"{'':<9} {note}",
    ))


# The *pinned* reference stack matters: selectors and wheel coverage change.
VLLM_BASELINE = "0.19.0"
DOCS = {
    "target_support": "https://docs.vllm.ai/en/v0.19.0/getting_started/installation/gpu/",
    "selector": "https://github.com/vllm-project/vllm/blob/v0.19.0/vllm/platforms/rocm.py",
    "aiter": "https://github.com/vllm-project/vllm/blob/v0.19.0/vllm/_aiter_ops.py",
    "quantization": "https://docs.vllm.ai/en/v0.19.0/features/quantization/",
}

# Exact targets from the vLLM 0.19 installation guide. Capability of the ISA
# alone is NOT evidence that a build contains kernels for a GPU or model.
_INSTALL_TARGETS = frozenset({
    "gfx90a", "gfx942", "gfx950", "gfx1100", "gfx1101", "gfx1150", "gfx1151",
    "gfx1200", "gfx1201",
})
_FP8_CANDIDATES = frozenset({"gfx942", "gfx950", "gfx1200", "gfx1201"})


def advice(target: str) -> dict:
    """Offline, conservative decoder MHA/GQA advice, not a runtime probe.

    'supported' in target_support is only the published install-target list.
    Individual backends/formats are candidates, never detected capabilities.
    Accept colon-qualified rocminfo target IDs, but do not infer neighboring ISAs.
    """
    raw = target.strip().lower()
    arch = raw.split(":", 1)[0]
    row = lookup(arch)
    listed = arch in _INSTALL_TARGETS
    report = {
        "schema_version": 1, "target": arch, "known": row is not None,
        "family": row[0] if row else None, "reference_vllm": VLLM_BASELINE,
        "target_support": "supported" if listed else "unknown",
        "status": "conditional" if listed else "unknown",
        "attention": [], "quantization": [], "serve_args": [],
        "build_env": {}, "reference_rocm_min": None,
        "notes": [], "sources": dict(DOCS),
    }
    if not listed:
        report["notes"].append(
            "No install-target entry in the reference release; no launch "
            "profile inferred. Check rocminfo and your exact vLLM build."
        )
        return report

    # No forced backend or quantization. `auto` retains checkpoint/runtime
    # selection, rather than inventing a memory budget or opting into FP8.
    report["serve_args"] = ["--dtype", "auto", "--kv-cache-dtype", "auto"]
    # Scope source builds to the actual target; this is not a runtime override.
    report["build_env"] = {"PYTORCH_ROCM_ARCH": arch}
    report["reference_rocm_min"] = (
        "7.0" if arch == "gfx950" else
        "7.0.2" if arch in {"gfx1150", "gfx1151"} else "6.3"
    )
    report["attention"] = ["ROCM_ATTN", "TRITON_ATTN"]
    if arch in {"gfx942", "gfx950"}:
        report["attention"] += ["ROCM_AITER_FA", "ROCM_AITER_UNIFIED_ATTN"]
        report["notes"].append(
            "AITER candidates require a compatible installed AITER package "
            "and enabled/supported kernel for the model and shape."
        )
    if arch in _FP8_CANDIDATES:
        report["quantization"].append("FP8 (conditional)")
        encoding = "E4M3FNUZ" if arch == "gfx942" else "E4M3FN"
        report["notes"].append(
            f"vLLM's platform reports native {encoding} here. For an FP8 "
            "checkpoint, check the exact quantization method, scaling and "
            "available kernels; native format support alone is insufficient."
        )
    else:
        report["notes"].append(
            "Start with an unquantized checkpoint. No native FP8 "
            "candidate is listed for this target in the reference selector."
        )
    if arch == "gfx950":
        report["notes"].append(
            "MX formats are a hardware candidate here; match the checkpoint "
            "and kernel rather than enabling a generic 4-bit flag."
        )
    report["notes"].append(
        "Ordinary decoder attention only (not MLA/sparse/vision). "
        "Let vLLM select the backend; verify its startup log, dtype and "
        "wheel support before benchmarking your workload."
    )
    return report


def format_advice(r: dict) -> str:
    return "\n".join([
        f"{r['target']}: {r['status']} (vLLM {r['reference_vllm']}, not probed)",
        f"  install target: {r['target_support']}",
        "  attention candidates: " + (", ".join(r["attention"]) or "not established"),
        "  quantization candidates: " + (", ".join(r["quantization"]) or "none recommended"),
        "  baseline options: " + (" ".join(r["serve_args"]) or "none"),
        *([f"  single-target source build: PYTORCH_ROCM_ARCH={r['target']}",
           f"  documented ROCm floor: {r['reference_rocm_min']} (check GPU/OS/wheel matrix)"]
          if r["build_env"] else []),
        *("  - " + note for note in r["notes"]),
        "  references: " + " | ".join(r["sources"].values()),
    ])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Explain an AMD gfx target.",
        epilog="Targets come from rocminfo / rocm-smi; they are not guessable.",
    )
    p.add_argument("targets", nargs="*", help="gfx target(s), e.g. gfx942")
    p.add_argument("--all", action="store_true", help="print the whole table")
    p.add_argument("--advice", action="store_true",
                   help="show versioned vLLM deployment advice (not a runtime probe)")
    p.add_argument("--json", action="store_true",
                   help="print advice as a JSON list (implies --advice)")
    args = p.parse_args(argv)
    if args.advice or args.json:
        if not args.all and not args.targets:
            p.error("give at least one target or --all")
        reports = [advice(t) for t in (sorted(ARCH) if args.all else args.targets)]
        print(json.dumps(reports, indent=2) if args.json
              else "\n\n".join(format_advice(r) for r in reports))
        return 0 if all(r["known"] for r in reports) else 1


    if args.all:
        for t in sorted(ARCH):
            print(describe(t))
            print()
        return 0

    if not args.targets:
        p.error("give at least one target or --all")

    for i, t in enumerate(args.targets):
        if i:
            print()
        print(describe(t))
    return 0 if all(lookup(t) for t in args.targets) else 1


if __name__ == "__main__":
    sys.exit(main())
