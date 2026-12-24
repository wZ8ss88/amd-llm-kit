#!/usr/bin/env python3
"""Measure TTFT, inter-content-chunk latency and throughput against an OpenAI-compatible endpoint.

Streaming is required for all three: TTFT is the time to the first content
delta. The legacy ITL field is the gap between consecutive content deltas, NOT exact
per-token latency for batched SSE chunks. Aggregate throughput is counts over
wall time. Token counts come from the server's ``usage`` block when it sends
one (``stream_options.include_usage``); if the server rejects that field the
request is retried without it and the count falls back to content deltas,
which is reported honestly as ``counted=chunks`` rather than passed off as
exact.
"""

import argparse
import ipaddress
import math
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from bench_profile import Sampler, report as profile_report
from repro import add_manifest_args, collect_manifest


class BenchError(Exception):
    pass


def percentile(values, pct):
    """Linear-interpolated percentile, same convention as numpy's default."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _payload(delta):
    if not isinstance(delta, dict):
        return ""
    content = delta.get("content")
    if isinstance(content, str):
        return content
    return ""


def one_request(base_url, model, prompt, max_tokens, api_key, timeout, want_usage=True, profile_origin=None,
                token_timing=False):
    """Run one streamed request and time it.

    Returns a dict with ttft/total/tokens/tps/itl and counted=usage|chunks.
    """
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": 0.0,
    }
    if token_timing:
        body["return_token_ids"] = True  # vLLM extension; no IDs are retained
    if want_usage:
        body["stream_options"] = {"include_usage": True}

    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key

    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    start = time.perf_counter()
    first = None
    deltas = [] if profile_origin is not None else None
    verified = []
    prev_single = None
    gaps = []
    tokens = 0
    usage_tokens = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            chunk = raw.decode("utf-8", "replace").strip()
            if not chunk.startswith("data:"):
                continue
            payload = chunk[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                prev_single = None
                continue

            usage = obj.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                usage_tokens = usage["completion_tokens"]

            choices = obj.get("choices") or [{}]
            delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
            if not _payload(delta):
                # A reasoning/tool/undecoded token may intervene even with no
                # visible text. Never bridge such events as token observations.
                prev_single = None
                continue

            now = time.perf_counter()
            if token_timing:
                ids = choices[0].get("token_ids")
                single = isinstance(ids, list) and len(ids) == 1 and type(ids[0]) is int and ids[0] >= 0
                if single and prev_single is not None:
                    verified.append((now, (now - prev_single) * 1000))
                prev_single = now if single else None
            if deltas is not None:
                deltas.append(now - profile_origin)
            if first is None:
                first = now
            else:
                gaps.append(now - last)
            last = now
            tokens += 1

    end = time.perf_counter()
    if first is None:
        raise BenchError("no content deltas received")

    counted = "usage" if usage_tokens else "chunks"
    if usage_tokens:
        tokens = usage_tokens
    result = {
        "ok": True,
        "ttft": first - start,
        "total": end - start,
        "tokens": tokens,
        "counted": counted,
        "tps": tokens / (end - first) if end > first else 0.0,
        "itl": statistics.mean(gaps) * 1000 if gaps else float("nan"),
    }
    if token_timing:
        result["verified_token_gaps"] = len(verified)
        result["mean_verified_itl_ms"] = statistics.mean(ms for _, ms in verified) if verified else None
    if deltas is not None:
        result["stream_timeline"] = {"start_s": start - profile_origin, "end_s": end - profile_origin,
                                     "content_delta_s": deltas}
        if token_timing:
            result["stream_timeline"]["verified_token_gaps"] = [[when - profile_origin, ms]
                                                              for when, ms in verified]
    return result


def _safe_error(exc):
    # HTTP reasons, exception messages and even URL strings may contain secrets.
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    if isinstance(exc, urllib.error.URLError):
        return "URL transport failure (" + type(exc.reason).__name__ + ")"
    if isinstance(exc, BenchError):
        return "no content deltas received"
    return type(exc).__name__


def run_once(args, index, lock, results, profile_origin=None):
    try:
        res = one_request(args.base_url, args.model, args.prompt, args.max_tokens,
                          args.api_key, args.timeout, want_usage=not args.no_usage,
                          profile_origin=profile_origin, token_timing=args.token_timing)
    except urllib.error.HTTPError as exc:
        if (args.token_timing or not args.no_usage) and exc.code in (400, 422):
            try:
                res = one_request(args.base_url, args.model, args.prompt, args.max_tokens,
                                  args.api_key, args.timeout, want_usage=False,
                                  profile_origin=profile_origin)
                res["note"] = "retried without optional stream_options/return_token_ids after HTTP " + str(exc.code)
                if args.token_timing:
                    res.update(verified_token_gaps=0, mean_verified_itl_ms=None)
            except Exception as inner:  # noqa: BLE001 - reported, not raised
                res = {"ok": False, "error": _safe_error(inner)}
        else:
            res = {"ok": False, "error": "HTTP " + str(exc.code)}
    except Exception as exc:  # noqa: BLE001 - every failure is one failed sample
        res = {"ok": False, "error": _safe_error(exc)}
    res["index"] = index
    with lock:
        results.append(res)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def _strict(data):
    if isinstance(data, float) and not math.isfinite(data):
        return None
    if isinstance(data, dict):
        return {key: _strict(val) for key, val in data.items()}
    if isinstance(data, (list, tuple)):
        return [_strict(v) for v in data]
    return data


def _loopback(url):
    hostname = urlsplit(url).hostname
    if hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="Explain in three sentences why p99 latency matters more than the mean.")
    ap.add_argument("--requests", type=positive, default=16)
    ap.add_argument("--concurrency", type=positive, default=4)
    ap.add_argument("--max-tokens", type=positive, default=128)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--no-usage", action="store_true",
                    help="never ask for a usage block; count content deltas only")
    ap.add_argument("--json", default="", metavar="PATH")
    ap.add_argument("--token-timing", action="store_true",
                    help="request vLLM return_token_ids; report client-observed gaps only between consecutive single-token deltas")
    ap.add_argument("--profile-vram", action="store_true",
                    help="poll local rocm-smi and align device usage with client-observed latency")
    ap.add_argument("--vram-interval", default=0.5, type=float, metavar="SECONDS",
                    help="pause between VRAM polls, also maximum event alignment skew (default: 0.5)")
    ap.add_argument("--vram-same-host", action="store_true",
                    help="explicitly confirm the serving GPU is local for a non-loopback URL")
    add_manifest_args(ap)
    args = ap.parse_args(argv)
    try:
        url = urlsplit(args.base_url)
        valid_url = (url.scheme in ("http", "https") and bool(url.hostname)
                     and url.username is None and not url.query and not url.fragment)
        _ = url.port  # non-numeric or out-of-range ports raise ValueError
    except ValueError:
        valid_url = False
    if not valid_url:
        ap.error("--base-url must be an HTTP(S) URL without userinfo, query or fragment")
    if not math.isfinite(args.vram_interval) or args.vram_interval < 0.05:
        ap.error("--vram-interval must be finite and >= 0.05 seconds")
    if args.profile_vram and not (_loopback(args.base_url) or args.vram_same_host):
        ap.error("VRAM profiling requires the serving GPU on this host; confirm with --vram-same-host")
    try:
        manifest = collect_manifest(args) if args.json or args.environment or args.server_local else None
    except ValueError as exc:
        ap.error(str(exc))

    for _ in range(max(0, args.warmup)):
        try:
            one_request(args.base_url, args.model, args.prompt, 16, args.api_key,
                        args.timeout, want_usage=not args.no_usage, token_timing=args.token_timing)
        except Exception as exc:  # noqa: BLE001 - warmup is best-effort
            print("warmup failed:", _safe_error(exc), file=sys.stderr)

    results = []
    lock = threading.Lock()
    sem = threading.Semaphore(args.concurrency)

    sampler = Sampler(args.vram_interval) if args.profile_vram else None

    def worker(index):
        with sem:
            run_once(args, index, lock, results, sampler.origin if sampler else None)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(args.requests)]
    if sampler:
        sampler.start()
    try:
        started = time.perf_counter()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        wall = time.perf_counter() - started
    finally:
        if sampler:
            sampler.stop()
    results.sort(key=lambda r: r["index"])

    ok = [r for r in results if r.get("ok")]
    failed = len(results) - len(ok)

    for res in sorted(results, key=lambda x: x["index"]):
        if res.get("ok"):
            print("{:>3}  ttft {:7.3f}s  chunk-gap {:7.1f}ms  {:6.1f} tok/s  n={} ({})".format(
                res["index"], res["ttft"], res["itl"], res["tps"], res["tokens"], res["counted"]))
        else:
            print("{:>3}  FAIL  {}".format(res["index"], res["error"]))

    ttfts = [r["ttft"] for r in ok]
    itls = [r["itl"] for r in ok if math.isfinite(r["itl"])]
    total_tokens = sum(r["tokens"] for r in ok)
    counted = {r["counted"] for r in ok}

    summary = {
        "requests": len(results),
        "failed": failed,
        "wall_seconds": wall,
        "counted": "usage" if counted == {"usage"} else "chunks" if counted == {"chunks"} else "mixed" if counted else "none",
        "aggregate_tokens_per_second": total_tokens / wall if wall else 0.0,
        "ttft_ms": {p: percentile(ttfts, p) * 1000 for p in (50, 90, 99)},
        "itl_ms": {p: percentile(itls, p) for p in (50, 90, 99)},
    }

    print()
    print("ok {}  failed {}  token count from {}".format(len(ok), failed, summary["counted"]))
    print("aggregate: {:.1f} tok/s over {:.2f}s wall".format(summary["aggregate_tokens_per_second"], wall))
    if ok:
        print("ttft p50/p90/p99 ms: {:.0f} / {:.0f} / {:.0f}".format(
            *[summary["ttft_ms"][p] for p in (50, 90, 99)]))
        print("inter-chunk p50/p90/p99 ms: {:.1f} / {:.1f} / {:.1f}".format(
            *[summary["itl_ms"][p] for p in (50, 90, 99)]))
    else:
        print("no successful sample; p50/p90/p99 are nan")
    if summary["counted"] in ("chunks", "mixed"):
        print("note: token counts follow content deltas, so they are an approximation")

    payload = {"summary": summary, "results": results, "manifest": manifest,
               "latency_note": "itl/itl_ms are client-observed inter-content-delta gaps, not token-level times"}
    if args.token_timing:
        observed = [(r["verified_token_gaps"], r["mean_verified_itl_ms"]) for r in ok
                    if r.get("verified_token_gaps", 0)]
        n = sum(k for k, _ in observed)
        summary["verified_token_gaps"] = n
        summary["mean_verified_itl_ms"] = sum(k * ms for k, ms in observed) / n if n else None
        print("verified adjacent single-token arrival gaps:", n,
              "(no per-token time imputed for batched or unlabelled deltas)")
    if sampler:
        profile = profile_report(sampler.samples, results, args.vram_interval, sampler.error)
        payload["vram_profile"] = profile
        print("local VRAM profile:", profile["status"], f"({len(sampler.samples)} polls)")
        if sampler.error:
            print("sensor:", sampler.error, file=sys.stderr)
        for card, metrics in profile["correlations"].items():
            for key, row in metrics.items():
                corr = row["pearson_r"]
                detail = f"r={corr:.3f}" if corr is not None else f"n/a: {row['reason']}"
                print(f"{card} {key}: {detail} ({row['paired_samples']} paired poll times)")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(_strict(payload), fh, indent=2, allow_nan=False)
        print("wrote", args.json)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
