"""Align local whole-device VRAM samples with client-observed SSE events.

No token boundaries are inferred from text. Alignment uses a single monotonic
clock; each sensor read is placed at its acquisition midpoint. The analysis
is descriptive, not causal. Sampling must be on the actual serving host.
"""

import bisect
import math
import statistics
import threading
import time

from vramwatch import read_vram


class Sampler:
    def __init__(self, interval, reader=read_vram):
        self.interval = interval
        self.reader = reader
        self.origin = time.perf_counter()
        self.samples = []
        self.error = None
        self.done = threading.Event()
        self.thread = None

    def poll(self):
        begin = time.perf_counter()
        try:
            rows = self.reader()
            end = time.perf_counter()
            cards = {}
            for name, used, total in rows:
                if not (math.isfinite(used) and math.isfinite(total) and 0 <= used <= total and total > 0):
                    raise ValueError("invalid VRAM measurement")
                cards[name] = {"used_bytes": int(used), "total_bytes": int(total)}
            if not cards:
                raise ValueError("no GPU rows")
            self.samples.append({"t_s": (begin + end) / 2 - self.origin,
                                 "read_s": end - begin, "cards": cards})
        except Exception as exc:  # sensor is optional; endpoint benchmark must continue
            self.error = f"{type(exc).__name__}: {exc}"
            return False
        return True

    def start(self):
        if not self.poll():
            return
        def loop():
            while not self.done.wait(self.interval):
                if not self.poll():
                    return
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.done.set()
        if self.thread is not None:
            self.thread.join()


def _correlation(xs, ys):
    if len(xs) < 3:
        return None, "fewer than three distinct sample times"
    mx, my = statistics.mean(xs), statistics.mean(ys)
    xdiff = [x - mx for x in xs]
    ydiff = [y - my for y in ys]
    norm = math.sqrt(sum(x*x for x in xdiff) * sum(y*y for y in ydiff))
    if not norm:
        return None, "constant series"
    return max(-1.0, min(1.0, sum(x*y for x, y in zip(xdiff, ydiff))/norm)), None


def report(samples, results, interval, error=None):
    # Assign each latency observation once per device (nearest in time).
    # Aggregate outcomes per nonempty poll so bursts of deltas from a single
    # request/VRAM sample do not inflate the number of paired observations.
    events = {"ttft_ms": [], "inter_chunk_ms": [], "verified_inter_token_ms": []}
    for result in results:
        trace = result.get("stream_timeline")
        if not result.get("ok") or not trace:
            continue
        events["verified_inter_token_ms"].extend(trace.get("verified_token_gaps", []))
        deltas = trace["content_delta_s"]
        if deltas:
            events["ttft_ms"].append((deltas[0], (deltas[0] - trace["start_s"])*1000))
        events["inter_chunk_ms"].extend((b, (b-a)*1000) for a, b in zip(deltas, deltas[1:]))
    cards = sorted({card for row in samples for card in row["cards"]})
    output = {}
    for card in cards:
        rows = [s for s in samples if card in s["cards"]]
        times = [s["t_s"] for s in rows]
        table = {}
        for name, obs in events.items():
            sums, counts = {}, {}
            for when, latency in obs:
                i = bisect.bisect_left(times, when)
                choices = [j for j in (i-1, i) if 0 <= j < len(times)]
                j = min(choices, key=lambda j: abs(times[j]-when))
                if abs(times[j]-when) + rows[j]["read_s"]/2 > interval:  # no extrapolation across telemetry gaps
                    continue
                sums[j] = sums.get(j, 0.0) + latency
                counts[j] = counts.get(j, 0) + 1
            xs = [100 * rows[j]["cards"][card]["used_bytes"] / rows[j]["cards"][card]["total_bytes"] for j in sums]
            ys = [sums[j]/counts[j] for j in sums]
            corr, reason = _correlation(xs, ys)
            table[name] = {"pearson_r": corr, "reason": reason, "paired_samples": len(xs),
                           "matched_events": sum(counts.values()), "total_events": len(obs)}
        output[card] = table
    return {"status": "partial" if error and samples else "unavailable" if not samples else "ok",
            "scope": "local whole-device memory; this is not per-process or server-side latency",
            "timebase": "seconds since profiler start, client monotonic clock; VRAM acquisition midpoint",
            "method": "Pearson(VRAM % used, mean latency per matched poll); nearest sample at event end; half of read duration included in skew bound",
            "interval_s": interval, "max_alignment_skew_s": interval, "error": error,
            "samples": samples, "correlations": output,
            "latency_note": "TTFT is first nonempty content delta; chunk gaps are not token ITL. Verified ITL requires consecutive explicitly single-token deltas; all latency is client-side. Association is not causation."}
