# amd-llm-kit

Small, read-only helpers for running LLM inference on AMD GPUs. No
framework, no daemon, no wrapper around your wrapper — standard library
Python and one bash launcher.

They exist because the boring questions arrive before the interesting ones:
does this box even have a usable ROCm stack, what is this `gfx` string, how
much VRAM will the KV cache take, is the card already full, and does the
server actually keep its latency once it is up.

| tool | question it answers |
| --- | --- |
| `doctor.py` | is this host able to run anything on ROCm at all? |
| `gfxmap.py` | what is `gfx942` / `gfx1100`, and what can the server use? |
| `kvcalc.py` | how much VRAM does the KV cache need for this context and workload? |
| `vramwatch.py` | is the card about to OOM while the model loads? |
| `bench.py` | what TTFT / chunk gaps / throughput does a running endpoint really give? |
| `preflight.py` | will this context and concurrency fit my KV budget? |

`serve_vllm.sh` wires the probes into a vLLM launch so the checks run before
the server does.

**Status, plainly:** the original kit was developed on Windows. The cache
math, target table and planner run without ROCm. The new code was tested on
Linux (Python 3.12), against a throwaway SSE server, fake VRAM readings and
a stub vLLM launcher. No run on a physical AMD GPU yet. The probes need a
working ROCm stack; a missing sensor is not a reading of zero. The sample
benchmark numbers below are illustrative, not vendor comparisons.

## What's new

- `gfxmap.py --advice`: attention and quantization candidates by target,
  pinned to vLLM 0.19.0. No forced backend.
- `kvcalc.py`: context, batch, KV dtype and resident-request concurrency in
  the same estimate; `--json` for scripts.
- `preflight.py`: model config + target + remaining KV budget in, candidate
  scheduler flags out. Single GPU, conventional full attention only.
- `bench.py --profile-vram`: match local VRAM polls to TTFT and arrival
  gaps; `--token-timing` reports token gaps only when the stream labels them.
- `bench.py --json`: keep versions, model shape and serving settings with
  the run. Supply a server-side manifest or collect one with `BENCH_ENV_OUT`.

See [GUIDE.md](GUIDE.md) for commands and limits.

## Requirements

- Python 3.9+, no third-party packages.
- For the probe tools: Linux + ROCm (`rocm-smi`, `rocminfo`) and
  `rocm-smi` on `PATH`.
- For `serve_vllm.sh`: `vllm` on `PATH`.
- For `bench.py`: a reachable OpenAI-compatible endpoint.

## doctor.py

Read-only probe of OS, ROCm install, `/dev/kfd`, render nodes, gfx target,
`HSA_OVERRIDE_GFX_VERSION`, the Python stack and the usual serving binaries.
Every check is timeboxed; nothing is installed.

Sample from a working ROCm host (the numbers below are illustrative — this
kit itself was written on Windows, see **Status**):

```
$ python3 doctor.py
[OK  ] operating system             Linux-6.8.0-...-generic-x86_64
[OK  ] ROCm install                 version 6.2.0
[OK  ] rocm-smi on PATH             /opt/rocm/bin/rocm-smi
[OK  ] compute device /dev/kfd      present
[OK  ] gfx target                   gfx942
[OK  ] PyTorch                      2.5.0 (HIP 6.2.41134)
verdict: environment looks usable for ROCm work
```

An `HSA_OVERRIDE_GFX_VERSION` is reported as `WARN` on purpose: an override
means the real target is masquerading as another one, which is exactly the
thing worth knowing when a kernel silently misbehaves. `--json` gives the
same data for scripts; the exit code is non-zero when anything is `FAIL`.

## gfxmap.py

Explains a gfx target: family, products, wavefront size, whether it has
matrix cores, which precisions it supports, and whether it is data-centre or
consumer silicon.

```
$ python3 gfxmap.py gfx942
gfx942    CDNA 3  (MI300A, MI300X, MI325X)
          wavefront 64, matrix cores: MFMA
          supported precisions: fp32, fp16, bf16, fp8, fp6
          shipping MI300/MI325 target; FP8 KV cache depends on runtime
```

`--all` prints the table. The practical distinction it encodes: CDNA parts
have MFMA and are what serving stacks ship kernels for; RDNA parts are
wave32 and graphics-first. Useful before you promise someone fp8 on a
desktop card.

Product rows are pinned by tests, because a wrong row is worse than a
missing one: `gfx940`/`gfx941` are A0 steppings that production MI300
enumerates past (`gfx942`), MI325X shares `gfx942`, `gfx950` is MI350/MI355,
and Navi 48 (`gfx1201`, RX 9070/XT) is not Navi 44 (`gfx1200`, RX 9060/XT).
When `rocminfo` disagrees with this table, `rocminfo` is right — open an
issue with the line.

```
python3 gfxmap.py --advice gfx942
```

`--advice` gives install targets and conditional backend / quantization
options, not the result of probing the installed wheel. `--json` returns
the same advice with links to the versioned sources.

## kvcalc.py

Sizes the KV cache from the model shape:

```
bytes = 2 * layers * kv_heads * head_dim * bytes_per_element * seq * batch * concurrency
```

`kv_heads` is the key/value head count, so grouped-query attention is
handled by construction — a 64-head model with 8 KV heads pays for 8, not 64
(there is a test for that).

```
$ python3 kvcalc.py --layers 80 --kv-heads 8 --head-dim 128 --seq 32768 --vram 192 --weights 140
...
per sequence    10.00 GiB
total cache     10.00 GiB
weights         140.00 GiB
weights + cache 150.00 GiB
share of 192 GiB   5.2%
Estimate: dense unsharded KV, excluding allocator/runtime overhead.
```

Weights are excluded unless you pass `--weights`; this is the cache only.
`--fit 192` asks how many 32k sequences fit in 192 GiB left for KV, and
`--dtype fp8` shows what halving the cache buys in bytes (not whether FP8
runs on the card). Use `--context-length` as an alias for `--seq`; batch is
sequences per request, concurrency is the number of resident requests. Do
not count the same sequences twice.

## preflight.py

Reads a local model config, combines the cache estimate with target advice,
and prints candidate scheduler flags without starting anything.

```
python3 preflight.py --config examples/dense-model.json --target gfx942 \
  --context 4096 --concurrency 4 --kv-budget-gib 3 --kv-dtype bf16
```

The budget is what is left for KV after weights and runtime overhead, not
board capacity. Single-GPU dense Llama/Mistral/Qwen2 layouts only. If the
cache or target doesn't fit the assumptions, no working launch is promised.

## vramwatch.py

Polls `rocm-smi --showmeminfo vram` and prints used/total per card, flagging
cards above a threshold. Run it in one terminal, start the server in the
other.

```
$ python3 vramwatch.py --interval 1 --alert-pct 90
--- 12:04:11 ---
 card0      9.4 /  191.7 GiB   4.9% |#                        |
 card0     48.2 /  191.7 GiB  25.1% |######                   |
```

`--once` is for scripts: exit `0` when clear, `2` when a card is hot, `3`
when `rocm-smi` is missing.

## bench.py

Times a live endpoint: TTFT per request, observed stream-chunk latency,
and aggregate tokens per second under a fixed concurrency. Streaming only.

Illustrative output:

```
$ python3 bench.py --base-url http://127.0.0.1:8000 --model my-model --requests 16 --concurrency 4
  0  ttft   0.181s  chunk-gap    21.4ms    46.7 tok/s  n=128 (usage)
  ...
ok 16  failed 0  token count from usage
aggregate: 430.2 tok/s over 4.76s wall
ttft p50/p90/p99 ms: 190 / 244 / 261
inter-chunk p50/p90/p99 ms: 21.0 / 23.9 / 25.1 ms
```

Two things it is deliberate about:

- **Token counts carry their own provenance.** It asks for
  `stream_options.include_usage`; a server that sends a `usage` block gives
  exact completion tokens and the sample is tagged `usage`. A server that
  rejects the field gets one retry without it, the count falls back to
  content deltas, and every line is tagged `chunks` — an approximation, said
  out loud instead of presented as exact.
- **Failures are samples, not exceptions.** A timeout or an HTTP error is
  reported per index and counted in `failed`; the exit code is `1` only when
  no request succeeded.

`--warmup` discards leading requests, `--json PATH` dumps the full per-request
set, `--timeout` sets the socket timeout. The percentiles are linear-interpolated
over successful samples only.

`--profile-vram` polls the GPU on the serving host and saves the timeline
and per-card correlations with TTFT and inter-chunk gaps. A content chunk
can hold several tokens; `--token-timing` asks vLLM for token IDs and reports
only verified adjacent single-token arrival gaps. The old JSON ITL keys
remain for compatibility and describe chunks. Correlation is not causation.

`--environment PATH` records an operator-supplied server snapshot.
`--server-local` probes software versions and architecture on this host.
Neither invents missing versions or settings. See the [run guide](GUIDE.md)
for profiling and manifest examples.

## serve_vllm.sh

Preflight, then `exec vllm serve` — the shell is replaced, so signals reach
vLLM directly.

```
LAYERS=32 KV_HEADS=8 bash serve_vllm.sh meta-llama/Llama-3.1-8B-Instruct 8192 1
```

Defaults are `--gpu-memory-utilization 0.90` and `--dtype bfloat16`; `TP`,
`PORT`, `GPU_UTIL`, `KV_DTYPE=fp8` and `EXTRA_ARGS` are overridable from the
environment. It refuses to start if the VRAM probe reports a card above
90% used. Set `LAYERS` and `KV_HEADS` and it prints the planned cache first
(the estimate is informational).
Set `BENCH_ENV_OUT=server-launch.json` to save the intended launch settings
and detected versions, before exec. That file is not proof startup worked.

## Tests

```
python3 -m unittest discover -v
```

62 tests: cache math and target rows, capacity and preflight CLIs, manifest
handling, SSE benchmarks with fake VRAM samples, and a stubbed launcher.
The test suite does not require a GPU; it is not a substitute for testing
the server on the intended card and ROCm stack.

## Licence

MIT.
