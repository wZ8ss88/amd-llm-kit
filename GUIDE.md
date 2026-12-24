# Planning a run and keeping its evidence

The planner runs offline. The examples below do **not** represent measurements
on an AMD card. Use the Python environment that serves the model when collecting
server metadata; the benchmark client may live on a completely different host.

## 1. Identify the actual GPU

```sh
python3 gfxmap.py --advice gfx942
python3 gfxmap.py --json gfx942 gfx1201
```

Read the install target, the conditional backends and the sources separately.
The reference matrix is pinned to vLLM 0.19.0, **not** the latest release or a
claim about all wheels. An ISA with native FP8 does not make an arbitrary
FP8 checkpoint, attention implementation or server setup compatible. On
unlisted targets the tool does not recommend launch flags.

## 2. Model a multi-user budget

```sh
python3 kvcalc.py --layers 80 --kv-heads 8 --head-dim 128 --context-length 32768 \
  --batch 2 --concurrency 3 --dtype bf16 --vram 64 --weights 5 --json
python3 preflight.py --config examples/dense-model.json --target gfx942 \
  --context 4096 --batch 1 --concurrency 4 --kv-budget-gib 3 --kv-dtype bf16
```

In the first example six independent resident sequences require **60 GiB**
for full-length dense KV (65 GiB with 5 GiB of weights). Batch here is
sequences per request, not a continuous scheduler's token batch. If the
number you have already counts *all* active sequences, pass it only once.
Use prompt plus generated length. No sharing, cache-block rounding, per-rank
sharding or kernel scratch space is included; plan net remaining KV capacity.

Preflight reads an actual local model's config.json or the illustrative
example. Supported shapes: single-GPU conventional full-attention
Llama/Mistral/Qwen2. Sliding-window, hybrid, MLA and unrecognized layouts are
not silently treated as dense. Default target comes from local rocminfo; use
an explicit target for offline planning. The sample model needs 2 GiB at
4 concurrent sequences; its flags cap resident sequences at the requested
number rather than using spare memory. Exit 0: a candidate within the modeled
budget; 1: insufficient budget or no applicable recommendation; 2: bad input
or unsupported layout. Candidate flags are not executed. Only FP16/BF16 plans
can yield scheduler flags; check that the actual server uses the assumed
cache dtype, and verify the model/board before launch. For partial batches the
recommended limit is rounded down to whole requests.

## 3. Record the server environment

If this kit starts vLLM, set the optional environment variables:
```sh
BENCH_ENV_OUT=server-launch.json MODEL_CONFIG_PATH=/path/to/config.json \
  bash serve_vllm.sh /path/to/model 4096 1
```
The helper captures the known launch flags *before* exec. This is the intended
configuration, not a check that startup succeeded. The model-config file is
local and optional; no model download is made just to record it. For a remote
server copy this JSON from that host, or supply an operator-authored document
in the format of `examples/server-environment.json` (replace illustrative
values). Selected parameters only: model/config revision, shape, dtype and
quantization; scheduler, parallelism, memory and attention settings. Defaults
the serving engine establishes later aren't invented; arbitrary extra flags
are not copied. Check shell launcher settings if operating outside its usual
single-node setup. Do not put credentials or proprietary data in metadata.

## 4. Measure and correlate

Run this on the actual GPU-serving host; do not use a loopback port forward
to a remote accelerator as evidence of local GPU telemetry.
```sh
python3 bench.py --base-url http://127.0.0.1:8000 --model my-served-name \
  --requests 24 --concurrency 4 --profile-vram --vram-interval 0.5 \
  --token-timing --environment server-launch.json --json run.json
```
For a truly local stack `--server-local` can instead (or additionally) probe
versions and targets: the ROCm version file, Python torch/vllm package
metadata and rocminfo. Operator fields win; missing fields remain null, and
sources are recorded per field. The workload records the requested model,
request knobs, UTC time and prompt hash, not the prompt or API key. Keep the
original prompt separately to reproduce it. For a non-loopback endpoint the
local sensor requires an explicit `--vram-same-host` assertion. Without a
local GPU, omit profiling to run the normal client benchmark.

Each result preserves its TTFT and inter-content-delta gaps. Chunks can
contain multiple tokens: without separate evidence, ITL is *not known*.
`--token-timing` uses vLLM's optional
[`return_token_ids` extension](https://docs.vllm.ai/en/v0.19.0/api/vllm/entrypoints/openai/chat_completion/protocol/);
a verified inter-token **arrival** gap requires two adjacent one-token content
deltas. Unsupported fields may be retried without optional extensions.
IDs and tokens are never retained. Network arrival timing is not GPU
kernel timing. Old JSON keys `itl` and `itl_ms` mean inter-chunk values
for compatibility, not verified token timings.

The VRAM report stores per-card samples and the client's timeline on one
monotonic clock. For each card, first-content times and subsequent arrivals
are matched to a nearby sensor poll; latency observations in that poll are
averaged before Pearson correlation. Report matched event and sample counts,
not just the coefficient: fewer than three pairs or a constant series
yields null with a reason. Sampling cadence, polling time, co-tenants and
network buffering limit interpretation; correlation does not establish that
VRAM pressure caused the latency. A failed optional sensor must not turn
successful endpoint requests into failures. No hardware claim follows from
the synthetic test fixtures.

## Verify without a GPU

```sh
python3 -m unittest discover -v
python3 -m compileall -q .
bash -n serve_vllm.sh
```

The suite exercises offline plans, compatibility advice, synthetic telemetry,
a local SSE fixture, strict JSON, manifest redaction and a controlled stub in
place of vLLM for the launcher hook. Run a separate real-server smoke test
on your AMD host before adopting recommended parameters.
