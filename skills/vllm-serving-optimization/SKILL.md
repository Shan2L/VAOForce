---
name: vllm-serving-optimization
description: Optimize vLLM serving throughput and latency with VAOForce/vllmSweep, scheduler-first sweeps, ROCm profiling, and kernel handoff rules. Use when tuning vLLM serving, VAOForce vllmSweep, batch scheduling, max_num_batched_tokens, max_num_seqs, chunked prefill, PagedAttention, ROCm vLLM performance, or deciding whether to tune scheduler parameters or kernels.
version: 1.0.0
author: VAOForce
license: MIT
tags: [vLLM, VAOForce, vllmSweep, Serving Optimization, Scheduler Tuning, Kernel Profiling, ROCm, PagedAttention, Continuous Batching]
dependencies: [vllm, VAOForce, vllmSweep, vllmBench, rocprofv3]
---

# vLLM Serving Optimization

## Principle

Optimize vLLM serving as a closed loop between scheduler shape and kernel efficiency:

1. Scheduler layer decides what work reaches the GPU.
2. Kernel layer decides how fast that work runs.
3. Tune scheduler first, measure, then profile or optimize kernels only when scheduler evidence shows the GPU is already well fed.
4. After kernel changes, rerun scheduler sweeps because the best batch and prefill/decode parameters may move.

Default stance: do not start by editing kernels. First eliminate idle GPU time, bad batching, KV fragmentation, and workload/SLA mismatch.

## Default Workflow

When asked to optimize vLLM serving:

1. Establish target constraints:
   - model, hardware, GPU count, dtype/quantization, ROCm/CUDA stack
   - workload mix: prefill-heavy, decode-heavy, balanced, long-context
   - objective: throughput under P99 TTFT/TPOT limits, minimum latency, or Pareto frontier
   - hard constraints: no OOM, failed requests = 0, max memory, SLA

2. Use VAOForce `vllmSweep` as the preferred execution path:
   - Read `VAOForce/.hermes/plugins/README.md` if exact tool flow is needed.
   - Use `get_vllm_sweep_example_config` if the user has not provided a spec.
   - Build a `grid` or `cascade` spec.
   - Call `plan_vllm_sweep` and show case count, preview diffs, warnings, target container, and artifact paths.
   - Start the sweep only after explicit user confirmation.
   - Poll with `poll_vllm_sweep`.
   - Summarize with `summarize_vllm_sweep`.
   - Do not run host-side `vllm` commands when a target container is being used.

3. If `vllmSweep` is unavailable, preserve the same experiment shape manually:
   - one baseline
   - named workloads
   - staged parameter changes
   - per-case logs and metrics
   - ranked results plus next-round recommendations

4. Only enter profiling or kernel optimization after the scheduler sweep identifies a stable best region and remaining bottleneck evidence.

## Scheduler-First Sweep Order

Prefer staged/cascade sweeps over large full grids.

1. Baseline:
   - Confirm the model serves reliably.
   - Record vLLM version, backend logs, attention backend, dtype, quantization, TP/PP, memory use, JIT/compile warmup.
   - Run enough warmup or repeated cases to avoid treating compilation noise as performance.

2. Workload layers:
   - balanced: e.g. 2048 input / 128 output
   - decode-heavy: short or medium input / long output
   - prefill-heavy: long input / short output
   - long-context pressure when relevant

3. Capacity and batching:
   - `--gpu-memory-utilization`
   - `--max-num-batched-tokens`
   - `--max-num-seqs`
   - `--max-model-len`
   - KV cache pressure and OOM boundary

4. Scheduler features:
   - chunked prefill on/off or chunk size when supported
   - prefix caching on/off
   - scheduling policy if exposed
   - prefill/decode interference symptoms

5. Concurrency/request-rate ramp:
   - sweep `bench_cfg.--max-concurrency` or request rate
   - derive `--num-prompts` from concurrency, e.g. `max(value * 2, 16)`
   - identify peak throughput, knee point, and SLA-safe point

6. Refine:
   - run a smaller sweep around the best region
   - output recommended configs per workload class, not one universal winner unless evidence supports it

## Recommended `vllmSweep` Shape

Use cascade mode when possible:

```json
{
  "mode": "cascade",
  "fixed": {
    "container_name": "vllm-rocm",
    "model": "/models/MODEL",
    "serve_cfg": {
      "--host": "0.0.0.0",
      "--trust-remote-code": null,
      "--gpu-memory-utilization": 0.9
    },
    "bench_cfg": {
      "--backend": "vllm",
      "--host": "127.0.0.1",
      "--dataset-name": "random-ids",
      "--ignore-eos": null
    }
  },
  "workloads": [
    {"name": "balanced", "overrides": {"bench_cfg": {"--random-input-len": 2048, "--random-output-len": 128}}},
    {"name": "decode_heavy", "overrides": {"bench_cfg": {"--random-input-len": 512, "--random-output-len": 512}}},
    {"name": "prefill_heavy", "overrides": {"bench_cfg": {"--random-input-len": 4096, "--random-output-len": 64}}}
  ],
  "stages": [
    {
      "name": "concurrency_ramp",
      "type": "ramp",
      "path": "bench_cfg.--max-concurrency",
      "values": [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128],
      "required_values": [1, 2, 4, 8, 16, 32, 64],
      "derived": [{"path": "bench_cfg.--num-prompts", "expr": "max(value * 2, 16)"}],
      "stop_when": {"metric": "request_throughput", "min_relative_improvement": 0.03, "patience": 2},
      "select": {"method": "peak_plus_knee", "keep": 2}
    },
    {
      "name": "capacity_refine",
      "type": "grid",
      "sweep": [
        {"path": "serve_cfg.--max-num-batched-tokens", "values": [8192, 16384, 32768]},
        {"path": "serve_cfg.--max-num-seqs", "values": [64, 128, 256]}
      ],
      "select": {"method": "pareto", "metrics": ["output_token_throughput", "p99_ttft_ms", "p99_tpot_ms"], "keep": 4}
    },
    {
      "name": "scheduler_toggles",
      "type": "paired_toggle",
      "pairs": [
        {
          "enable_path": "serve_cfg.--enable-chunked-prefill",
          "disable_path": "serve_cfg.--no-enable-chunked-prefill"
        },
        {
          "enable_path": "serve_cfg.--enable-prefix-caching",
          "disable_path": "serve_cfg.--no-enable-prefix-caching"
        }
      ],
      "select": {"method": "top_k", "keep": 3}
    }
  ],
  "objective": {
    "metric": "output_token_throughput",
    "direction": "maximize",
    "constraints": {"failed_requests": 0}
  }
}
```

Adapt flag names to the installed vLLM version. Boolean CLI flags use `null` values in VAOForce config objects.

## When To Move To Kernel Work

Move from scheduler tuning to profiling/kernel work only when most of these are true:

- The sweep found a stable capacity/concurrency region.
- Failed requests are zero and OOM is controlled.
- Latency constraints are either satisfied or clearly blocked by per-op cost.
- Increasing concurrency or batch tokens gives little gain.
- GPU counters or traces show high sustained utilization or a specific hot op.
- Results point to attention, norm, sampling, communication, quantization, or KV layout rather than queueing/idle time.

If GPU is idle, request queueing is high, or batch shapes are unstable, continue scheduler/workload tuning first.

## Kernel Handoff

For vLLM hotspots:

1. Use vLLM profiling or TraceLens-style evidence to rank hotspots.
2. Resolve the hotspot to source and runtime shapes before writing a candidate.
3. Create a reproducible operator replay or kernel workspace.
4. Validate correctness before benchmarking.
5. Benchmark before rocprof/ATT.
6. Use rocprof/ATT only when instruction-level or counter evidence can explain a validated benchmark result.

When using rocprofv3 ATT, follow the VAOForce model-analysis flow and the `rocprof-att` instructions if available.

ROCm note: kernel upside may be larger than on CUDA, but the scheduler-first rule still applies. Do not optimize kernels while the GPU is idle because of poor batching or prefill/decode scheduling.

## Result Summary Format

Report results as:

- Best SLA-safe config per workload.
- Pareto candidates, not only one winner.
- Throughput/latency tradeoff: output token throughput, request throughput, P99 TTFT, P99 TPOT/ITL.
- Failure clusters: OOM, timeout, backend fallback, compile/JIT noise, failed requests.
- Next action: continue scheduler sweep, refine around best config, profile hotspot, or start kernel workspace.

Avoid claiming a universal recommendation unless the same config wins across workload classes.
