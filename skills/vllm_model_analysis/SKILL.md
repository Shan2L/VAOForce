---
name: vllm-model-analysis
description: Analyze a running vLLM model using VAOForce profiling workflows, torch profiler traces, and TraceLens analysis.md. Use when the user asks to profile, diagnose, analyze, or optimize vLLM model performance.
---

# vLLM Model Analysis

## Purpose

Use this skill to analyze a model served by vLLM and turn runtime evidence into
optimization guidance. The expected flow is:

1. Create or confirm the Docker container that will host the model.
2. Confirm the target model, serving port, and benchmark settings.
3. Use VAOForce profiling tools to collect benchmark logs and torch profiler traces.
4. Ensure a TraceLens hardware baseline arch JSON is available.
5. Use TraceLens to produce `analysis.md` from the collected trace.
6. Summarize bottlenecks and propose next optimization steps.

## Workflow

### 1. Ask the Container Path First

When the user says they want to profile, analyze, benchmark, or optimize a vLLM
model, do not assume whether a container already exists.

First ask the user to choose one of these paths:

```text
Do you want to run this in an existing container, or should I create a new VAOForce
container first?
```

If the user chooses **existing container**, collect:

- `container_name`
- whether vLLM is already running in that container
- if already running: `serve_port`
- if not running: `model_name`, `model_path`, `serve_port`, and serve config
- `log_dir`, preferably `/app/VAOForce/workdir`

If the user chooses **new container**, follow the container creation flow below.

Ask only for missing information. Do not ask the user to repeat information they
already provided.

### 2. Create or Confirm the Container

If the user chooses to create a new container, create one first.

Use `dockerOp` tools:

- `get_default_container_params`
- `create_docker_container`

Flow:

1. Call `get_default_container_params` to retrieve the default ROCm/vLLM
   container settings.
2. Show the full container configuration to the user, including image, devices,
   mounts, env vars, command, and entrypoint.
3. Ask for or confirm the final `container_name`.
4. Present a confirmation card before creating the container.
5. Only after user confirmation, call `create_docker_container`.

Important mount expectation:

```text
${VAOFORCE_HOME:-$HOME/.vaoforce}/workdirs/VAOFORCE_<timestamp> -> /app/VAOForce/workdir
```

Keep this mount unless the user explicitly says container outputs do not need to
persist. Profiling traces, benchmark logs, and TraceLens inputs should be placed
under `/app/VAOForce/workdir` when possible so they are visible on the host.

If the user chooses an existing container, verify that this is the intended
container before starting profiling. Do not create another container unless the
user asks for it.

### 3. Establish Model and Benchmark Context

Collect or confirm:

- `container_name`
- `model_name`
- `model_path`
- `serve_port`
- `log_dir`
- `serve_cfg`
- `bench_cfg`
- profiler settings, especially `torch_profiler_dir`

If the user has not provided exact config objects, call the available example
config tools first:

- `get_bench_serve_example_config`
- `get_torch_profiler_example_config`

Tell the user that numeric config values should be JSON numbers, not strings.
For example:

```json
{
  "--max-model-len": 32768,
  "--gpu-memory-utilization": 0.9,
  "-tp": 2
}
```

## 4. Preserve Trace Output Paths

Do not casually change `torch_profiler_dir`.

The trace collection path must be visible after the run. In VAOForce, prefer paths
under the mounted workdir:

```text
/app/VAOForce/workdir
```

Changing `torch_profiler_dir` without updating mount and collection paths can
make profiler traces unavailable after benchmark completion.

## 5. Run Profiling

Use the torch profiling plugin for profiling workflows:

- `vllm_torch_profiling`
- `poll_torch_profiling_job`

For non-profiling serve+benchmark workflows, use:

- `bench_serve_vllm`
- `poll_vllm_job`

Always follow the confirmation protocol before starting long-running workflows.
After submission, return immediately with:

- `workflow_id`
- `workflow_pid`
- `status_file`
- `serve_log_file`
- `bench_log_file`

Use polling instead of waiting synchronously.
When `poll_vllm_job` or `poll_torch_profiling_job` reports completion and
returns a `next_action` asking whether to stop vLLM serve, show the user a VAOForce
confirmation card with the provided tool name and parameters. Do not stop the
vLLM serve process automatically; only call the stop tool after the user
confirms.

## 6. Convert Benchmark Metrics

When the benchmark log is ready, use:

- `convert_bench_log_to_markdown_table`

Use the Markdown table to summarize:

- request throughput
- output token throughput
- total token throughput
- TTFT
- TPOT
- ITL
- failed requests

## 7. Prepare TraceLens Hardware Baseline

TraceLens roofline analysis needs a hardware baseline arch JSON with achievable
TFLOPS and HBM bandwidth for the current platform.

Hard rule: do not run TraceLens analysis until a measured hardware baseline
arch JSON is available and passed as `gpu_arch_json_path`.

Before running TraceLens analysis:

1. Ask whether the user already has a hardware baseline arch JSON.
2. If yes, collect `gpu_arch_json_path` and pass it to `run_tracelens_analysis`.
3. If no, ask whether to run the hardware microbenchmark.
4. If confirmed, call:
   - `check_tracelens_container_deps` when using container mode
   - `install_tracelens_container_deps` only if dependencies are missing and
     the user confirms installing them into the container
   - `poll_tracelens_container_deps_install`
   - `run_tracelens_hardware_benchmark`
   - `poll_tracelens_hardware_benchmark`
5. When the benchmark completes, show the generated arch JSON to the user for
   visibility. Include the output path and key values such as memory bandwidth,
   memory size, and max achievable TFLOPS by dtype.
6. Use the generated `output_path` as `gpu_arch_json_path`.

Do not silently hardcode `MI300X` as the hardware baseline. If the user says the
platform is MI300X but no arch JSON is available, ask whether to use an existing
TraceLens baseline or generate one with the microbenchmark.
If `run_tracelens_analysis` returns `requires_hardware_baseline: true`, stop the
analysis flow and follow its `next_action` before retrying analysis.

Run TraceLens hardware microbenchmarks inside the target Docker container when
profiling/serving also runs in a container. Pass `container_name` and use an
`output_path` under the persistent mounted workdir, such as
`/app/VAOForce/workdir/tracelens_arch/<platform>.json`. The container must already
have TraceLens, PyTorch, Triton, and ROCm GPU access. Do not try to satisfy GPU
benchmark dependencies by installing torch/triton into the Hermes host venv.
If TraceLens is missing from the container, ask the user to confirm installing
TraceLens into that container. Do not install PyTorch/Triton automatically unless
the user explicitly confirms that the container's existing runtime does not
already provide compatible versions.

## 8. Generate TraceLens analysis.md

When a PyTorch profiler trace is available, use the TraceLens plugin:

- `get_tracelens_analysis_example_config`
- `recommend_tracelens_analysis_config`
- `run_tracelens_perf_report`
- `run_tracelens_multi_rank_collective_report`
- `run_tracelens_compare_reports`
- `poll_tracelens_cli_job`
- `run_tracelens_trace_merge`
- `poll_tracelens_trace_merge`
- `run_tracelens_hardware_benchmark`
- `poll_tracelens_hardware_benchmark`
- `run_tracelens_analysis`
- `poll_tracelens_analysis`
- `read_tracelens_analysis_md`

Before asking the user to choose TraceLens parameters, call
`recommend_tracelens_analysis_config` with the profiling payload and any known
trace path. Use its `recommended_config`, `confidence`, `evidence`, and
`missing_required_fields` to guide the conversation.

If the recommendation has medium or high confidence and no required fields are
missing, show the recommended config and ask the user to confirm or edit it.
If confidence is low, or if `trace_path`, `platform`, or a required
`capture_folder` is missing, ask a targeted follow-up question instead of
guessing.

For tensor parallel runs such as `-tp: 2`, profiling may produce one trace per
rank/GPU. If multiple trace files are available, pass them as `trace_paths`
instead of choosing only one `trace_path`. VAOForce will run one TraceLens analysis
per rank and return `analysis_mds`; read all reports and compare rank-local
compute, memory, and communication/collective bottlenecks before summarizing.
Do not confuse this with TraceLens graph replay + capture merging: that merge
combines call-stack/shape information from a graph capture folder into a graph
replay trace for one rank. Multi-rank tensor-parallel traces should additionally
be inspected with TraceLens multi-rank/NCCL collective reporting when collective
communication is relevant.

If the user explicitly asks to merge profiling traces, call
`run_tracelens_trace_merge` after confirmation:

- Use `merge_mode: multi-rank trace fusion` for TP/distributed rank traces.
- Use `merge_mode: graph replay + capture` for one graph replay trace plus a
  graph capture folder.

After submission, use `poll_tracelens_trace_merge` and show the merged trace
path from the completed status. Do not imply that a multi-rank fused trace
replaces per-rank TraceLens analysis; it is mainly useful for inspection and
cross-rank timeline context.

For vLLM eager inference, use:

```text
analysis_mode: inference
execution_mode: eager
```

For graph replay + capture workflows, provide the capture folder as well.
In that mode, `trace_path` must point to the graph replay trace and
`capture_folder` must point to an existing graph capture directory.
If the trace contains `hipGraphLaunch`/`cudaGraphLaunch` and no capture folder is
known, ask the user for the graph capture folder before analysis. Only continue
without it if the user explicitly accepts an incomplete eager-style analysis.

The user-facing artifact is:

```text
analysis.md
```

Do not treat intermediate TraceLens files as the final answer unless the user
asks for them.

For Navi/Radeon-friendly TraceLens post-processing that does not depend on
`rocprof-compute`, prefer:

- `run_tracelens_perf_report` for Trace2Tree, TreePerf, NN Module View, and
  roofline-style operator tables from PyTorch traces.
- `run_tracelens_multi_rank_collective_report` for NCCL/RCCL latency, bandwidth,
  skew, and multi-rank collective summaries.
- `run_tracelens_compare_reports` for Trace Diff-style comparison between
  existing TraceLens reports.
- `run_tracelens_trace_merge` for Trace Fusion / Perfetto visualization.

Event Replay is not exposed as a first-class tool until the selected operation
and replay metadata are stable enough to generate a safe isolated repro.

## 9. Report Format

When reporting results to the user, use this structure:

```markdown
## Summary
<short conclusion about the model run>

## Benchmark Metrics
<markdown table from convert_bench_log_to_markdown_table>

## TraceLens Findings
<top findings from analysis.md>

## Recommended Next Actions
1. <highest-impact action>
2. <next action>
3. <validation or rerun plan>
```

## Important Guardrails

- Always ask whether to use an existing container or create a new one before
  assuming a path.
- Do not skip container verification when the user chooses an existing container.
- Do not create a new container if the user chose an existing container.
- Do not start profiling or benchmarking without explicit user confirmation.
- Do not block the chat waiting for long-running serve, benchmark, or TraceLens
  analysis.
- Do not change `torch_profiler_dir` unless the user understands the trace
  collection consequences.
- Do not silently rely on a generic hardware platform. Prefer `gpu_arch_json_path`
  or generate one with `run_tracelens_hardware_benchmark`.
- Prefer status polling and log inspection over synchronous waiting.
- If a workflow fails, read the status file and relevant logs before proposing a fix.
