---
name: vllm-model-analysis
description: Analyze vLLM model and operator performance using VAOForce profiling workflows, torch profiler traces, TraceLens analysis.md, rocprofv3 PMC counters, and ATT/thread trace. Use when the user asks to profile, diagnose, analyze, or optimize vLLM model performance, operator replay fixtures, kernel candidates, HIP/Triton kernels, rocprofv3 counters, PMC, or ATT.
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
4. Call `create_docker_container` according to the current UI confirmation mode.
   In default `restrict` mode, creating a container does not require a
   confirmation card.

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
- `get_torch_profile_bench_serve_example_config`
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

Follow the current UI confirmation mode before starting long-running workflows.
In default `restrict` mode, starting profiling or benchmark workflows does not
require a confirmation card.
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

### Operator Signature Profiling Mode

When the goal is to capture an operator input signature, prefer torch profiler
shape capture before using Python hook-based capture tools.

Use this profiler shape mode:

```json
{
  "torch_profiler_record_shapes": true,
  "torch_profiler_with_stack": false,
  "torch_profiler_with_memory": false,
  "torch_profiler_with_flops": false,
  "detailed_trace_annotation": false
}
```

Rules:

1. Run the target request once with this mode and preserve the generated
   `.pt.trace.json` or `.pt.trace.json.gz`.
2. Locate the semantic operator first, such as `FusedMoE.forward`,
   `moe_forward`, attention, RMSNorm, or sampling.
3. Read the operator input shapes from the trace and use them as the primary
   signature evidence.
4. Treat GPU kernel names as ranking/correlation signals, not as the default
   signature capture target.
5. Use `capture_vllm_op_signature`, replay fixture capture, worker-side hooks,
   Triton launch capture, or source instrumentation only as fallback when the
   torch profiler trace cannot provide enough operator-level input information
   for the next step.

Do not repeat hook-based `capture_vllm_op_signature` after `sample_count=0`
unless the profiler trace has already proved which semantic operator or launch
boundary should be wrapped.

When the requested artifact is a kernel input signature rather than an operator
shape summary, explicitly descend from operator evidence to the kernel launch
boundary:

1. Use torch profiler/log evidence to identify the owning semantic operator and
   the exact GPU kernel name.
2. Use source analysis to map operator -> dispatch helper -> launcher -> actual
   Triton/native kernel invocation.
3. Place capture instrumentation at the lowest Python-visible launcher that still
   receives the real kernel launch arguments. For vLLM MoE this may be
   `invoke_fused_moe_triton_kernel` rather than `fused_moe_kernel` itself or a
   high-level custom-op wrapper.
4. Capture launch arguments, not just tensor shapes: tensor dtype/shape/stride,
   routing/expert metadata, quantization scales, block/meta parameters, grid, and
   derived dimensions used by the kernel.
5. Verify nonzero JSONL samples and correlate them with a successful request and
   kernel evidence before calling the artifact replay-ready.
6. If the Python boundary is not hookable because the launch happens in another
   worker process or through a bound object created before instrumentation,
   switch to delayed-import `sitecustomize.py`, source-level temporary logging, or
   torch/rocprof evidence; do not claim signature capture from kernel-name
   evidence alone.

Reusable FUSEDMOE lesson: op-to-kernel signature descent can work when the capture
point lands on the real launcher. For Qwen3 FP8 TP=2 MoE, the useful boundary was
`invoke_fused_moe_triton_kernel` for the underlying `fused_moe_kernel`, not the
kernel name alone. Preserve this as the pattern: first prove the owning operator,
then land on the launcher that receives real kernel arguments.

When capturing signatures for optimization, do not stop at one shape unless the
user explicitly wants a single-case specialization. Ask or infer the desired
shape coverage and try to capture multiple workload shapes, such as prefill,
decode, different input/output lengths, batch/concurrency levels, and token
counts. The report must map each captured shape to the workload scenario and
state what remains uncovered.

Do not automatically broaden dtype coverage. Whether to capture or optimize
multiple dtypes such as fp16, bf16, or fp8 is a user/product decision because it
changes validation scope, implementation complexity, and optimization targets.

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

TraceLens 2026 `TraceLens_generate_perf_report_pytorch_inference --include_overlap_info` can fail on eager inference traces with `UnboundLocalError: df_ops_bwd_raw` when a category has no backward ops. If that happens, rerun the perf report without `--include_overlap_info`; orchestrator Step 4.5 still computes multi-kernel/NCCL/memcpy data from the base perf report and raw trace.

For graph replay + capture workflows, provide the capture folder as well.
In that mode, `trace_path` must point to the graph replay trace and
`capture_folder` must point to an existing graph capture directory.
The TraceLens inference CLI writes `execution_details.json` into the capture
folder while classifying graph captures. If the original capture folder is
read-only/root-owned, copy its contents into a writable directory under the
analysis output directory and pass that copied folder as `--capture_folder`;
state this explicitly so Docker/bind-mount semantics are clear.
If the trace contains `hipGraphLaunch`/`cudaGraphLaunch` and no capture folder is
known, ask the user for the graph capture folder before analysis. Only continue
without it if the user explicitly accepts an incomplete eager-style analysis.

For custom/non-bundled platforms such as R9700, TraceLens agentic preparation may
only accept platforms discoverable through `TL_EXTENSION` even when the perf
report CLI accepts an explicit `--gpu_arch_json_path`. If needed, create a small
local extension package under the output directory with
`Agent/Analysis/utils/arch/<platform>.json`, set `PYTHONPATH=<output_dir>` and
`TL_EXTENSION=<package_name>`, then run `orchestrator_prepare.py --platform
<platform>`. If VAOForce hardware benchmark output uses a standalone schema
(`peak_tflops`, `hbm_bandwidth_gbps`) and TraceLens expects `name`,
`mem_bw_gbps`, `memory_gb`, and `max_achievable_tflops`, derive a
TraceLens-compatible JSON beside the output and clearly note the conversion.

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

## 9. Operator Replay and Kernel Candidate Profiling

When the task moves from whole-model vLLM profiling to operator replay or kernel
candidate optimization, do not stop at end-to-end latency, torch profiler
`key_averages()`, or Chrome trace kernel duration. Those are ranking signals, not
optimization evidence.

Default decision rule: optimize the semantic operator first, then drill down to
an individual kernel only when evidence says the kernel dominates that operator.

Before creating a kernel workspace, answer these questions from profiler or
TraceLens evidence:

1. Which semantic operator owns the time? Examples: `FusedMoE.forward`, attention,
   RMSNorm, sampling, or communication/combine.
2. Is the time concentrated in one GPU kernel, or spread across routing,
   quantization, layout conversion, expert assignment, communication, buffer
   allocation, and multiple launches?
3. Are the operator input shapes stable enough to build a useful replay or shape
   matrix?
4. Would a faster kernel plausibly improve end-to-end latency, or would the gain
   be hidden by surrounding operator work?

Only move from operator-level optimization into kernel-level optimization when:

- the target kernel accounts for most of the semantic operator time;
- profiler/TraceLens/rocprof evidence identifies the backend and launch shape;
- operator-level issues such as routing, layout, dispatch policy, and
  communication do not dominate;
- there is a reliable replay input strategy.

For MoE, start from `FusedMoE.forward` or `moe_forward` as the semantic operator.
Use `fused_moe_kernel` as a kernel candidate only after proving it dominates the
MoE operator. If the MoE time is spread across top-k/routing, FP8 quantization,
expert assignment, Triton launch, combine, or TP/EP communication, optimize the
operator workflow or communication path before writing a custom kernel.

Hard rule: before proposing the next HIP/Triton kernel optimization, collect or
request rocprofv3 PMC counters for the replay fixture. Use ATT/thread trace when
the counters show issue wait, LDS stalls, memory stalls, occupancy anomalies, or
when source-level instruction behavior is needed.

Hard rule: before starting operator tuning, explicitly choose the input strategy:

- `application-captured`: capture real tensors/shapes from the target application
  or vLLM runtime. Optimize for the observed production/user workload, preserve
  the captured distributions, and validate against those real cases first.
- `synthetic-generalization`: generate inputs and shape matrices intentionally so
  the operator works across a broader set of deployments. Optimize for coverage
  and robustness, not only the current user's trace.

Do not begin kernel edits until the user or project goal has confirmed which mode
is intended. If the mode is unclear, ask before profiling or changing code.

Hard rule for HIP candidates: prefer ISA-informed optimization. When optimizing
a HIP/C++ candidate, do not stop at source-level changes such as block size,
vector width, or loop unrolling. Use `rocProf` evidence to identify the likely
instruction-level bottleneck, then query `isaEncyclopedia` before choosing the
next edit. Useful lookups include instructions or tokens observed in ATT/PC
sampling output, such as `global_load*`, `global_store*`, `buffer_load*`,
`buffer_store*`, `ds_read*`, `ds_write*`, `v_fma*`, `v_pk*`, `s_waitcnt`,
`v_cmp*`, `v_cndmask*`, and `s_barrier`. Cite the relevant ISA snippet or
category in the candidate hypothesis when it affects the implementation.

Operator-level flow:

1. Confirm the input strategy: `application-captured` or
   `synthetic-generalization`. Record why that mode was chosen.
2. Identify the exact replay fixture, target callable, and candidate entry point.
   Keep baseline and candidate runs separate.
3. For `application-captured`, preserve the real captured tensor values, shapes,
   strides, dtypes, masks, and metadata when possible. Keep a small representative
   replay set from the real workload and do not replace it with synthetic cases
   unless the user explicitly wants broader generalization.
4. For `synthetic-generalization`, do not optimize only for one fixed shape.
   Expand replay/input sampling before judging a candidate general-purpose:
   maintain a shape matrix of around 100 cases when feasible, covering common
   vLLM decode/prefill token counts, small/medium/large hidden or intermediate
   sizes, aligned and non-aligned tail shapes, and dtype variants relevant to the
   op and hardware. Include fp32, fp16, bf16, and fp8 when the op/reference/kernel
   actually supports fp8; keep unsupported fp8 cases disabled or marked as
   metadata rather than pretending they were validated. Partition cases into
   smoke, correctness, benchmark, and stress subsets so every candidate is
   validated broadly while profiling stays focused on representative hot cases.
5. Warm up first so extension build, Triton compile, imports, and first-use
   allocations are outside the profiled window.
6. Use rocprofv3 `--kernel-trace` to confirm the real kernel names and dispatch
   counts. Filter subsequent runs with `--kernel-include-regex` and, when
   needed, `--kernel-iteration-range`.
7. Sanity-check PMC availability before interpreting bottlenecks. Run at least
   one known GPU-heavy control workload, such as a large torch GEMM, with the
   same container, GPU visibility, and rocprofv3 command style. If a counter is
   zero for both the replay kernel and the control workload while
   `SQ_WAVES`, `SQ_BUSY_CYCLES`, `GRBM_COUNT`, or `GRBM_GUI_ACTIVE` are nonzero,
   treat that counter as unavailable or unsupported in the current
   rocprofv3/GPU stack. Do not interpret that zero as "no VALU work" or "no
   memory traffic."
8. Collect PMC counters in small compatible groups, not one oversized `--pmc`
   list. Prefer single-counter probes first on new GPUs or ROCm versions. At
   minimum attempt:
   - compute/occupancy: `VALUBusy`, `VALUInsts`, `Wavefronts`, `SQ_WAVES`,
     `SQ_WAVE_CYCLES`, `SQ_BUSY_CYCLES`, `GRBM_GUI_ACTIVE`
   - memory/cache: `MemUnitBusy`, `TA_BUSY_max`, `TA_BUFFER_LOAD_WAVEFRONTS`,
     `TA_BUFFER_STORE_WAVEFRONTS`, `TCP_REQ`, `TCP_REQ_MISS`
   - wait/LDS/write stalls: `SQ_WAIT_ANY`, `SQ_WAIT_INST_ANY`,
     `LDSBankConflict`, `SQC_LDS_BANK_CONFLICT`, `SQC_LDS_IDX_ACTIVE`,
     `WriteUnitStalled`, `SQ_INST_CYCLES_VMEM`
9. On gfx1201/RDNA4-class systems, derived counters and some instruction or
   memory raw counters may appear in `rocprofv3 -L` but still report structural
   zeros. Validate with the control workload above. If only occupancy/activity
   counters such as `SQ_WAVES`, `SQ_BUSY_CYCLES`, `GRBM_COUNT`, and
   `GRBM_GUI_ACTIVE` are usable, record that limitation and move to ATT or PC
   sampling for instruction-level evidence.
10. Compare baseline and candidate using the same fixture, GPU, env vars,
   warmup/repeat policy, and kernel filters. Do not compare a whole-model trace
   against a replay candidate.
11. If PMC suggests stalls or ambiguous bottlenecks, or if key PMC counters are
   unavailable/structurally zero on the current stack, capture ATT for one or a few
   selected dispatches. Use one kernel regex, one iteration range, and record the
   shader engine mask and target CU. If ATT stats are empty, retry another target
   CU or widen the shader engine mask.
   Suggestion: ATT is most useful after kernel trace and PMC have narrowed the
   problem but not explained it. Prefer ATT when `SQ_WAIT_*`,
   `SQ_WAIT_INST_ANY`, LDS bank conflict, write stall, or VMEM wait counters are
   high; when important PMC counters are structurally zero or unavailable; when
   HIP source edits do not change performance as expected; when vector loads,
   packed math, `s_waitcnt`, barriers, or LDS/global memory ordering are
   suspected; or when you need strong evidence before promoting a candidate.
   Avoid ATT for whole-model traces, unstable replay fixtures, failing
   correctness, unknown dispatch ranges, or cases where PMC/TraceLens already
   gives a sufficient bottleneck classification.
12. Use `isaEncyclopedia` before the next HIP edit when ATT/PC sampling exposes
   instruction names or when PMC points to memory, wait, LDS, or VALU pressure:
   - Call `build_isa_database` only if the ISA DB is missing or stale.
   - Call `lookup_amd_isa_instruction` for specific instructions seen in
     ATT/PC output.
   - Call `search_amd_isa` for broader topics such as wait counters, global
     memory operations, LDS, vector packed math, or barriers.
   - Prefer RDNA4 (`arch: rdna4`) on gfx1201-class systems; otherwise use
     `arch: auto`.
13. Base kernel changes on the measured bottleneck and ISA evidence:
   - high `VALUBusy` with low wait: reduce math, use MFMA/vectorization, or
     remove redundant work
   - high `MemUnitBusy`/TCP miss/write stall: improve coalescing, reuse, layout,
     vector loads/stores, or reduce traffic
   - high LDS bank conflict or LDS wait: change LDS layout, padding, or reduction
     strategy
   - high `SQ_WAIT_*` or low occupancy: inspect synchronization, barriers,
     register pressure, wave/block shape, and launch geometry
14. If one kernel cannot cover all important input regions well, split the
    operator into multiple specialized kernels and add a small dispatch branch in
    the operator wrapper. Common split dimensions include:
    - batch/token count: small batch or decode shapes may prefer low-overhead,
      occupancy-friendly kernels, while large batch/prefill shapes may prefer
      higher parallelism or different tiling.
    - hidden/intermediate size: small hidden sizes may benefit from simpler
      reductions and fewer resources; large hidden sizes may need vectorized
      loads, multi-block reductions, or different block sizes.
    - dtype/layout: fp32, fp16, bf16, fp8, quantized layouts, contiguous tensors,
      and strided tensors may require separate kernels or code paths.
    - alignment/tail cases: aligned vectorized paths and generic tail-safe paths
      can be separate when one implementation would penalize the common case.
    Choose dispatch thresholds from measured correctness/benchmark/PMC evidence,
    not guesses. Validate each branch independently, then validate the wrapper
    dispatch around boundary cases such as `hidden == threshold`,
    `hidden == threshold +/- 1`, dtype transitions, empty/small batches, and
    non-contiguous inputs. Keep a correct generic fallback unless the supported
    input contract explicitly excludes those cases.
15. When recording a HIP candidate with `record_kernel_candidate`, include:
    - the measured bottleneck
    - the ISA lookup/search terms used
    - the ISA-backed hypothesis, for example "reduce scalar wait before vector
      global loads" or "replace scalarized loads with coalesced vector loads"
    - why the code edit should affect the observed counters/ATT instructions
    - if multi-kernel dispatch is used, the branch predicates, thresholds,
      covered dtypes/shapes, fallback behavior, and evidence supporting each
      specialized path

Operator profiling artifacts should include:

- rocprofv3 command lines and container/workdir mapping
- raw CSV/JSON counter outputs
- kernel filters and selected dispatch ranges
- a short bottleneck classification with evidence from counters
- ATT output paths (`stats_*.csv`, `ui_output_agent_*_dispatch_*`, `*.att`) when
  captured
- ISA lookup/search outputs when they informed the candidate
- the next kernel edit justified by the counter/ATT/ISA evidence

If rocprofv3 is only available inside the target ROCm container, run profiling
inside that container and write outputs under the mounted replay workspace so the
host can read them. Do not install ROCm profiling tools into the host Python
environment just to profile a container workload.

## 10. Report Format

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
- Follow the UI confirmation mode beside the Send button. In `safe`, ask before
  every tool. In `auto`, do not ask. In `restrict`, ask only before deleting,
  removing, stopping, killing, terminating, resetting, uninstalling, or force
  removing resources. Creating containers and starting profiling/benchmark
  workflows do not require confirmation in `restrict`.
- Do not block the chat waiting for long-running serve, benchmark, or TraceLens
  analysis.
- Do not change `torch_profiler_dir` unless the user understands the trace
  collection consequences.
- Do not silently rely on a generic hardware platform. Prefer `gpu_arch_json_path`
  or generate one with `run_tracelens_hardware_benchmark`.
- Do not optimize operator replay candidates from latency alone. Collect
  rocprofv3 PMC counters first, and use ATT when counters are insufficient to
  explain the bottleneck.
- Prefer status polling and log inspection over synchronous waiting.
- If a workflow fails, read the status file and relevant logs before proposing a fix.
