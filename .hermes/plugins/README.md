# VAOForce Plugin Sources

This directory stores VAOForce-managed Hermes plugin source code:

```text
plugins/
  my-plugin/
    plugin.yaml
    __init__.py
```

Hermes does not scan this directory directly by default. To use one of these
plugins, either copy/install it under `~/.hermes/plugins/`, or move it under
`VAOForce/.hermes/plugins/` and start Hermes from `VAOForce` with:

```bash
HERMES_ENABLE_PROJECT_PLUGINS=true hermes api
```

After installing a plugin into a Hermes-discovered directory, enable it in
`~/.hermes/config.yaml`:

```yaml
plugins:
  enabled:
    - my-plugin
```

For nested plugin types, use the path-derived key shown by `hermes plugins list`,
such as `image_gen/name`, `platforms/name`, or `model-providers/name`.

## dockerOp Usage Flow

When using the `dockerOp` plugin, the agent must not immediately create a
container from hidden assumptions.

Use this flow:

1. Call `get_default_container_params` to get the example/default container
   configuration.
2. Show the full configuration to the user, including:
   - `image_name`
   - `image_tag`
   - `devices`
   - `mounts`
   - `env_vars`
   - `cmd`
   - `entrypoint`
3. When showing `mounts`, point out the recommended workdir mount:

   ```text
   <active ProjectMgr workspace, or ${VAOFORCE_HOME:-$HOME/.vaoforce}> -> /app/VAOForce/workdir
   ```

   Explain that this mount lets commands executed inside the container write
   business output files to `/app/VAOForce/workdir`, while the files persist on
   the host under the current ProjectMgr workspace when a project is active. If
   no project is active, the mount falls back to the default VAOForce workspace.
   Keep this mount unless the user explicitly says they do not need persistent
   container outputs.
4. Ask the user what they want to change, and ask for the final
   `container_name`.
5. Summarize the complete final parameters back to the user.
6. Call `create_docker_container` according to the current UI confirmation mode.
   In the default `restrict` mode, creation does not require a confirmation card.

The final tool call must include:

```json
{
  "confirmed": true,
  "confirmation_summary": "Full parameter summary confirmed by the user."
}
```

If the user does not explicitly confirm the full configuration, do not create
the container.

## ProjectMgr Usage Flow

`ProjectMgr` owns project lifecycle, project card state, final reports, tool
event audit, and reusable experience. There should be at most one active
project.

Rules:

1. Use the frontend-injected project summary first.
2. Do not call `get_project_progress_card` before every tool. Call it only when
   the user asks about progress/history, before changing project state, or when
   artifact details are missing from the summary.
3. Record `record_project_step` only for phase-level starts, completions,
   blockers, failures, and decisions. Low-level tool calls are automatically
   audited as `tool_events` by the UI.
4. When closing a project, send the returned `markdown_report` to the user.
5. `close_project` consolidates reusable project lessons into ProjectMgr
   experience. Recalled/used experiences should be rated by the user when the UI
   requests feedback.
6. Treat experience feedback as trigger-quality learning. Helpful feedback means
   the current scene is an accurate trigger. Not helpful feedback should preserve
   the original experience, record how the current scene differs from the source
   scene, and downrank recall in similar current scenes.

## modelSim Usage Flow

`modelSim` owns cross-model performance similarity for vLLM serving
optimization. It is not semantic similarity: it uses static architecture,
torch profiling trace comparison, and runtime performance curves to decide
whether a prior optimization case is safe to reuse.

For full end-to-end model comparison, read
`VAOForce/.hermes/plugins/modelSim/WORKFLOW.md` before collecting evidence or
reporting reuse decisions.

Comparison levels:

- `simple`: static architecture/config features only. Use as a zero-runtime
  candidate screen. Simple comparison results are not stored.
- `medium`: static features plus torch profiling trace comparison. A torch trace
  usually needs one profiling run per model/workload; store only the extracted
  fingerprint and trace path, not the raw trace JSON.
- `precise`: static features plus torch trace plus runtime performance-curve
  evidence. Runtime curve evidence requires a small sweep or ramp and should be
  stored so future comparisons do not need to sweep again.

For `medium` and `precise`, call `compare_model_sim` or `rank_reusable_cases`
first with HuggingFace model ids such as `Qwen/Qwen3-32B`. If required dynamic
evidence is missing, the tool returns `missing_evidence` and a
`collection_plan`. Run the requested profiling or sweep, then persist extracted
features with `extract_torch_trace_features` or `extract_perf_curve_features`.

Current tools:

- `get_model_sim_example_config`: returns example feature extraction,
  case recording, and reuse-ranking payloads.
- `extract_model_static_features`: reads HuggingFace config metadata and stores
  static performance features in SQLite. For nested configs such as Qwen
  wrapper/multimodal configs, it expands performance fields from language-model
  subconfigs such as `text_config`, `llm_config`, or `model_config`.
- `extract_graph_features`: extracts graph-level operator mix, arithmetic
  intensity, communication pattern, and control-flow complexity from operator
  specs or config-derived estimates.
- `extract_torch_trace_features`: reads `.pt.trace.json` or `.pt.trace.json.gz`
  torch profiler traces and stores operator-mix/runtime fingerprints.
- `extract_perf_curve_features`: reads sweep/benchmark rows and stores best
  point plus knee-point curve fingerprints.
- `compare_model_sim`: compares two feature objects or stored model ids using
  weighted static/trace/runtime evidence according to comparison level.
- `record_optimization_case`: records a before/action/after tuning case with
  model features, workload, hardware, params, metrics, artifacts, and linked
  ProjectMgr experience ids.
- `rank_reusable_cases`: ranks stored cases for a current model/workload and
  recommends seed params plus a validation plan.
- `get_optimization_case`: reads a stored case for inspection.

Use this flow:

1. Before reusing prior tuning, call `extract_model_static_features` for the
   current model if feature metadata is available.
2. When graph/operator information exists, optionally call
   `extract_graph_features` for explanation. Graph evidence is auxiliary unless
   a user explicitly supplies graph weights.
3. When comparable torch profiler traces exist, call
   `extract_torch_trace_features` for the current model/workload. This is the
   runtime mechanism check: operator mix, top hotspots, shape hints, and dtype
   hints.
4. When a small sweep exists, call `extract_perf_curve_features` for the tuned
   parameter and objective metric. This is the direct parameter-reuse check:
   best point, knee point, and curve shape.
5. Call `rank_reusable_cases` with the current features or model id and target
   workload. Use one of:

   ```json
   {"comparison_level": "simple"}
   {"comparison_level": "medium"}
   {"comparison_level": "precise"}
   ```

   Missing evidence is skipped and remaining evidence is reweighted.
6. For high scores, seed vLLM sweep ranges from `recommended_seed_params` and
   still validate with a local sweep. For medium scores, reuse the method and
   range ideas but rescan scheduler capacity/concurrency settings.
7. After a meaningful vLLM tuning cycle, call `record_optimization_case` with:
   - `before`: hardware, framework, workload, baseline serve params, metrics,
     and known bottlenecks.
   - `action`: sweep space, changed params, effective/ineffective changes,
     failed candidates, and rationale.
   - `after`: final params, final metrics, improvement, validation scope, and
     residual risks.
8. Link `experience_ids` when a ProjectMgr experience contributed to the case.
   ProjectMgr remains the narrative experience store; `modelSim` is the
   structured performance case index used to improve recall precision.

## vllmBench Usage Flow

The `vllmBench` plugin owns the local vLLM serve + benchmark workflow for an
existing Docker container.

Current tools:

- `get_vllm_bench_example_config`: returns the expected `model_cfg`,
  `serve_cfg`, `profiler_cfg`, and `bench_cfg` JSON shapes.
- `bench_serve_vllm`: starts a separate Python workflow process. That process
  starts vLLM serve, waits for readiness, starts benchmark, and writes progress
  to a `status_file`.
- `get_vllm_benchmark_example_config`: returns example configs for direct
  `vllm bench throughput` and `vllm bench latency`.
- `bench_vllm_throughput`: runs `vllm bench throughput` in an existing container.
- `bench_vllm_latency`: runs `vllm bench latency` in an existing container.
- `poll_vllm_job`: polls either a workflow `status_file` or a container PID/log.
- `convert_bench_log_to_markdown_table`: parses a benchmark log and returns a
  Markdown metrics table.

Treat `bench_serve_vllm` as a background workflow submission tool.

Use this flow:

1. Call `get_vllm_bench_example_config` if the user has not provided exact
   `serve_cfg` and `bench_cfg` objects.
2. Show the full parameters to the user, including `container_name`,
   `model_name`, `model_path`, `log_dir`, `serve_cfg`, and `bench_cfg`.
3. Ask the user what they want to change.
4. Summarize the complete final parameters back to the user.
5. Call `bench_serve_vllm` only after the user explicitly confirms.
6. After the tool returns success, do not wait in the same response for vLLM to
   finish loading or for the benchmark to complete. Immediately tell the user
   the `workflow_id`, `workflow_pid`, `status_file`, and log paths.
7. Use `poll_vllm_job` with the returned `status_file` to report progress.
8. Once benchmark completes, use `convert_bench_log_to_markdown_table` to show
   the benchmark metrics.

For `serve_cfg` and `bench_cfg`, keys must be CLI flags such as `--host`,
`--trust-remote-code`, or `-tp`. Boolean flags use `null`. Numeric values should
be JSON numbers, not strings.

The final tool call must include:

```json
{
  "confirmed": true,
  "confirmation_summary": "Full parameter summary confirmed by the user."
}
```

## vllmSweep Usage Flow

The `vllmSweep` plugin owns parameterized vLLM tuning sweeps for an existing
Docker container. It is an orchestrator above `vllmBench`: every actual `vllm`
command runs inside the target container, while Hermes only expands specs,
starts Docker exec jobs, polls PIDs, records status, and summarizes results.

Current tools:

- `get_vllm_sweep_example_config`: returns example `grid` and `cascade` specs.
- `plan_vllm_sweep`: dry-runs a sweep spec, expands cases, validates CLI flag
  objects, and returns preview diffs.
- `start_vllm_sweep`: starts a background sweep workflow after confirmation.
- `poll_vllm_sweep`: polls the sweep `status_file` and active container process.
- `summarize_vllm_sweep`: ranks results, emits Pareto candidates, failure
  groups, and next-round tuning suggestions.
- `stop_vllm_sweep`: requests stop and terminates active serve/bench process
  trees inside the container.

Use this flow:

1. Call `get_vllm_sweep_example_config` if the user has not provided an exact
   spec.
2. Build a spec with:
   - `fixed`: base parameters shared by all cases, including `container_name`,
     `model` or `model_name` + `model_path`, `serve_cfg`, `bench_cfg`, and
     optional `env`.
   - `workloads`: named benchmark overrides such as input/output lengths.
   - `sweep` for simple grid mode, or `stages` for `mode=cascade` style
     cascade tuning. The implemented cascade mode supports `grid`, `ramp`, and
     `paired_toggle` stages.
3. Call `plan_vllm_sweep` and show the expanded `case_count`, preview diffs,
   warnings, target container, and artifact paths to the user.
4. Call `start_vllm_sweep` according to the current UI confirmation mode. In the
   default `restrict` mode, starting a sweep does not require a confirmation card.
5. After start, immediately report `sweep_id`, `workflow_pid`, `status_file`,
   `host_result_dir`, and `container_result_dir`.
6. Use `poll_vllm_sweep` to report progress. Do not manually run host-side vLLM
   commands.
7. Use `summarize_vllm_sweep` when cases complete or when the user asks for the
   current best result.

For `fixed`, `workloads`, `sweep`, and cascade `stages`, paths are dotted paths
into the final case config, such as `serve_cfg.--gpu-memory-utilization`,
`bench_cfg.--max-concurrency`, or `env.VLLM_USE_TRITON_FLASH_ATTN`. The final
case config is built as:

```text
case = deep_merge(fixed, workload.overrides, sweep_or_stage_overrides)
```

All vLLM execution must stay inside `fixed.container_name`. The default
container artifact root is:

```text
/app/VAOForce/workdir/vllm_sweeps/<sweep_id>
```

This path is expected to be backed by the VAOForce workdir mount. If the user
customizes `container_log_root`, make sure they understand whether that path is
persisted on the host.

For cascade concurrency ramps, prefer:

```json
{
  "type": "ramp",
  "path": "bench_cfg.--max-concurrency",
  "values": [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128],
  "required_values": [1, 2, 4, 8, 16, 32, 64],
  "derived": [
    {"path": "bench_cfg.--num-prompts", "expr": "max(value * 2, 16)"}
  ],
  "stop_when": {
    "metric": "request_throughput",
    "min_relative_improvement": 0.03,
    "patience": 2
  },
  "select": {"method": "peak_plus_knee", "keep": 2}
}
```

The final `start_vllm_sweep` and `stop_vllm_sweep` calls must include:

```json
{
  "confirmed": true,
  "confirmation_summary": "Full parameter summary confirmed by the user."
}
```

## commLab Usage Flow

The `commLab` plugin owns multi-rank communication analysis and replay work for
ROCm/vLLM. It complements, but does not replace, `traceLens`, `rocProf`,
`systemSpy`, or `kernelLab`.

Current tools:

- `get_commlab_example_config`: returns example collective report, benchmark,
  hardware baseline, and replay workspace configs.
- `summarize_collective_report`: reads TraceLens or benchmark artifacts and
  ranks top collectives, bandwidth, and rank skew.
- `bench_collective`: runs a confirmed `torch.distributed`/RCCL benchmark for
  all-reduce, all-gather, reduce-scatter, all-to-all, or broadcast.
- `record_comm_hardware_baseline`: writes a communication hardware baseline JSON
  with topology, Torch/ROCm environment, and optional collective benchmark data.
- `create_collective_replay_workspace`: creates a multi-rank replay scaffold
  with `comm_spec.json`, `launch.py`, validation, benchmark, and candidate files.

Use this flow:

1. Start from a TraceLens multi-rank report or a known serving communication
   suspicion.
2. Call `summarize_collective_report` to identify top collective bottlenecks and
   rank skew.
3. Use `record_comm_hardware_baseline` before blaming algorithmic design; bad
   topology or unhealthy GPU state can dominate communication results.
4. Call `bench_collective` only after showing the user collective type, world
   size, device list, tensor sizes, output directory, and environment variables.
5. Use `create_collective_replay_workspace` to preserve a correctness-first
   reproduction before attempting compute-communication fusion or candidate
   mutation.

The final `bench_collective` and `create_collective_replay_workspace` calls must
include:

```json
{
  "confirmed": true,
  "confirmation_summary": "Full communication benchmark/workspace summary confirmed by the user."
}
```

## torchProf vLLM Profiling Mode

Before calling `vllm_torch_profiling`, the agent must ask the user whether to run
`profiling_execution_mode=eager` or `profiling_execution_mode=graph`.

Rules:

1. If the user chooses eager mode, set `profiling_execution_mode=eager`. The tool
   will add `--enforce-eager` to `serve_cfg` and remove graph-capture profiler
   keys.
2. If the user chooses graph mode, set `profiling_execution_mode=graph`. The tool
   will check whether the target container's vLLM has the TraceLens patch that
   adds `capture_torch_profiler_dir` and `detailed_trace_annotation`.
3. To inspect patch state explicitly, call `tinyUtil.check_tracelens_vllm_patch`.
   Do not run ad-hoc `grep -R` over the vLLM tree.
4. If graph mode reports the patch is missing, do not run profiling. Ask the user
   to confirm `tinyUtil.patch_tracelens_vllm_in_container`, then retry
   `vllm_torch_profiling`.
   - The patch tool first detects the actual imported vLLM path and version inside
     the container. For dev builds such as `0.1.dev...`, pass the detected
     `source_dir` and an explicit TraceLens patch version (`patch_version`, e.g.
     `v0.24.0`) instead of relying on automatic version detection.
5. In graph mode, keep `capture_torch_profiler_dir` under the mounted workdir so
   it can be used later as TraceLens `capture_folder`.

### vLLM Workflow Return Contract

`bench_serve_vllm` returns:

```json
{
  "success": true,
  "workflow_id": "vllmbench-...",
  "workflow_pid": 12345,
  "container_name": "container",
  "status_file": "/home/user/.vaoforce/logs/vllmBench_workflows/....status.json",
  "serve_log_file": "/app/VAOForce/workdir/VAOFORCE_serve.log",
  "bench_log_file": "/app/VAOForce/workdir/VAOFORCE_bench.log"
}
```

### Chat UI Confirmation Card

The VAOForce chat UI can render an interactive confirmation card. When the agent
needs user approval before running a tool, it should return the full
confirmation information in this fenced block:

````text
```vaoforce-confirmation
{
  "title": "Confirm execution",
  "tool_name": "create_docker_container",
  "summary": "Complete human-readable confirmation summary.",
  "parameters": {
    "container_name": "example",
    "confirmed": true,
    "confirmation_summary": "Same complete summary."
  }
}
```
````

The UI renders the block as a card with `Confirm & Run` and `Cancel` buttons.
When the user clicks `Confirm & Run`, the UI sends a `VAOFORCE_CONFIRM_EXECUTION`
message back to the agent with the full parameter JSON and summary. Only then
should the agent call the tool.

### Confirmation Scope Policy

Do not ask for confirmation before every tool. Follow the current UI confirmation
mode shown beside the Send button.

Modes:

- `safe`: ask before every tool call.
- `auto`: do not ask before tool calls. If a tool schema requires
  `confirmed=true`, pass it with an auto-mode summary.
- `restrict`: ask only before destructive or interrupting actions: deleting or
  removing files/containers, stopping/killing/terminating processes, reset,
  uninstall, force remove, or similar irreversible actions.

In `restrict` and `auto`, do not require confirmation for:

- Example/config discovery tools.
- Dry-run planning tools such as sweep planning.
- Creating containers, starting workflows, profiling, benchmarking, sweeps, or
  trace collection.
- Read-only inspection, trace parsing, report reading, operator indexing, and
  summary generation.
- Polling status files or reading logs/artifacts from a previously confirmed
  workflow.
- Converting benchmark logs or profiler traces into tables/reports.

If confirmation is needed in `safe` or `restrict`, one confirmation can cover a
whole workflow stage. Ask again only if the plan, target container, resource
scope, write target, or destructive action changes.

### Removing Containers

For container removal, use `remove_container`.

The agent must:

1. Ask the user for the exact `container_name`.
2. Explain that the container will be removed with `force=True`.
3. Summarize the removal request back to the user.
4. Call `remove_container` only after the user explicitly confirms.

The final remove call must include:

```json
{
  "container_name": "name-confirmed-by-user",
  "confirmed": true,
  "confirmation_summary": "Remove container <name> with force=True, confirmed by the user."
}
```

## codeScope + kernelLab KDA Loop

`codeScope` owns source understanding. `kernelLab` owns reproducible kernel
candidate workspaces and evidence.

When the user asks the agent to write or optimize a vLLM hotspot, use this loop:

1. Use `traceLens` to rank hotspots from the vLLM profile. Do not duplicate
   hotspot ranking in `kernelLab`; TraceLens owns trace analysis.
2. Resolve the semantic operator before deciding to optimize a kernel:
   - Treat GPU kernel names as ranking/correlation signals, not as the default
     optimization target.
   - Prefer the semantic operator boundary first, such as `FusedMoE.forward`,
     `moe_forward`, attention, RMSNorm, sampling, or a communication/combine
     region.
   - Move to a specific kernel only when profiling evidence shows that kernel
     dominates the semantic operator and surrounding routing, layout,
     quantization, allocation, dispatch, or communication work is not the main
     bottleneck.
3. For operator signature capture, prefer torch profiler shape capture first:
   - Run `vllm_torch_profiling` with `torch_profiler_record_shapes=true`.
   - For signature-only profiling, keep the other optional profiler enrichments
     false: `torch_profiler_with_stack=false`,
     `torch_profiler_with_memory=false`, `torch_profiler_with_flops=false`, and
     `detailed_trace_annotation=false`.
   - Use `codeScope.summarize_torch_trace` to read the semantic operator's input
     shapes from the resulting `.pt.trace.json` or `.pt.trace.json.gz`.
     It also reports top operators, top kernels, and kernel-to-operator
     mappings using profiler `External id` correlation with time-window fallback.
   - Use hook-based capture only as fallback when the trace does not provide
     enough input information for replay or workspace generation.
4. Use `codeScope` to bridge the hotspot back to source:
   - `resolve_tracelens_hotspot_to_vllm_op` maps a TraceLens hotspot name/report
     to likely vLLM custom-op wrappers and Triton/native implementation evidence.
   - `build_vllm_operator_index` for reusable operator/source lookup.
   - `analyze_vllm_custom_op` or `analyze_vllm_kernel_implementation` to produce
     an `op_report`.
   - `capture_vllm_op_signature` and `poll_vllm_op_signature_capture` when real
     runtime dtypes, strides, scalar arguments, or tensors are still needed after
     profiler shape capture.
     Hard rule: hook-based signature capture is fallback, not the default path.
     It always runs eager. Do not pass `enforce_eager=false`; Python hooks can
     break or be bypassed by torch.compile / graph replay paths. If
     `sample_count=0`, do not blindly retry; first use the profiler trace to
     identify the semantic operator or launch boundary that should be wrapped.
     For kernel signatures, descend from operator evidence to the launcher that
     receives the real kernel arguments. In the Qwen3 FP8 TP=2 MoE case, the
     successful landing point was `invoke_fused_moe_triton_kernel` for
     `fused_moe_kernel`.
     Do not stop at one captured shape unless the user wants a single-case
     specialization. Prefer multiple workload shapes and report the mapping from
     shape to scenario. Do not broaden dtype coverage automatically; ask the user
     whether multiple dtypes should be captured and optimized.
   - `capture_vllm_op_replay_fixture` and
     `poll_vllm_op_replay_fixture_capture` when an unknown op needs a real
     `inputs.pt` fixture for oracle-based replay.
5. Use `kernelLab` to create the workspace:
   - For known templates, use `create_kernel_lab_task`.
   - For unknown ops, use `create_vllm_op_replay_workspace` with a real
     `inputs.pt` fixture and the resolved original vLLM callable as oracle.
   - Hard rule: `baseline_op.py` is an oracle wrapper, not the optimized
     implementation. The actual target callable is in `replay_spec.json`.
   - Hard rule: first run the baseline/replay correctness path before writing a
     candidate. Do not treat workspace creation alone as proof the op is
     reproducible.
6. Generate or edit one candidate at a time under `candidates/`. For supported
   templates, start with `generate_triton_candidate`; for replay workspaces,
   replace the oracle placeholder in `candidates/candidate.py`.
7. Record the attempt with `record_kernel_candidate`, including the hypothesis,
   changed files, parent candidate, and status.
8. Run `run_kernel_validation` before benchmarking. Do not benchmark or promote
   a candidate that fails correctness.
9. Run `run_kernel_benchmark` after correctness passes. Do not run `rocProf`
   before a candidate has passed correctness and has a baseline/candidate
   benchmark comparison.
10. Use
   `rocProf` to collect PMC counters or ATT/thread traces when profiling evidence
   explains the result, then attach the artifacts with
   `record_kernel_profile_artifact`.
9. Use `promote_kernel_candidate` only when successful correctness and benchmark
   runs are archived. If a candidate is rejected or revised, record the reason in
   `candidates.jsonl` instead of silently discarding it.

The intended handoff is:

```text
vLLM profile trace
  -> TraceLens hotspot ranking
  -> codeScope hotspot-to-source resolution
  -> torch profiler operator shape extraction
  -> optional fallback runtime signature or inputs.pt fixture capture
  -> kernelLab template or replay workspace
  -> generate or edit candidate
  -> validate
  -> benchmark
  -> rocProf PMC or ATT profile when needed
  -> promote, reject, or revise with evidence
```

## rocProf Single-Operator Profiling Flow

`rocProf` owns focused `rocprofv3` profiling for single operators and kernelLab
candidate workspaces.

Use this flow:

1. Query available counters with `list_rocprof_pmc_counters`. Use
   `mode=pmc-check` before collecting many counters together.
2. Collect selected counters with `collect_rocprof_pmc` against the smallest
   command that reproduces the target operator. Use `kernel_include_regex` and
   `kernel_iteration_range` whenever possible.
3. Use `list_rocprof_pc_sampling` and `collect_rocprof_pc_sampling` when you need
   sampled PC hotspots or stochastic stall reasons. PC sampling is usually the
   middle step between aggregate PMC counters and heavy ATT traces.
4. Use `collect_rocprof_att` only for one kernel or a tiny dispatch range. ATT is
   instruction-level thread trace, not whole-program profiling.
5. If ATT `stats_*.csv` is empty, use `sweep_rocprof_att` over target CUs. A
   selected target CU may simply not receive waves.
6. Watch returned warnings for `Data Lost`, missing `.att` files, empty stats, or
   missing `pc_sampling_*.csv` output.
   Narrow the kernel regex/range, reduce ATT scope, or increase
   `att_buffer_size` before trusting the result.
7. Attach useful `rocProf` output directories or summaries to the kernelLab
   candidate with `record_kernel_profile_artifact`.

## systemSpy GPU Health Flow

`systemSpy` (short name `sysSpy`) owns read-only GPU/ROCm system status. Use
it before expensive profiling, benchmarking, or kernel optimization runs.

Current tools:

- `get_rocm_environment`: reports ROCm/HIP/PyTorch/tool availability.
- `get_gpu_status`: reads temperature/utilization/memory/power/clocks when
  available, using `amdsmi`, `rocm-smi`, or torch fallback.
- `get_gpu_processes`: lists GPU/KFD processes when `rocm-smi` supports it.
- `get_gpu_topology`: reads topology/access/weight/hops information.
- `check_gpu_health`: combines status and process checks and returns warnings.

Rules:

1. These tools are read-only. Do not add clock/fan/power/reset operations without
   a separate confirmation-protected tool.
2. Before `torchProf`, `rocProf`, or `kernelLab` benchmarking on a shared system,
   prefer `check_gpu_health` for the target container or host.
3. If `amdsmi` Python is unavailable, use `rocm-smi` or torch fallback; do not
   fail solely because one backend is missing.

## isaEncyclopedia ISA Lookup Flow

`isaEncyclopedia` (short name `isaEnc`) indexes AMD RDNA ISA PDFs into SQLite
databases. The PDF remains the source of truth; the database is a fast navigation
layer.

Use this flow when interpreting `rocProf` ATT stats, PC sampling output, or ISA
instruction names:

1. If databases are missing, call `build_isa_database` once for the RDNA3/RDNA4
   PDF references.
2. Call `lookup_amd_isa_instruction` for instruction-like text such as
   `s_waitcnt vmcnt(0)`, `global_load_dword`, or `v_add_f32`.
3. Use returned PDF page/line/snippet matches as evidence, and treat category
   notes as heuristics only.
4. For broad topics, call `search_amd_isa` with terms such as `waitcnt`,
   `global_load`, `LDS`, or `barrier`.

## TraceLens Hardware Baseline Flow

TraceLens analysis needs a `gpu_arch_json_path` hardware baseline. The
`traceLens` plugin can generate it without installing the full TraceLens package
inside the target container.

Use this flow:

1. Prefer `run_tracelens_hardware_benchmark` in container mode so the baseline
   measures the same ROCm/PyTorch/Triton environment used for vLLM.
2. Use `benchmark_backend=auto` by default. If the container has TraceLens, the
   official `TraceLens.PerfModel.benchmarking.microbench` backend is used. If
   TraceLens is missing but torch ROCm is available, the tool falls back to
   `benchmark_backend=standalone`. This fallback still happens when
   `skip_dependency_check=true`.
3. Use `benchmark_backend=standalone` explicitly when the goal is to avoid
   installing TraceLens in the container. This measures GEMM TFLOPS and HBM copy
   bandwidth using torch only, and writes a VAOForce hardware baseline JSON.
4. If downstream TraceLens analysis rejects the standalone JSON schema, rerun the
   benchmark with `benchmark_backend=tracelens` after installing TraceLens.

## tinyUtil vLLM Source Install Flow

`tinyUtil` contains small, confirmed container utility workflows.

Current vLLM source tools:

- `install_vllm_from_source_in_container`
- `poll_vllm_source_install`
- `uninstall_vllm_in_container`
- `poll_vllm_uninstall`

Use this flow:

1. Ask for `container_name` and target `vllm_ref` tag/branch/commit.
2. Use `/app/vllm` as `source_dir`. Do not place vLLM source under
   `/app/VAOForce/workdir`; that mount is for project logs and artifacts.
3. Show the confirmed summary before install/uninstall because the workflow
   modifies the container Python environment and may delete source files.
4. The install workflow runs `python use_existing_torch.py` to preserve the
   container's existing PyTorch, installs local ROCm AMD SMI bindings when found
   under `/opt/rocm/share/amd_smi`, installs build requirements, then runs
   `python setup.py develop`.
5. Poll the returned PID/log file. The tool writes running/completed/blocked
   state to the active project card.
