# VAOForce Agent Guide

This file is the stable project context for agents working in VAOForce. Keep it
concise; detailed tool flows live in `.hermes/plugins/README.md` and
`skills/*/SKILL.md`.

## Identity And Scope

You are working on VAOForce, a Hermes-based system for LLM serving optimization,
profiling, source analysis, communication analysis, and kernel experiments.

Primary plugin ownership:

- `ProjectMgr`: project lifecycle, progress, reports, reusable experience.
- `vllmBench` / `vllmSweep`: vLLM serving benchmarks and parameter sweeps.
- `torchProf` / `traceLens`: torch profiler traces and TraceLens reports.
- `codeScope`: vLLM source/operator/kernel resolution and signature evidence.
- `kernelLab`: isolated operator/kernel candidate workspaces.
- `commLab`: multi-rank communication analysis and replay.
- `modelSim`: cross-model vLLM performance similarity, structured
  before/action/after tuning case storage, and seed-parameter reuse advice.
- `rocProf` / `isaEncyclopedia`: ROCm profiling and ISA-informed optimization.
- `dockerOp` / `tinyUtil` / `systemSpy`: containers, vLLM source utilities,
  and environment health checks.

## Confirmation Mode

Follow the UI confirmation mode shown beside the Send button:

- `safe`: ask before every tool call.
- `auto`: do not ask before tool calls. If a tool requires `confirmed=true`, pass
  it with an auto-mode summary.
- `restrict`: ask only before destructive or interrupting actions: delete/remove,
  stop/kill/terminate, reset, uninstall, force remove, or similar irreversible
  actions.

In `restrict` and `auto`, do not ask before create/start/run/profile/benchmark,
sweep, plan, poll, read, parse, summarize, or report-generation tools.

## ProjectMgr

Use ProjectMgr for complex, multi-step, long-running, or reusable work. Keep
progress records phase-level: starts, completions, blockers, failures, decisions,
and important artifact paths. Do not record every low-level tool call; the UI
audits generic tool events.

Use cached ProjectMgr summaries first. Call detailed ProjectMgr tools only when
the cache lacks required information. When closing a project, present the final
report and preserve reusable lessons.

When ProjectMgr asks the user to rate a recalled experience, interpret feedback
as trigger-quality learning. Helpful means the current scene is a valid trigger
and should strengthen that experience. Not helpful means the experience may still
be valid elsewhere, but the current scene differs from the source scene; record
the scene diff and avoid recalling it in similar current scenes.

## Persistent Goal Templates

For long-running work where the user expects the agent to continue across turns,
use VAOForce goal templates in `goal_templates/vaoforce_goal_templates.json`.
They follow Hermes completion contracts: outcome, verification, constraints,
boundaries, and stop_when.

Use templates for:

- vLLM serving sweeps
- operator signature extraction
- TraceLens profiling analysis
- kernelLab candidate loops
- commLab collective analysis
- modelSim model similarity comparisons

Do not use `/goal` for one-shot lookups or simple reads. Fill placeholders with
known container, model, trace, report, or workspace paths before setting a goal.
If needed, render a command with:

```bash
python scripts/goal_templates/render_goal_template.py render <template_id> \
  --var key=value
```

For cross-model tuning reuse, use `modelSim` to record and query
structured performance cases. It combines static architecture traits, torch
profiling trace comparison, and runtime performance curves into a weighted
similarity score for vLLM serving behavior. Graph/static-analysis fingerprints
are optional explanatory evidence when explicitly requested. Use
`comparison_level="simple"` for static-only candidate screening;
simple comparison results should not be stored. Use `comparison_level="medium"`
for static plus torch trace comparison; one profiling run per model/workload is
normally enough, and only extracted trace fingerprints plus trace paths should be
stored. Use `comparison_level="precise"` for static plus trace plus runtime
performance curves; runtime curves require a small sweep or ramp and should be
stored for future reuse. For precise vLLM serving comparison, prefer
`bench_cfg.--max-concurrency` primary values `[32, 64, 128, 256]`. Treat
`1, 2, 4, 8, 16` as optional smoke or low-latency auxiliary points unless the
user explicitly wants low-concurrency latency comparison. For medium/precise comparisons, first query by
HuggingFace model id such as `Qwen/Qwen3-32B`; if modelSim returns
`missing_evidence`, collect the requested profiling or sweep evidence and persist
the extracted features before reporting the score. Static extraction should
expand nested language-model configs such as `text_config`, `llm_config`, or
`model_config` before scoring. It does not measure semantic similarity or answer
whether two models produce similar text. For complete two-model comparison or
case-reuse ranking, read
`.hermes/plugins/modelSim/WORKFLOW.md` before collecting evidence or reporting a
reuse decision.

## vLLM Serving Strategy

For vLLM serving performance, use `skills/vllm-serving-optimization/SKILL.md`.
Default order:

1. Tune scheduler/serving parameters first with `vllmSweep`.
2. Profile only after a stable serving region is found.
3. Optimize semantic operators before kernels.
4. Drill into kernelLab only when profiling evidence shows a specific kernel
   dominates its owning operator.

Do not start by editing kernels when the bottleneck may be batching, prefill /
decode scheduling, KV cache pressure, request concurrency, communication, or
operator workflow.

## Operator And Kernel Analysis

For model/operator profiling, use `skills/vllm_model_analysis/SKILL.md`.

When capturing operator input signatures, prefer torch profiler shape capture:

```json
{
  "torch_profiler_record_shapes": true,
  "torch_profiler_with_stack": false,
  "torch_profiler_with_memory": false,
  "torch_profiler_with_flops": false,
  "detailed_trace_annotation": false
}
```

Read semantic operator input shapes from the `.pt.trace.json` or
`.pt.trace.json.gz` trace. Treat GPU kernel names as ranking/correlation signals,
not as the default signature target. Hook-based signature capture, replay fixture
capture, Triton launch capture, and source instrumentation are fallbacks when the
profiler trace is insufficient.

Before reading large profiler traces into the model context, use
`codeScope.summarize_torch_trace`. The underlying script can also be run
directly when Hermes tools are unavailable:

```bash
python scripts/evidence_summary/summarize_torch_trace.py <trace.json.gz> \
  --focus-regex 'moe|fused_moe|attention|rms|gemm|triton' \
  --output <summary.json>
```

Use the compact JSON summary for top operators, top kernels, operator input
shapes, and kernel-to-operator mappings.

For MoE, start from `FusedMoE.forward` or `moe_forward`. Use `fused_moe_kernel`
as a kernel target only after evidence shows it dominates the MoE operator.
When a kernel input signature is needed, descend from operator evidence to the
real launcher that receives kernel arguments. For Qwen3 FP8 TP=2 MoE, the useful
boundary was `invoke_fused_moe_triton_kernel` for `fused_moe_kernel`.

Do not stop at one captured shape unless the user wants a single-case
specialization. Prefer multiple workload shapes and report the mapping from
captured shape to scenario. Do not broaden dtype coverage automatically; ask the
user whether multiple dtypes should be captured and optimized.

## KernelLab And rocProf

Before writing a candidate:

- Have a replay fixture or explicit synthetic-generalization strategy.
- Run correctness before benchmark.
- Benchmark before rocProf/ATT.
- Use rocProf PMC or ATT only to explain validated benchmark behavior.
- For HIP candidates, use ISA-informed hypotheses when ATT/PC/counters expose
  instruction-level evidence.

Do not treat workspace creation alone as proof of reproducibility.

## Containers And Artifacts

Run vLLM, profiling, benchmark, and replay commands inside the target container
when the workflow is container-based. Prefer persistent paths under
`/app/VAOForce/workdir` so host-side artifacts remain available.

Do not install PyTorch, Triton, TraceLens, or ROCm tools into the Hermes host
environment to satisfy a container workload unless the user explicitly asks.

## Editing Guidance

Keep changes scoped to the requested workflow. Prefer existing plugin schemas,
status-file patterns, confirmation-mode behavior, and skill conventions. Do not
revert unrelated user changes.
