# modelSim Model Comparison Workflow

`modelSim` compares models for vLLM performance and tuning reuse. It does not
compare semantic quality or text behavior.

Use this workflow whenever an agent needs to compare two models, rank reusable
tuning cases, or decide whether one model's vLLM serving tuning can seed another
model.

## Output Goal

Every comparison should answer:

1. Are the models similar enough to reuse tuning direction?
2. Which evidence layers were used or missing?
3. Which prior parameters can be used as seeds, if any?
4. What validation sweep is still required before trusting the reuse?

The final answer should include:

```json
{
  "overall_similarity": 0.0,
  "tier": "highly_reusable | partially_reusable | not_recommended",
  "component_scores": {
    "static": 0.0,
    "trace": 0.0,
    "runtime": 0.0
  },
  "optional_graph_score": 0.0,
  "evidence_used": [],
  "evidence_missing": [],
  "reuse_decision": "",
  "recommended_seed_params": {},
  "required_validation": []
}
```

## Comparison Levels

`modelSim` has three comparison levels:

### Simple Comparison

Use `comparison_level="simple"` for quick screening. It compares only static
architecture features and has zero runtime cost.

Use it when:

- The user only wants a fast initial answer.
- No trace or benchmark artifacts exist yet.
- You need to narrow a large experience/case library to a candidate set.

Tool sequence:

1. `extract_model_static_features` for both models with `persist=false` unless
   the user explicitly wants to save the extracted feature record.
2. `compare_model_sim` or `rank_reusable_cases` with
   `comparison_level="simple"`.

Simple comparison results are not stored in `similarity_results`. Simple
comparison means "candidate similarity", not "safe parameter reuse".

### Medium Comparison

Use `comparison_level="medium"` when the user can afford one profiling run per
model/workload but not a sweep. It compares:

- static architecture features
- torch profiling trace features

A torch profiler trace usually comes from one standard profiling run per
model/workload. Store only the extracted trace fingerprint and the trace path in
SQLite. Do not store the raw trace JSON in SQLite because it can be very large.

Medium comparison answers: "Do these models execute similar runtime operator
mixes under a comparable workload?"

### Precise Comparison

Use `comparison_level="precise"` when deciding whether tuning can transfer with
the highest confidence. It compares:

- static architecture features
- torch profiling trace features
- runtime performance curve features from a small sweep or ramp

The runtime curve layer requires multiple data points. It does not come from a
single profiling trace. Collect it with a small `vllmSweep`, concurrency ramp,
batch-token ramp, or benchmark series.

For modelSim precise comparison, the default concurrency curve should use
serving-pressure points:

```text
bench_cfg.--max-concurrency = [32, 64, 128, 256]
```

Do not use `1` as the first primary curve point for similarity scoring unless
the user is explicitly comparing low-concurrency latency. Very small concurrency
values such as `1, 2, 4, 8, 16` are useful for smoke tests or latency baselines,
but they usually do not reveal model capacity, knee points, or saturation
behavior. If included, mark them as auxiliary points rather than the main
runtime similarity curve.

Precise comparison requires static, trace, and runtime curve evidence for the
models being compared. If trace or runtime evidence is missing, collect it first
and persist the extracted features.

## Model IDs And Database Lookup

Always use the HuggingFace model name as `model_id`, for example:

```text
Qwen/Qwen3-32B
Qwen/Qwen3-30B-A3B-FP8
meta-llama/Llama-3.1-70B-Instruct
```

For `medium` and `precise` comparisons, first query by this `model_id` through
`compare_model_sim` or `rank_reusable_cases`. If required dynamic evidence is
already in SQLite, reuse it. If evidence is missing, the tool returns
`missing_evidence` and a `collection_plan`; follow that plan before reporting a
medium or precise score.

Storage policy:

- Simple static-only comparison should not be stored.
- Static feature extraction may use `persist=false` for simple screening.
- Trace raw JSON should not be stored in SQLite because it can be very large.
  Store only the extracted trace fingerprint and `trace_path`.
- Runtime curve features from sweep/ramp results should be stored, so future
  precise comparisons do not need to run the sweep again.

## Comparison Weights

Use these default weights:

Simple:

```json
{"static": 1.0}
```

Medium:

```json
{"static": 0.25, "trace": 0.75}
```

Precise:

```json
{
  "static": 0.10,
  "trace": 0.30,
  "runtime": 0.60
}
```

If medium or precise evidence is missing, do not invent evidence and do not
report a medium or precise score. Collect the missing evidence, persist the
feature summary, then compare again.

## Evidence Layers

### 1. Static Architecture Features

Tool: `extract_model_static_features`

Use this first because it is zero-runtime and can quickly reject unrelated
models. Provide one of:

- `config`
- `config_path`
- `model_path` containing `config.json`

For nested configs such as Qwen wrapper or multimodal configs, the extractor
expands performance-critical language-model fields from subconfigs such as
`text_config`, `llm_config`, `language_config`, or `model_config`.

Important fields:

- architecture class: dense decoder, MoE decoder, Mamba/SSM, unknown
- model family/type
- hidden size, layers, attention heads, KV heads, FFN size
- MoE experts/top-k/shared experts
- dtype and quantization method
- max context length

Use this layer to answer: "Are these models even plausible reuse candidates?"

### Auxiliary Graph / Static-Analysis Features

Tool: `extract_graph_features`

This is optional auxiliary evidence. It is not part of the default simple,
medium, or precise weights unless the user explicitly supplies a `graph` weight.
Use it when operator specs, graph JSON, or config-derived estimates are
available and the user wants graph-level explanation.

Provide one of:

- `operators`: operator specs with `name`, `group`, `count`, `flops`, `bytes`,
  `communication_type`, and `dynamic_shape`
- `graph_path`: JSON containing `operators`, `nodes`, or `ops`
- `config`, `config_path`, or `model_path` for config-derived estimates

Important fields:

- operator mix: attention, MoE, matmul, norm, activation, communication
- arithmetic intensity and memory/compute-bound classification
- communication pattern: all-reduce, all-to-all, reduce-scatter, all-gather
- control-flow complexity: dynamic shape and conditional branches

Use this layer to answer: "Do these models have similar theoretical bottleneck
structure?"

### 2. Torch Profiling Trace Features

Tool: `extract_torch_trace_features`

Use this when comparable torch profiler traces exist. This is the runtime
mechanism layer.

A trace usually comes from one standard profiling run per model/workload. It can
capture operator mix, hotspot ranking, shape hints, and dtype hints. It does not
by itself provide a serving-parameter performance curve.

Preconditions:

- Same or clearly documented workload class.
- Prefer traces collected with `torch_profiler_record_shapes=true`.
- Compare prefill/decode or mixed workloads consistently.
- Record TP/PP/EP, dtype, quantization, backend, and hardware if available.

Important fields:

- runtime operator group mix
- top-N hotspot op names and ratios
- shape hints
- dtype hints
- workload metadata

Use this layer to answer: "At runtime, do these models spend time in the same
places?"

### 3. Runtime Performance Features

Tool: `extract_perf_curve_features`

Use this when a small sweep or benchmark curve exists. This is the strongest
evidence for parameter reuse.

This layer requires multiple data points. A single torch profiler trace is not
enough. Collect it from a small `vllmSweep`, concurrency ramp, batch-token ramp,
or benchmark series.

For vLLM serving reuse, prefer a concurrency ramp over a tiny low-load curve:

```text
parameter: bench_cfg.--max-concurrency
values: [32, 64, 128, 256]
```

Use the same workload class, model dtype/quantization mode, hardware, and TP/PP/EP
layout for both models. Add lower concurrency points only as auxiliary latency
context, not as the main precise-similarity curve.

Provide:

- `rows`, or `source_path` / `result_path` to JSON, JSONL, or CSV rows
- `parameter`, such as `serve_cfg.--max-num-batched-tokens`
- `metric`, such as `output_token_throughput`, `p99_ttft_ms`, or `p99_tpot_ms`
- `objective`: `maximize` or `minimize`
- matching workload metadata

Important fields:

- best point
- knee point
- curve shape
- metric value at best and knee

Use this layer to answer: "Do the models reach similar capacity and latency
breakpoints under serving load?"

## Directly Comparing Two Models

When the user gives two models and asks whether tuning can transfer:

For simple comparison:

1. Extract static features for both models.
2. Call `compare_model_sim` with `comparison_level="simple"`.
3. Report that the result is a fast static candidate screen.

For medium comparison:

1. Extract static features for both models.
2. Call `compare_model_sim` with `comparison_level="medium"` and the HuggingFace
   model ids to check whether trace fingerprints are already in SQLite.
3. If trace evidence is missing, run one comparable profiling workload per model
   and call `extract_torch_trace_features` with the same HuggingFace `model_id`.
4. Call `compare_model_sim` again with `comparison_level="medium"`.
5. Report trace similarity and any workload mismatch.

For precise comparison:

1. Extract static features for both models.
2. Call `compare_model_sim` with `comparison_level="precise"` and the
   HuggingFace model ids to check whether trace and runtime curve features are
   already in SQLite.
3. If trace evidence is missing, run one comparable profiling workload per model
   and call `extract_torch_trace_features`.
4. If runtime evidence is missing, run a small `vllmSweep`, concurrency ramp,
   batch-token ramp, or benchmark series and call `extract_perf_curve_features`.
5. Call `compare_model_sim` again with stored `left_model_id` and `right_model_id`, or
   pass explicit feature objects.
6. Report `similarity_score`, `component_scores`, `evidence_used`, and
   `evidence_missing`.

Minimal static-only comparison:

```json
{
  "comparison_level": "simple",
  "left_features": {},
  "right_features": {}
}
```

Medium comparison:

```json
{
  "comparison_level": "medium",
  "left_model_id": "model-a",
  "right_model_id": "model-b"
}
```

Full explicit comparison:

```json
{
  "comparison_level": "precise",
  "left_features": {},
  "right_features": {},
  "left_trace_features": {},
  "right_trace_features": {},
  "left_runtime_features": {},
  "right_runtime_features": {},
  "weights": {
    "static": 0.10,
    "trace": 0.30,
    "runtime": 0.60
  }
}
```

## Ranking Reusable Cases

When optimizing a new model and looking for prior tuning experience:

1. Extract available current-model evidence.
2. Call `rank_reusable_cases` with `current_model_id` or explicit current
   features.
3. Use the returned `recommended_seed_params` only as sweep seeds, not final
   production parameters.
4. Run a validation sweep around the seed params.

Call shape:

```json
{
  "comparison_level": "precise",
  "current_model_id": "new-model",
  "workload": {
    "input_len": 2048,
    "output_len": 128,
    "max_concurrency": 32
  },
  "limit": 5,
  "weights": {
    "static": 0.10,
    "trace": 0.30,
    "runtime": 0.60
  }
}
```

## Recording A Reusable Case

After a meaningful vLLM tuning cycle, record the case so future comparisons have
ground truth.

Include:

- `model_id`
- `model_features`
- `graph_features`
- `trace_features`
- `runtime_features` or `perf_curve_features`
- `before`: hardware, framework, workload, baseline params, baseline metrics
- `action`: sweep space, changed params, failed candidates, effective changes
- `after`: final params, final metrics, improvement, validation scope
- `artifacts`: trace paths, sweep result dirs, reports
- `experience_ids`: ProjectMgr experience ids that influenced the tuning

Call shape:

```json
{
  "model_id": "model-a",
  "before": {
    "hardware": {},
    "framework": {},
    "workload": {},
    "serve_cfg": {},
    "metrics": {}
  },
  "action": {
    "sweep_space": [],
    "effective_changes": {},
    "ineffective_changes": []
  },
  "after": {
    "final_params": {},
    "metrics": {},
    "improvement": {},
    "validation_scope": {}
  },
  "artifacts": [],
  "experience_ids": []
}
```

## Decision Rules

Use the overall score and evidence quality together:

- `>= 0.80`: highly reusable. Seed sweep around prior final params, then validate.
- `0.50 - 0.79`: partially reusable. Reuse tuning direction and ranges, but
  rescan scheduler capacity/concurrency.
- `< 0.50`: not recommended. Treat as a new model and run the full workflow.

Never claim direct parameter reuse if only static evidence exists. Static-only
high similarity means "good candidate for reuse investigation", not "safe to
copy params".

## Missing Evidence Policy

If evidence is missing:

- Missing static config: ask for `config.json` or model path.
- Missing graph: continue with static/trace/runtime, but note weaker bottleneck
  explanation.
- Missing trace: continue with static/runtime if available, but do not claim
  runtime hotspot equivalence.
- Missing runtime curve: continue with static/trace, but require a small
  validation sweep before adopting params.

## Common Pitfalls

- Do not compare traces from unrelated workloads as if they are equivalent.
- Do not compare prefill-heavy traces to decode-heavy traces without calling out
  the mismatch.
- Do not let multimodal wrapper config fields override the nested language-model
  config. Prefer language model subconfigs such as `text_config`.
- Do not use graph-derived estimates as a substitute for runtime curves when the
  question is exact serving parameter reuse.
- Do not treat semantic model family names as sufficient evidence for
  performance similarity.
