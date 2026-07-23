# Evidence Summary Scripts

These scripts turn large profiling and benchmark artifacts into compact JSON
evidence before the agent reads them.

## Torch Profiler Trace

Prefer the Hermes tool:

```text
codeScope.summarize_torch_trace
```

Use `summarize_torch_trace.py` directly only when Hermes tools are unavailable:

```bash
python scripts/evidence_summary/summarize_torch_trace.py \
  /path/to/rank0.pt.trace.json.gz \
  --focus-regex 'moe|fused_moe|attention|rms|gemm|triton' \
  --top 20 \
  --mapping-limit 20 \
  --output /path/to/torch_trace_summary.json
```

The output includes:

- `top_operators`: CPU/user annotation operators ranked by total duration.
- `top_kernels`: GPU/runtime kernels ranked by total duration.
- `focused_operators`: operator rows matching `--focus-regex`, including
  profiler-recorded input dims, dtypes, strides, and concrete scalar inputs when
  present.
- `focused_kernels`: kernel rows matching `--focus-regex`.
- `kernel_to_operator_candidates`: kernel-to-operator mappings. The script first
  uses PyTorch profiler `External id` correlation, then falls back to enclosing
  time-window correlation.

For vLLM MoE, this should expose mappings like:

```text
fused_moe_kernel -> vllm::moe_forward
```

Use this evidence to decide whether to optimize the semantic operator or drill
down into a specific kernel.
