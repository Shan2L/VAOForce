import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parents[3]
for path in (PLUGIN_ROOT, APP_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from .schema import (
    ANALYZE_VLLM_CUSTOM_OP_SCHEMA,
    ANALYZE_VLLM_KERNEL_IMPLEMENTATION_SCHEMA,
    BUILD_VLLM_OPERATOR_INDEX_SCHEMA,
    CAPTURE_VLLM_OP_REPLAY_FIXTURE_SCHEMA,
    CAPTURE_VLLM_OP_SIGNATURE_SCHEMA,
    POLL_VLLM_OP_REPLAY_FIXTURE_CAPTURE_SCHEMA,
    POLL_VLLM_OP_SIGNATURE_CAPTURE_SCHEMA,
    RESOLVE_TRACELENS_HOTSPOT_TO_VLLM_OP_SCHEMA,
    SUMMARIZE_TORCH_TRACE_SCHEMA,
)
from .tool import (
    analyze_vllm_custom_op,
    analyze_vllm_kernel_implementation,
    build_vllm_operator_index,
    capture_vllm_op_replay_fixture,
    capture_vllm_op_signature,
    poll_vllm_op_replay_fixture_capture,
    poll_vllm_op_signature_capture,
    resolve_tracelens_hotspot_to_vllm_op,
    summarize_torch_trace,
)


def register(ctx):
    ctx.register_tool(
        name="build_vllm_operator_index",
        toolset="codeScope",
        schema=BUILD_VLLM_OPERATOR_INDEX_SCHEMA,
        handler=build_vllm_operator_index,
        description=(
            "Build a reusable source index of vLLM custom operators, kernels, and call relationships."
        ),
    )

    ctx.register_tool(
        name="analyze_vllm_kernel_implementation",
        toolset="codeScope",
        schema=ANALYZE_VLLM_KERNEL_IMPLEMENTATION_SCHEMA,
        handler=analyze_vllm_kernel_implementation,
        description=(
            "Analyze where a vLLM kernel/op is implemented and how it is called."
        ),
    )

    ctx.register_tool(
        name="analyze_vllm_custom_op",
        toolset="codeScope",
        schema=ANALYZE_VLLM_CUSTOM_OP_SCHEMA,
        handler=analyze_vllm_custom_op,
        description=(
            "Find a vLLM custom op wrapper, infer metadata, and write an op report."
        ),
    )

    ctx.register_tool(
        name="resolve_tracelens_hotspot_to_vllm_op",
        toolset="codeScope",
        schema=RESOLVE_TRACELENS_HOTSPOT_TO_VLLM_OP_SCHEMA,
        handler=resolve_tracelens_hotspot_to_vllm_op,
        description=(
            "Resolve a TraceLens hotspot to likely vLLM wrapper/source implementation evidence."
        ),
    )

    ctx.register_tool(
        name="summarize_torch_trace",
        toolset="codeScope",
        schema=SUMMARIZE_TORCH_TRACE_SCHEMA,
        handler=summarize_torch_trace,
        description=(
            "Summarize a PyTorch profiler trace into operator/kernel shape evidence."
        ),
    )

    ctx.register_tool(
        name="capture_vllm_op_signature",
        toolset="codeScope",
        schema=CAPTURE_VLLM_OP_SIGNATURE_SCHEMA,
        handler=capture_vllm_op_signature,
        description=(
            "Launch a temporary vLLM serve to capture real target-op input signatures."
        ),
    )

    ctx.register_tool(
        name="capture_vllm_op_replay_fixture",
        toolset="codeScope",
        schema=CAPTURE_VLLM_OP_REPLAY_FIXTURE_SCHEMA,
        handler=capture_vllm_op_replay_fixture,
        description=(
            "Capture args/kwargs/expected tensors for a target vLLM custom op as inputs.pt."
        ),
    )

    ctx.register_tool(
        name="poll_vllm_op_signature_capture",
        toolset="codeScope",
        schema=POLL_VLLM_OP_SIGNATURE_CAPTURE_SCHEMA,
        handler=poll_vllm_op_signature_capture,
        description="Poll vLLM op signature capture status and samples.",
    )

    ctx.register_tool(
        name="poll_vllm_op_replay_fixture_capture",
        toolset="codeScope",
        schema=POLL_VLLM_OP_REPLAY_FIXTURE_CAPTURE_SCHEMA,
        handler=poll_vllm_op_replay_fixture_capture,
        description="Poll vLLM op replay fixture capture status.",
    )
