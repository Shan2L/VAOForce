import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parents[3]
for path in (PLUGIN_ROOT, APP_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from .schema import (
    CREATE_KERNEL_LAB_TASK_SCHEMA,
    CREATE_KERNEL_LAB_WORKSPACE_SCHEMA,
    CREATE_VLLM_OP_REPLAY_WORKSPACE_SCHEMA,
    EXTRACT_VLLM_CUSTOM_OP_CANDIDATE_SCHEMA,
    GENERATE_HIP_CANDIDATE_SCHEMA,
    GENERATE_TRITON_CANDIDATE_SCHEMA,
    PROMOTE_KERNEL_CANDIDATE_SCHEMA,
    RECORD_KERNEL_CANDIDATE_SCHEMA,
    RECORD_KERNEL_PROFILE_ARTIFACT_SCHEMA,
    RUN_KERNEL_BENCHMARK_SCHEMA,
    RUN_KERNEL_VALIDATION_SCHEMA,
)
from .tool import (
    create_kernel_lab_task,
    create_kernel_lab_workspace,
    create_vllm_op_replay_workspace,
    extract_vllm_custom_op_candidate,
    generate_hip_candidate,
    generate_triton_candidate,
    promote_kernel_candidate,
    record_kernel_candidate,
    record_kernel_profile_artifact,
    run_kernel_benchmark,
    run_kernel_validation,
)


def register(ctx):
    ctx.register_tool(
        name="create_kernel_lab_workspace",
        toolset="kernelLab",
        schema=CREATE_KERNEL_LAB_WORKSPACE_SCHEMA,
        handler=create_kernel_lab_workspace,
        description="Create an isolated correctness and benchmark workspace from an op report.",
    )
    ctx.register_tool(
        name="create_kernel_lab_task",
        toolset="kernelLab",
        schema=CREATE_KERNEL_LAB_TASK_SCHEMA,
        handler=create_kernel_lab_task,
        description="Create a KDA-style kernel task workspace from a codeScope op report.",
    )
    ctx.register_tool(
        name="create_vllm_op_replay_workspace",
        toolset="kernelLab",
        schema=CREATE_VLLM_OP_REPLAY_WORKSPACE_SCHEMA,
        handler=create_vllm_op_replay_workspace,
        description="Create a generic oracle/replay workspace for a resolved vLLM hotspot.",
    )
    ctx.register_tool(
        name="record_kernel_candidate",
        toolset="kernelLab",
        schema=RECORD_KERNEL_CANDIDATE_SCHEMA,
        handler=record_kernel_candidate,
        description="Record a kernel candidate attempt in candidates.jsonl.",
    )
    ctx.register_tool(
        name="run_kernel_validation",
        toolset="kernelLab",
        schema=RUN_KERNEL_VALIDATION_SCHEMA,
        handler=run_kernel_validation,
        description="Run correctness validation and archive the result in runs/.",
    )
    ctx.register_tool(
        name="run_kernel_benchmark",
        toolset="kernelLab",
        schema=RUN_KERNEL_BENCHMARK_SCHEMA,
        handler=run_kernel_benchmark,
        description="Run benchmark, archive the result, and append benchmark.csv.",
    )
    ctx.register_tool(
        name="generate_triton_candidate",
        toolset="kernelLab",
        schema=GENERATE_TRITON_CANDIDATE_SCHEMA,
        handler=generate_triton_candidate,
        description="Generate and optionally activate a first Triton candidate.",
    )
    ctx.register_tool(
        name="generate_hip_candidate",
        toolset="kernelLab",
        schema=GENERATE_HIP_CANDIDATE_SCHEMA,
        handler=generate_hip_candidate,
        description="Generate and optionally activate a first HIP/C++ torch extension candidate.",
    )
    ctx.register_tool(
        name="record_kernel_profile_artifact",
        toolset="kernelLab",
        schema=RECORD_KERNEL_PROFILE_ARTIFACT_SCHEMA,
        handler=record_kernel_profile_artifact,
        description="Record lightweight profiling evidence for a candidate.",
    )
    ctx.register_tool(
        name="promote_kernel_candidate",
        toolset="kernelLab",
        schema=PROMOTE_KERNEL_CANDIDATE_SCHEMA,
        handler=promote_kernel_candidate,
        description="Promote a candidate only after correctness and benchmark evidence exist.",
    )
    ctx.register_tool(
        name="extract_vllm_custom_op_candidate",
        toolset="kernelLab",
        schema=EXTRACT_VLLM_CUSTOM_OP_CANDIDATE_SCHEMA,
        handler=extract_vllm_custom_op_candidate,
        description="Compatibility flow: codeScope op report plus kernelLab workspace generation.",
    )
