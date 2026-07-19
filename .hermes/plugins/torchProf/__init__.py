import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parents[3]
for path in (PLUGIN_ROOT, APP_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from .schema import (
    GET_BENCH_SERVE_EXAMPLE_CONFIG_SCHEMA,
    GET_TORCH_PROFILER_EXAMPLE_CONFIG_SCHEMA,
    POLL_TORCH_PROFILING_JOB_SCHEMA,
    STOP_TORCH_PROFILE_VLLM_SERVE_SCHEMA,
    VLLM_TORCH_PROFILING_SCHEMA,
)
from .tool import (
    get_bench_serve_example_config,
    get_torch_profiler_example_config,
    poll_vllm_job,
    stop_torch_profile_vllm_serve_tool,
    vllm_torch_profiling_tool,
)


def register(ctx):
    ctx.register_tool(
        name="get_bench_serve_example_config",
        toolset="torchProf",
        schema=GET_BENCH_SERVE_EXAMPLE_CONFIG_SCHEMA,
        handler=get_bench_serve_example_config,
        description="Return example serve_cfg and bench_cfg for torch profiling workflows.",
    )

    ctx.register_tool(
        name="get_torch_profiler_example_config",
        toolset="torchProf",
        schema=GET_TORCH_PROFILER_EXAMPLE_CONFIG_SCHEMA,
        handler=get_torch_profiler_example_config,
        description=(
            "Return example profiler_cfg. Warn users not to change torch_profiler_dir "
            "unless trace output collection is also updated."
        ),
    )

    ctx.register_tool(
        name="vllm_torch_profiling",
        toolset="torchProf",
        schema=VLLM_TORCH_PROFILING_SCHEMA,
        handler=vllm_torch_profiling_tool,
        description=(
            "Start vLLM serve+benchmark with torch profiler enabled in a background workflow. "
            "Return workflow_pid and status_file immediately."
        ),
    )

    ctx.register_tool(
        name="poll_torch_profiling_job",
        toolset="torchProf",
        schema=POLL_TORCH_PROFILING_JOB_SCHEMA,
        handler=poll_vllm_job,
        description="Poll a torch profiling workflow status file or container PID/log.",
    )

    ctx.register_tool(
        name="stop_torch_profile_vllm_serve",
        toolset="torchProf",
        schema=STOP_TORCH_PROFILE_VLLM_SERVE_SCHEMA,
        handler=stop_torch_profile_vllm_serve_tool,
        description="Stop a vLLM serve process by PID after user confirmation.",
    )
