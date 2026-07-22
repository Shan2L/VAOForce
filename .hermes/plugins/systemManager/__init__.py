import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parents[3]
for path in (PLUGIN_ROOT, APP_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from .schema import (
    CHECK_GPU_HEALTH_SCHEMA,
    GET_GPU_PROCESSES_SCHEMA,
    GET_GPU_STATUS_SCHEMA,
    GET_GPU_TOPOLOGY_SCHEMA,
    GET_ROCM_ENVIRONMENT_SCHEMA,
)
from .tool import (
    check_gpu_health,
    get_gpu_processes,
    get_gpu_status,
    get_gpu_topology,
    get_rocm_environment,
)


def register(ctx):
    ctx.register_tool(
        name="get_rocm_environment",
        toolset="systemManager",
        schema=GET_ROCM_ENVIRONMENT_SCHEMA,
        handler=get_rocm_environment,
        description="Report ROCm/HIP/PyTorch environment and tool availability.",
    )
    ctx.register_tool(
        name="get_gpu_status",
        toolset="systemManager",
        schema=GET_GPU_STATUS_SCHEMA,
        handler=get_gpu_status,
        description="Read current AMD GPU status.",
    )
    ctx.register_tool(
        name="get_gpu_processes",
        toolset="systemManager",
        schema=GET_GPU_PROCESSES_SCHEMA,
        handler=get_gpu_processes,
        description="List processes using AMD GPUs.",
    )
    ctx.register_tool(
        name="get_gpu_topology",
        toolset="systemManager",
        schema=GET_GPU_TOPOLOGY_SCHEMA,
        handler=get_gpu_topology,
        description="Read GPU topology information.",
    )
    ctx.register_tool(
        name="check_gpu_health",
        toolset="systemManager",
        schema=CHECK_GPU_HEALTH_SCHEMA,
        handler=check_gpu_health,
        description="Run a read-only pre-profiling GPU health check.",
    )
