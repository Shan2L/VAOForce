import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parents[3]
for path in (PLUGIN_ROOT, APP_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from .schema import (
    GET_VLLM_SWEEP_EXAMPLE_CONFIG_SCHEMA,
    PLAN_VLLM_SWEEP_SCHEMA,
    POLL_VLLM_SWEEP_SCHEMA,
    START_VLLM_SWEEP_SCHEMA,
    STOP_VLLM_SWEEP_SCHEMA,
    SUMMARIZE_VLLM_SWEEP_SCHEMA,
)
from .tool import (
    get_vllm_sweep_example_config,
    plan_vllm_sweep,
    poll_vllm_sweep,
    start_vllm_sweep,
    stop_vllm_sweep,
    summarize_vllm_sweep,
)


def register(ctx):
    ctx.register_tool(
        name="get_vllm_sweep_example_config",
        toolset="vllmSweep",
        schema=GET_VLLM_SWEEP_EXAMPLE_CONFIG_SCHEMA,
        handler=get_vllm_sweep_example_config,
        description="Return example grid and cascade vLLM sweep specs.",
    )
    ctx.register_tool(
        name="plan_vllm_sweep",
        toolset="vllmSweep",
        schema=PLAN_VLLM_SWEEP_SCHEMA,
        handler=plan_vllm_sweep,
        description="Dry-run and validate a vLLM sweep without executing it.",
    )
    ctx.register_tool(
        name="start_vllm_sweep",
        toolset="vllmSweep",
        schema=START_VLLM_SWEEP_SCHEMA,
        handler=start_vllm_sweep,
        description="Start a container-executed vLLM sweep workflow.",
    )
    ctx.register_tool(
        name="poll_vllm_sweep",
        toolset="vllmSweep",
        schema=POLL_VLLM_SWEEP_SCHEMA,
        handler=poll_vllm_sweep,
        description="Poll a vLLM sweep status file and active container processes.",
    )
    ctx.register_tool(
        name="summarize_vllm_sweep",
        toolset="vllmSweep",
        schema=SUMMARIZE_VLLM_SWEEP_SCHEMA,
        handler=summarize_vllm_sweep,
        description="Summarize and rank vLLM sweep results.",
    )
    ctx.register_tool(
        name="stop_vllm_sweep",
        toolset="vllmSweep",
        schema=STOP_VLLM_SWEEP_SCHEMA,
        handler=stop_vllm_sweep,
        description="Stop a running vLLM sweep after user confirmation.",
    )
