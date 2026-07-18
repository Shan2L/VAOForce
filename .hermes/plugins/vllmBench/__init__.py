import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parents[3]
for path in (PLUGIN_ROOT, APP_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from .schema import (
    BENCH_SERVE_VLLM_SCHEMA,
    CONVERT_BENCH_LOG_TO_MARKDOWN_TABLE_SCHEMA,
    GET_VLLM_BENCH_EXAMPLE_CONFIG_SCHEMA,
    POLL_VLLM_JOB_SCHEMA,
)
from .tool import (
    bench_serve_vllm_tool,
    convert_bench_log_to_markdown_table,
    get_vllm_bench_example_config,
    poll_vllm_job,
)


def register(ctx):
    ctx.register_tool(
        name="get_vllm_bench_example_config",
        toolset="vllmBench",
        schema=GET_VLLM_BENCH_EXAMPLE_CONFIG_SCHEMA,
        handler=get_vllm_bench_example_config,
        description=(
            "Return an example config showing valid model_cfg, serve_cfg, "
            "profiler_cfg, and bench_cfg shapes for vLLM benchmarking."
        ),
    )

    ctx.register_tool(
        name="bench_serve_vllm",
        toolset="vllmBench",
        schema=BENCH_SERVE_VLLM_SCHEMA,
        handler=bench_serve_vllm_tool,
        description=(
            "Start vLLM serve+benchmark workflow in a separate Python process. "
            "Return immediately with workflow_pid and status_file."
        ),
    )

    ctx.register_tool(
        name="poll_vllm_job",
        toolset="vllmBench",
        schema=POLL_VLLM_JOB_SCHEMA,
        handler=poll_vllm_job,
        description="Poll a vLLM workflow status file or container PID/log.",
    )

    ctx.register_tool(
        name="convert_bench_log_to_markdown_table",
        toolset="vllmBench",
        schema=CONVERT_BENCH_LOG_TO_MARKDOWN_TABLE_SCHEMA,
        handler=convert_bench_log_to_markdown_table,
        description="Convert vLLM benchmark log metrics into a Markdown table.",
    )
