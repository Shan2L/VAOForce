import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parents[3]
for path in (PLUGIN_ROOT, APP_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from .schema import (
    BENCH_VLLM_LATENCY_SCHEMA,
    BENCH_VLLM_THROUGHPUT_SCHEMA,
    BENCH_SERVE_VLLM_SCHEMA,
    CONVERT_BENCH_LOG_TO_MARKDOWN_TABLE_SCHEMA,
    GET_BENCH_SERVE_EXAMPLE_CONFIG_SCHEMA,
    GET_VLLM_BENCHMARK_EXAMPLE_CONFIG_SCHEMA,
    POLL_VLLM_JOB_SCHEMA,
    STOP_VLLM_SERVE_SCHEMA,
)
from .tool import (
    bench_vllm_latency,
    bench_vllm_throughput,
    bench_serve_vllm_tool,
    convert_bench_log_to_markdown_table,
    get_bench_serve_example_config,
    get_vllm_benchmark_example_config,
    poll_vllm_job,
    stop_vllm_serve_tool,
)


def register(ctx):
    ctx.register_tool(
        name="get_bench_serve_example_config",
        toolset="vllmBench",
        schema=GET_BENCH_SERVE_EXAMPLE_CONFIG_SCHEMA,
        handler=get_bench_serve_example_config,
        description=(
            "Return an example config showing valid serve_cfg and bench_cfg "
            "shapes for the bench_serve_vllm workflow."
        ),
    )
    ctx.register_tool(
        name="get_vllm_benchmark_example_config",
        toolset="vllmBench",
        schema=GET_VLLM_BENCHMARK_EXAMPLE_CONFIG_SCHEMA,
        handler=get_vllm_benchmark_example_config,
        description="Return example configs for vLLM throughput and latency benchmarks.",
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
        name="bench_vllm_throughput",
        toolset="vllmBench",
        schema=BENCH_VLLM_THROUGHPUT_SCHEMA,
        handler=bench_vllm_throughput,
        description="Run vllm bench throughput in an existing container.",
    )
    ctx.register_tool(
        name="bench_vllm_latency",
        toolset="vllmBench",
        schema=BENCH_VLLM_LATENCY_SCHEMA,
        handler=bench_vllm_latency,
        description="Run vllm bench latency in an existing container.",
    )

    ctx.register_tool(
        name="poll_vllm_job",
        toolset="vllmBench",
        schema=POLL_VLLM_JOB_SCHEMA,
        handler=poll_vllm_job,
        description="Poll a vLLM workflow status file or container PID/log.",
    )

    ctx.register_tool(
        name="stop_vllm_serve",
        toolset="vllmBench",
        schema=STOP_VLLM_SERVE_SCHEMA,
        handler=stop_vllm_serve_tool,
        description="Stop a vLLM serve process by PID after user confirmation.",
    )

    ctx.register_tool(
        name="convert_bench_log_to_markdown_table",
        toolset="vllmBench",
        schema=CONVERT_BENCH_LOG_TO_MARKDOWN_TABLE_SCHEMA,
        handler=convert_bench_log_to_markdown_table,
        description="Convert vLLM benchmark log metrics into a Markdown table.",
    )
