from .schema import (
    CHECK_TRACELENS_CONTAINER_DEPS_SCHEMA,
    GET_TRACELENS_ANALYSIS_EXAMPLE_CONFIG_SCHEMA,
    INSTALL_TRACELENS_CONTAINER_DEPS_SCHEMA,
    POLL_TRACELENS_HARDWARE_BENCHMARK_SCHEMA,
    POLL_TRACELENS_ANALYSIS_SCHEMA,
    POLL_TRACELENS_CLI_JOB_SCHEMA,
    POLL_TRACELENS_CONTAINER_DEPS_INSTALL_SCHEMA,
    POLL_TRACELENS_TRACE_MERGE_SCHEMA,
    READ_TRACELENS_ANALYSIS_MD_SCHEMA,
    RECOMMEND_TRACELENS_ANALYSIS_CONFIG_SCHEMA,
    RUN_TRACELENS_HARDWARE_BENCHMARK_SCHEMA,
    RUN_TRACELENS_ANALYSIS_SCHEMA,
    RUN_TRACELENS_COMPARE_REPORTS_SCHEMA,
    RUN_TRACELENS_MULTI_RANK_COLLECTIVE_REPORT_SCHEMA,
    RUN_TRACELENS_PERF_REPORT_SCHEMA,
    RUN_TRACELENS_TRACE_MERGE_SCHEMA,
)
from .tool import (
    check_tracelens_container_deps,
    get_tracelens_analysis_example_config,
    install_tracelens_container_deps,
    poll_tracelens_cli_job,
    poll_tracelens_container_deps_install,
    poll_tracelens_hardware_benchmark,
    poll_tracelens_analysis,
    poll_tracelens_trace_merge,
    read_tracelens_analysis_md,
    recommend_tracelens_analysis_config,
    run_tracelens_hardware_benchmark,
    run_tracelens_analysis,
    run_tracelens_compare_reports,
    run_tracelens_multi_rank_collective_report,
    run_tracelens_perf_report,
    run_tracelens_trace_merge,
)


def register(ctx):
    ctx.register_tool(
        name="get_tracelens_analysis_example_config",
        toolset="traceLens",
        schema=GET_TRACELENS_ANALYSIS_EXAMPLE_CONFIG_SCHEMA,
        handler=get_tracelens_analysis_example_config,
        description="Return example parameters for TraceLens Agent Analysis.",
    )

    ctx.register_tool(
        name="recommend_tracelens_analysis_config",
        toolset="traceLens",
        schema=RECOMMEND_TRACELENS_ANALYSIS_CONFIG_SCHEMA,
        handler=recommend_tracelens_analysis_config,
        description=(
            "Recommend TraceLens analysis parameters from profiling payloads before "
            "asking the user to confirm analysis."
        ),
    )

    ctx.register_tool(
        name="check_tracelens_container_deps",
        toolset="traceLens",
        schema=CHECK_TRACELENS_CONTAINER_DEPS_SCHEMA,
        handler=check_tracelens_container_deps,
        description="Check TraceLens hardware benchmark dependencies inside a Docker container.",
    )

    ctx.register_tool(
        name="install_tracelens_container_deps",
        toolset="traceLens",
        schema=INSTALL_TRACELENS_CONTAINER_DEPS_SCHEMA,
        handler=install_tracelens_container_deps,
        description="Install TraceLens dependencies inside a Docker container after confirmation.",
    )

    ctx.register_tool(
        name="poll_tracelens_container_deps_install",
        toolset="traceLens",
        schema=POLL_TRACELENS_CONTAINER_DEPS_INSTALL_SCHEMA,
        handler=poll_tracelens_container_deps_install,
        description="Poll TraceLens container dependency installation status.",
    )

    ctx.register_tool(
        name="run_tracelens_analysis",
        toolset="traceLens",
        schema=RUN_TRACELENS_ANALYSIS_SCHEMA,
        handler=run_tracelens_analysis,
        description=(
            "Run TraceLens Agent Analysis with Hermes CLI in a background process "
            "to generate analysis.md from profiler traces."
        ),
    )

    ctx.register_tool(
        name="run_tracelens_trace_merge",
        toolset="traceLens",
        schema=RUN_TRACELENS_TRACE_MERGE_SCHEMA,
        handler=run_tracelens_trace_merge,
        description=(
            "Run TraceLens profiling trace merge in the background for multi-rank "
            "trace fusion or graph replay + capture merge."
        ),
    )

    ctx.register_tool(
        name="run_tracelens_perf_report",
        toolset="traceLens",
        schema=RUN_TRACELENS_PERF_REPORT_SCHEMA,
        handler=run_tracelens_perf_report,
        description=(
            "Generate TraceLens Trace2Tree/TreePerf/NN module/roofline CSV and XLSX reports."
        ),
    )

    ctx.register_tool(
        name="run_tracelens_multi_rank_collective_report",
        toolset="traceLens",
        schema=RUN_TRACELENS_MULTI_RANK_COLLECTIVE_REPORT_SCHEMA,
        handler=run_tracelens_multi_rank_collective_report,
        description="Generate TraceLens multi-rank NCCL/RCCL collective reports.",
    )

    ctx.register_tool(
        name="run_tracelens_compare_reports",
        toolset="traceLens",
        schema=RUN_TRACELENS_COMPARE_REPORTS_SCHEMA,
        handler=run_tracelens_compare_reports,
        description="Compare TraceLens report files or CSV directories.",
    )

    ctx.register_tool(
        name="poll_tracelens_cli_job",
        toolset="traceLens",
        schema=POLL_TRACELENS_CLI_JOB_SCHEMA,
        handler=poll_tracelens_cli_job,
        description="Poll TraceLens CLI report job status.",
    )

    ctx.register_tool(
        name="poll_tracelens_trace_merge",
        toolset="traceLens",
        schema=POLL_TRACELENS_TRACE_MERGE_SCHEMA,
        handler=poll_tracelens_trace_merge,
        description="Poll TraceLens trace merge status.",
    )

    ctx.register_tool(
        name="run_tracelens_hardware_benchmark",
        toolset="traceLens",
        schema=RUN_TRACELENS_HARDWARE_BENCHMARK_SCHEMA,
        handler=run_tracelens_hardware_benchmark,
        description=(
            "Run TraceLens GPU microbenchmark in the background to generate a "
            "hardware baseline arch JSON for roofline analysis."
        ),
    )

    ctx.register_tool(
        name="poll_tracelens_hardware_benchmark",
        toolset="traceLens",
        schema=POLL_TRACELENS_HARDWARE_BENCHMARK_SCHEMA,
        handler=poll_tracelens_hardware_benchmark,
        description="Poll TraceLens hardware microbenchmark status.",
    )

    ctx.register_tool(
        name="poll_tracelens_analysis",
        toolset="traceLens",
        schema=POLL_TRACELENS_ANALYSIS_SCHEMA,
        handler=poll_tracelens_analysis,
        description="Poll TraceLens analysis status.",
    )

    ctx.register_tool(
        name="read_tracelens_analysis_md",
        toolset="traceLens",
        schema=READ_TRACELENS_ANALYSIS_MD_SCHEMA,
        handler=read_tracelens_analysis_md,
        description="Read generated TraceLens analysis.md.",
    )
