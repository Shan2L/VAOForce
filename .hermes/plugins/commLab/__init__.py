from .schema import (
    BENCH_COLLECTIVE_SCHEMA,
    CREATE_COLLECTIVE_REPLAY_WORKSPACE_SCHEMA,
    GET_COMMLAB_EXAMPLE_CONFIG_SCHEMA,
    RECORD_COMM_HARDWARE_BASELINE_SCHEMA,
    SUMMARIZE_COLLECTIVE_REPORT_SCHEMA,
)
from .tool import (
    bench_collective,
    create_collective_replay_workspace,
    get_commlab_example_config,
    record_comm_hardware_baseline,
    summarize_collective_report,
)


def register(ctx):
    ctx.register_tool(
        name="get_commlab_example_config",
        toolset="commLab",
        schema=GET_COMMLAB_EXAMPLE_CONFIG_SCHEMA,
        handler=get_commlab_example_config,
        description="Return example communication analysis, benchmark, baseline, and replay configs.",
    )
    ctx.register_tool(
        name="summarize_collective_report",
        toolset="commLab",
        schema=SUMMARIZE_COLLECTIVE_REPORT_SCHEMA,
        handler=summarize_collective_report,
        description="Summarize collective reports and rank communication bottlenecks.",
    )
    ctx.register_tool(
        name="bench_collective",
        toolset="commLab",
        schema=BENCH_COLLECTIVE_SCHEMA,
        handler=bench_collective,
        description="Run a torch.distributed/RCCL collective benchmark.",
    )
    ctx.register_tool(
        name="record_comm_hardware_baseline",
        toolset="commLab",
        schema=RECORD_COMM_HARDWARE_BASELINE_SCHEMA,
        handler=record_comm_hardware_baseline,
        description="Record GPU topology and communication hardware baseline JSON.",
    )
    ctx.register_tool(
        name="create_collective_replay_workspace",
        toolset="commLab",
        schema=CREATE_COLLECTIVE_REPLAY_WORKSPACE_SCHEMA,
        handler=create_collective_replay_workspace,
        description="Create a multi-rank collective replay workspace.",
    )
