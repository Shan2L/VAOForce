import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parents[3]
for path in (PLUGIN_ROOT, APP_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from .schema import (
    COLLECT_ROCPROF_ATT_SCHEMA,
    COLLECT_ROCPROF_PMC_SCHEMA,
    COLLECT_ROCPROF_PC_SAMPLING_SCHEMA,
    LIST_ROCPROF_PMC_COUNTERS_SCHEMA,
    LIST_ROCPROF_PC_SAMPLING_SCHEMA,
    SWEEP_ROCPROF_ATT_SCHEMA,
)
from .tool import (
    collect_rocprof_att,
    collect_rocprof_pmc,
    collect_rocprof_pc_sampling,
    list_rocprof_pmc_counters,
    list_rocprof_pc_sampling,
    sweep_rocprof_att,
)


def register(ctx):
    ctx.register_tool(
        name="list_rocprof_pmc_counters",
        toolset="rocProf",
        schema=LIST_ROCPROF_PMC_COUNTERS_SCHEMA,
        handler=list_rocprof_pmc_counters,
        description="Query rocprofv3-avail for available PMC counters and support checks.",
    )
    ctx.register_tool(
        name="collect_rocprof_pmc",
        toolset="rocProf",
        schema=COLLECT_ROCPROF_PMC_SCHEMA,
        handler=collect_rocprof_pmc,
        description="Collect selected PMC counters for a focused single-op command.",
    )
    ctx.register_tool(
        name="list_rocprof_pc_sampling",
        toolset="rocProf",
        schema=LIST_ROCPROF_PC_SAMPLING_SCHEMA,
        handler=list_rocprof_pc_sampling,
        description="Query rocprofv3 PC sampling configurations for available GPUs.",
    )
    ctx.register_tool(
        name="collect_rocprof_pc_sampling",
        toolset="rocProf",
        schema=COLLECT_ROCPROF_PC_SAMPLING_SCHEMA,
        handler=collect_rocprof_pc_sampling,
        description="Collect focused PC sampling data for a single-op command.",
    )
    ctx.register_tool(
        name="collect_rocprof_att",
        toolset="rocProf",
        schema=COLLECT_ROCPROF_ATT_SCHEMA,
        handler=collect_rocprof_att,
        description="Collect one focused rocprofv3 ATT/thread trace.",
    )
    ctx.register_tool(
        name="sweep_rocprof_att",
        toolset="rocProf",
        schema=SWEEP_ROCPROF_ATT_SCHEMA,
        handler=sweep_rocprof_att,
        description="Sweep ATT target CUs and summarize instruction-trace outputs.",
    )
