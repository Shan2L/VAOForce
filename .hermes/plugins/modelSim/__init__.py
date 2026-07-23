import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parents[3]
for path in (PLUGIN_ROOT, APP_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from .schema import (
    COMPARE_MODEL_SIM_SCHEMA,
    EXTRACT_GRAPH_FEATURES_SCHEMA,
    EXTRACT_PERF_CURVE_FEATURES_SCHEMA,
    EXTRACT_MODEL_STATIC_FEATURES_SCHEMA,
    EXTRACT_TORCH_TRACE_FEATURES_SCHEMA,
    GET_MODEL_SIM_EXAMPLE_CONFIG_SCHEMA,
    GET_OPTIMIZATION_CASE_SCHEMA,
    RANK_REUSABLE_CASES_SCHEMA,
    RECORD_OPTIMIZATION_CASE_SCHEMA,
)
from .tool import (
    compare_model_sim,
    extract_graph_features,
    extract_perf_curve_features,
    extract_model_static_features,
    extract_torch_trace_features,
    get_model_sim_example_config,
    get_optimization_case,
    rank_reusable_cases,
    record_optimization_case,
)


def register(ctx):
    ctx.register_tool(
        name="get_model_sim_example_config",
        toolset="modelSim",
        schema=GET_MODEL_SIM_EXAMPLE_CONFIG_SCHEMA,
        handler=get_model_sim_example_config,
        description="Return example modelSim feature extraction, case recording, and reuse-ranking configs.",
    )
    ctx.register_tool(
        name="extract_model_static_features",
        toolset="modelSim",
        schema=EXTRACT_MODEL_STATIC_FEATURES_SCHEMA,
        handler=extract_model_static_features,
        description="Extract static model performance features from HF config metadata.",
    )
    ctx.register_tool(
        name="extract_graph_features",
        toolset="modelSim",
        schema=EXTRACT_GRAPH_FEATURES_SCHEMA,
        handler=extract_graph_features,
        description="Extract graph-level operator mix, intensity, communication, and control-flow features.",
    )
    ctx.register_tool(
        name="extract_torch_trace_features",
        toolset="modelSim",
        schema=EXTRACT_TORCH_TRACE_FEATURES_SCHEMA,
        handler=extract_torch_trace_features,
        description="Extract runtime operator-mix features from a torch profiler trace.",
    )
    ctx.register_tool(
        name="extract_perf_curve_features",
        toolset="modelSim",
        schema=EXTRACT_PERF_CURVE_FEATURES_SCHEMA,
        handler=extract_perf_curve_features,
        description="Extract performance knee/best-point features from sweep results.",
    )
    ctx.register_tool(
        name="compare_model_sim",
        toolset="modelSim",
        schema=COMPARE_MODEL_SIM_SCHEMA,
        handler=compare_model_sim,
        description="Compare two models by vLLM serving performance similarity.",
    )
    ctx.register_tool(
        name="record_optimization_case",
        toolset="modelSim",
        schema=RECORD_OPTIMIZATION_CASE_SCHEMA,
        handler=record_optimization_case,
        description="Record before/action/after model serving optimization cases in SQLite.",
    )
    ctx.register_tool(
        name="rank_reusable_cases",
        toolset="modelSim",
        schema=RANK_REUSABLE_CASES_SCHEMA,
        handler=rank_reusable_cases,
        description="Rank stored optimization cases for cross-model tuning reuse.",
    )
    ctx.register_tool(
        name="get_optimization_case",
        toolset="modelSim",
        schema=GET_OPTIMIZATION_CASE_SCHEMA,
        handler=get_optimization_case,
        description="Read a stored modelSim optimization case.",
    )
