GET_MODEL_SIM_EXAMPLE_CONFIG_SCHEMA = {
    "name": "get_model_sim_example_config",
    "description": (
        "Return example configs for extracting model performance features, recording "
        "optimization cases, comparing similarity, and ranking reusable cases."
    ),
    "parameters": {"type": "object", "properties": {}, "required": []},
}


EXTRACT_MODEL_STATIC_FEATURES_SCHEMA = {
    "name": "extract_model_static_features",
    "description": (
        "Extract static vLLM performance-similarity features from a HuggingFace "
        "config.json, model directory, or inline config object. This is read-only."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "model_id": {
                "type": "string",
                "description": "HuggingFace model id, e.g. Qwen/Qwen3-32B.",
            },
            "hf_model_id": {"type": "string", "description": "Alias for model_id."},
            "huggingface_model_id": {
                "type": "string",
                "description": "Alias for model_id.",
            },
            "model_path": {
                "type": "string",
                "description": "Host model directory containing config.json and optional quantization config files.",
            },
            "config_path": {
                "type": "string",
                "description": "Host path to config.json.",
            },
            "config": {"type": "object", "additionalProperties": True},
            "quant_config_path": {
                "type": "string",
                "description": "Optional host path to quantization_config.json or similar metadata.",
            },
            "quant_config": {"type": "object", "additionalProperties": True},
            "persist": {
                "type": "boolean",
                "default": True,
                "description": "Set false for simple/static-only screening when the extracted features should not be stored.",
            },
            "notes": {"type": "string"},
        },
        "required": [],
    },
}


EXTRACT_TORCH_TRACE_FEATURES_SCHEMA = {
    "name": "extract_torch_trace_features",
    "description": (
        "Extract a runtime operator-mix fingerprint from a torch profiler trace "
        "(.json or .json.gz) for modelSim similarity."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "trace_id": {"type": "string"},
            "model_id": {
                "type": "string",
                "description": "HuggingFace model id, e.g. Qwen/Qwen3-32B.",
            },
            "hf_model_id": {"type": "string", "description": "Alias for model_id."},
            "huggingface_model_id": {
                "type": "string",
                "description": "Alias for model_id.",
            },
            "trace_path": {"type": "string"},
            "workload": {"type": "object", "additionalProperties": True},
            "top_k": {"type": "integer", "default": 20},
            "notes": {"type": "string"},
        },
        "required": ["trace_path"],
    },
}


EXTRACT_GRAPH_FEATURES_SCHEMA = {
    "name": "extract_graph_features",
    "description": (
        "Extract medium-cost graph/static-analysis performance features for modelSim: "
        "operator mix, arithmetic intensity, communication pattern, and control-flow complexity."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "graph_id": {"type": "string"},
            "model_id": {
                "type": "string",
                "description": "HuggingFace model id, e.g. Qwen/Qwen3-32B.",
            },
            "hf_model_id": {"type": "string", "description": "Alias for model_id."},
            "huggingface_model_id": {
                "type": "string",
                "description": "Alias for model_id.",
            },
            "graph_path": {
                "type": "string",
                "description": "Optional JSON graph file containing operators/nodes/ops.",
            },
            "operators": {
                "type": "array",
                "items": {"type": "object"},
                "description": "Operator specs with name/group/count/flops/bytes/communication_type/dynamic_shape.",
            },
            "model_path": {"type": "string"},
            "config_path": {"type": "string"},
            "config": {"type": "object", "additionalProperties": True},
            "quant_config": {"type": "object", "additionalProperties": True},
            "communication": {"type": "object", "additionalProperties": True},
            "control_flow": {"type": "object", "additionalProperties": True},
            "notes": {"type": "string"},
        },
        "required": [],
    },
}


EXTRACT_PERF_CURVE_FEATURES_SCHEMA = {
    "name": "extract_perf_curve_features",
    "description": (
        "Extract best point and knee-point performance-curve features from sweep "
        "or benchmark result rows for modelSim similarity. For precise vLLM serving "
        "comparisons, prefer bench_cfg.--max-concurrency curves using primary values "
        "[32, 64, 128, 256]; use 1/2/4/8/16 only as auxiliary low-load context unless "
        "the user explicitly targets low-concurrency latency."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "curve_id": {"type": "string"},
            "model_id": {
                "type": "string",
                "description": "HuggingFace model id, e.g. Qwen/Qwen3-32B.",
            },
            "hf_model_id": {"type": "string", "description": "Alias for model_id."},
            "huggingface_model_id": {
                "type": "string",
                "description": "Alias for model_id.",
            },
            "source_path": {
                "type": "string",
                "description": "Optional JSON/JSONL/CSV result file.",
            },
            "result_path": {"type": "string", "description": "Alias for source_path."},
            "rows": {"type": "array", "items": {"type": "object"}},
            "parameter": {
                "type": "string",
                "description": "Parameter path to compare, e.g. serve_cfg.--max-num-batched-tokens.",
            },
            "metric": {"type": "string", "default": "output_token_throughput"},
            "objective": {
                "type": "string",
                "enum": ["maximize", "minimize"],
                "default": "maximize",
            },
            "workload": {"type": "object", "additionalProperties": True},
            "knee_min_relative_gain": {"type": "number", "default": 0.03},
            "notes": {"type": "string"},
        },
        "required": ["parameter"],
    },
}


COMPARE_MODEL_SIM_SCHEMA = {
    "name": "compare_model_sim",
    "description": (
        "Compare two model performance feature objects or stored model feature ids "
        "and return a 0-1 vLLM serving performance similarity score."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "comparison_level": {
                "type": "string",
                "enum": ["simple", "medium", "precise"],
                "default": "precise",
                "description": "simple compares static only; medium uses static plus trace; precise uses static plus trace plus runtime curves.",
            },
            "left_features": {"type": "object", "additionalProperties": True},
            "right_features": {"type": "object", "additionalProperties": True},
            "left_graph_features": {"type": "object", "additionalProperties": True},
            "right_graph_features": {"type": "object", "additionalProperties": True},
            "left_trace_features": {"type": "object", "additionalProperties": True},
            "right_trace_features": {"type": "object", "additionalProperties": True},
            "left_runtime_features": {"type": "object", "additionalProperties": True},
            "right_runtime_features": {"type": "object", "additionalProperties": True},
            "left_curve_features": {"type": "object", "additionalProperties": True},
            "right_curve_features": {"type": "object", "additionalProperties": True},
            "left_model_id": {"type": "string"},
            "right_model_id": {"type": "string"},
            "weights": {
                "type": "object",
                "additionalProperties": True,
                "description": "Optional composite weight override. Defaults depend on comparison_level; graph only participates when explicitly weighted.",
            },
            "static_weights": {
                "type": "object",
                "additionalProperties": True,
                "description": "Optional weights for static sub-dimensions such as architecture, scale, moe.",
            },
        },
        "required": [],
    },
}


RECORD_OPTIMIZATION_CASE_SCHEMA = {
    "name": "record_optimization_case",
    "description": (
        "Record a structured model performance optimization case in the modelSim "
        "SQLite database. A case stores before/action/after data for future reuse."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "case_id": {
                "type": "string",
                "description": "Optional stable id. Generated when omitted.",
            },
            "title": {"type": "string"},
            "project_uuid": {"type": "string"},
            "project_code": {"type": "string"},
            "experience_ids": {"type": "array", "items": {"type": "string"}},
            "model_id": {
                "type": "string",
                "description": "HuggingFace model id, e.g. Qwen/Qwen3-32B.",
            },
            "hf_model_id": {"type": "string", "description": "Alias for model_id."},
            "huggingface_model_id": {
                "type": "string",
                "description": "Alias for model_id.",
            },
            "model_features": {"type": "object", "additionalProperties": True},
            "graph_features": {"type": "object", "additionalProperties": True},
            "trace_features": {"type": "object", "additionalProperties": True},
            "runtime_features": {"type": "object", "additionalProperties": True},
            "perf_curve_features": {"type": "object", "additionalProperties": True},
            "curve_features": {"type": "object", "additionalProperties": True},
            "before": {
                "type": "object",
                "description": "Baseline state: hardware, framework, workload, serve params, and metrics.",
                "additionalProperties": True,
            },
            "action": {
                "type": "object",
                "description": "Tuning strategy, sweep space, changed params, candidate changes, and failures.",
                "additionalProperties": True,
            },
            "after": {
                "type": "object",
                "description": "Final params, final metrics, improvements, residual bottlenecks, and validation scope.",
                "additionalProperties": True,
            },
            "artifacts": {"type": "array", "items": {"type": "object"}, "default": []},
            "notes": {"type": "string"},
        },
        "required": ["model_id", "before", "action", "after"],
    },
}


RANK_REUSABLE_CASES_SCHEMA = {
    "name": "rank_reusable_cases",
    "description": (
        "Rank stored optimization cases by performance similarity to the current model "
        "and workload, and recommend seed configs plus validation plans."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "comparison_level": {
                "type": "string",
                "enum": ["simple", "medium", "precise"],
                "default": "precise",
                "description": "simple ranks by static only; medium uses static plus trace; precise uses static plus trace plus runtime curves.",
            },
            "current_features": {"type": "object", "additionalProperties": True},
            "current_graph_features": {"type": "object", "additionalProperties": True},
            "current_trace_features": {"type": "object", "additionalProperties": True},
            "current_runtime_features": {
                "type": "object",
                "additionalProperties": True,
            },
            "current_perf_curve_features": {
                "type": "object",
                "additionalProperties": True,
            },
            "current_curve_features": {"type": "object", "additionalProperties": True},
            "current_model_id": {"type": "string"},
            "workload": {"type": "object", "additionalProperties": True},
            "limit": {"type": "integer", "default": 5},
            "min_similarity": {"type": "number", "default": 0.0},
            "weights": {
                "type": "object",
                "additionalProperties": True,
                "description": "Optional composite weight override. Defaults depend on comparison_level; graph only participates when explicitly weighted.",
            },
            "static_weights": {"type": "object", "additionalProperties": True},
        },
        "required": [],
    },
}


GET_OPTIMIZATION_CASE_SCHEMA = {
    "name": "get_optimization_case",
    "description": "Read a stored modelSim optimization case by case_id.",
    "parameters": {
        "type": "object",
        "properties": {"case_id": {"type": "string"}},
        "required": ["case_id"],
    },
}
