SWEEP_SPEC_SCHEMA = {
    "type": "object",
    "description": (
        "vLLM sweep specification. fixed is the base layer; workloads and sweep/stages "
        "override it. serve_cfg and bench_cfg use vLLM CLI flags as keys."
    ),
    "additionalProperties": True,
}


GET_VLLM_SWEEP_EXAMPLE_CONFIG_SCHEMA = {
    "name": "get_vllm_sweep_example_config",
    "description": (
        "Return example configs for grid and cascade vLLM parameter sweeps. "
        "Call this before planning/running if the user has not provided an exact spec."
    ),
    "parameters": {"type": "object", "properties": {}},
}


PLAN_VLLM_SWEEP_SCHEMA = {
    "name": "plan_vllm_sweep",
    "description": (
        "Dry-run a vLLM sweep spec. Expands fixed/workloads/sweep or cascade stages, "
        "validates CLI flag configs, and returns case counts plus key diffs without "
        "running vLLM."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "spec": SWEEP_SPEC_SCHEMA,
            "max_preview_cases": {
                "type": "integer",
                "description": "Maximum expanded cases to include in the preview.",
                "default": 20,
            },
        },
        "required": ["spec"],
    },
}


START_VLLM_SWEEP_SCHEMA = {
    "name": "start_vllm_sweep",
    "description": (
        "Start a vLLM parameter sweep as a background Hermes workflow. The workflow "
        "executes vLLM serve and vLLM bench serve inside the target Docker container, "
        "one case at a time, and returns immediately with sweep_id/status_file."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "spec": SWEEP_SPEC_SCHEMA,
            "confirmed": {
                "type": "boolean",
                "description": "Must be true only after the user confirms the full expanded sweep plan.",
            },
            "confirmation_summary": {
                "type": "string",
                "description": "Complete sweep parameter summary confirmed by the user.",
            },
        },
        "required": ["spec", "confirmed", "confirmation_summary"],
    },
}


POLL_VLLM_SWEEP_SCHEMA = {
    "name": "poll_vllm_sweep",
    "description": (
        "Poll a vLLM sweep status file. Returns current stage/case, completed/failed "
        "counts, best-so-far, active process status, and log tail."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "status_file": {
                "type": "string",
                "description": "Sweep status JSON file returned by start_vllm_sweep.",
            },
            "tail_lines": {
                "type": "integer",
                "description": "Number of active benchmark log lines to return.",
                "default": 80,
            },
        },
        "required": ["status_file"],
    },
}


SUMMARIZE_VLLM_SWEEP_SCHEMA = {
    "name": "summarize_vllm_sweep",
    "description": (
        "Summarize completed or partial vLLM sweep results. Computes objective ranking, "
        "Pareto candidates, failure groups, and next-round tuning suggestions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "status_file": {
                "type": "string",
                "description": "Sweep status JSON file returned by start_vllm_sweep.",
            },
            "result_dir": {
                "type": "string",
                "description": "Optional sweep result directory containing results.jsonl.",
            },
            "top_k": {
                "type": "integer",
                "description": "Number of ranked cases to include.",
                "default": 5,
            },
        },
        "required": [],
    },
}


STOP_VLLM_SWEEP_SCHEMA = {
    "name": "stop_vllm_sweep",
    "description": (
        "Request a running vLLM sweep to stop and terminate any active vLLM serve/bench "
        "process tree inside the Docker container. Requires explicit confirmation."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "status_file": {
                "type": "string",
                "description": "Sweep status JSON file returned by start_vllm_sweep.",
            },
            "timeout_seconds": {
                "type": "integer",
                "description": "Seconds to wait after SIGTERM before SIGKILL.",
                "default": 8,
            },
            "confirmed": {
                "type": "boolean",
                "description": "Must be true only after user confirmation.",
            },
            "confirmation_summary": {
                "type": "string",
                "description": "Complete stop request summary confirmed by the user.",
            },
        },
        "required": ["status_file", "confirmed", "confirmation_summary"],
    },
}
