GET_VLLM_BENCH_EXAMPLE_CONFIG_SCHEMA = {
    "name": "get_vllm_bench_example_config",
    "description": (
        "Return the example vLLM benchmark config showing the expected model_cfg, "
        "serve_cfg, profiler_cfg, and bench_cfg JSON object format. Call this before "
        "bench_serve_vllm if the user has not provided exact cfg objects. Numeric "
        "values in cfg objects should be JSON numbers, not strings."
    ),
    "parameters": {"type": "object", "properties": {}},
}


BENCH_SERVE_VLLM_SCHEMA = {
    "name": "bench_serve_vllm",
    "description": (
        "Start a complete vLLM serve+benchmark workflow in a separate Python process. "
        "The tool returns immediately with workflow_pid and status_file. The child "
        "process starts vLLM serve, waits for readiness, starts benchmark, and writes "
        "progress to status_file. For serve_cfg and bench_cfg, use JSON objects "
        "whose keys are CLI flags like '--host', '--trust-remote-code', '-tp'. "
        "Use null for boolean flags. Numeric values must be JSON numbers (int or float), "
        "not strings. If unsure, call get_vllm_bench_example_config first."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {
                "type": "string",
                "description": "Exact Docker container name where vLLM should run.",
            },
            "model_name": {
                "type": "string",
                "description": "Model directory/name under model_path.",
            },
            "model_path": {
                "type": "string",
                "description": "Base path inside the container that contains the model directory.",
            },
            "serve_port": {
                "type": "integer",
                "description": "Port where vLLM serve is or will be listening.",
                "default": 8080,
            },
            "log_dir": {
                "type": "string",
                "description": "Container path for logs. Defaults to /app/VAF/workdir.",
                "default": "/app/VAF/workdir",
            },
            "serve_cfg": {
                "type": "object",
                "description": "vLLM serve CLI flags as key/value pairs. Keys must start with '-' or '--'. Use null for boolean flags. Numeric values must be JSON numbers, not strings. Example: {'--host': '0.0.0.0', '--trust-remote-code': null, '-tp': 2, '--gpu-memory-utilization': 0.9}.",
                "propertyNames": {"pattern": "^-{1,2}[A-Za-z0-9][A-Za-z0-9_-]*$"},
                "additionalProperties": True,
            },
            "bench_cfg": {
                "type": "object",
                "description": "vLLM benchmark CLI flags as key/value pairs. Keys must start with '-' or '--'. Use null for boolean flags. Numeric values must be JSON numbers, not strings. Example: {'--backend': 'vllm', '--dataset-name': 'random', '--random-input-len': 2048, '--ignore-eos': null}.",
                "propertyNames": {"pattern": "^-{1,2}[A-Za-z0-9][A-Za-z0-9_-]*$"},
                "additionalProperties": True,
            },
            "ready_timeout": {
                "type": "integer",
                "description": "Maximum seconds for the background workflow to wait for serve readiness.",
                "default": 1800,
            },
            "confirmed": {
                "type": "boolean",
                "description": "Must be true only after the user confirms the complete parameters.",
            },
            "confirmation_summary": {
                "type": "string",
                "description": "Complete parameter summary confirmed by the user.",
            },
        },
        "required": [
            "container_name",
            "model_name",
            "model_path",
            "serve_port",
            "log_dir",
            "confirmed",
            "confirmation_summary",
        ],
    },
}


POLL_VLLM_JOB_SCHEMA = {
    "name": "poll_vllm_job",
    "description": (
        "Poll a vLLM workflow status_file, or poll a container process by "
        "container_name, pid, and optional log_file."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "status_file": {
                "type": "string",
                "description": "Workflow status JSON file returned by bench_serve_vllm.",
            },
            "container_name": {
                "type": "string",
                "description": "Exact Docker container name where the process is running.",
            },
            "pid": {
                "type": ["string", "integer"],
                "description": "Container PID to poll.",
            },
            "log_file": {
                "type": "string",
                "description": "Optional container log file path to tail.",
            },
            "tail_lines": {
                "type": "integer",
                "description": "Number of log lines to return.",
                "default": 40,
            },
        },
        "required": [],
    },
}


CONVERT_BENCH_LOG_TO_MARKDOWN_TABLE_SCHEMA = {
    "name": "convert_bench_log_to_markdown_table",
    "description": (
        "Parse a vLLM benchmark log file and convert the Serving Benchmark Result "
        "metrics into a Markdown table."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "log_file": {
                "type": "string",
                "description": "Path to a vLLM benchmark log file on the local filesystem.",
            },
        },
        "required": ["log_file"],
    },
}
