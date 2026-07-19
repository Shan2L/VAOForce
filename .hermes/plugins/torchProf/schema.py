GET_BENCH_SERVE_EXAMPLE_CONFIG_SCHEMA = {
    "name": "get_bench_serve_example_config",
    "description": "Return example serve_cfg and bench_cfg for the torch profiling workflow.",
    "parameters": {"type": "object", "properties": {}},
}


GET_TORCH_PROFILER_EXAMPLE_CONFIG_SCHEMA = {
    "name": "get_torch_profiler_example_config",
    "description": (
        "Return example profiler_cfg for torch profiler. Tell the user not to change "
        "torch_profiler_dir unless they also update mount/output collection paths; "
        "otherwise profiler traces may not be found."
    ),
    "parameters": {"type": "object", "properties": {}},
}


VLLM_TORCH_PROFILING_SCHEMA = {
    "name": "vllm_torch_profiling",
    "description": (
        "Start a vLLM serve + benchmark workflow with torch profiler enabled. "
        "The tool returns immediately with workflow_pid and status_file. Before "
        "calling, show the full parameters to the user and execute only after "
        "explicit confirmation. Important: warn the user not to change "
        "torch_profiler_dir unless they know how traces will be collected."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {
                "type": "string",
                "description": "Docker container name.",
            },
            "model_name": {
                "type": "string",
                "description": "Model directory/name under model_path.",
            },
            "model_path": {
                "type": "string",
                "description": "Base path containing the model directory.",
            },
            "serve_port": {
                "type": "integer",
                "description": "vLLM serve port.",
                "default": 8080,
            },
            "log_dir": {
                "type": "string",
                "description": "Container log directory.",
                "default": "/app/VAOForce/workdir",
            },
            "serve_cfg": {
                "type": "object",
                "description": "vLLM serve CLI flags. Keys start with '-' or '--'. Numeric values should be JSON numbers.",
                "propertyNames": {"pattern": "^-{1,2}[A-Za-z0-9][A-Za-z0-9_-]*$"},
                "additionalProperties": True,
            },
            "bench_cfg": {
                "type": "object",
                "description": "vLLM benchmark CLI flags. Keys start with '-' or '--'. Numeric values should be JSON numbers.",
                "propertyNames": {"pattern": "^-{1,2}[A-Za-z0-9][A-Za-z0-9_-]*$"},
                "additionalProperties": True,
            },
            "profiler_cfg": {
                "type": "object",
                "description": (
                    "Torch profiler config keys without '-' prefix. They become "
                    "--profiler-config.<key>. Do not change torch_profiler_dir unless "
                    "the trace output path is also updated; changing it may make traces unavailable."
                ),
                "additionalProperties": True,
            },
            "ready_timeout": {
                "type": "integer",
                "description": "Maximum seconds to wait for vLLM serve readiness.",
                "default": 1800,
            },
            "confirmed": {
                "type": "boolean",
                "description": "Must be true only after user confirms complete parameters.",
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


POLL_TORCH_PROFILING_JOB_SCHEMA = {
    "name": "poll_torch_profiling_job",
    "description": (
        "Poll a torch profiling workflow status_file or container PID/log. When "
        "profiling has completed and the vLLM serve PID is still known, show the "
        "user a confirmation card asking whether to stop that vLLM serve process."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "status_file": {
                "type": "string",
                "description": "Workflow status JSON file returned by vllm_torch_profiling.",
            },
            "container_name": {
                "type": "string",
                "description": "Container name for PID polling.",
            },
            "pid": {
                "type": ["string", "integer"],
                "description": "Container PID to poll.",
            },
            "log_file": {"type": "string", "description": "Optional log file to tail."},
            "tail_lines": {
                "type": "integer",
                "description": "Number of log lines to return.",
                "default": 40,
            },
        },
        "required": [],
    },
}


STOP_TORCH_PROFILE_VLLM_SERVE_SCHEMA = {
    "name": "stop_torch_profile_vllm_serve",
    "description": (
        "Stop a vLLM serve process inside a Docker container by PID after a torch "
        "profiling workflow completes. Use only after explicit user confirmation."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {
                "type": "string",
                "description": "Exact Docker container name where vLLM serve is running.",
            },
            "pid": {
                "type": ["string", "integer"],
                "description": "vLLM serve PID inside the container.",
            },
            "timeout_seconds": {
                "type": "integer",
                "description": "Seconds to wait after SIGTERM before SIGKILL.",
                "default": 8,
            },
            "confirmed": {
                "type": "boolean",
                "description": "Must be true only after the user confirms stopping vLLM serve.",
            },
            "confirmation_summary": {
                "type": "string",
                "description": "Complete stop request summary confirmed by the user.",
            },
        },
        "required": ["container_name", "pid", "confirmed", "confirmation_summary"],
    },
}
