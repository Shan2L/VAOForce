GET_COMMLAB_EXAMPLE_CONFIG_SCHEMA = {
    "name": "get_commlab_example_config",
    "description": "Return example commLab configs for collective analysis, benchmark, hardware baseline, and replay workspace creation.",
    "parameters": {"type": "object", "properties": {}, "required": []},
}


SUMMARIZE_COLLECTIVE_REPORT_SCHEMA = {
    "name": "summarize_collective_report",
    "description": (
        "Read TraceLens or benchmark collective report artifacts and summarize top "
        "collectives, rank skew, bandwidth, and exposed communication. This is "
        "read-only and accepts CSV, JSON, JSONL, Markdown, text, or directories."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "report_path": {
                "type": "string",
                "description": "Host path to a collective report file or directory containing report artifacts.",
            },
            "top_k": {
                "type": "integer",
                "default": 10,
                "description": "Maximum number of ranked collective rows to return.",
            },
            "recursive": {
                "type": "boolean",
                "default": True,
                "description": "When report_path is a directory, recursively scan supported report files.",
            },
        },
        "required": ["report_path"],
    },
}


BENCH_COLLECTIVE_SCHEMA = {
    "name": "bench_collective",
    "description": (
        "Run a torch.distributed/RCCL collective latency and bandwidth benchmark in "
        "an existing ROCm container or on the host. Supports all_reduce, all_gather, "
        "reduce_scatter, all_to_all, and broadcast."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {
                "type": "string",
                "description": "Optional Docker container where benchmark should run.",
            },
            "collective": {
                "type": "string",
                "enum": [
                    "all_reduce",
                    "all_gather",
                    "reduce_scatter",
                    "all_to_all",
                    "broadcast",
                ],
                "default": "all_reduce",
            },
            "world_size": {"type": "integer", "default": 2},
            "devices": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "CUDA/HIP device ids to use. Defaults to range(world_size).",
            },
            "dtype": {
                "type": "string",
                "enum": ["float16", "bfloat16", "float32", "int8"],
                "default": "float16",
            },
            "sizes": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Tensor element counts to benchmark. Defaults to a small geometric ladder.",
            },
            "warmup_iters": {"type": "integer", "default": 5},
            "iters": {"type": "integer", "default": 20},
            "backend": {"type": "string", "default": "nccl"},
            "master_port": {"type": "integer", "default": 29501},
            "python_executable": {"type": "string", "default": "python3"},
            "output_dir": {
                "type": "string",
                "description": "Host output directory. Defaults under VAOForce workspace.",
            },
            "env": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "description": "Environment variables for the benchmark process.",
            },
            "timeout_s": {"type": "integer", "default": 600},
            "confirmed": {
                "type": "boolean",
                "description": "Must be true after user confirms world size, devices, collective, sizes, and output directory.",
            },
            "confirmation_summary": {
                "type": "string",
                "description": "Complete benchmark parameter summary confirmed by the user.",
            },
        },
        "required": ["confirmed", "confirmation_summary"],
    },
}


RECORD_COMM_HARDWARE_BASELINE_SCHEMA = {
    "name": "record_comm_hardware_baseline",
    "description": (
        "Record a communication hardware baseline JSON with ROCm/PyTorch environment, "
        "GPU topology, optional GPU status, and optional collective benchmark result."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {"type": "string"},
            "python_executable": {"type": "string", "default": "python3"},
            "output_dir": {
                "type": "string",
                "description": "Host output directory. Defaults under VAOForce workspace.",
            },
            "include_gpu_status": {"type": "boolean", "default": True},
            "collective_result_path": {
                "type": "string",
                "description": "Optional commLab collective benchmark result JSON to attach.",
            },
            "notes": {"type": "string"},
        },
        "required": [],
    },
}


CREATE_COLLECTIVE_REPLAY_WORKSPACE_SCHEMA = {
    "name": "create_collective_replay_workspace",
    "description": (
        "Create a multi-rank collective replay workspace with comm_spec.json, "
        "launch.py, validate.py, benchmark.py, and candidates.jsonl scaffolding."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "workspace_name": {"type": "string"},
            "output_root": {
                "type": "string",
                "description": "Host root for the workspace. Defaults under VAOForce workspace.",
            },
            "spec": {
                "type": "object",
                "description": "Collective spec. Include collective, world_size, dtype, shape, backend, devices, and env.",
                "additionalProperties": True,
            },
            "confirmed": {
                "type": "boolean",
                "description": "Must be true after user confirms workspace path and collective spec.",
            },
            "confirmation_summary": {
                "type": "string",
                "description": "Complete workspace creation summary confirmed by the user.",
            },
        },
        "required": ["spec", "confirmed", "confirmation_summary"],
    },
}
