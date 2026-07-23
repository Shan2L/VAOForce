GET_ROCM_ENVIRONMENT_SCHEMA = {
    "name": "get_rocm_environment",
    "description": "Report ROCm/HIP/PyTorch environment and tool availability. Short plugin name: sysSpy.",
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {"type": "string"},
            "python_executable": {"type": "string", "default": "python3"},
        },
        "required": [],
    },
}


GET_GPU_STATUS_SCHEMA = {
    "name": "get_gpu_status",
    "description": "Read current AMD GPU status: temperature, utilization, memory, power, clocks when available.",
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {"type": "string"},
            "backend": {
                "type": "string",
                "enum": ["auto", "amdsmi", "rocm-smi", "torch"],
                "default": "auto",
            },
            "device_index": {"type": "integer"},
            "python_executable": {"type": "string", "default": "python3"},
        },
        "required": [],
    },
}


GET_GPU_PROCESSES_SCHEMA = {
    "name": "get_gpu_processes",
    "description": "List processes using AMD GPUs using rocm-smi/KFD information where available.",
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {"type": "string"},
            "device_index": {"type": "integer"},
            "python_executable": {"type": "string", "default": "python3"},
        },
        "required": [],
    },
}


GET_GPU_TOPOLOGY_SCHEMA = {
    "name": "get_gpu_topology",
    "description": "Read GPU topology/access/weight/hops information when rocm-smi supports it.",
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {"type": "string"},
            "python_executable": {"type": "string", "default": "python3"},
        },
        "required": [],
    },
}


CHECK_GPU_HEALTH_SCHEMA = {
    "name": "check_gpu_health",
    "description": "Run a read-only pre-profiling GPU health check: environment, status, processes, and warnings.",
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {"type": "string"},
            "device_index": {"type": "integer"},
            "python_executable": {"type": "string", "default": "python3"},
            "memory_busy_threshold_pct": {"type": "number", "default": 90},
            "gpu_busy_threshold_pct": {"type": "number", "default": 95},
        },
        "required": [],
    },
}
