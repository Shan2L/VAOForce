LIST_ROCPROF_PMC_COUNTERS_SCHEMA = {
    "name": "list_rocprof_pmc_counters",
    "description": (
        "Query rocprofv3-avail for available agents, PMC counters, PC sampling/SPM support, "
        "or check whether selected PMC counters can be collected together."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {"type": "string"},
            "mode": {
                "type": "string",
                "enum": ["list", "info", "pmc-check"],
                "default": "info",
            },
            "device_index": {"type": "integer"},
            "counters": {"type": "array", "items": {"type": "string"}},
            "pmc": {"type": "boolean", "default": True},
            "agent": {"type": "boolean", "default": False},
            "pc_sampling": {"type": "boolean", "default": False},
            "spm_config": {"type": "boolean", "default": False},
            "timeout_s": {"type": "integer", "default": 60},
        },
        "required": [],
    },
}


COLLECT_ROCPROF_PMC_SCHEMA = {
    "name": "collect_rocprof_pmc",
    "description": (
        "Run rocprofv3 to collect user-selected PMC counters for a single-op benchmark command. "
        "Use kernel filters and iteration ranges to keep profiling scoped."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {"type": "string"},
            "app_command": {
                "description": "Application command after rocprofv3 --. String or argv list.",
                "oneOf": [
                    {"type": "string"},
                    {"type": "array", "items": {"type": "string"}},
                ],
            },
            "counters": {"type": "array", "items": {"type": "string"}},
            "counter_groups": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "string"}},
            },
            "kernel_include_regex": {"type": "string"},
            "kernel_exclude_regex": {"type": "string"},
            "kernel_iteration_range": {"type": "string"},
            "output_dir": {"type": "string"},
            "output_format": {"type": "array", "items": {"type": "string"}},
            "stats": {"type": "boolean", "default": True},
            "extra_args": {"type": "array", "items": {"type": "string"}},
            "timeout_s": {"type": "integer"},
        },
        "required": ["app_command"],
    },
}


LIST_ROCPROF_PC_SAMPLING_SCHEMA = {
    "name": "list_rocprof_pc_sampling",
    "description": (
        "Run rocprofv3 --list-avail and extract PC sampling configurations "
        "(method, unit, min/max interval, flags) for the available GPUs."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {"type": "string"},
            "timeout_s": {"type": "integer", "default": 60},
        },
        "required": [],
    },
}


COLLECT_ROCPROF_PC_SAMPLING_SCHEMA = {
    "name": "collect_rocprof_pc_sampling",
    "description": (
        "Collect rocprofv3 PC sampling data for a focused single-op benchmark command. "
        "Supports host_trap/time and stochastic/cycles where available."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {"type": "string"},
            "app_command": {
                "description": "Application command after rocprofv3 --. String or argv list.",
                "oneOf": [
                    {"type": "string"},
                    {"type": "array", "items": {"type": "string"}},
                ],
            },
            "method": {
                "type": "string",
                "enum": ["host_trap", "stochastic"],
                "default": "host_trap",
            },
            "unit": {"type": "string", "default": "time"},
            "interval": {"type": ["integer", "string"], "default": 1},
            "kernel_trace": {"type": "boolean", "default": True},
            "kernel_include_regex": {"type": "string"},
            "kernel_exclude_regex": {"type": "string"},
            "kernel_iteration_range": {"type": "string"},
            "output_dir": {"type": "string"},
            "output_format": {"type": "array", "items": {"type": "string"}},
            "extra_args": {"type": "array", "items": {"type": "string"}},
            "timeout_s": {"type": "integer"},
        },
        "required": ["app_command"],
    },
}


COLLECT_ROCPROF_ATT_SCHEMA = {
    "name": "collect_rocprof_att",
    "description": (
        "Collect a focused rocprofv3 ATT/thread trace for one kernel or a tiny dispatch range. "
        "ATT is instruction-level tracing and should not be used for whole-program profiling."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {"type": "string"},
            "app_command": {
                "description": "Application command after rocprofv3 --. String or argv list.",
                "oneOf": [
                    {"type": "string"},
                    {"type": "array", "items": {"type": "string"}},
                ],
            },
            "kernel_include_regex": {"type": "string"},
            "kernel_exclude_regex": {"type": "string"},
            "kernel_iteration_range": {"type": "string", "default": "1-1"},
            "output_dir": {"type": "string"},
            "output_format": {"type": "array", "items": {"type": "string"}},
            "att_target_cu": {"type": "integer", "default": 0},
            "att_shader_engine_mask": {"type": "string", "default": "0x1"},
            "att_simd_select": {"type": ["string", "integer"]},
            "att_buffer_size": {"type": "string"},
            "att_perfcounter_ctrl": {"type": "integer"},
            "att_perfcounters": {"type": "array", "items": {"type": "string"}},
            "att_activity": {"type": "integer"},
            "att_perfcounter_target_only": {"type": "boolean", "default": False},
            "att_gpu_index": {"type": ["string", "integer"]},
            "att_consecutive_kernels": {"type": "integer"},
            "selected_regions": {"type": "boolean", "default": False},
            "extra_args": {"type": "array", "items": {"type": "string"}},
            "timeout_s": {"type": "integer"},
        },
        "required": ["app_command"],
    },
}


SWEEP_ROCPROF_ATT_SCHEMA = {
    "name": "sweep_rocprof_att",
    "description": (
        "Collect repeated ATT/thread traces while sweeping att-target-cu. Use when a single "
        "ATT stats file is empty or when CU-dependent behavior must be sampled."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {"type": "string"},
            "app_command": {
                "description": "Application command after rocprofv3 --. String or argv list.",
                "oneOf": [
                    {"type": "string"},
                    {"type": "array", "items": {"type": "string"}},
                ],
            },
            "cu_range": {
                "description": "List of CU ids, a single CU id, or range string like 0-7.",
                "oneOf": [
                    {"type": "string"},
                    {"type": "integer"},
                    {"type": "array", "items": {"type": "integer"}},
                ],
                "default": "0-7",
            },
            "kernel_include_regex": {"type": "string"},
            "kernel_exclude_regex": {"type": "string"},
            "kernel_iteration_range": {"type": "string", "default": "1-1"},
            "output_dir": {"type": "string"},
            "output_format": {"type": "array", "items": {"type": "string"}},
            "att_shader_engine_mask": {"type": "string", "default": "0x1"},
            "att_simd_select": {"type": ["string", "integer"]},
            "att_buffer_size": {"type": "string"},
            "att_gpu_index": {"type": ["string", "integer"]},
            "extra_args": {"type": "array", "items": {"type": "string"}},
            "timeout_s": {"type": "integer"},
        },
        "required": ["app_command"],
    },
}
