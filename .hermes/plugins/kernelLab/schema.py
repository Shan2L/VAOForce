CREATE_KERNEL_LAB_WORKSPACE_SCHEMA = {
    "name": "create_kernel_lab_workspace",
    "description": "Create an isolated correctness and benchmark workspace from a codeScope op report.",
    "parameters": {
        "type": "object",
        "properties": {
            "op_report_path": {"type": "string"},
            "op_report": {"type": "object", "additionalProperties": True},
            "shape": {"type": "object", "additionalProperties": True},
            "dtype": {"type": "string"},
            "device": {"type": "string"},
            "output_root": {"type": "string"},
            "allow_synthetic_shape": {"type": "boolean", "default": False},
        },
        "required": [],
    },
}


CREATE_KERNEL_LAB_TASK_SCHEMA = {
    "name": "create_kernel_lab_task",
    "description": "Create a KDA-style kernel task workspace from a codeScope op report.",
    "parameters": {
        "type": "object",
        "properties": {
            "op_report_path": {"type": "string"},
            "op_report": {"type": "object", "additionalProperties": True},
            "task_contract": {"type": "object", "additionalProperties": True},
            "shape": {"type": "object", "additionalProperties": True},
            "dtype": {"type": "string"},
            "device": {"type": "string"},
            "output_root": {"type": "string"},
            "allow_synthetic_shape": {"type": "boolean", "default": False},
        },
        "required": [],
    },
}


CREATE_VLLM_OP_REPLAY_WORKSPACE_SCHEMA = {
    "name": "create_vllm_op_replay_workspace",
    "description": (
        "Create a generic replay workspace for a vLLM hotspot resolved by codeScope. "
        "The workspace uses a real fixture and an original vLLM callable as oracle, so it "
        "can support unknown ops beyond fixed semantic templates."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "resolution_report_path": {"type": "string"},
            "resolution_report": {"type": "object", "additionalProperties": True},
            "target_module": {
                "type": "string",
                "description": "Python module containing the original vLLM callable, e.g. vllm._custom_ops.",
            },
            "target_function": {
                "type": "string",
                "description": "Callable name inside target_module. Defaults to the resolved custom op name when available.",
            },
            "fixture_path": {
                "type": "string",
                "description": "Optional path to torch-saved fixture with args/kwargs/expected.",
            },
            "copy_fixture": {"type": "boolean", "default": True},
            "output_root": {"type": "string"},
            "workspace_name": {"type": "string"},
            "task_contract": {"type": "object", "additionalProperties": True},
        },
        "required": [],
    },
}


RECORD_KERNEL_CANDIDATE_SCHEMA = {
    "name": "record_kernel_candidate",
    "description": "Append a candidate attempt record in candidates.jsonl.",
    "parameters": {
        "type": "object",
        "properties": {
            "workspace": {"type": "string"},
            "container_name": {"type": "string"},
            "container_workspace": {
                "type": "string",
                "description": "Workspace path inside the container. Use when host lacks torch/GPU runtime.",
            },
            "candidate_id": {"type": "string"},
            "parent_id": {"type": "string"},
            "status": {"type": "string", "default": "proposed"},
            "hypothesis": {"type": "string"},
            "changed_files": {"type": "array", "items": {"type": "string"}},
            "notes": {"type": "string"},
            "metrics": {"type": "object", "additionalProperties": True},
            "evidence": {"type": "object", "additionalProperties": True},
        },
        "required": ["workspace", "candidate_id"],
    },
}


RUN_KERNEL_VALIDATION_SCHEMA = {
    "name": "run_kernel_validation",
    "description": "Run correctness validation and archive stdout/stderr/status in runs/.",
    "parameters": {
        "type": "object",
        "properties": {
            "workspace": {"type": "string"},
            "container_name": {"type": "string"},
            "container_workspace": {
                "type": "string",
                "description": "Workspace path inside the container. Use when host lacks torch/GPU runtime.",
            },
            "candidate_id": {"type": "string"},
            "command": {"type": "string", "default": "python test_correctness.py"},
            "timeout_s": {"type": "integer", "default": 300},
        },
        "required": ["workspace"],
    },
}


RUN_KERNEL_BENCHMARK_SCHEMA = {
    "name": "run_kernel_benchmark",
    "description": "Run benchmark, archive stdout/stderr/status, and append benchmark.csv.",
    "parameters": {
        "type": "object",
        "properties": {
            "workspace": {"type": "string"},
            "candidate_id": {"type": "string"},
            "command": {"type": "string", "default": "python benchmark.py"},
            "timeout_s": {"type": "integer", "default": 600},
        },
        "required": ["workspace"],
    },
}


GENERATE_TRITON_CANDIDATE_SCHEMA = {
    "name": "generate_triton_candidate",
    "description": (
        "Generate a first Triton candidate implementation from op_spec.json and optionally "
        "activate it as candidates/candidate.py. Supports rms_norm and silu_and_mul."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "workspace": {"type": "string"},
            "candidate_id": {"type": "string"},
            "activate": {"type": "boolean", "default": True},
            "overwrite": {"type": "boolean", "default": True},
            "notes": {"type": "string"},
        },
        "required": ["workspace"],
    },
}


GENERATE_HIP_CANDIDATE_SCHEMA = {
    "name": "generate_hip_candidate",
    "description": (
        "Generate a first HIP/C++ torch extension candidate from op_spec.json and optionally "
        "activate it as candidates/candidate.py. Supports rms_norm and silu_and_mul."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "workspace": {"type": "string"},
            "candidate_id": {"type": "string"},
            "activate": {"type": "boolean", "default": True},
            "overwrite": {"type": "boolean", "default": True},
            "notes": {"type": "string"},
        },
        "required": ["workspace"],
    },
}


PROMOTE_KERNEL_CANDIDATE_SCHEMA = {
    "name": "promote_kernel_candidate",
    "description": "Promote a candidate only after successful validation and benchmark evidence exist.",
    "parameters": {
        "type": "object",
        "properties": {
            "workspace": {"type": "string"},
            "candidate_id": {"type": "string"},
            "validation_run": {"type": "string"},
            "benchmark_run": {"type": "string"},
            "profile_record": {"type": "string"},
            "summary": {"type": "string"},
        },
        "required": ["workspace", "candidate_id", "summary"],
    },
}


RECORD_KERNEL_PROFILE_ARTIFACT_SCHEMA = {
    "name": "record_kernel_profile_artifact",
    "description": "Record profiling evidence for a candidate, optionally copying artifacts into profile/.",
    "parameters": {
        "type": "object",
        "properties": {
            "workspace": {"type": "string"},
            "candidate_id": {"type": "string"},
            "profiler": {"type": "string"},
            "artifact_paths": {"type": "array", "items": {"type": "string"}},
            "copy_artifacts": {"type": "boolean", "default": False},
            "summary": {"type": "string"},
            "metrics": {"type": "object", "additionalProperties": True},
            "warnings": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["workspace", "candidate_id", "profiler"],
    },
}


EXTRACT_VLLM_CUSTOM_OP_CANDIDATE_SCHEMA = {
    "name": "extract_vllm_custom_op_candidate",
    "description": "Compatibility flow: codeScope vLLM op analysis followed by kernelLab workspace creation.",
    "parameters": {
        "type": "object",
        "properties": {
            "vllm_repo_path": {"type": "string"},
            "container_name": {"type": "string"},
            "container_workdir": {"type": "string"},
            "kernel_name": {"type": "string"},
            "semantic_template": {
                "type": "string",
                "enum": ["rms_norm", "rotary_embedding", "silu_and_mul"],
            },
            "shape": {"type": "object", "additionalProperties": True},
            "tracelens_csv_dir": {"type": "string"},
            "model_config_path": {"type": "string"},
            "num_tokens": {"type": "integer", "default": 2048},
            "allow_synthetic_shape": {"type": "boolean", "default": False},
            "dtype": {"type": "string", "default": "bfloat16"},
            "device": {"type": "string", "default": "cuda"},
            "output_root": {"type": "string"},
            "trace_path": {"type": "string"},
            "rank": {"type": "integer"},
            "source_evidence": {"type": "object", "additionalProperties": True},
        },
        "required": ["kernel_name"],
    },
}
