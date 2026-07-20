BUILD_VLLM_OPERATOR_INDEX_SCHEMA = {
    "name": "build_vllm_operator_index",
    "description": (
        "Build a reusable database of vLLM custom operators and kernels from the active "
        "vLLM package inside a container. The index records operator definitions, wrapper "
        "calls, likely kernel/native/Triton implementation locations, upstream/downstream "
        "call relations, and kernel-to-operator references. It writes a compact location-only "
        "JSON archive plus a SQLite database for fast lookup."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {
                "type": "string",
                "description": "Docker container name.",
            },
            "vllm_repo_path": {
                "type": "string",
                "description": "Optional vLLM source path override inside the container.",
            },
            "container_workdir": {
                "type": "string",
                "description": "Container helper/output directory.",
                "default": "/app/VAOForce/workdir/kernel_lab_tools",
            },
            "output_path": {
                "type": "string",
                "description": "Optional container path for the generated JSON index.",
            },
            "include_source_context": {
                "type": "boolean",
                "default": False,
                "description": "Include source context snippets in the JSON index. Disabled by default because full context greatly increases runtime and output size.",
            },
            "force_rebuild": {
                "type": "boolean",
                "default": False,
                "description": "If false, reuse an existing host-side index cache when available.",
            },
            "max_files": {
                "type": "integer",
                "description": "Optional cap for scanned source files.",
            },
        },
        "required": ["container_name"],
    },
}


ANALYZE_VLLM_KERNEL_IMPLEMENTATION_SCHEMA = {
    "name": "analyze_vllm_kernel_implementation",
    "description": (
        "Answer direct questions about a vLLM kernel/op implementation. The tool imports "
        "the active vLLM package in the container, uses AST/source analysis to locate "
        "wrapper call sites and likely native/Triton implementation files, and writes a "
        "standalone implementation report. It does not require shape and does not create a workspace."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {
                "type": "string",
                "description": "Docker container name.",
            },
            "kernel_name": {
                "type": "string",
                "description": "Kernel/op name to inspect.",
            },
            "vllm_repo_path": {
                "type": "string",
                "description": "Optional vLLM source path override.",
            },
            "container_workdir": {
                "type": "string",
                "description": "Container helper directory.",
                "default": "/app/VAOForce/workdir/kernel_lab_tools",
            },
            "output_root": {
                "type": "string",
                "description": "Host report output directory.",
            },
        },
        "required": ["container_name", "kernel_name"],
    },
}


ANALYZE_VLLM_CUSTOM_OP_SCHEMA = {
    "name": "analyze_vllm_custom_op",
    "description": (
        "Find and analyze a vLLM custom-op wrapper from a kernel/op name. "
        "In container mode, it imports the active vLLM package to locate the real "
        "source tree, then uses Python AST analysis to extract wrapper definitions "
        "and call sites. It also infers shape from TraceLens CSV, torch profiler "
        "traces, model config, or explicit shape, and writes an op_report.json/op_report.md. "
        "It does not create a benchmark workspace."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {
                "type": "string",
                "description": "Optional Docker container name. When provided, vLLM source is auto-detected inside the container.",
            },
            "vllm_repo_path": {
                "type": "string",
                "description": "Optional vLLM source path. Container path when container_name is set; host path otherwise.",
            },
            "container_workdir": {
                "type": "string",
                "description": "Container directory where helper scripts are written before execution.",
                "default": "/app/VAOForce/workdir/kernel_lab_tools",
            },
            "kernel_name": {
                "type": "string",
                "description": "Kernel or op name found in the trace.",
            },
            "semantic_template": {
                "type": "string",
                "enum": ["rms_norm", "rotary_embedding", "silu_and_mul"],
            },
            "shape": {"type": "object", "additionalProperties": True},
            "tracelens_csv_dir": {"type": "string"},
            "model_config_path": {"type": "string"},
            "trace_path": {"type": "string"},
            "rank": {"type": "integer"},
            "num_tokens": {"type": "integer", "default": 2048},
            "allow_synthetic_shape": {"type": "boolean", "default": False},
            "dtype": {"type": "string", "default": "bfloat16"},
            "device": {"type": "string", "default": "cuda"},
            "output_root": {
                "type": "string",
                "description": "Directory where the op report folder should be created.",
            },
            "source_evidence": {"type": "object", "additionalProperties": True},
        },
        "required": ["kernel_name"],
    },
}


CREATE_KERNEL_LAB_WORKSPACE_SCHEMA = {
    "name": "create_kernel_lab_workspace",
    "description": (
        "Create an isolated kernel lab workspace from an op report. The workspace "
        "contains op_spec.json, PyTorch baseline, deterministic inputs, correctness test, "
        "benchmark harness, and candidate directory. It does not search vLLM source."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "op_report_path": {
                "type": "string",
                "description": "Path to op_report.json generated by analyze_vllm_custom_op.",
            },
            "op_report": {
                "type": "object",
                "description": "Inline op report object. Used when op_report_path is not provided.",
                "additionalProperties": True,
            },
            "shape": {
                "type": "object",
                "description": "Optional shape override if the report did not infer shape.",
                "additionalProperties": True,
            },
            "dtype": {"type": "string"},
            "device": {"type": "string"},
            "output_root": {"type": "string"},
            "allow_synthetic_shape": {"type": "boolean", "default": False},
        },
        "required": [],
    },
}


CAPTURE_VLLM_OP_SIGNATURE_SCHEMA = {
    "name": "capture_vllm_op_signature",
    "description": (
        "Start a temporary vLLM serve inside a container with VAOForce op capture "
        "instrumentation, send one probe request, capture real input shapes/dtypes/strides "
        "for a target vLLM custom op, then stop the serve process."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {
                "type": "string",
                "description": "Docker container name.",
            },
            "model": {
                "type": "string",
                "description": "Model path/name passed to vllm serve.",
            },
            "target_op": {
                "type": "string",
                "description": "Target vLLM custom op, for example rms_norm, silu_and_mul, rotary_embedding.",
            },
            "serve_port": {"type": "integer", "default": 18090},
            "serve_cfg": {
                "type": "object",
                "description": "Extra vLLM serve flags as key/value pairs.",
                "additionalProperties": True,
            },
            "request_payload": {
                "type": "object",
                "description": "Optional OpenAI-compatible chat completion payload used to trigger one request.",
                "additionalProperties": True,
            },
            "container_workdir": {
                "type": "string",
                "description": "Container helper directory. Defaults to /app/VAOForce/workdir/kernel_lab_tools.",
            },
            "signature_path": {
                "type": "string",
                "description": "Container path for JSONL signature output.",
            },
            "serve_log_file": {
                "type": "string",
                "description": "Container path for vLLM serve log.",
            },
            "max_calls": {"type": "integer", "default": 8},
            "ready_timeout": {"type": "integer", "default": 300},
            "post_request_wait_s": {"type": "number", "default": 2},
            "enforce_eager": {"type": "boolean", "default": False},
            "compilation_config": {
                "type": "object",
                "description": "Optional vLLM compilation_config JSON, for example {'custom_ops':['none']}.",
                "additionalProperties": True,
            },
        },
        "required": ["container_name", "model", "target_op"],
    },
}


POLL_VLLM_OP_SIGNATURE_CAPTURE_SCHEMA = {
    "name": "poll_vllm_op_signature_capture",
    "description": "Poll a vLLM op signature capture workflow.",
    "parameters": {
        "type": "object",
        "properties": {
            "status_file": {
                "type": "string",
                "description": "Status file returned by capture_vllm_op_signature.",
            }
        },
        "required": ["status_file"],
    },
}


EXTRACT_VLLM_CUSTOM_OP_CANDIDATE_SCHEMA = {
    "name": "extract_vllm_custom_op_candidate",
    "description": (
        "Search a vLLM checkout for a custom-op wrapper and generate an isolated "
        "kernel lab workspace with op_spec.json, PyTorch reference baseline, "
        "correctness test, benchmark harness, and candidate directory. The first "
        "version supports rms_norm, rotary_embedding/apply_rotary_emb, and "
        "silu_and_mul templates."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "vllm_repo_path": {
                "type": "string",
                "description": "Optional path to the vLLM source tree. If container_name is set, this is a container path override; otherwise it is a required host path.",
            },
            "container_name": {
                "type": "string",
                "description": "Optional Docker container name. When provided, the tool auto-detects the vLLM source tree inside the container if vllm_repo_path is omitted.",
            },
            "container_workdir": {
                "type": "string",
                "description": "Container directory where helper scripts are written before execution.",
                "default": "/app/VAOForce/workdir/kernel_lab_tools",
            },
            "kernel_name": {
                "type": "string",
                "description": "Kernel or op name found in the trace, for example rms_norm or fwd_kernel.",
            },
            "semantic_template": {
                "type": "string",
                "description": "Optional supported semantic template override.",
                "enum": ["rms_norm", "rotary_embedding", "silu_and_mul"],
            },
            "shape": {
                "type": "object",
                "description": (
                    "Optional shape object for template inputs. For rms_norm use {'x': [tokens, hidden]}; "
                    "for silu_and_mul use {'x': [...], 'gate': [...]}; for rotary use "
                    "{'q': [...], 'k': [...], 'positions': [...]}. If omitted, the tool tries "
                    "TraceLens CSV, torch profiler trace, and model config inference."
                ),
                "additionalProperties": True,
            },
            "tracelens_csv_dir": {
                "type": "string",
                "description": "Optional TraceLens CSV report directory used to infer shapes.",
            },
            "model_config_path": {
                "type": "string",
                "description": "Optional HuggingFace config.json path. In container mode this may be a container path.",
            },
            "num_tokens": {
                "type": "integer",
                "description": "Optional representative token count when inferring shapes from model config.",
                "default": 2048,
            },
            "allow_synthetic_shape": {
                "type": "boolean",
                "description": "If true, fall back to template default synthetic shapes when inference fails.",
                "default": False,
            },
            "dtype": {
                "type": "string",
                "description": "Input dtype such as bfloat16, float16, or float32.",
                "default": "bfloat16",
            },
            "device": {
                "type": "string",
                "description": "Torch device for generated harness.",
                "default": "cuda",
            },
            "output_root": {
                "type": "string",
                "description": "Directory where the kernel lab workspace should be created.",
            },
            "trace_path": {
                "type": "string",
                "description": "Optional source trace path for provenance.",
            },
            "rank": {
                "type": "integer",
                "description": "Optional rank where the kernel was observed.",
            },
            "source_evidence": {
                "type": "object",
                "description": "Optional trace-derived evidence such as calls, avg_us, pct_total.",
                "additionalProperties": True,
            },
        },
        "required": ["kernel_name"],
    },
}
