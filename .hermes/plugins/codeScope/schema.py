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


RESOLVE_TRACELENS_HOTSPOT_TO_VLLM_OP_SCHEMA = {
    "name": "resolve_tracelens_hotspot_to_vllm_op",
    "description": (
        "Resolve a TraceLens hotspot kernel/operator name or analysis.md snippet to likely "
        "vLLM custom-op wrappers, Triton/native implementation files, and next actions for "
        "runtime signature capture or replay workspace extraction."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "hotspot_name": {
                "type": "string",
                "description": "Hotspot op/kernel/symbol name reported by TraceLens.",
            },
            "hotspot": {
                "type": "object",
                "description": "Optional structured hotspot row from TraceLens.",
                "additionalProperties": True,
            },
            "analysis_md_path": {
                "type": "string",
                "description": "Optional TraceLens analysis.md path to mine for hotspot terms.",
            },
            "operator_index_path": {
                "type": "string",
                "description": "Optional host path to vLLM operator index JSON generated by build_vllm_operator_index.",
            },
            "container_name": {
                "type": "string",
                "description": "Optional Docker container. If operator_index_path is omitted, the tool can build/reuse an index from the active vLLM package.",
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
                "description": "Optional host report output directory.",
            },
            "top_k": {"type": "integer", "default": 8},
        },
        "required": [],
    },
}


SUMMARIZE_TORCH_TRACE_SCHEMA = {
    "name": "summarize_torch_trace",
    "description": (
        "Summarize a PyTorch profiler .pt.trace.json or .pt.trace.json.gz file into compact "
        "operator/kernel evidence. Extracts top operators, top kernels, profiler-recorded "
        "input dims/dtypes/strides, and kernel-to-operator mappings using External id "
        "correlation with time-window fallback."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "trace_path": {
                "type": "string",
                "description": "Host path to a PyTorch profiler trace JSON or JSON.GZ file.",
            },
            "focus_regex": {
                "type": "string",
                "default": "moe|fused_moe|attention|rms|gemm|triton",
                "description": "Regex used for focused operator/kernel sections.",
            },
            "top": {
                "type": "integer",
                "default": 20,
                "description": "Number of top operators/kernels to include.",
            },
            "mapping_limit": {
                "type": "integer",
                "default": 20,
                "description": "Number of kernel-to-operator mappings to include.",
            },
            "output_path": {
                "type": "string",
                "description": "Optional host path for the generated compact JSON summary.",
            },
        },
        "required": ["trace_path"],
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
            "target_module": {
                "type": "string",
                "description": "Optional Python module or torch ops namespace to wrap, for non-vllm._custom_ops targets, e.g. vllm.model_executor.layers.attention.attention or torch.ops.vllm. Must be the runtime callable boundary, not merely a source-level python_or_triton implementation symbol.",
            },
            "target_function": {
                "type": "string",
                "description": "Optional function or dotted attribute path inside target_module, e.g. unified_attention_with_output or Attention.forward.",
            },
            "serve_port": {"type": "integer", "default": 18090},
            "serve_cfg": {
                "type": "object",
                "description": "Extra vLLM serve flags as key/value pairs.",
                "additionalProperties": True,
            },
            "request_payload": {
                "type": "object",
                "description": "Optional OpenAI-compatible chat completion payload used to trigger one request. Sent to /v1/chat/completions, so use messages[]. If prompt is supplied without messages, the plugin converts it to messages[] before sending.",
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
            "max_calls": {
                "type": "integer",
                "default": 16,
                "description": "Maximum calls to capture. Default 16 to collect enough samples for replay/validation.",
            },
            "ready_timeout": {"type": "integer", "default": 300},
            "post_request_wait_s": {"type": "number", "default": 2},
            "enforce_eager": {
                "type": "boolean",
                "default": True,
                "description": "Deprecated/ignored. Signature capture always enforces eager mode because Python hooks are unsafe in graph/compile paths.",
            },
            "compilation_config": {
                "type": "object",
                "description": "Optional vLLM compilation_config JSON, for example {'custom_ops':['none']}.",
                "additionalProperties": True,
            },
        },
        "required": ["container_name", "model", "target_op"],
    },
}


CAPTURE_VLLM_OP_REPLAY_FIXTURE_SCHEMA = {
    "name": "capture_vllm_op_replay_fixture",
    "description": (
        "Start a temporary vLLM serve inside a container, wrap a target vLLM custom op, "
        "send one probe request, and save a torch inputs.pt replay fixture containing "
        "args/kwargs and optionally expected output for generic kernelLab replay workspaces."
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
                "description": "Target vLLM custom op, for example rms_norm, silu_and_mul, or a resolved custom op name.",
            },
            "target_module": {
                "type": "string",
                "description": "Optional Python module or torch ops namespace to wrap, e.g. torch.ops.vllm. Must be the runtime callable boundary, not merely a source-level python_or_triton implementation symbol.",
            },
            "target_function": {
                "type": "string",
                "description": "Optional function or dotted attribute path inside target_module.",
            },
            "serve_port": {"type": "integer", "default": 18091},
            "serve_cfg": {"type": "object", "additionalProperties": True},
            "request_payload": {
                "type": "object",
                "description": "Optional OpenAI-compatible chat completion payload used to trigger one request. Sent to /v1/chat/completions, so use messages[]. If prompt is supplied without messages, the plugin converts it to messages[] before sending.",
                "additionalProperties": True,
            },
            "container_workdir": {
                "type": "string",
                "description": "Container helper directory. Defaults to /app/VAOForce/workdir/kernel_lab_tools.",
            },
            "fixture_path": {
                "type": "string",
                "description": "Container path for torch-saved inputs.pt.",
            },
            "summary_path": {
                "type": "string",
                "description": "Container path for JSON fixture summary.",
            },
            "serve_log_file": {"type": "string"},
            "include_expected": {"type": "boolean", "default": True},
            "save_tensors_on_cpu": {"type": "boolean", "default": True},
            "max_calls": {
                "type": "integer",
                "default": 8,
                "description": "Maximum fixture calls to capture. Default 8 for broader validation coverage.",
            },
            "ready_timeout": {"type": "integer", "default": 300},
            "post_request_wait_s": {"type": "number", "default": 2},
            "enforce_eager": {
                "type": "boolean",
                "default": True,
                "description": "Deprecated/ignored. Replay fixture capture always enforces eager mode because Python hooks are unsafe in graph/compile paths.",
            },
            "compilation_config": {"type": "object", "additionalProperties": True},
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


POLL_VLLM_OP_REPLAY_FIXTURE_CAPTURE_SCHEMA = {
    "name": "poll_vllm_op_replay_fixture_capture",
    "description": "Poll a vLLM op replay fixture capture workflow.",
    "parameters": {
        "type": "object",
        "properties": {
            "status_file": {
                "type": "string",
                "description": "Status file returned by capture_vllm_op_replay_fixture.",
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
