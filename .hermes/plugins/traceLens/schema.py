GET_TRACELENS_ANALYSIS_EXAMPLE_CONFIG_SCHEMA = {
    "name": "get_tracelens_analysis_example_config",
    "description": "Return example parameters for running TraceLens Agent Analysis and generating analysis.md.",
    "parameters": {"type": "object", "properties": {}},
}


RECOMMEND_TRACELENS_ANALYSIS_CONFIG_SCHEMA = {
    "name": "recommend_tracelens_analysis_config",
    "description": (
        "Recommend TraceLens analysis parameters from a profiling payload and/or trace path. "
        "Use this before asking the user to confirm run_tracelens_analysis, especially when "
        "deciding whether execution_mode should be eager or graph replay + capture."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "profiling_payload": {
                "type": "object",
                "description": (
                    "Optional structured payload returned by profiling or polling tools. "
                    "The plugin inspects it for trace paths, execution mode hints, container, "
                    "platform, and graph capture folders."
                ),
                "additionalProperties": True,
            },
            "trace_path": {
                "type": "string",
                "description": "Optional known profiler trace path. Overrides trace candidates inferred from profiling_payload.",
            },
            "trace_paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional multiple profiler trace paths, for example one trace per tensor-parallel rank.",
            },
            "reference_trace_path": {
                "type": "string",
                "description": "Optional baseline/reference trace for comparative mode.",
            },
            "platform": {
                "type": "string",
                "description": "Optional hardware platform, for example MI300X.",
            },
            "gpu_arch_json_path": {
                "type": "string",
                "description": "Optional hardware baseline arch JSON path.",
            },
            "analysis_mode": {
                "type": "string",
                "description": "Optional TraceLens analysis mode.",
                "enum": ["default", "inference"],
                "default": "inference",
            },
            "execution_mode": {
                "type": "string",
                "description": "Optional user-provided execution mode hint.",
                "enum": ["eager", "graph replay + capture"],
            },
            "capture_folder": {
                "type": "string",
                "description": "Optional graph capture folder. If supplied, graph replay + capture is recommended.",
            },
            "node": {
                "type": "string",
                "description": "Optional node name for TraceLens prompt.",
            },
            "container_name": {
                "type": "string",
                "description": "Optional container where profiling ran.",
            },
            "output_dir": {
                "type": "string",
                "description": "Optional host output directory for TraceLens artifacts.",
            },
            "max_turns": {
                "type": "integer",
                "description": "Optional maximum Hermes agent turns for the analysis workflow.",
            },
        },
    },
}


RUN_TRACELENS_ANALYSIS_SCHEMA = {
    "name": "run_tracelens_analysis",
    "description": (
        "Run TraceLens Agent Analysis in a background process to generate analysis.md "
        "from one profiler trace or multiple tensor-parallel rank traces. This can "
        "take a long time, so the tool returns immediately with status paths."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "trace_path": {
                "type": "string",
                "description": "Host-visible path to a PyTorch profiler trace .json or .json.gz. For graph replay + capture mode, this must be the graph replay trace.",
            },
            "trace_paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Host-visible paths to multiple PyTorch profiler traces, typically "
                    "one per tensor-parallel rank. When provided, VAOForce runs one TraceLens "
                    "analysis per trace and returns analysis_mds."
                ),
            },
            "reference_trace_path": {
                "type": "string",
                "description": "Optional baseline/reference trace for comparative mode.",
            },
            "platform": {
                "type": "string",
                "description": "Hardware platform for roofline analysis, for example MI300X.",
            },
            "gpu_arch_json_path": {
                "type": "string",
                "description": "Required measured TraceLens hardware baseline arch JSON generated by run_tracelens_hardware_benchmark or provided by the user. Analysis is blocked until this is available.",
            },
            "analysis_mode": {
                "type": "string",
                "description": "TraceLens analysis mode: default or inference.",
                "enum": ["default", "inference"],
                "default": "inference",
            },
            "execution_mode": {
                "type": "string",
                "description": "Inference execution mode: eager or graph replay + capture.",
                "enum": ["eager", "graph replay + capture"],
                "default": "eager",
            },
            "capture_folder": {
                "type": "string",
                "description": "Graph capture folder for graph replay + capture mode. Required when execution_mode is graph replay + capture and must be an existing directory.",
            },
            "node": {
                "type": "string",
                "description": "Node name for the TraceLens prompt. Use local if not applicable.",
                "default": "local",
            },
            "container_name": {
                "type": "string",
                "description": "Optional container name where the trace was collected.",
            },
            "output_dir": {
                "type": "string",
                "description": "Host output directory for TraceLens analysis artifacts. Defaults under the active ProjectMgr workspace when a project is active; otherwise under $VAOFORCE_HOME/tracelens_reports.",
            },
            "hermes_profile": {
                "type": "string",
                "description": "Hermes profile used to run the TraceLens analysis workflow. Defaults to current/default profile.",
            },
            "max_turns": {
                "type": "integer",
                "description": "Maximum Hermes agent turns for the analysis workflow.",
                "default": 80,
            },
            "confirmed": {
                "type": "boolean",
                "description": "Must be true only after the user confirms the trace path, platform, mode, and output directory.",
            },
            "confirmation_summary": {
                "type": "string",
                "description": "Complete analysis parameter summary confirmed by the user.",
            },
        },
        "required": ["platform", "confirmed", "confirmation_summary"],
    },
}


RUN_TRACELENS_TRACE_MERGE_SCHEMA = {
    "name": "run_tracelens_trace_merge",
    "description": (
        "Run TraceLens profiling trace merge in a background process. Supports "
        "multi-rank trace fusion via TraceLens.TraceFusion.TraceFuse and graph "
        "replay + capture merge via TraceLens graph capture merge."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "merge_mode": {
                "type": "string",
                "description": (
                    "Merge mode. Use multi-rank trace fusion for TP/distributed rank "
                    "traces. Use graph replay + capture to merge capture call-stack/shape "
                    "information into one graph replay trace."
                ),
                "enum": ["multi-rank trace fusion", "graph replay + capture"],
                "default": "multi-rank trace fusion",
            },
            "trace_path": {
                "type": "string",
                "description": "Graph replay trace path for graph replay + capture merge.",
            },
            "trace_paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Rank trace paths for multi-rank trace fusion, ordered by rank.",
            },
            "capture_folder": {
                "type": "string",
                "description": "Graph capture folder for graph replay + capture merge.",
            },
            "metadata_json_path": {
                "type": "string",
                "description": "Optional execution_details.json path. Defaults to capture_folder/execution_details.json.",
            },
            "output_dir": {
                "type": "string",
                "description": "Output directory for merge artifacts. Defaults under the active ProjectMgr workspace when a project is active; otherwise under $VAOFORCE_HOME/tracelens_merged.",
            },
            "output_path": {
                "type": "string",
                "description": "Merged trace output path. Defaults to merged_trace.json.gz or augmented_graph_trace.json.gz.",
            },
            "include_pyfunc": {
                "type": "boolean",
                "description": "Include python_function events when running multi-rank trace fusion.",
                "default": False,
            },
            "use_multiprocessing": {
                "type": "boolean",
                "description": "Use multiprocessing for multi-rank trace fusion loading.",
                "default": False,
            },
            "max_workers": {
                "type": "integer",
                "description": "Maximum workers when use_multiprocessing is true.",
            },
            "confirmed": {
                "type": "boolean",
                "description": "Must be true only after the user confirms merge mode, inputs, and output path.",
            },
            "confirmation_summary": {
                "type": "string",
                "description": "Complete trace merge parameter summary confirmed by the user.",
            },
        },
        "required": ["merge_mode", "confirmed", "confirmation_summary"],
    },
}


POLL_TRACELENS_TRACE_MERGE_SCHEMA = {
    "name": "poll_tracelens_trace_merge",
    "description": "Poll a TraceLens trace merge status_file returned by run_tracelens_trace_merge.",
    "parameters": {
        "type": "object",
        "properties": {
            "status_file": {
                "type": "string",
                "description": "TraceLens trace merge status JSON file.",
            }
        },
        "required": ["status_file"],
    },
}


RUN_TRACELENS_PERF_REPORT_SCHEMA = {
    "name": "run_tracelens_perf_report",
    "description": (
        "Run direct TraceLens performance report generation for a PyTorch profiler trace. "
        "This exposes Navi-suitable Trace2Tree, TreePerf, NN Module View, and roofline "
        "CSV/XLSX outputs without running the full agentic analysis.md workflow."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "profile_json_path": {
                "type": "string",
                "description": "Path to a PyTorch profiler trace .json or .json.gz.",
            },
            "analysis_mode": {
                "type": "string",
                "enum": ["default", "inference"],
                "default": "inference",
                "description": "Use inference for vLLM/SGLang traces; default for generic PyTorch traces.",
            },
            "gpu_arch_json_path": {
                "type": "string",
                "description": "Optional measured arch JSON for roofline metrics.",
            },
            "capture_folder": {
                "type": "string",
                "description": "Optional graph capture folder for inference graph replay + capture traces.",
            },
            "output_dir": {"type": "string", "description": "Output directory."},
            "output_csvs_dir": {
                "type": "string",
                "description": "Output CSV directory.",
            },
            "output_xlsx_path": {
                "type": "string",
                "description": "Output Excel report path.",
            },
            "enable_pseudo_ops": {"type": "boolean", "default": True},
            "group_by_parent_module": {"type": "boolean", "default": True},
            "include_call_stack": {"type": "boolean", "default": True},
            "group_by_num_kernels": {"type": "boolean", "default": True},
            "short_kernel_study": {"type": "boolean", "default": False},
            "confirmed": {
                "type": "boolean",
                "description": "Must be true only after the user confirms generating the report.",
            },
            "confirmation_summary": {
                "type": "string",
                "description": "Complete report generation summary confirmed by the user.",
            },
        },
        "required": ["profile_json_path", "confirmed", "confirmation_summary"],
    },
}


RUN_TRACELENS_MULTI_RANK_COLLECTIVE_REPORT_SCHEMA = {
    "name": "run_tracelens_multi_rank_collective_report",
    "description": (
        "Run TraceLens multi-rank NCCL/RCCL collective analysis for PyTorch traces. "
        "Useful on Navi when torch profiler traces include collective events."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "trace_dir": {
                "type": "string",
                "description": "Directory containing rank trace files.",
            },
            "trace_pattern": {
                "type": "string",
                "description": "Template path with one * placeholder for rank.",
            },
            "trace_glob": {
                "type": "string",
                "description": "Glob pattern for rank traces.",
            },
            "world_size": {"type": "integer", "description": "Number of ranks."},
            "rank_regex": {
                "type": "string",
                "description": "Regex used with trace_glob to extract rank id.",
            },
            "output_dir": {"type": "string", "description": "Output directory."},
            "output_csvs_dir": {
                "type": "string",
                "description": "Output CSV directory.",
            },
            "output_xlsx_path": {
                "type": "string",
                "description": "Output Excel report path.",
            },
            "use_multiprocessing": {"type": "boolean", "default": False},
            "max_workers": {"type": "integer"},
            "gpus_per_node": {"type": "integer"},
            "all2allv_heatmap": {"type": "boolean", "default": False},
            "confirmed": {"type": "boolean"},
            "confirmation_summary": {"type": "string"},
        },
        "required": ["world_size", "confirmed", "confirmation_summary"],
    },
}


RUN_TRACELENS_COMPARE_REPORTS_SCHEMA = {
    "name": "run_tracelens_compare_reports",
    "description": (
        "Compare two or more TraceLens performance reports (.xlsx or CSV report directories). "
        "This exposes Trace Diff-style report comparison for optimization regressions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "reports": {
                "type": "array",
                "items": {"type": "string"},
                "description": "TraceLens .xlsx files or per-sheet CSV directories to compare.",
            },
            "names": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional labels matching reports.",
            },
            "sheets": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Sheets to compare. Defaults to all.",
            },
            "output_dir": {"type": "string"},
            "output_csvs_dir": {"type": "string"},
            "output_xlsx_path": {"type": "string"},
            "confirmed": {"type": "boolean"},
            "confirmation_summary": {"type": "string"},
        },
        "required": ["reports", "confirmed", "confirmation_summary"],
    },
}


POLL_TRACELENS_CLI_JOB_SCHEMA = {
    "name": "poll_tracelens_cli_job",
    "description": "Poll a background TraceLens CLI report job.",
    "parameters": {
        "type": "object",
        "properties": {
            "status_file": {
                "type": "string",
                "description": "Status JSON returned by a TraceLens CLI job.",
            }
        },
        "required": ["status_file"],
    },
}


CHECK_TRACELENS_CONTAINER_DEPS_SCHEMA = {
    "name": "check_tracelens_container_deps",
    "description": (
        "Check whether a Docker container has TraceLens hardware benchmark dependencies: "
        "TraceLens, TraceLens microbench, torch, and triton."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {
                "type": "string",
                "description": "Docker container name to inspect.",
            },
            "python_executable": {
                "type": "string",
                "description": "Python executable inside the container.",
                "default": "python3",
            },
        },
        "required": ["container_name"],
    },
}


INSTALL_TRACELENS_CONTAINER_DEPS_SCHEMA = {
    "name": "install_tracelens_container_deps",
    "description": (
        "Install TraceLens dependencies inside a Docker container in the background. "
        "By default installs TraceLens only and relies on the container's existing "
        "torch/triton; set install_torch_triton=true only if the user confirms installing them too."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {
                "type": "string",
                "description": "Docker container name where dependencies should be installed.",
            },
            "python_executable": {
                "type": "string",
                "description": "Python executable inside the container.",
                "default": "python3",
            },
            "container_workdir": {
                "type": "string",
                "description": "Container workdir used for install logs.",
                "default": "/app/VAOForce/workdir",
            },
            "tracelens_spec": {
                "type": "string",
                "description": "pip install spec for TraceLens.",
                "default": "git+https://github.com/AMD-AGI/TraceLens.git",
            },
            "install_torch_triton": {
                "type": "boolean",
                "description": "Also install torch and triton with pip. Use only after user confirms this is appropriate for the container.",
                "default": False,
            },
            "confirmed": {
                "type": "boolean",
                "description": "Must be true only after the user confirms installing dependencies into the container.",
            },
            "confirmation_summary": {
                "type": "string",
                "description": "Complete dependency installation summary confirmed by the user.",
            },
        },
        "required": ["container_name", "confirmed", "confirmation_summary"],
    },
}


POLL_TRACELENS_CONTAINER_DEPS_INSTALL_SCHEMA = {
    "name": "poll_tracelens_container_deps_install",
    "description": "Poll a TraceLens container dependency installation job.",
    "parameters": {
        "type": "object",
        "properties": {
            "status_file": {
                "type": "string",
                "description": "Status JSON file returned by install_tracelens_container_deps.",
            },
            "tail_lines": {
                "type": "integer",
                "description": "Number of install log lines to include.",
                "default": 60,
            },
        },
        "required": ["status_file"],
    },
}


RUN_TRACELENS_HARDWARE_BENCHMARK_SCHEMA = {
    "name": "run_tracelens_hardware_benchmark",
    "description": (
        "Run TraceLens GPU microbenchmark in a background process to generate a "
        "hardware baseline arch JSON for roofline analysis. This measures achievable "
        "TFLOPS and HBM bandwidth and may take time, so it returns immediately with "
        "benchmark_pid, status_file, output_path, and log_file. Prefer running this "
        "inside the target Docker container by passing container_name, because the "
        "benchmark depends on that container's ROCm/PyTorch/Triton GPU runtime."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "platform": {
                "type": "string",
                "description": "Platform name used in the output filename, for example MI300X.",
                "default": "gpu",
            },
            "device": {
                "type": "integer",
                "description": "Logical torch device index.",
                "default": 0,
            },
            "container_name": {
                "type": "string",
                "description": (
                    "Optional Docker container name. Recommended for hardware benchmark. "
                    "For benchmark_backend=standalone, the container only needs torch with ROCm GPU access. "
                    "For benchmark_backend=tracelens, it must have TraceLens, torch, and triton."
                ),
            },
            "container_workdir": {
                "type": "string",
                "description": "Container work directory for output/logs when container_name is used.",
                "default": "/app/VAOForce/workdir",
            },
            "python_executable": {
                "type": "string",
                "description": "Python executable inside the container. Defaults to python3.",
                "default": "python3",
            },
            "skip_dependency_check": {
                "type": "boolean",
                "description": "Skip the container import check before launching benchmark.",
                "default": False,
            },
            "benchmark_backend": {
                "type": "string",
                "description": (
                    "Hardware benchmark backend. tracelens uses TraceLens.PerfModel.benchmarking.microbench. "
                    "standalone uses only torch and does not require installing TraceLens in the container. "
                    "auto uses TraceLens when available and falls back to standalone."
                ),
                "enum": ["auto", "tracelens", "standalone"],
                "default": "auto",
            },
            "output_path": {
                "type": "string",
                "description": "Output JSON path. In container mode this is a container path and should be under a mounted persistent directory such as /app/VAOForce/workdir.",
            },
            "warmup": {
                "type": "integer",
                "description": "Optional warmup iterations. TraceLens default is 30.",
            },
            "rep": {
                "type": "integer",
                "description": "Optional timing repetitions. TraceLens default is 200.",
            },
            "skip_vector": {
                "type": "boolean",
                "description": "Skip vector TFLOPS benchmark.",
                "default": False,
            },
            "skip_bandwidth": {
                "type": "boolean",
                "description": "Skip HBM bandwidth benchmark.",
                "default": False,
            },
            "allow_busy": {
                "type": "boolean",
                "description": "Allow benchmark to run even if GPU is not idle.",
                "default": False,
            },
            "shape_sweep": {
                "type": "boolean",
                "description": "Run larger shape sweep and comparison outputs.",
                "default": False,
            },
            "confirmed": {
                "type": "boolean",
                "description": "Must be true only after the user confirms running hardware microbenchmarks.",
            },
            "confirmation_summary": {
                "type": "string",
                "description": "Complete hardware benchmark summary confirmed by the user.",
            },
        },
        "required": ["confirmed", "confirmation_summary"],
    },
}


POLL_TRACELENS_HARDWARE_BENCHMARK_SCHEMA = {
    "name": "poll_tracelens_hardware_benchmark",
    "description": (
        "Poll TraceLens GPU microbenchmark status_file. When completed, returns "
        "the generated arch JSON content so it can be shown to the user before "
        "using it as gpu_arch_json_path."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "status_file": {
                "type": "string",
                "description": "Hardware benchmark status JSON file.",
            }
        },
        "required": ["status_file"],
    },
}


POLL_TRACELENS_ANALYSIS_SCHEMA = {
    "name": "poll_tracelens_analysis",
    "description": "Poll a TraceLens analysis status_file returned by run_tracelens_analysis.",
    "parameters": {
        "type": "object",
        "properties": {
            "status_file": {
                "type": "string",
                "description": "TraceLens analysis status JSON file.",
            }
        },
        "required": ["status_file"],
    },
}


READ_TRACELENS_ANALYSIS_MD_SCHEMA = {
    "name": "read_tracelens_analysis_md",
    "description": "Read one generated TraceLens analysis.md report, or multiple rank reports.",
    "parameters": {
        "type": "object",
        "properties": {
            "analysis_md": {
                "type": "string",
                "description": "Path to generated analysis.md.",
            },
            "analysis_mds": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Paths to multiple generated analysis.md reports.",
            },
        },
        "required": [],
    },
}
