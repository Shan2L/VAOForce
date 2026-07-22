INSTALL_VLLM_FROM_SOURCE_IN_CONTAINER_SCHEMA = {
    "name": "install_vllm_from_source_in_container",
    "description": (
        "In an existing Docker container, clone or update vLLM source, checkout a tag/commit, "
        "run use_existing_torch.py so the container's existing PyTorch is preserved, install ROCm "
        "AMD SMI Python bindings and build dependencies, then install vLLM with python setup.py develop. "
        "This is a long-running asynchronous workflow."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {
                "type": "string",
                "description": "Existing Docker container name.",
            },
            "vllm_ref": {
                "type": "string",
                "description": "vLLM git tag, branch, or commit id to checkout.",
            },
            "repo_url": {
                "type": "string",
                "default": "https://github.com/vllm-project/vllm.git",
            },
            "source_dir": {
                "type": "string",
                "description": "Container path where vLLM source should live. Use /app/vllm; do not put vLLM source under /app/VAOForce/workdir, which is reserved for project logs/artifacts.",
                "default": "/app/vllm",
            },
            "python_executable": {"type": "string", "default": "python3"},
            "max_jobs": {
                "type": "integer",
                "description": "Optional MAX_JOBS for compilation.",
            },
            "rocm_arch": {
                "type": "string",
                "description": "Optional PYTORCH_ROCM_ARCH, for example gfx1100;gfx1101;gfx1102.",
            },
            "install_requirements": {"type": "boolean", "default": True},
            "use_existing_torch_prefix_only": {
                "type": "boolean",
                "default": False,
                "description": "Pass --prefix to use_existing_torch.py. Default false matches vLLM's broad torch stripping behavior.",
            },
            "log_file": {
                "type": "string",
                "description": "Container log file path.",
            },
            "confirmed": {
                "type": "boolean",
                "description": "Must be true after the user confirms this will modify the container Python environment.",
            },
            "confirmation_summary": {"type": "string"},
        },
        "required": ["container_name", "vllm_ref", "confirmed", "confirmation_summary"],
    },
}


PATCH_TRACELENS_VLLM_IN_CONTAINER_SCHEMA = {
    "name": "patch_tracelens_vllm_in_container",
    "description": (
        "Apply TraceLens vLLM profiling patch inside an existing container. The patch adds "
        "capture_torch_profiler_dir and detailed_trace_annotation profiler config support "
        "needed for graph replay + capture analysis. Requires user confirmation because it "
        "modifies the vLLM source/package in the container."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {
                "type": "string",
                "description": "Existing Docker container name.",
            },
            "source_dir": {
                "type": "string",
                "description": "Container vLLM source/repo path. Defaults to /app/vllm, falling back to imported vLLM package parent.",
                "default": "/app/vllm",
            },
            "python_executable": {"type": "string", "default": "python3"},
            "patch_version": {
                "type": "string",
                "description": "Optional vLLM patch version like v0.20.0. Required for dev builds whose vLLM.__version__ is not a released v0.14.0-v0.24.0 version.",
            },
            "allow_dev_version_guess": {
                "type": "boolean",
                "default": False,
                "description": "If true, allow best-effort patch version guessing for dev builds. Default false returns detected repo/version and asks for explicit patch_version.",
            },
            "patch_url": {
                "type": "string",
                "description": "Optional explicit TraceLens patch URL.",
            },
            "reinstall": {
                "type": "boolean",
                "default": False,
                "description": "If true, run python setup.py develop after patching. Leave false for editable installs or direct package patching.",
            },
            "confirmed": {
                "type": "boolean",
                "description": "Must be true after the user confirms this will modify vLLM files in the container.",
            },
            "confirmation_summary": {"type": "string"},
        },
        "required": ["container_name", "confirmed", "confirmation_summary"],
    },
}


CHECK_TRACELENS_VLLM_PATCH_SCHEMA = {
    "name": "check_tracelens_vllm_patch",
    "description": (
        "Check whether the active vLLM source/package in a container already contains "
        "TraceLens graph-capture profiling support. This replaces ad-hoc grep -R scans."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {
                "type": "string",
                "description": "Existing Docker container name.",
            },
            "source_dir": {
                "type": "string",
                "description": "Optional container vLLM source/repo path. If omitted or invalid, infer from imported vLLM.",
            },
            "python_executable": {"type": "string", "default": "python3"},
        },
        "required": ["container_name"],
    },
}


POLL_VLLM_SOURCE_INSTALL_SCHEMA = {
    "name": "poll_vllm_source_install",
    "description": "Poll a vLLM source installation workflow started in a container.",
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {"type": "string"},
            "pid": {"type": ["integer", "string"]},
            "workflow_id": {"type": "string"},
            "vllm_ref": {"type": "string"},
            "source_dir": {"type": "string"},
            "log_file": {"type": "string"},
            "tail_lines": {"type": "integer", "default": 80},
        },
        "required": ["container_name", "pid"],
    },
}


UNINSTALL_VLLM_IN_CONTAINER_SCHEMA = {
    "name": "uninstall_vllm_in_container",
    "description": (
        "Uninstall vLLM from an existing Docker container with pip uninstall, and optionally "
        "remove the vLLM source directory. This is a long-running asynchronous workflow."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {
                "type": "string",
                "description": "Existing Docker container name.",
            },
            "source_dir": {
                "type": "string",
                "description": "Container path of the vLLM source checkout to remove. Default /app/vllm.",
                "default": "/app/vllm",
            },
            "remove_source": {
                "type": "boolean",
                "description": "Remove source_dir after pip uninstall.",
                "default": True,
            },
            "python_executable": {"type": "string", "default": "python3"},
            "log_file": {
                "type": "string",
                "description": "Container log file path.",
            },
            "confirmed": {
                "type": "boolean",
                "description": "Must be true after the user confirms this will uninstall vLLM and may delete source files.",
            },
            "confirmation_summary": {"type": "string"},
        },
        "required": ["container_name", "confirmed", "confirmation_summary"],
    },
}


POLL_VLLM_UNINSTALL_SCHEMA = {
    "name": "poll_vllm_uninstall",
    "description": "Poll a vLLM uninstall workflow running inside a container.",
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {"type": "string"},
            "pid": {"type": ["integer", "string"]},
            "workflow_id": {"type": "string"},
            "source_dir": {"type": "string"},
            "log_file": {"type": "string"},
            "tail_lines": {"type": "integer", "default": 80},
        },
        "required": ["container_name", "pid"],
    },
}


PULL_DOCKER_IMAGE_SCHEMA = {
    "name": "pull_docker_image",
    "description": "Asynchronously pull a Docker image on the host and record progress in the active project.",
    "parameters": {
        "type": "object",
        "properties": {
            "image_name": {
                "type": "string",
                "description": "Docker image repository/name without tag.",
            },
            "image_tag": {
                "type": "string",
                "description": "Docker image tag.",
                "default": "latest",
            },
            "log_file": {
                "type": "string",
                "description": "Optional host log file path.",
            },
            "confirmed": {
                "type": "boolean",
                "description": "Must be true after user confirms pulling the image.",
            },
            "confirmation_summary": {"type": "string"},
        },
        "required": ["image_name", "confirmed", "confirmation_summary"],
    },
}


POLL_DOCKER_IMAGE_PULL_SCHEMA = {
    "name": "poll_docker_image_pull",
    "description": "Poll a Docker image pull workflow running on the host.",
    "parameters": {
        "type": "object",
        "properties": {
            "pid": {"type": ["integer", "string"]},
            "workflow_id": {"type": "string"},
            "image": {"type": "string"},
            "log_file": {"type": "string"},
            "tail_lines": {"type": "integer", "default": 80},
        },
        "required": ["pid"],
    },
}
