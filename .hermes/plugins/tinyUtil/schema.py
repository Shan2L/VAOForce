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
                "description": "Container path where vLLM source should live.",
                "default": "/app/VAOForce/workdir/vllm-src",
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


POLL_VLLM_SOURCE_INSTALL_SCHEMA = {
    "name": "poll_vllm_source_install",
    "description": "Poll a vLLM source installation workflow started in a container.",
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {"type": "string"},
            "pid": {"type": ["integer", "string"]},
            "log_file": {"type": "string"},
            "tail_lines": {"type": "integer", "default": 80},
        },
        "required": ["container_name", "pid"],
    },
}
