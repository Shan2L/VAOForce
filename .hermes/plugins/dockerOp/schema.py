CREATE_DOCKER_CONTAINER_SCHEMA = {
    "name": "create_docker_container",
    "description": (
        "Create and start a Docker container for ROCm/vLLM workloads. "
        "You may first call get_default_container_params to get a recommended ROCm/vLLM default profile. "
        "Before calling this tool, show the full final parameter set to the user, including any defaults, and ask whether they want to change anything. "
        "When showing mounts, explicitly explain that the host workdir mount should normally be included so commands inside the container can persist business outputs back to the host. This workdir is separate from VAOForce's own log directory. "
        "Do not invent image names, tags, container names, devices, mounts, environment variables, entrypoints, or commands beyond the returned defaults or explicit user input. "
        "After collecting the complete parameter set, summarize all parameters back to the user and call this tool only after the user explicitly confirms execution."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "image_name": {
                "type": "string",
                "description": "Docker image repository/name without the tag. Use the default profile only after showing it to the user, or ask the user for this value.",
            },
            "image_tag": {
                "type": "string",
                "description": "Docker image tag. Use the default profile only after showing it to the user, or ask the user for this value.",
            },
            "container_name": {
                "type": "string",
                "description": f"Name for the Docker container. Ask the user to provide or confirm the exact name before execution. Default to VAOFORCE_container_name_`datetime_str` if not provided.",
            },
            "devices": {
                "type": "array",
                "description": "Additional device paths to expose to the container. Ask the user which devices to pass through; use [] only if the user confirms no extra devices.",
                "items": {"type": "string"},
                "default": [],
            },
            "mounts": {
                "type": "array",
                "description": "Bind mounts to attach to the container. Show the user the recommended workdir mount from the defaults and explain it persists business outputs from /app/VAOForce/workdir back to the active ProjectMgr workspace when a project is active, or to the default VAOForce workspace otherwise; remove it only if the user explicitly says they do not need persistent outputs. Ask the user for any additional source and target pairs.",
                "items": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "string"},
                        "target": {"type": "string"},
                    },
                    "required": ["source", "target"],
                },
                "default": [],
            },
            "env_vars": {
                "type": "object",
                "description": "Environment variables to set inside the container. Ask the user which variables to set; use {} only if the user confirms no environment variables.",
                "additionalProperties": {"type": "string"},
                "default": {},
            },
            "cmd": {
                "type": "array",
                "description": "Container command. Do not add a command automatically; ask the user for the exact command or leave it unset only after confirmation.",
                "items": {"type": "string"},
            },
            "entrypoint": {
                "type": "array",
                "description": "Container entrypoint. Do not add an entrypoint automatically; ask the user for the exact entrypoint or leave it unset only after confirmation.",
                "items": {"type": "string"},
            },
            "confirmed": {
                "type": "boolean",
                "description": "Must be true only after the user explicitly confirms the complete parameter summary.",
            },
            "confirmation_summary": {
                "type": "string",
                "description": "The complete parameter summary that was shown to and confirmed by the user before execution.",
            },
        },
        "required": [
            "image_name",
            "image_tag",
            "container_name",
            "confirmed",
            "confirmation_summary",
        ],
    },
}


GET_DEFAULT_CONTAINER_PARAMS_SCHEMA = {
    "name": "get_default_container_params",
    "description": (
        "Return the recommended default Docker container parameters for the VAOForce ROCm/vLLM environment. "
        "Use this to reduce user input. After receiving these defaults, show them to the user, explain the business workdir output mount points to the current ProjectMgr workspace when one is active, ask for container_name and any changes, then ask for explicit confirmation before creating the container."
    ),
    "parameters": {
        "type": "object",
        "properties": {},
    },
}


REMOVE_CONTAINER_SCHEMA = {
    "name": "remove_container",
    "description": (
        "Remove a Docker container by name. Before calling this tool, ask the user "
        "for the exact container_name, explain that the container will be removed "
        "with force=True, summarize the removal request, and call this tool only "
        "after the user explicitly confirms."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "container_name": {
                "type": "string",
                "description": "Exact Docker container name to remove. Ask the user for this value and confirm it before execution.",
            },
            "confirmed": {
                "type": "boolean",
                "description": "Must be true only after the user explicitly confirms the removal.",
            },
            "confirmation_summary": {
                "type": "string",
                "description": "The complete removal summary that was shown to and confirmed by the user before execution.",
            },
        },
        "required": ["container_name", "confirmed", "confirmation_summary"],
    },
}
