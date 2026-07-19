from .schema import (
    CREATE_DOCKER_CONTAINER_SCHEMA,
    GET_DEFAULT_CONTAINER_PARAMS_SCHEMA,
    REMOVE_CONTAINER_SCHEMA,
)
from .tool import (
    create_docker_container_tool,
    get_default_container_params_tool,
    remove_container_tool,
)


def register(ctx):
    ctx.register_tool(
        name="get_default_container_params",
        toolset="dockerOp",
        schema=GET_DEFAULT_CONTAINER_PARAMS_SCHEMA,
        handler=get_default_container_params_tool,
        description=(
            "Return the recommended default Docker container parameters for "
            "VAOForce ROCm/vLLM workloads so the user can confirm or edit them."
        ),
    )

    ctx.register_tool(
        name="create_docker_container",
        toolset="dockerOp",
        schema=CREATE_DOCKER_CONTAINER_SCHEMA,
        handler=create_docker_container_tool,
        description=(
            "Create and start a Docker container only after collecting all required "
            "parameters from the user, summarizing the full parameter set, and "
            "receiving explicit user confirmation."
        ),
    )

    ctx.register_tool(
        name="remove_container",
        toolset="dockerOp",
        schema=REMOVE_CONTAINER_SCHEMA,
        handler=remove_container_tool,
        description=(
            "Remove a Docker container by exact name only after summarizing the "
            "request and receiving explicit user confirmation."
        ),
    )
