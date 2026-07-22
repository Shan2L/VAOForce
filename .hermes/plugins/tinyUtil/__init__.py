import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parents[3]
for path in (PLUGIN_ROOT, APP_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from .schema import (
    CHECK_TRACELENS_VLLM_PATCH_SCHEMA,
    INSTALL_VLLM_FROM_SOURCE_IN_CONTAINER_SCHEMA,
    PATCH_TRACELENS_VLLM_IN_CONTAINER_SCHEMA,
    POLL_DOCKER_IMAGE_PULL_SCHEMA,
    POLL_VLLM_SOURCE_INSTALL_SCHEMA,
    POLL_VLLM_UNINSTALL_SCHEMA,
    PULL_DOCKER_IMAGE_SCHEMA,
    UNINSTALL_VLLM_IN_CONTAINER_SCHEMA,
)
from .tool import (
    check_tracelens_vllm_patch,
    install_vllm_from_source_in_container,
    patch_tracelens_vllm_in_container,
    poll_docker_image_pull,
    poll_vllm_source_install,
    poll_vllm_uninstall,
    pull_docker_image_tool,
    uninstall_vllm_in_container,
)


def register(ctx):
    ctx.register_tool(
        name="install_vllm_from_source_in_container",
        toolset="tinyUtil",
        schema=INSTALL_VLLM_FROM_SOURCE_IN_CONTAINER_SCHEMA,
        handler=install_vllm_from_source_in_container,
        description=(
            "Build/install vLLM from source inside an existing ROCm container while preserving existing PyTorch."
        ),
    )
    ctx.register_tool(
        name="poll_vllm_source_install",
        toolset="tinyUtil",
        schema=POLL_VLLM_SOURCE_INSTALL_SCHEMA,
        handler=poll_vllm_source_install,
        description="Poll vLLM source installation running inside a container.",
    )
    ctx.register_tool(
        name="check_tracelens_vllm_patch",
        toolset="tinyUtil",
        schema=CHECK_TRACELENS_VLLM_PATCH_SCHEMA,
        handler=check_tracelens_vllm_patch,
        description="Check whether container vLLM has TraceLens graph-capture profiling patch.",
    )
    ctx.register_tool(
        name="patch_tracelens_vllm_in_container",
        toolset="tinyUtil",
        schema=PATCH_TRACELENS_VLLM_IN_CONTAINER_SCHEMA,
        handler=patch_tracelens_vllm_in_container,
        description="Apply TraceLens vLLM graph-capture profiling patch inside a container.",
    )
    ctx.register_tool(
        name="uninstall_vllm_in_container",
        toolset="tinyUtil",
        schema=UNINSTALL_VLLM_IN_CONTAINER_SCHEMA,
        handler=uninstall_vllm_in_container,
        description="Uninstall vLLM from an existing container and optionally remove source files.",
    )
    ctx.register_tool(
        name="poll_vllm_uninstall",
        toolset="tinyUtil",
        schema=POLL_VLLM_UNINSTALL_SCHEMA,
        handler=poll_vllm_uninstall,
        description="Poll vLLM uninstall running inside a container.",
    )
    ctx.register_tool(
        name="pull_docker_image",
        toolset="tinyUtil",
        schema=PULL_DOCKER_IMAGE_SCHEMA,
        handler=pull_docker_image_tool,
        description="Asynchronously pull a Docker image on the host.",
    )
    ctx.register_tool(
        name="poll_docker_image_pull",
        toolset="tinyUtil",
        schema=POLL_DOCKER_IMAGE_PULL_SCHEMA,
        handler=poll_docker_image_pull,
        description="Poll a Docker image pull workflow running on the host.",
    )
