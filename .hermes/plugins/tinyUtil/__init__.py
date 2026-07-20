import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parents[3]
for path in (PLUGIN_ROOT, APP_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from .schema import (
    INSTALL_VLLM_FROM_SOURCE_IN_CONTAINER_SCHEMA,
    POLL_VLLM_SOURCE_INSTALL_SCHEMA,
)
from .tool import install_vllm_from_source_in_container, poll_vllm_source_install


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
