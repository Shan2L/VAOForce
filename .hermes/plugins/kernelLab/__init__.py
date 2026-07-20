import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parents[3]
for path in (PLUGIN_ROOT, APP_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from .schema import CREATE_KERNEL_LAB_WORKSPACE_SCHEMA
from .tool import create_kernel_lab_workspace


def register(ctx):
    ctx.register_tool(
        name="create_kernel_lab_workspace",
        toolset="kernelLab",
        schema=CREATE_KERNEL_LAB_WORKSPACE_SCHEMA,
        handler=create_kernel_lab_workspace,
        description=(
            "Create an isolated correctness and benchmark workspace from an op report."
        ),
    )
