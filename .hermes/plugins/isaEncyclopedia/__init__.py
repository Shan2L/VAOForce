import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parents[3]
for path in (PLUGIN_ROOT, APP_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from .schema import (
    BUILD_ISA_DATABASE_SCHEMA,
    LOOKUP_AMD_ISA_INSTRUCTION_SCHEMA,
    SEARCH_AMD_ISA_SCHEMA,
)
from .tool import build_isa_database, lookup_amd_isa_instruction, search_amd_isa


def register(ctx):
    ctx.register_tool(
        name="build_isa_database",
        toolset="isaEncyclopedia",
        schema=BUILD_ISA_DATABASE_SCHEMA,
        handler=build_isa_database,
        description="Build RDNA ISA SQLite lookup databases from PDF references.",
    )
    ctx.register_tool(
        name="lookup_amd_isa_instruction",
        toolset="isaEncyclopedia",
        schema=LOOKUP_AMD_ISA_INSTRUCTION_SCHEMA,
        handler=lookup_amd_isa_instruction,
        description="Look up an AMD ISA instruction with PDF-backed snippets.",
    )
    ctx.register_tool(
        name="search_amd_isa",
        toolset="isaEncyclopedia",
        schema=SEARCH_AMD_ISA_SCHEMA,
        handler=search_amd_isa,
        description="Search indexed RDNA ISA snippets.",
    )
