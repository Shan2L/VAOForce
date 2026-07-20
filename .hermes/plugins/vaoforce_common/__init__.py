"""Shared helpers for VAOForce Hermes plugins."""

from __future__ import annotations

import json
import os
from pathlib import Path

CONTAINER_WORKDIR = "/app/VAOForce/workdir"


def vaoforce_home() -> Path:
    return Path(os.getenv("VAOFORCE_HOME", Path.home() / ".vaoforce")).expanduser()


def active_project_workspace() -> Path | None:
    index_path = vaoforce_home() / "projects" / "project_index.json"
    if not index_path.exists():
        return None
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
        active_uuid = index.get("active_uuid")
        if not active_uuid:
            return None
        meta = (index.get("projects") or {}).get(active_uuid) or {}
        workspace = meta.get("workspace")
        if workspace:
            return Path(workspace).expanduser()
    except (OSError, json.JSONDecodeError):
        return None
    return None


def vaoforce_workspace() -> Path:
    """Return the active project workspace, falling back to VAOFORCE_HOME."""
    return active_project_workspace() or vaoforce_home()


def vaoforce_output_dir(*parts: str) -> Path:
    path = vaoforce_workspace().joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_workdir_mount() -> dict[str, str]:
    workspace = vaoforce_workspace()
    workspace.mkdir(parents=True, exist_ok=True)
    return {
        "source": str(workspace),
        "target": CONTAINER_WORKDIR,
    }
