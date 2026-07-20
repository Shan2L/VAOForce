from __future__ import annotations

import json
import os
import shlex
import time
from pathlib import PurePosixPath

from vaoforce_common import vaoforce_workspace
from vaoforce_common.docker_runtime import container_exec_async, container_pid_status


def validate_confirmation(params: dict) -> str | None:
    if params.get("confirmed") is not True:
        return json.dumps(
            {
                "success": False,
                "error": "Refusing to install vLLM before explicit user confirmation.",
            }
        )
    if not params.get("confirmation_summary"):
        return json.dumps(
            {
                "success": False,
                "error": "Missing confirmation_summary for the confirmed install.",
            }
        )
    return None


def build_install_command(params: dict) -> str:
    repo_url = params.get("repo_url") or "https://github.com/vllm-project/vllm.git"
    source_dir = params.get("source_dir") or "/app/VAOForce/workdir/vllm-src"
    vllm_ref = params["vllm_ref"]
    python = params.get("python_executable") or "python3"
    max_jobs = params.get("max_jobs")
    rocm_arch = params.get("rocm_arch")
    prefix_flag = " --prefix" if params.get("use_existing_torch_prefix_only") else ""
    install_requirements = params.get("install_requirements", True)

    env_exports = [
        "export VLLM_TARGET_DEVICE=rocm",
        (
            f"export MAX_JOBS={int(max_jobs)}"
            if max_jobs
            else "export MAX_JOBS=${MAX_JOBS:-$(nproc)}"
        ),
    ]
    if rocm_arch:
        env_exports.append(f"export PYTORCH_ROCM_ARCH={shlex.quote(str(rocm_arch))}")

    requirement_steps = ""
    if install_requirements:
        requirement_steps = f"""
echo '[vllm-build] Installing build requirements'
if [ -f requirements/build.txt ]; then {python} -m pip install -r requirements/build.txt; fi
if [ -f requirements/rocm.txt ]; then {python} -m pip install -r requirements/rocm.txt; fi
"""

    # AMD SMI Python bindings are normally packaged under /opt/rocm/share/amd_smi.
    # Some ROCm images vary slightly, so probe a small set of known locations.
    return f"""
set -euo pipefail
echo '[vllm-build] Started at' "$(date -Is)"
echo '[vllm-build] Python:' "$({python} --version)"
echo '[vllm-build] Existing torch:'
{python} - <<'PY'
import torch
print(torch.__version__)
print(torch.version.hip)
PY

mkdir -p {shlex.quote(str(PurePosixPath(source_dir).parent))}
if [ ! -d {shlex.quote(source_dir)}/.git ]; then
  echo '[vllm-build] Cloning vLLM from {repo_url}'
  git clone {shlex.quote(repo_url)} {shlex.quote(source_dir)}
else
  echo '[vllm-build] Updating existing vLLM checkout'
  git -C {shlex.quote(source_dir)} fetch --tags --prune
fi

cd {shlex.quote(source_dir)}
git checkout {shlex.quote(vllm_ref)}
git submodule update --init --recursive || true

echo '[vllm-build] Installing base build tools'
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y git curl wget ninja-build cmake pkg-config python3-dev python3-pip libnuma-dev build-essential

{python} -m pip install -U pip setuptools wheel packaging setuptools_scm ninja cmake

echo '[vllm-build] Installing AMD SMI Python bindings if available'
for candidate in /opt/rocm/share/amd_smi /opt/rocm/share/amd-smi /opt/rocm/libexec/rocm_smi; do
  if [ -e "$candidate/setup.py" ] || [ -e "$candidate/pyproject.toml" ]; then
    echo "[vllm-build] pip install $candidate"
    {python} -m pip install "$candidate" || true
  fi
done

echo '[vllm-build] Stripping torch requirements to use existing container torch'
{python} use_existing_torch.py{prefix_flag}

{requirement_steps}

{chr(10).join(env_exports)}
echo '[vllm-build] Build env: VLLM_TARGET_DEVICE='$VLLM_TARGET_DEVICE 'MAX_JOBS='$MAX_JOBS 'PYTORCH_ROCM_ARCH='${{PYTORCH_ROCM_ARCH:-unset}}

if [ -f setup.py ]; then
  echo '[vllm-build] Running python setup.py develop'
  {python} setup.py develop
else
  echo '[vllm-build] setup.py not found; falling back to pip install --no-build-isolation -e .'
  {python} -m pip install --no-build-isolation -e .
fi

echo '[vllm-build] Verifying vLLM import'
{python} - <<'PY'
import torch
import vllm
print('torch', torch.__version__, 'hip', torch.version.hip)
print('vllm', getattr(vllm, '__version__', 'unknown'))
PY
echo '[vllm-build] Completed at' "$(date -Is)"
"""


def install_vllm_from_source_in_container(params, **kwargs):
    del kwargs
    validation_error = validate_confirmation(params)
    if validation_error:
        return validation_error
    try:
        container_name = params["container_name"]
        vllm_ref = params["vllm_ref"]
    except KeyError as exc:
        return json.dumps(
            {"success": False, "error": f"Missing required parameter: {exc.args[0]}"}
        )

    source_dir = params.get("source_dir") or "/app/VAOForce/workdir/vllm-src"
    log_file = params.get("log_file") or (
        f"/app/VAOForce/workdir/tinyUtil_logs/vllm_build_{int(time.time())}.log"
    )
    workflow_id = f"vllm-source-install-{uuid.uuid4().hex[:12]}"
    command = build_install_command({**params, "source_dir": source_dir})
    try:
        pid = container_exec_async(container_name, command, log_file)
    except RuntimeError as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)

    return json.dumps(
        {
            "success": True,
            "message": "vLLM source install started in container.",
            "workflow_id": workflow_id,
            "workflow_pid": pid,
            "container_name": container_name,
            "vllm_ref": vllm_ref,
            "source_dir": source_dir,
            "pid": pid,
            "log_file": log_file,
            "host_workspace": str(vaoforce_workspace()),
        },
        ensure_ascii=False,
    )


def poll_vllm_source_install(params, **kwargs):
    del kwargs
    try:
        container_name = params["container_name"]
        pid = params["pid"]
    except KeyError as exc:
        return json.dumps(
            {"success": False, "error": f"Missing required parameter: {exc.args[0]}"}
        )
    try:
        status = container_pid_status(
            container_name=container_name,
            pid=pid,
            log_file=params.get("log_file"),
            tail_lines=int(params.get("tail_lines") or 80),
        )
        return json.dumps({"success": True, **status}, ensure_ascii=False)
    except RuntimeError as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)
