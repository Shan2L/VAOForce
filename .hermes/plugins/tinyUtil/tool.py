from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
import uuid
from pathlib import PurePosixPath

from vaoforce_common import vaoforce_workspace
from vaoforce_common.docker_runtime import (
    container_exec_async,
    container_pid_status,
    get_docker_client,
)

DEFAULT_VLLM_SOURCE_DIR = "/app/vllm"
TRACE_LENS_VLLM_PATCH_BASE_URL = (
    "https://raw.githubusercontent.com/AMD-AGI/TraceLens/main/"
    "examples/custom_workflows/inference_analysis/vllm_patches"
)
SUPPORTED_TRACELENS_VLLM_PATCHES = {
    "v0.14.0",
    "v0.15.0",
    "v0.16.0",
    "v0.17.0",
    "v0.18.0",
    "v0.19.0",
    "v0.20.0",
    "v0.21.0",
    "v0.22.0",
    "v0.23.0",
    "v0.24.0",
}


def validate_confirmation(params: dict, action: str = "run") -> str | None:
    if params.get("confirmed") is not True:
        return json.dumps(
            {
                "success": False,
                "error": f"Refusing to {action} before explicit user confirmation.",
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


def normalize_vllm_source_dir(source_dir: str | None) -> tuple[str, str | None]:
    requested = source_dir or DEFAULT_VLLM_SOURCE_DIR
    if requested.startswith("/app/VAOForce/workdir"):
        return (
            DEFAULT_VLLM_SOURCE_DIR,
            (
                f"source_dir {requested} is under /app/VAOForce/workdir; "
                f"using {DEFAULT_VLLM_SOURCE_DIR} instead so vLLM source does not pollute the project workspace."
            ),
        )
    return requested, None


def patch_version_from_vllm_version(version: str | None) -> str | None:
    if not version:
        return None
    match = re.search(r"(\d+\.\d+)", str(version))
    if not match:
        return None
    return f"v{match.group(1)}.0"


def tracelens_patch_url(version: str) -> str:
    clean = version if version.startswith("v") else f"v{version}"
    return f"{TRACE_LENS_VLLM_PATCH_BASE_URL}/config_vllm_{clean}.patch"


def check_tracelens_vllm_patch(params, **kwargs):
    del kwargs
    container_name = params.get("container_name")
    if not container_name:
        return json.dumps({"success": False, "error": "container_name is required"})
    source_dir = params.get("source_dir") or ""
    python_executable = params.get("python_executable") or "python3"
    script = r"""
set -euo pipefail
python_exe=__PYTHON_EXE__
source_dir=__SOURCE_DIR__
$python_exe - <<'PY'
import importlib.util
import json
import os
import pathlib
import subprocess

source_dir = os.environ.get("SOURCE_DIR", "")
spec = importlib.util.find_spec("vllm")
payload = {"success": True}
if not spec or not spec.origin:
    payload.update({"patched": False, "error": "vLLM import spec not found"})
    print(json.dumps(payload, ensure_ascii=False))
    raise SystemExit(0)
try:
    import vllm
    payload["vllm_version"] = getattr(vllm, "__version__", None)
except Exception as exc:
    payload["vllm_version_error"] = str(exc)
origin = pathlib.Path(spec.origin).resolve()
import_repo = origin.parent.parent
repo = pathlib.Path(source_dir).expanduser() if source_dir else import_repo
if not (repo / "vllm" / "config" / "profiler.py").exists():
    repo = import_repo
payload["import_origin"] = str(origin)
payload["source_dir"] = str(repo)
try:
    payload["git_commit"] = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()
except Exception:
    payload["git_commit"] = None

files = {
    "profiler": repo / "vllm" / "config" / "profiler.py",
    "gpu_model_runner": repo / "vllm" / "v1" / "worker" / "gpu_model_runner.py",
    "gpu_worker": repo / "vllm" / "v1" / "worker" / "gpu_worker.py",
}
keys = [
    "capture_torch_profiler_dir",
    "detailed_trace_annotation",
    "execution_details",
    "TraceLens",
]
found = {key: False for key in keys}
matches = []
for label, path in files.items():
    if not path.exists():
        matches.append({"file": str(path), "exists": False})
        continue
    for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        hits = [key for key in keys if key in line]
        if hits:
            for key in hits:
                found[key] = True
            matches.append({
                "file": str(path),
                "line": lineno,
                "text": line.strip()[:240],
                "hits": hits,
            })
patched = bool(found["capture_torch_profiler_dir"] and found["detailed_trace_annotation"])
payload.update({
    "patched": patched,
    "found": found,
    "missing_required": [
        key for key in ("capture_torch_profiler_dir", "detailed_trace_annotation")
        if not found[key]
    ],
    "matches": matches[:80],
    "next_action": None if patched else {
        "tool_name": "patch_tracelens_vllm_in_container",
        "summary": "Apply TraceLens vLLM graph-capture profiling patch before graph-mode profiling.",
        "parameters": {
            "container_name": os.environ.get("CONTAINER_NAME"),
            "source_dir": str(repo),
            "confirmed": False,
        },
    },
})
print(json.dumps(payload, ensure_ascii=False))
PY
"""
    command = script.replace("__PYTHON_EXE__", shlex.quote(python_executable)).replace(
        "__SOURCE_DIR__", shlex.quote(source_dir)
    )
    command = (
        f"export SOURCE_DIR={shlex.quote(source_dir)}; "
        f"export CONTAINER_NAME={shlex.quote(container_name)}; " + command
    )
    try:
        docker_client = get_docker_client()
        container = docker_client.containers.get(container_name)
        result = container.exec_run(f"bash -lc {shlex.quote(command)}")
        output = (
            getattr(result, "output", b"").decode("utf-8", errors="replace").strip()
        )
        exit_code = getattr(result, "exit_code", 1)
    except RuntimeError as exc:
        if "Docker Python SDK is not installed" not in str(exc):
            raise
        completed = subprocess.run(
            ["docker", "exec", container_name, "bash", "-lc", command],
            text=True,
            capture_output=True,
            timeout=30,
        )
        output = (completed.stdout + completed.stderr).strip()
        exit_code = completed.returncode
    if exit_code != 0:
        return json.dumps({"success": False, "error": output}, ensure_ascii=False)
    try:
        return json.dumps(json.loads(output.splitlines()[-1]), ensure_ascii=False)
    except (IndexError, json.JSONDecodeError) as exc:
        return json.dumps(
            {"success": False, "error": str(exc), "output": output},
            ensure_ascii=False,
        )


def active_project_code() -> str | None:
    try:
        from ProjectMgr.tool import get_active_project

        payload = json.loads(get_active_project({}))
        project = payload.get("active_project")
        return project.get("code") if project else None
    except Exception:
        return None


def record_project_step_best_effort(params: dict) -> None:
    code = active_project_code()
    if not code:
        return
    try:
        from ProjectMgr.tool import record_project_step

        record_project_step({"code": code, **params})
    except Exception:
        return


def vllm_install_project_step(
    *,
    workflow_id: str,
    container_name: str,
    vllm_ref: str | None,
    source_dir: str | None,
    pid: int | str,
    log_file: str | None,
    status: str,
    summary: str,
    details: str,
) -> None:
    record_project_step_best_effort(
        {
            "step_id": f"vllm-install-{workflow_id}",
            "title": f"Install vLLM from source ({vllm_ref or 'unknown ref'})",
            "status": status,
            "summary": summary,
            "details": details,
            "artifacts": [
                artifact
                for artifact in [
                    {
                        "path": log_file,
                        "kind": "log",
                        "description": "vLLM source install log inside container",
                    },
                    {
                        "path": source_dir,
                        "kind": "source_dir",
                        "description": "vLLM source checkout inside container",
                    },
                ]
                if artifact.get("path")
            ],
            "tool_refs": [
                {
                    "tool": "install_vllm_from_source_in_container",
                    "workflow_id": workflow_id,
                    "container_name": container_name,
                    "vllm_ref": vllm_ref,
                    "pid": pid,
                    "log_file": log_file,
                }
            ],
        }
    )


def vllm_uninstall_project_step(
    *,
    workflow_id: str,
    container_name: str,
    source_dir: str | None,
    pid: int | str,
    log_file: str | None,
    status: str,
    summary: str,
    details: str,
) -> None:
    record_project_step_best_effort(
        {
            "step_id": f"vllm-uninstall-{workflow_id}",
            "title": "Uninstall vLLM from container",
            "status": status,
            "summary": summary,
            "details": details,
            "artifacts": [
                artifact
                for artifact in [
                    {
                        "path": log_file,
                        "kind": "log",
                        "description": "vLLM uninstall log inside container",
                    },
                    {
                        "path": source_dir,
                        "kind": "source_dir",
                        "description": "Removed vLLM source directory inside container",
                    },
                ]
                if artifact.get("path")
            ],
            "tool_refs": [
                {
                    "tool": "uninstall_vllm_in_container",
                    "workflow_id": workflow_id,
                    "container_name": container_name,
                    "pid": pid,
                    "log_file": log_file,
                }
            ],
        }
    )


def docker_pull_project_step(
    *,
    workflow_id: str,
    image: str,
    pid: int | str,
    log_file: str | None,
    status: str,
    summary: str,
    details: str,
) -> None:
    record_project_step_best_effort(
        {
            "step_id": f"docker-pull-{workflow_id}",
            "title": f"Pull Docker image {image}",
            "status": status,
            "summary": summary,
            "details": details,
            "artifacts": (
                [
                    {
                        "path": log_file,
                        "kind": "log",
                        "description": "Docker pull log on host",
                    }
                ]
                if log_file
                else []
            ),
            "tool_refs": [
                {
                    "tool": "pull_docker_image",
                    "workflow_id": workflow_id,
                    "image": image,
                    "pid": pid,
                    "log_file": log_file,
                }
            ],
        }
    )


def build_install_command(params: dict) -> str:
    repo_url = params.get("repo_url") or "https://github.com/vllm-project/vllm.git"
    source_dir, _source_dir_warning = normalize_vllm_source_dir(
        params.get("source_dir")
    )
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


def patch_tracelens_vllm_in_container(params, **kwargs):
    del kwargs
    validation_error = validate_confirmation(params, "patch vLLM")
    if validation_error:
        return validation_error
    container_name = params.get("container_name")
    if not container_name:
        return json.dumps({"success": False, "error": "container_name is required"})
    source_dir, source_warning = normalize_vllm_source_dir(params.get("source_dir"))
    python_executable = params.get("python_executable") or "python3"
    patch_version = params.get("patch_version")
    patch_url = params.get("patch_url")
    reinstall = bool(params.get("reinstall"))
    allow_dev_version_guess = bool(params.get("allow_dev_version_guess"))

    detect_version = (
        f"{shlex.quote(python_executable)} - <<'PY'\n"
        "import re\n"
        "try:\n"
        "    import vllm\n"
        "    raw = getattr(vllm, '__version__', '') or ''\n"
        "except Exception:\n"
        "    raw = ''\n"
        "if 'dev' in raw or '+' in raw:\n"
        "    print('')\n"
        "    raise SystemExit(0)\n"
        "m = re.search(r'(\\d+\\.\\d+)', raw)\n"
        "print(f'v{m.group(1)}.0' if m else '')\n"
        "PY"
    )
    detect_repo = (
        f"{shlex.quote(python_executable)} - <<'PY'\n"
        "import importlib.util, pathlib\n"
        "spec = importlib.util.find_spec('vllm')\n"
        "if not spec or not spec.origin:\n"
        "    raise SystemExit('vLLM import spec not found')\n"
        "print(pathlib.Path(spec.origin).resolve().parent.parent)\n"
        "PY"
    )
    inspect_cmd = (
        f"{shlex.quote(python_executable)} - <<'PY'\n"
        "import importlib.util, json, pathlib, subprocess\n"
        "spec = importlib.util.find_spec('vllm')\n"
        "payload = {'ok': bool(spec and spec.origin)}\n"
        "if spec and spec.origin:\n"
        "    try:\n"
        "        import vllm\n"
        "        payload['version'] = getattr(vllm, '__version__', None)\n"
        "    except Exception as exc:\n"
        "        payload['version_error'] = str(exc)\n"
        "    origin = pathlib.Path(spec.origin).resolve()\n"
        "    repo = origin.parent.parent\n"
        "    payload.update({'origin': str(origin), 'repo': str(repo)})\n"
        "    try:\n"
        "        payload['git_commit'] = subprocess.check_output(['git','-C',str(repo),'rev-parse','--short','HEAD'], text=True).strip()\n"
        "    except Exception as exc:\n"
        "        payload['git_error'] = str(exc)\n"
        "print(json.dumps(payload, ensure_ascii=False))\n"
        "PY"
    )
    script = [
        "set -euo pipefail",
        "inspect_json=$(" + inspect_cmd + ")",
        'echo "inspect_json=$inspect_json"',
        f"repo={shlex.quote(source_dir)}",
        'if [ ! -e "$repo/vllm/config/profiler.py" ]; then repo=$('
        + detect_repo
        + "); fi",
        'if [ ! -e "$repo/vllm/config/profiler.py" ]; then echo "Could not find vllm/config/profiler.py"; exit 2; fi',
        'cd "$repo"',
        'echo "repo=$repo"',
        'if grep -q "capture_torch_profiler_dir" vllm/config/profiler.py && grep -q "detailed_trace_annotation" vllm/config/profiler.py; then echo "PATCH_STATUS=already_applied"; exit 0; fi',
        f"version={shlex.quote(str(patch_version or ''))}",
        'if [ -z "$version" ]; then version=$(' + detect_version + "); fi",
        (
            'if [ -z "$version" ]; then '
            + (
                'version="v0.24.0"; echo "DEV_VERSION_GUESS=v0.24.0"; '
                if allow_dev_version_guess
                else 'echo "Could not detect a released vLLM version. This looks like a dev build; pass source_dir for the detected repo and explicit patch_version like v0.24.0, or set allow_dev_version_guess=true."; exit 3; '
            )
            + "fi"
        ),
        'case "$version" in v0.14.0|v0.15.0|v0.16.0|v0.17.0|v0.18.0|v0.19.0|v0.20.0|v0.21.0|v0.22.0|v0.23.0|v0.24.0) ;; *) echo "Unsupported TraceLens vLLM patch version: $version"; exit 4;; esac',
        f"patch_url={shlex.quote(str(patch_url or ''))}",
        f'if [ -z "$patch_url" ]; then patch_url="{TRACE_LENS_VLLM_PATCH_BASE_URL}/config_vllm_${{version}}.patch"; fi',
        'patch_file="/tmp/config_vllm_${version}.patch"',
        'echo "patch_url=$patch_url"',
        'export PATCH_URL="$patch_url"',
        'export PATCH_FILE="$patch_file"',
        f"{shlex.quote(python_executable)} - <<'PY'\n"
        "import os\n"
        "from urllib.request import urlretrieve\n"
        "url = os.environ['PATCH_URL']\n"
        "path = os.environ['PATCH_FILE']\n"
        "urlretrieve(url, path)\n"
        "print('downloaded=' + path)\n"
        "PY",
        'if git apply --check "$patch_file"; then git apply "$patch_file"; else echo "git apply --check failed"; exit 5; fi',
        'grep -q "capture_torch_profiler_dir" vllm/config/profiler.py',
        'grep -q "detailed_trace_annotation" vllm/config/profiler.py',
    ]
    if reinstall:
        script.append(
            f"if [ -f setup.py ]; then {shlex.quote(python_executable)} setup.py develop; "
            f"else {shlex.quote(python_executable)} -m pip install -e .; fi"
        )
    script.extend(['echo "PATCH_STATUS=applied"', 'echo "PATCH_VERSION=$version"'])
    command = "\n".join(script)
    docker_client = get_docker_client()
    container = docker_client.containers.get(container_name)
    result = container.exec_run(f"bash -lc {shlex.quote(command)}")
    output = getattr(result, "output", b"").decode("utf-8", errors="replace")
    exit_code = int(getattr(result, "exit_code", 1))
    success = exit_code == 0
    status = (
        "already_applied"
        if "PATCH_STATUS=already_applied" in output
        else "applied" if success else "failed"
    )
    if success:
        record_project_step_best_effort(
            {
                "step_id": f"tracelens-vllm-patch-{container_name}",
                "title": "TraceLens vLLM patch applied",
                "status": "completed",
                "summary": f"TraceLens vLLM profiling patch {status} in container {container_name}.",
                "details": output[-4000:],
                "tool_refs": [{"tool": "tinyUtil.patch_tracelens_vllm_in_container"}],
            }
        )
    return json.dumps(
        {
            "success": success,
            "container_name": container_name,
            "source_dir": source_dir,
            "source_warning": source_warning,
            "status": status,
            "exit_code": exit_code,
            "output": output[-12000:],
            "notes": [
                "Restart any running vLLM server so the patched code is imported.",
                "Then retry torch profiling with capture_torch_profiler_dir and detailed_trace_annotation.",
            ],
        },
        ensure_ascii=False,
    )


def install_vllm_from_source_in_container(params, **kwargs):
    del kwargs
    validation_error = validate_confirmation(params, "install vLLM")
    if validation_error:
        return validation_error
    try:
        container_name = params["container_name"]
        vllm_ref = params["vllm_ref"]
    except KeyError as exc:
        return json.dumps(
            {"success": False, "error": f"Missing required parameter: {exc.args[0]}"}
        )

    source_dir, source_dir_warning = normalize_vllm_source_dir(params.get("source_dir"))
    log_file = params.get("log_file") or (
        f"/app/VAOForce/workdir/tinyUtil_logs/vllm_build_{int(time.time())}.log"
    )
    workflow_id = f"vllm-source-install-{uuid.uuid4().hex[:12]}"
    command = build_install_command({**params, "source_dir": source_dir})
    try:
        pid = container_exec_async(container_name, command, log_file)
    except RuntimeError as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)

    vllm_install_project_step(
        workflow_id=workflow_id,
        container_name=container_name,
        vllm_ref=vllm_ref,
        source_dir=source_dir,
        pid=pid,
        log_file=log_file,
        status="in_progress",
        summary=f"Started vLLM source install for ref {vllm_ref}.",
        details=(
            f"Container {container_name}; source_dir={source_dir}; pid={pid}; "
            "workflow is running asynchronously."
        ),
    )

    return json.dumps(
        {
            "success": True,
            "message": "vLLM source install started in container.",
            "workflow_id": workflow_id,
            "workflow_pid": pid,
            "container_name": container_name,
            "vllm_ref": vllm_ref,
            "source_dir": source_dir,
            "source_dir_warning": source_dir_warning,
            "pid": pid,
            "log_file": log_file,
            "host_workspace": str(vaoforce_workspace()),
        },
        ensure_ascii=False,
    )


def build_uninstall_command(params: dict) -> str:
    source_dir, _source_dir_warning = normalize_vllm_source_dir(
        params.get("source_dir")
    )
    python = params.get("python_executable") or "python3"
    remove_source = params.get("remove_source", True)
    remove_source_step = (
        f"""
if [ -e {shlex.quote(source_dir)} ]; then
  echo '[vllm-uninstall] Removing source dir {source_dir}'
  rm -rf {shlex.quote(source_dir)}
else
  echo '[vllm-uninstall] Source dir not found: {source_dir}'
fi
"""
        if remove_source
        else "echo '[vllm-uninstall] Source dir removal skipped'\n"
    )
    return f"""
set -euo pipefail
echo '[vllm-uninstall] Started at' "$(date -Is)"
echo '[vllm-uninstall] Python:' "$({python} --version)"
echo '[vllm-uninstall] Current vLLM import before uninstall:'
{python} - <<'PY' || true
try:
    import vllm
    print(getattr(vllm, '__version__', 'unknown'), getattr(vllm, '__file__', 'unknown'))
except Exception as exc:
    print(type(exc).__name__ + ':', exc)
PY

echo '[vllm-uninstall] pip uninstall vllm'
{python} -m pip uninstall -y vllm || true

{remove_source_step}

echo '[vllm-uninstall] Verifying vLLM import after uninstall:'
{python} - <<'PY'
try:
    import vllm
except Exception as exc:
    print(type(exc).__name__ + ':', exc)
    raise SystemExit(0)
else:
    print('vllm still importable:', getattr(vllm, '__version__', 'unknown'), getattr(vllm, '__file__', 'unknown'))
    raise SystemExit(2)
PY
echo '[vllm-uninstall] Completed at' "$(date -Is)"
"""


def uninstall_vllm_in_container(params, **kwargs):
    del kwargs
    validation_error = validate_confirmation(params, "uninstall vLLM")
    if validation_error:
        return validation_error
    try:
        container_name = params["container_name"]
    except KeyError as exc:
        return json.dumps(
            {"success": False, "error": f"Missing required parameter: {exc.args[0]}"}
        )

    source_dir, source_dir_warning = normalize_vllm_source_dir(params.get("source_dir"))
    log_file = params.get("log_file") or (
        f"/app/VAOForce/workdir/tinyUtil_logs/vllm_uninstall_{int(time.time())}.log"
    )
    workflow_id = f"vllm-uninstall-{uuid.uuid4().hex[:12]}"
    command = build_uninstall_command({**params, "source_dir": source_dir})
    try:
        pid = container_exec_async(container_name, command, log_file)
    except RuntimeError as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)

    vllm_uninstall_project_step(
        workflow_id=workflow_id,
        container_name=container_name,
        source_dir=source_dir,
        pid=pid,
        log_file=log_file,
        status="in_progress",
        summary="Started vLLM uninstall workflow.",
        details=(
            f"Container {container_name}; source_dir={source_dir}; pid={pid}; "
            "workflow is running asynchronously."
        ),
    )

    return json.dumps(
        {
            "success": True,
            "message": "vLLM uninstall started in container.",
            "workflow_id": workflow_id,
            "workflow_pid": pid,
            "container_name": container_name,
            "source_dir": source_dir,
            "source_dir_warning": source_dir_warning,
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
        log_tail = status.get("log_tail") or ""
        workflow_id = params.get("workflow_id") or f"pid-{pid}"
        vllm_ref = params.get("vllm_ref")
        source_dir = params.get("source_dir")
        if status.get("running"):
            project_status = "in_progress"
            summary = (
                f"vLLM source install is still running for ref {vllm_ref or 'unknown'}."
            )
        elif "[vllm-build] Completed" in log_tail:
            project_status = "completed"
            summary = f"vLLM source install completed for ref {vllm_ref or 'unknown'}."
        else:
            project_status = "blocked"
            summary = f"vLLM source install stopped before completion marker for ref {vllm_ref or 'unknown'}."
        vllm_install_project_step(
            workflow_id=workflow_id,
            container_name=container_name,
            vllm_ref=vllm_ref,
            source_dir=source_dir,
            pid=pid,
            log_file=params.get("log_file"),
            status=project_status,
            summary=summary,
            details=(
                f"running={status.get('running')}; completed={status.get('completed')}; "
                f"descendant_pids={status.get('descendant_pids')}"
            ),
        )
        return json.dumps(
            {
                "success": True,
                "workflow_id": workflow_id,
                "project_status": project_status,
                **status,
            },
            ensure_ascii=False,
        )
    except RuntimeError as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)


def poll_vllm_uninstall(params, **kwargs):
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
        log_tail = status.get("log_tail") or ""
        workflow_id = params.get("workflow_id") or f"pid-{pid}"
        source_dir = params.get("source_dir")
        if status.get("running"):
            project_status = "in_progress"
            summary = "vLLM uninstall is still running."
        elif "[vllm-uninstall] Completed" in log_tail:
            project_status = "completed"
            summary = "vLLM uninstall completed."
        else:
            project_status = "blocked"
            summary = "vLLM uninstall stopped before completion marker."
        vllm_uninstall_project_step(
            workflow_id=workflow_id,
            container_name=container_name,
            source_dir=source_dir,
            pid=pid,
            log_file=params.get("log_file"),
            status=project_status,
            summary=summary,
            details=(
                f"running={status.get('running')}; completed={status.get('completed')}; "
                f"descendant_pids={status.get('descendant_pids')}"
            ),
        )
        return json.dumps(
            {
                "success": True,
                "workflow_id": workflow_id,
                "project_status": project_status,
                **status,
            },
            ensure_ascii=False,
        )
    except RuntimeError as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)


def pull_docker_image_tool(params, **kwargs):
    del kwargs
    validation_error = validate_confirmation(params, "pull Docker image")
    if validation_error:
        return validation_error
    try:
        image_name = params["image_name"]
    except KeyError as exc:
        return json.dumps(
            {"success": False, "error": f"Missing required parameter: {exc.args[0]}"}
        )
    image_tag = params.get("image_tag") or "latest"
    image = f"{image_name}:{image_tag}"
    workflow_id = f"docker-pull-{uuid.uuid4().hex[:12]}"
    log_file = params.get("log_file") or str(
        vaoforce_workspace() / "tinyUtil_logs" / f"{workflow_id}.log"
    )
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    log_handle = open(log_file, "a", encoding="utf-8", buffering=1)
    command = ["docker", "pull", image]
    process = subprocess.Popen(
        command,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log_handle.close()
    docker_pull_project_step(
        workflow_id=workflow_id,
        image=image,
        pid=process.pid,
        log_file=log_file,
        status="in_progress",
        summary=f"Started pulling Docker image {image}.",
        details=f"Host PID {process.pid}; log_file={log_file}",
    )
    return json.dumps(
        {
            "success": True,
            "message": "Docker image pull started.",
            "workflow_id": workflow_id,
            "workflow_pid": process.pid,
            "pid": process.pid,
            "image": image,
            "log_file": log_file,
        },
        ensure_ascii=False,
    )


def poll_docker_image_pull(params, **kwargs):
    del kwargs
    try:
        pid = int(params["pid"])
    except KeyError as exc:
        return json.dumps(
            {"success": False, "error": f"Missing required parameter: {exc.args[0]}"}
        )
    workflow_id = params.get("workflow_id") or f"pid-{pid}"
    image = params.get("image") or "unknown image"
    log_file = params.get("log_file")
    try:
        os.kill(pid, 0)
        running = True
    except ProcessLookupError:
        running = False
    except PermissionError:
        running = True
    log_tail = ""
    if log_file and os.path.exists(log_file):
        with open(log_file, "r", encoding="utf-8", errors="replace") as handle:
            lines = handle.readlines()
        log_tail = "".join(lines[-int(params.get("tail_lines") or 80) :])
    success_marker = (
        "Downloaded newer image" in log_tail or "Image is up to date" in log_tail
    )
    error_marker = "error" in log_tail.lower() or "denied" in log_tail.lower()
    if running:
        project_status = "in_progress"
        summary = f"Docker image pull is still running for {image}."
    elif success_marker and not error_marker:
        project_status = "completed"
        summary = f"Docker image pull completed for {image}."
    else:
        project_status = "blocked"
        summary = f"Docker image pull stopped before success marker for {image}."
    docker_pull_project_step(
        workflow_id=workflow_id,
        image=image,
        pid=pid,
        log_file=log_file,
        status=project_status,
        summary=summary,
        details=f"running={running}; success_marker={success_marker}; error_marker={error_marker}",
    )
    return json.dumps(
        {
            "success": True,
            "workflow_id": workflow_id,
            "project_status": project_status,
            "pid": pid,
            "running": running,
            "completed": not running,
            "image": image,
            "log_file": log_file,
            "log_tail": log_tail,
        },
        ensure_ascii=False,
    )
