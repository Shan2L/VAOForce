from __future__ import annotations

import json
import os
import shlex
import subprocess

from vaoforce_common.docker_runtime import get_docker_client


def run_command(
    command: str, container_name: str | None = None, timeout_s: int = 30
) -> dict:
    if container_name:
        try:
            docker_client = get_docker_client()
            container = docker_client.containers.get(container_name)
            result = container.exec_run(f"bash -lc {shlex.quote(command)}")
            output = getattr(result, "output", b"").decode("utf-8", errors="replace")
            return {"exit_code": getattr(result, "exit_code", 1), "output": output}
        except RuntimeError as exc:
            if "Docker Python SDK is not installed" not in str(exc):
                raise
            completed = subprocess.run(
                ["docker", "exec", container_name, "bash", "-lc", command],
                text=True,
                capture_output=True,
                timeout=timeout_s,
            )
            return {
                "exit_code": completed.returncode,
                "output": completed.stdout + completed.stderr,
            }
    completed = subprocess.run(
        ["bash", "-lc", command],
        text=True,
        capture_output=True,
        timeout=timeout_s,
    )
    return {
        "exit_code": completed.returncode,
        "output": completed.stdout + completed.stderr,
    }


def try_json(text: str):
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def get_rocm_environment(params, **kwargs):
    del kwargs
    container_name = params.get("container_name")
    python_executable = params.get("python_executable") or "python3"
    script = f"""
set +e
echo '=== tools ==='
for exe in rocm-smi amd-smi hipcc rocprofv3 rocm_agent_enumerator offload-arch; do
  printf '%s=' "$exe"; command -v "$exe" || true
done
echo '=== versions ==='
rocm-smi --version 2>&1 || true
amd-smi version 2>&1 || true
hipcc --version 2>&1 | head -20 || true
rocprofv3 --version 2>&1 || true
echo '=== python ==='
{shlex.quote(python_executable)} - <<'PY'
import json, os, sys
payload = {{"python": sys.executable, "env": {{k: os.environ.get(k) for k in ["ROCM_PATH", "HIP_PATH", "LD_LIBRARY_PATH", "PATH", "PYTHONPATH"]}}}}
try:
    import torch
    payload["torch"] = {{"version": torch.__version__, "hip": getattr(torch.version, "hip", None), "cuda_available": torch.cuda.is_available(), "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0}}
    if torch.cuda.is_available():
        payload["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
except Exception as exc:
    payload["torch_error"] = repr(exc)
try:
    import amdsmi
    payload["amdsmi_python"] = True
except Exception as exc:
    payload["amdsmi_python_error"] = repr(exc)
print(json.dumps(payload, ensure_ascii=False))
PY
"""
    result = run_command(script, container_name=container_name, timeout_s=30)
    return json.dumps(
        {
            "success": result["exit_code"] == 0,
            "container_name": container_name,
            "output": result["output"],
        },
        ensure_ascii=False,
    )


def amdsmi_status_command(
    python_executable: str, device_index: int | None = None
) -> str:
    device_filter = "None" if device_index is None else str(int(device_index))
    return f"""{shlex.quote(python_executable)} - <<'PY'
import json
try:
    import amdsmi
    amdsmi.amdsmi_init()
    handles = amdsmi.amdsmi_get_processor_handles()
    device_filter = {device_filter}
    gpus = []
    for idx, handle in enumerate(handles):
        if device_filter is not None and idx != device_filter:
            continue
        item = {{"index": idx}}
        for name, func in [
            ("asic_info", getattr(amdsmi, "amdsmi_get_gpu_asic_info", None)),
            ("device_bdf", getattr(amdsmi, "amdsmi_get_gpu_device_bdf", None)),
            ("memory_usage", getattr(amdsmi, "amdsmi_get_gpu_memory_usage", None)),
            ("activity", getattr(amdsmi, "amdsmi_get_gpu_activity", None)),
            ("power_info", getattr(amdsmi, "amdsmi_get_power_info", None)),
            ("temp", getattr(amdsmi, "amdsmi_get_temp_metric", None)),
        ]:
            if not func:
                continue
            try:
                if name == "memory_usage":
                    item[name] = {{"vram": func(handle, amdsmi.AmdSmiMemoryType.VRAM)}}
                elif name == "temp":
                    item[name] = str(func(handle, amdsmi.AmdSmiTemperatureType.EDGE, amdsmi.AmdSmiTemperatureMetric.CURRENT))
                else:
                    item[name] = func(handle)
            except Exception as exc:
                item[name + "_error"] = str(exc)
        gpus.append(item)
    amdsmi.amdsmi_shut_down()
    print(json.dumps({{"backend": "amdsmi", "gpus": gpus}}, default=str, ensure_ascii=False))
except Exception as exc:
    print(json.dumps({{"backend": "amdsmi", "error": str(exc)}}))
    raise SystemExit(2)
PY"""


def torch_status_command(
    python_executable: str, device_index: int | None = None
) -> str:
    device_filter = "None" if device_index is None else str(int(device_index))
    return f"""{shlex.quote(python_executable)} - <<'PY'
import json, torch
device_filter = {device_filter}
gpus = []
if torch.cuda.is_available():
    for idx in range(torch.cuda.device_count()):
        if device_filter is not None and idx != device_filter:
            continue
        props = torch.cuda.get_device_properties(idx)
        free, total = torch.cuda.mem_get_info(idx)
        gpus.append({{
            "index": idx,
            "name": torch.cuda.get_device_name(idx),
            "total_memory": total,
            "free_memory": free,
            "used_memory": total - free,
            "multi_processor_count": getattr(props, "multi_processor_count", None),
        }})
print(json.dumps({{"backend": "torch", "gpus": gpus, "cuda_available": torch.cuda.is_available()}}, ensure_ascii=False))
PY"""


def get_gpu_status(params, **kwargs):
    del kwargs
    container_name = params.get("container_name")
    backend = params.get("backend") or "auto"
    python_executable = params.get("python_executable") or "python3"
    device_index = params.get("device_index")
    attempts = []
    if backend in {"auto", "amdsmi"}:
        result = run_command(
            amdsmi_status_command(python_executable, device_index),
            container_name=container_name,
        )
        parsed = try_json(
            result["output"].splitlines()[-1] if result["output"].strip() else ""
        )
        attempts.append(
            {
                "backend": "amdsmi",
                "exit_code": result["exit_code"],
                "parsed": parsed,
                "output": result["output"][-4000:],
            }
        )
        if result["exit_code"] == 0 and parsed and not parsed.get("error"):
            return json.dumps(
                {
                    "success": True,
                    "container_name": container_name,
                    **parsed,
                    "attempts": attempts,
                },
                ensure_ascii=False,
            )
    if backend in {"auto", "rocm-smi"}:
        cmd = (
            "rocm-smi --showtemp --showuse --showmemuse --showpower --showclocks --json"
        )
        if device_index is not None:
            cmd += f" -d {int(device_index)}"
        result = run_command(cmd, container_name=container_name)
        parsed = try_json(result["output"])
        attempts.append(
            {
                "backend": "rocm-smi",
                "exit_code": result["exit_code"],
                "parsed": parsed,
                "output": result["output"][-4000:],
            }
        )
        if result["exit_code"] == 0:
            return json.dumps(
                {
                    "success": True,
                    "container_name": container_name,
                    "backend": "rocm-smi",
                    "status": parsed,
                    "raw_output": result["output"],
                    "attempts": attempts,
                },
                ensure_ascii=False,
            )
    if backend in {"auto", "torch"}:
        result = run_command(
            torch_status_command(python_executable, device_index),
            container_name=container_name,
        )
        parsed = try_json(
            result["output"].splitlines()[-1] if result["output"].strip() else ""
        )
        attempts.append(
            {
                "backend": "torch",
                "exit_code": result["exit_code"],
                "parsed": parsed,
                "output": result["output"][-4000:],
            }
        )
        if result["exit_code"] == 0 and parsed:
            return json.dumps(
                {
                    "success": True,
                    "container_name": container_name,
                    **parsed,
                    "attempts": attempts,
                },
                ensure_ascii=False,
            )
    return json.dumps(
        {
            "success": False,
            "container_name": container_name,
            "error": "No GPU status backend succeeded.",
            "attempts": attempts,
        },
        ensure_ascii=False,
    )


def get_gpu_processes(params, **kwargs):
    del kwargs
    container_name = params.get("container_name")
    device_index = params.get("device_index")
    cmd = "rocm-smi --showpids --showpidgpus --json"
    if device_index is not None:
        cmd += f" -d {int(device_index)}"
    result = run_command(cmd, container_name=container_name)
    parsed = try_json(result["output"])
    return json.dumps(
        {
            "success": result["exit_code"] == 0,
            "container_name": container_name,
            "backend": "rocm-smi",
            "processes": parsed,
            "raw_output": result["output"],
        },
        ensure_ascii=False,
    )


def get_gpu_topology(params, **kwargs):
    del kwargs
    container_name = params.get("container_name")
    commands = {
        "topology": "rocm-smi --showtopo --json",
        "access": "rocm-smi --showtopoaccess --json",
        "weight": "rocm-smi --showtopoweight --json",
        "hops": "rocm-smi --showtopohops --json",
    }
    outputs = {}
    success = True
    for key, command in commands.items():
        result = run_command(command, container_name=container_name)
        outputs[key] = {
            "success": result["exit_code"] == 0,
            "parsed": try_json(result["output"]),
            "raw_output": result["output"],
        }
        success = success and result["exit_code"] == 0
    return json.dumps(
        {"success": success, "container_name": container_name, "outputs": outputs},
        ensure_ascii=False,
    )


def check_gpu_health(params, **kwargs):
    del kwargs
    container_name = params.get("container_name")
    status = json.loads(get_gpu_status(params))
    processes = json.loads(get_gpu_processes(params))
    warnings = []
    if not status.get("success"):
        warnings.append("GPU status backend failed.")
    if processes.get("success") and processes.get("raw_output"):
        raw = processes["raw_output"].lower()
        if "no running processes" not in raw and "pid" in raw:
            warnings.append(
                "GPU appears to have active processes; profiling may be noisy."
            )
    if status.get("backend") == "torch":
        for gpu in status.get("gpus", []):
            total = gpu.get("total_memory") or 0
            used = gpu.get("used_memory") or 0
            if total and used / total * 100 >= float(
                params.get("memory_busy_threshold_pct") or 90
            ):
                warnings.append(f"GPU {gpu.get('index')} memory usage is high.")
    return json.dumps(
        {
            "success": status.get("success", False),
            "container_name": container_name,
            "status": status,
            "processes": processes,
            "warnings": warnings,
            "ready_for_profiling": not warnings,
        },
        ensure_ascii=False,
    )
