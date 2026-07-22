from dataclasses import dataclass
import json
import multiprocessing
import os
import re
import shlex
import socket
import time
import uuid

from vaoforce_common.docker_runtime import (
    container_exec_async,
    container_pid_status,
    container_terminate_pid,
)
from vaoforce_common import vaoforce_workspace
from vllmBench.example_config import (
    BENCH_SERVE_DEFAULT_CONFIG,
    VLLM_LATENCY_DEFAULT_CONFIG,
    VLLM_THROUGHPUT_DEFAULT_CONFIG,
)  # pyright: ignore[reportMissingImports]

CLI_FLAG_RE = re.compile(r"^-{1,2}[A-Za-z0-9][A-Za-z0-9_-]*$")


def get_bench_serve_example_config(params, **kwargs):
    del params, kwargs
    return json.dumps(
        {
            "success": True,
            "config": BENCH_SERVE_DEFAULT_CONFIG,
            "instructions": (
                "Use serve_cfg and bench_cfg as JSON objects whose keys are vLLM CLI flags "
                "such as '--host', '--trust-remote-code', '-tp'. Use null for boolean flags. "
                "Numeric values must be JSON numbers (int or float), not strings; "
                "for example use {'--max-model-len': 32768, '--gpu-memory-utilization': 0.9}, "
                "not {'--max-model-len': '32768', '--gpu-memory-utilization': '0.9'}. "
                "Show the final merged parameters to the user before calling bench_serve_vllm."
            ),
        }
    )


def get_vllm_benchmark_example_config(params, **kwargs):
    del params, kwargs
    return json.dumps(
        {
            "success": True,
            "config": {
                "throughput": VLLM_THROUGHPUT_DEFAULT_CONFIG,
                "latency": VLLM_LATENCY_DEFAULT_CONFIG,
            },
            "instructions": (
                "Use bench_vllm_throughput for `vllm bench throughput` and "
                "bench_vllm_latency for `vllm bench latency`. bench_cfg keys are CLI flags; "
                "use null for boolean flags and JSON numbers for numeric values."
            ),
        },
        ensure_ascii=False,
    )


def validate_cfg(name: str, cfg) -> str | None:
    if cfg is None:
        return None
    if not isinstance(cfg, dict):
        return f"{name} must be an object mapping CLI flags to values."
    invalid_keys = [
        key for key in cfg if not isinstance(key, str) or not CLI_FLAG_RE.match(key)
    ]
    if invalid_keys:
        return f"{name} keys must be simple CLI flags matching {CLI_FLAG_RE.pattern}. Invalid keys: {invalid_keys}"
    return None


def build_args(params: dict) -> str:
    args = []
    for key, value in (params or {}).items():
        if value is None:
            args.append(str(key))
        elif str(key).startswith("--"):
            args.append(f"{key}={shlex.quote(str(value))}")
        else:
            args.append(f"{key} {shlex.quote(str(value))}")
    return " ".join(args)


def wait_port_ready(port: int, timeout: int = 1800) -> bool:
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.connect(("localhost", int(port)))
            return True
        except OSError:
            time.sleep(1)
    return False


def workflow_dir() -> str:
    path = os.path.join(str(vaoforce_workspace()), "logs", "vllmBench_workflows")
    os.makedirs(path, exist_ok=True)
    return path


def write_status(path: str, payload: dict):
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


@dataclass
class BenchServeParams:
    workflow_id: str
    status_file: str
    full_model_path: str
    serve_port: int
    serve_args: str
    bench_args: str
    container_name: str
    serve_log_file: str
    bench_log_file: str
    ready_timeout: int = 1800


def run_bench_serve(params: BenchServeParams):
    serve_cmd = f"vllm serve --model {shlex.quote(params.full_model_path)} --port {params.serve_port} {params.serve_args}"
    bench_cmd = f"vllm bench serve --model {shlex.quote(params.full_model_path)} --port {params.serve_port} {params.bench_args}"

    status = {
        "success": True,
        "workflow_id": params.workflow_id,
        "stage": "starting_serve",
        "container_name": params.container_name,
        "serve_port": params.serve_port,
        "serve_cmd": serve_cmd,
        "bench_cmd": bench_cmd,
        "serve_log_file": params.serve_log_file,
        "bench_log_file": params.bench_log_file,
        "updated_at": time.time(),
    }
    write_status(params.status_file, status)

    try:
        serve_pid = container_exec_async(
            params.container_name, serve_cmd, params.serve_log_file
        )
        status.update(
            {
                "stage": "waiting_serve_ready",
                "serve_pid": serve_pid,
                "updated_at": time.time(),
            }
        )
        write_status(params.status_file, status)

        ready = wait_port_ready(params.serve_port, timeout=params.ready_timeout)
        status.update({"serve_ready": ready, "updated_at": time.time()})
        if not ready:
            status.update({"success": False, "stage": "serve_ready_timeout"})
            write_status(params.status_file, status)
            return

        status.update({"stage": "starting_bench", "updated_at": time.time()})
        write_status(params.status_file, status)
        bench_pid = container_exec_async(
            params.container_name, bench_cmd, params.bench_log_file
        )
        status.update(
            {
                "stage": "bench_running",
                "bench_pid": bench_pid,
                "updated_at": time.time(),
            }
        )
        write_status(params.status_file, status)

        while True:
            bench_status = container_pid_status(
                params.container_name, bench_pid, params.bench_log_file, 80
            )
            status.update({"bench_status": bench_status, "updated_at": time.time()})
            if bench_status["completed"]:
                status.update({"stage": "completed"})
                write_status(params.status_file, status)
                return
            write_status(params.status_file, status)
            time.sleep(5)
    except Exception as exc:
        status.update(
            {
                "success": False,
                "stage": "failed",
                "error": str(exc),
                "updated_at": time.time(),
            }
        )
        write_status(params.status_file, status)


def validate_confirmation(params: dict) -> str | None:
    if params.get("confirmed") is not True:
        return json.dumps(
            {
                "success": False,
                "error": (
                    "Refusing to run vLLM before explicit user confirmation. "
                    "Ask the user to confirm the complete parameter summary first."
                ),
            }
        )
    if not params.get("confirmation_summary"):
        return json.dumps(
            {
                "success": False,
                "error": "Missing confirmation_summary for the confirmed parameters.",
            }
        )
    return None


def launch_direct_vllm_bench(params: dict, bench_type: str, default_cfg: dict) -> str:
    validation_error = validate_confirmation(params)
    if validation_error:
        return validation_error
    container_name = params.get("container_name")
    model = params.get("model")
    if not container_name or not model:
        return json.dumps(
            {"success": False, "error": "container_name and model are required"},
            ensure_ascii=False,
        )
    bench_cfg = params.get("bench_cfg") or default_cfg
    cfg_error = validate_cfg("bench_cfg", bench_cfg)
    if cfg_error:
        return json.dumps({"success": False, "error": cfg_error}, ensure_ascii=False)
    workflow_id = f"vllm-{bench_type}-{uuid.uuid4().hex[:12]}"
    status_file = os.path.join(workflow_dir(), f"{workflow_id}.status.json")
    log_file = (
        params.get("log_file") or f"/app/VAOForce/workdir/VAOFORCE_{bench_type}.log"
    )
    command = (
        f"vllm bench {bench_type} --model {shlex.quote(model)} "
        f"{build_args(bench_cfg)}"
    )
    status = {
        "success": True,
        "workflow_id": workflow_id,
        "stage": "running",
        "benchmark_type": bench_type,
        "container_name": container_name,
        "model": model,
        "command": command,
        "log_file": log_file,
        "updated_at": time.time(),
    }
    write_status(status_file, status)
    try:
        pid = container_exec_async(container_name, command, log_file)
    except RuntimeError as exc:
        status.update({"success": False, "stage": "failed", "error": str(exc)})
        write_status(status_file, status)
        return json.dumps(status, ensure_ascii=False)
    status.update({"pid": pid, "updated_at": time.time()})
    write_status(status_file, status)
    return json.dumps(
        {
            "success": True,
            "workflow_id": workflow_id,
            "pid": pid,
            "status_file": status_file,
            "container_name": container_name,
            "benchmark_type": bench_type,
            "log_file": log_file,
            "command": command,
        },
        ensure_ascii=False,
    )


def bench_vllm_throughput(params, **kwargs):
    del kwargs
    return launch_direct_vllm_bench(
        params, "throughput", VLLM_THROUGHPUT_DEFAULT_CONFIG
    )


def bench_vllm_latency(params, **kwargs):
    del kwargs
    return launch_direct_vllm_bench(params, "latency", VLLM_LATENCY_DEFAULT_CONFIG)


def build_stop_vllm_next_action(status: dict, stop_tool_name: str) -> dict | None:
    if (
        status.get("stop_vllm_prompted")
        or not status.get("serve_pid")
        or not status.get("container_name")
    ):
        return None
    if status.get("stage") != "completed":
        return None
    container_name = status["container_name"]
    serve_pid = status["serve_pid"]
    serve_port = status.get("serve_port")
    summary = (
        f"Benchmark workflow {status.get('workflow_id')} has completed. "
        f"vLLM serve is still running in container {container_name} "
        f"with PID {serve_pid}"
        + (f" on port {serve_port}" if serve_port else "")
        + ". Stop this vLLM serve process now?"
    )
    return {
        "type": "confirmation",
        "tool_name": stop_tool_name,
        "summary": summary,
        "parameters": {
            "container_name": container_name,
            "pid": serve_pid,
            "timeout_seconds": 8,
        },
        "instructions": (
            "Show a VAOForce confirmation card to the user asking whether to stop the "
            "vLLM serve process. Only call the stop tool if the user confirms."
        ),
    }


def stop_vllm_serve_tool(params, **kwargs):
    del kwargs
    validation_error = validate_confirmation(params)
    if validation_error:
        return validation_error
    try:
        container_name = params["container_name"]
        pid = params["pid"]
    except KeyError as exc:
        return json.dumps(
            {"success": False, "error": f"Missing required parameter: {exc.args[0]}"}
        )
    try:
        result = container_terminate_pid(
            container_name=container_name,
            pid=pid,
            timeout_seconds=int(params.get("timeout_seconds") or 8),
        )
        return json.dumps({"success": True, **result})
    except RuntimeError as exc:
        return json.dumps({"success": False, "error": str(exc)})


def bench_serve_vllm_tool(params, **kwargs):
    del kwargs
    validation_error = validate_confirmation(params)
    if validation_error:
        return validation_error

    try:
        model_name = params["model_name"]
        model_path = params["model_path"]
        serve_port = int(params.get("serve_port") or 8080)
        container_name = params["container_name"]
        log_dir = params.get("log_dir") or "/app/VAOForce/workdir"
    except KeyError as exc:
        return json.dumps(
            {"success": False, "error": f"Missing required parameter: {exc.args[0]}"}
        )

    full_model_path = os.path.join(model_path, model_name)
    serve_cfg = params.get("serve_cfg", BENCH_SERVE_DEFAULT_CONFIG.get("serve_cfg"))
    bench_cfg = params.get("bench_cfg", BENCH_SERVE_DEFAULT_CONFIG.get("bench_cfg"))
    cfg_error = validate_cfg("serve_cfg", serve_cfg) or validate_cfg(
        "bench_cfg", bench_cfg
    )
    if cfg_error:
        return json.dumps({"success": False, "error": cfg_error})
    serve_args = build_args(serve_cfg)
    bench_args = build_args(bench_cfg)
    serve_log_file = os.path.join(log_dir, "VAOFORCE_serve.log")
    bench_log_file = os.path.join(log_dir, "VAOFORCE_bench.log")

    workflow_id = f"vllmbench-{uuid.uuid4().hex[:12]}"
    status_file = os.path.join(workflow_dir(), f"{workflow_id}.status.json")
    workflow_params = BenchServeParams(
        workflow_id=workflow_id,
        status_file=status_file,
        full_model_path=full_model_path,
        serve_port=serve_port,
        serve_args=serve_args,
        bench_args=bench_args,
        container_name=container_name,
        serve_log_file=serve_log_file,
        bench_log_file=bench_log_file,
        ready_timeout=int(params.get("ready_timeout") or 1800),
    )
    process = multiprocessing.Process(target=run_bench_serve, args=(workflow_params,))
    process.start()

    return json.dumps(
        {
            "success": True,
            "message": "vLLM serve+benchmark workflow started in a separate process.",
            "workflow_id": workflow_id,
            "workflow_pid": process.pid,
            "status_file": status_file,
            "container_name": container_name,
            "serve_port": serve_port,
            "serve_log_file": serve_log_file,
            "bench_log_file": bench_log_file,
        }
    )


def poll_vllm_job(params, **kwargs):
    del kwargs
    if params.get("status_file"):
        try:
            with open(params["status_file"], "r", encoding="utf-8") as f:
                status = json.load(f)
            if (
                status.get("pid")
                and status.get("container_name")
                and status.get("stage") == "running"
            ):
                pid_status = container_pid_status(
                    status["container_name"],
                    status["pid"],
                    status.get("log_file"),
                    params.get("tail_lines") or 80,
                )
                status["process_status"] = pid_status
                if pid_status.get("completed"):
                    status["stage"] = "completed"
                    status["updated_at"] = time.time()
                    write_status(params["status_file"], status)
            next_action = build_stop_vllm_next_action(status, "stop_vllm_serve")
            if next_action:
                status["stop_vllm_prompted"] = True
                write_status(params["status_file"], status)
            return json.dumps(
                {
                    "success": True,
                    "workflow_status": status,
                    "next_action": next_action,
                }
            )
        except OSError as exc:
            return json.dumps({"success": False, "error": str(exc)})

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
            tail_lines=params.get("tail_lines") or 40,
        )
        return json.dumps({"success": True, **status})
    except RuntimeError as exc:
        return json.dumps({"success": False, "error": str(exc)})


def get_result_from_bench_log(log_file: str) -> str:
    with open(log_file, "r", encoding="utf-8") as f:
        data = f.read()

    in_result_block = False
    current_section = "Summary"
    rows = []
    for raw_line in data.splitlines():
        line = raw_line.strip()
        if line == "============ Serving Benchmark Result ============":
            in_result_block = True
            continue
        if not in_result_block:
            continue
        if line.startswith("==="):
            break
        if not line:
            continue
        if line.startswith("-") and line.endswith("-"):
            current_section = line.strip("-").strip()
            continue
        if ":" not in line:
            continue
        metric, value = line.split(":", 1)
        metric = metric.strip()
        value = value.strip()
        if metric and value:
            rows.append((current_section, metric, value))

    if not rows:
        return "| Section | Metric | Value |\n|---|---|---|\n"

    table = ["| Section | Metric | Value |", "|---|---|---|"]
    previous_section = None
    for section, metric, value in rows:
        display_section = "" if section == previous_section else section
        table.append(f"| {display_section} | {metric} | {value} |")
        previous_section = section
    return "\n".join(table)


def convert_bench_log_to_markdown_table(params, **kwargs):
    del kwargs
    try:
        log_file = params["log_file"]
    except KeyError:
        return json.dumps(
            {"success": False, "error": "Missing required parameter: log_file"}
        )
    try:
        markdown_table = get_result_from_bench_log(log_file)
    except OSError as exc:
        return json.dumps({"success": False, "error": str(exc)})
    return json.dumps(
        {"success": True, "log_file": log_file, "markdown_table": markdown_table}
    )
