from dataclasses import dataclass
import json
import multiprocessing
import os
import re
import shlex
import socket
import time
import uuid
import requests
from pathlib import Path

from vaoforce_common.docker_runtime import (
    container_exec_async,
    container_pid_status,
    container_terminate_pid,
    get_docker_client,
)
from vaoforce_common import vaoforce_workspace
from torchProf.example_config import (
    BENCH_SERVE_DEFAULT_CONFIG,
    PROFILER_DEFAULT_CONFIG,
)  # pyright: ignore[reportMissingImports]

CLI_FLAG_RE = re.compile(r"^-{1,2}[A-Za-z0-9][A-Za-z0-9_-]*$")
PROFILER_KEY_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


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


def get_torch_profiler_example_config(params, **kwargs):
    del params, kwargs
    return json.dumps(
        {
            "success": True,
            "config": PROFILER_DEFAULT_CONFIG,
            "instructions": (
                "Profiler config is appended to the vLLM serve command as "
                "`--profiler-config.<key>=<value>` arguments. Unlike serve_cfg "
                "and bench_cfg, profiler_cfg keys should not start with '-' or '--'. "
                "For example, {'profiler': 'torch'} becomes "
                "`--profiler-config.profiler=torch`. Use JSON booleans and numbers "
                "for boolean/numeric values, not strings. The default config now includes "
                "capture_torch_profiler_dir and detailed_trace_annotation for TraceLens "
                "graph replay + capture analysis. These keys require a vLLM build patched "
                "with TraceLens profiling support; if vLLM serve rejects them, remove those "
                "two keys or use a patched vLLM image. Do not change torch_profiler_dir or "
                "capture_torch_profiler_dir unless you also update the container mount/output "
                "collection path; changing them may make traces unavailable."
            ),
        }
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
        else:
            args.append(f"{key} {shlex.quote(str(value))}")
    return " ".join(args)


def build_profiler_args(params: dict) -> str:
    args = []
    for key, value in (params or {}).items():
        args.append(f"--profiler-config.{key} {shlex.quote(str(value))}")
    return " ".join(args)


def validate_profiler_cfg(cfg) -> str | None:
    if cfg is None:
        return None
    if not isinstance(cfg, dict):
        return "profiler_cfg must be an object mapping profiler config keys to values."
    invalid_keys = [
        key for key in cfg if not isinstance(key, str) or not PROFILER_KEY_RE.match(key)
    ]
    if invalid_keys:
        return (
            "profiler_cfg keys must be simple names; they are converted "
            f"to --profiler-config.<key>. Invalid keys: {invalid_keys}"
        )
    return None


def check_tracelens_vllm_patch(
    container_name: str, python_executable: str = "python3"
) -> dict:
    script = r"""
import importlib.util
import json
from pathlib import Path
spec = importlib.util.find_spec("vllm")
if not spec or not spec.origin:
    print(json.dumps({"ok": False, "error": "vLLM import spec not found"}))
    raise SystemExit(0)
profiler_path = Path(spec.origin).resolve().parent / "config" / "profiler.py"
if not profiler_path.exists():
    print(json.dumps({"ok": False, "error": f"profiler.py not found: {profiler_path}"}))
    raise SystemExit(0)
text = profiler_path.read_text(encoding="utf-8", errors="replace")
missing = [
    key for key in ("capture_torch_profiler_dir", "detailed_trace_annotation")
    if key not in text
]
print(json.dumps({
    "ok": not missing,
    "profiler_path": str(profiler_path),
    "missing": missing,
}))
"""
    docker_client = get_docker_client()
    container = docker_client.containers.get(container_name)
    command = f"{shlex.quote(python_executable)} -c {shlex.quote(script)}"
    result = container.exec_run(f"bash -lc {shlex.quote(command)}")
    output = getattr(result, "output", b"").decode("utf-8", errors="replace").strip()
    if getattr(result, "exit_code", 1) != 0:
        return {"ok": False, "error": output or "patch check command failed"}
    try:
        return json.loads(output.splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": str(exc), "output": output}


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


def active_project_code() -> str | None:
    try:
        from ProjectMgr.tool import get_active_project

        payload = json.loads(get_active_project({}))
        project = payload.get("active_project")
        return project.get("code") if project else None
    except Exception:
        return None


def record_project_step_best_effort(
    *,
    step_id: str,
    title: str,
    status: str,
    summary: str,
    details: str,
    artifacts: list[dict] | None = None,
    tool_refs: list[dict] | None = None,
) -> None:
    code = active_project_code()
    if not code:
        return
    try:
        from ProjectMgr.tool import record_project_step

        record_project_step(
            {
                "code": code,
                "step_id": step_id,
                "title": title,
                "status": status,
                "summary": summary,
                "details": details,
                "artifacts": artifacts or [],
                "tool_refs": tool_refs or [],
            }
        )
    except Exception:
        return


def write_status(path: str, payload: dict):
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def extract_benchmark_rows(text: str) -> list[tuple[str, str, str]]:
    in_result_block = False
    current_section = "Summary"
    rows = []
    for raw_line in (text or "").splitlines():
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
    return rows


def benchmark_markdown_table(rows: list[tuple[str, str, str]]) -> str:
    if not rows:
        return "Benchmark metrics were not found in the available log tail."
    table = ["| Section | Metric | Value |", "|---|---|---|"]
    previous_section = None
    for section, metric, value in rows:
        display_section = "" if section == previous_section else section
        table.append(f"| {display_section} | {metric} | {value} |")
        previous_section = section
    return "\n".join(table)


def profiler_trace_dir_from_args(profiler_args: str) -> str | None:
    parts = shlex.split(profiler_args or "")
    for index, part in enumerate(parts):
        if part == "--profiler-config.torch_profiler_dir" and index + 1 < len(parts):
            return parts[index + 1]
        if part.startswith("--profiler-config.torch_profiler_dir="):
            return part.split("=", 1)[1]
    return None


def profiler_capture_dir_from_args(profiler_args: str) -> str | None:
    parts = shlex.split(profiler_args or "")
    for index, part in enumerate(parts):
        if part == "--profiler-config.capture_torch_profiler_dir" and index + 1 < len(
            parts
        ):
            return parts[index + 1]
        if part.startswith("--profiler-config.capture_torch_profiler_dir="):
            return part.split("=", 1)[1]
    return None


def render_torch_profile_report(status: dict, status_file: str) -> str:
    workflow_id = status.get("workflow_id")
    full_model_path = status.get("full_model_path") or "unknown"
    bench_status = status.get("bench_status") or {}
    rows = extract_benchmark_rows(bench_status.get("log_tail") or "")
    trace_dir = profiler_trace_dir_from_args(status.get("profiler_args") or "")
    capture_dir = profiler_capture_dir_from_args(status.get("profiler_args") or "")
    lines = [
        f"# vLLM Torch Profiling Report: `{workflow_id}`",
        "",
        "## Summary",
        "",
        f"- Status: `{status.get('stage')}`",
        f"- Success: `{status.get('success')}`",
        f"- Model: `{full_model_path}`",
        f"- Container: `{status.get('container_name')}`",
        f"- Serve port: `{status.get('serve_port')}`",
        f"- Serve PID: `{status.get('serve_pid')}`",
        f"- Benchmark PID: `{status.get('bench_pid')}`",
        f"- Execution mode: `{status.get('profiling_execution_mode') or 'unknown'}`",
        "",
        "## Benchmark Metrics",
        "",
        benchmark_markdown_table(rows),
        "",
        "## Profiling Artifacts",
        "",
        f"- Status file: `{status_file}`",
        f"- Torch profiler trace directory: `{trace_dir or 'unknown'}`",
        f"- TraceLens graph capture directory: `{capture_dir or 'not configured'}`",
        f"- Serve log: `{status.get('serve_log_file')}`",
        f"- Benchmark log: `{status.get('bench_log_file')}`",
        "",
        "## Profiler Configuration",
        "",
        f"`{status.get('profiler_args') or ''}`",
        "",
        "## Commands",
        "",
        "### Serve",
        "",
        "```bash",
        status.get("serve_cmd") or "",
        "```",
        "",
        "### Benchmark",
        "",
        "```bash",
        status.get("bench_cmd") or "",
        "```",
        "",
        "## Notes",
        "",
        "- This report is generated from the workflow status file and benchmark log tail.",
        "- Use the profiler trace directory for Chrome trace / torch profiler inspection.",
        "- If the graph capture directory exists, pass it to TraceLens analysis as `capture_folder`.",
    ]
    return "\n".join(lines) + "\n"


def write_torch_profile_report(status: dict, status_file: str) -> str:
    workflow_id = status.get("workflow_id") or f"torch-profile-{uuid.uuid4().hex[:8]}"
    report_path = Path(status_file).with_name(f"{workflow_id}_torch_profile_report.md")
    report_path.write_text(
        render_torch_profile_report(status, status_file), encoding="utf-8"
    )
    return str(report_path)


def start_profile(container_name: str, serve_port: int):

    url = f"http://localhost:{serve_port}/start_profile"
    command = f"curl -X POST {url}"
    pid = container_exec_async(container_name, command, "/dev/null")
    return pid


def stop_profile(container_name: str, serve_port: int):

    url = f"http://localhost:{serve_port}/stop_profile"
    command = f"curl -X POST {url}"
    pid = container_exec_async(container_name, command, "/dev/null")
    return pid


@dataclass
class TorchProfilerParams:
    workflow_id: str
    status_file: str
    full_model_path: str
    serve_port: int
    serve_args: str
    profiler_args: str
    bench_args: str
    container_name: str
    serve_log_file: str
    bench_log_file: str
    ready_timeout: int = 1800
    profiling_execution_mode: str = "unknown"


def run_bench_serve(params: TorchProfilerParams):
    serve_cmd = f"vllm serve --model {shlex.quote(params.full_model_path)} --port {params.serve_port} {params.serve_args} {params.profiler_args}"
    bench_cmd = f"vllm bench serve --model {shlex.quote(params.full_model_path)} --port {params.serve_port} {params.bench_args}"

    status = {
        "success": True,
        "workflow_id": params.workflow_id,
        "stage": "starting_serve",
        "container_name": params.container_name,
        "serve_port": params.serve_port,
        "full_model_path": params.full_model_path,
        "profiling_execution_mode": params.profiling_execution_mode,
        "profiler_args": params.profiler_args,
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

        start_profile(params.container_name, params.serve_port)

        status.update({"stage": "profile_started", "updated_at": time.time()})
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
                break
            write_status(params.status_file, status)
            time.sleep(5)

        stop_profile(params.container_name, params.serve_port)

        status.update({"stage": "profile_stopped", "updated_at": time.time()})
        write_status(params.status_file, status)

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


def build_stop_vllm_next_action(status: dict, stop_tool_name: str) -> dict | None:
    if (
        status.get("stop_vllm_prompted")
        or not status.get("serve_pid")
        or not status.get("container_name")
    ):
        return None
    if status.get("stage") not in ("completed", "profile_stopped"):
        return None
    container_name = status["container_name"]
    serve_pid = status["serve_pid"]
    serve_port = status.get("serve_port")
    summary = (
        f"Torch profiling workflow {status.get('workflow_id')} has completed. "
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


def project_status_for_torch_stage(stage: str, success: bool | None) -> str:
    if success is False or stage in {"failed", "serve_ready_timeout"}:
        return "blocked"
    if stage in {"completed", "profile_stopped"}:
        return "completed"
    return "in_progress"


def record_torch_poll_project_step(status: dict, status_file: str) -> None:
    workflow_id = status.get("workflow_id")
    if not workflow_id:
        return
    full_model_path = status.get("full_model_path") or "vLLM model"
    model_name = os.path.basename(str(full_model_path).rstrip("/")) or "vLLM model"
    stage = status.get("stage") or "unknown"
    project_status = project_status_for_torch_stage(stage, status.get("success"))
    bench_status = status.get("bench_status") or {}
    completed = bench_status.get("completed")
    summary = (
        f"Torch profiling for {model_name} completed."
        if project_status == "completed"
        else f"Torch profiling for {model_name} is {stage}."
    )
    if project_status == "blocked":
        summary = (
            f"Torch profiling for {model_name} is blocked/failed at stage {stage}."
        )
    details = [
        f"workflow_id={workflow_id}",
        f"stage={stage}",
        f"container={status.get('container_name')}",
        f"serve_port={status.get('serve_port')}",
        f"serve_pid={status.get('serve_pid')}",
        f"bench_pid={status.get('bench_pid')}",
    ]
    if completed is not None:
        details.append(f"bench_completed={completed}")
    if status.get("error"):
        details.append(f"error={status.get('error')}")

    record_project_step_best_effort(
        step_id=f"torch-prof-{workflow_id}",
        title=f"{model_name} torch profiling",
        status=project_status,
        summary=summary,
        details=", ".join(
            part for part in details if part and not part.endswith("=None")
        ),
        artifacts=[
            artifact
            for artifact in [
                {
                    "path": status_file,
                    "kind": "json",
                    "description": "Torch profiling workflow status file",
                },
                {
                    "path": status.get("serve_log_file"),
                    "kind": "log",
                    "description": "vLLM serve log inside mounted workdir",
                },
                {
                    "path": status.get("bench_log_file"),
                    "kind": "log",
                    "description": "vLLM benchmark log inside mounted workdir",
                },
                {
                    "path": status.get("report_path"),
                    "kind": "markdown",
                    "description": "vLLM torch profiling markdown report",
                },
                {
                    "path": profiler_trace_dir_from_args(
                        status.get("profiler_args") or ""
                    ),
                    "kind": "profile_dir",
                    "description": "Torch profiler trace directory inside mounted workdir",
                },
            ]
            if artifact.get("path")
        ],
        tool_refs=[
            {
                "tool": "poll_torch_profiling_job",
                "workflow_id": workflow_id,
                "container_name": status.get("container_name"),
                "stage": stage,
                "serve_pid": status.get("serve_pid"),
                "bench_pid": status.get("bench_pid"),
            }
        ],
    )


def stop_torch_profile_vllm_serve_tool(params, **kwargs):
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


def vllm_torch_profiling_tool(params, **kwargs):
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
    profiling_execution_mode = params.get("profiling_execution_mode")
    if profiling_execution_mode not in {"eager", "graph"}:
        return json.dumps(
            {
                "success": False,
                "error": "Ask the user to choose profiling_execution_mode: eager or graph before profiling.",
                "next_action": {
                    "summary": (
                        "Before vLLM torch profiling, ask whether to run eager mode "
                        "(adds --enforce-eager) or graph mode (requires TraceLens vLLM patch)."
                    ),
                    "choices": ["eager", "graph"],
                },
            },
            ensure_ascii=False,
        )
    serve_cfg = dict(
        params.get("serve_cfg", BENCH_SERVE_DEFAULT_CONFIG.get("serve_cfg"))
    )
    bench_cfg = params.get("bench_cfg", BENCH_SERVE_DEFAULT_CONFIG.get("bench_cfg"))
    profiler_cfg = {
        **PROFILER_DEFAULT_CONFIG,
        **(params.get("profiler_cfg") or {}),
    }
    if profiling_execution_mode == "eager":
        serve_cfg["--enforce-eager"] = None
        profiler_cfg.pop("capture_torch_profiler_dir", None)
        profiler_cfg.pop("detailed_trace_annotation", None)
    else:
        patch_status = check_tracelens_vllm_patch(
            container_name, params.get("python_executable") or "python3"
        )
        if not patch_status.get("ok"):
            return json.dumps(
                {
                    "success": False,
                    "error": "Graph profiling requires the TraceLens vLLM patch before running.",
                    "patch_status": patch_status,
                    "next_action": {
                        "tool_name": "patch_tracelens_vllm_in_container",
                        "summary": (
                            "Apply the TraceLens vLLM patch in the target container, then retry "
                            "vllm_torch_profiling with profiling_execution_mode=graph."
                        ),
                        "parameters": {
                            "container_name": container_name,
                            "source_dir": "/app/vllm",
                            "reinstall": False,
                            "confirmed": False,
                        },
                    },
                },
                ensure_ascii=False,
            )
    cfg_error = (
        validate_cfg("serve_cfg", serve_cfg)
        or validate_cfg("bench_cfg", bench_cfg)
        or validate_profiler_cfg(profiler_cfg)
    )
    if cfg_error:
        return json.dumps({"success": False, "error": cfg_error})
    serve_args = build_args(serve_cfg)
    bench_args = build_args(bench_cfg)
    profiler_args = build_profiler_args(profiler_cfg)
    serve_log_file = os.path.join(log_dir, "VAOFORCE_serve.log")
    bench_log_file = os.path.join(log_dir, "VAOFORCE_bench.log")

    workflow_id = f"vllmbench-{uuid.uuid4().hex[:12]}"
    status_file = os.path.join(workflow_dir(), f"{workflow_id}.status.json")
    workflow_params = TorchProfilerParams(
        workflow_id=workflow_id,
        status_file=status_file,
        full_model_path=full_model_path,
        serve_port=serve_port,
        serve_args=serve_args,
        profiler_args=profiler_args,
        bench_args=bench_args,
        container_name=container_name,
        serve_log_file=serve_log_file,
        bench_log_file=bench_log_file,
        ready_timeout=int(params.get("ready_timeout") or 1800),
        profiling_execution_mode=profiling_execution_mode,
    )
    process = multiprocessing.Process(target=run_bench_serve, args=(workflow_params,))
    process.start()

    record_project_step_best_effort(
        step_id=f"torch-prof-{workflow_id}",
        title=f"{model_name} torch profiling",
        status="in_progress",
        summary=f"Started {profiling_execution_mode} torch profiling workflow for {model_name}.",
        details=(
            f"Container {container_name}, model {full_model_path}, serve port {serve_port}. "
            f"execution_mode={profiling_execution_mode}; "
            f"workflow_id={workflow_id}, workflow_pid={process.pid}."
        ),
        artifacts=[
            {
                "path": status_file,
                "kind": "json",
                "description": "Torch profiling workflow status file",
            },
            {
                "path": serve_log_file,
                "kind": "log",
                "description": "vLLM serve log inside mounted workdir",
            },
            {
                "path": bench_log_file,
                "kind": "log",
                "description": "vLLM benchmark log inside mounted workdir",
            },
        ],
        tool_refs=[
            {
                "tool": "vllm_torch_profiling",
                "workflow_id": workflow_id,
                "workflow_pid": process.pid,
                "container_name": container_name,
                "status_file": status_file,
            }
        ],
    )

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
            report_path = None
            markdown_report = None
            if status.get("stage") in {
                "completed",
                "profile_stopped",
                "failed",
                "serve_ready_timeout",
            }:
                report_path = write_torch_profile_report(status, params["status_file"])
                markdown_report = Path(report_path).read_text(encoding="utf-8")
                status["report_path"] = report_path
            next_action = build_stop_vllm_next_action(
                status, "stop_torch_profile_vllm_serve"
            )
            if next_action:
                status["stop_vllm_prompted"] = True
            if next_action or report_path:
                write_status(params["status_file"], status)
            record_torch_poll_project_step(status, params["status_file"])
            return json.dumps(
                {
                    "success": True,
                    "workflow_status": status,
                    "next_action": next_action,
                    "report_path": report_path,
                    "markdown_report": markdown_report,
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
