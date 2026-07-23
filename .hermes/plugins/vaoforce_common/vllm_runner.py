from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import json
import os
import posixpath
import re
import shlex
import time
from pathlib import Path
from typing import Any

from .docker_runtime import (
    container_exec_async,
    container_pid_status,
    container_terminate_pid,
    get_docker_client,
    get_docker_module,
)

DEFAULT_READY_TIMEOUT = 1800


@dataclass
class VllmServeBenchCase:
    container_name: str
    model: str
    serve_port: int
    serve_cfg: dict[str, Any] = field(default_factory=dict)
    bench_cfg: dict[str, Any] = field(default_factory=dict)
    env: dict[str, Any] = field(default_factory=dict)
    vllm_command: str = "vllm"
    ready_timeout: int = DEFAULT_READY_TIMEOUT
    container_case_dir: str = "/app/VAOForce/workdir/vllm_case"
    host_case_dir: str | None = None
    serve_log_name: str = "serve.log"
    bench_log_name: str = "bench.log"
    metadata: dict[str, Any] = field(default_factory=dict)


StatusCallback = Callable[[dict[str, Any]], None]
StopRequested = Callable[[], bool]


def json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def utc_ts() -> float:
    return time.time()


def build_args(params: dict[str, Any]) -> str:
    args = []
    for key, value in (params or {}).items():
        if value is None:
            args.append(str(key))
        elif str(key).startswith("--"):
            args.append(f"{key}={shlex.quote(str(value))}")
        else:
            args.append(f"{key} {shlex.quote(str(value))}")
    return " ".join(args)


def build_env_prefix(env: dict[str, Any] | None) -> str:
    if not env:
        return ""
    return " ".join(f"{key}={shlex.quote(str(value))}" for key, value in env.items())


def build_vllm_serve_bench_commands(case: VllmServeBenchCase) -> tuple[str, str]:
    env_prefix = build_env_prefix(case.env)
    prefix = f"{env_prefix} " if env_prefix else ""
    serve_cfg = dict(case.serve_cfg or {})
    bench_cfg = dict(case.bench_cfg or {})
    serve_cfg.setdefault("--port", int(case.serve_port))
    bench_cfg.setdefault("--port", int(case.serve_port))
    bench_cfg.setdefault("--host", "127.0.0.1")
    bench_cfg.setdefault("--backend", "vllm")
    serve_cmd = (
        f"{prefix}{case.vllm_command} serve {shlex.quote(case.model)} "
        f"{build_args(serve_cfg)}"
    )
    bench_cmd = (
        f"{prefix}{case.vllm_command} bench serve --model {shlex.quote(case.model)} "
        f"{build_args(bench_cfg)}"
    )
    return serve_cmd, bench_cmd


def container_exec_sync(container_name: str, command: str) -> str:
    docker_client = get_docker_client()
    try:
        container = docker_client.containers.get(container_name)
    except get_docker_module().errors.NotFound as exc:
        raise RuntimeError(f"Container {container_name} not found") from exc
    result = container.exec_run(
        f"bash -lc {shlex.quote(command)}", demux=False, tty=False
    )
    output = getattr(result, "output", b"")
    text = (
        output.decode("utf-8", errors="replace")
        if isinstance(output, bytes)
        else str(output)
    )
    if getattr(result, "exit_code", 1) != 0:
        raise RuntimeError(text.strip() or f"Command failed in container: {command}")
    return text


def container_mkdir(container_name: str, path: str) -> None:
    container_exec_sync(container_name, f"mkdir -p {shlex.quote(path)}")


def container_read_text(
    container_name: str, path: str, max_bytes: int = 2_000_000
) -> str:
    command = (
        f"if [ -f {shlex.quote(path)} ]; then "
        f"tail -c {int(max_bytes)} {shlex.quote(path)}; fi"
    )
    return container_exec_sync(container_name, command)


def wait_container_http_ready(
    container_name: str,
    port: int,
    timeout_s: int,
    stop_requested: StopRequested | None = None,
) -> bool:
    deadline = time.time() + max(1, int(timeout_s))
    command = f"curl -fsS http://127.0.0.1:{int(port)}/health >/dev/null"
    while time.time() < deadline:
        if stop_requested and stop_requested():
            return False
        try:
            container_exec_sync(container_name, command)
            return True
        except RuntimeError:
            time.sleep(1)
    return False


def metric_key(metric: str) -> str:
    normalized = metric.lower()
    normalized = normalized.replace("(req/s)", "").replace("(tok/s)", "")
    normalized = normalized.replace("(ms)", "").replace("1st", "first")
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    aliases = {
        "successful_requests": "successful_requests",
        "failed_requests": "failed_requests",
        "request_throughput": "request_throughput",
        "output_token_throughput": "output_token_throughput",
        "total_token_throughput": "total_token_throughput",
        "mean_ttft": "mean_ttft_ms",
        "median_ttft": "median_ttft_ms",
        "p99_ttft": "p99_ttft_ms",
        "mean_tpot": "mean_tpot_ms",
        "median_tpot": "median_tpot_ms",
        "p99_tpot": "p99_tpot_ms",
        "mean_itl": "mean_itl_ms",
        "median_itl": "median_itl_ms",
        "p99_itl": "p99_itl_ms",
        "maximum_request_concurrency": "max_request_concurrency",
        "benchmark_duration_s": "benchmark_duration_s",
        "peak_concurrent_requests": "peak_concurrent_requests",
    }
    return aliases.get(normalized, normalized)


def parse_number(text: str) -> int | float | str:
    match = re.search(r"[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?", text.replace(",", ""))
    if not match:
        return text.strip()
    value = float(match.group(0))
    return int(value) if value.is_integer() else value


def parse_benchmark_metrics(text: str) -> dict[str, Any]:
    in_result_block = False
    metrics: dict[str, Any] = {}
    rows = []
    current_section = "Summary"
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
        key = metric_key(metric)
        parsed_value = parse_number(value)
        metrics[key] = parsed_value
        rows.append(
            {"section": current_section, "metric": metric, "value": value, "key": key}
        )
    metrics["_rows"] = rows
    return metrics


def metric_rows_to_markdown(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "| Section | Metric | Value |\n|---|---|---|\n"
    table = ["| Section | Metric | Value |", "|---|---|---|"]
    previous_section = None
    for row in rows:
        section = str(row.get("section") or "")
        display_section = "" if section == previous_section else section
        table.append(
            f"| {display_section} | {row.get('metric')} | {row.get('value')} |"
        )
        previous_section = section
    return "\n".join(table)


def collect_warnings(*texts: str) -> list[str]:
    warnings = []
    patterns = [
        ("oom", "Out-of-memory or memory allocation warning detected."),
        ("traceback", "Python traceback detected."),
        ("error", "Error text detected in logs."),
        ("failed", "Failure text detected in logs."),
        ("falling back", "Backend fallback detected."),
        ("aiter is not found", "AITER unavailable warning detected."),
        ("jit compil", "JIT compilation activity detected during run."),
    ]
    joined = "\n".join(texts).lower()
    for needle, warning in patterns:
        if needle in joined:
            warnings.append(warning)
    return warnings


def run_vllm_serve_bench_case(
    case: VllmServeBenchCase,
    *,
    status_callback: StatusCallback | None = None,
    stop_requested: StopRequested | None = None,
    poll_interval_s: int = 5,
) -> dict[str, Any]:
    container_case_dir = case.container_case_dir
    host_case_dir = case.host_case_dir
    if host_case_dir:
        os.makedirs(host_case_dir, exist_ok=True)
    container_mkdir(case.container_name, container_case_dir)
    serve_log_file = posixpath.join(container_case_dir, case.serve_log_name)
    bench_log_file = posixpath.join(container_case_dir, case.bench_log_name)
    serve_cmd, bench_cmd = build_vllm_serve_bench_commands(case)

    started_at = utc_ts()
    serve_pid = None
    bench_pid = None
    success = False
    error = None
    metrics: dict[str, Any] = {}
    serve_text = ""
    bench_text = ""
    stage = "starting_serve"

    def emit(event_stage: str, **extra: Any) -> None:
        if not status_callback:
            return
        status_callback(
            {
                "stage": event_stage,
                "container_name": case.container_name,
                "serve_port": case.serve_port,
                "serve_pid": serve_pid,
                "bench_pid": bench_pid,
                "serve_log_file": serve_log_file,
                "bench_log_file": bench_log_file,
                "serve_cmd": serve_cmd,
                "bench_cmd": bench_cmd,
                **extra,
            }
        )

    try:
        emit("starting_serve")
        serve_pid = container_exec_async(case.container_name, serve_cmd, serve_log_file)
        stage = "waiting_serve_ready"
        emit("waiting_serve_ready")
        ready = wait_container_http_ready(
            case.container_name,
            int(case.serve_port),
            int(case.ready_timeout or DEFAULT_READY_TIMEOUT),
            stop_requested,
        )
        if stop_requested and stop_requested():
            raise RuntimeError("vLLM case stop was requested.")
        if not ready:
            raise RuntimeError(
                "vLLM serve readiness check timed out inside the container."
            )

        stage = "starting_bench"
        emit("starting_bench", serve_ready=True)
        bench_pid = container_exec_async(case.container_name, bench_cmd, bench_log_file)
        stage = "bench_running"
        emit("bench_running")
        while True:
            if stop_requested and stop_requested():
                raise RuntimeError("vLLM case stop was requested.")
            bench_status = container_pid_status(
                case.container_name, bench_pid, bench_log_file, 80
            )
            emit("bench_running", bench_status=bench_status)
            if bench_status.get("completed"):
                break
            time.sleep(max(1, int(poll_interval_s)))

        serve_text = container_read_text(case.container_name, serve_log_file)
        bench_text = container_read_text(case.container_name, bench_log_file)
        metrics = parse_benchmark_metrics(bench_text)
        success = (
            bool(metrics.get("_rows")) and int(metrics.get("failed_requests") or 0) == 0
        )
        if not metrics.get("_rows"):
            error = "Benchmark result block was not found in bench log."
        stage = "completed" if success else "failed"
    except Exception as exc:
        error = str(exc)
        stage = "stopped" if stop_requested and stop_requested() else "failed"
        try:
            serve_text = container_read_text(case.container_name, serve_log_file)
        except Exception:
            serve_text = ""
        try:
            bench_text = container_read_text(case.container_name, bench_log_file)
            metrics = parse_benchmark_metrics(bench_text)
        except Exception:
            bench_text = ""
    finally:
        if bench_pid:
            try:
                bench_state = container_pid_status(
                    case.container_name, bench_pid, bench_log_file, 20
                )
                if bench_state.get("running"):
                    container_terminate_pid(
                        case.container_name, bench_pid, timeout_seconds=8
                    )
            except Exception:
                pass
        if serve_pid:
            try:
                container_terminate_pid(
                    case.container_name, serve_pid, timeout_seconds=8
                )
            except Exception:
                pass

    completed_at = utc_ts()
    metric_rows = metrics.get("_rows") or []
    result = {
        "success": success,
        "stage": stage,
        "error": error,
        "model": case.model,
        "container_name": case.container_name,
        "serve_port": case.serve_port,
        "config": {
            "model": case.model,
            "serve_cfg": dict(case.serve_cfg or {}),
            "bench_cfg": dict(case.bench_cfg or {}),
            "env": dict(case.env or {}),
            "vllm_command": case.vllm_command,
            "ready_timeout": case.ready_timeout,
        },
        "commands": {"serve": serve_cmd, "bench": bench_cmd},
        "pids": {"serve": serve_pid, "bench": bench_pid},
        "logs": {"serve": serve_log_file, "bench": bench_log_file},
        "artifacts": {
            "container_case_dir": container_case_dir,
            "host_case_dir": host_case_dir,
        },
        "timing": {
            "started_at": started_at,
            "completed_at": completed_at,
            "duration_s": round(completed_at - started_at, 3),
        },
        "metrics": {key: value for key, value in metrics.items() if key != "_rows"},
        "metric_rows": metric_rows,
        "warnings": collect_warnings(serve_text, bench_text),
        "metadata": dict(case.metadata or {}),
        # Backward-compatible fields for existing plugin summaries.
        "serve_cmd": serve_cmd,
        "bench_cmd": bench_cmd,
        "serve_pid": serve_pid,
        "bench_pid": bench_pid,
        "serve_log_file": serve_log_file,
        "bench_log_file": bench_log_file,
        "container_case_dir": container_case_dir,
        "host_case_dir": host_case_dir,
        "started_at": started_at,
        "completed_at": completed_at,
        "duration_s": round(completed_at - started_at, 3),
    }
    if host_case_dir:
        Path(os.path.join(host_case_dir, "case_result.json")).write_text(
            json_dumps(result), encoding="utf-8"
        )
    return result
