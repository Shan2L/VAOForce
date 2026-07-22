import json
import gzip
import importlib.util
import os
import re
import signal
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

from vaoforce_common.docker_runtime import (
    container_exec_async,
    container_pid_status,
    get_docker_client,
)
from vaoforce_common import vaoforce_workspace


def vaoforce_home() -> Path:
    return vaoforce_workspace()


def workflow_root() -> Path:
    path = vaoforce_home() / "logs" / "traceLens_workflows"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_status(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_status(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_container_json(
    container_name: str, path: str
) -> tuple[bool, dict | None, str | None]:
    docker_client = get_docker_client()
    container = docker_client.containers.get(container_name)
    script = (
        "import json, pathlib, sys; "
        "p=pathlib.Path(sys.argv[1]); "
        "print(json.dumps({'exists': p.exists(), 'data': json.loads(p.read_text()) if p.exists() else None}))"
    )
    result = container.exec_run(
        f"bash -lc {shlex.quote(f'python3 -c {shlex.quote(script)} {shlex.quote(path)}')}"
    )
    output = getattr(result, "output", b"").decode("utf-8", errors="replace").strip()
    if getattr(result, "exit_code", 1) != 0:
        return False, None, output or "failed to read container JSON"
    try:
        payload = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, None, str(exc)
    return bool(payload.get("exists")), payload.get("data"), None


def process_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def tracelens_available() -> bool:
    return importlib.util.find_spec("TraceLens") is not None


def container_exec_sync(container_name: str, command: str) -> tuple[int, str]:
    docker_client = get_docker_client()
    container = docker_client.containers.get(container_name)
    result = container.exec_run(f"bash -lc {shlex.quote(command)}")
    output = getattr(result, "output", b"").decode("utf-8", errors="replace").strip()
    return int(getattr(result, "exit_code", 1)), output


def check_container_tracelens_deps(
    container_name: str, python_executable: str = "python3"
) -> dict:
    imports = {
        "TraceLens": "TraceLens",
        "TraceLens microbench": "TraceLens.PerfModel.benchmarking.microbench",
        "torch": "torch",
        "triton": "triton",
    }
    checks = {}
    missing = []
    for label, module in imports.items():
        import_snippet = f"import {module}; print('ok')"
        cmd = f"{shlex.quote(python_executable)} -c " f"{shlex.quote(import_snippet)}"
        exit_code, output = container_exec_sync(container_name, cmd)
        ok = exit_code == 0
        checks[label] = {"ok": ok, "output": output}
        if not ok:
            missing.append(label)
    return {
        "container_name": container_name,
        "python_executable": python_executable,
        "ok": not missing,
        "missing": missing,
        "checks": checks,
    }


def install_container_tracelens_deps_command(params: dict) -> str:
    python_executable = params.get("python_executable") or "python3"
    packages = [
        params.get("tracelens_spec") or "git+https://github.com/AMD-AGI/TraceLens.git"
    ]
    if params.get("install_torch_triton"):
        packages.extend(["torch", "triton"])
    quoted_packages = " ".join(shlex.quote(package) for package in packages)
    return (
        f"{shlex.quote(python_executable)} -m pip install --upgrade pip && "
        f"{shlex.quote(python_executable)} -m pip install {quoted_packages} && "
        f"{shlex.quote(python_executable)} - <<'PY'\n"
        "import TraceLens\n"
        "import TraceLens.PerfModel.benchmarking.microbench\n"
        "import torch\n"
        "import triton\n"
        "print('TraceLens container dependencies OK')\n"
        "PY"
    )


def build_container_tracelens_install_next_action(params: dict, deps: dict) -> dict:
    container_name = params.get("container_name")
    python_executable = params.get("python_executable") or "python3"
    summary = (
        f"Container {container_name} is missing TraceLens hardware benchmark dependencies: "
        f"{', '.join(deps.get('missing') or [])}. Install TraceLens into this container now? "
        "This will run pip inside the container. PyTorch/Triton are only installed if requested."
    )
    return {
        "type": "confirmation",
        "tool_name": "install_tracelens_container_deps",
        "summary": summary,
        "parameters": {
            "container_name": container_name,
            "python_executable": python_executable,
            "tracelens_spec": "git+https://github.com/AMD-AGI/TraceLens.git",
            "install_torch_triton": False,
        },
        "instructions": (
            "Show a VAOForce confirmation card. If torch or triton are also missing in the "
            "container and the user wants this tool to install them, set install_torch_triton=true; "
            "otherwise install only TraceLens and rely on the container's existing torch/triton."
        ),
    }


def sanitize_tracelens_markdown(content: str) -> str:
    """Remove TraceLens machine-readable comments that break Markdown rendering."""
    cleaned_lines = []
    for line in content.splitlines():
        # Drop standalone HTML comment markers, e.g. impact-begin/end.
        if re.fullmatch(r"\s*<!--.*?-->\s*", line):
            continue
        # Remove inline comments, especially row-level markers after table rows.
        cleaned_lines.append(re.sub(r"\s*<!--.*?-->\s*", "", line).rstrip())
    return "\n".join(cleaned_lines).strip() + "\n"


def iter_payload_items(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            key_path = f"{prefix}.{key}" if prefix else str(key)
            yield key_path, child
            yield from iter_payload_items(child, key_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            key_path = f"{prefix}[{index}]"
            yield key_path, child
            yield from iter_payload_items(child, key_path)


def path_from_value(value) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return Path(value).expanduser()
    except (TypeError, ValueError):
        return None


def is_trace_path(value: str) -> bool:
    lowered = value.lower()
    return lowered.endswith((".json", ".json.gz")) and any(
        token in lowered for token in ("trace", "profile", "profiler")
    )


def trace_contains_graph_launch(
    trace_path: str, max_bytes: int = 8 * 1024 * 1024
) -> tuple[bool, str | None]:
    path = Path(trace_path)
    try:
        if str(path).endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as handle:
                content = handle.read(max_bytes)
        else:
            with path.open("r", encoding="utf-8", errors="ignore") as handle:
                content = handle.read(max_bytes)
    except OSError as exc:
        return False, str(exc)
    lowered = content.lower()
    return ("hipgraphlaunch" in lowered or "cudagraphlaunch" in lowered), None


def normalize_trace_paths(params: dict) -> list[str]:
    traces = params.get("trace_paths")
    if traces is None:
        return [params["trace_path"]] if params.get("trace_path") else []
    if not isinstance(traces, list):
        return []
    normalized = []
    seen = set()
    for trace in traces:
        if not isinstance(trace, str) or not trace.strip():
            continue
        if trace not in seen:
            normalized.append(trace)
            seen.add(trace)
    return normalized


def infer_trace_paths(params: dict, payload: dict) -> tuple[list[str], list[str]]:
    evidence = []
    traces = normalize_trace_paths(params)
    if traces:
        if len(traces) > 1:
            evidence.append(
                f"Received {len(traces)} explicit trace_paths for multi-rank analysis."
            )
        return traces, evidence

    candidates = []
    seen = set()
    for key_path, value in iter_payload_items(payload):
        candidate = path_from_value(value)
        if not candidate:
            continue
        candidate_str = str(candidate)
        if candidate_str in seen or not is_trace_path(candidate_str):
            continue
        candidates.append(candidate_str)
        seen.add(candidate_str)
        evidence.append(f"Found trace candidate in profiling payload at {key_path}.")

    return candidates, evidence


def infer_capture_folder(params: dict) -> tuple[str | None, list[str]]:
    reasons = []
    explicit = path_from_value(params.get("capture_folder"))
    if explicit:
        if explicit.exists() and explicit.is_dir():
            reasons.append("capture_folder was provided and exists.")
        else:
            reasons.append(
                "capture_folder was provided but is not an existing directory."
            )
        return str(explicit), reasons

    payload = (
        params.get("profiling_payload")
        if isinstance(params.get("profiling_payload"), dict)
        else {}
    )
    for key_path, value in iter_payload_items(payload):
        key = key_path.lower()
        if "capture" not in key or not any(
            token in key for token in ("folder", "path", "dir")
        ):
            continue
        candidate = path_from_value(value)
        if candidate and candidate.exists() and candidate.is_dir():
            reasons.append(
                f"Found existing capture directory in profiling payload at {key_path}."
            )
            return str(candidate), reasons

    trace_path = path_from_value(params.get("trace_path"))
    if trace_path:
        sibling_names = (
            "capture",
            "captures",
            "graph_capture",
            "graph_captures",
            "cuda_graph_capture",
        )
        search_dirs = [trace_path.parent, trace_path.parent.parent]
        for base_dir in search_dirs:
            for name in sibling_names:
                candidate = base_dir / name
                if candidate.exists() and candidate.is_dir():
                    reasons.append(
                        f"Found likely capture directory next to trace: {candidate}."
                    )
                    return str(candidate), reasons

    return None, reasons


def recommend_tracelens_analysis_config(params, **kwargs):
    del kwargs
    payload = (
        params.get("profiling_payload")
        if isinstance(params.get("profiling_payload"), dict)
        else {}
    )
    trace_paths, trace_evidence = infer_trace_paths(params, payload)
    trace_path = trace_paths[0] if trace_paths else None
    reference_trace_path = params.get("reference_trace_path")
    platform = (
        params.get("platform") or payload.get("platform") or payload.get("gpu_platform")
    )
    gpu_arch_json_path = params.get("gpu_arch_json_path") or payload.get(
        "gpu_arch_json_path"
    )
    output_dir = params.get("output_dir")
    container_name = params.get("container_name") or payload.get("container_name")
    node = params.get("node") or payload.get("node") or "local"
    analysis_mode = params.get("analysis_mode") or "inference"
    evidence = trace_evidence
    tensor_parallel_size = None
    for key_path, value in iter_payload_items(payload):
        key = key_path.lower()
        if (
            key.endswith(".-tp")
            or key.endswith(".--tensor-parallel-size")
            or key in ("-tp", "--tensor-parallel-size")
        ):
            try:
                tensor_parallel_size = int(value)
                evidence.append(
                    f"Payload field {key_path} indicates tensor parallel size {tensor_parallel_size}."
                )
            except (TypeError, ValueError):
                pass

    capture_folder, capture_reasons = infer_capture_folder(
        {**params, "profiling_payload": payload}
    )
    evidence.extend(capture_reasons)

    graph_score = 0
    eager_score = 0
    for key_path, value in iter_payload_items(payload):
        key = key_path.lower()
        text = str(value).lower() if isinstance(value, (str, int, float, bool)) else ""
        combined = f"{key} {text}"
        if any(
            token in combined
            for token in (
                "graph replay",
                "graph_replay",
                "cudagraph",
                "cuda_graph",
                "capture_folder",
            )
        ):
            graph_score += 2
            evidence.append(f"Payload field {key_path} suggests graph replay/capture.")
        if "enforce_eager" in key or "--enforce-eager" in key:
            if value is True or text in ("true", "1", "yes"):
                eager_score += 3
                evidence.append(f"Payload field {key_path} enables eager execution.")
            elif value is False or text in ("false", "0", "no"):
                graph_score += 1
                evidence.append(f"Payload field {key_path} disables enforce_eager.")

    if trace_path:
        lowered_trace = trace_path.lower()
        if any(
            token in lowered_trace
            for token in (
                "graph_replay",
                "graph-replay",
                "cudagraph",
                "cuda_graph",
                "capture",
            )
        ):
            graph_score += 2
            evidence.append("trace_path name suggests graph replay or capture.")
        elif any(token in lowered_trace for token in ("torch", "profile", "trace")):
            eager_score += 1
            evidence.append("trace_path looks like a normal torch profiler trace.")
        has_graph_launch, graph_scan_error = trace_contains_graph_launch(trace_path)
        if has_graph_launch:
            graph_score += 5
            evidence.append(
                "Trace content contains hipGraphLaunch/cudaGraphLaunch; graph replay + capture is recommended."
            )
        elif graph_scan_error:
            evidence.append(
                f"Could not scan trace for graph launch markers: {graph_scan_error}"
            )

    if params.get("execution_mode") == "graph replay + capture":
        graph_score += 5
        evidence.append(
            "execution_mode was explicitly provided as graph replay + capture."
        )
    elif params.get("execution_mode") == "eager":
        eager_score += 5
        evidence.append("execution_mode was explicitly provided as eager.")

    if capture_folder:
        graph_score += 3

    if graph_score > eager_score:
        execution_mode = "graph replay + capture"
        confidence = "high" if graph_score >= eager_score + 3 else "medium"
    elif eager_score > graph_score:
        execution_mode = "eager"
        confidence = "medium" if eager_score >= graph_score + 2 else "low"
    else:
        execution_mode = "eager"
        confidence = "low"
        evidence.append(
            "No reliable graph replay/capture evidence found; defaulting recommendation to eager."
        )

    missing = []
    if not trace_path:
        missing.append("trace_path")
    if not platform:
        missing.append("platform")
    if not gpu_arch_json_path:
        missing.append("gpu_arch_json_path")
    if execution_mode == "graph replay + capture" and not capture_folder:
        missing.append("capture_folder")

    recommended_config = {
        "trace_path": trace_path,
        "trace_paths": trace_paths if len(trace_paths) > 1 else None,
        "reference_trace_path": reference_trace_path,
        "platform": platform,
        "analysis_mode": analysis_mode,
        "execution_mode": execution_mode,
        "capture_folder": (
            capture_folder if execution_mode == "graph replay + capture" else None
        ),
        "node": node,
        "container_name": container_name,
        "gpu_arch_json_path": gpu_arch_json_path,
        "output_dir": output_dir,
        "max_turns": params.get("max_turns") or 80,
    }
    confirmation_summary = (
        "TraceLens analysis recommendation: "
        f"trace_path={trace_path}, trace_count={len(trace_paths) or 1}, "
        f"platform={platform}, analysis_mode={analysis_mode}, "
        f"execution_mode={execution_mode}, capture_folder={recommended_config['capture_folder']}, "
        f"gpu_arch_json_path={gpu_arch_json_path}, output_dir={output_dir or 'default'}."
    )
    return json.dumps(
        {
            "success": True,
            "recommended_config": recommended_config,
            "confidence": confidence,
            "evidence": evidence,
            "missing_required_fields": missing,
            "multi_rank_collective_report_recommended": bool(
                (tensor_parallel_size and tensor_parallel_size > 1)
                or len(trace_paths) > 1
            ),
            "hardware_baseline_required": True,
            "hardware_baseline_next_action": (
                build_hardware_baseline_next_action(
                    {**params, "platform": platform, "container_name": container_name}
                )
                if not gpu_arch_json_path
                else None
            ),
            "requires_user_confirmation": True,
            "needs_user_choice": confidence == "low" or bool(missing),
            "confirmation_summary": confirmation_summary,
            "instructions": (
                "Show this recommendation to the user. If confidence is low or fields are "
                "missing, ask the user to choose or provide them. Only call "
                "run_tracelens_analysis after the user confirms the final config with "
                "confirmed=true and this or an updated confirmation_summary."
            ),
        },
        ensure_ascii=False,
    )


def get_tracelens_analysis_example_config(params, **kwargs):
    del params, kwargs
    return json.dumps(
        {
            "success": True,
            "config": {
                "trace_path": "/path/to/trace.json",
                "trace_paths": [
                    "/path/to/rank0_trace.json",
                    "/path/to/rank1_trace.json",
                ],
                "reference_trace_path": None,
                "platform": "MI300X",
                "analysis_mode": "inference",
                "execution_mode": "eager",
                "capture_folder": None,
                "node": "local",
                "container_name": "optional-container",
                "gpu_arch_json_path": "/path/to/MI300X.json",
                "output_dir": "/home/USER/.vaoforce/tracelens_reports/run-name",
                "max_turns": 80,
            },
            "instructions": (
                "Prefer recommend_tracelens_analysis_config first when you have a "
                "profiling payload or trace path. Use run_tracelens_analysis after "
                "confirming trace_path, platform, analysis_mode, execution_mode, and "
                "output_dir. The plugin uses Hermes CLI, not Cursor agent CLI, to run "
                "the TraceLens Agent Analysis workflow and generate analysis.md."
            ),
        }
    )


def build_prompt(params: dict, output_dir: Path) -> str:
    trace_path = params["trace_path"]
    reference_trace_path = params.get("reference_trace_path")
    platform = params["platform"]
    analysis_mode = params.get("analysis_mode") or "inference"
    execution_mode = params.get("execution_mode") or "eager"
    capture_folder = params.get("capture_folder")
    node = params.get("node") or "local"
    container_name = params.get("container_name") or "not applicable"
    gpu_arch_json_path = params.get("gpu_arch_json_path")
    trace_rank = params.get("trace_rank")
    trace_count = params.get("trace_count")

    if execution_mode == "graph replay + capture":
        trace_label = f"graph replay trace {trace_path}"
    else:
        trace_label = f"trace {trace_path}"

    if reference_trace_path:
        trace_part = f"on baseline {trace_label} and candidate/reference trace {reference_trace_path}. Always treat the first trace as baseline."
    else:
        trace_part = f"on {trace_label}."

    capture_part = f", capture folder {capture_folder}" if capture_folder else ""
    rank_part = (
        f" This is rank {trace_rank} of {trace_count} tensor-parallel/distributed traces; "
        "analyze this rank independently and call out rank-local bottlenecks, collectives, "
        "communication stalls, and any evidence that should be compared across ranks."
        if trace_count and int(trace_count) > 1
        else ""
    )
    arch_part = (
        f" Use GPU hardware baseline arch JSON at {gpu_arch_json_path} for roofline analysis."
        if gpu_arch_json_path
        else " If a platform arch JSON is required and missing, report that explicitly."
    )
    return (
        "Follow the analysis orchestrator installed with the TraceLens pip package "
        "(look under TraceLens/Agent/Analysis/.cursor/skills/ in the package installation directory) "
        f"and run the full agentic analysis workflow {trace_part} "
        f"Use platform {platform}, analysis mode {analysis_mode}, execution mode {execution_mode}{capture_part}, "
        f"node {node}, container {container_name}, output to {output_dir}. "
        f"{rank_part} {arch_part} "
        "Run non-interactively, do not ask follow-up questions unless absolutely required. "
        "The required final user-facing artifact is analysis.md. Ensure analysis.md is written under the output directory."
    )


def validate_request(params: dict) -> str | None:
    if params.get("confirmed") is not True:
        return "Refusing to run TraceLens analysis before explicit user confirmation."
    if not params.get("confirmation_summary"):
        return "Missing confirmation_summary for confirmed TraceLens analysis."
    trace_paths = normalize_trace_paths(params)
    if params.get("trace_paths") is not None and not isinstance(
        params.get("trace_paths"), list
    ):
        return "trace_paths must be an array of trace paths."
    if not trace_paths:
        return "Missing required parameter: trace_path or trace_paths"
    for trace_path in trace_paths:
        if not Path(trace_path).exists():
            return f"trace_path does not exist: {trace_path}"
    if not params.get("platform"):
        return "Missing required parameter: platform"
    if (params.get("execution_mode") == "graph replay + capture") and not params.get(
        "capture_folder"
    ):
        return "capture_folder is required for graph replay + capture mode."
    if params.get("execution_mode") == "graph replay + capture":
        capture_folder = Path(params["capture_folder"])
        if not capture_folder.exists():
            return f"capture_folder does not exist: {capture_folder}"
        if not capture_folder.is_dir():
            return f"capture_folder must be a directory: {capture_folder}"
    arch_path = params.get("gpu_arch_json_path")
    if arch_path and not Path(arch_path).exists():
        return f"gpu_arch_json_path does not exist: {arch_path}"
    return None


def build_hardware_baseline_next_action(params: dict) -> dict:
    platform = params.get("platform") or "current GPU"
    container_name = params.get("container_name")
    output_path = params.get("suggested_gpu_arch_json_path")
    if not output_path:
        if container_name:
            output_path = f"/app/VAOForce/workdir/tracelens_arch/{platform}.json"
        else:
            output_path = str(vaoforce_home() / "tracelens_arch" / f"{platform}.json")
    summary = (
        f"TraceLens analysis requires a measured hardware baseline arch JSON for {platform}. "
        "Do you already have one to provide as gpu_arch_json_path? If not, confirm running "
        "the TraceLens hardware microbenchmark before analysis."
    )
    return {
        "type": "choice_then_confirmation",
        "summary": summary,
        "choices": [
            {
                "label": "Use existing arch JSON",
                "required_field": "gpu_arch_json_path",
                "instructions": "Ask the user for the existing hardware baseline arch JSON path, then call run_tracelens_analysis with gpu_arch_json_path.",
            },
            {
                "label": "Run hardware microbenchmark",
                "tool_name": "run_tracelens_hardware_benchmark",
                "parameters": {
                    "platform": platform,
                    "container_name": container_name,
                    "output_path": output_path,
                    "device": params.get("device", 0),
                    "confirmed": False,
                },
                "instructions": (
                    "Show a VAOForce confirmation card before running the hardware microbenchmark. "
                    "After it completes, show the generated arch JSON and pass its output_path "
                    "as gpu_arch_json_path to run_tracelens_analysis."
                ),
            },
        ],
    }


def hardware_baseline_gate(params: dict) -> dict | None:
    if params.get("gpu_arch_json_path"):
        return None
    return {
        "success": False,
        "error": (
            "Missing required hardware baseline: gpu_arch_json_path. "
            "TraceLens analysis must not run before a measured platform baseline is provided."
        ),
        "requires_hardware_baseline": True,
        "next_action": build_hardware_baseline_next_action(params),
    }


def build_capture_folder_next_action(params: dict) -> dict:
    trace_path = params.get("trace_path") or (
        normalize_trace_paths(params)[0] if normalize_trace_paths(params) else None
    )
    return {
        "type": "choice_then_confirmation",
        "summary": (
            "The profiler trace contains GPU graph replay markers "
            "(hipGraphLaunch/cudaGraphLaunch), but no graph capture folder was provided. "
            "TraceLens graph replay + capture analysis needs the graph capture folder to "
            "merge call-stack and shape information into the replay trace."
        ),
        "choices": [
            {
                "label": "Provide graph capture folder",
                "required_field": "capture_folder",
                "instructions": (
                    "Ask the user for the graph capture folder path. Then retry "
                    "run_tracelens_analysis with execution_mode='graph replay + capture', "
                    f"trace_path={trace_path}, and the provided capture_folder."
                ),
            },
            {
                "label": "Run eager analysis anyway",
                "instructions": (
                    "Only continue without capture_folder if the user explicitly accepts "
                    "that graph replay call-stack/shape attribution may be incomplete."
                ),
                "override_field": "allow_missing_capture_folder_for_graph_trace",
            },
        ],
    }


def graph_capture_gate(params: dict) -> dict | None:
    if params.get("capture_folder") or params.get(
        "allow_missing_capture_folder_for_graph_trace"
    ):
        return None
    for trace_path in normalize_trace_paths(params):
        has_graph_launch, _error = trace_contains_graph_launch(trace_path)
        if has_graph_launch:
            return {
                "success": False,
                "error": (
                    "Graph replay trace detected but capture_folder is missing. "
                    "TraceLens analysis must ask for the graph capture folder before running."
                ),
                "requires_capture_folder": True,
                "next_action": build_capture_folder_next_action(
                    {**params, "trace_path": trace_path}
                ),
            }
    return None


STANDALONE_HARDWARE_BENCHMARK = r"""
import argparse
import json
import time
from pathlib import Path

import torch


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn, warmup: int, rep: int) -> float:
    for _ in range(max(0, warmup)):
        fn()
    sync()
    start = time.perf_counter()
    for _ in range(max(1, rep)):
        fn()
    sync()
    return (time.perf_counter() - start) / max(1, rep)


def matmul_tflops(device: torch.device, dtype: torch.dtype, warmup: int, rep: int, size: int) -> dict:
    a = torch.randn((size, size), device=device, dtype=dtype)
    b = torch.randn((size, size), device=device, dtype=dtype)
    def run():
        return a @ b
    seconds = timed(run, warmup, rep)
    # GEMM FLOPs = 2MNK for square matrices.
    tflops = (2 * size * size * size) / seconds / 1e12
    return {"size": size, "dtype": str(dtype), "seconds": seconds, "tflops": tflops}


def bandwidth_gbps(device: torch.device, warmup: int, rep: int, elements: int) -> dict:
    x = torch.randn((elements,), device=device, dtype=torch.float32)
    y = torch.empty_like(x)
    def run():
        y.copy_(x)
        return y
    seconds = timed(run, warmup, rep)
    # One read + one write.
    bytes_moved = x.numel() * x.element_size() * 2
    return {
        "elements": elements,
        "seconds": seconds,
        "gbps": bytes_moved / seconds / 1e9,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--platform", default="gpu")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rep", type=int, default=50)
    parser.add_argument("--skip-vector", action="store_true")
    parser.add_argument("--skip-bandwidth", action="store_true")
    parser.add_argument("--matmul-size", type=int, default=4096)
    parser.add_argument("--bandwidth-elements", type=int, default=134217728)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda is not available; cannot benchmark ROCm GPU.")
    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    measurements = {
        "schema_version": "vaoforce_standalone_hardware_baseline_v1",
        "backend": "standalone_torch",
        "platform": args.platform,
        "device": args.device,
        "torch_version": torch.__version__,
        "torch_hip_version": getattr(torch.version, "hip", None),
        "device_name": torch.cuda.get_device_name(device),
        "created_at": time.time(),
        "notes": [
            "Generated without importing TraceLens.",
            "This is a VAOForce standalone hardware baseline. If TraceLens analysis rejects this schema, rerun with benchmark_backend=tracelens.",
        ],
    }
    if not args.skip_vector:
        vector = {}
        for name, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16), ("fp32", torch.float32)):
            try:
                vector[name] = matmul_tflops(device, dtype, args.warmup, args.rep, args.matmul_size)
            except Exception as exc:
                vector[name] = {"error": str(exc)}
        measurements["vector_tflops"] = vector
        # Common aliases for downstream consumers that expect peak-like numbers.
        measurements["peak_tflops"] = {
            key: value.get("tflops")
            for key, value in vector.items()
            if isinstance(value, dict) and value.get("tflops") is not None
        }
    if not args.skip_bandwidth:
        measurements["hbm_bandwidth"] = bandwidth_gbps(
            device, args.warmup, args.rep, args.bandwidth_elements
        )
        measurements["hbm_bandwidth_gbps"] = measurements["hbm_bandwidth"].get("gbps")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(measurements, indent=2), encoding="utf-8")
    print(json.dumps(measurements, indent=2))


if __name__ == "__main__":
    main()
"""


def validate_trace_merge_request(params: dict) -> str | None:
    if params.get("confirmed") is not True:
        return (
            "Refusing to run TraceLens trace merge before explicit user confirmation."
        )
    if not params.get("confirmation_summary"):
        return "Missing confirmation_summary for confirmed TraceLens trace merge."
    merge_mode = params.get("merge_mode") or "multi-rank trace fusion"
    if merge_mode == "multi-rank trace fusion":
        trace_paths = normalize_trace_paths(params)
        if len(trace_paths) < 2:
            return "multi-rank trace fusion requires trace_paths with at least two trace files."
        for trace_path in trace_paths:
            if not Path(trace_path).exists():
                return f"trace_path does not exist: {trace_path}"
    elif merge_mode == "graph replay + capture":
        trace_path = params.get("trace_path")
        if not trace_path:
            return "graph replay + capture merge requires trace_path."
        if not Path(trace_path).exists():
            return f"trace_path does not exist: {trace_path}"
        capture_folder = params.get("capture_folder")
        if not capture_folder:
            return "graph replay + capture merge requires capture_folder."
        if not Path(capture_folder).exists():
            return f"capture_folder does not exist: {capture_folder}"
        if not Path(capture_folder).is_dir():
            return f"capture_folder must be a directory: {capture_folder}"
    else:
        return f"Unsupported merge_mode: {merge_mode}"
    return None


def check_tracelens_container_deps(params, **kwargs):
    del kwargs
    try:
        container_name = params["container_name"]
    except KeyError:
        return json.dumps(
            {"success": False, "error": "Missing required parameter: container_name"}
        )
    python_executable = params.get("python_executable") or "python3"
    try:
        deps = check_container_tracelens_deps(container_name, python_executable)
    except Exception as exc:
        return json.dumps({"success": False, "error": str(exc)})
    return json.dumps({"success": True, "dependencies": deps})


def install_tracelens_container_deps(params, **kwargs):
    del kwargs
    if params.get("confirmed") is not True:
        return json.dumps(
            {
                "success": False,
                "error": "Refusing to install container dependencies before explicit user confirmation.",
            }
        )
    if not params.get("confirmation_summary"):
        return json.dumps(
            {
                "success": False,
                "error": "Missing confirmation_summary for confirmed dependency installation.",
            }
        )
    try:
        container_name = params["container_name"]
    except KeyError:
        return json.dumps(
            {"success": False, "error": "Missing required parameter: container_name"}
        )

    workflow_id = f"tracelens-deps-{uuid.uuid4().hex[:12]}"
    container_workdir = params.get("container_workdir") or "/app/VAOForce/workdir"
    log_file = str(Path(container_workdir) / "tracelens_logs" / f"{workflow_id}.log")
    status_file = workflow_root() / f"{workflow_id}.status.json"
    cmd = install_container_tracelens_deps_command(params)
    status = {
        "success": True,
        "workflow_id": workflow_id,
        "stage": "running",
        "container_name": container_name,
        "cmd": cmd,
        "log_file": log_file,
        "updated_at": time.time(),
    }
    write_status(status_file, status)
    try:
        pid = container_exec_async(container_name, cmd, log_file)
    except Exception as exc:
        status.update(
            {
                "success": False,
                "stage": "failed",
                "error": str(exc),
                "updated_at": time.time(),
            }
        )
        write_status(status_file, status)
        return json.dumps(
            {"success": False, "error": str(exc), "status_file": str(status_file)}
        )
    status.update({"install_pid": pid, "updated_at": time.time()})
    write_status(status_file, status)
    return json.dumps(
        {
            "success": True,
            "workflow_id": workflow_id,
            "install_pid": pid,
            "status_file": str(status_file),
            "container_name": container_name,
            "log_file": log_file,
        }
    )


def poll_tracelens_container_deps_install(params, **kwargs):
    del kwargs
    try:
        status_file = Path(params["status_file"])
    except KeyError:
        return json.dumps(
            {"success": False, "error": "Missing required parameter: status_file"}
        )
    try:
        status = read_status(status_file)
    except OSError as exc:
        return json.dumps({"success": False, "error": str(exc)})
    try:
        pid_status = container_pid_status(
            container_name=status["container_name"],
            pid=status["install_pid"],
            log_file=status.get("log_file"),
            tail_lines=int(params.get("tail_lines") or 60),
        )
    except Exception as exc:
        return json.dumps({"success": False, "error": str(exc)})
    running = bool(pid_status["running"])
    completed = not running
    status.update(
        {
            "stage": "completed" if completed else "running",
            "running": running,
            "completed": completed,
            "install_status": pid_status,
            "updated_at": time.time(),
        }
    )
    if completed:
        try:
            status["dependencies"] = check_container_tracelens_deps(
                status["container_name"],
                params.get("python_executable") or "python3",
            )
        except Exception as exc:
            status["dependency_check_error"] = str(exc)
    write_status(status_file, status)
    return json.dumps({"success": True, "workflow_status": status})


def run_tracelens_trace_merge(params, **kwargs):
    del kwargs
    error = validate_trace_merge_request(params)
    if error:
        return json.dumps({"success": False, "error": error})
    if not tracelens_available():
        return json.dumps(
            {
                "success": False,
                "error": "TraceLens is not installed in the Hermes Python environment. Run: VAOFORCE_INSTALL_TRACELENS=1 bash install.sh",
            }
        )

    workflow_id = f"tracelens-merge-{uuid.uuid4().hex[:12]}"
    merge_mode = params.get("merge_mode") or "multi-rank trace fusion"
    output_dir = Path(
        params.get("output_dir") or (vaoforce_home() / "tracelens_merged" / workflow_id)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if params.get("output_path"):
        output_path = Path(params["output_path"])
    elif merge_mode == "graph replay + capture":
        output_path = output_dir / "augmented_graph_trace.json.gz"
    else:
        output_path = output_dir / "merged_trace.json.gz"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_file = workflow_root() / f"{workflow_id}.status.json"
    log_file = workflow_root() / f"{workflow_id}.log"
    result_file = output_dir / "merge_result.json"

    payload = {
        "merge_mode": merge_mode,
        "trace_path": params.get("trace_path"),
        "trace_paths": normalize_trace_paths(params),
        "capture_folder": params.get("capture_folder"),
        "metadata_json_path": params.get("metadata_json_path"),
        "output_path": str(output_path),
        "result_file": str(result_file),
        "include_pyfunc": bool(params.get("include_pyfunc")),
        "use_multiprocessing": bool(params.get("use_multiprocessing")),
        "max_workers": params.get("max_workers"),
    }
    merge_script = r"""
import gzip
import json
import sys
from pathlib import Path

params = json.loads(sys.argv[1])
result_file = Path(params["result_file"])
output_path = Path(params["output_path"])
output_path.parent.mkdir(parents=True, exist_ok=True)
try:
    if params["merge_mode"] == "multi-rank trace fusion":
        from TraceLens.TraceFusion.trace_fuse import TraceFuse

        output_base = str(output_path)
        if output_base.endswith(".gz"):
            output_base = output_base[:-3]
        fuser = TraceFuse(
            params["trace_paths"],
            use_multiprocessing=params.get("use_multiprocessing", False),
            max_workers=params.get("max_workers"),
        )
        final_output = fuser.merge_and_save(
            output_file=output_base,
            include_pyfunc=params.get("include_pyfunc", False),
        )
        result = {
            "success": True,
            "merge_mode": params["merge_mode"],
            "output_path": final_output,
            "trace_count": len(params["trace_paths"]),
        }
    elif params["merge_mode"] == "graph replay + capture":
        from TraceLens.Reporting.generate_perf_report_pytorch_inference import classify_graph_capture_trace
        from TraceLens.Trace2Tree.trace_capture_merge_experimental import merge_capture_trace_into_graph

        capture_folder = params["capture_folder"]
        metadata_json_path = params.get("metadata_json_path") or str(Path(capture_folder) / "execution_details.json")
        classify_graph_capture_trace(capture_folder)
        augmented_tree = merge_capture_trace_into_graph(capture_folder, metadata_json_path, params["trace_path"])
        if augmented_tree is None:
            raise RuntimeError("TraceLens graph capture merge returned None.")
        trace_json = dict(getattr(augmented_tree, "trace_metadata", {}) or {})
        trace_json["traceEvents"] = augmented_tree.events
        trace_json["vaoforce_merge_mode"] = params["merge_mode"]
        trace_json["vaoforce_source_trace_path"] = params["trace_path"]
        trace_json["vaoforce_capture_folder"] = capture_folder
        if str(output_path).endswith(".gz"):
            with gzip.open(output_path, "wt", encoding="utf-8") as handle:
                json.dump(trace_json, handle)
        else:
            output_path.write_text(json.dumps(trace_json), encoding="utf-8")
        result = {
            "success": True,
            "merge_mode": params["merge_mode"],
            "output_path": str(output_path),
            "event_count": len(augmented_tree.events),
            "metadata_json_path": metadata_json_path,
        }
    else:
        raise ValueError(f"Unsupported merge_mode: {params['merge_mode']}")
except Exception as exc:
    result = {"success": False, "error": str(exc), "merge_mode": params.get("merge_mode")}
result_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
if not result.get("success"):
    raise SystemExit(1)
"""
    cmd = [sys.executable, "-c", merge_script, json.dumps(payload)]
    status = {
        "success": True,
        "workflow_id": workflow_id,
        "stage": "running",
        "merge_mode": merge_mode,
        "cmd": cmd,
        "output_path": str(output_path),
        "result_file": str(result_file),
        "log_file": str(log_file),
        "updated_at": time.time(),
    }
    if merge_mode == "multi-rank trace fusion":
        status["trace_paths"] = payload["trace_paths"]
    else:
        status["trace_path"] = payload["trace_path"]
        status["capture_folder"] = payload["capture_folder"]
    write_status(status_file, status)
    with log_file.open("a", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            cmd,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "HERMES_ENABLE_PROJECT_PLUGINS": "true"},
        )
    status.update({"merge_pid": proc.pid, "updated_at": time.time()})
    write_status(status_file, status)
    return json.dumps(
        {
            "success": True,
            "workflow_id": workflow_id,
            "merge_pid": proc.pid,
            "status_file": str(status_file),
            "merge_mode": merge_mode,
            "output_path": str(output_path),
            "result_file": str(result_file),
            "log_file": str(log_file),
        }
    )


def poll_tracelens_trace_merge(params, **kwargs):
    del kwargs
    try:
        status_file = Path(params["status_file"])
    except KeyError:
        return json.dumps(
            {"success": False, "error": "Missing required parameter: status_file"}
        )
    try:
        status = read_status(status_file)
    except OSError as exc:
        return json.dumps({"success": False, "error": str(exc)})
    pid = status.get("merge_pid")
    running = bool(pid and process_running(int(pid)))
    output_path = Path(status.get("output_path", ""))
    result_file = Path(status.get("result_file", ""))
    result = None
    if result_file.exists():
        try:
            result = json.loads(result_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            result = {"success": False, "error": str(exc)}
    if result and result.get("output_path"):
        output_path = Path(result["output_path"])
    output_exists = output_path.exists()
    if not output_exists and str(output_path).endswith(".json.gz"):
        output_exists = Path(str(output_path)[:-3]).exists()
    completed = bool(result and result.get("success") and not running)
    failed = bool(result and not result.get("success") and not running)
    status.update(
        {
            "stage": (
                "completed"
                if completed
                else "failed" if failed else "running" if running else "stopped"
            ),
            "running": running,
            "completed": completed,
            "failed": failed,
            "output_exists": output_exists,
            "merge_result": result,
            "updated_at": time.time(),
        }
    )
    write_status(status_file, status)
    return json.dumps({"success": True, "workflow_status": status})


def start_tracelens_cli_job(
    *,
    workflow_prefix: str,
    cmd: list[str],
    output_dir: Path,
    status_extra: dict | None = None,
) -> str:
    workflow_id = f"{workflow_prefix}-{uuid.uuid4().hex[:12]}"
    output_dir.mkdir(parents=True, exist_ok=True)
    status_file = workflow_root() / f"{workflow_id}.status.json"
    log_file = workflow_root() / f"{workflow_id}.log"
    status = {
        "success": True,
        "workflow_id": workflow_id,
        "stage": "running",
        "cmd": cmd,
        "output_dir": str(output_dir),
        "log_file": str(log_file),
        "updated_at": time.time(),
    }
    if status_extra:
        status.update(status_extra)
    write_status(status_file, status)
    with log_file.open("a", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            cmd,
            cwd=str(output_dir),
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "HERMES_ENABLE_PROJECT_PLUGINS": "true"},
        )
    status.update({"pid": proc.pid, "updated_at": time.time()})
    write_status(status_file, status)
    return json.dumps(
        {
            "success": True,
            "workflow_id": workflow_id,
            "pid": proc.pid,
            "status_file": str(status_file),
            "output_dir": str(output_dir),
            "log_file": str(log_file),
            **(status_extra or {}),
        }
    )


def collect_output_files(output_dir: Path) -> list[str]:
    if not output_dir.exists():
        return []
    suffixes = {".csv", ".xlsx", ".json", ".json.gz", ".md", ".png", ".svg", ".pdf"}
    return sorted(
        str(path)
        for path in output_dir.rglob("*")
        if path.is_file()
        and (path.suffix in suffixes or str(path).endswith(".json.gz"))
    )


def poll_tracelens_cli_job(params, **kwargs):
    del kwargs
    try:
        status_file = Path(params["status_file"])
    except KeyError:
        return json.dumps(
            {"success": False, "error": "Missing required parameter: status_file"}
        )
    try:
        status = read_status(status_file)
    except OSError as exc:
        return json.dumps({"success": False, "error": str(exc)})
    pid = status.get("pid")
    running = bool(pid and process_running(int(pid)))
    output_dir = Path(status.get("output_dir", ""))
    completed = not running
    status.update(
        {
            "stage": "completed" if completed else "running",
            "running": running,
            "completed": completed,
            "output_files": (
                collect_output_files(output_dir)
                if completed
                else status.get("output_files", [])
            ),
            "updated_at": time.time(),
        }
    )
    write_status(status_file, status)
    return json.dumps({"success": True, "workflow_status": status})


def require_confirmed(params: dict, action: str) -> str | None:
    if params.get("confirmed") is not True:
        return f"Refusing to run {action} before explicit user confirmation."
    if not params.get("confirmation_summary"):
        return f"Missing confirmation_summary for confirmed {action}."
    return None


def run_tracelens_perf_report(params, **kwargs):
    del kwargs
    error = require_confirmed(params, "TraceLens performance report")
    if error:
        return json.dumps({"success": False, "error": error})
    if not tracelens_available():
        return json.dumps(
            {
                "success": False,
                "error": "TraceLens is not installed in the Hermes Python environment. Run: VAOFORCE_INSTALL_TRACELENS=1 bash install.sh",
            }
        )
    try:
        profile_json_path = params["profile_json_path"]
    except KeyError:
        return json.dumps(
            {"success": False, "error": "Missing required parameter: profile_json_path"}
        )
    if not Path(profile_json_path).exists():
        return json.dumps(
            {
                "success": False,
                "error": f"profile_json_path does not exist: {profile_json_path}",
            }
        )

    analysis_mode = params.get("analysis_mode") or "inference"
    output_dir = Path(
        params.get("output_dir")
        or (vaoforce_home() / "tracelens_reports" / f"perf-{uuid.uuid4().hex[:8]}")
    )
    output_csvs_dir = Path(
        params.get("output_csvs_dir") or (output_dir / "perf_report_csvs")
    )
    output_xlsx_path = (
        Path(params["output_xlsx_path"])
        if params.get("output_xlsx_path")
        else output_dir / "perf_report.xlsx"
    )
    cmd = [
        (
            "TraceLens_generate_perf_report_pytorch_inference"
            if analysis_mode == "inference"
            else "TraceLens_generate_perf_report_pytorch"
        ),
        "--profile_json_path",
        str(profile_json_path),
        "--output_csvs_dir",
        str(output_csvs_dir),
        "--output_xlsx_path",
        str(output_xlsx_path),
    ]
    if params.get("gpu_arch_json_path"):
        cmd.extend(["--gpu_arch_json_path", str(params["gpu_arch_json_path"])])
    if params.get("capture_folder"):
        cmd.extend(["--capture_folder", str(params["capture_folder"])])
    if params.get("enable_pseudo_ops", True):
        cmd.append("--enable_pseudo_ops")
    if params.get("group_by_parent_module", True) and analysis_mode == "inference":
        cmd.append("--group_by_parent_module")
    if params.get("include_call_stack", True):
        cmd.append("--include_call_stack")
    if params.get("group_by_num_kernels", True) and analysis_mode == "inference":
        cmd.append("--group_by_num_kernels")
    if params.get("short_kernel_study"):
        cmd.append("--short_kernel_study")
    return start_tracelens_cli_job(
        workflow_prefix="tracelens-perf",
        cmd=cmd,
        output_dir=output_dir,
        status_extra={
            "profile_json_path": str(profile_json_path),
            "output_csvs_dir": str(output_csvs_dir),
            "output_xlsx_path": str(output_xlsx_path),
            "analysis_mode": analysis_mode,
            "features": ["Trace2Tree", "TreePerf", "NN Module View", "Roofline"],
        },
    )


def run_tracelens_multi_rank_collective_report(params, **kwargs):
    del kwargs
    error = require_confirmed(params, "TraceLens multi-rank collective report")
    if error:
        return json.dumps({"success": False, "error": error})
    if not tracelens_available():
        return json.dumps(
            {
                "success": False,
                "error": "TraceLens is not installed in the Hermes Python environment. Run: VAOFORCE_INSTALL_TRACELENS=1 bash install.sh",
            }
        )
    world_size = params.get("world_size")
    if not world_size:
        return json.dumps(
            {"success": False, "error": "Missing required parameter: world_size"}
        )
    inputs = [
        bool(params.get("trace_dir")),
        bool(params.get("trace_pattern")),
        bool(params.get("trace_glob")),
    ]
    if sum(inputs) != 1:
        return json.dumps(
            {
                "success": False,
                "error": "Provide exactly one of trace_dir, trace_pattern, or trace_glob.",
            }
        )
    output_dir = Path(
        params.get("output_dir")
        or (
            vaoforce_home() / "tracelens_reports" / f"collective-{uuid.uuid4().hex[:8]}"
        )
    )
    output_csvs_dir = Path(
        params.get("output_csvs_dir") or (output_dir / "collective_csvs")
    )
    output_xlsx_path = (
        Path(params["output_xlsx_path"])
        if params.get("output_xlsx_path")
        else output_dir / "collective_report.xlsx"
    )
    cmd = ["TraceLens_generate_multi_rank_collective_report_pytorch"]
    if params.get("trace_dir"):
        cmd.extend(["--trace_dir", str(params["trace_dir"])])
    if params.get("trace_pattern"):
        cmd.extend(["--trace_pattern", str(params["trace_pattern"])])
    if params.get("trace_glob"):
        cmd.extend(["--trace_glob", str(params["trace_glob"])])
    cmd.extend(
        [
            "--world_size",
            str(world_size),
            "--output_csvs_dir",
            str(output_csvs_dir),
            "--output_xlsx_path",
            str(output_xlsx_path),
        ]
    )
    if params.get("rank_regex"):
        cmd.extend(["--rank_regex", str(params["rank_regex"])])
    if params.get("use_multiprocessing"):
        cmd.append("--use_multiprocessing")
    if params.get("max_workers"):
        cmd.extend(["--max_workers", str(params["max_workers"])])
    if params.get("gpus_per_node"):
        cmd.extend(["--gpus_per_node", str(params["gpus_per_node"])])
    if params.get("all2allv_heatmap"):
        cmd.append("--all2allv_heatmap")
    return start_tracelens_cli_job(
        workflow_prefix="tracelens-collective",
        cmd=cmd,
        output_dir=output_dir,
        status_extra={
            "output_csvs_dir": str(output_csvs_dir),
            "output_xlsx_path": str(output_xlsx_path),
            "world_size": int(world_size),
            "features": ["NCCL Analyser"],
        },
    )


def run_tracelens_compare_reports(params, **kwargs):
    del kwargs
    error = require_confirmed(params, "TraceLens report comparison")
    if error:
        return json.dumps({"success": False, "error": error})
    if not tracelens_available():
        return json.dumps(
            {
                "success": False,
                "error": "TraceLens is not installed in the Hermes Python environment. Run: VAOFORCE_INSTALL_TRACELENS=1 bash install.sh",
            }
        )
    reports = params.get("reports")
    if not isinstance(reports, list) or len(reports) < 2:
        return json.dumps(
            {
                "success": False,
                "error": "reports must contain at least two report files or CSV directories.",
            }
        )
    missing = [report for report in reports if not Path(str(report)).exists()]
    if missing:
        return json.dumps(
            {"success": False, "error": f"Report path(s) do not exist: {missing}"}
        )
    output_dir = Path(
        params.get("output_dir")
        or (vaoforce_home() / "tracelens_reports" / f"compare-{uuid.uuid4().hex[:8]}")
    )
    output_csvs_dir = Path(
        params.get("output_csvs_dir") or (output_dir / "comparison_csvs")
    )
    output_xlsx_path = (
        Path(params["output_xlsx_path"])
        if params.get("output_xlsx_path")
        else output_dir / "comparison.xlsx"
    )
    cmd = [
        "TraceLens_compare_perf_reports_pytorch",
        *[str(report) for report in reports],
        "--output",
        str(output_xlsx_path),
        "--output_csvs_dir",
        str(output_csvs_dir),
    ]
    if params.get("names"):
        cmd.extend(["--names", *[str(name) for name in params["names"]]])
    if params.get("sheets"):
        cmd.extend(["--sheets", *[str(sheet) for sheet in params["sheets"]]])
    return start_tracelens_cli_job(
        workflow_prefix="tracelens-compare",
        cmd=cmd,
        output_dir=output_dir,
        status_extra={
            "reports": reports,
            "output_csvs_dir": str(output_csvs_dir),
            "output_xlsx_path": str(output_xlsx_path),
            "features": ["Trace Diff"],
        },
    )


def run_tracelens_hardware_benchmark(params, **kwargs):
    del kwargs
    if params.get("confirmed") is not True:
        return json.dumps(
            {
                "success": False,
                "error": "Refusing to run hardware benchmark before explicit user confirmation.",
            }
        )
    container_name = params.get("container_name")
    requested_backend = params.get("benchmark_backend") or "auto"
    backend = requested_backend
    if (
        not container_name
        and requested_backend in {"auto", "tracelens"}
        and not tracelens_available()
    ):
        if requested_backend == "auto":
            backend = "standalone"
        else:
            return json.dumps(
                {
                    "success": False,
                    "error": (
                        "TraceLens is not installed in the Hermes Python environment for host-mode benchmark. "
                        "Use benchmark_backend=standalone or run: VAOFORCE_INSTALL_TRACELENS=1 bash install.sh"
                    ),
                }
            )
    if not container_name and backend == "standalone":
        # Standalone host mode still needs torch with ROCm in the Hermes Python env.
        try:
            import torch  # noqa: F401
        except Exception as exc:
            return json.dumps(
                {
                    "success": False,
                    "error": f"Standalone host benchmark requires torch in Hermes Python: {exc}",
                }
            )
    if not container_name and backend == "tracelens" and not tracelens_available():
        return json.dumps(
            {
                "success": False,
                "error": (
                    "TraceLens is not installed in the Hermes Python environment for host-mode benchmark. "
                    "Prefer container mode by passing container_name, or run: VAOFORCE_INSTALL_TRACELENS=1 bash install.sh"
                ),
            }
        )
    if (
        container_name
        and requested_backend == "auto"
        and params.get("skip_dependency_check")
    ):
        # skip_dependency_check should skip hard dependency blocking, not disable
        # backend auto-detection. If TraceLens is absent but torch is present,
        # prefer the standalone backend instead of launching a command that is
        # guaranteed to fail with ModuleNotFoundError.
        try:
            deps = check_container_tracelens_deps(
                container_name,
                params.get("python_executable") or "python3",
            )
            if deps.get("ok"):
                backend = "tracelens"
            elif deps.get("checks", {}).get("torch", {}).get("ok"):
                backend = "standalone"
            else:
                return json.dumps(
                    {
                        "success": False,
                        "error": "Container is missing torch required by standalone hardware benchmark.",
                        "dependencies": deps,
                    }
                )
        except Exception:
            # Preserve the old skip behavior if the probe itself cannot run.
            backend = "tracelens"
    elif container_name and not params.get("skip_dependency_check"):
        try:
            deps = check_container_tracelens_deps(
                container_name,
                params.get("python_executable") or "python3",
            )
        except Exception as exc:
            return json.dumps({"success": False, "error": str(exc)})
        if requested_backend == "auto" and not deps["ok"]:
            torch_ok = deps.get("checks", {}).get("torch", {}).get("ok")
            triton_ok = deps.get("checks", {}).get("triton", {}).get("ok")
            if torch_ok:
                backend = "standalone"
            else:
                return json.dumps(
                    {
                        "success": False,
                        "error": "Container is missing torch required by standalone hardware benchmark.",
                        "dependencies": deps,
                        "next_action": build_container_tracelens_install_next_action(
                            params, deps
                        ),
                    }
                )
        elif requested_backend == "standalone":
            torch_ok = deps.get("checks", {}).get("torch", {}).get("ok")
            if not torch_ok:
                return json.dumps(
                    {
                        "success": False,
                        "error": "Container is missing torch required by standalone hardware benchmark.",
                        "dependencies": deps,
                    }
                )
        elif not deps["ok"]:
            return json.dumps(
                {
                    "success": False,
                    "error": "Container is missing TraceLens hardware benchmark dependencies.",
                    "dependencies": deps,
                    "next_action": build_container_tracelens_install_next_action(
                        params, deps
                    ),
                }
            )

    workflow_id = f"tracelens-hw-{uuid.uuid4().hex[:12]}"
    container_workdir = params.get("container_workdir") or "/app/VAOForce/workdir"
    output_path = Path(
        params.get("output_path")
        or (
            f"{container_workdir}/tracelens_arch/{params.get('platform') or 'gpu'}-{workflow_id}.json"
            if container_name
            else vaoforce_home()
            / "tracelens_arch"
            / f"{params.get('platform') or 'gpu'}-{workflow_id}.json"
        )
    )
    if not container_name:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    status_file = workflow_root() / f"{workflow_id}.status.json"
    log_file = (
        str(Path(container_workdir) / "tracelens_logs" / f"{workflow_id}.log")
        if container_name
        else str(workflow_root() / f"{workflow_id}.log")
    )
    python_executable = params.get("python_executable") or "python3"
    if backend == "standalone":
        cmd = [
            python_executable if container_name else sys.executable,
            "-c",
            STANDALONE_HARDWARE_BENCHMARK,
            "--device",
            str(params.get("device", 0)),
            "--output",
            str(output_path),
            "--platform",
            str(params.get("platform") or "gpu"),
        ]
    else:
        cmd = [
            python_executable if container_name else sys.executable,
            "-m",
            "TraceLens.PerfModel.benchmarking.microbench",
            "--device",
            str(params.get("device", 0)),
            "--output",
            str(output_path),
        ]
    if params.get("warmup") is not None:
        cmd.extend(["--warmup", str(params["warmup"])])
    if params.get("rep") is not None:
        cmd.extend(["--rep", str(params["rep"])])
    if params.get("skip_vector"):
        cmd.append("--skip-vector")
    if params.get("skip_bandwidth"):
        cmd.append("--skip-bandwidth")
    if params.get("allow_busy"):
        cmd.append("--allow-busy")
    if params.get("shape_sweep"):
        cmd.append("--shape-sweep")

    status = {
        "success": True,
        "workflow_id": workflow_id,
        "stage": "running",
        "cmd": cmd,
        "container_name": container_name,
        "output_path": str(output_path),
        "log_file": str(log_file),
        "benchmark_backend": backend,
        "requested_benchmark_backend": requested_backend,
        "updated_at": time.time(),
    }
    write_status(status_file, status)
    if container_name:
        command = " ".join(shlex.quote(str(part)) for part in cmd)
        pid = container_exec_async(container_name, command, str(log_file))
        status.update(
            {
                "benchmark_pid": pid,
                "execution_location": "container",
                "updated_at": time.time(),
            }
        )
    else:
        with Path(log_file).open("a", encoding="utf-8") as handle:
            proc = subprocess.Popen(
                cmd,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={**os.environ, "HERMES_ENABLE_PROJECT_PLUGINS": "true"},
            )
        status.update(
            {
                "benchmark_pid": proc.pid,
                "execution_location": "host",
                "updated_at": time.time(),
            }
        )
    write_status(status_file, status)
    return json.dumps(
        {
            "success": True,
            "workflow_id": workflow_id,
            "benchmark_pid": status["benchmark_pid"],
            "status_file": str(status_file),
            "container_name": container_name,
            "output_path": str(output_path),
            "log_file": str(log_file),
        }
    )


def poll_tracelens_hardware_benchmark(params, **kwargs):
    del kwargs
    try:
        status_file = Path(params["status_file"])
    except KeyError:
        return json.dumps(
            {"success": False, "error": "Missing required parameter: status_file"}
        )
    try:
        status = read_status(status_file)
    except OSError as exc:
        return json.dumps({"success": False, "error": str(exc)})
    pid = status.get("benchmark_pid")
    container_name = status.get("container_name")
    if container_name:
        try:
            pid_status = container_pid_status(
                container_name=container_name,
                pid=pid,
                log_file=status.get("log_file"),
                tail_lines=int(params.get("tail_lines") or 40),
            )
            running = bool(pid_status["running"])
            status["benchmark_status"] = pid_status
        except RuntimeError as exc:
            return json.dumps({"success": False, "error": str(exc)})
        output_exists, arch_json, arch_error = read_container_json(
            container_name, status.get("output_path", "")
        )
    else:
        running = bool(pid and process_running(int(pid)))
        output_path = Path(status.get("output_path", ""))
        output_exists = output_path.exists()
        arch_json = None
        arch_error = None
        if output_exists:
            try:
                arch_json = json.loads(output_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                arch_error = str(exc)
    completed = output_exists and not running
    stage = "completed" if completed else "running" if running else "stopped"
    status.update(
        {
            "stage": stage,
            "running": running,
            "completed": completed,
            "output_exists": output_exists,
            "updated_at": time.time(),
        }
    )
    if arch_json is not None:
        status["arch_json"] = arch_json
    if arch_error:
        status["arch_json_error"] = arch_error
    write_status(status_file, status)
    return json.dumps({"success": True, "workflow_status": status})


def run_tracelens_analysis(params, **kwargs):
    del kwargs
    error = validate_request(params)
    if error:
        return json.dumps({"success": False, "error": error})
    baseline_blocker = hardware_baseline_gate(params)
    if baseline_blocker:
        return json.dumps(baseline_blocker, ensure_ascii=False)
    capture_blocker = graph_capture_gate(params)
    if capture_blocker:
        return json.dumps(capture_blocker, ensure_ascii=False)

    workflow_id = f"tracelens-{uuid.uuid4().hex[:12]}"
    output_dir = Path(
        params.get("output_dir")
        or (vaoforce_home() / "tracelens_reports" / workflow_id)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    status_file = workflow_root() / f"{workflow_id}.status.json"
    max_turns = str(int(params.get("max_turns") or 80))
    trace_paths = normalize_trace_paths(params)

    def build_cmd(prompt: str) -> list[str]:
        cmd = ["hermes"]
        if params.get("hermes_profile"):
            cmd.extend(["-p", str(params["hermes_profile"])])
        cmd.extend(
            [
                "chat",
                "-q",
                prompt,
                "-Q",
                "--accept-hooks",
                "--max-turns",
                max_turns,
                "--source",
                "vaoforce-tracelens",
            ]
        )
        return cmd

    if len(trace_paths) > 1:
        children = []
        for index, trace_path in enumerate(trace_paths):
            child_output_dir = output_dir / f"rank_{index}"
            child_output_dir.mkdir(parents=True, exist_ok=True)
            child_params = {
                **params,
                "trace_path": trace_path,
                "trace_rank": index,
                "trace_count": len(trace_paths),
            }
            child_analysis_md = child_output_dir / "analysis.md"
            child_log_file = workflow_root() / f"{workflow_id}.rank_{index}.log"
            child_prompt = build_prompt(child_params, child_output_dir)
            child_cmd = build_cmd(child_prompt)
            children.append(
                {
                    "rank": index,
                    "trace_path": trace_path,
                    "cmd": child_cmd,
                    "output_dir": str(child_output_dir),
                    "analysis_md": str(child_analysis_md),
                    "log_file": str(child_log_file),
                    "stage": "pending",
                }
            )

        status = {
            "success": True,
            "workflow_id": workflow_id,
            "stage": "running",
            "multi_trace": True,
            "trace_count": len(trace_paths),
            "trace_paths": trace_paths,
            "output_dir": str(output_dir),
            "children": children,
            "updated_at": time.time(),
        }
        write_status(status_file, status)
        for child in children:
            with Path(child["log_file"]).open("a", encoding="utf-8") as handle:
                proc = subprocess.Popen(
                    child["cmd"],
                    cwd=child["output_dir"],
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env={**os.environ, "HERMES_ENABLE_PROJECT_PLUGINS": "true"},
                )
            child.update({"analysis_pid": proc.pid, "stage": "running"})
        status["updated_at"] = time.time()
        write_status(status_file, status)
        return json.dumps(
            {
                "success": True,
                "workflow_id": workflow_id,
                "multi_trace": True,
                "trace_count": len(trace_paths),
                "status_file": str(status_file),
                "output_dir": str(output_dir),
                "analysis_mds": [child["analysis_md"] for child in children],
                "children": children,
            }
        )

    log_file = workflow_root() / f"{workflow_id}.log"
    analysis_md = output_dir / "analysis.md"
    prompt = build_prompt({**params, "trace_path": trace_paths[0]}, output_dir)
    cmd = build_cmd(prompt)

    status = {
        "success": True,
        "workflow_id": workflow_id,
        "stage": "running",
        "cmd": cmd,
        "trace_path": trace_paths[0],
        "output_dir": str(output_dir),
        "analysis_md": str(analysis_md),
        "log_file": str(log_file),
        "updated_at": time.time(),
    }
    write_status(status_file, status)
    with log_file.open("a", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            cmd,
            cwd=str(output_dir),
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "HERMES_ENABLE_PROJECT_PLUGINS": "true"},
        )
    status.update({"analysis_pid": proc.pid, "updated_at": time.time()})
    write_status(status_file, status)

    return json.dumps(
        {
            "success": True,
            "workflow_id": workflow_id,
            "analysis_pid": proc.pid,
            "status_file": str(status_file),
            "output_dir": str(output_dir),
            "analysis_md": str(analysis_md),
            "log_file": str(log_file),
        }
    )


def poll_tracelens_analysis(params, **kwargs):
    del kwargs
    try:
        status_file = Path(params["status_file"])
    except KeyError:
        return json.dumps(
            {"success": False, "error": "Missing required parameter: status_file"}
        )
    try:
        status = read_status(status_file)
    except OSError as exc:
        return json.dumps({"success": False, "error": str(exc)})

    if status.get("multi_trace"):
        running_count = 0
        completed_count = 0
        for child in status.get("children", []):
            pid = child.get("analysis_pid")
            running = bool(pid and process_running(int(pid)))
            analysis_md = Path(child.get("analysis_md", ""))
            completed = analysis_md.exists() and not running
            child.update(
                {
                    "stage": (
                        "completed"
                        if completed
                        else "running" if running else "stopped"
                    ),
                    "running": running,
                    "completed": completed,
                    "analysis_md_exists": analysis_md.exists(),
                    "updated_at": time.time(),
                }
            )
            running_count += int(running)
            completed_count += int(completed)
        total = len(status.get("children", []))
        status.update(
            {
                "stage": (
                    "completed"
                    if completed_count == total
                    else "running" if running_count else "stopped"
                ),
                "running": running_count > 0,
                "completed": completed_count == total,
                "completed_count": completed_count,
                "running_count": running_count,
                "updated_at": time.time(),
            }
        )
        write_status(status_file, status)
        return json.dumps({"success": True, "workflow_status": status})

    pid = status.get("analysis_pid")
    running = bool(pid and process_running(int(pid)))
    analysis_md = Path(status.get("analysis_md", ""))
    completed = analysis_md.exists() and not running
    stage = "completed" if completed else "running" if running else "stopped"
    status.update(
        {
            "stage": stage,
            "running": running,
            "completed": completed,
            "analysis_md_exists": analysis_md.exists(),
            "updated_at": time.time(),
        }
    )
    write_status(status_file, status)
    return json.dumps({"success": True, "workflow_status": status})


def read_tracelens_analysis_md(params, **kwargs):
    del kwargs
    if params.get("analysis_mds"):
        reports = []
        for analysis_md_value in params["analysis_mds"]:
            analysis_md = Path(analysis_md_value)
            try:
                content = analysis_md.read_text(encoding="utf-8")
            except OSError as exc:
                reports.append(
                    {
                        "analysis_md": str(analysis_md),
                        "success": False,
                        "error": str(exc),
                    }
                )
                continue
            reports.append(
                {
                    "analysis_md": str(analysis_md),
                    "success": True,
                    "content": sanitize_tracelens_markdown(content),
                    "raw_content": content,
                }
            )
        return json.dumps({"success": True, "reports": reports})

    if not params.get("analysis_md"):
        return json.dumps(
            {
                "success": False,
                "error": "Missing required parameter: analysis_md or analysis_mds",
            }
        )
    analysis_md = Path(params["analysis_md"])
    try:
        content = analysis_md.read_text(encoding="utf-8")
    except OSError as exc:
        return json.dumps({"success": False, "error": str(exc)})
    return json.dumps(
        {
            "success": True,
            "analysis_md": str(analysis_md),
            "content": sanitize_tracelens_markdown(content),
            "raw_content": content,
        }
    )
