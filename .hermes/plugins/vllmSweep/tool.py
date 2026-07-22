from __future__ import annotations

import ast
from dataclasses import dataclass
import copy
import hashlib
import itertools
import json
import math
import multiprocessing
import os
import re
import shlex
import time
import uuid
from pathlib import Path
from typing import Any

from vaoforce_common import CONTAINER_WORKDIR, vaoforce_workspace
from vaoforce_common.docker_runtime import (
    container_exec_async,
    container_pid_status,
    container_terminate_pid,
    get_docker_client,
    get_docker_module,
)

DEFAULT_CONTAINER_LOG_ROOT = f"{CONTAINER_WORKDIR}/vllm_sweeps"
DEFAULT_READY_TIMEOUT = 1800
CLI_FLAG_RE = re.compile(r"^-{1,2}[A-Za-z0-9][A-Za-z0-9_-]*$")
ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
COMMAND_RE = re.compile(r"^(?:[A-Za-z0-9_.-]+|/[A-Za-z0-9_./+-]+)$")


EXAMPLE_GRID_CONFIG = {
    "mode": "grid",
    "fixed": {
        "container_name": "vllm-rocm",
        "model": "/models/Qwen3-0.6B",
        "serve_port": 8080,
        "serve_cfg": {
            "--host": "0.0.0.0",
            "--trust-remote-code": None,
            "--max-model-len": 32768,
            "-tp": 2,
        },
        "bench_cfg": {
            "--backend": "vllm",
            "--host": "127.0.0.1",
            "--dataset-name": "random",
            "--ignore-eos": None,
            "--num-prompts": 128,
        },
    },
    "sweep": [
        {"path": "serve_cfg.--gpu-memory-utilization", "values": [0.85, 0.9, 0.95]},
        {"path": "bench_cfg.--max-concurrency", "values": [16, 32, 64]},
    ],
    "workloads": [
        {
            "name": "balanced",
            "overrides": {
                "bench_cfg": {"--random-input-len": 2048, "--random-output-len": 128}
            },
        },
        {
            "name": "decode_heavy",
            "overrides": {
                "bench_cfg": {"--random-input-len": 512, "--random-output-len": 512}
            },
        },
    ],
    "objective": {
        "metric": "output_token_throughput",
        "direction": "maximize",
        "constraints": {"failed_requests": 0},
    },
}


EXAMPLE_CASCADE_CONFIG = {
    "mode": "cascade",
    "fixed": {
        "container_name": "vllm-rocm",
        "model": "/models/Qwen3-0.6B",
        "serve_port": 8080,
        "serve_cfg": {
            "--host": "0.0.0.0",
            "--trust-remote-code": None,
            "-tp": 2,
            "--gpu-memory-utilization": 0.9,
        },
        "bench_cfg": {
            "--backend": "vllm",
            "--host": "127.0.0.1",
            "--dataset-name": "random-ids",
            "--random-range-ratio": 1,
            "--ignore-eos": None,
        },
    },
    "workloads": [
        {
            "name": "2048_128",
            "overrides": {
                "bench_cfg": {"--random-input-len": 2048, "--random-output-len": 128}
            },
        },
        {
            "name": "1024_1024",
            "overrides": {
                "bench_cfg": {"--random-input-len": 1024, "--random-output-len": 1024}
            },
        },
    ],
    "stages": [
        {
            "name": "concurrency_ramp",
            "type": "ramp",
            "path": "bench_cfg.--max-concurrency",
            "values": [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256],
            "required_values": [1, 2, 4, 8, 16, 32, 64],
            "derived": [
                {"path": "bench_cfg.--num-prompts", "expr": "max(value * 2, 16)"}
            ],
            "stop_when": {
                "metric": "request_throughput",
                "min_relative_improvement": 0.03,
                "patience": 2,
            },
            "select": {"method": "peak_plus_knee", "keep": 2},
        },
        {
            "name": "capacity_refine",
            "type": "grid",
            "sweep": [
                {
                    "path": "serve_cfg.--max-num-batched-tokens",
                    "values": [8192, 16384, 32768],
                }
            ],
            "select": {"method": "top_k", "keep": 3},
        },
    ],
    "objective": {
        "metric": "output_token_throughput",
        "direction": "maximize",
        "constraints": {"failed_requests": 0},
    },
}


@dataclass
class SweepWorkflowParams:
    sweep_id: str
    status_file: str
    host_result_dir: str
    container_result_dir: str
    spec: dict[str, Any]


def utc_ts() -> float:
    return time.time()


def json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def workflow_dir() -> str:
    path = os.path.join(str(vaoforce_workspace()), "logs", "vllmSweep_workflows")
    os.makedirs(path, exist_ok=True)
    return path


def write_status(path: str, payload: dict[str, Any]) -> None:
    payload["updated_at"] = utc_ts()
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def read_json_file(path: str, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, TypeError, json.JSONDecodeError):
        return default


def append_jsonl(path: str, payload: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def deep_merge(base: Any, override: Any) -> Any:
    if isinstance(base, dict) and isinstance(override, dict):
        merged = copy.deepcopy(base)
        for key, value in override.items():
            if value is DELETE:
                merged.pop(key, None)
            else:
                merged[key] = deep_merge(merged.get(key), value)
        return merged
    return copy.deepcopy(override)


class DeleteSentinel:
    pass


DELETE = DeleteSentinel()


def split_path(path: str) -> list[str]:
    if not isinstance(path, str) or not path:
        raise ValueError("path must be a non-empty dotted path")
    return path.split(".")


def set_path(payload: dict[str, Any], path: str, value: Any) -> None:
    parts = split_path(path)
    current = payload
    for part in parts[:-1]:
        next_value = current.get(part)
        if not isinstance(next_value, dict):
            next_value = {}
            current[part] = next_value
        current = next_value
    if value is DELETE:
        current.pop(parts[-1], None)
    else:
        current[parts[-1]] = copy.deepcopy(value)


def get_path(payload: dict[str, Any], path: str, default: Any = None) -> Any:
    current: Any = payload
    for part in split_path(path):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def remove_path(payload: dict[str, Any], path: str) -> None:
    set_path(payload, path, DELETE)


def stable_hash(payload: Any, length: int = 12) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def normalize_number(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def safe_eval_derived_expr(expr: str, value: Any, config: dict[str, Any]) -> Any:
    allowed_functions = {
        "abs": abs,
        "ceil": math.ceil,
        "floor": math.floor,
        "float": float,
        "int": int,
        "max": max,
        "min": min,
        "round": round,
    }
    allowed_nodes = (
        ast.Expression,
        ast.Constant,
        ast.Name,
        ast.Load,
        ast.BinOp,
        ast.UnaryOp,
        ast.BoolOp,
        ast.Compare,
        ast.IfExp,
        ast.Call,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.USub,
        ast.UAdd,
        ast.And,
        ast.Or,
        ast.Eq,
        ast.NotEq,
        ast.Lt,
        ast.LtE,
        ast.Gt,
        ast.GtE,
    )
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ValueError(
                f"Unsupported derived expression syntax: {type(node).__name__}"
            )
        if isinstance(node, ast.Name) and node.id not in {
            "value",
            "config",
            *allowed_functions,
        }:
            raise ValueError(f"Unsupported derived expression name: {node.id}")
        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in allowed_functions
            ):
                raise ValueError(
                    "Derived expressions may only call allowed numeric helpers."
                )
            if node.keywords:
                raise ValueError(
                    "Derived expression function keywords are not supported."
                )
    return eval(  # noqa: S307 - AST is validated above and builtins are removed.
        compile(tree, "<vllmSweep-derived>", "eval"),
        {"__builtins__": {}},
        {"value": value, "config": config, **allowed_functions},
    )


def eval_derived_expr(expr: str, value: Any, config: dict[str, Any]) -> Any:
    return normalize_number(safe_eval_derived_expr(expr, value, config))


def validate_cfg(name: str, cfg: Any) -> str | None:
    if cfg is None:
        return None
    if not isinstance(cfg, dict):
        return f"{name} must be an object mapping CLI flags to values."
    invalid_keys = [
        key for key in cfg if not isinstance(key, str) or not CLI_FLAG_RE.match(key)
    ]
    if invalid_keys:
        return (
            f"{name} keys must be simple CLI flags matching {CLI_FLAG_RE.pattern}. "
            f"Invalid keys: {invalid_keys}"
        )
    return None


def validate_env_cfg(env: Any) -> str | None:
    if env is None:
        return None
    if not isinstance(env, dict):
        return "env must be an object mapping environment variable names to values."
    invalid = [
        key for key in env if not isinstance(key, str) or not ENV_NAME_RE.match(key)
    ]
    if invalid:
        return f"env contains invalid variable names matching {ENV_NAME_RE.pattern}: {invalid}"
    return None


def validate_case_config(config: dict[str, Any]) -> list[str]:
    errors = []
    for cfg_name in ("serve_cfg", "bench_cfg"):
        error = validate_cfg(cfg_name, config.get(cfg_name) or {})
        if error:
            errors.append(error)
    env_error = validate_env_cfg(config.get("env") or {})
    if env_error:
        errors.append(env_error)
    if not config.get("container_name"):
        errors.append("fixed.container_name is required.")
    if not resolve_model(config):
        errors.append(
            "fixed.model is required, or fixed.model_name and fixed.model_path."
        )
    vllm_command = str(config.get("vllm_command") or "vllm")
    if not COMMAND_RE.match(vllm_command):
        errors.append("vllm_command must be a simple executable name or absolute path.")
    return errors


def detect_flag_conflicts(config: dict[str, Any]) -> list[str]:
    warnings = []
    serve_cfg = config.get("serve_cfg") or {}
    bench_cfg = config.get("bench_cfg") or {}
    for cfg_name, cfg in (("serve_cfg", serve_cfg), ("bench_cfg", bench_cfg)):
        for flag in list(cfg):
            if flag.startswith("--no-"):
                positive = "--" + flag[len("--no-") :]
                if positive in cfg:
                    warnings.append(
                        f"{cfg_name} contains both {positive} and {flag}; "
                        "prefer paired_toggle or unset_paths."
                    )
    return warnings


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


def resolve_model(config: dict[str, Any]) -> str:
    if config.get("model"):
        return str(config["model"])
    model_name = config.get("model_name")
    model_path = config.get("model_path")
    if model_name and model_path:
        return os.path.join(str(model_path), str(model_name))
    return ""


def default_workload_cases(spec: dict[str, Any]) -> list[dict[str, Any]]:
    fixed = copy.deepcopy(spec.get("fixed") or {})
    workloads = spec.get("workloads") or [{"name": "default", "overrides": {}}]
    cases = []
    for index, workload in enumerate(workloads):
        config = deep_merge(fixed, workload.get("overrides") or {})
        workload_name = workload.get("name") or f"workload_{index}"
        case = {
            "case_id": stable_hash({"base": config, "workload": workload_name}),
            "parent_case_id": None,
            "stage_name": "base",
            "stage_type": "base",
            "workload_name": workload_name,
            "config": config,
            "diff": {"workload": workload.get("overrides") or {}},
            "sweep_values": {},
        }
        cases.append(case)
    return cases


def apply_sweep_entry(
    base_config: dict[str, Any],
    entry: dict[str, Any],
    value: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    config = copy.deepcopy(base_config)
    for unset_path in entry.get("unset_paths") or []:
        remove_path(config, unset_path)
    path = entry["path"]
    set_path(config, path, value)
    for derived in entry.get("derived") or []:
        derived_value = eval_derived_expr(derived["expr"], value, config)
        set_path(config, derived["path"], derived_value)
    return config, {path: value}


def generate_grid_cases(
    parent: dict[str, Any],
    sweep: list[dict[str, Any]],
    *,
    stage_name: str = "grid",
    stage_type: str = "grid",
) -> list[dict[str, Any]]:
    if not sweep:
        return [
            {
                **copy.deepcopy(parent),
                "parent_case_id": parent.get("case_id"),
                "stage_name": stage_name,
                "stage_type": stage_type,
            }
        ]
    value_lists = []
    for entry in sweep:
        values = entry.get("values")
        if not isinstance(values, list) or not values:
            raise ValueError(
                f"sweep entry {entry.get('path')} must include non-empty values"
            )
        value_lists.append(values)
    cases = []
    for combo in itertools.product(*value_lists):
        config = copy.deepcopy(parent["config"])
        sweep_values = {}
        for entry, value in zip(sweep, combo, strict=False):
            config, diff = apply_sweep_entry(config, entry, value)
            sweep_values.update(diff)
        seed = {
            "parent": parent.get("case_id"),
            "stage": stage_name,
            "config": config,
            "sweep_values": sweep_values,
        }
        cases.append(
            {
                "case_id": stable_hash(seed),
                "parent_case_id": parent.get("case_id"),
                "stage_name": stage_name,
                "stage_type": stage_type,
                "workload_name": parent.get("workload_name"),
                "config": config,
                "diff": sweep_values,
                "sweep_values": sweep_values,
            }
        )
    return cases


def generate_ramp_cases(
    parent: dict[str, Any], stage: dict[str, Any]
) -> list[dict[str, Any]]:
    path = stage.get("path")
    values = stage.get("values") or []
    if not path or not isinstance(values, list) or not values:
        raise ValueError("ramp stage requires path and non-empty values")
    cases = []
    for value in values:
        config = copy.deepcopy(parent["config"])
        set_path(config, path, value)
        sweep_values = {path: value}
        for derived in stage.get("derived") or []:
            derived_value = eval_derived_expr(derived["expr"], value, config)
            set_path(config, derived["path"], derived_value)
            sweep_values[derived["path"]] = derived_value
        seed = {
            "parent": parent.get("case_id"),
            "stage": stage.get("name"),
            "config": config,
            "value": value,
        }
        cases.append(
            {
                "case_id": stable_hash(seed),
                "parent_case_id": parent.get("case_id"),
                "stage_name": stage.get("name") or "ramp",
                "stage_type": "ramp",
                "workload_name": parent.get("workload_name"),
                "config": config,
                "diff": sweep_values,
                "sweep_values": sweep_values,
                "ramp_value": value,
            }
        )
    return cases


def generate_paired_toggle_cases(
    parent: dict[str, Any], stage: dict[str, Any]
) -> list[dict[str, Any]]:
    cases = []
    for pair_index, pair in enumerate(stage.get("pairs") or []):
        enable_path = pair.get("enable_path")
        disable_path = pair.get("disable_path")
        if not enable_path or not disable_path:
            raise ValueError("paired_toggle pairs require enable_path and disable_path")
        for label, set_flag, unset_flag in (
            ("enabled", enable_path, disable_path),
            ("disabled", disable_path, enable_path),
        ):
            config = copy.deepcopy(parent["config"])
            remove_path(config, unset_flag)
            set_path(config, set_flag, None)
            seed = {
                "parent": parent.get("case_id"),
                "stage": stage.get("name"),
                "pair": pair_index,
                "label": label,
                "config": config,
            }
            cases.append(
                {
                    "case_id": stable_hash(seed),
                    "parent_case_id": parent.get("case_id"),
                    "stage_name": stage.get("name") or "paired_toggle",
                    "stage_type": "paired_toggle",
                    "workload_name": parent.get("workload_name"),
                    "config": config,
                    "diff": {set_flag: None, unset_flag: "<unset>"},
                    "sweep_values": {set_flag: None, unset_flag: "<unset>"},
                }
            )
    return cases


def generate_stage_cases(
    parent: dict[str, Any], stage: dict[str, Any]
) -> list[dict[str, Any]]:
    stage_type = stage.get("type") or "grid"
    if stage_type == "ramp":
        return generate_ramp_cases(parent, stage)
    if stage_type == "paired_toggle":
        return generate_paired_toggle_cases(parent, stage)
    if stage_type == "grid":
        return generate_grid_cases(
            parent,
            stage.get("sweep") or [],
            stage_name=stage.get("name") or "grid",
            stage_type="grid",
        )
    raise ValueError(f"Unsupported cascade stage type: {stage_type}")


def expand_grid_spec(spec: dict[str, Any]) -> list[dict[str, Any]]:
    parents = default_workload_cases(spec)
    cases: list[dict[str, Any]] = []
    for parent in parents:
        cases.extend(generate_grid_cases(parent, spec.get("sweep") or []))
    return cases


def expand_cascade_preview(spec: dict[str, Any]) -> list[dict[str, Any]]:
    frontier = default_workload_cases(spec)
    all_cases: list[dict[str, Any]] = []
    for stage in spec.get("stages") or []:
        stage_cases: list[dict[str, Any]] = []
        for parent in frontier:
            stage_cases.extend(generate_stage_cases(parent, stage))
        all_cases.extend(stage_cases)
        frontier = stage_cases
    return all_cases or frontier


def expand_spec(spec: dict[str, Any]) -> list[dict[str, Any]]:
    mode = spec.get("mode") or "grid"
    if mode == "cascade":
        return expand_cascade_preview(spec)
    return expand_grid_spec(spec)


def validate_spec(spec: dict[str, Any], cases: list[dict[str, Any]]) -> list[str]:
    errors = []
    if not isinstance(spec, dict):
        return ["spec must be an object."]
    if spec.get("mode") not in (None, "grid", "cascade"):
        errors.append("mode must be 'grid' or 'cascade'.")
    if spec.get("mode") == "cascade" and not spec.get("stages"):
        errors.append("cascade mode requires non-empty stages.")
    for case in cases:
        errors.extend(
            f"{case.get('case_id')}: {error}"
            for error in validate_case_config(case.get("config") or {})
        )
    return errors


def summarize_case_preview(case: dict[str, Any]) -> dict[str, Any]:
    config = case.get("config") or {}
    return {
        "case_id": case.get("case_id"),
        "parent_case_id": case.get("parent_case_id"),
        "stage": case.get("stage_name"),
        "stage_type": case.get("stage_type"),
        "workload": case.get("workload_name"),
        "diff": case.get("diff") or {},
        "model": resolve_model(config),
        "container_name": config.get("container_name"),
        "serve_port": config.get("serve_port") or 8080,
    }


def get_vllm_sweep_example_config(params, **kwargs):
    del params, kwargs
    return json_dumps(
        {
            "success": True,
            "config": {
                "grid": EXAMPLE_GRID_CONFIG,
                "cascade": EXAMPLE_CASCADE_CONFIG,
            },
            "instructions": (
                "Use fixed for defaults shared by every case. Use sweep/stages with dotted "
                "paths such as serve_cfg.--gpu-memory-utilization, bench_cfg.--max-concurrency, "
                "or env.VLLM_USE_TRITON_FLASH_ATTN. All vLLM execution happens inside "
                "fixed.container_name. Call plan_vllm_sweep and show the expanded plan before "
                "start_vllm_sweep."
            ),
        }
    )


def plan_vllm_sweep(params, **kwargs):
    del kwargs
    spec = params.get("spec") or {}
    max_preview = int(params.get("max_preview_cases") or 20)
    try:
        cases = expand_spec(spec)
    except Exception as exc:
        return json_dumps({"success": False, "error": str(exc)})
    errors = validate_spec(spec, cases)
    warnings = []
    for case in cases:
        warnings.extend(detect_flag_conflicts(case.get("config") or {}))
    return json_dumps(
        {
            "success": not errors,
            "mode": spec.get("mode") or "grid",
            "case_count": len(cases),
            "preview_cases": [
                summarize_case_preview(case) for case in cases[:max_preview]
            ],
            "preview_truncated": len(cases) > max_preview,
            "errors": errors,
            "warnings": sorted(set(warnings)),
            "instructions": (
                "Show case_count, preview_cases, warnings, and the complete fixed/sweep/stage "
                "parameters to the user. Call start_vllm_sweep only after explicit confirmation."
            ),
        }
    )


def validate_confirmation(params: dict[str, Any]) -> str | None:
    if params.get("confirmed") is not True:
        return json_dumps(
            {
                "success": False,
                "error": (
                    "Refusing to start/stop a vLLM sweep before explicit user confirmation. "
                    "Ask the user to confirm the complete parameter summary first."
                ),
            }
        )
    if not params.get("confirmation_summary"):
        return json_dumps(
            {
                "success": False,
                "error": "Missing confirmation_summary for the confirmed request.",
            }
        )
    return None


def container_exec_sync(
    container_name: str, command: str, timeout_s: int | None = None
) -> str:
    docker_client = get_docker_client()
    try:
        container = docker_client.containers.get(container_name)
    except get_docker_module().errors.NotFound as exc:
        raise RuntimeError(f"Container {container_name} not found") from exc
    try:
        result = container.exec_run(
            f"bash -lc {shlex.quote(command)}", demux=False, tty=False
        )
    except TypeError:
        del timeout_s
        result = container.exec_run(f"bash -lc {shlex.quote(command)}")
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
    status_file: str | None = None,
) -> bool:
    deadline = time.time() + max(1, int(timeout_s))
    command = f"curl -fsS http://127.0.0.1:{int(port)}/health >/dev/null"
    while time.time() < deadline:
        if status_file and stop_requested(status_file):
            return False
        try:
            container_exec_sync(container_name, command)
            return True
        except RuntimeError:
            time.sleep(1)
    return False


def ensure_case_cfg(config: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(config)
    serve_port = int(out.get("serve_port") or 8080)
    out["serve_port"] = serve_port
    serve_cfg = dict(out.get("serve_cfg") or {})
    bench_cfg = dict(out.get("bench_cfg") or {})
    serve_cfg.setdefault("--port", serve_port)
    bench_cfg.setdefault("--port", serve_port)
    bench_cfg.setdefault("--host", "127.0.0.1")
    bench_cfg.setdefault("--backend", "vllm")
    out["serve_cfg"] = serve_cfg
    out["bench_cfg"] = bench_cfg
    out.setdefault("ready_timeout", DEFAULT_READY_TIMEOUT)
    out.setdefault("vllm_command", "vllm")
    return out


def build_case_commands(config: dict[str, Any]) -> tuple[str, str]:
    config = ensure_case_cfg(config)
    model = resolve_model(config)
    env_prefix = build_env_prefix(config.get("env") or {})
    prefix = f"{env_prefix} " if env_prefix else ""
    vllm_cmd = config.get("vllm_command") or "vllm"
    serve_cmd = (
        f"{prefix}{vllm_cmd} serve {shlex.quote(model)} "
        f"{build_args(config.get('serve_cfg') or {})}"
    )
    bench_cmd = (
        f"{prefix}{vllm_cmd} bench serve --model {shlex.quote(model)} "
        f"{build_args(config.get('bench_cfg') or {})}"
    )
    return serve_cmd, bench_cmd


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


def objective_config(spec: dict[str, Any]) -> dict[str, Any]:
    objective = spec.get("objective")
    if isinstance(objective, dict):
        return objective
    if isinstance(objective, str):
        if objective == "minimize_tpot":
            return {"metric": "p99_tpot_ms", "direction": "minimize"}
        if objective == "pareto_throughput_latency":
            return {"method": "pareto"}
    return {
        "metric": "output_token_throughput",
        "direction": "maximize",
        "constraints": {"failed_requests": 0},
    }


def objective_score(result: dict[str, Any], spec: dict[str, Any]) -> float | None:
    if not result.get("success"):
        return None
    metrics = result.get("metrics") or {}
    objective = objective_config(spec)
    constraints = objective.get("constraints") or {}
    for key, expected in constraints.items():
        if metrics.get(key) != expected:
            return None
    metric = objective.get("metric") or "output_token_throughput"
    value = metrics.get(metric)
    if value is None:
        for fallback in (
            "output_token_throughput",
            "request_throughput",
            "total_token_throughput",
        ):
            value = metrics.get(fallback)
            if value is not None:
                break
    if not isinstance(value, (int, float)):
        return None
    if objective.get("direction") == "minimize":
        return -float(value)
    return float(value)


def select_results(
    results: list[dict[str, Any]], stage: dict[str, Any], spec: dict[str, Any]
) -> list[dict[str, Any]]:
    successful = [
        result for result in results if objective_score(result, spec) is not None
    ]
    if not successful:
        return results[-1:] if results else []
    select = stage.get("select") or {}
    keep = int(select.get("keep") or 1)
    method = select.get("method") or "top_k"
    ranked = sorted(
        successful,
        key=lambda result: objective_score(result, spec) or float("-inf"),
        reverse=True,
    )
    if method == "peak_plus_knee" and len(ranked) > 1:
        by_ramp = sorted(
            successful,
            key=lambda result: result.get("case", {}).get("ramp_value", 0),
        )
        peak = ranked[0]
        peak_score = objective_score(peak, spec) or 0
        knee = None
        for result in by_ramp:
            score = objective_score(result, spec) or 0
            if peak_score and score >= peak_score * 0.95:
                knee = result
                break
        chosen = [peak]
        if knee and knee.get("case", {}).get("case_id") != peak.get("case", {}).get(
            "case_id"
        ):
            chosen.append(knee)
        return chosen[:keep]
    if method == "pareto":
        return pareto_results(successful)[:keep]
    return ranked[:keep]


def pareto_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def dominates(left: dict[str, Any], right: dict[str, Any]) -> bool:
        lm = left.get("metrics") or {}
        rm = right.get("metrics") or {}
        comparisons = [
            (
                float(lm.get("output_token_throughput") or 0),
                float(rm.get("output_token_throughput") or 0),
                1,
            ),
            (
                float(lm.get("p99_ttft_ms") or float("inf")),
                float(rm.get("p99_ttft_ms") or float("inf")),
                -1,
            ),
            (
                float(lm.get("p99_tpot_ms") or float("inf")),
                float(rm.get("p99_tpot_ms") or float("inf")),
                -1,
            ),
        ]
        better_or_equal = all(
            l >= r if direction > 0 else l <= r for l, r, direction in comparisons
        )
        strictly_better = any(
            l > r if direction > 0 else l < r for l, r, direction in comparisons
        )
        return better_or_equal and strictly_better

    frontier = []
    for result in results:
        if not any(
            dominates(other, result) for other in results if other is not result
        ):
            frontier.append(result)
    return sorted(
        frontier,
        key=lambda result: result.get("metrics", {}).get("output_token_throughput")
        or 0,
        reverse=True,
    )


def should_stop_ramp(
    ramp_results: list[dict[str, Any]],
    stop_when: dict[str, Any],
    required_remaining: bool,
) -> bool:
    if required_remaining or not stop_when:
        return False
    metric = stop_when.get("metric") or "request_throughput"
    patience = int(stop_when.get("patience") or 2)
    min_rel = float(stop_when.get("min_relative_improvement") or 0.0)
    successful = [
        result
        for result in ramp_results
        if isinstance(result.get("metrics", {}).get(metric), (int, float))
    ]
    if len(successful) <= patience:
        return False
    best = float("-inf")
    stale = 0
    for result in successful:
        value = float(result["metrics"][metric])
        if best == float("-inf") or value > best * (1.0 + min_rel):
            best = value
            stale = 0
        else:
            stale += 1
    return stale >= patience


def stop_requested(status_file: str) -> bool:
    status = read_json_file(status_file, {}) or {}
    return bool(status.get("stop_requested"))


def status_file_allowed(status_file: str | None) -> bool:
    if not status_file:
        return False
    try:
        root = os.path.abspath(workflow_dir())
        candidate = os.path.abspath(str(status_file))
        return os.path.commonpath([root, candidate]) == root
    except (OSError, ValueError):
        return False


def execute_case(
    *,
    params: SweepWorkflowParams,
    case: dict[str, Any],
    case_index: int,
    total_cases: int | None,
    status: dict[str, Any],
) -> dict[str, Any]:
    config = ensure_case_cfg(case["config"])
    container_name = config["container_name"]
    container_case_dir = os.path.join(params.container_result_dir, case["case_id"])
    host_case_dir = os.path.join(params.host_result_dir, case["case_id"])
    os.makedirs(host_case_dir, exist_ok=True)
    container_mkdir(container_name, container_case_dir)
    serve_log_file = os.path.join(container_case_dir, "serve.log")
    bench_log_file = os.path.join(container_case_dir, "bench.log")
    serve_cmd, bench_cmd = build_case_commands(config)
    status.update(
        {
            "stage": "running_case",
            "active_case": summarize_case_preview(case),
            "active_case_index": case_index,
            "total_cases": total_cases,
            "active_serve_log_file": serve_log_file,
            "active_bench_log_file": bench_log_file,
            "active_serve_pid": None,
            "active_bench_pid": None,
        }
    )
    write_status(params.status_file, status)

    started_at = utc_ts()
    serve_pid = None
    bench_pid = None
    success = False
    error = None
    metrics: dict[str, Any] = {}
    serve_text = ""
    bench_text = ""
    try:
        serve_pid = container_exec_async(container_name, serve_cmd, serve_log_file)
        status.update({"stage": "waiting_serve_ready", "active_serve_pid": serve_pid})
        write_status(params.status_file, status)
        ready = wait_container_http_ready(
            container_name,
            int(config.get("serve_port") or 8080),
            int(config.get("ready_timeout") or DEFAULT_READY_TIMEOUT),
            params.status_file,
        )
        if stop_requested(params.status_file):
            raise RuntimeError("Sweep stop was requested.")
        if not ready:
            raise RuntimeError(
                "vLLM serve readiness check timed out inside the container."
            )
        status.update({"stage": "bench_running", "active_serve_pid": serve_pid})
        write_status(params.status_file, status)
        bench_pid = container_exec_async(container_name, bench_cmd, bench_log_file)
        status.update({"active_bench_pid": bench_pid})
        write_status(params.status_file, status)
        while True:
            if stop_requested(params.status_file):
                raise RuntimeError("Sweep stop was requested.")
            bench_status = container_pid_status(
                container_name, bench_pid, bench_log_file, 80
            )
            status.update({"active_bench_status": bench_status})
            write_status(params.status_file, status)
            if bench_status.get("completed"):
                break
            time.sleep(5)
        serve_text = container_read_text(container_name, serve_log_file)
        bench_text = container_read_text(container_name, bench_log_file)
        metrics = parse_benchmark_metrics(bench_text)
        success = (
            bool(metrics.get("_rows")) and int(metrics.get("failed_requests") or 0) == 0
        )
        if not metrics.get("_rows"):
            error = "Benchmark result block was not found in bench log."
    except Exception as exc:
        error = str(exc)
        try:
            serve_text = container_read_text(container_name, serve_log_file)
        except Exception:
            serve_text = ""
        try:
            bench_text = container_read_text(container_name, bench_log_file)
            metrics = parse_benchmark_metrics(bench_text)
        except Exception:
            bench_text = ""
    finally:
        if bench_pid:
            try:
                bench_state = container_pid_status(
                    container_name, bench_pid, bench_log_file, 20
                )
                if bench_state.get("running"):
                    container_terminate_pid(
                        container_name, bench_pid, timeout_seconds=8
                    )
            except Exception:
                pass
        if serve_pid:
            try:
                container_terminate_pid(container_name, serve_pid, timeout_seconds=8)
            except Exception:
                pass

    completed_at = utc_ts()
    warnings = collect_warnings(serve_text, bench_text)
    result = {
        "sweep_id": params.sweep_id,
        "case": summarize_case_preview(case),
        "case_config": config,
        "success": success,
        "error": error,
        "metrics": {key: value for key, value in metrics.items() if key != "_rows"},
        "metric_rows": metrics.get("_rows") or [],
        "warnings": warnings,
        "serve_cmd": serve_cmd,
        "bench_cmd": bench_cmd,
        "container_name": container_name,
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
    Path(os.path.join(host_case_dir, "case_result.json")).write_text(
        json_dumps(result), encoding="utf-8"
    )
    append_jsonl(os.path.join(params.host_result_dir, "results.jsonl"), result)
    return result


def update_best(
    status: dict[str, Any], results: list[dict[str, Any]], spec: dict[str, Any]
) -> None:
    ranked = sorted(
        [result for result in results if objective_score(result, spec) is not None],
        key=lambda result: objective_score(result, spec) or float("-inf"),
        reverse=True,
    )
    status["best_so_far"] = summarize_result(ranked[0], spec) if ranked else None


def summarize_result(result: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "case": result.get("case"),
        "success": result.get("success"),
        "score": objective_score(result, spec),
        "metrics": result.get("metrics") or {},
        "warnings": result.get("warnings") or [],
        "error": result.get("error"),
        "serve_log_file": result.get("serve_log_file"),
        "bench_log_file": result.get("bench_log_file"),
    }


def run_grid_sweep(
    params: SweepWorkflowParams, status: dict[str, Any]
) -> list[dict[str, Any]]:
    cases = expand_grid_spec(params.spec)
    results = []
    for index, case in enumerate(cases, start=1):
        if stop_requested(params.status_file):
            status.update({"stage": "stopped"})
            write_status(params.status_file, status)
            break
        result = execute_case(
            params=params,
            case=case,
            case_index=index,
            total_cases=len(cases),
            status=status,
        )
        results.append(result)
        status["completed_cases"] = len(results)
        status["failed_cases"] = len(
            [item for item in results if not item.get("success")]
        )
        update_best(status, results, params.spec)
        write_status(params.status_file, status)
    return results


def run_cascade_sweep(
    params: SweepWorkflowParams, status: dict[str, Any]
) -> list[dict[str, Any]]:
    frontier = default_workload_cases(params.spec)
    all_results: list[dict[str, Any]] = []
    case_counter = 0
    for stage_index, stage in enumerate(params.spec.get("stages") or [], start=1):
        if stop_requested(params.status_file):
            status.update({"stage": "stopped"})
            write_status(params.status_file, status)
            break
        stage_results: list[dict[str, Any]] = []
        status.update(
            {
                "stage": "cascade_stage",
                "cascade_stage_index": stage_index,
                "cascade_stage_name": stage.get("name"),
                "frontier_size": len(frontier),
            }
        )
        write_status(params.status_file, status)
        for parent in frontier:
            generated = generate_stage_cases(parent, stage)
            ramp_results_for_parent: list[dict[str, Any]] = []
            required_values = set(stage.get("required_values") or [])
            for case in generated:
                if stop_requested(params.status_file):
                    status.update({"stage": "stopped"})
                    write_status(params.status_file, status)
                    return all_results
                value = case.get("ramp_value")
                remaining_required = bool(
                    required_values
                    and any(
                        future.get("ramp_value") in required_values
                        for future in generated[generated.index(case) :]
                    )
                )
                if (
                    stage.get("type") == "ramp"
                    and value not in required_values
                    and should_stop_ramp(
                        ramp_results_for_parent,
                        stage.get("stop_when") or {},
                        remaining_required,
                    )
                ):
                    skipped = {
                        "sweep_id": params.sweep_id,
                        "case": summarize_case_preview(case),
                        "case_config": ensure_case_cfg(case["config"]),
                        "success": False,
                        "skipped": True,
                        "skip_reason": "ramp_early_stop",
                        "metrics": {},
                        "warnings": [],
                    }
                    append_jsonl(
                        os.path.join(params.host_result_dir, "results.jsonl"), skipped
                    )
                    all_results.append(skipped)
                    continue
                case_counter += 1
                result = execute_case(
                    params=params,
                    case=case,
                    case_index=case_counter,
                    total_cases=None,
                    status=status,
                )
                all_results.append(result)
                stage_results.append(result)
                ramp_results_for_parent.append(result)
                status["completed_cases"] = len(
                    [item for item in all_results if not item.get("skipped")]
                )
                status["failed_cases"] = len(
                    [
                        item
                        for item in all_results
                        if not item.get("skipped") and not item.get("success")
                    ]
                )
                update_best(status, all_results, params.spec)
                write_status(params.status_file, status)
        selected = select_results(stage_results, stage, params.spec)
        frontier = [
            {
                **(result.get("case") or {}),
                "case_id": result.get("case", {}).get("case_id"),
                "parent_case_id": result.get("case", {}).get("parent_case_id"),
                "stage_name": result.get("case", {}).get("stage"),
                "stage_type": result.get("case", {}).get("stage_type"),
                "workload_name": result.get("case", {}).get("workload"),
                "config": result.get("case_config") or {},
                "diff": result.get("case", {}).get("diff") or {},
                "sweep_values": result.get("case", {}).get("diff") or {},
            }
            for result in selected
        ]
        status.setdefault("cascade_history", []).append(
            {
                "stage_index": stage_index,
                "stage_name": stage.get("name"),
                "ran_cases": len(stage_results),
                "selected_cases": [
                    item.get("case", {}).get("case_id") for item in selected
                ],
            }
        )
        write_status(params.status_file, status)
        if not frontier:
            status.update(
                {
                    "stage": "blocked",
                    "error": "No cases selected for next cascade stage.",
                }
            )
            write_status(params.status_file, status)
            break
    return all_results


def run_sweep_workflow(params: SweepWorkflowParams) -> None:
    os.makedirs(params.host_result_dir, exist_ok=True)
    results_path = os.path.join(params.host_result_dir, "results.jsonl")
    if os.path.exists(results_path):
        os.remove(results_path)
    status = {
        "success": True,
        "sweep_id": params.sweep_id,
        "stage": "starting",
        "mode": params.spec.get("mode") or "grid",
        "workflow_pid": os.getpid(),
        "status_file": params.status_file,
        "host_result_dir": params.host_result_dir,
        "container_result_dir": params.container_result_dir,
        "results_file": results_path,
        "spec": params.spec,
        "completed_cases": 0,
        "failed_cases": 0,
        "stop_requested": False,
        "created_at": utc_ts(),
    }
    write_status(params.status_file, status)
    try:
        cases = expand_spec(params.spec)
        errors = validate_spec(params.spec, cases)
        if errors:
            status.update({"success": False, "stage": "invalid_spec", "errors": errors})
            write_status(params.status_file, status)
            return
        if (params.spec.get("mode") or "grid") == "cascade":
            results = run_cascade_sweep(params, status)
        else:
            results = run_grid_sweep(params, status)
        if status.get("stage") != "stopped":
            status.update({"stage": "completed"})
        status["success"] = status.get("failed_cases", 0) == 0
        update_best(status, results, params.spec)
        summary = build_summary(
            params.status_file, params.host_result_dir, params.spec, top_k=5
        )
        summary_path = os.path.join(params.host_result_dir, "summary.json")
        Path(summary_path).write_text(json_dumps(summary), encoding="utf-8")
        status["summary_file"] = summary_path
        write_status(params.status_file, status)
    except Exception as exc:
        status.update({"success": False, "stage": "failed", "error": str(exc)})
        write_status(params.status_file, status)


def start_vllm_sweep(params, **kwargs):
    del kwargs
    validation_error = validate_confirmation(params)
    if validation_error:
        return validation_error
    spec = params.get("spec") or {}
    try:
        cases = expand_spec(spec)
    except Exception as exc:
        return json_dumps({"success": False, "error": str(exc)})
    errors = validate_spec(spec, cases)
    if errors:
        return json_dumps({"success": False, "errors": errors})
    sweep_id = f"vllmsweep-{uuid.uuid4().hex[:12]}"
    host_root = os.path.join(str(vaoforce_workspace()), "vllm_sweeps")
    host_result_dir = os.path.join(host_root, sweep_id)
    container_root = (
        spec.get("container_log_root")
        or spec.get("fixed", {}).get("container_log_root")
        or DEFAULT_CONTAINER_LOG_ROOT
    )
    container_result_dir = os.path.join(container_root, sweep_id)
    status_file = os.path.join(workflow_dir(), f"{sweep_id}.status.json")
    os.makedirs(host_result_dir, exist_ok=True)
    write_status(
        status_file,
        {
            "success": True,
            "sweep_id": sweep_id,
            "stage": "submitted",
            "mode": spec.get("mode") or "grid",
            "workflow_pid": None,
            "status_file": status_file,
            "host_result_dir": host_result_dir,
            "container_result_dir": container_result_dir,
            "planned_case_count": len(cases),
            "spec": spec,
            "completed_cases": 0,
            "failed_cases": 0,
            "stop_requested": False,
            "created_at": utc_ts(),
        },
    )
    workflow_params = SweepWorkflowParams(
        sweep_id=sweep_id,
        status_file=status_file,
        host_result_dir=host_result_dir,
        container_result_dir=container_result_dir,
        spec=spec,
    )
    process = multiprocessing.Process(
        target=run_sweep_workflow, args=(workflow_params,)
    )
    process.start()
    submitted_status = read_json_file(status_file, {}) or {}
    submitted_status.update({"workflow_pid": process.pid})
    write_status(status_file, submitted_status)
    return json_dumps(
        {
            "success": True,
            "message": "vLLM sweep workflow started in a separate Python process.",
            "sweep_id": sweep_id,
            "workflow_pid": process.pid,
            "status_file": status_file,
            "host_result_dir": host_result_dir,
            "container_result_dir": container_result_dir,
            "planned_case_count": len(cases),
            "mode": spec.get("mode") or "grid",
        }
    )


def poll_vllm_sweep(params, **kwargs):
    del kwargs
    status_file = params.get("status_file")
    if not status_file:
        return json_dumps({"success": False, "error": "status_file is required"})
    if not status_file_allowed(status_file):
        return json_dumps(
            {"success": False, "error": "status_file is outside vllmSweep workflow_dir"}
        )
    status = read_json_file(status_file)
    if not status:
        return json_dumps({"success": False, "error": f"Unable to read {status_file}"})
    tail_lines = int(params.get("tail_lines") or 80)
    active_status = None
    if status.get("active_bench_pid") and status.get("active_case"):
        try:
            active_status = container_pid_status(
                status["active_case"]["container_name"],
                status["active_bench_pid"],
                status.get("active_bench_log_file"),
                tail_lines,
            )
        except Exception as exc:
            active_status = {"error": str(exc)}
    elif status.get("active_serve_pid") and status.get("active_case"):
        try:
            active_status = container_pid_status(
                status["active_case"]["container_name"],
                status["active_serve_pid"],
                status.get("active_serve_log_file"),
                tail_lines,
            )
        except Exception as exc:
            active_status = {"error": str(exc)}
    return json_dumps(
        {
            "success": True,
            "workflow_status": status,
            "active_process_status": active_status,
        }
    )


def load_results(result_dir: str) -> list[dict[str, Any]]:
    results_path = os.path.join(result_dir, "results.jsonl")
    results = []
    try:
        with open(results_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    results.append(json.loads(line))
    except (OSError, json.JSONDecodeError):
        pass
    return results


def build_summary(
    status_file: str | None, result_dir: str, spec: dict[str, Any], top_k: int
) -> dict[str, Any]:
    results = load_results(result_dir)
    ranked = sorted(
        [result for result in results if objective_score(result, spec) is not None],
        key=lambda result: objective_score(result, spec) or float("-inf"),
        reverse=True,
    )
    failed = [
        result
        for result in results
        if not result.get("success") and not result.get("skipped")
    ]
    failure_groups: dict[str, int] = {}
    for result in failed:
        reason = (
            result.get("error") or ", ".join(result.get("warnings") or []) or "unknown"
        )
        failure_groups[reason[:160]] = failure_groups.get(reason[:160], 0) + 1
    pareto = pareto_results(ranked)
    suggestions = []
    if ranked:
        best = ranked[0]
        metrics = best.get("metrics") or {}
        case = best.get("case") or {}
        suggestions.append(
            "Use the best ranked config as the next fixed baseline, then refine around "
            f"{case.get('diff') or 'the winning parameters'}."
        )
        if metrics.get("p99_ttft_ms") and metrics.get("output_token_throughput"):
            suggestions.append(
                "If latency SLO matters, run a second cascade stage around the Pareto frontier "
                "instead of only maximizing throughput."
            )
    if failed:
        suggestions.append(
            "Review failure groups before increasing concurrency/capacity ranges; repeated OOM "
            "or timeout failures should become constraints in the next sweep."
        )
    return {
        "success": True,
        "status_file": status_file,
        "result_dir": result_dir,
        "result_count": len(results),
        "successful_count": len(
            [result for result in results if result.get("success")]
        ),
        "failed_count": len(failed),
        "skipped_count": len([result for result in results if result.get("skipped")]),
        "objective": objective_config(spec),
        "top_results": [summarize_result(result, spec) for result in ranked[:top_k]],
        "pareto_front": [summarize_result(result, spec) for result in pareto[:top_k]],
        "failure_groups": failure_groups,
        "suggestions": suggestions,
    }


def summarize_vllm_sweep(params, **kwargs):
    del kwargs
    status_file = params.get("status_file")
    if status_file and not status_file_allowed(status_file):
        return json_dumps(
            {"success": False, "error": "status_file is outside vllmSweep workflow_dir"}
        )
    status = read_json_file(status_file, {}) if status_file else {}
    result_dir = params.get("result_dir") or status.get("host_result_dir")
    if not result_dir:
        return json_dumps(
            {"success": False, "error": "Provide result_dir or a readable status_file."}
        )
    spec = status.get("spec") or {}
    if not spec and status_file:
        # Older status files may omit spec; use defaults for score naming.
        spec = {}
    return json_dumps(
        build_summary(status_file, result_dir, spec, int(params.get("top_k") or 5))
    )


def stop_vllm_sweep(params, **kwargs):
    del kwargs
    validation_error = validate_confirmation(params)
    if validation_error:
        return validation_error
    status_file = params.get("status_file")
    if not status_file:
        return json_dumps({"success": False, "error": "status_file is required"})
    if not status_file_allowed(status_file):
        return json_dumps(
            {"success": False, "error": "status_file is outside vllmSweep workflow_dir"}
        )
    status = read_json_file(status_file)
    if not status:
        return json_dumps({"success": False, "error": f"Unable to read {status_file}"})
    status["stop_requested"] = True
    status["stage"] = "stop_requested"
    write_status(status_file, status)
    terminated = []
    container_name = None
    active_case = status.get("active_case") or {}
    if active_case:
        container_name = active_case.get("container_name")
    timeout = int(params.get("timeout_seconds") or 8)
    for pid_key in ("active_bench_pid", "active_serve_pid"):
        pid = status.get(pid_key)
        if container_name and pid:
            try:
                terminated.append(
                    {
                        "pid_key": pid_key,
                        **container_terminate_pid(
                            container_name, pid, timeout_seconds=timeout
                        ),
                    }
                )
            except Exception as exc:
                terminated.append({"pid_key": pid_key, "pid": pid, "error": str(exc)})
    status["termination_results"] = terminated
    write_status(status_file, status)
    return json_dumps(
        {
            "success": True,
            "status_file": status_file,
            "stop_requested": True,
            "termination_results": terminated,
        }
    )
