from __future__ import annotations

import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from typing import Any

from vaoforce_common import vaoforce_workspace

DB_VERSION = 1
DEFAULT_WEIGHTS = {
    "architecture": 0.18,
    "scale": 0.20,
    "attention": 0.15,
    "moe": 0.15,
    "quantization": 0.15,
    "context": 0.10,
    "components": 0.07,
}
PRECISE_WEIGHTS = {
    "static": 0.10,
    "trace": 0.30,
    "runtime": 0.60,
}
SIMPLE_WEIGHTS = {"static": 1.0, "graph": 0.0, "trace": 0.0, "runtime": 0.0}
MEDIUM_WEIGHTS = {"static": 0.25, "graph": 0.0, "trace": 0.75, "runtime": 0.0}
CONFIG_PERF_KEYS = (
    "model_type",
    "architectures",
    "_name_or_path",
    "hidden_size",
    "n_embd",
    "d_model",
    "num_hidden_layers",
    "n_layer",
    "num_layers",
    "num_attention_heads",
    "n_head",
    "num_key_value_heads",
    "num_kv_heads",
    "n_kv_heads",
    "intermediate_size",
    "ffn_dim",
    "n_inner",
    "num_experts",
    "n_routed_experts",
    "num_local_experts",
    "num_experts_per_tok",
    "moe_top_k",
    "top_k",
    "moe_intermediate_size",
    "moe_ffn_hidden_size",
    "n_shared_experts",
    "num_shared_experts",
    "max_position_embeddings",
    "max_sequence_length",
    "seq_length",
    "n_positions",
    "sliding_window",
    "rope_theta",
    "hidden_act",
    "activation_function",
    "tie_word_embeddings",
    "torch_dtype",
    "dtype",
    "quantization_config",
)
PREFERRED_CONFIG_CONTAINERS = (
    "text_config",
    "llm_config",
    "language_config",
    "language_model_config",
    "model_config",
    "decoder_config",
    "transformer_config",
    "backbone_config",
    "base_model_config",
    "config",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def db_path() -> Path:
    root = Path(vaoforce_workspace()) / "modelSim"
    root.mkdir(parents=True, exist_ok=True)
    return root / "model_perf_cases.sqlite"


def stable_id(prefix: str, payload: Any) -> str:
    digest = hashlib.sha1(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:12]
    return f"{prefix}-{digest}"


def connect_db() -> sqlite3.Connection:
    conn = sqlite3.connect(db_path())
    conn.row_factory = sqlite3.Row
    ensure_schema(conn)
    return conn


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute("""
        create table if not exists metadata (
            key text primary key,
            value text not null
        )
        """)
    conn.execute("""
        create table if not exists models (
            model_id text primary key,
            features_json text not null,
            config_json text,
            quant_json text,
            notes text,
            created_at text not null,
            updated_at text not null
        )
        """)
    conn.execute("""
        create table if not exists trace_features (
            trace_id text primary key,
            model_id text,
            workload_json text,
            features_json text not null,
            trace_path text,
            notes text,
            created_at text not null,
            updated_at text not null
        )
        """)
    conn.execute("""
        create table if not exists graph_features (
            graph_id text primary key,
            model_id text,
            features_json text not null,
            source_path text,
            notes text,
            created_at text not null,
            updated_at text not null
        )
        """)
    conn.execute("""
        create table if not exists curve_features (
            curve_id text primary key,
            model_id text,
            workload_json text,
            features_json text not null,
            source_path text,
            notes text,
            created_at text not null,
            updated_at text not null
        )
        """)
    conn.execute("""
        create table if not exists optimization_cases (
            case_id text primary key,
            title text,
            model_id text not null,
            project_uuid text,
            project_code text,
            experience_ids_json text,
            model_features_json text not null,
            graph_features_json text,
            trace_features_json text,
            curve_features_json text,
            before_json text not null,
            action_json text not null,
            after_json text not null,
            artifacts_json text not null,
            notes text,
            created_at text not null,
            updated_at text not null
        )
        """)
    ensure_column(conn, "optimization_cases", "graph_features_json", "text")
    ensure_column(conn, "optimization_cases", "trace_features_json", "text")
    ensure_column(conn, "optimization_cases", "curve_features_json", "text")
    conn.execute("""
        create table if not exists similarity_results (
            id text primary key,
            left_model_id text,
            right_model_id text,
            score real not null,
            detail_json text not null,
            created_at text not null
        )
        """)
    conn.execute(
        "insert or replace into metadata(key, value) values('schema_version', ?)",
        (str(DB_VERSION),),
    )
    conn.commit()


def ensure_column(
    conn: sqlite3.Connection, table: str, column: str, column_type: str
) -> None:
    rows = conn.execute(f"pragma table_info({table})").fetchall()
    if column not in {row["name"] for row in rows}:
        conn.execute(f"alter table {table} add column {column} {column_type}")


def read_json_path(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(str(target))
    return json.loads(target.read_text(encoding="utf-8", errors="replace"))


def read_text_path(path: str | Path) -> str:
    target = Path(path).expanduser()
    if target.suffix == ".gz":
        with gzip.open(target, "rt", encoding="utf-8", errors="replace") as f:
            return f.read()
    return target.read_text(encoding="utf-8", errors="replace")


def read_trace_json(path: str | Path) -> Any:
    return json.loads(read_text_path(path))


def normalize_op_group(name: Any) -> str:
    text = lower(name)
    if any(term in text for term in ("fused_moe", "moe", "expert", "topk", "router")):
        return "moe"
    if any(
        term in text
        for term in (
            "attention",
            "paged_attention",
            "flash_attn",
            "flashinfer",
            "kv_cache",
        )
    ):
        return "attention"
    if any(
        term in text
        for term in (
            "all_reduce",
            "allreduce",
            "all_gather",
            "reduce_scatter",
            "nccl",
            "rccl",
        )
    ):
        return "communication"
    if any(term in text for term in ("matmul", "mm", "gemm", "linear", "addmm")):
        return "matmul"
    if any(
        term in text
        for term in ("rms_norm", "layer_norm", "layernorm", "normalization")
    ):
        return "norm"
    if any(
        term in text
        for term in ("sampling", "softmax", "multinomial", "top_p", "top_k")
    ):
        return "sampling"
    if any(
        term in text
        for term in (
            "copy",
            "reshape",
            "view",
            "permute",
            "transpose",
            "contiguous",
            "cat",
            "slice",
        )
    ):
        return "layout"
    if any(term in text for term in ("hip", "cuda", "kernel")):
        return "gpu_kernel"
    return "other"


def extract_shape_hints(args: dict[str, Any]) -> list[str]:
    hints: list[str] = []
    for key, value in args.items():
        key_l = lower(key)
        if "shape" not in key_l and "input" not in key_l and "dim" not in key_l:
            continue
        if isinstance(value, (list, tuple)):
            hints.append(str(value)[:180])
        elif isinstance(value, str) and any(ch.isdigit() for ch in value):
            hints.append(value[:180])
    return hints[:4]


def extract_trace_fingerprint(
    trace: Any,
    *,
    top_k: int = 20,
    workload: dict[str, Any] | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    events = trace.get("traceEvents") if isinstance(trace, dict) else trace
    if not isinstance(events, list):
        events = []
    op_stats: dict[str, dict[str, Any]] = {}
    group_stats: dict[str, dict[str, float]] = {}
    total_dur = 0.0
    shape_samples: dict[str, list[str]] = {}
    dtype_samples: dict[str, set[str]] = {}
    for event in events:
        if not isinstance(event, dict) or event.get("ph") not in (None, "X"):
            continue
        name = str(event.get("name") or event.get("cat") or "")
        if not name:
            continue
        dur = (
            number(event.get("dur")) or number(event.get("self_cpu_time_total")) or 0.0
        )
        if dur <= 0:
            continue
        args = event.get("args") if isinstance(event.get("args"), dict) else {}
        group = normalize_op_group(name)
        stat = op_stats.setdefault(
            name, {"name": name, "group": group, "count": 0, "duration_us": 0.0}
        )
        stat["count"] += 1
        stat["duration_us"] += dur
        gstat = group_stats.setdefault(group, {"count": 0.0, "duration_us": 0.0})
        gstat["count"] += 1.0
        gstat["duration_us"] += dur
        total_dur += dur
        hints = extract_shape_hints(args)
        if hints:
            bucket = shape_samples.setdefault(group, [])
            for hint in hints:
                if hint not in bucket and len(bucket) < 8:
                    bucket.append(hint)
        for key, value in args.items():
            if "dtype" in lower(key) or "type" in lower(key):
                dtype_samples.setdefault(group, set()).add(str(value)[:80])
    top_ops = sorted(
        op_stats.values(), key=lambda item: item["duration_us"], reverse=True
    )[:top_k]
    group_mix = {
        group: round((stat["duration_us"] / total_dur), 6) if total_dur else 0.0
        for group, stat in group_stats.items()
    }
    return {
        "model_id": model_id,
        "workload": workload or {},
        "total_profiled_duration_us": round(total_dur, 3),
        "op_count": int(sum(stat["count"] for stat in op_stats.values())),
        "group_mix": dict(
            sorted(group_mix.items(), key=lambda item: item[1], reverse=True)
        ),
        "top_ops": [
            {
                "name": item["name"],
                "group": item["group"],
                "count": item["count"],
                "duration_ratio": (
                    round(item["duration_us"] / total_dur, 6) if total_dur else 0.0
                ),
            }
            for item in top_ops
        ],
        "shape_samples": shape_samples,
        "dtype_samples": {
            key: sorted(values)[:8] for key, values in dtype_samples.items()
        },
    }


def read_table_rows(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path).expanduser()
    suffix = "".join(target.suffixes[-2:])
    if suffix.endswith(".json"):
        data = json.loads(read_text_path(target))
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        if isinstance(data, dict):
            for key in ("rows", "results", "cases", "data"):
                value = data.get(key)
                if isinstance(value, list):
                    return [item for item in value if isinstance(item, dict)]
            return [data]
    if suffix.endswith(".jsonl"):
        rows = []
        for line in read_text_path(target).splitlines():
            if line.strip():
                item = json.loads(line)
                if isinstance(item, dict):
                    rows.append(item)
        return rows
    with target.open("r", encoding="utf-8", errors="replace", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def metric_value(row: dict[str, Any], metric: str) -> float | None:
    value = row.get(metric)
    if value is None and "." in metric:
        cur: Any = row
        for part in metric.split("."):
            if not isinstance(cur, dict):
                cur = None
                break
            cur = cur.get(part)
        value = cur
    return number(value)


def param_value(row: dict[str, Any], param: str) -> float | None:
    direct = metric_value(row, param)
    if direct is not None:
        return direct
    for container in ("serve_cfg", "bench_cfg", "params", "config", "overrides"):
        nested = row.get(container)
        if isinstance(nested, dict):
            value = metric_value(nested, param)
            if value is not None:
                return value
    return None


def extract_curve_fingerprint(
    rows: list[dict[str, Any]],
    *,
    parameter: str,
    metric: str,
    objective: str = "maximize",
    workload: dict[str, Any] | None = None,
    model_id: str | None = None,
    knee_min_relative_gain: float = 0.03,
) -> dict[str, Any]:
    points = []
    for row in rows:
        x = param_value(row, parameter)
        y = metric_value(row, metric)
        if x is None or y is None:
            continue
        points.append({"param_value": x, "metric_value": y, "raw": row})
    points.sort(key=lambda item: item["param_value"])
    if objective == "minimize":
        best = min(points, key=lambda item: item["metric_value"], default=None)
    else:
        best = max(points, key=lambda item: item["metric_value"], default=None)
    knee = None
    previous = None
    for point in points:
        if previous is None:
            knee = point
            previous = point
            continue
        prev_y = abs(previous["metric_value"]) or 1.0
        delta = point["metric_value"] - previous["metric_value"]
        if objective == "minimize":
            delta = -delta
        rel_gain = delta / prev_y
        if rel_gain < knee_min_relative_gain:
            break
        knee = point
        previous = point
    return {
        "model_id": model_id,
        "workload": workload or {},
        "parameter": parameter,
        "metric": metric,
        "objective": objective,
        "point_count": len(points),
        "points": [
            {"param_value": item["param_value"], "metric_value": item["metric_value"]}
            for item in points
        ],
        "best_param_value": best["param_value"] if best else None,
        "best_metric_value": best["metric_value"] if best else None,
        "knee_param_value": knee["param_value"] if knee else None,
        "knee_metric_value": knee["metric_value"] if knee else None,
        "knee_min_relative_gain": knee_min_relative_gain,
    }


def normalize_operator_spec(item: dict[str, Any]) -> dict[str, Any]:
    name = (
        item.get("name")
        or item.get("op")
        or item.get("operator")
        or item.get("type")
        or "unknown"
    )
    group = item.get("group") or item.get("op_type") or normalize_op_group(name)
    flops = number(
        item.get("flops") or item.get("theoretical_flops") or item.get("compute")
    )
    bytes_moved = number(
        item.get("bytes") or item.get("memory_bytes") or item.get("io_bytes")
    )
    count = number(item.get("count") or item.get("frequency") or 1.0) or 1.0
    return {
        "name": str(name),
        "group": str(group),
        "count": count,
        "flops": flops,
        "bytes": bytes_moved,
        "communication_type": item.get("communication_type") or item.get("collective"),
        "dynamic_shape": bool(
            item.get("dynamic_shape") or item.get("dynamic") or item.get("conditional")
        ),
    }


def graph_ops_from_config(
    config: dict[str, Any], quant_config: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    features = extract_features(
        str(config.get("_name_or_path") or config.get("model_type") or "model"),
        config,
        quant_config or {},
    )
    scale = features.get("scale") or {}
    attention = features.get("attention") or {}
    moe = features.get("moe") or {}
    hidden = number(scale.get("hidden_size")) or 1.0
    layers = number(scale.get("num_hidden_layers")) or 1.0
    intermediate = number(scale.get("intermediate_size")) or hidden * 4.0
    heads = number(attention.get("num_attention_heads")) or 1.0
    kv_heads = number(attention.get("num_key_value_heads")) or heads
    context = (
        number((features.get("context") or {}).get("max_position_embeddings")) or 2048.0
    )
    attn_flops = layers * hidden * heads * context
    matmul_flops = layers * (4 * hidden * hidden + 2 * hidden * intermediate)
    norm_bytes = layers * hidden * 8
    activation_flops = layers * intermediate
    ops = [
        {
            "name": "decoder_attention",
            "group": "attention",
            "count": layers,
            "flops": attn_flops,
            "bytes": layers * hidden * context,
        },
        {
            "name": "decoder_matmul_ffn",
            "group": "matmul",
            "count": layers * 4,
            "flops": matmul_flops,
            "bytes": layers * hidden * intermediate,
        },
        {
            "name": "decoder_norm",
            "group": "norm",
            "count": layers * 2,
            "flops": layers * hidden,
            "bytes": norm_bytes,
        },
        {
            "name": "decoder_activation",
            "group": "activation",
            "count": layers,
            "flops": activation_flops,
            "bytes": layers * intermediate,
        },
    ]
    if moe.get("is_moe"):
        experts = number(moe.get("num_experts")) or 1.0
        top_k = number(moe.get("top_k")) or 1.0
        moe_hidden = number(moe.get("moe_intermediate_size")) or intermediate
        ops.append(
            {
                "name": "moe_router_and_experts",
                "group": "moe",
                "count": layers,
                "flops": layers * top_k * 2 * hidden * moe_hidden,
                "bytes": layers * top_k * hidden * moe_hidden,
                "dynamic_shape": True,
            }
        )
        if experts > 1:
            ops.append(
                {
                    "name": "moe_expert_parallel_exchange",
                    "group": "communication",
                    "count": layers,
                    "bytes": layers * top_k * hidden * 2,
                    "communication_type": "all_to_all",
                    "dynamic_shape": True,
                }
            )
    elif kv_heads < heads:
        ops.append(
            {
                "name": "tensor_parallel_attention_reduce",
                "group": "communication",
                "count": layers,
                "bytes": layers * hidden,
                "communication_type": "all_reduce",
            }
        )
    return ops


def extract_graph_fingerprint(
    *,
    model_id: str | None = None,
    operators: list[dict[str, Any]] | None = None,
    config: dict[str, Any] | None = None,
    quant_config: dict[str, Any] | None = None,
    communication: dict[str, Any] | None = None,
    control_flow: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ops = [
        normalize_operator_spec(item)
        for item in (operators or [])
        if isinstance(item, dict)
    ]
    if not ops and config:
        ops = [
            normalize_operator_spec(item)
            for item in graph_ops_from_config(config, quant_config)
        ]
    total_flops = sum(
        float(item.get("flops") or 0.0) * float(item.get("count") or 1.0)
        for item in ops
    )
    total_bytes = sum(
        float(item.get("bytes") or 0.0) * float(item.get("count") or 1.0)
        for item in ops
    )
    group_costs: dict[str, float] = {}
    group_counts: dict[str, float] = {}
    comm_types: dict[str, float] = {}
    dynamic_count = 0.0
    for item in ops:
        group = str(item.get("group") or "other")
        cost = float(item.get("flops") or 0.0) + float(item.get("bytes") or 0.0)
        count = float(item.get("count") or 1.0)
        group_costs[group] = group_costs.get(group, 0.0) + cost * count
        group_counts[group] = group_counts.get(group, 0.0) + count
        if item.get("communication_type"):
            comm_types[str(item["communication_type"])] = (
                comm_types.get(str(item["communication_type"]), 0.0) + count
            )
        if item.get("dynamic_shape"):
            dynamic_count += count
    total_cost = sum(group_costs.values()) or 1.0
    comm_total = sum(comm_types.values()) or 1.0
    arithmetic_intensity = (
        total_flops / max(total_bytes, 1.0) if total_flops or total_bytes else None
    )
    supplied_comm = communication or {}
    for key, value in supplied_comm.items():
        if isinstance(value, (int, float)):
            comm_types[str(key)] = comm_types.get(str(key), 0.0) + float(value)
    return {
        "model_id": model_id,
        "op_mix": {
            key: round(value / total_cost, 6)
            for key, value in sorted(
                group_costs.items(), key=lambda item: item[1], reverse=True
            )
        },
        "op_count_mix": {
            key: round(value / max(sum(group_counts.values()), 1.0), 6)
            for key, value in group_counts.items()
        },
        "arithmetic_intensity": (
            round(arithmetic_intensity, 6) if arithmetic_intensity is not None else None
        ),
        "memory_or_compute_bound": classify_intensity(arithmetic_intensity),
        "communication_pattern": {
            key: round(value / comm_total, 6) for key, value in comm_types.items()
        },
        "control_flow": {
            "dynamic_shape_ratio": round(
                dynamic_count / max(sum(group_counts.values()), 1.0), 6
            ),
            "has_dynamic_shape": bool(
                dynamic_count or (control_flow or {}).get("has_dynamic_shape")
            ),
            "has_conditionals": bool((control_flow or {}).get("has_conditionals")),
            "notes": (control_flow or {}).get("notes"),
        },
        "operator_count": len(ops),
        "top_operator_groups": list(group_costs.keys())[:8],
    }


def classify_intensity(value: float | None) -> str:
    if value is None:
        return "unknown"
    if value >= 32:
        return "compute_bound"
    if value <= 8:
        return "memory_bound"
    return "balanced"


def maybe_load_config(
    params: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    warnings: list[str] = []
    config = dict(params.get("config") or {})
    quant_config = dict(params.get("quant_config") or {})
    model_path = params.get("model_path")
    config_path = params.get("config_path")
    quant_config_path = params.get("quant_config_path")
    if not config and config_path:
        config = read_json_path(config_path)
    if not config and model_path:
        candidate = Path(model_path).expanduser() / "config.json"
        if candidate.exists():
            config = read_json_path(candidate)
        else:
            warnings.append(f"No config.json found under {model_path}")
    if not quant_config and quant_config_path:
        quant_config = read_json_path(quant_config_path)
    if not quant_config:
        quant_config = dict(config.get("quantization_config") or {})
    if not quant_config and model_path:
        for name in (
            "quantization_config.json",
            "quant_config.json",
            "awq_config.json",
            "gptq_config.json",
        ):
            candidate = Path(model_path).expanduser() / name
            if candidate.exists():
                quant_config = read_json_path(candidate)
                break
    config, nested_sources = normalize_model_config(config)
    if nested_sources:
        warnings.append(
            f"Expanded nested config fields from: {', '.join(nested_sources)}"
        )
    if not quant_config:
        quant_config = dict(config.get("quantization_config") or {})
    return config, quant_config, warnings


def normalize_model_config(config: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Flatten performance-critical fields from nested language-model configs."""
    if not isinstance(config, dict):
        return {}, []
    normalized = dict(config)
    sources: list[str] = []
    nested_model_types: list[str] = []
    for path, subconfig in iter_nested_model_configs(config):
        copied = False
        model_type = subconfig.get("model_type")
        if model_type and str(model_type) not in nested_model_types:
            nested_model_types.append(str(model_type))
        for key in CONFIG_PERF_KEYS:
            if key not in normalized or normalized.get(key) is None:
                if key in subconfig and subconfig.get(key) is not None:
                    normalized[key] = subconfig.get(key)
                    copied = True
        if copied:
            sources.append(path)
    if nested_model_types:
        normalized["_modelSim_nested_model_types"] = nested_model_types
    if sources:
        normalized["_modelSim_nested_sources"] = sources
    return normalized, sources


def iter_nested_model_configs(
    config: dict[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    candidates: list[tuple[str, dict[str, Any]]] = []

    def add_candidate(path: str, value: Any) -> None:
        if isinstance(value, dict) and has_perf_config_hints(value):
            candidates.append((path, value))

    for key in PREFERRED_CONFIG_CONTAINERS:
        add_candidate(key, config.get(key))
    stack: list[tuple[str, Any, int]] = [("$", config, 0)]
    seen_paths = {path for path, _ in candidates}
    while stack:
        path, value, depth = stack.pop()
        if depth >= 4 or not isinstance(value, dict):
            continue
        for key, child in value.items():
            if not isinstance(child, dict):
                continue
            child_path = key if path == "$" else f"{path}.{key}"
            if child_path not in seen_paths:
                add_candidate(child_path, child)
                seen_paths.add(child_path)
            if any(
                token in lower(key)
                for token in (
                    "config",
                    "model",
                    "text",
                    "language",
                    "decoder",
                    "transformer",
                    "llm",
                )
            ):
                stack.append((child_path, child, depth + 1))
    deduped: list[tuple[str, dict[str, Any]]] = []
    seen_ids: set[int] = set()
    for path, value in candidates:
        if id(value) in seen_ids:
            continue
        seen_ids.add(id(value))
        deduped.append((path, value))
    return deduped


def has_perf_config_hints(value: dict[str, Any]) -> bool:
    if not isinstance(value, dict):
        return False
    return any(key in value for key in CONFIG_PERF_KEYS)


def number(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    try:
        parsed = float(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def first_present(payload: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in payload and payload.get(key) is not None:
            return payload.get(key)
    return None


def lower(value: Any) -> str:
    return str(value or "").lower()


def infer_architecture_class(config: dict[str, Any]) -> str:
    text = " ".join(
        [
            lower(config.get("model_type")),
            lower(" ".join(config.get("_modelSim_nested_model_types") or [])),
            lower(" ".join(config.get("architectures") or [])),
        ]
    )
    if any(term in text for term in ("mamba", "ssm")):
        return "mamba_or_ssm"
    if any(
        term in text for term in ("moe", "mixtral", "qwen3moe", "deepseek")
    ) or is_moe_config(config):
        return "moe_decoder"
    if any(
        term in text for term in ("causallm", "llama", "qwen", "gpt", "mistral", "phi")
    ):
        return "dense_decoder"
    return "unknown"


def is_moe_config(config: dict[str, Any]) -> bool:
    return any(
        key in config
        for key in (
            "num_experts",
            "n_routed_experts",
            "num_local_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "router_aux_loss_coef",
        )
    )


def quant_signature(
    config: dict[str, Any], quant_config: dict[str, Any]
) -> dict[str, Any]:
    source = dict(quant_config or {})
    return {
        "torch_dtype": config.get("torch_dtype") or config.get("dtype"),
        "quant_method": source.get("quant_method")
        or source.get("quantization_method")
        or source.get("type"),
        "bits": source.get("bits") or source.get("w_bit") or source.get("weight_bits"),
        "activation_scheme": source.get("activation_scheme"),
        "group_size": source.get("group_size"),
        "raw": source,
    }


def extract_features(
    model_id: str, config: dict[str, Any], quant_config: dict[str, Any], notes: str = ""
) -> dict[str, Any]:
    hidden_size = first_present(config, "hidden_size", "n_embd", "d_model")
    layers = first_present(config, "num_hidden_layers", "n_layer", "num_layers")
    heads = first_present(config, "num_attention_heads", "n_head")
    kv_heads = first_present(
        config, "num_key_value_heads", "num_kv_heads", "n_kv_heads"
    )
    intermediate = first_present(config, "intermediate_size", "ffn_dim", "n_inner")
    moe_experts = first_present(
        config, "num_experts", "n_routed_experts", "num_local_experts"
    )
    moe_top_k = first_present(config, "num_experts_per_tok", "moe_top_k", "top_k")
    context = first_present(
        config,
        "max_position_embeddings",
        "max_sequence_length",
        "seq_length",
        "n_positions",
    )
    return {
        "model_id": model_id,
        "model_type": config.get("model_type"),
        "nested_model_types": config.get("_modelSim_nested_model_types") or [],
        "nested_sources": config.get("_modelSim_nested_sources") or [],
        "architectures": config.get("architectures") or [],
        "architecture_class": infer_architecture_class(config),
        "scale": {
            "hidden_size": hidden_size,
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "intermediate_size": intermediate,
            "approx_dense_params_hint": approx_params(
                hidden_size, layers, intermediate
            ),
        },
        "attention": {
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "gqa_ratio": gqa_ratio(heads, kv_heads),
            "sliding_window": config.get("sliding_window"),
            "rope_theta": config.get("rope_theta"),
        },
        "moe": {
            "is_moe": is_moe_config(config),
            "num_experts": moe_experts,
            "top_k": moe_top_k,
            "moe_intermediate_size": first_present(
                config, "moe_intermediate_size", "moe_ffn_hidden_size"
            ),
            "shared_experts": first_present(
                config, "n_shared_experts", "num_shared_experts"
            ),
        },
        "components": {
            "hidden_act": config.get("hidden_act") or config.get("activation_function"),
            "norm": infer_norm(config),
            "tie_word_embeddings": config.get("tie_word_embeddings"),
        },
        "context": {"max_position_embeddings": context},
        "quantization": quant_signature(config, quant_config),
        "notes": notes,
    }


def approx_params(hidden: Any, layers: Any, intermediate: Any) -> float | None:
    h, l, i = number(hidden), number(layers), number(intermediate)
    if h is None or l is None:
        return None
    # Rough decoder block order-of-magnitude hint, not a parameter-count source of truth.
    ffn = 2 * h * (i if i is not None else 4 * h)
    attn = 4 * h * h
    return float(l * (ffn + attn))


def gqa_ratio(heads: Any, kv_heads: Any) -> float | None:
    h, kv = number(heads), number(kv_heads)
    if h is None or kv is None or kv == 0:
        return None
    return h / kv


def infer_norm(config: dict[str, Any]) -> str | None:
    text = json.dumps(config, ensure_ascii=False).lower()
    if "rms" in text:
        return "rms_norm"
    if "layernorm" in text or "layer_norm" in text:
        return "layer_norm"
    return None


def numeric_similarity(a: Any, b: Any) -> float | None:
    x, y = number(a), number(b)
    if x is None or y is None:
        return None
    if x == y:
        return 1.0
    scale = max(abs(x), abs(y), 1.0)
    return max(0.0, 1.0 - abs(x - y) / scale)


def exact_similarity(a: Any, b: Any) -> float | None:
    if a is None or b is None or a == "" or b == "":
        return None
    return 1.0 if a == b else 0.0


def average(values: list[float | None], default: float = 0.5) -> float:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return sum(clean) / len(clean) if clean else default


def weighted_average(parts: dict[str, float], weights: dict[str, Any]) -> float:
    total = 0.0
    denom = 0.0
    for key, value in parts.items():
        weight = float(weights.get(key, DEFAULT_WEIGHTS.get(key, 0.0)) or 0.0)
        total += value * weight
        denom += weight
    return total / denom if denom else 0.0


def comparison_level(params: dict[str, Any]) -> str:
    level = lower(params.get("comparison_level") or params.get("level") or "precise")
    if level in ("simple", "static", "fast"):
        return "simple"
    if level in ("medium", "trace", "profile", "profiling"):
        return "medium"
    return "precise"


def composite_weights_for_level(
    level: str, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    if level == "simple":
        base = SIMPLE_WEIGHTS
    elif level == "medium":
        base = MEDIUM_WEIGHTS
    else:
        base = PRECISE_WEIGHTS
    return {**base, **(overrides or {})}


def explicit_model_id(
    params: dict[str, Any],
    config: dict[str, Any] | None = None,
    fallback: str = "model",
) -> str:
    value = (
        params.get("model_id")
        or params.get("hf_model_id")
        or params.get("huggingface_model_id")
        or params.get("model_name")
        or (config or {}).get("_name_or_path")
        or (config or {}).get("model_id")
        or fallback
    )
    return str(value)


def evidence_requirement_failure(
    *,
    level: str,
    left_id: str | None,
    right_id: str | None,
    left_static: dict[str, Any] | None = None,
    right_static: dict[str, Any] | None = None,
    left_trace: dict[str, Any] | None = None,
    right_trace: dict[str, Any] | None = None,
    left_runtime: dict[str, Any] | None = None,
    right_runtime: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    missing: list[dict[str, str | None]] = []
    if not left_static:
        missing.append(
            {
                "side": "left",
                "model_id": left_id,
                "evidence": "static",
                "tool": "extract_model_static_features",
            }
        )
    if not right_static:
        missing.append(
            {
                "side": "right",
                "model_id": right_id,
                "evidence": "static",
                "tool": "extract_model_static_features",
            }
        )
    if level in ("medium", "precise"):
        if not left_trace:
            missing.append(
                {
                    "side": "left",
                    "model_id": left_id,
                    "evidence": "trace",
                    "tool": "extract_torch_trace_features",
                }
            )
        if not right_trace:
            missing.append(
                {
                    "side": "right",
                    "model_id": right_id,
                    "evidence": "trace",
                    "tool": "extract_torch_trace_features",
                }
            )
    if level == "precise":
        if not left_runtime:
            missing.append(
                {
                    "side": "left",
                    "model_id": left_id,
                    "evidence": "runtime",
                    "tool": "extract_perf_curve_features",
                }
            )
        if not right_runtime:
            missing.append(
                {
                    "side": "right",
                    "model_id": right_id,
                    "evidence": "runtime",
                    "tool": "extract_perf_curve_features",
                }
            )
    if not missing:
        return None
    return {
        "success": False,
        "comparison_level": level,
        "error": "Required modelSim evidence is missing from the database or request payload.",
        "missing_evidence": missing,
        "collection_plan": evidence_collection_plan(missing),
        "storage_policy": {
            "model_id": "Use the HuggingFace model id, e.g. Qwen/Qwen3-32B.",
            "trace": "Store only extracted trace fingerprints and trace_path, not raw trace JSON.",
            "runtime": "Store extracted sweep/curve features so future precise comparisons can skip the sweep.",
        },
    }


def evidence_collection_plan(
    missing: list[dict[str, str | None]],
) -> list[dict[str, Any]]:
    plan = []
    for item in missing:
        evidence = item["evidence"]
        if evidence == "static":
            plan.append(
                {
                    **item,
                    "action": "Read config.json or model_path, then call extract_model_static_features with model_id set to the HuggingFace name.",
                }
            )
        elif evidence == "trace":
            plan.append(
                {
                    **item,
                    "action": "Run one comparable torch profiling workload, then call extract_torch_trace_features. The raw trace stays as an artifact path.",
                }
            )
        elif evidence == "runtime":
            plan.append(
                {
                    **item,
                    "action": "Run a small vllmSweep/ramp for bench_cfg.--max-concurrency with primary values [32, 64, 128, 256], then call extract_perf_curve_features to persist the curve fingerprint. Treat 1/2/4/8/16 as optional smoke or low-latency auxiliary points, not the main precise-similarity curve.",
                    "recommended_parameter": "bench_cfg.--max-concurrency",
                    "recommended_values": [32, 64, 128, 256],
                    "auxiliary_values": [1, 2, 4, 8, 16],
                }
            )
    return plan


def compare_features(
    left: dict[str, Any], right: dict[str, Any], weights: dict[str, Any] | None = None
) -> dict[str, Any]:
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    left_scale = left.get("scale") or {}
    right_scale = right.get("scale") or {}
    left_attention = left.get("attention") or {}
    right_attention = right.get("attention") or {}
    left_moe = left.get("moe") or {}
    right_moe = right.get("moe") or {}
    left_quant = left.get("quantization") or {}
    right_quant = right.get("quantization") or {}
    left_components = left.get("components") or {}
    right_components = right.get("components") or {}

    parts = {
        "architecture": average(
            [
                exact_similarity(
                    left.get("architecture_class"), right.get("architecture_class")
                ),
                exact_similarity(left.get("model_type"), right.get("model_type")),
            ],
            default=0.0,
        ),
        "scale": average(
            [
                numeric_similarity(
                    left_scale.get("hidden_size"), right_scale.get("hidden_size")
                ),
                numeric_similarity(
                    left_scale.get("num_hidden_layers"),
                    right_scale.get("num_hidden_layers"),
                ),
                numeric_similarity(
                    left_scale.get("intermediate_size"),
                    right_scale.get("intermediate_size"),
                ),
                numeric_similarity(
                    left_scale.get("approx_dense_params_hint"),
                    right_scale.get("approx_dense_params_hint"),
                ),
            ]
        ),
        "attention": average(
            [
                numeric_similarity(
                    left_attention.get("num_attention_heads"),
                    right_attention.get("num_attention_heads"),
                ),
                numeric_similarity(
                    left_attention.get("num_key_value_heads"),
                    right_attention.get("num_key_value_heads"),
                ),
                numeric_similarity(
                    left_attention.get("gqa_ratio"), right_attention.get("gqa_ratio")
                ),
            ]
        ),
        "moe": moe_similarity(left_moe, right_moe),
        "quantization": average(
            [
                exact_similarity(
                    left_quant.get("torch_dtype"), right_quant.get("torch_dtype")
                ),
                exact_similarity(
                    left_quant.get("quant_method"), right_quant.get("quant_method")
                ),
                numeric_similarity(left_quant.get("bits"), right_quant.get("bits")),
            ],
            default=0.5,
        ),
        "context": average(
            [
                numeric_similarity(
                    (left.get("context") or {}).get("max_position_embeddings"),
                    (right.get("context") or {}).get("max_position_embeddings"),
                )
            ]
        ),
        "components": average(
            [
                exact_similarity(
                    left_components.get("hidden_act"),
                    right_components.get("hidden_act"),
                ),
                exact_similarity(
                    left_components.get("norm"), right_components.get("norm")
                ),
            ]
        ),
    }
    score = weighted_average(parts, weights)
    return {
        "similarity_score": round(score, 4),
        "tier": reuse_tier(score),
        "reuse_policy": reuse_policy(score),
        "dimension_scores": {key: round(value, 4) for key, value in parts.items()},
        "matched_features": matched_features(left, right),
        "mismatched_features": mismatched_features(left, right),
    }


def distribution_similarity(left: dict[str, Any], right: dict[str, Any]) -> float:
    keys = set(left.keys()) | set(right.keys())
    if not keys:
        return 0.5
    distance = 0.0
    for key in keys:
        distance += abs(float(left.get(key) or 0.0) - float(right.get(key) or 0.0))
    return max(0.0, 1.0 - distance / 2.0)


def top_ops_similarity(
    left_ops: list[dict[str, Any]], right_ops: list[dict[str, Any]]
) -> float:
    left_map = {
        str(item.get("name")): float(item.get("duration_ratio") or 0.0)
        for item in left_ops
    }
    right_map = {
        str(item.get("name")): float(item.get("duration_ratio") or 0.0)
        for item in right_ops
    }
    if not left_map or not right_map:
        return 0.5
    shared = set(left_map) & set(right_map)
    shared_score = sum(min(left_map[name], right_map[name]) for name in shared)
    group_left: dict[str, float] = {}
    group_right: dict[str, float] = {}
    for item in left_ops:
        group_left[item.get("group") or "other"] = group_left.get(
            item.get("group") or "other", 0.0
        ) + float(item.get("duration_ratio") or 0.0)
    for item in right_ops:
        group_right[item.get("group") or "other"] = group_right.get(
            item.get("group") or "other", 0.0
        ) + float(item.get("duration_ratio") or 0.0)
    return average(
        [shared_score, distribution_similarity(group_left, group_right)], default=0.5
    )


def trace_similarity(
    left: dict[str, Any] | None, right: dict[str, Any] | None
) -> dict[str, Any] | None:
    if not left or not right:
        return None
    group_score = distribution_similarity(
        left.get("group_mix") or {}, right.get("group_mix") or {}
    )
    op_score = top_ops_similarity(left.get("top_ops") or [], right.get("top_ops") or [])
    workload_score = average(
        [
            numeric_similarity(
                (left.get("workload") or {}).get(key),
                (right.get("workload") or {}).get(key),
            )
            for key in ("input_len", "output_len", "max_concurrency", "request_rate")
        ],
        default=0.8,
    )
    score = average([group_score, op_score, workload_score], default=0.5)
    return {
        "similarity_score": round(score, 4),
        "dimension_scores": {
            "group_mix": round(group_score, 4),
            "top_ops": round(op_score, 4),
            "workload": round(workload_score, 4),
        },
        "left_top_groups": list((left.get("group_mix") or {}).keys())[:6],
        "right_top_groups": list((right.get("group_mix") or {}).keys())[:6],
    }


def graph_similarity(
    left: dict[str, Any] | None, right: dict[str, Any] | None
) -> dict[str, Any] | None:
    if not left or not right:
        return None
    op_mix_score = distribution_similarity(
        left.get("op_mix") or {}, right.get("op_mix") or {}
    )
    op_count_score = distribution_similarity(
        left.get("op_count_mix") or {}, right.get("op_count_mix") or {}
    )
    intensity_score = numeric_similarity(
        left.get("arithmetic_intensity"), right.get("arithmetic_intensity")
    )
    bound_score = exact_similarity(
        left.get("memory_or_compute_bound"), right.get("memory_or_compute_bound")
    )
    comm_score = distribution_similarity(
        left.get("communication_pattern") or {},
        right.get("communication_pattern") or {},
    )
    left_cf = left.get("control_flow") or {}
    right_cf = right.get("control_flow") or {}
    control_score = average(
        [
            numeric_similarity(
                left_cf.get("dynamic_shape_ratio"), right_cf.get("dynamic_shape_ratio")
            ),
            exact_similarity(
                left_cf.get("has_dynamic_shape"), right_cf.get("has_dynamic_shape")
            ),
            exact_similarity(
                left_cf.get("has_conditionals"), right_cf.get("has_conditionals")
            ),
        ],
        default=0.7,
    )
    score = weighted_average(
        {
            "op_mix": op_mix_score,
            "op_count": op_count_score,
            "intensity": intensity_score if intensity_score is not None else 0.5,
            "bound": bound_score if bound_score is not None else 0.5,
            "communication": comm_score,
            "control_flow": control_score,
        },
        {
            "op_mix": 0.35,
            "op_count": 0.10,
            "intensity": 0.20,
            "bound": 0.10,
            "communication": 0.15,
            "control_flow": 0.10,
        },
    )
    return {
        "similarity_score": round(score, 4),
        "dimension_scores": {
            "op_mix": round(op_mix_score, 4),
            "op_count": round(op_count_score, 4),
            "intensity": round(
                intensity_score if intensity_score is not None else 0.5, 4
            ),
            "bound": round(bound_score if bound_score is not None else 0.5, 4),
            "communication": round(comm_score, 4),
            "control_flow": round(control_score, 4),
        },
        "left_bound": left.get("memory_or_compute_bound"),
        "right_bound": right.get("memory_or_compute_bound"),
        "left_top_groups": list((left.get("op_mix") or {}).keys())[:6],
        "right_top_groups": list((right.get("op_mix") or {}).keys())[:6],
    }


def curve_similarity(
    left: dict[str, Any] | None, right: dict[str, Any] | None
) -> dict[str, Any] | None:
    if not left or not right:
        return None
    if left.get("parameter") != right.get("parameter") or left.get(
        "metric"
    ) != right.get("metric"):
        param_metric_score = 0.0
    else:
        param_metric_score = 1.0
    knee_score = numeric_similarity(
        left.get("knee_param_value"), right.get("knee_param_value")
    )
    best_score = numeric_similarity(
        left.get("best_param_value"), right.get("best_param_value")
    )
    peak_score = numeric_similarity(
        left.get("best_metric_value"), right.get("best_metric_value")
    )
    curve_shape_score = curve_points_similarity(
        left.get("points") or [], right.get("points") or []
    )
    score = weighted_average(
        {
            "param_metric": param_metric_score,
            "knee": knee_score if knee_score is not None else 0.5,
            "best": best_score if best_score is not None else 0.5,
            "peak": peak_score if peak_score is not None else 0.5,
            "shape": curve_shape_score,
        },
        {"param_metric": 0.2, "knee": 0.3, "best": 0.2, "peak": 0.1, "shape": 0.2},
    )
    return {
        "similarity_score": round(score, 4),
        "dimension_scores": {
            "param_metric": round(param_metric_score, 4),
            "knee": round(knee_score if knee_score is not None else 0.5, 4),
            "best": round(best_score if best_score is not None else 0.5, 4),
            "peak": round(peak_score if peak_score is not None else 0.5, 4),
            "shape": round(curve_shape_score, 4),
        },
        "left_knee": left.get("knee_param_value"),
        "right_knee": right.get("knee_param_value"),
        "left_best": left.get("best_param_value"),
        "right_best": right.get("best_param_value"),
    }


def curve_points_similarity(
    left_points: list[dict[str, Any]], right_points: list[dict[str, Any]]
) -> float:
    if not left_points or not right_points:
        return 0.5
    limit = min(len(left_points), len(right_points), 12)
    if limit <= 0:
        return 0.5
    left_sample = resample_metric_series(left_points, limit)
    right_sample = resample_metric_series(right_points, limit)
    return average(
        [
            numeric_similarity(a, b)
            for a, b in zip(left_sample, right_sample, strict=False)
        ],
        default=0.5,
    )


def resample_metric_series(points: list[dict[str, Any]], limit: int) -> list[float]:
    if len(points) <= limit:
        values = [float(point.get("metric_value") or 0.0) for point in points]
    else:
        values = []
        for idx in range(limit):
            src_idx = round(idx * (len(points) - 1) / max(limit - 1, 1))
            values.append(float(points[src_idx].get("metric_value") or 0.0))
    max_abs = max([abs(value) for value in values] + [1.0])
    return [value / max_abs for value in values]


def compare_composite(
    left_static: dict[str, Any] | None,
    right_static: dict[str, Any] | None,
    *,
    left_graph: dict[str, Any] | None = None,
    right_graph: dict[str, Any] | None = None,
    left_trace: dict[str, Any] | None = None,
    right_trace: dict[str, Any] | None = None,
    left_runtime: dict[str, Any] | None = None,
    right_runtime: dict[str, Any] | None = None,
    weights: dict[str, Any] | None = None,
    static_weights: dict[str, Any] | None = None,
) -> dict[str, Any]:
    weights = {**PRECISE_WEIGHTS, **(weights or {})}
    components: dict[str, dict[str, Any]] = {}
    if left_static and right_static:
        components["static"] = compare_features(
            left_static, right_static, static_weights or {}
        )
    graph = graph_similarity(left_graph, right_graph)
    if graph:
        components["graph"] = graph
    trace = trace_similarity(left_trace, right_trace)
    if trace:
        components["trace"] = trace
    runtime = curve_similarity(left_runtime, right_runtime)
    if runtime:
        components["runtime"] = runtime
    scores = {key: value["similarity_score"] for key, value in components.items()}
    score = weighted_average(scores, weights)
    return {
        "similarity_score": round(score, 4),
        "tier": reuse_tier(score),
        "reuse_policy": reuse_policy(score),
        "component_scores": {key: round(value, 4) for key, value in scores.items()},
        "component_weights": {key: weights.get(key) for key in scores},
        "components": components,
        "evidence_used": sorted(components.keys()),
        "evidence_missing": [
            key
            for key in ("static", "graph", "trace", "runtime")
            if float(weights.get(key, 0.0) or 0.0) > 0.0 and key not in components
        ],
    }


def moe_similarity(left: dict[str, Any], right: dict[str, Any]) -> float:
    if bool(left.get("is_moe")) != bool(right.get("is_moe")):
        return 0.0
    if not left.get("is_moe") and not right.get("is_moe"):
        return 1.0
    return average(
        [
            numeric_similarity(left.get("num_experts"), right.get("num_experts")),
            numeric_similarity(left.get("top_k"), right.get("top_k")),
            numeric_similarity(
                left.get("moe_intermediate_size"), right.get("moe_intermediate_size")
            ),
            numeric_similarity(left.get("shared_experts"), right.get("shared_experts")),
        ]
    )


def reuse_tier(score: float) -> str:
    if score >= 0.8:
        return "highly_reusable"
    if score >= 0.5:
        return "partially_reusable"
    return "not_recommended"


def reuse_policy(score: float) -> str:
    if score >= 0.8:
        return "Inherit tuning direction and seed configs, then validate with a small local sweep."
    if score >= 0.5:
        return "Reuse optimization method and sweep ranges, but rescan core serving parameters."
    return "Do not reuse parameters directly; run the full optimization workflow."


def matched_features(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    items: list[str] = []
    for key in ("architecture_class", "model_type"):
        if left.get(key) and left.get(key) == right.get(key):
            items.append(f"{key}: {left.get(key)}")
    for group, keys in {
        "components": ("hidden_act", "norm"),
        "quantization": ("torch_dtype", "quant_method"),
    }.items():
        for key in keys:
            if (left.get(group) or {}).get(key) and (left.get(group) or {}).get(
                key
            ) == (right.get(group) or {}).get(key):
                items.append(f"{group}.{key}: {(left.get(group) or {}).get(key)}")
    if (left.get("moe") or {}).get("is_moe") and (right.get("moe") or {}).get("is_moe"):
        items.append("both MoE")
    return items[:12]


def mismatched_features(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    items: list[str] = []
    checks = [
        (
            "architecture_class",
            left.get("architecture_class"),
            right.get("architecture_class"),
        ),
        ("model_type", left.get("model_type"), right.get("model_type")),
        (
            "quant_method",
            (left.get("quantization") or {}).get("quant_method"),
            (right.get("quantization") or {}).get("quant_method"),
        ),
        (
            "torch_dtype",
            (left.get("quantization") or {}).get("torch_dtype"),
            (right.get("quantization") or {}).get("torch_dtype"),
        ),
        (
            "is_moe",
            (left.get("moe") or {}).get("is_moe"),
            (right.get("moe") or {}).get("is_moe"),
        ),
    ]
    for name, a, b in checks:
        if a is not None and b is not None and a != b:
            items.append(f"{name}: {a} vs {b}")
    return items[:12]


def extract_model_static_features(params: dict[str, Any], **kwargs) -> str:
    del kwargs
    config, quant_config, warnings = maybe_load_config(params)
    if not config:
        return json_dumps(
            {
                "success": False,
                "error": "Provide config, config_path, or model_path containing config.json.",
            }
        )
    model_id = explicit_model_id(
        params, config, fallback=config.get("model_type") or "model"
    )
    features = extract_features(
        str(model_id), config, quant_config, params.get("notes") or ""
    )
    now = utc_now()
    persist = params.get("persist", True) is not False
    if persist:
        with connect_db() as conn:
            conn.execute(
                """
                insert into models(model_id, features_json, config_json, quant_json, notes, created_at, updated_at)
                values(?, ?, ?, ?, ?, ?, ?)
                on conflict(model_id) do update set
                  features_json=excluded.features_json,
                  config_json=excluded.config_json,
                  quant_json=excluded.quant_json,
                  notes=excluded.notes,
                  updated_at=excluded.updated_at
                """,
                (
                    str(model_id),
                    json.dumps(features, ensure_ascii=False),
                    json.dumps(config, ensure_ascii=False),
                    json.dumps(quant_config, ensure_ascii=False),
                    params.get("notes") or "",
                    now,
                    now,
                ),
            )
    return json_dumps(
        {
            "success": True,
            "model_id": str(model_id),
            "features": features,
            "persisted": persist,
            "warnings": warnings,
            "db_path": str(db_path()) if persist else None,
        }
    )


def load_model_features(
    conn: sqlite3.Connection, model_id: str | None
) -> dict[str, Any] | None:
    if not model_id:
        return None
    row = conn.execute(
        "select features_json from models where model_id = ?", (model_id,)
    ).fetchone()
    return json.loads(row["features_json"]) if row else None


def load_latest_trace_features(
    conn: sqlite3.Connection, model_id: str | None
) -> dict[str, Any] | None:
    if not model_id:
        return None
    row = conn.execute(
        "select features_json from trace_features where model_id = ? order by updated_at desc limit 1",
        (model_id,),
    ).fetchone()
    return json.loads(row["features_json"]) if row else None


def load_latest_graph_features(
    conn: sqlite3.Connection, model_id: str | None
) -> dict[str, Any] | None:
    if not model_id:
        return None
    row = conn.execute(
        "select features_json from graph_features where model_id = ? order by updated_at desc limit 1",
        (model_id,),
    ).fetchone()
    return json.loads(row["features_json"]) if row else None


def load_latest_curve_features(
    conn: sqlite3.Connection, model_id: str | None
) -> dict[str, Any] | None:
    if not model_id:
        return None
    row = conn.execute(
        "select features_json from curve_features where model_id = ? order by updated_at desc limit 1",
        (model_id,),
    ).fetchone()
    return json.loads(row["features_json"]) if row else None


def extract_graph_features(params: dict[str, Any], **kwargs) -> str:
    del kwargs
    model_id = (
        params.get("model_id")
        or params.get("hf_model_id")
        or params.get("huggingface_model_id")
        or params.get("model_name")
    )
    config: dict[str, Any] = {}
    quant_config: dict[str, Any] = {}
    warnings: list[str] = []
    if params.get("config") or params.get("config_path") or params.get("model_path"):
        try:
            config, quant_config, warnings = maybe_load_config(params)
        except Exception as exc:
            return json_dumps(
                {"success": False, "error": f"Failed to load config: {exc}"}
            )
    operators = params.get("operators")
    graph_path = params.get("graph_path")
    if operators is None and graph_path:
        try:
            graph_payload = json.loads(read_text_path(graph_path))
        except Exception as exc:
            return json_dumps(
                {"success": False, "error": f"Failed to read graph_path: {exc}"}
            )
        if isinstance(graph_payload, dict):
            operators = (
                graph_payload.get("operators")
                or graph_payload.get("nodes")
                or graph_payload.get("ops")
            )
            if not config and isinstance(graph_payload.get("config"), dict):
                config = graph_payload["config"]
            if not model_id:
                model_id = graph_payload.get("model_id")
        elif isinstance(graph_payload, list):
            operators = graph_payload
    if not isinstance(operators, list):
        operators = []
    if not operators and not config:
        return json_dumps(
            {
                "success": False,
                "error": "Provide operators, graph_path, config, config_path, or model_path.",
            }
        )
    if not model_id:
        model_id = explicit_model_id(
            params, config, fallback=config.get("model_type") or "model"
        )
    features = extract_graph_fingerprint(
        model_id=str(model_id),
        operators=[item for item in operators if isinstance(item, dict)],
        config=config,
        quant_config=quant_config,
        communication=params.get("communication") or {},
        control_flow=params.get("control_flow") or {},
    )
    graph_id = params.get("graph_id") or stable_id(
        "graph", {"model_id": model_id, "features": features, "graph_path": graph_path}
    )
    now = utc_now()
    with connect_db() as conn:
        conn.execute(
            """
            insert into graph_features(graph_id, model_id, features_json, source_path, notes, created_at, updated_at)
            values(?, ?, ?, ?, ?, ?, ?)
            on conflict(graph_id) do update set
              model_id=excluded.model_id,
              features_json=excluded.features_json,
              source_path=excluded.source_path,
              notes=excluded.notes,
              updated_at=excluded.updated_at
            """,
            (
                graph_id,
                str(model_id),
                json.dumps(features, ensure_ascii=False),
                str(graph_path or ""),
                params.get("notes") or "",
                now,
                now,
            ),
        )
    return json_dumps(
        {
            "success": True,
            "graph_id": graph_id,
            "model_id": str(model_id),
            "features": features,
            "warnings": warnings,
            "db_path": str(db_path()),
        }
    )


def extract_torch_trace_features(params: dict[str, Any], **kwargs) -> str:
    del kwargs
    trace_path = params.get("trace_path")
    if not trace_path:
        return json_dumps({"success": False, "error": "trace_path is required"})
    model_id = explicit_model_id(params, None, fallback="")
    if not model_id:
        return json_dumps(
            {
                "success": False,
                "error": "model_id is required for trace features. Use the HuggingFace id, e.g. Qwen/Qwen3-32B.",
            }
        )
    workload = params.get("workload") or {}
    try:
        trace = read_trace_json(trace_path)
        features = extract_trace_fingerprint(
            trace,
            top_k=int(params.get("top_k") or 20),
            workload=workload,
            model_id=model_id,
        )
    except Exception as exc:
        return json_dumps(
            {"success": False, "error": f"Failed to extract trace features: {exc}"}
        )
    trace_id = params.get("trace_id") or stable_id(
        "trace", {"model_id": model_id, "trace_path": trace_path, "features": features}
    )
    now = utc_now()
    with connect_db() as conn:
        conn.execute(
            """
            insert into trace_features(trace_id, model_id, workload_json, features_json, trace_path, notes, created_at, updated_at)
            values(?, ?, ?, ?, ?, ?, ?, ?)
            on conflict(trace_id) do update set
              model_id=excluded.model_id,
              workload_json=excluded.workload_json,
              features_json=excluded.features_json,
              trace_path=excluded.trace_path,
              notes=excluded.notes,
              updated_at=excluded.updated_at
            """,
            (
                trace_id,
                model_id,
                json.dumps(workload, ensure_ascii=False),
                json.dumps(features, ensure_ascii=False),
                str(trace_path),
                params.get("notes") or "",
                now,
                now,
            ),
        )
    return json_dumps(
        {
            "success": True,
            "trace_id": trace_id,
            "model_id": model_id,
            "features": features,
            "db_path": str(db_path()),
        }
    )


def extract_perf_curve_features(params: dict[str, Any], **kwargs) -> str:
    del kwargs
    rows = params.get("rows")
    source_path = params.get("source_path") or params.get("result_path")
    if rows is None and source_path:
        try:
            rows = read_table_rows(source_path)
        except Exception as exc:
            return json_dumps(
                {"success": False, "error": f"Failed to read result rows: {exc}"}
            )
    if not isinstance(rows, list):
        return json_dumps(
            {"success": False, "error": "Provide rows or source_path/result_path."}
        )
    parameter = params.get("parameter") or params.get("param")
    metric = params.get("metric") or "output_token_throughput"
    if not parameter:
        return json_dumps(
            {
                "success": False,
                "error": "parameter is required, e.g. serve_cfg.--max-num-batched-tokens",
            }
        )
    model_id = explicit_model_id(params, None, fallback="")
    if not model_id:
        return json_dumps(
            {
                "success": False,
                "error": "model_id is required for runtime curve features. Use the HuggingFace id, e.g. Qwen/Qwen3-32B.",
            }
        )
    features = extract_curve_fingerprint(
        [row for row in rows if isinstance(row, dict)],
        parameter=parameter,
        metric=metric,
        objective=params.get("objective") or "maximize",
        workload=params.get("workload") or {},
        model_id=model_id,
        knee_min_relative_gain=float(params.get("knee_min_relative_gain") or 0.03),
    )
    curve_id = params.get("curve_id") or stable_id(
        "curve",
        {
            "model_id": model_id,
            "parameter": parameter,
            "metric": metric,
            "features": features,
        },
    )
    now = utc_now()
    with connect_db() as conn:
        conn.execute(
            """
            insert into curve_features(curve_id, model_id, workload_json, features_json, source_path, notes, created_at, updated_at)
            values(?, ?, ?, ?, ?, ?, ?, ?)
            on conflict(curve_id) do update set
              model_id=excluded.model_id,
              workload_json=excluded.workload_json,
              features_json=excluded.features_json,
              source_path=excluded.source_path,
              notes=excluded.notes,
              updated_at=excluded.updated_at
            """,
            (
                curve_id,
                model_id,
                json.dumps(params.get("workload") or {}, ensure_ascii=False),
                json.dumps(features, ensure_ascii=False),
                str(source_path or ""),
                params.get("notes") or "",
                now,
                now,
            ),
        )
    return json_dumps(
        {
            "success": True,
            "curve_id": curve_id,
            "model_id": model_id,
            "features": features,
            "db_path": str(db_path()),
        }
    )


def compare_model_sim(params: dict[str, Any], **kwargs) -> str:
    del kwargs
    level = comparison_level(params)
    weights = composite_weights_for_level(level, params.get("weights") or {})
    use_graph = float(weights.get("graph", 0.0) or 0.0) > 0.0
    with connect_db() as conn:
        left = params.get("left_features") or load_model_features(
            conn, params.get("left_model_id")
        )
        right = params.get("right_features") or load_model_features(
            conn, params.get("right_model_id")
        )
        left_graph = (
            None
            if not use_graph
            else params.get("left_graph_features")
            or load_latest_graph_features(conn, params.get("left_model_id"))
        )
        right_graph = (
            None
            if not use_graph
            else params.get("right_graph_features")
            or load_latest_graph_features(conn, params.get("right_model_id"))
        )
        left_trace = (
            None
            if level == "simple"
            else params.get("left_trace_features")
            or load_latest_trace_features(conn, params.get("left_model_id"))
        )
        right_trace = (
            None
            if level == "simple"
            else params.get("right_trace_features")
            or load_latest_trace_features(conn, params.get("right_model_id"))
        )
        left_runtime = (
            None
            if level in ("simple", "medium")
            else params.get("left_runtime_features")
            or params.get("left_curve_features")
            or load_latest_curve_features(conn, params.get("left_model_id"))
        )
        right_runtime = (
            None
            if level in ("simple", "medium")
            else params.get("right_runtime_features")
            or params.get("right_curve_features")
            or load_latest_curve_features(conn, params.get("right_model_id"))
        )
        left_id = (left or left_graph or left_trace or left_runtime or {}).get(
            "model_id"
        ) or params.get("left_model_id")
        right_id = (right or right_graph or right_trace or right_runtime or {}).get(
            "model_id"
        ) or params.get("right_model_id")
        missing = evidence_requirement_failure(
            level=level,
            left_id=left_id,
            right_id=right_id,
            left_static=left,
            right_static=right,
            left_trace=left_trace,
            right_trace=right_trace,
            left_runtime=left_runtime,
            right_runtime=right_runtime,
        )
        if missing:
            return json_dumps(missing)
        result = compare_composite(
            left,
            right,
            left_graph=left_graph,
            right_graph=right_graph,
            left_trace=left_trace,
            right_trace=right_trace,
            left_runtime=left_runtime,
            right_runtime=right_runtime,
            weights=weights,
            static_weights=params.get("static_weights") or {},
        )
        result.update(
            {
                "success": True,
                "comparison_level": level,
                "left_model_id": left_id,
                "right_model_id": right_id,
            }
        )
        if level != "simple":
            cache_id = stable_id(
                "sim",
                {"left": left_id, "right": right_id, "level": level, "result": result},
            )
            conn.execute(
                "insert or replace into similarity_results(id, left_model_id, right_model_id, score, detail_json, created_at) values(?, ?, ?, ?, ?, ?)",
                (
                    cache_id,
                    left_id,
                    right_id,
                    result["similarity_score"],
                    json.dumps(result, ensure_ascii=False),
                    utc_now(),
                ),
            )
        return json_dumps(result)


def record_optimization_case(params: dict[str, Any], **kwargs) -> str:
    del kwargs
    model_id = explicit_model_id(params, None, fallback="")
    if not model_id:
        return json_dumps({"success": False, "error": "model_id is required"})
    model_features = dict(params.get("model_features") or {})
    if not model_features:
        with connect_db() as conn:
            model_features = load_model_features(conn, model_id) or {}
    if not model_features:
        model_features = {
            "model_id": model_id,
            "notes": "No model features were recorded for this case.",
        }
    graph_features = params.get("graph_features")
    trace_features = params.get("trace_features")
    curve_features = (
        params.get("runtime_features")
        or params.get("curve_features")
        or params.get("perf_curve_features")
    )
    if not graph_features or not trace_features or not curve_features:
        with connect_db() as conn:
            if not graph_features:
                graph_features = load_latest_graph_features(conn, model_id)
            if not trace_features:
                trace_features = load_latest_trace_features(conn, model_id)
            if not curve_features:
                curve_features = load_latest_curve_features(conn, model_id)
    case_payload = {
        "model_id": model_id,
        "before": params.get("before") or {},
        "action": params.get("action") or {},
        "after": params.get("after") or {},
    }
    case_id = params.get("case_id") or stable_id("case", case_payload)
    now = utc_now()
    with connect_db() as conn:
        conn.execute(
            """
            insert into optimization_cases(
              case_id, title, model_id, project_uuid, project_code, experience_ids_json,
              model_features_json, graph_features_json, trace_features_json, curve_features_json,
              before_json, action_json, after_json, artifacts_json,
              notes, created_at, updated_at
            ) values(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            on conflict(case_id) do update set
              title=excluded.title,
              model_id=excluded.model_id,
              project_uuid=excluded.project_uuid,
              project_code=excluded.project_code,
              experience_ids_json=excluded.experience_ids_json,
              model_features_json=excluded.model_features_json,
              graph_features_json=excluded.graph_features_json,
              trace_features_json=excluded.trace_features_json,
              curve_features_json=excluded.curve_features_json,
              before_json=excluded.before_json,
              action_json=excluded.action_json,
              after_json=excluded.after_json,
              artifacts_json=excluded.artifacts_json,
              notes=excluded.notes,
              updated_at=excluded.updated_at
            """,
            (
                case_id,
                params.get("title") or case_id,
                model_id,
                params.get("project_uuid"),
                params.get("project_code"),
                json.dumps(params.get("experience_ids") or [], ensure_ascii=False),
                json.dumps(model_features, ensure_ascii=False),
                json.dumps(graph_features or {}, ensure_ascii=False),
                json.dumps(trace_features or {}, ensure_ascii=False),
                json.dumps(curve_features or {}, ensure_ascii=False),
                json.dumps(params.get("before") or {}, ensure_ascii=False),
                json.dumps(params.get("action") or {}, ensure_ascii=False),
                json.dumps(params.get("after") or {}, ensure_ascii=False),
                json.dumps(params.get("artifacts") or [], ensure_ascii=False),
                params.get("notes") or "",
                now,
                now,
            ),
        )
    return json_dumps(
        {
            "success": True,
            "case_id": case_id,
            "model_id": model_id,
            "db_path": str(db_path()),
        }
    )


def row_to_case(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "case_id": row["case_id"],
        "title": row["title"],
        "model_id": row["model_id"],
        "project_uuid": row["project_uuid"],
        "project_code": row["project_code"],
        "experience_ids": json.loads(row["experience_ids_json"] or "[]"),
        "model_features": json.loads(row["model_features_json"]),
        "graph_features": json.loads(row["graph_features_json"] or "{}"),
        "trace_features": json.loads(row["trace_features_json"] or "{}"),
        "curve_features": json.loads(row["curve_features_json"] or "{}"),
        "before": json.loads(row["before_json"]),
        "action": json.loads(row["action_json"]),
        "after": json.loads(row["after_json"]),
        "artifacts": json.loads(row["artifacts_json"] or "[]"),
        "notes": row["notes"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def get_optimization_case(params: dict[str, Any], **kwargs) -> str:
    del kwargs
    with connect_db() as conn:
        row = conn.execute(
            "select * from optimization_cases where case_id = ?",
            (params.get("case_id"),),
        ).fetchone()
    if not row:
        return json_dumps(
            {"success": False, "error": f"Unknown case_id: {params.get('case_id')}"}
        )
    return json_dumps(
        {"success": True, "case": row_to_case(row), "db_path": str(db_path())}
    )


def workload_similarity(current: dict[str, Any], case: dict[str, Any]) -> float:
    if not current:
        return 1.0
    before = case.get("before") or {}
    candidates = [
        before.get("workload") or {},
        before.get("bench_cfg") or {},
        before.get("request_shape") or {},
    ]
    scores = []
    for candidate in candidates:
        if not candidate:
            continue
        key_scores = []
        for key in (
            "input_len",
            "output_len",
            "random_input_len",
            "random_output_len",
            "max_concurrency",
            "request_rate",
        ):
            key_scores.append(numeric_similarity(current.get(key), candidate.get(key)))
        scores.append(average(key_scores, default=0.5))
    return max(scores) if scores else 0.8


def seed_config_from_case(case: dict[str, Any]) -> dict[str, Any]:
    after = case.get("after") or {}
    action = case.get("action") or {}
    final_params = (
        after.get("final_params") or after.get("serve_cfg") or after.get("config") or {}
    )
    if final_params:
        return final_params
    effective = action.get("effective_changes") or action.get("changed_params") or {}
    return effective if isinstance(effective, dict) else {}


def validation_plan(score: float, case: dict[str, Any]) -> str:
    if score >= 0.8:
        return "Start from the stored final params and run a small cascade sweep around them."
    if score >= 0.5:
        return "Reuse the sweep ranges and optimization direction, but rescan core capacity/concurrency parameters."
    return "Treat as a new model; do not seed production params from this case."


def rank_reusable_cases(params: dict[str, Any], **kwargs) -> str:
    del kwargs
    level = comparison_level(params)
    weights = composite_weights_for_level(level, params.get("weights") or {})
    use_graph = float(weights.get("graph", 0.0) or 0.0) > 0.0
    limit = int(params.get("limit") or 5)
    min_similarity = float(params.get("min_similarity") or 0.0)
    with connect_db() as conn:
        current = params.get("current_features") or load_model_features(
            conn, params.get("current_model_id")
        )
        current_graph = (
            None
            if not use_graph
            else params.get("current_graph_features")
            or load_latest_graph_features(conn, params.get("current_model_id"))
        )
        current_trace = (
            None
            if level == "simple"
            else params.get("current_trace_features")
            or load_latest_trace_features(conn, params.get("current_model_id"))
        )
        current_runtime = (
            None
            if level in ("simple", "medium")
            else params.get("current_runtime_features")
            or params.get("current_curve_features")
            or params.get("current_perf_curve_features")
            or load_latest_curve_features(conn, params.get("current_model_id"))
        )
        current_id = (
            current or current_graph or current_trace or current_runtime or {}
        ).get("model_id") or params.get("current_model_id")
        missing = evidence_requirement_failure(
            level=level,
            left_id=current_id,
            right_id=current_id,
            left_static=current,
            right_static=current,
            left_trace=current_trace,
            right_trace=current_trace,
            left_runtime=current_runtime,
            right_runtime=current_runtime,
        )
        if missing:
            missing["error"] = (
                "Required current-model evidence is missing for modelSim case ranking."
            )
            return json_dumps(missing)
        rows = conn.execute(
            "select * from optimization_cases order by updated_at desc"
        ).fetchall()
    ranked = []
    skipped_cases = 0
    for row in rows:
        case = row_to_case(row)
        if level == "medium" and not case.get("trace_features"):
            skipped_cases += 1
            continue
        if level == "precise" and (
            not case.get("trace_features") or not case.get("curve_features")
        ):
            skipped_cases += 1
            continue
        sim = compare_composite(
            current,
            case.get("model_features") or {},
            left_graph=current_graph,
            right_graph=case.get("graph_features") or None,
            left_trace=current_trace,
            right_trace=case.get("trace_features") or None,
            left_runtime=current_runtime,
            right_runtime=case.get("curve_features") or None,
            weights=weights,
            static_weights=params.get("static_weights") or {},
        )
        workload_score = workload_similarity(params.get("workload") or {}, case)
        combined = round(sim["similarity_score"] * 0.9 + workload_score * 0.1, 4)
        if combined < min_similarity:
            continue
        ranked.append(
            {
                "case_id": case["case_id"],
                "title": case.get("title"),
                "model_id": case.get("model_id"),
                "similarity_score": combined,
                "model_sim_score": sim["similarity_score"],
                "workload_similarity_score": round(workload_score, 4),
                "tier": reuse_tier(combined),
                "reuse_policy": reuse_policy(combined),
                "recommended_seed_params": seed_config_from_case(case),
                "validation_plan": validation_plan(combined, case),
                "component_scores": sim["component_scores"],
                "component_weights": sim["component_weights"],
                "evidence_used": sim["evidence_used"],
                "evidence_missing": sim["evidence_missing"],
                "static_dimension_scores": (sim.get("components") or {})
                .get("static", {})
                .get("dimension_scores", {}),
                "matched_features": (sim.get("components") or {})
                .get("static", {})
                .get("matched_features", []),
                "mismatched_features": (sim.get("components") or {})
                .get("static", {})
                .get("mismatched_features", []),
                "project_code": case.get("project_code"),
                "experience_ids": case.get("experience_ids") or [],
            }
        )
    ranked.sort(key=lambda item: item["similarity_score"], reverse=True)
    return json_dumps(
        {
            "success": True,
            "comparison_level": level,
            "top_cases": ranked[:limit],
            "case_count": len(ranked),
            "skipped_cases_missing_evidence": skipped_cases,
            "db_path": str(db_path()),
        }
    )


def get_model_sim_example_config(params: dict[str, Any] | None = None, **kwargs) -> str:
    del params, kwargs
    return json_dumps(
        {
            "success": True,
            "extract_model_static_features": {
                "model_id": "Qwen3-30B-A3B-FP8",
                "model_path": "/models/Qwen3-30B-A3B-FP8",
                "persist": True,
            },
            "extract_graph_features": {
                "model_id": "Qwen3-30B-A3B-FP8",
                "model_path": "/models/Qwen3-30B-A3B-FP8",
                "communication": {"all_to_all": 1, "all_reduce": 1},
                "control_flow": {"has_dynamic_shape": True, "has_conditionals": True},
            },
            "extract_torch_trace_features": {
                "model_id": "Qwen3-30B-A3B-FP8",
                "trace_path": "/path/to/torch_profiler.pt.trace.json.gz",
                "workload": {
                    "input_len": 2048,
                    "output_len": 128,
                    "max_concurrency": 32,
                },
                "top_k": 20,
            },
            "extract_perf_curve_features": {
                "model_id": "Qwen3-30B-A3B-FP8",
                "source_path": "/path/to/vllm_sweep_results.json",
                "parameter": "serve_cfg.--max-num-batched-tokens",
                "metric": "output_token_throughput",
                "objective": "maximize",
                "workload": {
                    "input_len": 2048,
                    "output_len": 128,
                    "max_concurrency": 32,
                },
            },
            "compare_model_sim": {
                "comparison_level": "precise",
                "left_model_id": "current-model",
                "right_model_id": "prior-model",
                "weights": {"static": 0.10, "trace": 0.30, "runtime": 0.60},
            },
            "record_optimization_case": {
                "title": "Qwen3 MoE FP8 vLLM TP2 serving tuning",
                "model_id": "Qwen3-30B-A3B-FP8",
                "before": {
                    "hardware": {"gpu": "MI300X", "gpu_count": 2},
                    "framework": {"vllm_version": "0.x", "backend": "ROCm"},
                    "workload": {
                        "input_len": 2048,
                        "output_len": 128,
                        "max_concurrency": 32,
                    },
                    "serve_cfg": {"--gpu-memory-utilization": 0.9},
                    "metrics": {"output_token_throughput": 0, "p99_ttft_ms": None},
                },
                "action": {
                    "sweep_space": [
                        "--max-num-batched-tokens",
                        "--max-num-seqs",
                        "--enable-chunked-prefill",
                    ],
                    "effective_changes": {},
                    "ineffective_changes": [],
                },
                "after": {
                    "final_params": {},
                    "metrics": {},
                    "improvement": {},
                    "validation_scope": {"workloads": [], "shapes": [], "dtypes": []},
                },
                "artifacts": [],
            },
            "rank_reusable_cases": {
                "comparison_level": "precise",
                "current_model_id": "new-model",
                "workload": {
                    "input_len": 2048,
                    "output_len": 128,
                    "max_concurrency": 32,
                },
                "limit": 5,
                "weights": {"static": 0.10, "trace": 0.30, "runtime": 0.60},
            },
        }
    )
