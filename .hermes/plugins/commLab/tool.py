from __future__ import annotations

import csv
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from vaoforce_common import vaoforce_workspace
from vaoforce_common.docker_runtime import get_docker_client

COLLECTIVE_KEYWORDS = (
    "all_reduce",
    "all-reduce",
    "allreduce",
    "all_gather",
    "all-gather",
    "allgather",
    "reduce_scatter",
    "reduce-scatter",
    "reducescatter",
    "all_to_all",
    "all-to-all",
    "alltoall",
    "broadcast",
    "send",
    "recv",
)

NUMERIC_HINTS = (
    "duration",
    "latency",
    "time",
    "elapsed",
    "ms",
    "us",
    "bandwidth",
    "gb/s",
    "gbs",
    "bytes",
    "size",
    "count",
    "rank",
)


def json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def now_ts() -> float:
    return time.time()


def default_output_root(kind: str) -> Path:
    path = Path(vaoforce_workspace()) / "commLab" / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


def validate_confirmation(params: dict[str, Any], action: str) -> str | None:
    if params.get("confirmed") is not True:
        return json_dumps(
            {
                "success": False,
                "error": f"Refusing to {action} before explicit user confirmation.",
            }
        )
    if not params.get("confirmation_summary"):
        return json_dumps(
            {
                "success": False,
                "error": "Missing confirmation_summary for confirmed commLab action.",
            }
        )
    return None


def safe_name(value: str | None, fallback: str) -> str:
    raw = (value or fallback).strip()
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).strip("-._")
    return clean or fallback


def run_command(
    command: str,
    *,
    container_name: str | None = None,
    timeout_s: int = 120,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    if container_name:
        merged = ""
        if env:
            merged = " ".join(
                f"export {key}={shlex.quote(str(value))};"
                for key, value in env.items()
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(key))
            )
        command = f"{merged} {command}" if merged else command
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

    full_env = os.environ.copy()
    if env:
        full_env.update({str(k): str(v) for k, v in env.items()})
    completed = subprocess.run(
        ["bash", "-lc", command],
        text=True,
        capture_output=True,
        timeout=timeout_s,
        env=full_env,
    )
    return {
        "exit_code": completed.returncode,
        "output": completed.stdout + completed.stderr,
    }


def try_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            return float(value)
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    match = re.search(r"[-+]?(?:\d+\.\d+|\d+|\.\d+)(?:[eE][-+]?\d+)?", text)
    if not match:
        return None
    try:
        parsed = float(match.group(0))
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def normalize_collective(value: Any) -> str | None:
    text = str(value or "").lower()
    for keyword in COLLECTIVE_KEYWORDS:
        if keyword in text:
            return keyword.replace("-", "_")
    if "nccl" in text or "rccl" in text:
        for name in ("allreduce", "allgather", "reducescatter", "alltoall"):
            if name in text:
                return {
                    "allreduce": "all_reduce",
                    "allgather": "all_gather",
                    "reducescatter": "reduce_scatter",
                    "alltoall": "all_to_all",
                }[name]
    return None


def parse_csv_file(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            with path.open("r", encoding=encoding, errors="replace", newline="") as f:
                sample = f.read(4096)
                f.seek(0)
                dialect = csv.Sniffer().sniff(sample) if sample.strip() else csv.excel
                reader = csv.DictReader(f, dialect=dialect)
                for idx, row in enumerate(reader):
                    item = {
                        str(k or f"column_{i}").strip(): v
                        for i, (k, v) in enumerate(row.items())
                    }
                    item["_source_file"] = str(path)
                    item["_row_index"] = idx
                    rows.append(item)
            return rows, warnings
        except Exception as exc:
            warnings.append(f"{path}: failed CSV parse with {encoding}: {exc}")
            rows = []
    return rows, warnings


def parse_json_file(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        return [], [f"{path}: failed JSON parse: {exc}"]
    rows: list[dict[str, Any]] = []

    def visit(value: Any, location: str = "$") -> None:
        if isinstance(value, list):
            if value and all(isinstance(item, dict) for item in value):
                for idx, item in enumerate(value):
                    row = dict(item)
                    row["_source_file"] = str(path)
                    row["_json_path"] = f"{location}[{idx}]"
                    rows.append(row)
            else:
                for idx, item in enumerate(value):
                    visit(item, f"{location}[{idx}]")
        elif isinstance(value, dict):
            if any(normalize_collective(v) for v in value.values()) or any(
                any(hint in str(k).lower() for hint in NUMERIC_HINTS)
                for k in value.keys()
            ):
                row = dict(value)
                row["_source_file"] = str(path)
                row["_json_path"] = location
                rows.append(row)
            for key, item in value.items():
                if isinstance(item, (dict, list)):
                    visit(item, f"{location}.{key}")

    visit(data)
    if not rows:
        warnings.append(f"{path}: JSON did not contain obvious collective rows")
    return rows, warnings


def parse_jsonl_file(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for idx, line in enumerate(
        path.read_text(encoding="utf-8", errors="replace").splitlines()
    ):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            warnings.append(f"{path}:{idx + 1}: failed JSONL parse: {exc}")
            continue
        if isinstance(value, dict):
            value = dict(value)
            value["_source_file"] = str(path)
            value["_row_index"] = idx
            rows.append(value)
    return rows, warnings


def parse_text_file(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(
        path.read_text(encoding="utf-8", errors="replace").splitlines()
    ):
        collective = normalize_collective(line)
        if not collective:
            continue
        numbers = [float(x) for x in re.findall(r"[-+]?(?:\d+\.\d+|\d+|\.\d+)", line)]
        rows.append(
            {
                "collective": collective,
                "line": line.strip()[:500],
                "numbers": numbers,
                "_source_file": str(path),
                "_row_index": idx,
            }
        )
    return rows, []


def discover_report_files(path: Path, recursive: bool) -> list[Path]:
    if path.is_file():
        return [path]
    patterns = ["*.csv", "*.json", "*.jsonl", "*.md", "*.txt", "*.log"]
    files: list[Path] = []
    iterator = path.rglob if recursive else path.glob
    for pattern in patterns:
        files.extend(p for p in iterator(pattern) if p.is_file())
    return sorted(set(files))


def extract_metric(
    row: dict[str, Any], wanted: tuple[str, ...]
) -> tuple[str | None, float | None]:
    for key, value in row.items():
        lower = str(key).lower()
        if any(name in lower for name in wanted):
            parsed = try_float(value)
            if parsed is not None:
                return str(key), parsed
    return None, None


def row_collective(row: dict[str, Any]) -> str | None:
    preferred_keys = (
        "collective",
        "op",
        "operation",
        "name",
        "kernel",
        "event",
        "trace_name",
    )
    for key in preferred_keys:
        if key in row:
            found = normalize_collective(row.get(key))
            if found:
                return found
    for value in row.values():
        found = normalize_collective(value)
        if found:
            return found
    return None


def score_row(row: dict[str, Any]) -> dict[str, Any] | None:
    collective = row_collective(row)
    if not collective:
        return None
    duration_key, duration = extract_metric(
        row, ("duration", "latency", "elapsed", "time", "self_cuda")
    )
    bandwidth_key, bandwidth = extract_metric(row, ("bandwidth", "gb/s", "gbs"))
    rank_key, rank = extract_metric(row, ("rank",))
    size_key, size = extract_metric(
        row, ("bytes", "size", "numel", "elements", "count")
    )
    score = duration if duration is not None else 0.0
    if duration is None and bandwidth is not None:
        score = -bandwidth
    return {
        "collective": collective,
        "score": score,
        "duration": duration,
        "duration_key": duration_key,
        "bandwidth": bandwidth,
        "bandwidth_key": bandwidth_key,
        "rank": int(rank) if rank is not None and rank.is_integer() else rank,
        "rank_key": rank_key,
        "size": size,
        "size_key": size_key,
        "source_file": row.get("_source_file"),
        "source_index": row.get("_row_index") or row.get("_json_path"),
        "raw": {k: v for k, v in row.items() if not str(k).startswith("_")},
    }


def summarize_rank_skew(scored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in scored:
        if item.get("rank") is None or item.get("duration") is None:
            continue
        key = (str(item.get("collective")), str(item.get("size")))
        grouped.setdefault(key, []).append(item)
    summaries: list[dict[str, Any]] = []
    for (collective, size), items in grouped.items():
        if len(items) < 2:
            continue
        durations = [float(item["duration"]) for item in items]
        summaries.append(
            {
                "collective": collective,
                "size": None if size == "None" else size,
                "rank_count": len(items),
                "min_duration": min(durations),
                "max_duration": max(durations),
                "mean_duration": statistics.mean(durations),
                "skew_ratio": (
                    max(durations) / min(durations) if min(durations) > 0 else None
                ),
                "slowest_rank": max(items, key=lambda x: float(x["duration"])).get(
                    "rank"
                ),
            }
        )
    summaries.sort(key=lambda x: x.get("skew_ratio") or 0, reverse=True)
    return summaries


def get_commlab_example_config(params=None, **kwargs):
    del params, kwargs
    return json_dumps(
        {
            "collective_report": {
                "report_path": "/path/to/tracelens_collective_report.csv",
                "top_k": 10,
            },
            "collective_benchmark": {
                "container_name": "vllm-rocm",
                "collective": "all_reduce",
                "world_size": 8,
                "devices": [0, 1, 2, 3, 4, 5, 6, 7],
                "dtype": "float16",
                "sizes": [1024, 4096, 16384, 65536, 262144, 1048576],
                "warmup_iters": 10,
                "iters": 50,
                "confirmed": False,
            },
            "hardware_baseline": {
                "container_name": "vllm-rocm",
                "include_gpu_status": True,
                "collective_result_path": "/path/to/bench_collective_result.json",
            },
            "replay_workspace": {
                "workspace_name": "all_reduce_tp8_hidden8192",
                "spec": {
                    "collective": "all_reduce",
                    "world_size": 8,
                    "dtype": "float16",
                    "shape": [8192],
                    "backend": "nccl",
                    "devices": [0, 1, 2, 3, 4, 5, 6, 7],
                    "env": {"NCCL_DEBUG": "WARN"},
                    "expected_semantics": "sum across ranks",
                },
                "confirmed": False,
            },
        }
    )


def summarize_collective_report(params, **kwargs):
    del kwargs
    report_path = Path(str(params.get("report_path") or "")).expanduser()
    if not report_path.exists():
        return json_dumps(
            {"success": False, "error": f"report_path not found: {report_path}"}
        )
    top_k = max(1, int(params.get("top_k") or 10))
    recursive = params.get("recursive", True) is not False
    files = discover_report_files(report_path, recursive)
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []
    for path in files:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            parsed, file_warnings = parse_csv_file(path)
        elif suffix == ".json":
            parsed, file_warnings = parse_json_file(path)
        elif suffix == ".jsonl":
            parsed, file_warnings = parse_jsonl_file(path)
        else:
            parsed, file_warnings = parse_text_file(path)
        rows.extend(parsed)
        warnings.extend(file_warnings)
    scored = [item for row in rows if (item := score_row(row))]
    scored.sort(key=lambda x: x.get("score") or 0, reverse=True)
    by_collective: dict[str, dict[str, Any]] = {}
    for item in scored:
        name = item["collective"]
        agg = by_collective.setdefault(
            name,
            {
                "collective": name,
                "rows": 0,
                "duration_sum": 0.0,
                "duration_count": 0,
                "max_duration": None,
                "best_bandwidth": None,
            },
        )
        agg["rows"] += 1
        if item.get("duration") is not None:
            duration = float(item["duration"])
            agg["duration_sum"] += duration
            agg["duration_count"] += 1
            agg["max_duration"] = max(agg["max_duration"] or duration, duration)
        if item.get("bandwidth") is not None:
            bandwidth = float(item["bandwidth"])
            agg["best_bandwidth"] = max(agg["best_bandwidth"] or bandwidth, bandwidth)
    aggregates = []
    for agg in by_collective.values():
        duration_count = agg.pop("duration_count")
        duration_sum = agg.pop("duration_sum")
        agg["mean_duration"] = duration_sum / duration_count if duration_count else None
        aggregates.append(agg)
    aggregates.sort(
        key=lambda x: (
            x.get("max_duration") if x.get("max_duration") is not None else -1,
            x.get("rows") or 0,
        ),
        reverse=True,
    )
    return json_dumps(
        {
            "success": True,
            "report_path": str(report_path),
            "files_scanned": [str(path) for path in files],
            "rows_seen": len(rows),
            "collective_rows": len(scored),
            "top_collectives": scored[:top_k],
            "aggregates": aggregates,
            "rank_skew": summarize_rank_skew(scored)[:top_k],
            "warnings": warnings[:50],
        }
    )


def benchmark_script() -> str:
    return r"""
import argparse
import json
import os
import statistics
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def dtype_from_name(name):
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "int8": torch.int8,
    }[name]


def bytes_per_element(dtype):
    return torch.empty((), dtype=dtype).element_size()


def make_tensor(collective, numel, dtype, device, world_size, rank):
    if collective == "all_gather":
        inp = torch.ones(numel, dtype=dtype, device=device) * (rank + 1)
        out = [torch.empty_like(inp) for _ in range(world_size)]
        return inp, out
    if collective == "reduce_scatter":
        inp = [torch.ones(numel, dtype=dtype, device=device) * (rank + 1) for _ in range(world_size)]
        out = torch.empty(numel, dtype=dtype, device=device)
        return inp, out
    if collective == "all_to_all":
        inp = [torch.ones(numel, dtype=dtype, device=device) * (rank + 1) for _ in range(world_size)]
        out = [torch.empty_like(inp[0]) for _ in range(world_size)]
        return inp, out
    tensor = torch.ones(numel, dtype=dtype, device=device) * (rank + 1)
    return tensor, tensor


def run_collective(collective, inp, out, src=0):
    if collective == "all_reduce":
        dist.all_reduce(inp)
    elif collective == "all_gather":
        dist.all_gather(out, inp)
    elif collective == "reduce_scatter":
        dist.reduce_scatter(out, inp)
    elif collective == "all_to_all":
        dist.all_to_all(out, inp)
    elif collective == "broadcast":
        dist.broadcast(inp, src=src)
    else:
        raise ValueError(f"unsupported collective: {collective}")


def worker(rank, args, queue):
    devices = [int(x) for x in args.devices.split(",")]
    device_idx = devices[rank]
    torch.cuda.set_device(device_idx)
    dist.init_process_group(
        backend=args.backend,
        init_method=f"tcp://127.0.0.1:{args.master_port}",
        rank=rank,
        world_size=args.world_size,
    )
    dtype = dtype_from_name(args.dtype)
    rank_results = []
    for numel in args.sizes:
        inp, out = make_tensor(args.collective, numel, dtype, torch.device("cuda", device_idx), args.world_size, rank)
        for _ in range(args.warmup_iters):
            run_collective(args.collective, inp, out)
        torch.cuda.synchronize()
        durations = []
        for _ in range(args.iters):
            start = time.perf_counter()
            run_collective(args.collective, inp, out)
            torch.cuda.synchronize()
            durations.append((time.perf_counter() - start) * 1000.0)
        bytes_moved = numel * bytes_per_element(dtype)
        if args.collective == "all_gather":
            bytes_moved *= args.world_size
        elif args.collective in {"reduce_scatter", "all_to_all"}:
            bytes_moved *= args.world_size
        elif args.collective == "all_reduce":
            bytes_moved *= 2
        mean_ms = statistics.mean(durations)
        rank_results.append({
            "rank": rank,
            "device": device_idx,
            "numel": numel,
            "bytes": bytes_moved,
            "mean_ms": mean_ms,
            "p50_ms": statistics.median(durations),
            "p95_ms": sorted(durations)[max(0, int(len(durations) * 0.95) - 1)],
            "min_ms": min(durations),
            "max_ms": max(durations),
            "effective_gbps": (bytes_moved / 1e9) / (mean_ms / 1000.0) if mean_ms > 0 else None,
        })
    dist.destroy_process_group()
    queue.put(rank_results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collective", required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--sizes", required=True)
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--backend", default="nccl")
    parser.add_argument("--master-port", type=int, default=29501)
    args = parser.parse_args()
    args.sizes = [int(x) for x in args.sizes.split(",") if x]
    queue = mp.SimpleQueue()
    mp.spawn(worker, args=(args, queue), nprocs=args.world_size, join=True)
    rows = []
    for _ in range(args.world_size):
        rows.extend(queue.get())
    summary = []
    for numel in args.sizes:
        items = [row for row in rows if row["numel"] == numel]
        means = [row["mean_ms"] for row in items]
        gbps = [row["effective_gbps"] for row in items if row["effective_gbps"] is not None]
        summary.append({
            "numel": numel,
            "ranks": len(items),
            "mean_ms": statistics.mean(means),
            "max_ms": max(means),
            "min_ms": min(means),
            "rank_skew_ratio": max(means) / min(means) if min(means) > 0 else None,
            "mean_effective_gbps": statistics.mean(gbps) if gbps else None,
            "min_effective_gbps": min(gbps) if gbps else None,
        })
    print(json.dumps({
        "success": True,
        "collective": args.collective,
        "backend": args.backend,
        "world_size": args.world_size,
        "devices": [int(x) for x in args.devices.split(",")],
        "dtype": args.dtype,
        "sizes": args.sizes,
        "env": {k: os.environ.get(k) for k in ["HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "NCCL_DEBUG", "RCCL_ENABLE_P2P"]},
        "rows": rows,
        "summary": summary,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
"""


def bench_collective(params, **kwargs):
    del kwargs
    validation = validate_confirmation(params, "run collective benchmark")
    if validation:
        return validation
    collective = params.get("collective") or "all_reduce"
    world_size = int(params.get("world_size") or 2)
    if world_size < 1:
        return json_dumps({"success": False, "error": "world_size must be >= 1"})
    devices = params.get("devices") or list(range(world_size))
    if len(devices) != world_size:
        return json_dumps(
            {"success": False, "error": "devices length must match world_size"}
        )
    sizes = params.get("sizes") or [1024, 4096, 16384, 65536, 262144, 1048576]
    sizes = [int(size) for size in sizes]
    output_dir = Path(
        params.get("output_dir") or default_output_root("benchmarks")
    ).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"commbench_{safe_name(collective, 'collective')}_{uuid.uuid4().hex[:8]}"
    script_path = output_dir / f"{run_id}.py"
    result_path = output_dir / f"{run_id}.json"
    script_path.write_text(benchmark_script(), encoding="utf-8")
    args = [
        shlex.quote(params.get("python_executable") or "python3"),
        "-",
        "--collective",
        collective,
        "--world-size",
        str(world_size),
        "--devices",
        ",".join(str(int(device)) for device in devices),
        "--dtype",
        params.get("dtype") or "float16",
        "--sizes",
        ",".join(str(size) for size in sizes),
        "--warmup-iters",
        str(int(params.get("warmup_iters") or 5)),
        "--iters",
        str(int(params.get("iters") or 20)),
        "--backend",
        params.get("backend") or "nccl",
        "--master-port",
        str(int(params.get("master_port") or 29501)),
    ]
    command = f"{' '.join(args)} <<'PY'\n{benchmark_script()}\nPY"
    result = run_command(
        command,
        container_name=params.get("container_name"),
        timeout_s=int(params.get("timeout_s") or 600),
        env={str(k): str(v) for k, v in (params.get("env") or {}).items()},
    )
    output = result["output"].strip()
    parsed = None
    if output:
        for line in reversed(output.splitlines()):
            try:
                parsed = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
    payload = {
        "success": result["exit_code"] == 0 and bool(parsed and parsed.get("success")),
        "run_id": run_id,
        "container_name": params.get("container_name"),
        "result_path": str(result_path),
        "script_path": str(script_path),
        "exit_code": result["exit_code"],
        "benchmark": parsed,
        "output_tail": output[-8000:],
        "created_at": now_ts(),
        "confirmation_summary": params.get("confirmation_summary"),
    }
    result_path.write_text(json_dumps(payload), encoding="utf-8")
    return json_dumps(payload)


def system_snapshot(
    container_name: str | None, python_executable: str
) -> dict[str, Any]:
    commands = {
        "rocm_smi_topology": "rocm-smi --showtopo --json 2>&1 || rocm-smi --showtopo 2>&1 || true",
        "rocminfo_agents": "rocminfo 2>/dev/null | grep -E 'Name:|Uuid:|Marketing Name:' | head -200 || true",
        "torch_devices": f"""{shlex.quote(python_executable)} - <<'PY'
import json
payload = {{"torch_available": False}}
try:
    import torch
    payload.update({{
        "torch_available": True,
        "torch_version": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
    }})
except Exception as exc:
    payload["error"] = repr(exc)
print(json.dumps(payload, ensure_ascii=False))
PY""",
    }
    snapshot = {}
    for name, command in commands.items():
        result = run_command(command, container_name=container_name, timeout_s=60)
        parsed = None
        if name == "torch_devices" and result["output"].strip():
            try:
                parsed = json.loads(result["output"].splitlines()[-1])
            except json.JSONDecodeError:
                parsed = None
        snapshot[name] = {
            "exit_code": result["exit_code"],
            "parsed": parsed,
            "output": result["output"][-12000:],
        }
    return snapshot


def record_comm_hardware_baseline(params, **kwargs):
    del kwargs
    output_dir = Path(
        params.get("output_dir") or default_output_root("baselines")
    ).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_id = f"comm_baseline_{uuid.uuid4().hex[:8]}"
    output_path = output_dir / f"{baseline_id}.json"
    collective_result = None
    collective_result_path = params.get("collective_result_path")
    if collective_result_path:
        try:
            collective_result = json.loads(
                Path(collective_result_path).expanduser().read_text(encoding="utf-8")
            )
        except Exception as exc:
            collective_result = {
                "error": f"failed to read collective_result_path: {exc}"
            }
    payload = {
        "success": True,
        "baseline_id": baseline_id,
        "container_name": params.get("container_name"),
        "created_at": now_ts(),
        "notes": params.get("notes"),
        "snapshot": system_snapshot(
            params.get("container_name"), params.get("python_executable") or "python3"
        ),
        "collective_result_path": collective_result_path,
        "collective_result": collective_result,
        "output_path": str(output_path),
    }
    output_path.write_text(json_dumps(payload), encoding="utf-8")
    return json_dumps(payload)


def replay_file_content(kind: str) -> str:
    if kind == "launch.py":
        return """#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="comm_spec.json")
    parser.add_argument("--mode", choices=["validate", "benchmark"], default="validate")
    args = parser.parse_args()
    spec_path = Path(args.spec)
    spec = json.loads(spec_path.read_text())
    target = "validate.py" if args.mode == "validate" else "benchmark.py"
    cmd = [sys.executable, target, "--spec", str(spec_path)]
    print("Launching:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
"""
    if kind == "validate.py":
        return """#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="comm_spec.json")
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    result = {
        "success": False,
        "message": "Validation harness scaffold created. Fill reference.py/candidate.py before promotion.",
        "spec": spec,
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
"""
    if kind == "benchmark.py":
        return """#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", default="comm_spec.json")
    parser.add_argument("--iters", type=int, default=1)
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    timings = []
    for _ in range(args.iters):
        start = time.perf_counter()
        # Replace with real multi-rank collective or candidate invocation.
        timings.append((time.perf_counter() - start) * 1000.0)
    result = {
        "success": True,
        "scaffold": True,
        "mean_ms": statistics.mean(timings),
        "iters": args.iters,
        "spec": spec,
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""
    if kind == "reference.py":
        return '''"""Reference collective implementation placeholder.

Fill this file with the known-correct torch.distributed/RCCL path before
validating candidate implementations.
"""
'''
    if kind == "candidate.py":
        return '''"""Candidate communication optimization placeholder.

Keep candidate mutations small and record every attempt in candidates.jsonl.
"""
'''
    raise ValueError(kind)


def create_collective_replay_workspace(params, **kwargs):
    del kwargs
    validation = validate_confirmation(params, "create collective replay workspace")
    if validation:
        return validation
    spec = dict(params.get("spec") or {})
    if not spec.get("collective"):
        return json_dumps({"success": False, "error": "spec.collective is required"})
    if not spec.get("world_size"):
        return json_dumps({"success": False, "error": "spec.world_size is required"})
    output_root = Path(
        params.get("output_root") or default_output_root("workspaces")
    ).expanduser()
    workspace_name = safe_name(
        params.get("workspace_name"),
        f"{spec.get('collective')}_ws{spec.get('world_size')}_{uuid.uuid4().hex[:6]}",
    )
    workspace = output_root / workspace_name
    if workspace.exists():
        workspace = output_root / f"{workspace_name}_{uuid.uuid4().hex[:6]}"
    workspace.mkdir(parents=True)
    for subdir in ("results", "profile", "candidates"):
        (workspace / subdir).mkdir()
    spec.setdefault("backend", "nccl")
    spec.setdefault("created_at", now_ts())
    spec.setdefault(
        "expected_semantics", "collective-specific torch.distributed semantics"
    )
    (workspace / "comm_spec.json").write_text(json_dumps(spec), encoding="utf-8")
    for filename in (
        "launch.py",
        "validate.py",
        "benchmark.py",
        "reference.py",
        "candidate.py",
    ):
        path = workspace / filename
        path.write_text(replay_file_content(filename), encoding="utf-8")
        if filename.endswith(".py"):
            path.chmod(0o755)
    (workspace / "candidates.jsonl").write_text("", encoding="utf-8")
    readme = f"""# commLab Collective Replay Workspace

Collective: `{spec.get('collective')}`
World size: `{spec.get('world_size')}`

Start with:

```bash
python3 launch.py --mode validate
python3 launch.py --mode benchmark
```

Fill `reference.py` with the known-good torch.distributed path and keep
candidate changes in `candidate.py`. Record every candidate attempt in
`candidates.jsonl` before promotion.
"""
    (workspace / "README.md").write_text(readme, encoding="utf-8")
    return json_dumps(
        {
            "success": True,
            "workspace": str(workspace),
            "comm_spec": str(workspace / "comm_spec.json"),
            "files": sorted(
                str(path.relative_to(workspace)) for path in workspace.rglob("*")
            ),
            "confirmation_summary": params.get("confirmation_summary"),
        }
    )
