import csv
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

from vaoforce_common import vaoforce_workspace
from vaoforce_common.docker_runtime import get_docker_client

DEFAULT_CONTAINER_WORKDIR = "/app/VAOForce/workdir/rocprof"


def slugify(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)
    return cleaned.strip("_")[:80] or "rocprof"


def timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def default_output_dir(prefix: str, container_name: str | None = None) -> str:
    name = f"{prefix}_{timestamp()}"
    if container_name:
        return f"{DEFAULT_CONTAINER_WORKDIR}/{name}"
    root = vaoforce_workspace() / "rocprof"
    root.mkdir(parents=True, exist_ok=True)
    return str(root / name)


def run_command(
    command: str, container_name: str | None = None, timeout_s: int | None = None
) -> dict:
    wrapped = command
    if timeout_s:
        wrapped = f"timeout {int(timeout_s)}s bash -lc {shlex.quote(command)}"
    if container_name:
        try:
            docker_client = get_docker_client()
            container = docker_client.containers.get(container_name)
            result = container.exec_run(f"bash -lc {shlex.quote(wrapped)}")
            output = getattr(result, "output", b"").decode("utf-8", errors="replace")
            return {"exit_code": getattr(result, "exit_code", 1), "output": output}
        except RuntimeError as exc:
            if "Docker Python SDK is not installed" not in str(exc):
                raise
            completed = subprocess.run(
                ["docker", "exec", container_name, "bash", "-lc", wrapped],
                text=True,
                capture_output=True,
                timeout=(timeout_s + 5 if timeout_s else None),
            )
            return {
                "exit_code": completed.returncode,
                "output": completed.stdout + completed.stderr,
            }
    completed = subprocess.run(
        ["bash", "-lc", wrapped],
        text=True,
        capture_output=True,
        timeout=(timeout_s + 5 if timeout_s else None),
    )
    return {
        "exit_code": completed.returncode,
        "output": completed.stdout + completed.stderr,
    }


def normalize_app_command(value) -> str:
    if isinstance(value, list):
        return " ".join(shlex.quote(str(part)) for part in value)
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError("app_command must be a non-empty string or argv list.")


def output_flag_args(
    output_dir: str, output_format: list[str] | str | None = None
) -> list[str]:
    formats = output_format or ["csv", "json", "rocpd"]
    if isinstance(formats, str):
        formats = [formats]
    return [
        "--output-directory",
        shlex.quote(output_dir),
        "--output-format",
        *[shlex.quote(str(fmt)) for fmt in formats],
    ]


def add_kernel_filters(args: list[str], params: dict) -> None:
    if params.get("kernel_include_regex"):
        args.append("--kernel-include-regex")
        args.append(shlex.quote(params["kernel_include_regex"]))
    if params.get("kernel_exclude_regex"):
        args.append("--kernel-exclude-regex")
        args.append(shlex.quote(params["kernel_exclude_regex"]))
    if params.get("kernel_iteration_range"):
        args.append("--kernel-iteration-range")
        args.append(shlex.quote(str(params["kernel_iteration_range"])))


def summarize_local_output(output_dir: str) -> dict:
    root = Path(output_dir)
    if not root.exists():
        return {"output_dir": output_dir, "exists": False}
    files = [path for path in root.rglob("*") if path.is_file()]
    stats_files = [
        path
        for path in files
        if path.name.startswith("stats_") and path.suffix == ".csv"
    ]
    att_files = [path for path in files if path.suffix == ".att"]
    rocpd_files = [path for path in files if path.suffix == ".db"]
    pc_sampling_files = [
        path for path in files if "pc_sampling" in path.name and path.suffix == ".csv"
    ]
    ui_dirs = [path for path in root.rglob("ui_output_agent_*") if path.is_dir()]
    data_lost = False
    empty_stats = []
    top_stats = []
    for stats_file in stats_files:
        try:
            rows = list(
                csv.DictReader(stats_file.open(encoding="utf-8", errors="replace"))
            )
        except OSError:
            rows = []
        if not rows:
            empty_stats.append(str(stats_file))
            continue
        for row in rows[:5]:
            top_stats.append(
                {
                    "file": str(stats_file),
                    "instruction": row.get("Instruction"),
                    "hitcount": row.get("Hitcount"),
                    "latency": row.get("Latency"),
                    "stall": row.get("Stall"),
                    "idle": row.get("Idle"),
                    "source": row.get("Source"),
                }
            )
    for file_path in files:
        if file_path.suffix in {".txt", ".log"}:
            try:
                text = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if "Data Lost" in text or "dropped part of the trace" in text:
                data_lost = True
                break
    return {
        "output_dir": output_dir,
        "exists": True,
        "file_count": len(files),
        "stats_files": [str(path) for path in stats_files],
        "att_files": [str(path) for path in att_files],
        "rocpd_files": [str(path) for path in rocpd_files],
        "pc_sampling_files": [str(path) for path in pc_sampling_files],
        "pc_sampling_summary": summarize_pc_sampling_csvs(pc_sampling_files),
        "ui_output_dirs": [str(path) for path in ui_dirs],
        "empty_stats_files": empty_stats,
        "top_stats_preview": top_stats[:20],
        "data_lost_detected": data_lost,
    }


def summarize_container_output(container_name: str, output_dir: str) -> dict:
    script = f"""
python3 - <<'PY'
import csv, json
from pathlib import Path
root = Path({output_dir!r})
if not root.exists():
    print(json.dumps({{"output_dir": str(root), "exists": False}}))
    raise SystemExit(0)
files = [p for p in root.rglob("*") if p.is_file()]
stats_files = [p for p in files if p.name.startswith("stats_") and p.suffix == ".csv"]
att_files = [p for p in files if p.suffix == ".att"]
rocpd_files = [p for p in files if p.suffix == ".db"]
pc_sampling_files = [p for p in files if "pc_sampling" in p.name and p.suffix == ".csv"]
ui_dirs = [p for p in root.rglob("ui_output_agent_*") if p.is_dir()]
def bump(counts, value):
    if value is None:
        return
    text = str(value).strip()
    if text:
        counts[text] = counts.get(text, 0) + 1
def top_counts(counts, limit=10):
    return [
        {{"value": value, "count": count}}
        for value, count in sorted(counts.items(), key=lambda item: item[1], reverse=True)[:limit]
    ]
def summarize_pc_sampling_files(paths):
    total = 0
    instructions = {{}}
    stalls = {{}}
    types = {{}}
    dispatches = {{}}
    sources = {{}}
    for path in paths:
        try:
            reader = csv.DictReader(path.open(encoding="utf-8", errors="replace"))
            for row in reader:
                total += 1
                bump(instructions, row.get("Instruction"))
                bump(stalls, row.get("Stall_Reason"))
                bump(types, row.get("Instruction_Type"))
                bump(dispatches, row.get("Dispatch_Id"))
                bump(sources, row.get("Instruction_Comment"))
        except OSError:
            continue
    return {{
        "total_samples": total,
        "top_instructions": top_counts(instructions),
        "stall_reasons": top_counts(stalls),
        "instruction_types": top_counts(types),
        "top_dispatches": top_counts(dispatches),
        "top_sources": top_counts(sources),
    }}
empty_stats = []
top_stats = []
for stats_file in stats_files:
    try:
        rows = list(csv.DictReader(stats_file.open(encoding="utf-8", errors="replace")))
    except OSError:
        rows = []
    if not rows:
        empty_stats.append(str(stats_file))
        continue
    for row in rows[:5]:
        top_stats.append({{
            "file": str(stats_file),
            "instruction": row.get("Instruction"),
            "hitcount": row.get("Hitcount"),
            "latency": row.get("Latency"),
            "stall": row.get("Stall"),
            "idle": row.get("Idle"),
            "source": row.get("Source"),
        }})
data_lost = False
for file_path in files:
    if file_path.suffix in {{".txt", ".log"}}:
        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "Data Lost" in text or "dropped part of the trace" in text:
            data_lost = True
            break
print(json.dumps({{
    "output_dir": str(root),
    "exists": True,
    "file_count": len(files),
    "stats_files": [str(p) for p in stats_files],
    "att_files": [str(p) for p in att_files],
    "rocpd_files": [str(p) for p in rocpd_files],
    "pc_sampling_files": [str(p) for p in pc_sampling_files],
    "pc_sampling_summary": summarize_pc_sampling_files(pc_sampling_files),
    "ui_output_dirs": [str(p) for p in ui_dirs],
    "empty_stats_files": empty_stats,
    "top_stats_preview": top_stats[:20],
    "data_lost_detected": data_lost,
}}))
PY
"""
    result = run_command(script, container_name=container_name)
    if result["exit_code"] != 0:
        return {"output_dir": output_dir, "exists": False, "error": result["output"]}
    try:
        return json.loads(result["output"].strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        return {
            "output_dir": output_dir,
            "exists": False,
            "error": str(exc),
            "raw_output": result["output"],
        }


def summarize_output(output_dir: str, container_name: str | None = None) -> dict:
    if container_name:
        return summarize_container_output(container_name, output_dir)
    return summarize_local_output(output_dir)


def summarize_pc_sampling_csvs(files: list[Path]) -> dict:
    total_samples = 0
    instruction_counts: dict[str, int] = {}
    stall_reason_counts: dict[str, int] = {}
    instruction_type_counts: dict[str, int] = {}
    dispatch_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    for file_path in files:
        try:
            reader = csv.DictReader(file_path.open(encoding="utf-8", errors="replace"))
            for row in reader:
                total_samples += 1
                bump(instruction_counts, row.get("Instruction"))
                bump(stall_reason_counts, row.get("Stall_Reason"))
                bump(instruction_type_counts, row.get("Instruction_Type"))
                bump(dispatch_counts, row.get("Dispatch_Id"))
                bump(source_counts, row.get("Instruction_Comment"))
        except OSError:
            continue
    return {
        "total_samples": total_samples,
        "top_instructions": top_counts(instruction_counts),
        "stall_reasons": top_counts(stall_reason_counts),
        "instruction_types": top_counts(instruction_type_counts),
        "top_dispatches": top_counts(dispatch_counts),
        "top_sources": top_counts(source_counts),
    }


def bump(counts: dict[str, int], value) -> None:
    if value is None:
        return
    text = str(value).strip()
    if not text:
        return
    counts[text] = counts.get(text, 0) + 1


def top_counts(counts: dict[str, int], limit: int = 10) -> list[dict]:
    return [
        {"value": value, "count": count}
        for value, count in sorted(
            counts.items(), key=lambda item: item[1], reverse=True
        )[:limit]
    ]


def list_rocprof_pmc_counters(params, **kwargs):
    del kwargs
    container_name = params.get("container_name")
    device_index = params.get("device_index")
    mode = params.get("mode") or "info"
    counters = params.get("counters") or []
    if mode not in {"list", "info", "pmc-check"}:
        return json.dumps({"success": False, "error": f"Unsupported mode: {mode}"})
    command_parts = ["rocprofv3-avail", mode]
    if device_index is not None:
        command_parts.extend(["-d", shlex.quote(str(device_index))])
    if mode == "list":
        if params.get("pmc", True):
            command_parts.append("--pmc")
        if params.get("agent"):
            command_parts.append("--agent")
        if params.get("pc_sampling"):
            command_parts.append("--pc-sampling")
        if params.get("spm_config"):
            command_parts.append("--spm-config")
    elif mode == "info":
        if params.get("pmc", True):
            command_parts.append("--pmc")
        if params.get("pc_sampling"):
            command_parts.append("--pc-sampling")
        if params.get("spm_config"):
            command_parts.append("--spm-config")
    elif counters:
        command_parts.extend(shlex.quote(str(counter)) for counter in counters)
    result = run_command(
        " ".join(command_parts),
        container_name=container_name,
        timeout_s=params.get("timeout_s") or 60,
    )
    return json.dumps(
        {
            "success": result["exit_code"] == 0,
            "command": " ".join(command_parts),
            "exit_code": result["exit_code"],
            "output": result["output"],
            "notes": [
                "Use mode=pmc-check with counters before collecting many counters together.",
                "rocprofv3-avail is installed under /opt/rocm/bin in normal ROCm installs.",
            ],
        },
        ensure_ascii=False,
    )


def list_rocprof_pc_sampling(params, **kwargs):
    del kwargs
    container_name = params.get("container_name")
    command = "rocprofv3 --list-avail"
    result = run_command(
        command, container_name=container_name, timeout_s=params.get("timeout_s") or 60
    )
    output = result["output"]
    configs = []
    current_gpu = None
    current_name = None
    current = None
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line.startswith("GPU:"):
            current_gpu = line.split(":", 1)[1].strip()
            current_name = None
        elif line.startswith("NAME:"):
            current_name = line.split(":", 1)[1].strip()
        elif line.startswith("Method"):
            if current:
                configs.append(current)
            current = {
                "gpu": current_gpu,
                "name": current_name,
                "method": line.split(":", 1)[1].strip(),
            }
        elif current and line.startswith("Unit"):
            current["unit"] = line.split(":", 1)[1].strip()
        elif current and line.startswith("Min_Interval"):
            current["min_interval"] = line.split(":", 1)[1].strip()
        elif current and line.startswith("Max_Interval"):
            current["max_interval"] = line.split(":", 1)[1].strip()
        elif current and line.startswith("Flags"):
            current["flags"] = line.split(":", 1)[1].strip()
    if current:
        configs.append(current)
    return json.dumps(
        {
            "success": result["exit_code"] == 0,
            "command": command,
            "exit_code": result["exit_code"],
            "configs": configs,
            "output": output[-12000:],
            "notes": [
                "host_trap uses time intervals and may have sampling skid; inspect neighboring instructions.",
                "stochastic uses hardware sampling and can report stall reasons on supported CDNA GPUs.",
                "On gfx942 stochastic intervals are cycle counts and should be powers of two.",
            ],
        },
        ensure_ascii=False,
    )


def collect_rocprof_pmc(params, **kwargs):
    del kwargs
    try:
        app_command = normalize_app_command(params.get("app_command"))
    except ValueError as exc:
        return json.dumps({"success": False, "error": str(exc)})
    container_name = params.get("container_name")
    counters = params.get("counters") or []
    counter_groups = params.get("counter_groups") or []
    if not counters and not counter_groups:
        return json.dumps(
            {"success": False, "error": "Provide counters or counter_groups."}
        )
    output_dir = params.get("output_dir") or default_output_dir("pmc", container_name)
    args = ["rocprofv3", "--kernel-trace"]
    args.extend(
        output_flag_args(
            output_dir, params.get("output_format") or ["csv", "json", "rocpd"]
        )
    )
    if counter_groups:
        for group in counter_groups:
            values = group if isinstance(group, list) else [group]
            args.append("--pmc")
            args.extend(shlex.quote(str(counter)) for counter in values)
    else:
        args.append("--pmc")
        args.extend(shlex.quote(str(counter)) for counter in counters)
    if params.get("stats", True):
        args.append("--stats")
    add_kernel_filters(args, params)
    if params.get("extra_args"):
        args.extend(str(arg) for arg in params["extra_args"])
    command = "mkdir -p {out} && {rocprof} -- {app}".format(
        out=shlex.quote(output_dir),
        rocprof=" ".join(args),
        app=app_command,
    )
    result = run_command(
        command, container_name=container_name, timeout_s=params.get("timeout_s")
    )
    summary = summarize_output(output_dir, container_name)
    return json.dumps(
        {
            "success": result["exit_code"] == 0,
            "command": command,
            "exit_code": result["exit_code"],
            "output": result["output"][-12000:],
            "output_dir": output_dir,
            "summary": summary,
            "warnings": build_warnings(summary, is_att=False),
        },
        ensure_ascii=False,
    )


def build_pc_sampling_command(params: dict, output_dir: str, app_command: str) -> str:
    method = params.get("method") or "host_trap"
    unit = params.get("unit") or ("cycles" if method == "stochastic" else "time")
    interval = params.get("interval") or (1048576 if method == "stochastic" else 1)
    args = [
        "rocprofv3",
        "--pc-sampling-beta-enabled",
        "--pc-sampling-method",
        shlex.quote(str(method)),
        "--pc-sampling-unit",
        shlex.quote(str(unit)),
        "--pc-sampling-interval",
        shlex.quote(str(interval)),
    ]
    if params.get("kernel_trace", True):
        args.append("--kernel-trace")
    args.extend(
        output_flag_args(
            output_dir, params.get("output_format") or ["csv", "json", "rocpd"]
        )
    )
    add_kernel_filters(args, params)
    if params.get("extra_args"):
        args.extend(str(arg) for arg in params["extra_args"])
    return "mkdir -p {out} && {rocprof} -- {app}".format(
        out=shlex.quote(output_dir),
        rocprof=" ".join(args),
        app=app_command,
    )


def collect_rocprof_pc_sampling(params, **kwargs):
    del kwargs
    try:
        app_command = normalize_app_command(params.get("app_command"))
    except ValueError as exc:
        return json.dumps({"success": False, "error": str(exc)})
    container_name = params.get("container_name")
    output_dir = params.get("output_dir") or default_output_dir(
        "pc_sampling", container_name
    )
    command = build_pc_sampling_command(params, output_dir, app_command)
    result = run_command(
        command, container_name=container_name, timeout_s=params.get("timeout_s")
    )
    summary = summarize_output(output_dir, container_name)
    warnings = build_warnings(summary, is_att=False)
    if not summary.get("pc_sampling_files"):
        warnings.append(
            "No pc_sampling_*.csv file found. The command may not have launched GPU kernels or PC sampling may be unsupported for the selected GPU/method."
        )
    if (params.get("method") or "host_trap") == "host_trap":
        warnings.append(
            "host_trap PC sampling can have sampling skid; inspect nearby instructions, not only the top sampled instruction."
        )
    return json.dumps(
        {
            "success": result["exit_code"] == 0,
            "command": command,
            "exit_code": result["exit_code"],
            "output": result["output"][-12000:],
            "output_dir": output_dir,
            "summary": summary,
            "warnings": warnings,
            "notes": [
                "PC sampling sits between aggregate PMC counters and heavy ATT/thread trace.",
                "Use stochastic on supported CDNA GPUs when stall reasons are needed.",
                "Compile with debug symbols if Instruction_Comment/source mapping is needed.",
            ],
        },
        ensure_ascii=False,
    )


def build_att_command(
    params: dict, output_dir: str, app_command: str, target_cu: int | None = None
) -> str:
    args = ["rocprofv3", "--att", "--kernel-trace"]
    args.extend(
        output_flag_args(
            output_dir, params.get("output_format") or ["csv", "json", "rocpd"]
        )
    )
    add_kernel_filters(args, params)
    if target_cu is not None:
        args.extend(["--att-target-cu", shlex.quote(str(target_cu))])
    elif params.get("att_target_cu") is not None:
        args.extend(["--att-target-cu", shlex.quote(str(params["att_target_cu"]))])
    if params.get("att_shader_engine_mask"):
        args.extend(
            [
                "--att-shader-engine-mask",
                shlex.quote(str(params["att_shader_engine_mask"])),
            ]
        )
    else:
        args.extend(["--att-shader-engine-mask", "0x1"])
    if params.get("att_simd_select") is not None:
        args.extend(["--att-simd-select", shlex.quote(str(params["att_simd_select"]))])
    if params.get("att_buffer_size"):
        args.extend(["--att-buffer-size", shlex.quote(str(params["att_buffer_size"]))])
    if params.get("att_perfcounter_ctrl") is not None:
        args.extend(
            ["--att-perfcounter-ctrl", shlex.quote(str(params["att_perfcounter_ctrl"]))]
        )
    if params.get("att_perfcounters"):
        args.extend(
            ["--att-perfcounters", shlex.quote(",".join(params["att_perfcounters"]))]
        )
    if params.get("att_activity") is not None:
        args.extend(["--att-activity", shlex.quote(str(params["att_activity"]))])
    if params.get("att_perfcounter_target_only"):
        args.append("--att-perfcounter-target-only")
    if params.get("selected_regions"):
        args.append("--selected-regions")
    if params.get("att_consecutive_kernels") is not None:
        args.extend(
            [
                "--att-consecutive-kernels",
                shlex.quote(str(params["att_consecutive_kernels"])),
            ]
        )
    if params.get("att_gpu_index") is not None:
        args.extend(["--att-gpu-index", shlex.quote(str(params["att_gpu_index"]))])
    if params.get("extra_args"):
        args.extend(str(arg) for arg in params["extra_args"])
    return "mkdir -p {out} && {rocprof} -- {app}".format(
        out=shlex.quote(output_dir),
        rocprof=" ".join(args),
        app=app_command,
    )


def build_warnings(summary: dict, is_att: bool) -> list[str]:
    warnings = []
    if summary.get("data_lost_detected"):
        warnings.append(
            "Data Lost detected. Narrow kernel filters/iteration range, reduce ATT scope, or increase ATT buffer size."
        )
    if is_att and summary.get("empty_stats_files"):
        warnings.append(
            "Some ATT stats files are empty. The selected target CU may not have received waves; sweep target CU or widen shader engine mask carefully."
        )
    if is_att and not summary.get("att_files"):
        warnings.append(
            "No .att files found. Check kernel regex, iteration range, selected regions, GPU index, and rocprofv3 support."
        )
    return warnings


def collect_rocprof_att(params, **kwargs):
    del kwargs
    try:
        app_command = normalize_app_command(params.get("app_command"))
    except ValueError as exc:
        return json.dumps({"success": False, "error": str(exc)})
    container_name = params.get("container_name")
    output_dir = params.get("output_dir") or default_output_dir("att", container_name)
    command = build_att_command(params, output_dir, app_command)
    result = run_command(
        command, container_name=container_name, timeout_s=params.get("timeout_s")
    )
    summary = summarize_output(output_dir, container_name)
    return json.dumps(
        {
            "success": result["exit_code"] == 0,
            "command": command,
            "exit_code": result["exit_code"],
            "output": result["output"][-12000:],
            "output_dir": output_dir,
            "summary": summary,
            "warnings": build_warnings(summary, is_att=True),
            "notes": [
                "ATT is for one or a few kernel dispatches, not whole-program profiling.",
                "Use kernel_include_regex and kernel_iteration_range such as 1-1 to reduce trace volume.",
            ],
        },
        ensure_ascii=False,
    )


def parse_cu_range(value) -> list[int]:
    if isinstance(value, list):
        return [int(item) for item in value]
    if isinstance(value, str) and "-" in value:
        start, end = value.split("-", 1)
        return list(range(int(start), int(end) + 1))
    if value is None:
        return list(range(0, 8))
    return [int(value)]


def sweep_rocprof_att(params, **kwargs):
    del kwargs
    try:
        app_command = normalize_app_command(params.get("app_command"))
        cu_values = parse_cu_range(params.get("cu_range"))
    except ValueError as exc:
        return json.dumps({"success": False, "error": str(exc)})
    container_name = params.get("container_name")
    root_dir = params.get("output_dir") or default_output_dir(
        "att_sweep", container_name
    )
    results = []
    success = True
    for target_cu in cu_values:
        output_dir = f"{root_dir}/cu_{target_cu}"
        command = build_att_command(
            params, output_dir, app_command, target_cu=target_cu
        )
        result = run_command(
            command, container_name=container_name, timeout_s=params.get("timeout_s")
        )
        summary = summarize_output(output_dir, container_name)
        entry = {
            "target_cu": target_cu,
            "success": result["exit_code"] == 0,
            "command": command,
            "exit_code": result["exit_code"],
            "output": result["output"][-4000:],
            "output_dir": output_dir,
            "summary": summary,
            "warnings": build_warnings(summary, is_att=True),
        }
        results.append(entry)
        success = success and entry["success"]
    return json.dumps(
        {
            "success": success,
            "output_dir": root_dir,
            "target_cus": cu_values,
            "results": results,
            "notes": [
                "Use sweep output to find target CUs that received waves and show meaningful instruction stall/latency stats.",
                "If all stats are empty, launch more waves, adjust kernel_iteration_range, or consider HSA_CU_MASK carefully.",
            ],
        },
        ensure_ascii=False,
    )
