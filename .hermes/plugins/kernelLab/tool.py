import csv
import json
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from codeScope.tool import (
    build_op_report,
    create_workspace_from_report as _legacy_create_workspace_from_report,
    shape_missing_response,
    slugify,
)

DEFAULT_VALIDATION_COMMAND = "python test_correctness.py"
DEFAULT_BENCHMARK_COMMAND = "python benchmark.py"


def write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def utc_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def run_id(prefix: str, candidate_id: str | None = None) -> str:
    parts = [prefix]
    if candidate_id:
        parts.append(slugify(candidate_id))
    parts.append(time.strftime("%Y%m%d_%H%M%S"))
    parts.append(str(int(time.time() * 1000000) % 1000000))
    return "_".join(parts)


def workspace_path(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Workspace does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Workspace is not a directory: {path}")
    return path


def load_report_from_params(params: dict) -> dict | None:
    if params.get("op_report_path"):
        return load_json(Path(params["op_report_path"]).expanduser())
    report = params.get("op_report")
    return report if isinstance(report, dict) else None


def create_workspace_from_report(report: dict, params: dict) -> dict:
    return _legacy_create_workspace_from_report(report, params)


def default_task_contract(report: dict, overrides: dict | None = None) -> dict:
    kernel_name = report.get("kernel_name", "kernel")
    template = report.get("semantic_template", "unknown")
    contract = {
        "task_name": f"Optimize {kernel_name}",
        "objective": f"Produce a correct faster implementation for {kernel_name} ({template}).",
        "inputs_outputs": "Defined by op_spec.json and inputs.py.",
        "correctness_requirements": "candidate_kernel must match baseline.reference_kernel within op_spec.json tolerances.",
        "constraints": "Keep candidate changes scoped to this workspace until promotion evidence exists.",
        "validation_command": DEFAULT_VALIDATION_COMMAND,
        "evaluation_command": DEFAULT_BENCHMARK_COMMAND,
        "promotion_criteria": "Correctness passes and benchmark evidence shows the candidate improves or preserves the target metric.",
    }
    if overrides:
        contract.update(
            {key: value for key, value in overrides.items() if value is not None}
        )
    return contract


def draft_doc(report: dict, contract: dict) -> str:
    return "\n".join(
        [
            f"# Draft: {contract['task_name']}",
            "",
            "## Baseline",
            f"- Kernel: `{report.get('kernel_name')}`",
            f"- Template: `{report.get('semantic_template')}`",
            f"- Shape: `{json.dumps(report.get('shape'), ensure_ascii=False)}`",
            f"- Validation: `{contract['validation_command']}`",
            f"- Evaluation: `{contract['evaluation_command']}`",
            "",
            "## Risks And Unknowns",
            "- Confirm the generated PyTorch baseline exactly matches the target runtime semantics.",
            "- Confirm captured shapes, dtypes, strides, and scalar parameters are representative.",
            "- Profile before optimizing if the bottleneck is unclear.",
            "",
            "## Candidate Directions",
            "- Start from the placeholder candidate and preserve correctness.",
            "- Optimize memory layout, fusion, launch shape, or low-level implementation based on measured evidence.",
            "",
            "## Evidence Required",
            "- Correctness run archived in `runs/`.",
            "- Benchmark row appended to `benchmark.csv`.",
            "- Profiling artifact or explicit reason profiling was not needed before promotion.",
            "",
        ]
    )


def plan_doc(contract: dict) -> str:
    return "\n".join(
        [
            f"# Plan: {contract['task_name']}",
            "",
            "1. Review `op_spec.json`, `baseline_op.py`, and source-analysis evidence.",
            "2. Implement one candidate in `candidates/candidate.py`.",
            f"3. Run `{contract['validation_command']}` and archive the result.",
            f"4. Run `{contract['evaluation_command']}` and append benchmark evidence.",
            "5. Record profile evidence when benchmark results need explanation.",
            "6. Promote only when the task contract and evidence requirements are satisfied.",
            "",
        ]
    )


def initialize_kda_files(workspace: Path, report: dict, contract: dict) -> None:
    for dirname in ("docs", "runs", "outputs", "profile"):
        (workspace / dirname).mkdir(parents=True, exist_ok=True)
    write(
        workspace / "task_contract.json",
        json.dumps(contract, ensure_ascii=False, indent=2),
    )
    write(workspace / "docs" / "draft.md", draft_doc(report, contract))
    write(workspace / "docs" / "plan.md", plan_doc(contract))
    if not (workspace / "candidates.jsonl").exists():
        write(workspace / "candidates.jsonl", "")
    if not (workspace / "benchmark.csv").exists():
        with (workspace / "benchmark.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "time",
                    "candidate_id",
                    "baseline_median_ms",
                    "candidate_median_ms",
                    "speedup",
                    "run_path",
                ],
            )
            writer.writeheader()


def create_kernel_lab_workspace(params, **kwargs):
    del kwargs
    try:
        report = load_report_from_params(params)
    except OSError as exc:
        return json.dumps({"success": False, "error": str(exc)})
    if not isinstance(report, dict):
        return json.dumps(
            {"success": False, "error": "Provide op_report_path or op_report."}
        )
    return json.dumps(create_workspace_from_report(report, params), ensure_ascii=False)


def create_kernel_lab_task(params, **kwargs):
    del kwargs
    try:
        report = load_report_from_params(params)
    except OSError as exc:
        return json.dumps({"success": False, "error": str(exc)})
    if not isinstance(report, dict):
        return json.dumps(
            {"success": False, "error": "Provide op_report_path or op_report."}
        )
    result = create_workspace_from_report(report, params)
    if not result.get("success"):
        return json.dumps(result, ensure_ascii=False)
    workspace = Path(result["workspace"])
    contract = default_task_contract(report, params.get("task_contract"))
    initialize_kda_files(workspace, report, contract)
    result.update(
        {
            "task_contract": contract,
            "kda_files": [
                str(workspace / "task_contract.json"),
                str(workspace / "docs" / "draft.md"),
                str(workspace / "docs" / "plan.md"),
                str(workspace / "candidates.jsonl"),
                str(workspace / "benchmark.csv"),
            ],
        }
    )
    result["files"] = sorted(
        str(path) for path in workspace.rglob("*") if path.is_file()
    )
    return json.dumps(result, ensure_ascii=False)


def replay_inputs_template() -> str:
    return """from pathlib import Path

import torch


FIXTURE_PATH = Path(__file__).with_name("inputs.pt")


def load_fixture() -> dict:
    if not FIXTURE_PATH.exists():
        raise FileNotFoundError(
            "Missing inputs.pt replay fixture. Capture a real vLLM op invocation first "
            "and save {'args': [...], 'kwargs': {...}} or {'kwargs': {...}} with torch.save."
        )
    fixture = torch.load(FIXTURE_PATH, map_location="cuda" if torch.cuda.is_available() else "cpu")
    if not isinstance(fixture, dict):
        raise TypeError("inputs.pt must contain a dict with args/kwargs/expected fields")
    fixture.setdefault("args", [])
    fixture.setdefault("kwargs", {})
    return fixture
"""


def replay_baseline_template() -> str:
    return """import importlib
import json
from pathlib import Path

from inputs import load_fixture


SPEC = json.loads(Path(__file__).with_name("replay_spec.json").read_text(encoding="utf-8"))


def _target_callable():
    module = importlib.import_module(SPEC["target_module"])
    target = module
    for part in SPEC["target_function"].split("."):
        target = getattr(target, part)
    return target


def reference_kernel(*args, **kwargs):
    return _target_callable()(*args, **kwargs)


def run_reference_from_fixture():
    fixture = load_fixture()
    return reference_kernel(*fixture.get("args", []), **fixture.get("kwargs", {}))


if __name__ == "__main__":
    output = run_reference_from_fixture()
    print({"ok": True, "output_type": type(output).__name__})
"""


def replay_candidate_template() -> str:
    return """from baseline_op import reference_kernel


def candidate_kernel(*args, **kwargs):
    # Replace this oracle call with an optimized implementation.
    return reference_kernel(*args, **kwargs)
"""


def replay_test_template() -> str:
    return """import json
from pathlib import Path

import torch

from baseline_op import reference_kernel
from candidates.candidate import candidate_kernel
from inputs import load_fixture


SPEC = json.loads(Path(__file__).with_name("replay_spec.json").read_text(encoding="utf-8"))


def flatten(value):
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    return (value,)


def compare(actual, expected):
    actual_items = flatten(actual)
    expected_items = flatten(expected)
    if len(actual_items) != len(expected_items):
        return False, f"output length mismatch: {len(actual_items)} != {len(expected_items)}"
    atol = float(SPEC.get("tolerance", {}).get("atol", 1e-3))
    rtol = float(SPEC.get("tolerance", {}).get("rtol", 1e-3))
    for index, (act, exp) in enumerate(zip(actual_items, expected_items)):
        if isinstance(act, torch.Tensor) and isinstance(exp, torch.Tensor):
            if not torch.allclose(act, exp, atol=atol, rtol=rtol):
                diff = (act.float() - exp.float()).abs().max().item()
                return False, f"tensor {index} mismatch: max_abs_error={diff}"
        elif act != exp:
            return False, f"value {index} mismatch: {act!r} != {exp!r}"
    return True, "ok"


def main() -> int:
    fixture = load_fixture()
    args = fixture.get("args", [])
    kwargs = fixture.get("kwargs", {})
    with torch.inference_mode():
        expected = fixture.get("expected")
        if expected is None:
            expected = reference_kernel(*args, **kwargs)
        actual = candidate_kernel(*args, **kwargs)
        flat = flatten(actual) + flatten(expected)
        if any(isinstance(value, torch.Tensor) and value.is_cuda for value in flat):
            torch.cuda.synchronize()
    ok, message = compare(actual, expected)
    print({"correct": ok, "message": message})
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
"""


def replay_benchmark_template() -> str:
    return """import json
import time
from pathlib import Path
from statistics import median

import torch

from baseline_op import reference_kernel
from candidates.candidate import candidate_kernel
from inputs import load_fixture


SPEC = json.loads(Path(__file__).with_name("replay_spec.json").read_text(encoding="utf-8"))


def sync(value):
    values = value if isinstance(value, tuple) else (value,)
    if any(isinstance(item, torch.Tensor) and item.is_cuda for item in values):
        torch.cuda.synchronize()


def bench(fn, args, kwargs, warmup, repeats):
    times = []
    with torch.inference_mode():
        for _ in range(warmup):
            sync(fn(*args, **kwargs))
        for _ in range(repeats):
            start = time.perf_counter()
            sync(fn(*args, **kwargs))
            times.append((time.perf_counter() - start) * 1000)
    return {"median_ms": median(times), "min_ms": min(times), "max_ms": max(times), "repeats": repeats}


def main():
    fixture = load_fixture()
    args = fixture.get("args", [])
    kwargs = fixture.get("kwargs", {})
    cfg = SPEC.get("benchmark", {})
    warmup = int(cfg.get("warmup", 10))
    repeats = int(cfg.get("repeats", 50))
    baseline = bench(reference_kernel, args, kwargs, warmup, repeats)
    candidate = bench(candidate_kernel, args, kwargs, warmup, repeats)
    speedup = baseline["median_ms"] / candidate["median_ms"] if candidate["median_ms"] else 0.0
    result = {"baseline": baseline, "candidate": candidate, "speedup": speedup}
    Path("results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
"""


def replay_readme_template() -> str:
    return """# vLLM Op Replay Workspace

This workspace was generated from a codeScope hotspot resolution report. It is
for ops that do not yet have a fixed kernelLab semantic template.

## Required Fixture

Place a torch-saved `inputs.pt` next to this README. Expected format:

```python
{
    "args": [...],
    "kwargs": {...},
    # optional; if omitted, baseline_op.reference_kernel is used as oracle
    "expected": ...
}
```

## Commands

```bash
python baseline_op.py
python test_correctness.py
python benchmark.py
```

Replace `candidates/candidate.py` with the optimized implementation, then use
kernelLab validation, benchmark, rocProf profiling, and promotion tools.
"""


def load_resolution_from_params(params: dict) -> dict:
    if params.get("resolution_report_path"):
        return load_json(Path(params["resolution_report_path"]).expanduser())
    report = params.get("resolution_report")
    if isinstance(report, dict):
        return report
    return {}


def infer_replay_target(params: dict, resolution: dict) -> tuple[str, str]:
    target_module = params.get("target_module") or "vllm._custom_ops"
    target_function = params.get("target_function")
    if target_function:
        return target_module, target_function
    target = resolution.get("recommended_target") or {}
    if target.get("kind") == "vllm_custom_op" and target.get("name"):
        return target_module, target["name"]
    raise ValueError(
        "Provide target_function or a resolution_report with a vLLM custom-op recommended_target."
    )


def create_vllm_op_replay_workspace(params, **kwargs):
    del kwargs
    try:
        resolution = load_resolution_from_params(params)
        target_module, target_function = infer_replay_target(params, resolution)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return json.dumps({"success": False, "error": str(exc)})
    name = params.get("workspace_name") or f"replay_{target_function}"
    output_root = Path(
        params.get("output_root") or (Path.home() / ".vaoforce" / "kernel_lab")
    )
    workspace = output_root / f"{slugify(name)}_{time.strftime('%Y%m%d_%H%M%S')}"
    candidates_dir = workspace / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    (workspace / "runs").mkdir(parents=True, exist_ok=True)
    (workspace / "profile").mkdir(parents=True, exist_ok=True)
    (workspace / "outputs").mkdir(parents=True, exist_ok=True)
    (workspace / "docs").mkdir(parents=True, exist_ok=True)

    fixture_path = params.get("fixture_path")
    copied_fixture = None
    if fixture_path and params.get("copy_fixture", True):
        copied_fixture = workspace / "inputs.pt"
        shutil.copy2(Path(fixture_path).expanduser(), copied_fixture)
    replay_spec = {
        "schema_version": 1,
        "kind": "vllm_op_replay",
        "target_module": target_module,
        "target_function": target_function,
        "source_resolution": resolution,
        "fixture_path": str(copied_fixture or fixture_path) if fixture_path else None,
        "tolerance": {"atol": 1e-3, "rtol": 1e-3},
        "benchmark": {"warmup": 10, "repeats": 50},
        "task_contract": params.get("task_contract") or {},
    }
    write(
        workspace / "replay_spec.json",
        json.dumps(replay_spec, ensure_ascii=False, indent=2),
    )
    write(
        workspace / "resolution_report.json",
        json.dumps(resolution, ensure_ascii=False, indent=2),
    )
    write(workspace / "inputs.py", replay_inputs_template())
    write(workspace / "baseline_op.py", replay_baseline_template())
    write(candidates_dir / "__init__.py", "")
    write(candidates_dir / "candidate.py", replay_candidate_template())
    write(workspace / "test_correctness.py", replay_test_template())
    write(workspace / "benchmark.py", replay_benchmark_template())
    write(workspace / "README.md", replay_readme_template())
    write(workspace / "candidates.jsonl", "")
    with (workspace / "benchmark.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "time",
                "candidate_id",
                "baseline_median_ms",
                "candidate_median_ms",
                "speedup",
                "run_path",
            ],
        )
        writer.writeheader()
    return json.dumps(
        {
            "success": True,
            "workspace": str(workspace),
            "target_module": target_module,
            "target_function": target_function,
            "fixture_copied": bool(copied_fixture),
            "files": sorted(
                str(path) for path in workspace.rglob("*") if path.is_file()
            ),
            "next_steps": [
                "Add inputs.pt if fixture_copied is false.",
                "Run baseline_op.py to confirm the original vLLM callable can replay the fixture.",
                "Run test_correctness.py before writing an optimized candidate; baseline_op.py is an oracle wrapper, not the implementation to optimize.",
                "Establish baseline benchmark with benchmark.py before modifying candidates/candidate.py.",
                "Edit candidates/candidate.py or ask the agent to generate a Triton/HIP candidate.",
                "Run validation, benchmark, then rocProf/isaEnc only after correctness passes.",
            ],
        },
        ensure_ascii=False,
    )


def extract_vllm_custom_op_candidate(params, **kwargs):
    del kwargs
    try:
        report, error = build_op_report(params)
    except KeyError as exc:
        return json.dumps(
            {"success": False, "error": f"Missing required parameter: {exc.args[0]}"}
        )
    if error:
        return json.dumps(error, ensure_ascii=False)
    if not report.get("shape") and not params.get("allow_synthetic_shape"):
        return json.dumps(shape_missing_response(report), ensure_ascii=False)
    return json.dumps(create_workspace_from_report(report, params), ensure_ascii=False)


def record_kernel_candidate(params, **kwargs):
    del kwargs
    try:
        workspace = workspace_path(params["workspace"])
        candidate_id = params["candidate_id"]
    except (KeyError, OSError) as exc:
        return json.dumps({"success": False, "error": str(exc)})
    record = {
        "time": utc_timestamp(),
        "candidate_id": candidate_id,
        "parent_id": params.get("parent_id"),
        "status": params.get("status") or "proposed",
        "hypothesis": params.get("hypothesis"),
        "changed_files": params.get("changed_files") or [],
        "notes": params.get("notes"),
        "metrics": params.get("metrics") or {},
        "evidence": params.get("evidence") or {},
    }
    append_jsonl(workspace / "candidates.jsonl", record)
    return json.dumps(
        {
            "success": True,
            "record": record,
            "candidates_path": str(workspace / "candidates.jsonl"),
        },
        ensure_ascii=False,
    )


def run_workspace_command(
    workspace: Path,
    command: str,
    timeout_s: int,
    prefix: str,
    candidate_id: str | None,
    container_name: str | None = None,
    container_workspace: str | None = None,
) -> dict:
    run_dir = workspace / "runs" / run_id(prefix, candidate_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        if container_name:
            if not container_workspace:
                raise ValueError(
                    "container_workspace is required when container_name is provided"
                )
            wrapped = f"cd {shlex.quote(container_workspace)} && {command}"
            completed = subprocess.run(
                ["docker", "exec", container_name, "bash", "-lc", wrapped],
                text=True,
                capture_output=True,
                timeout=timeout_s,
            )
        else:
            completed = subprocess.run(
                command,
                cwd=workspace,
                shell=True,
                text=True,
                capture_output=True,
                timeout=timeout_s,
            )
        timed_out = False
        returncode = completed.returncode
        stdout = completed.stdout
        stderr = completed.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        returncode = None
        stdout = exc.stdout or ""
        stderr = (exc.stderr or "") + f"\nCommand timed out after {timeout_s} seconds."
    write(run_dir / "stdout.txt", stdout)
    write(run_dir / "stderr.txt", stderr)
    status = {
        "time": utc_timestamp(),
        "command": command,
        "container_name": container_name,
        "container_workspace": container_workspace,
        "candidate_id": candidate_id,
        "returncode": returncode,
        "timed_out": timed_out,
        "success": returncode == 0 and not timed_out,
        "run_dir": str(run_dir),
    }
    write(run_dir / "status.json", json.dumps(status, ensure_ascii=False, indent=2))
    return status


def run_kernel_validation(params, **kwargs):
    del kwargs
    try:
        workspace = workspace_path(params["workspace"])
    except (KeyError, OSError) as exc:
        return json.dumps({"success": False, "error": str(exc)})
    try:
        status = run_workspace_command(
            workspace,
            params.get("command") or DEFAULT_VALIDATION_COMMAND,
            int(params.get("timeout_s") or 300),
            "validation",
            params.get("candidate_id"),
            params.get("container_name"),
            params.get("container_workspace"),
        )
    except (ValueError, subprocess.TimeoutExpired) as exc:
        return json.dumps({"success": False, "error": str(exc)})
    append_jsonl(
        workspace / "candidates.jsonl",
        {
            "time": utc_timestamp(),
            "candidate_id": params.get("candidate_id"),
            "status": "validated" if status["success"] else "rejected",
            "evidence": {"validation_run": status["run_dir"]},
        },
    )
    return json.dumps({"success": True, "validation": status}, ensure_ascii=False)


def append_benchmark_csv(
    workspace: Path, candidate_id: str | None, result: dict, run_dir: str
) -> None:
    path = workspace / "benchmark.csv"
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "time",
                "candidate_id",
                "baseline_median_ms",
                "candidate_median_ms",
                "speedup",
                "run_path",
            ],
        )
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "time": utc_timestamp(),
                "candidate_id": candidate_id or "",
                "baseline_median_ms": (result.get("baseline") or {}).get(
                    "median_ms", ""
                ),
                "candidate_median_ms": (result.get("candidate") or {}).get(
                    "median_ms", ""
                ),
                "speedup": result.get("speedup", ""),
                "run_path": run_dir,
            }
        )


def run_kernel_benchmark(params, **kwargs):
    del kwargs
    try:
        workspace = workspace_path(params["workspace"])
    except (KeyError, OSError) as exc:
        return json.dumps({"success": False, "error": str(exc)})
    try:
        status = run_workspace_command(
            workspace,
            params.get("command") or DEFAULT_BENCHMARK_COMMAND,
            int(params.get("timeout_s") or 600),
            "benchmark",
            params.get("candidate_id"),
            params.get("container_name"),
            params.get("container_workspace"),
        )
    except (ValueError, subprocess.TimeoutExpired) as exc:
        return json.dumps({"success": False, "error": str(exc)})
    parsed = None
    result_path = workspace / "results.json"
    if result_path.exists():
        try:
            parsed = load_json(result_path)
            shutil.copy2(result_path, Path(status["run_dir"]) / "results.json")
            append_benchmark_csv(
                workspace, params.get("candidate_id"), parsed, status["run_dir"]
            )
        except (OSError, json.JSONDecodeError) as exc:
            status["parse_warning"] = str(exc)
    append_jsonl(
        workspace / "candidates.jsonl",
        {
            "time": utc_timestamp(),
            "candidate_id": params.get("candidate_id"),
            "status": "benchmarked" if status["success"] else "rejected",
            "metrics": parsed or {},
            "evidence": {"benchmark_run": status["run_dir"]},
        },
    )
    return json.dumps(
        {"success": True, "benchmark": status, "result": parsed}, ensure_ascii=False
    )


def triton_rms_norm_candidate() -> str:
    return """import torch
import triton
import triton.language as tl


@triton.jit
def _rms_norm_kernel(x, weight, out, n_cols: tl.constexpr, eps: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n_cols
    x_ptrs = x + row * n_cols + offsets
    values = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(values * values, axis=0) / n_cols
    scale = tl.rsqrt(variance + eps)
    weights = tl.load(weight + offsets, mask=mask, other=0.0).to(tl.float32)
    result = values * scale * weights
    tl.store(out + row * n_cols + offsets, result, mask=mask)


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length()


def candidate_kernel(**kwargs):
    x = kwargs["x"]
    weight = kwargs["weight"]
    eps = float(kwargs.get("eps", 1e-6))
    if not x.is_cuda:
        raise RuntimeError("Triton candidate requires CUDA/ROCm tensor inputs")
    if x.shape[-1] != weight.numel():
        raise ValueError("RMSNorm weight length must match the hidden dimension")
    out = torch.empty_like(x)
    n_cols = int(x.shape[-1])
    n_rows = x.numel() // n_cols
    block = _next_power_of_2(n_cols)
    if block > 131072:
        raise ValueError(f"Hidden dimension is too large for this first Triton candidate: {n_cols}")
    _rms_norm_kernel[(n_rows,)](x, weight, out, n_cols, eps, BLOCK=block)
    return out
"""


def triton_silu_and_mul_candidate() -> str:
    return """import torch
import triton
import triton.language as tl


@triton.jit
def _silu_and_mul_kernel(x, gate, out, n_elements: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x_values = tl.load(x + offsets, mask=mask, other=0.0).to(tl.float32)
    gate_values = tl.load(gate + offsets, mask=mask, other=0.0).to(tl.float32)
    result = (x_values / (1.0 + tl.exp(-x_values))) * gate_values
    tl.store(out + offsets, result, mask=mask)


def candidate_kernel(**kwargs):
    x = kwargs["x"]
    gate = kwargs["gate"]
    if not x.is_cuda or not gate.is_cuda:
        raise RuntimeError("Triton candidate requires CUDA/ROCm tensor inputs")
    if x.shape != gate.shape:
        raise ValueError("silu_and_mul inputs must have identical shapes")
    out = torch.empty_like(x)
    n_elements = x.numel()
    block = 1024
    grid = (triton.cdiv(n_elements, block),)
    _silu_and_mul_kernel[grid](x, gate, out, n_elements, BLOCK=block)
    return out
"""


def triton_candidate_source(template: str) -> str | None:
    if template == "rms_norm":
        return triton_rms_norm_candidate()
    if template == "silu_and_mul":
        return triton_silu_and_mul_candidate()
    return None


def generate_triton_candidate(params, **kwargs):
    del kwargs
    try:
        workspace = workspace_path(params["workspace"])
        spec = load_json(workspace / "op_spec.json")
    except (KeyError, OSError, json.JSONDecodeError) as exc:
        return json.dumps({"success": False, "error": str(exc)})
    template = spec.get("semantic_template")
    source = triton_candidate_source(template)
    if source is None:
        return json.dumps(
            {
                "success": False,
                "error": f"Unsupported Triton candidate template: {template}",
                "supported_templates": ["rms_norm", "silu_and_mul"],
            },
            ensure_ascii=False,
        )
    candidate_id = params.get("candidate_id") or f"triton_{template}"
    candidate_dir = workspace / "candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    named_path = candidate_dir / f"{slugify(candidate_id)}.py"
    active_path = candidate_dir / "candidate.py"
    overwrite = params.get("overwrite", True)
    if named_path.exists() and not overwrite:
        return json.dumps(
            {"success": False, "error": f"Candidate already exists: {named_path}"}
        )
    write(named_path, source)
    activated = bool(params.get("activate", True))
    if activated:
        write(active_path, source)
    record = {
        "time": utc_timestamp(),
        "candidate_id": candidate_id,
        "status": "proposed",
        "hypothesis": f"First Triton implementation for {template}.",
        "changed_files": [str(named_path)] + ([str(active_path)] if activated else []),
        "notes": params.get("notes"),
        "evidence": {"generator": "generate_triton_candidate"},
    }
    append_jsonl(workspace / "candidates.jsonl", record)
    return json.dumps(
        {
            "success": True,
            "candidate_id": candidate_id,
            "candidate_path": str(named_path),
            "active_candidate_path": str(active_path) if activated else None,
            "activated": activated,
            "record": record,
            "next_steps": [
                "Run run_kernel_validation for correctness.",
                "Run run_kernel_benchmark if correctness passes.",
                "Profile before promotion if benchmark results need explanation.",
            ],
        },
        ensure_ascii=False,
    )


def hip_rms_norm_source() -> str:
    return r"""#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <hip/hip_runtime.h>


template <typename scalar_t>
__global__ void rms_norm_kernel(const scalar_t* __restrict__ x,
                                const scalar_t* __restrict__ weight,
                                scalar_t* __restrict__ out,
                                int rows,
                                int cols,
                                float eps) {
  extern __shared__ float smem[];
  int row = blockIdx.x;
  int tid = threadIdx.x;
  float sum = 0.0f;
  for (int col = tid; col < cols; col += blockDim.x) {
    float v = static_cast<float>(x[row * cols + col]);
    sum += v * v;
  }
  smem[tid] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) smem[tid] += smem[tid + stride];
    __syncthreads();
  }
  float scale = rsqrtf(smem[0] / static_cast<float>(cols) + eps);
  for (int col = tid; col < cols; col += blockDim.x) {
    float v = static_cast<float>(x[row * cols + col]);
    float w = static_cast<float>(weight[col]);
    out[row * cols + col] = static_cast<scalar_t>(v * scale * w);
  }
}


torch::Tensor rms_norm(torch::Tensor x, torch::Tensor weight, double eps) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA/HIP tensor");
  TORCH_CHECK(weight.is_cuda(), "weight must be a CUDA/HIP tensor");
  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
  TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
  TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dims");
  auto out = torch::empty_like(x);
  int cols = static_cast<int>(x.size(-1));
  int rows = static_cast<int>(x.numel() / cols);
  int threads = 256;
  size_t shared = threads * sizeof(float);
  hipStream_t stream = at::hip::getCurrentHIPStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "rms_norm_hip", [&] {
    rms_norm_kernel<scalar_t><<<rows, threads, shared, stream>>>(
        x.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
        rows, cols, static_cast<float>(eps));
  });
  return out;
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rms_norm", &rms_norm, "RMSNorm HIP candidate");
}
"""


def hip_silu_and_mul_source() -> str:
    return r"""#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <hip/hip_runtime.h>


template <typename scalar_t>
__global__ void silu_and_mul_kernel(const scalar_t* __restrict__ x,
                                    const scalar_t* __restrict__ gate,
                                    scalar_t* __restrict__ out,
                                    int64_t n) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t stride = blockDim.x * gridDim.x;
  for (; idx < n; idx += stride) {
    float xv = static_cast<float>(x[idx]);
    float gv = static_cast<float>(gate[idx]);
    float silu = xv / (1.0f + expf(-xv));
    out[idx] = static_cast<scalar_t>(silu * gv);
  }
}


torch::Tensor silu_and_mul(torch::Tensor x, torch::Tensor gate) {
  TORCH_CHECK(x.is_cuda() && gate.is_cuda(), "inputs must be CUDA/HIP tensors");
  TORCH_CHECK(x.is_contiguous() && gate.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(x.sizes() == gate.sizes(), "x and gate must have identical shapes");
  auto out = torch::empty_like(x);
  int threads = 256;
  int blocks = static_cast<int>((x.numel() + threads - 1) / threads);
  blocks = blocks > 4096 ? 4096 : blocks;
  hipStream_t stream = at::hip::getCurrentHIPStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "silu_and_mul_hip", [&] {
    silu_and_mul_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        x.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), x.numel());
  });
  return out;
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("silu_and_mul", &silu_and_mul, "SiLU and multiply HIP candidate");
}
"""


def hip_candidate_python(template: str, extension_name: str) -> str:
    if template == "rms_norm":
        call = 'return _ext.rms_norm(kwargs["x"], kwargs["weight"], float(kwargs.get("eps", 1e-6)))'
    elif template == "silu_and_mul":
        call = 'return _ext.silu_and_mul(kwargs["x"], kwargs["gate"])'
    else:
        raise ValueError(f"Unsupported HIP template: {template}")
    return f"""from pathlib import Path

from torch.utils.cpp_extension import load


_SRC = Path(__file__).with_name("{extension_name}.cpp")
_BUILD = Path(__file__).resolve().parents[1] / "build" / "{extension_name}"
_BUILD.mkdir(parents=True, exist_ok=True)

_ext = load(
    name="{extension_name}",
    sources=[str(_SRC)],
    build_directory=str(_BUILD),
    verbose=False,
)


def candidate_kernel(**kwargs):
    {call}
"""


def hip_source_for_template(template: str) -> str | None:
    if template == "rms_norm":
        return hip_rms_norm_source()
    if template == "silu_and_mul":
        return hip_silu_and_mul_source()
    return None


def generate_hip_candidate(params, **kwargs):
    del kwargs
    try:
        workspace = workspace_path(params["workspace"])
        spec = load_json(workspace / "op_spec.json")
    except (KeyError, OSError, json.JSONDecodeError) as exc:
        return json.dumps({"success": False, "error": str(exc)})
    template = spec.get("semantic_template")
    source = hip_source_for_template(template)
    if source is None:
        return json.dumps(
            {
                "success": False,
                "error": f"Unsupported HIP candidate template: {template}",
                "supported_templates": ["rms_norm", "silu_and_mul"],
            },
            ensure_ascii=False,
        )
    candidate_id = params.get("candidate_id") or f"hip_{template}"
    extension_name = slugify(candidate_id)
    candidate_dir = workspace / "candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    source_path = candidate_dir / f"{extension_name}.cpp"
    named_path = candidate_dir / f"{extension_name}.py"
    active_path = candidate_dir / "candidate.py"
    overwrite = params.get("overwrite", True)
    if (source_path.exists() or named_path.exists()) and not overwrite:
        return json.dumps(
            {"success": False, "error": f"Candidate already exists: {named_path}"}
        )
    write(source_path, source)
    py_source = hip_candidate_python(template, extension_name)
    write(named_path, py_source)
    activated = bool(params.get("activate", True))
    if activated:
        write(active_path, py_source)
    record = {
        "time": utc_timestamp(),
        "candidate_id": candidate_id,
        "status": "proposed",
        "hypothesis": f"First HIP/C++ torch extension implementation for {template}.",
        "changed_files": [str(source_path), str(named_path)]
        + ([str(active_path)] if activated else []),
        "notes": params.get("notes"),
        "evidence": {"generator": "generate_hip_candidate"},
    }
    append_jsonl(workspace / "candidates.jsonl", record)
    return json.dumps(
        {
            "success": True,
            "candidate_id": candidate_id,
            "candidate_path": str(named_path),
            "source_path": str(source_path),
            "active_candidate_path": str(active_path) if activated else None,
            "activated": activated,
            "record": record,
            "next_steps": [
                "Run run_kernel_validation in the ROCm container so torch can compile the HIP extension.",
                "Run run_kernel_benchmark if correctness passes.",
                "Use rocProf or isaEnc if the HIP candidate is slower than baseline.",
            ],
        },
        ensure_ascii=False,
    )


def latest_run(
    workspace: Path, prefix: str, candidate_id: str | None = None
) -> Path | None:
    runs = workspace / "runs"
    if not runs.exists():
        return None
    matches = sorted(runs.glob(f"{prefix}_*"), key=lambda path: path.name, reverse=True)
    if candidate_id:
        slug = slugify(candidate_id)
        matches = [path for path in matches if f"_{slug}_" in path.name]
    return matches[0] if matches else None


def run_status_success(path: Path | None) -> bool:
    if path is None:
        return False
    status_file = path / "status.json" if path.is_dir() else path
    try:
        return bool(load_json(status_file).get("success"))
    except (OSError, json.JSONDecodeError):
        return False


def promote_kernel_candidate(params, **kwargs):
    del kwargs
    try:
        workspace = workspace_path(params["workspace"])
        candidate_id = params["candidate_id"]
    except (KeyError, OSError) as exc:
        return json.dumps({"success": False, "error": str(exc)})
    validation_path = (
        Path(params["validation_run"]).expanduser()
        if params.get("validation_run")
        else latest_run(workspace, "validation", candidate_id)
    )
    benchmark_path = (
        Path(params["benchmark_run"]).expanduser()
        if params.get("benchmark_run")
        else latest_run(workspace, "benchmark", candidate_id)
    )
    if not run_status_success(validation_path):
        return json.dumps(
            {
                "success": False,
                "error": "Cannot promote without a successful validation run.",
                "validation_run": str(validation_path) if validation_path else None,
            }
        )
    if not run_status_success(benchmark_path):
        return json.dumps(
            {
                "success": False,
                "error": "Cannot promote without a successful benchmark run.",
                "benchmark_run": str(benchmark_path) if benchmark_path else None,
            }
        )
    record = {
        "time": utc_timestamp(),
        "candidate_id": candidate_id,
        "status": "promoted",
        "summary": params["summary"],
        "evidence": {
            "validation_run": str(validation_path),
            "benchmark_run": str(benchmark_path),
            "profile_record": params.get("profile_record"),
        },
    }
    append_jsonl(workspace / "candidates.jsonl", record)
    write(
        workspace / "PROMOTED_CANDIDATE.json",
        json.dumps(record, ensure_ascii=False, indent=2),
    )
    return json.dumps({"success": True, "promotion": record}, ensure_ascii=False)


def record_kernel_profile_artifact(params, **kwargs):
    del kwargs
    try:
        workspace = workspace_path(params["workspace"])
        candidate_id = params["candidate_id"]
        profiler = params["profiler"]
    except (KeyError, OSError) as exc:
        return json.dumps({"success": False, "error": str(exc)})
    profile_dir = workspace / "profile" / run_id(slugify(profiler), candidate_id)
    profile_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    artifact_paths = params.get("artifact_paths") or []
    if params.get("copy_artifacts"):
        for raw_path in artifact_paths:
            src = Path(raw_path).expanduser()
            if src.is_file():
                dst = profile_dir / src.name
                shutil.copy2(src, dst)
                copied.append(str(dst))
            elif src.is_dir():
                dst = profile_dir / src.name
                shutil.copytree(src, dst, dirs_exist_ok=True)
                copied.append(str(dst))
    record = {
        "time": utc_timestamp(),
        "candidate_id": candidate_id,
        "profiler": profiler,
        "artifact_paths": artifact_paths,
        "copied_artifacts": copied,
        "summary": params.get("summary"),
        "metrics": params.get("metrics") or {},
        "warnings": params.get("warnings") or [],
        "record_dir": str(profile_dir),
    }
    write(
        profile_dir / "profile_record.json",
        json.dumps(record, ensure_ascii=False, indent=2),
    )
    append_jsonl(workspace / "profile" / "profile_records.jsonl", record)
    append_jsonl(
        workspace / "candidates.jsonl",
        {
            "time": utc_timestamp(),
            "candidate_id": candidate_id,
            "status": "benchmarked",
            "evidence": {"profile_record": str(profile_dir / "profile_record.json")},
        },
    )
    return json.dumps({"success": True, "profile_record": record}, ensure_ascii=False)
